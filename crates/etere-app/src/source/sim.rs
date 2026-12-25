//! Simulated IQ source: a small "world" of signals at absolute frequencies,
//! received through a modelled front end and replayed in real time.
//!
//! * On every retune or rate change the signals that fall inside the band are
//!   rendered into a loop of `LOOP_SECONDS` (carrier and tone frequencies are
//!   rounded to multiples of 1 / LOOP_SECONDS so tones wrap without a jump;
//!   speech and TETRA-like signals simply restart every loop).
//! * Gains: the world levels are the ADC levels at the reference gain
//!   (LNA 16 + VGA 20 dB); LNA + VGA (+ 11 dB with AMP) scale signals and the
//!   external noise together, the converter adds its own small noise, and the
//!   result is clipped to the i8 rails, so AutoGain sees a floor that rises
//!   with gain and clipping when the gain is too high.
//! * Some signals are *keyed*: on for 3 s every 10 s, first after 4 s, so the
//!   streaming classifier has to wait for them.
//! * A retune takes effect on the next block (no stale samples).

use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use etere_dsp::rds::{RdsEncoder, RdsShaper, SHAPER_PER_HALF};
use etere_dsp::synth::{self, Audio, DigitalSpec, Modulation, ModulatedSpec};

use super::{block_bytes, SourceError, SCAN_BLOCK};

/// `--sim-watch` (Sorveglianza test signals; off by default).
pub mod watch;
/// Test scene: DMR stations in bursts (`scan_dmr_tests`).
#[cfg(test)]
pub mod dmr;
/// Test scene: a telemetry station (`scan_tlm_tests`).
#[cfg(test)]
pub mod tlm;

/// Loop length; carriers/tones are rounded to multiples of 10 Hz.
const LOOP_SECONDS: f64 = 0.1;
const LOOP_HZ: f64 = 1.0 / LOOP_SECONDS;
/// If replay falls behind real time by more than this, blocks are skipped
/// and counted as dropped (like the USB thread does when the DSP is late).
const MAX_LAG: Duration = Duration::from_millis(150);
/// World levels are the ADC levels at this total gain (LNA 16 + VGA 20).
pub const REF_GAIN_DB: f64 = 36.0;
/// AMP gain in the model.
pub const AMP_GAIN_DB: f64 = 11.0;
/// External (antenna) noise RMS per component at the reference gain, full scale.
const NOISE_RMS: f64 = 0.02;
/// Converter noise RMS per component, counts (independent of the gains).
const ADC_NOISE_COUNTS: f32 = 0.6;
/// Stored loops are i16 = counts * SCALE (headroom up to +12 dB over full scale).
const SCALE: f32 = 64.0;
/// Quiet-then-loud FM voice for the width follower: every 20 s, 8 s of
/// gentle speech (800 Hz peak deviation) then 12 s of loud speech (4.5 kHz),
/// audio up to ~2.1 kHz: Auto measures a narrow width, the tracker widens it.
pub const VOICE_HZ: f64 = 145_650_000.0;
const VOICE_LEVEL: f64 = 0.04;
const VOICE_STEP: usize = 64;

fn voice_deviation(t: f64) -> f64 {
    if t.rem_euclid(20.0) < 8.0 {
        800.0
    } else {
        4_500.0
    }
}

/// Speech-like audio in -1..1: three tones under a syllabic envelope.
fn voice_audio(t: f64) -> f64 {
    use std::f64::consts::PI;
    let env = 0.55 + 0.45 * (2.0 * PI * 3.0 * t).sin();
    env * (0.5 * (2.0 * PI * 310.0 * t).sin() + 0.3 * (2.0 * PI * 870.0 * t).sin() + 0.2 * (2.0 * PI * 2_100.0 * t).sin())
}

/// Spacing of the simulated impulses, components (~6e-5 of them clip).
const IMPULSE_EVERY: usize = 16_384;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimMod {
    Carrier,
    Fm { deviation: f64, tone: f64 },
    Am { depth: f64, tone: f64 },
    /// Speech-like audio, FM with the given deviation.
    SpeechFm { deviation: f64 },
    /// Speech-like audio, AM with the given depth.
    SpeechAm { depth: f64 },
    /// TETRA-like pi/4-DQPSK downlink, 18 000 symbols/s.
    Tetra,
    /// Tone FM plus RDS, generated live (see `LiveWfm`).
    FmRds { deviation: f64, tone: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimSignal {
    pub freq_hz: f64,
    /// RMS amplitude at the reference gain, full-scale units.
    pub level: f64,
    pub modulation: SimMod,
    pub keyed: bool,
}

/// Strongest unmodulated carrier (expected spectrum peak around 100 MHz).
pub const PEAK_FREQ_HZ: f64 = 99_500_000.0;
/// Continuous NFM test signal and its tone.
pub const NFM_FREQ_HZ: f64 = 99_800_000.0;
pub const NFM_TONE_HZ: f64 = 700.0;
/// WFM test signal (the default VFO), with RDS.
pub const WFM_FREQ_HZ: f64 = 100_000_000.0;
pub const WFM_RDS_PI: u16 = 0x5E7E;
pub const WFM_RDS_PS: &str = "ETERE FM";
pub const WFM_RDS_TEXT: &str = "Simulator RDS test text.";
/// RDS injection: 3 kHz peak deviation (4 % of 75 kHz).
const WFM_RDS_DEV_HZ: f64 = 3_000.0;
/// The live WFM station's frequency is updated at least this often (held
/// in between). The hold's images of the 57 kHz subcarrier lie at 193 kHz
/// and above, in the stopband of the 250 kHz WFM channel; the hold's droop
/// at 57 kHz is sinc(57/250) = -0.7 dB.
const WFM_STEP_HZ: f64 = 250_000.0;
/// Keyed NFM voice signal near the default frequency.
pub const KEYED_NFM_HZ: f64 = 99_650_000.0;
/// TETRA-like carrier near the default frequency.
pub const TETRA_FREQ_HZ: f64 = 100_612_500.0;
/// Keyed AM voice in the airband.
pub const KEYED_AIR_HZ: f64 = 118_100_000.0;

/// Strong FM broadcast stations (their aliases test the scan's line checks).
pub const STRONG_FM_HZ: [f64; 2] = [107_000_000.0, 107_900_000.0];
/// Their level (RMS at the reference gain, full scale): see the test
/// `strong_fm_aliases_in_the_airband` for the level over the noise.
const STRONG_FM_LEVEL: f64 = 0.4;
/// Their modulating tone (Hz; changeable for tests, read when a tuning is
/// rendered). With 75 kHz deviation a 15 kHz tone puts the power in a few
/// strong lines (narrow alias rows); a 1 kHz tone spreads it into a hump
/// (wide alias rows). Measured with the fixed 30 dB alias model: level 0.25
/// gave +16 dB (1 kHz) and +22.7 dB (15 kHz) for the alias: hence 0.4.
pub static STRONG_FM_TONE_HZ: AtomicU32 = AtomicU32::new(15_000);
/// Tests that change [`STRONG_FM_TONE_HZ`] or depend on it hold this.
#[cfg(test)]
pub static WORLD_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Test scene: weak steady carriers (CW lines) across the strong stations'
/// copies, which a look must not take for a wide copy (see
/// [`weak_lines_hz`]). Off by default.
#[cfg(test)]
pub static WEAK_LINES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Their level (RMS at the reference gain, full scale): about +8 dB over the
/// floor in a re-observation bin (measured in `weak_lines_level`).
#[cfg(test)]
const WEAK_LINE_LEVEL: f64 = 6.2e-4;
/// Frequencies of the weak lines: every 10 kHz within +-110 kHz of the two
/// copies (the simulator's wide copy rows are about 10-13 kHz wide, so each
/// one's window holds a line), 2.5 kHz off the 5 kHz grid so none falls on
/// a line of the copies' combs (15 kHz apart on that grid).
#[cfg(test)]
pub fn weak_lines_hz() -> Vec<f64> {
    STRONG_FM_HZ.iter().flat_map(|&f| (0..22).map(move |k| f + 20e6 - 107_500.0 + 10_000.0 * k as f64)).collect()
}
/// Test scene: a steady unmodulated carrier and a continuous speech AM
/// station in the airband, away from every copy (see
/// [`CONTENT_CARRIER_HZ`], [`CONTENT_SPEECH_HZ`]). Off by default. The
/// speech station is generated live from [`CONTENT_SPEECH_S`] of
/// synthetic speech, not in the loop: speech restarted every
/// `LOOP_SECONDS` is not speech to the scan's measurement (it was read as
/// speech only when dropped blocks happened to break the loop, so the
/// verdict depended on how loaded the PC was).
#[cfg(test)]
pub static CONTENT_SCENE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub const CONTENT_CARRIER_HZ: f64 = 134_500_000.0;
#[cfg(test)]
pub const CONTENT_SPEECH_HZ: f64 = 135_500_000.0;
#[cfg(test)]
const CONTENT_SPEECH_LEVEL: f64 = 0.03;
/// Length of the scene's speech (it starts again at every retune), s.
#[cfg(test)]
const CONTENT_SPEECH_S: f64 = 20.0;
#[cfg(test)]
const CONTENT_SPEECH_RATE: f64 = 16_000.0;
#[cfg(test)]
fn content_speech() -> &'static [f32] {
    static AUDIO: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    AUDIO.get_or_init(|| etere_dsp::synth::speech(CONTENT_SPEECH_RATE, (CONTENT_SPEECH_RATE * CONTENT_SPEECH_S) as usize, 0x5EEC))
}
/// Steady AM channel in the airband (real, narrow).
pub const AIR_STEADY_HZ: f64 = 132_400_000.0;
/// Steady TETRA-like carrier in the airband (real, ~22 kHz wide).
pub const AIR_WIDE_HZ: f64 = 133_000_000.0;
/// TETRA-like carriers on the 12.5 kHz raster of the UHF private mobile
/// band (460.0125 MHz and every 150 kHz up), always on and recognised by
/// their sync: a band where the scan can measure the board's frequency
/// error (`--sim-ppm`, `crate::freqcal`). (Continuous synthetic speech is
/// not recognised as speech by the scan's snapshots.)
pub const PMR_CHANNELS: usize = 10;
pub fn pmr_channel_hz(k: usize) -> f64 {
    460_012_500.0 + 150_000.0 * k as f64
}

/// Stands for the MAX2837 baseband low-pass: a signal whose true offset from
/// the centre is beyond half the filter width is attenuated by this much
/// per octave of |offset| / (width / 2) ...
const FILTER_DB_PER_OCTAVE: f64 = 30.0;
/// ... at most this much. With the automatic filter at 20 MS/s (15 MHz)
/// this puts a copy 20 MHz away about 27 dB under its source (107.9 MHz ->
/// 127.9 MHz with centre 121.75 MHz); measured on the board: about 20 dB.
const FILTER_MAX_DB: f64 = 80.0;

/// Effective filter width: `0` = automatic, as the hardware does.
fn filter_width(bb_filter_hz: u32, rate: u32) -> f64 {
    let w = if bb_filter_hz == 0 {
        etere_hackrf::protocol::baseband_filter_for_sample_rate(rate)
    } else {
        etere_hackrf::protocol::baseband_filter_for(bb_filter_hz)
    };
    w as f64
}

/// Offset and amplitude factor at which a signal `off` Hz from the centre
/// appears at sample rate `fs` behind a filter `width` Hz wide: attenuated
/// by the filter model, then folded once into the band if beyond +-fs/2
/// (`None` beyond +-1.5 fs).
fn received_offset(off: f64, fs: f64, width: f64) -> Option<(f64, f64)> {
    let half = fs * 0.5;
    let edge = width * 0.5;
    let att_db = if off.abs() > edge { (FILTER_DB_PER_OCTAVE * (off.abs() / edge).log2()).min(FILTER_MAX_DB) } else { 0.0 };
    let gain = 10f64.powf(-att_db / 20.0);
    if off.abs() < half {
        Some((off, gain))
    } else if off.abs() < 3.0 * half {
        Some((off - off.signum() * fs, gain))
    } else {
        None
    }
}

/// Keying schedule: on for 3 s every 10 s, starting 4 s after the source.
pub fn keyed_on(t_s: f64) -> bool {
    t_s >= 4.0 && (t_s - 4.0).rem_euclid(10.0) < 3.0
}

/// The simulated world.
pub fn world() -> Vec<SimSignal> {
    let s = |freq_hz: f64, level: f64, modulation: SimMod, keyed: bool| SimSignal { freq_hz, level, modulation, keyed };
    let mut v = vec![
        // Around the default frequency (100 MHz).
        s(WFM_FREQ_HZ, 0.125, SimMod::FmRds { deviation: 75_000.0, tone: 1_000.0 }, false),
        s(NFM_FREQ_HZ, 0.06, SimMod::Fm { deviation: 2_500.0, tone: NFM_TONE_HZ }, false),
        s(PEAK_FREQ_HZ, 0.1, SimMod::Carrier, false),
        s(100_350_000.0, 0.04, SimMod::Am { depth: 0.6, tone: 400.0 }, false),
        s(KEYED_NFM_HZ, 0.05, SimMod::SpeechFm { deviation: 2_500.0 }, true),
        s(TETRA_FREQ_HZ, 0.05, SimMod::Tetra, false),
        // Airband.
        s(KEYED_AIR_HZ, 0.03, SimMod::SpeechAm { depth: 0.8 }, true),
        s(126_000_000.0, 0.02, SimMod::Am { depth: 0.5, tone: 1_020.0 }, false),
        // 2 m and 70 cm amateur, keyed.
        s(145_500_000.0, 0.03, SimMod::SpeechFm { deviation: 2_500.0 }, true),
        s(433_500_000.0, 0.02, SimMod::SpeechFm { deviation: 2_500.0 }, true),
        // TETRA bands.
        s(390_012_500.0, 0.04, SimMod::Tetra, false),
        s(392_537_500.0, 0.03, SimMod::Tetra, false),
        s(420_112_500.0, 0.03, SimMod::Tetra, false),
    ];
    // Strong broadcast stations whose aliases (see `received_offset`) land
    // in the airband at 20 MS/s: 127.0, 127.9 MHz.
    let tone = STRONG_FM_TONE_HZ.load(Ordering::Relaxed) as f64;
    for f in STRONG_FM_HZ {
        v.push(s(f, STRONG_FM_LEVEL, SimMod::Fm { deviation: 75_000.0, tone }, false));
    }
    // Steady airband channels (besides 126.0 MHz), away from the aliases:
    // a narrow one and a wide one.
    v.push(s(AIR_STEADY_HZ, 0.02, SimMod::Am { depth: 0.5, tone: 1_020.0 }, false));
    v.push(s(AIR_WIDE_HZ, 0.04, SimMod::Tetra, false));
    #[cfg(test)]
    if CONTENT_SCENE.load(Ordering::Relaxed) {
        v.push(s(CONTENT_CARRIER_HZ, 0.02, SimMod::Carrier, false));
        v.push(s(CONTENT_SPEECH_HZ, 0.03, SimMod::SpeechAm { depth: 0.8 }, false));
    }
    #[cfg(test)]
    if WEAK_LINES.load(Ordering::Relaxed) {
        for f in weak_lines_hz() {
            v.push(s(f, WEAK_LINE_LEVEL, SimMod::Carrier, false));
        }
    }
    // Weak broadcast stations across the FM band.
    let mut f = 88_100_000.0;
    while f < 108_000_000.0 {
        if (f - WFM_FREQ_HZ).abs() > 300_000.0 {
            v.push(s(f, 0.015, SimMod::Fm { deviation: 50_000.0, tone: 1_500.0 }, false));
        }
        f += 1_700_000.0;
    }
    // Last, so the signals above keep their index (it seeds their
    // synthesis).
    for k in 0..PMR_CHANNELS {
        v.push(s(pmr_channel_hz(k), 0.03, SimMod::Tetra, false));
    }
    v
}

/// The WFM station with RDS, generated live (an RDS cycle is far longer
/// than the loop): carrier phasor rotated per sample, frequency updated
/// every `WFM_STEP_HZ`-th of a second from the tone and the RDS envelope.
struct LiveWfm {
    level: f64,
    deviation: f64,
    tone: f64,
    shaper: RdsShaper,
    /// Envelope points either side of the present time, position between.
    env: (f32, f32, f64),
    /// Carrier, tone and 57 kHz phasors.
    car: (f64, f64),
    tone_ph: (f64, f64),
    sub_ph: (f64, f64),
    /// (rate, samples per step) and, for it: the carrier offset rotation
    /// per sample, the tone and 57 kHz rotations per step.
    cache: (f64, f64, usize, [(f64, f64); 3]),
}

fn rot(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn unit(a: (f64, f64)) -> (f64, f64) {
    let k = 1.0 / (a.0 * a.0 + a.1 * a.1).sqrt();
    (a.0 * k, a.1 * k)
}

fn cis(x: f64) -> (f64, f64) {
    let (s, c) = x.sin_cos();
    (c, s)
}

impl LiveWfm {
    fn new() -> Option<Self> {
        let sig = world().into_iter().find(|s| matches!(s.modulation, SimMod::FmRds { .. }))?;
        let SimMod::FmRds { deviation, tone } = sig.modulation else { return None };
        let mut shaper = RdsShaper::new(RdsEncoder::new(WFM_RDS_PI, WFM_RDS_PS, WFM_RDS_TEXT, 0));
        let env = (shaper.next_point(), shaper.next_point(), 0.0);
        Some(LiveWfm {
            level: sig.level,
            deviation,
            tone,
            shaper,
            env,
            car: (1.0, 0.0),
            tone_ph: (1.0, 0.0),
            sub_ph: (1.0, 0.0),
            cache: (0.0, 0.0, 0, [(1.0, 0.0); 3]),
        })
    }

    /// Adds the station at `off` Hz to the converted block `out`. Per
    /// sample one complex rotation; per step (`WFM_STEP_HZ`) the frequency
    /// from the tone and the RDS envelope, with no trigonometric call.
    fn add(&mut self, out: &mut [i8], fs: f64, off: f64, g: f32) {
        // Round to nearest (|v| < 2^22) and saturate, without a libm call.
        fn to_i8(v: f64) -> i8 {
            ((v + 12_582_912.0) - 12_582_912.0) as i8
        }
        let amp = self.level * 128.0 * SCALE as f64 * g as f64;
        let step = ((fs / WFM_STEP_HZ).floor() as usize).max(1);
        if self.cache.0 != fs || self.cache.1 != off || self.cache.2 != step {
            let m = step as f64;
            self.cache = (fs, off, step, [cis(TAU * off / fs), cis(TAU * self.tone * m / fs), cis(TAU * 57_000.0 * m / fs)]);
        }
        let [off_rot, tone_rot, sub_rot] = self.cache.3;
        let env_rate = 2375.0 * SHAPER_PER_HALF as f64 / fs;
        let k = TAU / fs;
        for chunk in out.chunks_mut(2 * step) {
            let m = chunk.len() / 2;
            let (e0, e1, pos) = self.env;
            let env = e0 as f64 + (e1 - e0) as f64 * pos;
            // Modulation phase per sample (< 0.25 rad at 2 MS/s): series
            // to x^7, error below 1e-8.
            let x = k * (self.deviation * self.tone_ph.1 + WFM_RDS_DEV_HZ * env * self.sub_ph.0);
            let x2 = x * x;
            let c = 1.0 - x2 / 2.0 * (1.0 - x2 / 12.0 * (1.0 - x2 / 30.0));
            let s = x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0)));
            let r = rot(off_rot, (c, s));
            // Four interleaved rotation chains (independent, so they overlap).
            let r2 = rot(r, r);
            let r4 = rot(r2, r2);
            let mut q = [self.car, rot(self.car, r), rot(self.car, r2), rot(rot(self.car, r), r2)];
            let (quads, rest) = chunk.as_chunks_mut::<8>();
            for p in quads {
                for (j, c) in q.iter_mut().enumerate() {
                    p[2 * j] = to_i8(p[2 * j] as f64 + amp * c.0);
                    p[2 * j + 1] = to_i8(p[2 * j + 1] as f64 + amp * c.1);
                    *c = rot(*c, r4);
                }
            }
            let mut car = q[0];
            for p in rest.as_chunks_mut::<2>().0 {
                p[0] = to_i8(p[0] as f64 + amp * car.0);
                p[1] = to_i8(p[1] as f64 + amp * car.1);
                car = rot(car, r);
            }
            self.car = unit(car);
            if m == step {
                self.tone_ph = unit(rot(self.tone_ph, tone_rot));
                self.sub_ph = unit(rot(self.sub_ph, sub_rot));
            } else {
                self.tone_ph = unit(rot(self.tone_ph, cis(TAU * self.tone * m as f64 / fs)));
                self.sub_ph = unit(rot(self.sub_ph, cis(TAU * 57_000.0 * m as f64 / fs)));
            }
            let (mut e0, mut e1, mut pos) = (e0, e1, pos + env_rate * m as f64);
            while pos >= 1.0 {
                pos -= 1.0;
                e0 = e1;
                e1 = self.shaper.next_point();
            }
            self.env = (e0, e1, pos);
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// Approximately Gaussian, unit variance (Irwin-Hall with 4 uniforms).
    fn gauss(&mut self) -> f32 {
        let s = (self.next_u32() as f32 + self.next_u32() as f32 + self.next_u32() as f32 + self.next_u32() as f32)
            * (1.0 / 4_294_967_296.0);
        (s - 2.0) * 1.732_050_8
    }
}

fn to_i16(acc: &[f32]) -> Vec<i16> {
    acc.iter().map(|&v| (v * 128.0 * SCALE).round().clamp(-32767.0, 32767.0) as i16).collect()
}

/// Resynchronisation interval of the oscillators, samples (also the
/// granularity of the parallel slices, so the result does not depend on
/// the number of threads).
const RESYNC: usize = 1024;

fn is_oscillator(m: SimMod) -> bool {
    matches!(m, SimMod::Carrier | SimMod::Fm { .. } | SimMod::Am { .. })
}

/// Adds a carrier / tone-FM / tone-AM signal at `offset` Hz into `acc`
/// (interleaved f32, full scale 1.0), whose first sample is sample `start`
/// of the loop.
fn add_oscillator(acc: &mut [f32], start: usize, fs: f64, offset: f64, sig: &SimSignal) {
    let n = acc.len() / 2;
    let a = sig.level;
    let wc = TAU * offset / fs;
    let (wt, tone_dev, am_depth) = match sig.modulation {
        SimMod::Fm { deviation, tone } => (TAU * tone / fs, deviation / tone, 0.0),
        SimMod::Am { depth, tone } => (TAU * tone / fs, 0.0, depth),
        _ => (0.0, 0.0, 0.0),
    };
    let (rc, rt) = ((wc.cos(), wc.sin()), (wt.cos(), wt.sin()));
    let mut i = 0;
    while i < n {
        let end = (i + RESYNC).min(n);
        let pc = (wc * (start + i) as f64) % TAU;
        let pt = (wt * (start + i) as f64) % TAU;
        let (mut cr, mut ci) = (pc.cos(), pc.sin());
        let (mut tr, mut ti) = (pt.cos(), pt.sin());
        for j in i..end {
            let (re, im) = if tone_dev != 0.0 {
                let (s, c) = (tone_dev * ti).sin_cos();
                (cr * c - ci * s, cr * s + ci * c)
            } else if am_depth != 0.0 {
                let m = (1.0 + am_depth * tr) / (1.0 + am_depth * am_depth / 2.0).sqrt();
                (m * cr, m * ci)
            } else {
                (cr, ci)
            };
            acc[2 * j] += (a * re) as f32;
            acc[2 * j + 1] += (a * im) as f32;
            let ncr = cr * rc.0 - ci * rc.1;
            ci = cr * rc.1 + ci * rc.0;
            cr = ncr;
            let ntr = tr * rt.0 - ti * rt.1;
            ti = tr * rt.1 + ti * rt.0;
            tr = ntr;
        }
        i = end;
    }
}

/// Speech-like and TETRA-like signals: generated at mean power 0.25
/// (amplitude 0.5) for a fine quantization; returns the samples and the
/// factor that scales them to the wanted RMS level.
fn synth_signal(n: usize, fs: f64, offset: f64, sig: &SimSignal, seed: u64) -> (Vec<i8>, f32) {
    const P: f64 = 0.25;
    let iq = match sig.modulation {
        SimMod::Tetra => synth::generate_digital(&DigitalSpec::tetra(fs, offset, P, 0.0, seed), n),
        m => {
            let modulation = match m {
                SimMod::SpeechFm { deviation } => Modulation::Fm { deviation_hz: deviation },
                SimMod::SpeechAm { depth } => Modulation::Am { depth },
                _ => unreachable!(),
            };
            let spec = ModulatedSpec { sample_rate: fs, offset_hz: offset, power: P, modulation, audio: Audio::Speech, noise_rms: 0.0, seed };
            synth::generate_modulated(&spec, n)
        }
    };
    (iq, (sig.level / P.sqrt()) as f32 / 128.0)
}

/// Adds one signal at `offset` Hz to a whole loop `acc` (interleaved f32,
/// full scale 1.0), used by the `--sim-watch` signals.
fn add_signal(acc: &mut [f32], fs: f64, offset: f64, sig: &SimSignal, seed: u64) {
    if is_oscillator(sig.modulation) {
        add_oscillator(acc, 0, fs, offset, sig);
    } else {
        let (iq, k) = synth_signal(acc.len() / 2, fs, offset, sig, seed);
        for (o, &v) in acc.iter_mut().zip(&iq) {
            *o += v as f32 * k;
        }
    }
}

/// Loops for one tuning: always-on signals and keyed signals. Rendering is
/// spread over the cores (a tuning at 20 MS/s took about 1-1.4 s on one
/// core, which made every simulated retune that slow): the oscillators by
/// slices of the loop, the synthesized signals one per thread.
fn render(fs: f64, centre: f64, width: f64, n: usize) -> (Vec<i16>, Option<Vec<i16>>) {
    let mut osc: Vec<SimSignal> = Vec::new();
    let mut syn: Vec<(SimSignal, f64, u64)> = Vec::new();
    for (k, sig) in world().iter().enumerate() {
        let Some((off, gain)) = received_offset(sig.freq_hz - centre, fs, width) else { continue };
        let off = (off / LOOP_HZ).round() * LOOP_HZ;
        // An alias exactly on a band edge would wrap: keep it inside. The RDS
        // station is generated live, not in the loop.
        #[cfg(test)]
        if sig.freq_hz == CONTENT_SPEECH_HZ && CONTENT_SCENE.load(Ordering::Relaxed) {
            continue;
        }
        if off.abs() >= fs * 0.5 || matches!(sig.modulation, SimMod::FmRds { .. }) {
            continue;
        }
        // The oscillators carry their offset in `freq_hz` from here on.
        let sig = SimSignal { level: sig.level * gain, freq_hz: off, ..*sig };
        if is_oscillator(sig.modulation) {
            osc.push(sig);
        } else {
            syn.push((sig, off, 0x51u64 + k as u64));
        }
    }
    let any_keyed = osc.iter().any(|s| s.keyed) || syn.iter().any(|s| s.0.keyed);
    let mut base = vec![0f32; 2 * n];
    let mut keyed = vec![0f32; if any_keyed { 2 * n } else { 0 }];
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).clamp(1, 8);
    let slice = n.div_ceil(threads).div_ceil(RESYNC) * RESYNC;
    let synthesized: Vec<(bool, Vec<i8>, f32)> = std::thread::scope(|sc| {
        let jobs: Vec<_> = syn.iter().map(|&(sig, off, seed)| sc.spawn(move || {
            let (iq, k) = synth_signal(n, fs, off, &sig, seed);
            (sig.keyed, iq, k)
        })).collect();
        let osc = &osc;
        let mut keyed_slices = keyed.chunks_mut(2 * slice.max(1));
        for (idx, b) in base.chunks_mut(2 * slice.max(1)).enumerate() {
            let kslice = if any_keyed { keyed_slices.next() } else { None };
            sc.spawn(move || {
                let start = idx * slice;
                let mut kslice = kslice;
                for sig in osc {
                    match (&mut kslice, sig.keyed) {
                        (Some(k), true) => add_oscillator(k, start, fs, sig.freq_hz, sig),
                        _ => add_oscillator(b, start, fs, sig.freq_hz, sig),
                    }
                }
            });
        }
        jobs.into_iter().map(|j| j.join().expect("render thread")).collect()
    });
    for (is_keyed, iq, k) in synthesized {
        let acc = if is_keyed { &mut keyed } else { &mut base };
        for (o, &v) in acc.iter_mut().zip(&iq) {
            *o += v as f32 * k;
        }
    }
    (to_i16(&base), any_keyed.then(|| to_i16(&keyed)))
}

/// Renderings kept (each up to ~16 MB at 20 MS/s).
const RENDERS_KEPT: usize = 4;

/// What a rendering depends on: rate, centre, baseband filter and the
/// test switches that change the world.
type RenderKey = (u32, u64, u32, u32, u8);

fn render_key(rate: u32, centre: f64, bb_filter: u32) -> RenderKey {
    #[cfg(test)]
    let flags = WEAK_LINES.load(Ordering::Relaxed) as u8 | (CONTENT_SCENE.load(Ordering::Relaxed) as u8) << 1;
    #[cfg(not(test))]
    let flags = 0;
    (rate, centre.to_bits(), bb_filter, STRONG_FM_TONE_HZ.load(Ordering::Relaxed), flags)
}

fn noise_loop(n: usize) -> Vec<i16> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let k = NOISE_RMS as f32 * 128.0 * SCALE;
    (0..2 * n).map(|_| (rng.gauss() * k).round().clamp(-32767.0, 32767.0) as i16).collect()
}

/// One cached rendering: its key, base and keyed waveforms.
type Render = (RenderKey, std::sync::Arc<Vec<i16>>, Option<std::sync::Arc<Vec<i16>>>);

pub struct SimSource {
    rate: u32,
    centre: f64,
    n: usize,
    base: std::sync::Arc<Vec<i16>>,
    keyed: Option<std::sync::Arc<Vec<i16>>>,
    /// The last few renderings (a re-observation goes back and forth
    /// between two tunings): key, base, keyed.
    renders: std::collections::VecDeque<Render>,
    noise: Vec<i16>,
    lcg: u32,
    /// Output block (reused).
    out: Vec<i8>,
    pos: usize,
    block: usize,
    start: Instant,
    /// Complex samples handed out (or skipped) since `start`.
    sent: u64,
    dropped: u64,
    gain_db: f64,
    /// LNA, VGA, AMP.
    gains: (u8, u8, bool),
    small_blocks: bool,
    /// Baseband filter as set (`0` = automatic), see [`filter_width`].
    bb_filter: u32,
    /// Test hook: report a stall once this instant is reached.
    forced_stall: Option<Instant>,
    /// Test knob (`ETERE_SIM_IMPULSES=<retunes>,<counts at 36 dB>`): after
    /// that many retunes, one impulse every `IMPULSE_EVERY` components,
    /// scaled by the gains like a real input (exercises clipped amplifier
    /// probes: Auto's survey makes 3 retunes and comes back with a 4th).
    impulses: Option<(u32, f32)>,
    /// Carrier phase of the live FM voice.
    voice_phase: f64,
    /// The WFM station with RDS.
    wfm: Option<Box<LiveWfm>>,
    retunes: u32,
    /// The loops must be rendered again before the next block.
    dirty: bool,
    /// Time base of the keying schedule.
    created: Instant,
    watch: Option<watch::SimWatch>,
    #[cfg(test)]
    dmr: Option<dmr::SimDmr>,
    #[cfg(test)]
    tlm: Option<Box<tlm::SimTlm>>,
}

impl SimSource {
    pub fn with_gains(rate: u32, centre_hz: u64, lna: u8, vga: u8, amp: bool) -> SimSource {
        let mut s = SimSource::new(rate, centre_hz, 0.0);
        s.gains = (lna, vga, amp);
        s.update_gain();
        s
    }

    pub fn new(rate: u32, centre_hz: u64, gain_db: f64) -> SimSource {
        let mut s = SimSource {
            rate,
            centre: crate::freqcorr::sim_centre(centre_hz),
            n: 0,
            base: Default::default(),
            keyed: None,
            renders: Default::default(),
            noise: Vec::new(),
            lcg: 0x1234_5678,
            out: Vec::with_capacity(262_144),
            pos: 0,
            block: block_bytes(rate),
            start: Instant::now(),
            sent: 0,
            dropped: 0,
            gain_db,
            gains: (16, 20, false),
            bb_filter: 0,
            small_blocks: false,
            forced_stall: None,
            impulses: std::env::var("ETERE_SIM_IMPULSES").ok().and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            }),
            retunes: 0,
            dirty: false,
            voice_phase: 0.0,
            wfm: LiveWfm::new().map(Box::new),
            created: Instant::now(),
            watch: None,
            #[cfg(test)]
            dmr: None,
            #[cfg(test)]
            tlm: None,
        };
        s.build();
        s
    }

    /// Marks the loops stale: they are rendered once, at the next block, so
    /// a sequence of commands (rate, filter, centre) costs one rendering.
    fn rebuild(&mut self, _new_rate: bool) {
        self.dirty = true;
    }

    fn build(&mut self) {
        self.dirty = false;
        let n = (self.rate as f64 * LOOP_SECONDS).round() as usize;
        if self.noise.len() != 2 * n {
            self.n = n;
            self.noise = Vec::new();
            self.noise = noise_loop(n);
        }
        let key = render_key(self.rate, self.centre, self.bb_filter);
        if let Some(i) = self.renders.iter().position(|r| r.0 == key) {
            let r = self.renders.remove(i).expect("cached rendering");
            self.base = r.1.clone();
            self.keyed = r.2.clone();
            self.renders.push_back(r);
        } else {
            self.base = Default::default();
            self.keyed = None;
            while self.renders.len() >= RENDERS_KEPT {
                self.renders.pop_front();
            }
            let (b, k) = render(self.rate as f64, self.centre, filter_width(self.bb_filter, self.rate), n);
            self.base = std::sync::Arc::new(b);
            self.keyed = k.map(std::sync::Arc::new);
            self.renders.push_back((key, self.base.clone(), self.keyed.clone()));
        }
        if watch::enabled() {
            self.watch.get_or_insert_with(Default::default).render(self.rate as f64, self.centre, n);
        }
        #[cfg(test)]
        if dmr::enabled() {
            self.dmr.get_or_insert_with(Default::default).render(self.rate as f64, self.centre, self.bb_filter, self.rate);
        }
        #[cfg(test)]
        if tlm::enabled() {
            self.tlm.get_or_insert_with(Default::default).render(self.rate as f64, self.centre, self.bb_filter, self.rate);
        }
        self.pos %= 2 * n;
        // Rendering takes time: restart the real-time clock so it is not
        // mistaken for the consumer falling behind.
        self.start = Instant::now();
        self.sent = 0;
    }

    /// Baseband filter: `0` = automatic; a manual value survives a rate
    /// change only if still allowed (as the hardware source does).
    pub fn set_baseband_filter(&mut self, hz: u32) {
        let f = crate::config::sanitize_filter(hz, self.rate);
        if f != self.bb_filter {
            self.bb_filter = f;
            self.rebuild(false);
        }
    }

    pub fn set_sample_rate(&mut self, rate: u32) {
        if rate != self.rate {
            self.rate = rate;
            self.bb_filter = crate::config::sanitize_filter(self.bb_filter, rate);
            self.block = if self.small_blocks { SCAN_BLOCK } else { block_bytes(rate) };
            self.rebuild(true);
        }
        self.pos = 0;
        self.start = Instant::now();
        self.sent = 0;
    }

    /// Retunes: the next block contains the signals of the new band.
    pub fn set_frequency(&mut self, hz: u64) {
        let centre = crate::freqcorr::sim_centre(hz);
        if centre != self.centre {
            self.retunes += 1;
            self.centre = centre;
            self.rebuild(false);
        }
    }

    /// Total front-end gain, dB (LNA + VGA + 11 dB with AMP).
    #[cfg(test)]
    pub fn set_gain_db(&mut self, db: f64) {
        self.gain_db = db;
    }

    pub fn set_lna(&mut self, db: u8) {
        self.gains.0 = db;
        self.update_gain();
    }

    pub fn set_vga(&mut self, db: u8) {
        self.gains.1 = db;
        self.update_gain();
    }

    pub fn set_amp(&mut self, on: bool) {
        self.gains.2 = on;
        self.update_gain();
    }

    fn update_gain(&mut self) {
        let (l, v, a) = self.gains;
        self.gain_db = l as f64 + v as f64 + if a { AMP_GAIN_DB } else { 0.0 };
    }

    /// Smaller blocks while scanning (fine-grained discarding after retunes).
    pub fn set_small_blocks(&mut self, on: bool) {
        self.small_blocks = on;
        self.block = if on { SCAN_BLOCK } else { block_bytes(self.rate) };
    }

    pub fn block_bytes(&self) -> usize {
        self.block
    }

    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    fn due(&self) -> Instant {
        self.start + Duration::from_secs_f64(self.sent as f64 / self.rate as f64)
    }

    fn advance(&mut self, bytes: usize) {
        self.pos = (self.pos + bytes) % self.base.len();
        self.sent += (bytes / 2) as u64;
    }

    /// Returns the next block once it is due in real time.
    /// Adds the quiet-then-loud FM voice (see `VOICE_HZ`) to the block just
    /// converted, generated live so its deviation can change with time.
    fn add_voice(&mut self, len: usize, g: f32, conv: &impl Fn(f32, f32) -> i8) {
        let off = VOICE_HZ - self.centre;
        let fs = self.rate as f64;
        if off.abs() >= fs * 0.45 {
            return;
        }
        let amp = (VOICE_LEVEL * 128.0 * SCALE as f64) as f32 * g;
        let n = len / 2;
        let mut j = 0;
        while j < n {
            // Audio and deviation held for VOICE_STEP samples; the carrier
            // phase advances exactly.
            let t = (self.sent + j as u64) as f64 / fs;
            let dev = voice_deviation(t);
            let a = voice_audio(t);
            let w = 2.0 * std::f64::consts::PI * (off + dev * a) / fs;
            let m = VOICE_STEP.min(n - j);
            for k in 0..m {
                let ph = self.voice_phase + w * k as f64;
                let (s, c) = ph.sin_cos();
                let i = 2 * (j + k);
                let vi = self.out[i] as f32 + amp * c as f32;
                let vq = self.out[i + 1] as f32 + amp * s as f32;
                self.out[i] = conv(vi, 0.0);
                self.out[i + 1] = conv(vq, 0.0);
            }
            self.voice_phase = (self.voice_phase + w * m as f64).rem_euclid(2.0 * std::f64::consts::PI);
            j += m;
        }
    }

    /// The content scene's speech AM station (see [`CONTENT_SCENE`]), added
    /// to the block just converted, received through the same front-end
    /// model as the looped signals; its audio follows the stream time.
    #[cfg(test)]
    fn add_content_speech(&mut self, len: usize, g: f32, conv: &impl Fn(f32, f32) -> i8) {
        let fs = self.rate as f64;
        let Some((off, gain)) = received_offset(CONTENT_SPEECH_HZ - self.centre, fs, filter_width(self.bb_filter, self.rate)) else { return };
        if off.abs() >= fs * 0.5 {
            return;
        }
        let audio = content_speech();
        let depth: f64 = 0.8;
        let amp = (CONTENT_SPEECH_LEVEL * gain * 128.0 * SCALE as f64 / (1.0 + depth * depth / 8.0).sqrt()) as f32 * g;
        let w = 2.0 * std::f64::consts::PI * off / fs;
        let t0 = self.sent as f64;
        let ph0 = w * t0;
        let (mut cr, mut ci) = (ph0.cos(), ph0.sin());
        let (sr, si) = (w.cos(), w.sin());
        let step = CONTENT_SPEECH_RATE / fs;
        for j in 0..len / 2 {
            let k = (((t0 + j as f64) * step) as usize) % audio.len();
            let m = amp * (1.0 + depth as f32 * audio[k]);
            let i = 2 * j;
            self.out[i] = conv(self.out[i] as f32 + m * cr as f32, 0.0);
            self.out[i + 1] = conv(self.out[i + 1] as f32 + m * ci as f32, 0.0);
            let nr = cr * sr - ci * si;
            ci = cr * si + ci * sr;
            cr = nr;
            if j % 1024 == 1023 {
                let r = (cr * cr + ci * ci).sqrt();
                cr /= r;
                ci /= r;
            }
        }
    }

    /// Test hook: the next recv() after the given delay reports a stall (once).
    pub fn force_stall(&mut self, after: Duration) {
        self.forced_stall = Some(Instant::now() + after);
    }

    pub fn recv(&mut self, timeout: Duration) -> Result<&[i8], SourceError> {
        if self.dirty {
            self.build();
        }
        let now = Instant::now();
        if self.forced_stall.is_some_and(|t| now >= t) {
            self.forced_stall = None;
            return Err(SourceError::Stalled);
        }
        let due = self.due();
        if due > now {
            let wait = due - now;
            if wait > timeout {
                std::thread::sleep(timeout);
                return Err(SourceError::Timeout);
            }
            std::thread::sleep(wait);
        } else if now - due > MAX_LAG {
            // Too late: skip ahead like a full USB queue would.
            let behind = ((now - due).as_secs_f64() * self.rate as f64) as usize * 2;
            let blocks = behind / self.block;
            if blocks > 0 {
                self.dropped += blocks as u64;
                for _ in 0..blocks {
                    self.advance(self.block.min(self.base.len() - self.pos));
                }
            }
        }
        let len = self.block.min(self.base.len() - self.pos);
        let pos = self.pos;
        let on = keyed_on(self.created.elapsed().as_secs_f64());
        let g = (10f64.powf((self.gain_db - REF_GAIN_DB) / 20.0) / SCALE as f64) as f32;
        self.out.clear();
        self.out.resize(len, 0);
        let base = &self.base[pos..pos + len];
        let noise = &self.noise[pos..pos + len];
        // Converter noise from a running LCG (a repeating table would show
        // up as spectral lines). Triangular, scaled to ADC_NOISE_COUNTS rms.
        let mut x = self.lcg;
        let mut dither = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let a = (x >> 16) as u16 as f32;
            let b = (x & 0xffff) as u16 as f32;
            (a + b - 65_535.0) * (ADC_NOISE_COUNTS * 1.4697 / 65_536.0)
        };
        let conv = |v: f32, d: f32| (v + d).round().clamp(-128.0, 127.0) as i8;
        match (&self.keyed, on) {
            (Some(k), true) => {
                let k = &k[pos..pos + len];
                for (i, o) in self.out.iter_mut().enumerate() {
                    let v = (base[i] as f32 + noise[i] as f32 + k[i] as f32) * g;
                    *o = conv(v, dither());
                }
            }
            _ => {
                for (i, o) in self.out.iter_mut().enumerate() {
                    let v = (base[i] as f32 + noise[i] as f32) * g;
                    *o = conv(v, dither());
                }
            }
        }
        self.lcg = x;
        if let Some(w) = self.watch.as_mut() {
            w.add(&mut self.out, &self.noise[pos..pos + len], pos, g);
        }
        #[cfg(test)]
        if let Some(d) = self.dmr.as_mut() {
            d.add(&mut self.out, g, SCALE);
        }
        #[cfg(test)]
        if let Some(d) = self.tlm.as_mut() {
            d.add(&mut self.out, g, SCALE);
        }
        self.add_voice(len, g, &conv);
        #[cfg(test)]
        if CONTENT_SCENE.load(Ordering::Relaxed) {
            self.add_content_speech(len, g, &conv);
        }
        if let Some(w) = self.wfm.as_mut() {
            let off = WFM_FREQ_HZ - self.centre;
            let fs = self.rate as f64;
            if off.abs() < fs * 0.5 {
                w.add(&mut self.out, fs, off, g);
            }
        }
        if let Some((t0, a)) = self.impulses {
            if self.retunes >= t0 {
                let v = a * SCALE * g;
                for i in (0..self.out.len()).step_by(IMPULSE_EVERY) {
                    self.out[i] = conv(v, 0.0);
                }
            }
        }
        self.advance(len);
        Ok(&self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak_hz(sim: &mut SimSource, rate: u32, centre: f64) -> f64 {
        let mut sp = etere_dsp::Spectrum::new(8192, etere_dsp::Window::BlackmanHarris);
        let mut out = Vec::new();
        let b = sim.recv(Duration::from_secs(1)).unwrap().to_vec();
        sp.compute(&b, &mut out);
        let (k, _) = out.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        centre + (k as f64 - 4096.0) * rate as f64 / 8192.0
    }

    #[test]
    fn world_is_at_absolute_frequencies() {
        let rate = 2_000_000;
        let mut sim = SimSource::new(rate, 100_000_000, REF_GAIN_DB);
        let f = peak_hz(&mut sim, rate, 100e6);
        assert!((f - PEAK_FREQ_HZ).abs() < 500.0, "{f}");
        // Retune: the same carrier now appears at another offset.
        sim.set_frequency(99_300_000);
        let f = peak_hz(&mut sim, rate, 99.3e6);
        assert!((f - PEAK_FREQ_HZ).abs() < 500.0, "{f}");
    }

    #[test]
    fn gain_model_clips_and_floors() {
        let rate = 2_000_000;
        let mut meter = etere_dsp::AdcMeter::new();
        let mut sim = SimSource::new(rate, 100_000_000, 0.0);
        meter.process(sim.recv(Duration::from_secs(1)).unwrap());
        let low = meter.reading();
        assert_eq!(low.clip_fraction, 0.0);
        meter.reset();
        sim.set_gain_db(102.0);
        meter.process(sim.recv(Duration::from_secs(1)).unwrap());
        let high = meter.reading();
        assert!(high.clip_fraction > 0.01, "{high:?}");
        assert!(high.rms_dbfs > low.rms_dbfs + 30.0);
    }

    /// Averaged spectrum (dBFS per bin) of `frames` FFTs of `fft` points.
    fn averaged_db(sim: &mut SimSource, fft: usize, frames: usize) -> Vec<f32> {
        let mut sp = etere_dsp::Spectrum::new(fft, etere_dsp::Window::BlackmanHarris);
        let (mut out, mut acc) = (Vec::new(), vec![0f64; fft]);
        let mut buf: Vec<i8> = Vec::new();
        let mut got = 0;
        while got < frames {
            buf.extend_from_slice(sim.recv(Duration::from_secs(1)).unwrap());
            while buf.len() >= 2 * fft && got < frames {
                sp.compute(&buf[..2 * fft], &mut out);
                for (a, &v) in acc.iter_mut().zip(&out) {
                    *a += 10f64.powf(v as f64 / 10.0);
                }
                buf.drain(..2 * fft);
                got += 1;
            }
        }
        acc.iter().map(|&p| (10.0 * (p / frames as f64).log10()) as f32).collect()
    }

    /// Highest bin within `tol` Hz of `f`, dB over the median bin.
    fn over_floor(db: &[f32], rate: f64, centre: f64, f: f64, tol: f64) -> f32 {
        let n = db.len();
        let bin = rate / n as f64;
        let k = n as f64 / 2.0 + (f - centre) / bin;
        let (a, b) = ((k - tol / bin) as usize, (k + tol / bin) as usize);
        let mut s = db.to_vec();
        s.sort_by(f32::total_cmp);
        db[a..=b].iter().copied().fold(f32::MIN, f32::max) - s[n / 2]
    }

    /// The strong FM stations alias 20 MHz up at 20 MS/s (the user's scan:
    /// 127.00, 127.90 MHz), at least 25 dB over the floor as the scan's FFT
    /// sees them; at 8 MS/s they fall outside the first fold and nothing is
    /// there.
    #[test]
    fn strong_fm_aliases_in_the_airband() {
        let _g = WORLD_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let fft = 32_768;
        let rate = 20_000_000;
        let centre = 121_750_000.0;
        let mut sim = SimSource::new(rate, centre as u64, REF_GAIN_DB);
        let db = averaged_db(&mut sim, fft, 16);
        for f in STRONG_FM_HZ {
            let a = over_floor(&db, rate as f64, centre, f + rate as f64, 100_000.0);
            eprintln!("alias of {:.1} MHz at {:.1} MHz: {a:+.1} dB over the floor", f / 1e6, (f + rate as f64) / 1e6);
            assert!(a >= 25.0, "{f}: {a}");
        }
        // The real steady airband channels are in band as themselves.
        for f in [126_000_000.0, AIR_STEADY_HZ] {
            if (f - centre).abs() < rate as f64 * 0.45 {
                assert!(over_floor(&db, rate as f64, centre, f, 2_000.0) >= 15.0, "{f}");
            }
        }
        let rate = 8_000_000;
        let centre = 125_500_000.0;
        let mut sim = SimSource::new(rate, centre as u64, REF_GAIN_DB);
        let db = averaged_db(&mut sim, fft, 16);
        for f in STRONG_FM_HZ {
            let a = over_floor(&db, rate as f64, centre, f + 20e6, 100_000.0);
            assert!(a < 6.0, "{f}: {a}");
        }
    }

    /// The weak lines of the test scene, seen as a re-observation sees them
    /// (12.5 MS/s, narrow filter, line 0.5 MHz from the centre).
    #[test]
    fn weak_lines_level() {
        let _g = WORLD_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        WEAK_LINES.store(true, Ordering::Relaxed);
        let fft = 32_768;
        let rate = 12_500_000;
        let f = weak_lines_hz()[8];
        let centre = f - 500_000.0;
        let mut sim = SimSource::new(rate, centre as u64, REF_GAIN_DB);
        sim.set_baseband_filter(1_750_000);
        let db = averaged_db(&mut sim, fft, 16);
        WEAK_LINES.store(false, Ordering::Relaxed);
        // Over the passband's median (the stopband would pull the median
        // of the whole spectrum down), as the scan's checks measure it.
        let bin = rate as f64 / fft as f64;
        let h = (600_000.0 / bin) as usize;
        let mut pass = db[fft / 2 - h..fft / 2 + h].to_vec();
        pass.sort_by(f32::total_cmp);
        let floor = pass[pass.len() / 2];
        let k = fft / 2 + (500_000.0 / bin).round() as usize;
        let a = db[k - 3..=k + 3].iter().copied().fold(f32::MIN, f32::max) - floor;
        eprintln!("weak line at {:.4} MHz: {a:+.1} dB over the floor", f / 1e6);
        assert!((7.0..=11.0).contains(&a), "{a}");
    }

    #[test]
    fn alias_folding() {
        let fs = 20e6;
        let w = 15e6;
        // Inside the filter: as is.
        assert_eq!(received_offset(3e6, fs, w), Some((3e6, 1.0)));
        // 107.9 MHz seen from 121.75 MHz: folded to +6.15 MHz, ~27 dB down.
        let (o, g) = received_offset(-13.85e6, fs, w).unwrap();
        assert!((o - 6.15e6).abs() < 1e-3);
        let db = -20.0 * g.log10();
        assert!((db - 26.6).abs() < 0.1, "{db}");
        // One octave beyond the edge: 30 dB, in band.
        let (o, g) = received_offset(15e6, 40e6, w).unwrap();
        assert!(o == 15e6 && (-20.0 * g.log10() - 30.0).abs() < 1e-9);
        // Capped at 80 dB.
        let g = received_offset(-12e6, 12.5e6, 1.75e6).unwrap().1;
        assert!((-20.0 * g.log10() - FILTER_MAX_DB).abs() < 1e-9);
        assert_eq!(received_offset(31e6, fs, w), None);
        assert_eq!(filter_width(0, 20_000_000), 15e6);
        assert_eq!(filter_width(1_750_000, 12_500_000), 1.75e6);
    }

    #[test]
    fn keying_schedule() {
        assert!(!keyed_on(0.0));
        assert!(!keyed_on(3.9));
        assert!(keyed_on(4.0));
        assert!(keyed_on(6.9));
        assert!(!keyed_on(7.1));
        assert!(keyed_on(14.5));
    }
}

