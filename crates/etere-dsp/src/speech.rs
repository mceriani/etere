//! Speech evidence in demodulated audio, accumulated over the short
//! snapshots of one scan row.
//!
//! The rule is the one of an independent judge kept outside this repository
//! (pitch + syllabic evidence):
//!
//! - frames of 40 ms every 10 ms; energy of the 300-3000 Hz band; normalised
//!   autocorrelation of the 300-1000 Hz band (corrected for the overlap),
//!   pitch searched between 80 and 400 Hz;
//! - a frame is voiced when its autocorrelation peak exceeds 0.6 and its
//!   energy is within 20 dB of the loud frames (95th percentile);
//! - not voiced, whatever its autocorrelation, when the signal repeats as well
//!   after a period shorter than any fundamental or first formant (a tone
//!   above 1050 Hz: the mark of a 1200 baud modem, a selective call). What the
//!   filter leaves of such a tone peaks at every multiple of its period, and
//!   the "pitch" jumps between them. This is not in the judge;
//! - over all the frames seen: voiced fraction, standard deviation of the
//!   pitch of the voiced frames (0 with five or fewer), spread of the frame
//!   energy (90th minus 10th percentile, dB);
//! - speech when at least 1 s has been analysed, the voiced fraction is
//!   within 8-85 %, the pitch varies by at least 6 Hz and the energy spread
//!   is at least 6 dB. Once declared, speech stays.
//!
//! The band filters are 4th-order Butterworth band-passes (as the judge's
//! `butter(4, ..., 'band')`), designed by the bilinear transform with
//! pre-warped edges. Each snapshot is filtered from rest; the first
//! [`SpeechMeter::warmup`] samples (filter start-up) are not analysed.

use std::f64::consts::PI;

use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};

/// Frame length and hop, seconds.
const FRAME_S: f64 = 0.040;
const HOP_S: f64 = 0.010;
/// Band of the frame energy, Hz.
const BAND_LO_HZ: f64 = 300.0;
const BAND_HI_HZ: f64 = 3000.0;
/// Band of the pitch autocorrelation, Hz.
const PITCH_BAND_HI_HZ: f64 = 1000.0;
/// Pitch search range, Hz.
const PITCH_MIN_HZ: f64 = 80.0;
const PITCH_MAX_HZ: f64 = 400.0;
/// Butterworth prototype order of the band filters.
const ORDER: usize = 4;
/// Voiced frame: normalised autocorrelation peak above this, energy within
/// [`LOUD_RANGE_DB`] of the [`LOUD_PERCENTILE`] of the frame energies.
const VOICED_R: f32 = 0.6;
const LOUD_RANGE_DB: f32 = 20.0;
/// Tone frame: between the periods of these frequencies the autocorrelation
/// comes back, from below zero, to this fraction of its peak in the pitch
/// range (measured: 0.99 of the voiced frames of a 1200 Hz mark, 0.00-0.05 of
/// those of voices).
const TONE_MIN_HZ: f64 = 1050.0;
const TONE_MAX_HZ: f64 = 3000.0;
const TONE_R: f32 = 0.8;
const LOUD_PERCENTILE: f32 = 95.0;
/// Verdict thresholds (see the module documentation).
pub const MIN_SECONDS: f32 = 1.0;
/// Audio analysed without speech after which a row is given up (decided
/// by the design: "parlato non rilevato (20,0 s analizzati)"); this also
/// bounds the frames stored per row.
pub const MAX_SECONDS: f32 = 20.0;
const MIN_VOICED: f32 = 0.08;
const MAX_VOICED: f32 = 0.85;
const MIN_PITCH_SD_HZ: f32 = 6.0;
const MIN_ENERGY_SPREAD_DB: f32 = 6.0;
/// Voiced frames needed before the pitch spread counts (the judge's).
const MIN_PITCH_FRAMES: usize = 6;
/// Filter start-up skipped at the start of every snapshot: the impulse
/// response of the narrower (pitch) filter must have decayed this far below
/// its peak (dB).
const WARMUP_DECAY_DB: f64 = 40.0;

/// One analysed frame.
#[derive(Clone, Copy, Debug)]
struct Frame {
    energy_db: f32,
    /// Normalised autocorrelation peak and its pitch, Hz.
    r: f32,
    pitch: f32,
}

/// Summary of the evidence so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeechStats {
    pub frames: usize,
    /// Audio analysed, seconds.
    pub seconds: f32,
    /// 0..1.
    pub voiced_fraction: f32,
    pub pitch_sd_hz: f32,
    pub energy_spread_db: f32,
    /// The verdict (sticky: once true, stays).
    pub speech: bool,
}

/// Evidence accumulated over the snapshots of one row.
#[derive(Clone, Debug, Default)]
pub struct SpeechEvidence {
    frames: Vec<Frame>,
    seconds: f32,
    speech: bool,
    stats: SpeechStats,
}

impl SpeechEvidence {
    pub fn is_speech(&self) -> bool {
        self.speech
    }

    pub fn seconds(&self) -> f32 {
        self.seconds
    }

    /// Nothing more to analyse: speech found, or [`MAX_SECONDS`] without.
    pub fn finished(&self) -> bool {
        self.speech || self.seconds >= MAX_SECONDS
    }

    pub fn stats(&self) -> SpeechStats {
        self.stats
    }

    /// Recomputes the statistics and the (sticky) verdict.
    fn update(&mut self) {
        let mut s = stats(&self.frames);
        s.seconds = self.seconds;
        let speech = s.seconds >= MIN_SECONDS
            && (MIN_VOICED..=MAX_VOICED).contains(&s.voiced_fraction)
            && s.pitch_sd_hz >= MIN_PITCH_SD_HZ
            && s.energy_spread_db >= MIN_ENERGY_SPREAD_DB;
        self.speech |= speech;
        s.speech = self.speech;
        self.stats = s;
        if self.finished() {
            // The verdict is final: the frames are no longer needed.
            self.frames = Vec::new();
        }
    }
}

fn stats(frames: &[Frame]) -> SpeechStats {
    let n = frames.len();
    if n == 0 {
        return SpeechStats::default();
    }
    let mut e: Vec<f32> = frames.iter().map(|f| f.energy_db).collect();
    e.sort_by(|a, b| a.total_cmp(b));
    let top = percentile(&e, LOUD_PERCENTILE);
    let voiced: Vec<f32> = frames.iter().filter(|f| f.energy_db > top - LOUD_RANGE_DB && f.r > VOICED_R).map(|f| f.pitch).collect();
    let pitch_sd = if voiced.len() >= MIN_PITCH_FRAMES {
        let m = voiced.iter().map(|&v| v as f64).sum::<f64>() / voiced.len() as f64;
        (voiced.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / voiced.len() as f64).sqrt() as f32
    } else {
        0.0
    };
    SpeechStats {
        frames: n,
        seconds: 0.0,
        voiced_fraction: voiced.len() as f32 / n as f32,
        pitch_sd_hz: pitch_sd,
        energy_spread_db: percentile(&e, 90.0) - percentile(&e, 10.0),
        speech: false,
    }
}

/// Percentile of sorted data, linear interpolation (numpy's default).
fn percentile(sorted: &[f32], p: f32) -> f32 {
    let pos = (p as f64 / 100.0) * (sorted.len() - 1) as f64;
    let i = pos.floor() as usize;
    let f = (pos - i as f64) as f32;
    if i + 1 < sorted.len() {
        sorted[i] + f * (sorted[i + 1] - sorted[i])
    } else {
        sorted[i]
    }
}

/// A cascade of second-order sections (b0, b1, b2, a1, a2), transposed
/// direct form II.
#[derive(Clone, Debug)]
struct Sos {
    c: Vec<[f64; 5]>,
}

impl Sos {
    /// Butterworth band-pass of prototype order [`ORDER`], edges in Hz,
    /// unity gain at the centre (scipy `butter(ORDER, [lo, hi], 'band')`).
    fn butter_bandpass(lo: f64, hi: f64, rate: f64) -> Sos {
        let fs2 = 2.0 * rate;
        // Pre-warped analogue edges.
        let w1 = fs2 * (PI * lo / rate).tan();
        let w2 = fs2 * (PI * hi / rate).tan();
        let w0 = (w1 * w2).sqrt();
        let bw = w2 - w1;
        let mut c = Vec::with_capacity(ORDER);
        // Prototype poles in the upper half plane; each gives one band-pass
        // pole pair in the upper half plane, each with its conjugate a section.
        for k in 0..ORDER {
            let th = PI * (2 * k + ORDER + 1) as f64 / (2 * ORDER) as f64;
            let p = Complex64::new(th.cos(), th.sin());
            if p.im < 0.0 {
                continue;
            }
            let half = p * (bw / 2.0);
            let d = (half * half - w0 * w0).sqrt();
            for ps in [half + d, half - d] {
                // Both roots are taken with their conjugates: pick the one in
                // the upper half plane (its conjugate is the section's pair).
                let ps = if ps.im < 0.0 { ps.conj() } else { ps };
                let z = (fs2 + ps) / (fs2 - ps);
                // Zeros at z = 1 and z = -1 (band-pass: s = 0 and s = inf).
                c.push([1.0, 0.0, -1.0, -2.0 * z.re, z.norm_sqr()]);
            }
        }
        let mut sos = Sos { c };
        // Unity gain at the digital image of the analogue centre.
        let wd = 2.0 * (w0 / fs2).atan();
        let g = sos.response(wd);
        let n = sos.c.len() as f64;
        let s = (1.0 / g).powf(1.0 / n);
        for sec in &mut sos.c {
            sec[0] *= s;
            sec[2] *= s;
        }
        sos
    }

    fn response(&self, w: f64) -> f64 {
        let z1 = Complex64::from_polar(1.0, -w);
        let z2 = z1 * z1;
        self.c.iter().map(|s| ((s[0] + s[1] * z1 + s[2] * z2) / (1.0 + s[3] * z1 + s[4] * z2)).norm()).product()
    }

    /// Filters `x` from rest into `y`.
    fn run(&self, x: &[f32], y: &mut Vec<f32>) {
        let mut buf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        for s in &self.c {
            let (mut z1, mut z2) = (0.0f64, 0.0f64);
            for v in &mut buf {
                let xi = *v;
                let yi = s[0] * xi + z1;
                z1 = s[1] * xi - s[3] * yi + z2;
                z2 = s[2] * xi - s[4] * yi;
                *v = yi;
            }
        }
        y.clear();
        y.extend(buf.iter().map(|&v| v as f32));
    }
}

/// Frame analyser for one audio rate. Construct once, reuse.
pub struct SpeechMeter {
    rate: f64,
    band: Sos,
    pitch: Sos,
    n: usize,
    hop: usize,
    lmin: usize,
    lmax: usize,
    /// Lags of the tones above the voice's range.
    tone_min: usize,
    tone_max: usize,
    warmup: usize,
    /// Autocorrelation by FFT (size >= 2n, no circular wrap), two real
    /// frames per complex transform.
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    buf: Vec<Complex32>,
    spec: Vec<Complex32>,
    scratch: Vec<Complex32>,
    v: Vec<f32>,
    lo: Vec<f32>,
}

impl SpeechMeter {
    /// `rate`: audio rate, Hz (above 2 * 3000 Hz). The judge works at
    /// 48 kHz; lower rates shift its verdict on borderline signals (the
    /// autocorrelation grid and the filters' skirts change).
    pub fn new(rate: f64) -> SpeechMeter {
        assert!(rate > 2.0 * BAND_HI_HZ, "audio rate too low for the speech band");
        let band = Sos::butter_bandpass(BAND_LO_HZ, BAND_HI_HZ, rate);
        let pitch = Sos::butter_bandpass(BAND_LO_HZ, PITCH_BAND_HI_HZ, rate);
        let warmup = settling(&pitch, rate).max(settling(&band, rate));
        let n = (FRAME_S * rate) as usize;
        let size = (2 * n).next_power_of_two();
        let mut planner = FftPlanner::new();
        let fwd = planner.plan_fft_forward(size);
        let inv = planner.plan_fft_inverse(size);
        let scratch = vec![Complex32::new(0.0, 0.0); fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len())];
        SpeechMeter {
            rate,
            band,
            pitch,
            n,
            hop: (HOP_S * rate) as usize,
            lmin: (rate / PITCH_MAX_HZ) as usize,
            lmax: (rate / PITCH_MIN_HZ) as usize,
            tone_min: (rate / TONE_MAX_HZ).ceil() as usize,
            tone_max: (rate / TONE_MIN_HZ) as usize,
            warmup,
            fwd,
            inv,
            buf: vec![Complex32::new(0.0, 0.0); size],
            spec: vec![Complex32::new(0.0, 0.0); size],
            scratch,
            v: Vec::new(),
            lo: Vec::new(),
        }
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Samples skipped at the start of every piece (filter start-up).
    pub fn warmup(&self) -> usize {
        self.warmup
    }

    /// Analyses one snapshot's audio (filtered from rest) and adds its
    /// frames to `ev`, then updates the verdict.
    pub fn analyse(&mut self, audio: &[f32], ev: &mut SpeechEvidence) {
        let n = self.n;
        if audio.len() <= self.warmup + n {
            return;
        }
        let mut v = std::mem::take(&mut self.v);
        let mut lo = std::mem::take(&mut self.lo);
        self.band.run(audio, &mut v);
        self.pitch.run(audio, &mut lo);
        let v_use = &v[self.warmup..];
        let lo_use = &lo[self.warmup..];
        // Frame starts as the judge's range(0, len - N, H).
        let starts: Vec<usize> = (0..v_use.len() - n).step_by(self.hop).collect();
        for pair in starts.chunks(2) {
            let b = pair.get(1).map(|&s| &lo_use[s..s + n]);
            let pr = self.pitch_pair(&lo_use[pair[0]..pair[0] + n], b);
            for (k, &s) in pair.iter().enumerate() {
                let e = v_use[s..s + n].iter().map(|&x| x as f64 * x as f64).sum::<f64>() / n as f64;
                let energy_db = (10.0 * (e + 1e-12).log10()) as f32;
                ev.frames.push(Frame { energy_db, r: pr[k].0, pitch: pr[k].1 });
            }
        }
        ev.seconds += (audio.len() - self.warmup) as f32 / self.rate as f32;
        self.v = v;
        self.lo = lo;
        ev.update();
    }

    /// Normalised autocorrelation peak in the pitch range (corrected for
    /// the overlap; 0 in a tone frame, see [`TONE_R`]) and its pitch, for frame `a` and the optional frame
    /// `b`, by one complex FFT (a in the real part, b in the imaginary).
    fn pitch_pair(&mut self, a: &[f32], b: Option<&[f32]>) -> [(f32, f32); 2] {
        let n = a.len();
        let mean = |x: &[f32]| x.iter().map(|&v| v as f64).sum::<f64>() as f32 / x.len() as f32;
        let ma = mean(a);
        let mb = b.map_or(0.0, mean);
        let size = self.buf.len();
        for (i, z) in self.buf.iter_mut().enumerate() {
            *z = if i < n { Complex32::new(a[i] - ma, b.map_or(0.0, |b| b[i] - mb)) } else { Complex32::new(0.0, 0.0) };
        }
        self.fwd.process_with_scratch(&mut self.buf, &mut self.scratch);
        // |A|^2 + j |B|^2 from Z = A + jB: A = (Z[k] + Z*[-k]) / 2,
        // B = (Z[k] - Z*[-k]) / 2j. Both power spectra are real and even, so
        // the inverse gives ac_a in the real part and ac_b in the imaginary.
        for k in 0..size {
            let z = self.buf[k];
            let zc = self.buf[(size - k) % size].conj();
            let pa = ((z + zc) * 0.5).norm_sqr();
            let pb = ((z - zc) * 0.5).norm_sqr();
            self.spec[k] = Complex32::new(pa, pb);
        }
        self.inv.process_with_scratch(&mut self.spec, &mut self.scratch);
        let pick = |ac: &dyn Fn(usize) -> f32| -> (f32, f32) {
            let ac0 = ac(0);
            if ac0 <= 1e-12 * size as f32 {
                return (0.0, 0.0);
            }
            let r_at = |lag: usize| ac(lag) / ac0 * (n as f32 / (n - lag) as f32);
            let mut best = (f32::NEG_INFINITY, self.lmin);
            for lag in self.lmin..self.lmax {
                let r = r_at(lag);
                if r > best.0 {
                    best = (r, lag);
                }
            }
            // Near lag 0 everything is alike: only after a swing below zero.
            let (mut swung, mut tone) = (false, 0f32);
            for lag in 1..=self.tone_max {
                let r = r_at(lag);
                swung |= r < 0.0;
                if swung && lag >= self.tone_min {
                    tone = tone.max(r);
                }
            }
            if tone > TONE_R * best.0 {
                best.0 = 0.0;
            }
            (best.0, (self.rate / best.1 as f64) as f32)
        };
        let spec = &self.spec;
        let ra = pick(&|l| spec[l].re);
        let rb = if b.is_some() { pick(&|l| spec[l].im) } else { (0.0, 0.0) };
        [ra, rb]
    }
}

/// Samples after which the impulse response of `f` stays
/// [`WARMUP_DECAY_DB`] below its peak.
fn settling(f: &Sos, rate: f64) -> usize {
    let len = (0.5 * rate) as usize;
    let mut imp = vec![0f32; len];
    imp[0] = 1.0;
    let mut y = Vec::new();
    f.run(&imp, &mut y);
    let peak = y.iter().fold(0f32, |m, v| m.max(v.abs()));
    let lim = peak * 10f32.powf(-(WARMUP_DECAY_DB as f32) / 20.0);
    y.iter().rposition(|v| v.abs() > lim).map_or(0, |i| i + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Audio rate of the tests (the judge's).
    const RATE: f64 = 48_000.0;
    const PIECE: usize = (0.25 * RATE) as usize;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn g(&mut self) -> f64 {
            (-2.0 * self.f().ln()).sqrt() * (2.0 * PI * self.f()).cos()
        }
    }

    /// Verdict over `pieces` pieces of 0.25 s taken at random places of `x`.
    fn verdict(x: &[f32], pieces: usize, rng: &mut Rng) -> SpeechStats {
        let mut m = SpeechMeter::new(RATE);
        let mut ev = SpeechEvidence::default();
        for _ in 0..pieces {
            let s = (rng.f() * (x.len() - PIECE) as f64) as usize;
            m.analyse(&x[s..s + PIECE], &mut ev);
        }
        ev.stats()
    }

    #[test]
    fn butterworth_matches_design() {
        let f = Sos::butter_bandpass(300.0, 3000.0, RATE);
        let w = |hz: f64| 2.0 * PI * hz / RATE;
        let db = |hz: f64| 20.0 * f.response(w(hz)).log10();
        // -3 dB at the edges, ~0 in the middle, 4th order skirts.
        assert!((db(300.0) + 3.01).abs() < 0.05, "{}", db(300.0));
        assert!((db(3000.0) + 3.01).abs() < 0.05, "{}", db(3000.0));
        assert!(db(1000.0).abs() < 0.1);
        assert!(db(75.0) < -45.0, "{}", db(75.0));
    }

    #[test]
    fn synthetic_speech_is_speech() {
        let mut hits = 0;
        for seed in 0..50u64 {
            let x = crate::synth::speech(RATE, 20 * RATE as usize, seed + 1);
            let mut rng = Rng(seed * 7919 + 13);
            // Eight snapshots: 2 s.
            let s = verdict(&x, 8, &mut rng);
            hits += s.speech as usize;
        }
        assert!(hits >= 45, "speech recognised in {hits} of 50");
    }

    fn never_speech(name: &str, make: impl Fn(u64) -> Vec<f32>) {
        for seed in 0..50u64 {
            let x = make(seed);
            let mut rng = Rng(seed * 104_729 + 7);
            let s = verdict(&x, 12, &mut rng);
            assert!(!s.speech, "{name}, seed {seed}: {s:?}");
        }
    }

    #[test]
    fn steady_tone_is_not_speech() {
        never_speech("tone", |seed| {
            let mut r = Rng(seed + 1);
            let f = 100.0 + 2900.0 * r.f();
            let ph = 2.0 * PI * r.f();
            (0..4 * RATE as usize).map(|i| (2.0 * PI * f * i as f64 / RATE + ph).sin() as f32 + 0.01 * r.g() as f32).collect()
        });
    }

    #[test]
    fn two_tone_is_not_speech() {
        never_speech("two tones", |seed| {
            let mut r = Rng(seed + 1);
            let (f1, f2) = (100.0 + 2900.0 * r.f(), 100.0 + 2900.0 * r.f());
            let (p1, p2) = (2.0 * PI * r.f(), 2.0 * PI * r.f());
            (0..4 * RATE as usize)
                .map(|i| {
                    let t = i as f64 / RATE;
                    (0.5 * (2.0 * PI * f1 * t + p1).sin() + 0.5 * (2.0 * PI * f2 * t + p2).sin() + 0.01 * r.g()) as f32
                })
                .collect()
        });
    }

    #[test]
    fn white_noise_is_not_speech() {
        never_speech("noise", |seed| {
            let mut r = Rng(seed + 1);
            (0..4 * RATE as usize).map(|_| r.g() as f32).collect()
        });
    }

    /// Transmissions of `burst` separated by the noise of an open
    /// discriminator, 14 dB below: the energy spread of a voice.
    fn in_bursts(r: &mut Rng, burst: impl Fn(&mut Rng) -> Vec<f32>) -> Vec<f32> {
        let mut out = Vec::new();
        while out.len() < 6 * RATE as usize {
            out.extend(burst(r).into_iter().map(|v| v + 0.02 * r.g() as f32));
            out.extend((0..(RATE * (0.2 + 0.4 * r.f())) as usize).map(|_| 0.14 * r.g() as f32));
        }
        out
    }

    /// A 1200 baud modem (1200 / 1800 Hz) with its long steady mark: 161.8125
    /// MHz was "FM voice".
    #[test]
    fn modem_with_a_steady_mark_is_not_speech() {
        never_speech("FFSK 1200", |seed| {
            let mut r = Rng(seed + 1);
            in_bursts(&mut r, |r| {
                let (lead, bits) = (0.2 + 0.3 * r.f(), 120 + (200.0 * r.f()) as usize);
                let data: Vec<bool> = (0..bits).map(|_| r.f() < 0.5).collect();
                let mut ph = 0.0;
                (0..((lead + bits as f64 / 1200.0) * RATE) as usize)
                    .map(|i| {
                        let t = i as f64 / RATE - lead;
                        let mark = t < 0.0 || data.get((t * 1200.0) as usize).copied().unwrap_or(true);
                        ph += 2.0 * PI * if mark { 1200.0 } else { 1800.0 } / RATE;
                        ph.sin() as f32
                    })
                    .collect()
            })
        });
    }

    /// Five-tone selective calls (CCIR, all the tones above 1050 Hz).
    #[test]
    fn selective_calls_are_not_speech() {
        const TONES: [f64; 11] = [1981.0, 1124.0, 1197.0, 1275.0, 1358.0, 1446.0, 1540.0, 1640.0, 1747.0, 1860.0, 2110.0];
        never_speech("CCIR call", |seed| {
            let mut r = Rng(seed + 1);
            in_bursts(&mut r, |r| {
                let mut ph = 0.0;
                let mut x = Vec::new();
                for _ in 0..5 {
                    let f = TONES[(r.f() * 11.0) as usize % 11];
                    x.extend((0..(0.1 * RATE) as usize).map(|_| {
                        ph += 2.0 * PI * f / RATE;
                        ph.sin() as f32
                    }));
                }
                x
            })
        });
    }

    /// 4-level FSK at 4800 symbols/s (+-1.8 kHz / +-0.6 kHz, raised-cosine
    /// shaped frequency), FM-discriminated with noise, decimated to the test
    /// rate: what a DMR / dPMR carrier gives in a voice demodulator.
    #[test]
    fn fsk4_through_discriminator_is_not_speech() {
        never_speech("4FSK", |seed| {
            let mut r = Rng(seed + 1);
            let up = 4usize; // 192 kS/s
            let fs = RATE * up as f64;
            let sps = fs / 4800.0;
            let n = 4 * fs as usize;
            let levels = [-1800.0, -600.0, 600.0, 1800.0];
            let nsym = (n as f64 / sps) as usize + 2;
            let sym: Vec<f64> = (0..nsym).map(|_| levels[(r.f() * 4.0) as usize % 4]).collect();
            let mut ph = 2.0 * PI * r.f();
            let snr_amp = 0.05 + 0.3 * r.f();
            let mut prev = Complex64::new(1.0, 0.0);
            let mut out = Vec::with_capacity(n / up);
            let mut acc = 0.0;
            for i in 0..n {
                let t = i as f64 / sps;
                let k = t.floor() as usize;
                let u = t - k as f64;
                // Raised-cosine transition between symbols.
                let w = 0.5 - 0.5 * (PI * u).cos();
                let f = sym[k] * (1.0 - w) + sym[k + 1] * w;
                ph += 2.0 * PI * f / fs;
                let z = Complex64::from_polar(1.0, ph) + Complex64::new(snr_amp * r.g(), snr_amp * r.g());
                let d = (z * prev.conj()).arg();
                prev = z;
                acc += d;
                if i % up == up - 1 {
                    out.push((acc / up as f64) as f32);
                    acc = 0.0;
                }
            }
            out
        });
    }

    /// Verdict table on demodulated recordings (48 kHz mono WAV, 16-bit or
    /// float), decimated to 16 kHz and fed in 0.25 s pieces. Paths in
    /// `ETERE_SPEECH_WAVS` (separated by `;`).
    #[test]
    #[ignore]
    fn wav_table() {
        let Ok(list) = std::env::var("ETERE_SPEECH_WAVS") else { return };
        for p in list.split(';').filter(|p| !p.is_empty()) {
            let (fs, x) = read_wav(p);
            // ETERE_SPEECH_RATE: analysis rate (default the tests' 16 kHz).
            let target = std::env::var("ETERE_SPEECH_RATE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(RATE);
            let d = (fs / target).round() as usize;
            let y = decimate(&x, d, fs);
            let rate = fs / d as f64;
            // Skip the judge's 0.3 s.
            let y = &y[(0.3 * rate) as usize..];
            let piece = (0.25 * rate) as usize;
            let mut m = SpeechMeter::new(rate);
            if std::env::var("ETERE_SPEECH_WHOLE").is_ok() {
                // The whole file as one piece (the judge's view).
                let mut ev = SpeechEvidence::default();
                m.analyse(y, &mut ev);
                println!("{:<40} whole: {:?} (warm-up {} samples)", std::path::Path::new(p).file_name().unwrap().to_string_lossy(), ev.stats(), m.warmup());
            }
            // All consecutive pieces, then the judge's random trials.
            let mut ev = SpeechEvidence::default();
            let t0 = std::time::Instant::now();
            for c in y.chunks_exact(piece) {
                m.analyse(c, &mut ev);
            }
            let ms = 1e3 * t0.elapsed().as_secs_f64() / (y.len() / piece) as f64;
            let all = ev.stats();
            let mut hits = 0;
            let mut rng = Rng(12345);
            for _ in 0..20 {
                let mut ev = SpeechEvidence::default();
                for _ in 0..8 {
                    let s = (rng.f() * (y.len() - piece) as f64) as usize;
                    m.analyse(&y[s..s + piece], &mut ev);
                }
                hits += ev.is_speech() as usize;
            }
            // First 1 s, 2 s of consecutive pieces.
            let mut first = |k: usize| {
                let mut ev = SpeechEvidence::default();
                for c in y.chunks_exact(piece).take(k) {
                    m.analyse(c, &mut ev);
                }
                ev.is_speech()
            };
            println!(
                "{:<40} pieces {:3}  voiced {:5.1} %  pitch {:5.1} Hz  level {:5.1} dB  -> {:<11}  8 random pieces: {:2}/20  first 4: {}  first 8: {}  {:.2} ms/piece",
                std::path::Path::new(p).file_name().unwrap().to_string_lossy(),
                y.len() / piece,
                100.0 * all.voiced_fraction,
                all.pitch_sd_hz,
                all.energy_spread_db,
                if all.speech { "SPEECH" } else { "not speech" },
                hits,
                first(4),
                first(8),
                ms
            );
        }
    }

    fn read_wav(p: &str) -> (f64, Vec<f32>) {
        let b = std::fs::read(p).unwrap();
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let mut i = 12;
        let (mut fs, mut ch, mut bits, mut fmt) = (0u32, 1u16, 16u16, 1u16);
        while i + 8 <= b.len() {
            let id = &b[i..i + 4];
            let len = u32_at(i + 4) as usize;
            if id == b"fmt " {
                fmt = u16_at(i + 8);
                ch = u16_at(i + 10);
                fs = u32_at(i + 12);
                bits = u16_at(i + 22);
            } else if id == b"data" {
                let d = &b[i + 8..(i + 8 + len).min(b.len())];
                let x: Vec<f32> = if fmt == 3 || bits == 32 {
                    d.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
                } else {
                    d.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as f32 / 32768.0).collect()
                };
                let x = x.chunks_exact(ch as usize).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
                return (fs as f64, x);
            }
            i += 8 + len + (len & 1);
        }
        panic!("no data in {p}");
    }

    fn decimate(x: &[f32], d: usize, fs: f64) -> Vec<f32> {
        if d <= 1 {
            return x.to_vec();
        }
        let out = fs / d as f64;
        let h = crate::fir::lowpass(3600.0 / fs, crate::fir::kaiser_taps(60.0, (out / 2.0 - 3400.0) / fs) | 1, 60.0);
        (0..(x.len() - h.len()) / d).map(|j| h.iter().zip(&x[j * d..]).map(|(a, b)| a * b).sum()).collect()
    }
}
