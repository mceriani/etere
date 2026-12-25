//! NFM noise squelch: the classic FM squelch that listens to the
//! discriminator's noise above the voice band.
//!
//! Without a carrier the discriminator output is broadband noise (the phase
//! of noise alone wanders and slips), which fills the spectrum beyond the
//! channel edge; with a carrier above the FM threshold the discriminator
//! noise is confined to the channel (|f| < width / 2, rising as f^2) and the
//! region past the channel edge goes nearly silent. Speech (< 3.4 kHz) never
//! reaches it. So the detector measures the discriminator's power in a band
//! from 0.6 x width to 0.95 x width (above the channel edge at width / 2,
//! past most of the channel filter's transition band; capped below the
//! Nyquist rate), averages it over a few ms and compares it with the power
//! the same band has on noise alone. That reference is not a constant: it is
//! measured on the chain itself (synthetic white noise through the very
//! channel filter, discriminator and band filter in use), whenever mode or
//! width change. The ratio does not depend on the input level: the
//! discriminator of noise alone is scale invariant.

use crate::demod::fast_atan2;
use crate::fir::FirStage;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Detection band, multiples of the channel width (the channel edge is at
/// 0.5); the top is capped to this fraction of the rate.
const LO_PER_WIDTH: f64 = 0.6;
const HI_PER_WIDTH: f64 = 0.95;
const HI_MAX_PER_RATE: f64 = 0.45;
/// Averaging of the band power, s: the slow average decides, the fast one
/// only opens on a strong carrier (as quickly as before).
const TAU_S: f64 = 0.008;
const TAU_FAST_S: f64 = 0.003;
/// Opens when the slow average is this far under noise alone, or the fast
/// one under `OPEN_FAST_DB`; closes when the slow average rises back above
/// `CLOSE_DB` for `HOLD_S` without a break. Measured (`snr_curve`): the
/// statistic falls ~1.5-2 dB per dB of channel S/N; -16 dB is reached
/// around 7-8 dB S/N, the 5 dB p5 is above -13 dB and the 10 dB speech p95
/// is below -16 dB at every width. Closing at -10 dB (not -12) leaves at
/// most 1 open/close per minute between 6 and 9 dB (-12: up to 9 at 8 kHz).
/// In the program's chain on 8-bit samples (`program_contract_sweep`,
/// S/N as measured in the recording) -16 dB opened speech at 9 dB only
/// after 143 ms; -15 dB opens it in 56 ms and still never opens at 5 dB
/// (10 minutes) or on the empty channel; -14 dB opened once at 5 dB.
pub const OPEN_DB: f32 = -15.0;
pub const OPEN_FAST_DB: f32 = -25.0;
pub const CLOSE_DB: f32 = -10.0;
const HOLD_S: f64 = 0.06;
/// The slow average opens only after staying under `OPEN_DB` this long:
/// without it a carrier 5 dB over the noise (8 kHz, unmodulated) opened
/// once in 10 minutes; 1 ms is the shortest that removed it
/// (`persistence_experiment`).
const OPEN_PERSIST_S: f64 = 0.001;
/// Below `NARROW_BW_HZ` the band above the voice is narrower, its power
/// swings more and the speech sidebands reach into it: in the program's
/// chain (8 kHz, `program_contract_sweep`) an unmodulated carrier at 5 dB
/// opened 18 times in 10 minutes with 1 ms, once with 10-12 ms, never with
/// 15 ms. The price: speech at 9-10 dB opens after ~180 ms instead of ~60.
const OPEN_PERSIST_NARROW_S: f64 = 0.015;
const NARROW_BW_HZ: f64 = 10_000.0;
/// Synthetic noise for the reference: samples, of which the first are
/// left out (filters settling).
const REF_SAMPLES: usize = 24_576;
const REF_SKIP: usize = 2_048;

#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    s: [f32; 4],
}

impl Biquad {
    /// RBJ high-pass (`high`) or low-pass at `f` Hz, quality `q`.
    fn new(high: bool, f: f64, rate: f64, q: f64) -> Biquad {
        let w = 2.0 * PI * f / rate;
        let (sn, cs) = w.sin_cos();
        let alpha = sn / (2.0 * q);
        let a0 = 1.0 + alpha;
        let (b0, b1) = if high { ((1.0 + cs) / 2.0, -(1.0 + cs)) } else { ((1.0 - cs) / 2.0, 1.0 - cs) };
        Biquad {
            b: [(b0 / a0) as f32, (b1 / a0) as f32, (b0 / a0) as f32],
            a: [(-2.0 * cs / a0) as f32, ((1.0 - alpha) / a0) as f32],
            s: [0.0; 4],
        }
    }

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        let [x1, x2, y1, y2] = self.s;
        let y = self.b[0] * x + self.b[1] * x1 + self.b[2] * x2 - self.a[0] * y1 - self.a[1] * y2;
        self.s = [x, x1, y, y1];
        y
    }
}

/// Band filter of the detector: 4th-order Butterworth high-pass (two
/// sections) and a 2nd-order low-pass.
#[derive(Clone, Copy, Debug, Default)]
struct Band {
    s: [Biquad; 3],
}

impl Band {
    fn new(rate: f64, lo: f64, hi: f64) -> Band {
        Band {
            s: [
                Biquad::new(true, lo, rate, 0.541_196_1),
                Biquad::new(true, lo, rate, 1.306_563),
                Biquad::new(false, hi, rate, std::f64::consts::FRAC_1_SQRT_2),
            ],
        }
    }

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        let y = self.s[0].step(x);
        let y = self.s[1].step(y);
        self.s[2].step(y)
    }
}

/// The detection band (Hz) for a channel of width `bw` at `rate`.
pub fn band(rate: f64, bw: f64) -> (f64, f64) {
    let hi = (HI_PER_WIDTH * bw).min(HI_MAX_PER_RATE * rate);
    let lo = (LO_PER_WIDTH * bw).min(0.7 * hi);
    (lo, hi)
}

pub(crate) struct NoiseSquelch {
    rate: f64,
    band: Band,
    avg: f32,
    a: f32,
    avg_fast: f32,
    a_fast: f32,
    /// Band power of noise alone (rad^2 per sample^2); 0 = not measured yet.
    reference: f32,
    open_below: f32,
    open_fast_below: f32,
    close_above: f32,
    hold: u32,
    hold_left: u32,
    persist: u32,
    below: u32,
    /// The reference must be measured again (mode or width changed).
    pub dirty: bool,
}

impl NoiseSquelch {
    pub fn new(rate: f64) -> NoiseSquelch {
        NoiseSquelch {
            rate,
            band: Band::default(),
            avg: 0.0,
            a: (1.0 - (-1.0 / (rate * TAU_S)).exp()) as f32,
            avg_fast: 0.0,
            a_fast: (1.0 - (-1.0 / (rate * TAU_FAST_S)).exp()) as f32,
            reference: 0.0,
            open_below: 0.0,
            open_fast_below: 0.0,
            close_above: 0.0,
            hold: (rate * HOLD_S) as u32,
            hold_left: 0,
            persist: (rate * OPEN_PERSIST_S) as u32,
            below: 0,
            dirty: true,
        }
    }

    /// Measures the reference for the channel filter `taps` (real low-pass,
    /// as used) and width `bw`: synthetic white noise through the same
    /// channel filter, discriminator and band filter. Not on the audio path:
    /// called once after a mode or width change (it allocates).
    /// While `open`, the running average is kept (a width change during a
    /// transmission must not close the squelch).
    pub fn calibrate(&mut self, taps: &[f32], bw: f64, open: bool) {
        let (lo, hi) = band(self.rate, bw);
        self.band = Band::new(self.rate, lo, hi);
        self.reference = reference_power(taps, self.rate, lo, hi);
        self.open_below = self.reference * 10f32.powf(OPEN_DB / 10.0);
        self.open_fast_below = self.reference * 10f32.powf(OPEN_FAST_DB / 10.0);
        self.close_above = self.reference * 10f32.powf(CLOSE_DB / 10.0);
        let persist_s = if bw < NARROW_BW_HZ { OPEN_PERSIST_NARROW_S } else { OPEN_PERSIST_S };
        self.persist = (self.rate * persist_s) as u32;
        // Closed: start from noise alone, no false opening while it settles.
        if !open || self.avg == 0.0 {
            self.avg = self.reference;
            self.avg_fast = self.reference;
        }
        self.dirty = false;
    }

    /// Tests: another averaging time and other thresholds (after the
    /// calibration).
    #[cfg(test)]
    pub fn tune(&mut self, tau_s: f64, open_db: f32, close_db: f32, persist_s: f64) {
        self.a = (1.0 - (-1.0 / (self.rate * tau_s)).exp()) as f32;
        self.persist = (self.rate * persist_s) as u32;
        self.open_below = self.reference * 10f32.powf(open_db / 10.0);
        self.close_above = self.reference * 10f32.powf(close_db / 10.0);
    }

    /// The averaged band power (rad^2).
    #[cfg(test)]
    pub fn power(&self) -> f32 {
        self.avg
    }

    pub fn reference(&self) -> f32 {
        self.reference
    }

    /// The averaged band power relative to noise alone, dB.
    pub fn ratio_db(&self) -> f32 {
        10.0 * (self.avg.max(1e-30) / self.reference.max(1e-30)).log10()
    }

    /// Starts again from noise alone (closed), as after a calibration.
    pub fn reset(&mut self) {
        self.avg = self.reference;
        self.avg_fast = self.reference;
        self.hold_left = 0;
    }

    /// One discriminator sample (rad/sample, before any click removal).
    /// Returns the new open state given the present one.
    #[inline(always)]
    pub fn step(&mut self, raw: f32, open: bool, hold: bool, has_input: bool) -> bool {
        let y = self.band.step(raw);
        let p = y * y;
        self.avg += self.a * (p - self.avg);
        self.avg_fast += self.a_fast * (p - self.avg_fast);
        if open {
            if self.avg > self.close_above && !hold {
                if self.hold_left == 0 {
                    return false;
                }
                self.hold_left -= 1;
            } else {
                self.hold_left = self.hold;
            }
            true
        } else {
            self.below = if self.avg < self.open_below { self.below + 1 } else { 0 };
            if (self.below > self.persist || self.avg_fast < self.open_fast_below) && has_input {
                self.hold_left = self.hold;
                self.below = 0;
                true
            } else {
                false
            }
        }
    }
}

/// Band power of the discriminator on complex white Gaussian noise passed
/// through the channel filter `taps` (deterministic: fixed seed).
pub(crate) fn reference_power(taps: &[f32], rate: f64, lo: f64, hi: f64) -> f32 {
    const CHUNK: usize = 4096;
    let mut fir = FirStage::new(1, CHUNK);
    fir.set_real_taps(taps);
    let mut band = Band::new(rate, lo, hi);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut x = Vec::with_capacity(CHUNK);
    let mut out = Vec::with_capacity(2 * CHUNK + 64);
    let mut prev = Complex32::new(0.0, 0.0);
    let (mut sum, mut n, mut seen) = (0.0f64, 0usize, 0usize);
    while seen < REF_SAMPLES {
        x.clear();
        for _ in 0..CHUNK {
            let (u, v) = (uniform(), uniform());
            let r = (-2.0 * u.ln()).sqrt();
            let t = 2.0 * PI * v;
            x.push(Complex32::new((r * t.cos()) as f32, (r * t.sin()) as f32));
        }
        out.clear();
        fir.process_complex(&x, &mut out);
        for p in out.as_chunks::<2>().0 {
            let z = Complex32::new(p[0], p[1]);
            let d = z * prev.conj();
            prev = z;
            let y = band.step(fast_atan2(d.im, d.re));
            if seen >= REF_SKIP {
                sum += (y * y) as f64;
                n += 1;
            }
            seen += 1;
        }
    }
    (sum / n.max(1) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demod::{Demodulator, Mode, SquelchKind};

    const RATE: f64 = 62_500.0;

    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> (f64, f64) {
            let (u, v) = (self.uniform(), self.uniform());
            let r = (-2.0 * u.ln()).sqrt();
            let t = 2.0 * PI * v;
            (r * t.cos(), r * t.sin())
        }
    }

    #[derive(Clone, Copy)]
    enum Modulation {
        /// 1 kHz tone at the given deviation.
        Tone(f64),
        /// Speech-band noise (300-3000 Hz, limited and filtered like a
        /// transmitter's audio chain) peaking at the given deviation.
        Noise(f64),
    }

    /// Band-limited "speech" modulation, unit peak: Gaussian noise
    /// 300-3000 Hz at RMS 0.5, hard-limited at +-1, low-passed again at
    /// 3 kHz (4th order) and normalised to a peak of 1.
    fn speech_like(n: usize, rng: &mut Rng) -> Vec<f64> {
        let mut f1 = [
            Biquad::new(true, 300.0, RATE, 0.707),
            Biquad::new(false, 3_000.0, RATE, 0.541),
            Biquad::new(false, 3_000.0, RATE, 1.307),
        ];
        let mut f2 = [Biquad::new(false, 3_000.0, RATE, 0.541), Biquad::new(false, 3_000.0, RATE, 1.307)];
        let mut x: Vec<f64> = (0..n)
            .map(|_| {
                let mut v = rng.gauss().0 as f32;
                for b in &mut f1 {
                    v = b.step(v);
                }
                v as f64
            })
            .collect();
        let rms = (x.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        for v in &mut x {
            let mut y = (*v * 0.5 / rms).clamp(-1.0, 1.0) as f32;
            for b in &mut f2 {
                y = b.step(y);
            }
            *v = y as f64;
        }
        let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        x.iter().map(|v| v / peak).collect()
    }

    /// `pre` s of noise, `on` s of carrier plus noise, `post` s of noise.
    /// Noise: complex white, `noise_dbfs` total power over the whole rate;
    /// the carrier is `snr_db` over the noise inside the channel width `bw`.
    #[allow(clippy::too_many_arguments)]
    fn signal(pre: f64, on: f64, post: f64, bw: f64, noise_dbfs: f64, snr_db: f64, m: Modulation, seed: u64) -> Vec<Complex32> {
        let mut rng = Rng(seed | 1);
        let n = ((pre + on + post) * RATE) as usize;
        let (a, b) = ((pre * RATE) as usize, ((pre + on) * RATE) as usize);
        let sigma = (10f64.powf(noise_dbfs / 10.0) / 2.0).sqrt();
        let amp = (10f64.powf((noise_dbfs + snr_db) / 10.0) * bw / RATE).sqrt();
        let speech = match m {
            Modulation::Noise(_) => speech_like(b - a, &mut rng),
            _ => Vec::new(),
        };
        let mut ph = 0.0f64;
        (0..n)
            .map(|i| {
                let (x, y) = rng.gauss();
                let mut z = Complex32::new((x * sigma) as f32, (y * sigma) as f32);
                if (a..b).contains(&i) {
                    let f = match m {
                        Modulation::Tone(d) => d * (2.0 * PI * 1_000.0 * i as f64 / RATE).sin(),
                        Modulation::Noise(d) => d * speech[i - a],
                    };
                    ph += 2.0 * PI * f / RATE;
                    z += Complex32::new((amp * ph.cos()) as f32, (amp * ph.sin()) as f32);
                }
                z
            })
            .collect()
    }

    fn demod(bw: f64) -> Demodulator {
        let mut d = Demodulator::new(Mode::Nfm, RATE, bw as f32);
        d.set_squelch_kind(SquelchKind::Noise);
        d.set_squelch(Some(-60.0));
        d
    }

    /// Open intervals (s) of the noise squelch over `x`.
    fn open_intervals(bw: f64, x: &[Complex32]) -> Vec<(f64, f64)> {
        let mut d = demod(bw);
        let mut out = Vec::new();
        let mut iv = Vec::new();
        let mut start = None;
        for c in x.chunks(1_000) {
            out.clear();
            d.process(c, &mut out);
            d.take_squelch_events(|i, open| {
                let t = i as f64 / RATE;
                if open {
                    start = Some(t);
                } else if let Some(s) = start.take() {
                    iv.push((s, t));
                }
            });
        }
        if let Some(s) = start {
            iv.push((s, x.len() as f64 / RATE));
        }
        iv
    }

    fn open_time(iv: &[(f64, f64)], a: f64, b: f64) -> f64 {
        iv.iter().map(|&(s, e)| (e.min(b) - s.max(a)).max(0.0)).sum()
    }

    fn widths() -> [(f64, f64); 3] {
        // (channel width, full deviation)
        [(12_500.0, 2_500.0), (8_000.0, 1_600.0), (25_000.0, 5_000.0)]
    }

    /// The reference measured on synthetic noise through the chain matches
    /// the band power of independent noise through the real demodulator.
    #[test]
    fn reference_matches_measured_noise() {
        for (bw, _) in widths() {
            let x = signal(4.0, 0.0, 0.0, bw, -40.0, 0.0, Modulation::Tone(0.0), 99);
            let mut d = demod(bw);
            let mut out = Vec::new();
            let (mut sum, mut n) = (0.0f64, 0usize);
            for (k, c) in x.chunks(64).enumerate() {
                out.clear();
                d.process(c, &mut out);
                if k * 64 > (0.5 * RATE) as usize {
                    sum += d.nsq.power() as f64;
                    n += 1;
                }
            }
            let measured = sum / n as f64;
            let reference = d.nsq.reference() as f64;
            let diff = 10.0 * (measured / reference).log10();
            println!("{bw} Hz: band {:?}, reference {reference:.4e}, measured {measured:.4e}, {diff:+.2} dB", band(RATE, bw));
            assert!(diff.abs() < 1.0, "{bw} Hz: {diff:+.2} dB");
        }
        // Cost of one calibration (once per width change, not per sample),
        // at the narrowest NFM width (longest channel filter).
        let mut d = demod(3_000.0);
        let t = std::time::Instant::now();
        d.process(&[Complex32::new(0.0, 0.0); 16], &mut Vec::new());
        println!("calibration at 3 kHz ({} taps): {:.1} ms", d.channel_taps(), t.elapsed().as_secs_f64() * 1e3);
    }

    #[test]
    fn noise_alone_keeps_it_closed_at_any_level() {
        for (bw, _) in widths() {
            for level in [-60.0, -40.0, -20.0] {
                let x = signal(10.0, 0.0, 0.0, bw, level, 0.0, Modulation::Tone(0.0), 5 + level as u64);
                let iv = open_intervals(bw, &x);
                let open = open_time(&iv, 0.5, 10.0);
                println!("{bw} Hz, {level} dBFS: open {open:.3} s {iv:?}");
                assert_eq!(open, 0.0, "{bw} Hz at {level} dBFS: {iv:?}");
            }
        }
    }

    /// A 1 kHz tone at full deviation, 10 dB over the noise: never closes
    /// while the carrier is on, closes within 150 ms of its end, the same at
    /// any input level; returns (open, close) times. It opens late: at full
    /// deviation the FM clicks keep the statistic near the -16 dB opening
    /// (measured 60-230 ms at 8 and 12.5 kHz, 230-820 ms at 25 kHz;
    /// speech at 10 dB is open 99.5 % of the time).
    fn check_tone(bw: f64, dev: f64, scale_db: f64) -> (f64, f64) {
        let x = signal(2.0, 5.0, 2.0, bw, -40.0 + scale_db, 10.0, Modulation::Tone(dev), 11);
        let iv = open_intervals(bw, &x);
        println!("{bw} Hz, SNR 10 dB, scale {scale_db:+} dB: {iv:?}");
        assert_eq!(iv.len(), 1, "{bw} Hz: {iv:?}");
        let (s, e) = iv[0];
        assert!((2.0..=3.0).contains(&s), "{bw} Hz: opens at {s:.3}");
        assert!((7.0..=7.15).contains(&e), "{bw} Hz: closes at {e:.3}");
        (s, e)
    }

    #[test]
    fn tone_at_10_db_opens_and_closes_on_time_at_any_level() {
        for (bw, dev) in widths() {
            let (s0, e0) = check_tone(bw, dev, 0.0);
            for scale in [-30.0, 20.0] {
                let (s, e) = check_tone(bw, dev, scale);
                assert!((s - s0).abs() <= 0.01 && (e - e0).abs() <= 0.01, "{bw} Hz {scale:+} dB: {s:.3}-{e:.3} vs {s0:.3}-{e0:.3}");
            }
        }
    }

    /// The contract: a carrier 5 dB over the channel noise never opens it
    /// (unmodulated or with speech), 10 dB is open at least 99 % of the
    /// time, with no chopping.
    #[test]
    fn closed_at_5_db_open_at_10_db() {
        for (bw, dev) in widths() {
            for m in [Modulation::Tone(0.0), Modulation::Noise(dev)] {
                let x = signal(1.0, 10.0, 1.0, bw, -40.0, 5.0, m, 41);
                let iv = open_intervals(bw, &x);
                assert!(iv.is_empty(), "{bw} Hz, 5 dB: {iv:?}");
                let x = signal(1.0, 10.0, 1.0, bw, -40.0, 10.0, m, 43);
                let iv = open_intervals(bw, &x);
                let frac = open_time(&iv, 1.0, 11.0) / 10.0;
                println!("{bw} Hz, 10 dB: open {:.2} %, {} intervals", frac * 100.0, iv.len());
                assert!(frac >= 0.99, "{bw} Hz, 10 dB: {:.2} % {iv:?}", frac * 100.0);
                assert!(iv.len() <= 2, "{bw} Hz, 10 dB chops: {iv:?}");
            }
        }
    }

    /// A strong carrier (30 dB) opens and closes as quickly as with the
    /// former thresholds (measured then: open 23.0-24.3 ms, close
    /// 68.5-69.4 ms after the carrier's start and end): within 10 ms.
    #[test]
    fn strong_carrier_times_unchanged() {
        for (bw, dev) in widths() {
            for m in [Modulation::Tone(0.0), Modulation::Noise(dev)] {
                for seed in 0..3u64 {
                    let x = signal(1.0, 3.0, 1.0, bw, -40.0, 30.0, m, 101 + seed);
                    let iv = open_intervals(bw, &x);
                    assert_eq!(iv.len(), 1, "{bw} Hz: {iv:?}");
                    let (o, c) = ((iv[0].0 - 1.0) * 1e3, (iv[0].1 - 4.0) * 1e3);
                    assert!((13.0..=34.3).contains(&o), "{bw} Hz: opens after {o:.1} ms");
                    assert!((58.5..=79.4).contains(&c), "{bw} Hz: closes after {c:.1} ms");
                }
            }
        }
    }

    /// The squelch over a long run made of `pieces` 60 s pieces (one
    /// demodulator), carrier at `snr_db` all the time (None: noise alone):
    /// (open seconds, open transitions, close transitions) after the first
    /// 0.5 s.
    fn long_run(bw: f64, snr_db: Option<f64>, m: Modulation, pieces: u64, seed: u64) -> (f64, usize, usize) {
        let mut d = demod(bw);
        let mut out = Vec::new();
        let (mut open_s, mut opens, mut closes) = (0.0f64, 0usize, 0usize);
        let mut at = None;
        let mut base = 0usize;
        for p in 0..pieces {
            let x = match snr_db {
                Some(s) => signal(0.0, 60.0, 0.0, bw, -40.0, s, m, seed + 7 * p),
                None => signal(60.0, 0.0, 0.0, bw, -40.0, 0.0, m, seed + 7 * p),
            };
            for c in x.chunks(1_000) {
                out.clear();
                d.process(c, &mut out);
                d.take_squelch_events(|i, open| {
                    let t = i as f64 / RATE;
                    if open {
                        at = Some(t);
                        if t > 0.5 {
                            opens += 1;
                            if snr_db.is_none_or(|s| s <= 5.0) {
                                println!("  opening at {t:.3} s");
                            }
                        }
                    } else if let Some(s) = at.take() {
                        open_s += t - s.max(0.5);
                        if t > 0.5 {
                            closes += 1;
                        }
                    }
                });
                base += c.len();
            }
        }
        if let Some(s) = at {
            open_s += base as f64 / RATE - s.max(0.5);
        }
        (open_s.max(0.0), opens, closes)
    }

    /// Experiment: the slow path's persistence against the 5 dB tail and
    /// the opening of a full-deviation tone at 10 dB.
    #[test]
    #[ignore]
    fn persistence_experiment() {
        for ms in [0.0, 1.0, 1.5, 2.0, 3.0] {
            let persist = (RATE * ms / 1e3) as u32;
            for (bw, dev) in widths() {
                let mut opens = Vec::new();
                for seed in [11u64, 12, 13, 14] {
                    let x = signal(2.0, 5.0, 2.0, bw, -40.0, 10.0, Modulation::Tone(dev), seed);
                    let mut d = demod(bw);
                    d.process(&x[..16], &mut Vec::new());
                    d.nsq.persist = persist;
                    let mut out = Vec::new();
                    let mut first = None;
                    for c in x[16..].chunks(1_000) {
                        out.clear();
                        d.process(c, &mut out);
                        d.take_squelch_events(|i, open| {
                            if open && first.is_none() {
                                first = Some((i as f64 + 16.0) / RATE - 2.0);
                            }
                        });
                    }
                    opens.push(first.map_or(-1.0, |f| f * 1e3));
                }
                // 10 minutes at 5 dB, unmodulated.
                let mut d = demod(bw);
                d.process(&[Complex32::new(0.0, 0.0); 16], &mut Vec::new());
                d.nsq.persist = persist;
                let mut out = Vec::new();
                let mut n = 0;
                for p in 0..10u64 {
                    let x = signal(0.0, 60.0, 0.0, bw, -40.0, 5.0, Modulation::Tone(0.0), 5_000 + 7 * p);
                    for c in x.chunks(1_000) {
                        out.clear();
                        d.process(c, &mut out);
                        d.take_squelch_events(|i, open| {
                            if open && i as f64 / RATE > 0.5 {
                                n += 1;
                            }
                        });
                    }
                }
                println!("persistence {ms} ms, {bw} Hz: tone 10 dB at full deviation opens after {opens:.1?} ms; 10 minutes at 5 dB: openings {n}");
            }
        }
    }

    /// Measurement for the record: per width and channel S/N, unmodulated
    /// and with speech, the share of time open and the transitions per
    /// minute (60 s each); 10 minutes at 5 dB and of noise alone (openings);
    /// the times at 30 dB (10 seeds). `cargo test --release -p etere-dsp
    /// --lib squelch_contract_table -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn squelch_contract_table() {
        for (bw, dev) in widths() {
            println!("{bw} Hz | S/N dB | unmodulated: open %, transitions/min | speech {dev} Hz: open %, transitions/min");
            for snr in [0.0, 3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 15.0, 20.0] {
                let mut cells = Vec::new();
                for m in [Modulation::Tone(0.0), Modulation::Noise(dev)] {
                    let (open, o, c) = long_run(bw, Some(snr), m, 1, 1_000 + snr as u64);
                    cells.push(format!("{:6.2} % {:5}", open / 59.5 * 100.0, o + c));
                }
                println!("{bw} Hz | {snr:4} | {} | {}", cells[0], cells[1]);
            }
            for (name, snr, m) in [("5 dB unmodulated", Some(5.0), Modulation::Tone(0.0)), ("5 dB speech", Some(5.0), Modulation::Noise(dev)), ("noise only", None, Modulation::Tone(0.0))] {
                let (open, o, _) = long_run(bw, snr, m, 10, 5_000);
                println!("{bw} Hz, 10 minutes {name}: openings {o}, open {open:.3} s");
            }
            for (name, m) in [("unmodulated", Modulation::Tone(0.0)), ("speech", Modulation::Noise(dev))] {
                let (mut opens, mut closes) = (Vec::new(), Vec::new());
                for seed in 0..10u64 {
                    let x = signal(1.0, 5.0, 1.0, bw, -40.0, 30.0, m, 101 + seed);
                    let iv = open_intervals(bw, &x);
                    if let (Some(f), Some(l)) = (iv.first(), iv.last()) {
                        opens.push((f.0 - 1.0) * 1e3);
                        closes.push((l.1 - 6.0) * 1e3);
                    }
                }
                let st = |v: &[f64]| (v.iter().sum::<f64>() / v.len().max(1) as f64, v.iter().copied().fold(f64::MAX, f64::min), v.iter().copied().fold(f64::MIN, f64::max));
                let (om, olo, ohi) = st(&opens);
                let (cm, clo, chi) = st(&closes);
                println!("{bw} Hz, 30 dB {name}: opens after {om:.1} ms ({olo:.1}-{ohi:.1}), closes after {cm:.1} ms ({clo:.1}-{chi:.1}), {} trials", opens.len());
            }
        }
    }

    /// Measurement (not a check): the squelch statistic (band power over
    /// noise alone, dB, 8 ms average, read every ms) against the channel
    /// S/N, unmodulated and with speech-like modulation, and the share of
    /// the carrier time the squelch is open. `cargo test --release -p
    /// etere-dsp snr_curve -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn snr_curve() {
        let q = |v: &mut Vec<f32>, p: f64| {
            v.sort_by(f32::total_cmp);
            v[((v.len() - 1) as f64 * p).round() as usize]
        };
        for (bw, dev) in widths() {
            // Noise alone: how low the statistic goes without any carrier.
            let x = signal(20.0, 0.0, 0.0, bw, -40.0, 0.0, Modulation::Tone(0.0), 23);
            let mut d = demod(bw);
            let mut out = Vec::new();
            let mut v = Vec::new();
            for (k, c) in x.chunks(64).enumerate() {
                out.clear();
                d.process(c, &mut out);
                if k * 64 > (0.5 * RATE) as usize {
                    v.push(d.nsq.ratio_db());
                }
            }
            println!(
                "{bw} Hz, noise only: statistic min {:.2} p1 {:.2} p5 {:.2} p50 {:.2} dB",
                q(&mut v, 0.0),
                q(&mut v, 0.01),
                q(&mut v, 0.05),
                q(&mut v, 0.5)
            );
            println!("{bw} Hz  S/N dB | unmodulated: p5 p50 p95 dB, open % | speech {dev} Hz: p5 p50 p95 dB, open %");
            for snr in 0..=20 {
                let mut cells = Vec::new();
                for m in [Modulation::Tone(0.0), Modulation::Noise(dev)] {
                    let x = signal(1.0, 10.0, 0.5, bw, -40.0, snr as f64, m, 31 + snr as u64);
                    let mut d = demod(bw);
                    let mut out = Vec::new();
                    let mut v = Vec::new();
                    for (k, c) in x.chunks(64).enumerate() {
                        out.clear();
                        d.process(c, &mut out);
                        let t = (k * 64) as f64 / RATE;
                        if (1.1..11.0).contains(&t) {
                            v.push(d.nsq.ratio_db());
                        }
                    }
                    let iv = open_intervals(bw, &x);
                    let open = open_time(&iv, 1.0, 11.0) / 10.0 * 100.0;
                    cells.push(format!("{:7.2} {:7.2} {:7.2} {:6.1}", q(&mut v, 0.05), q(&mut v, 0.5), q(&mut v, 0.95), open));
                }
                println!("{bw} Hz {snr:4} | {} | {}", cells[0], cells[1]);
            }
            // Opening and closing times at 30 dB (carrier from 1.0 to 6.0 s).
            for (name, m) in [("unmodulated", Modulation::Tone(0.0)), ("speech", Modulation::Noise(dev))] {
                let mut opens = Vec::new();
                let mut closes = Vec::new();
                for seed in 0..10u64 {
                    let x = signal(1.0, 5.0, 1.0, bw, -40.0, 30.0, m, 101 + seed);
                    let iv = open_intervals(bw, &x);
                    if let (Some(f), Some(l)) = (iv.first(), iv.last()) {
                        opens.push((f.0 - 1.0) * 1e3);
                        closes.push((l.1 - 6.0) * 1e3);
                    }
                }
                let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
                println!("{bw} Hz, 30 dB {name}: opens after {:.1} ms, closes after {:.1} ms (mean of {} trials)", mean(&opens), mean(&closes), opens.len());
            }
        }
    }

    #[test]
    fn full_deviation_speech_noise_at_20_db_never_closes() {
        for (bw, dev) in widths() {
            let x = signal(2.0, 5.0, 2.0, bw, -40.0, 20.0, Modulation::Noise(dev), 17);
            let iv = open_intervals(bw, &x);
            println!("{bw} Hz, SNR 20 dB, speech-like noise at {dev} Hz: {iv:?}");
            assert_eq!(iv.len(), 1, "{bw} Hz: {iv:?}");
            assert!(iv[0].0 <= 2.06 && iv[0].1 >= 7.0, "{bw} Hz: {iv:?}");
        }
    }

    /// Diagnosis (ignored): the program's receiver chain (DDC from 8-bit
    /// samples at 2 MS/s, NFM 12.5 kHz, noise squelch, FM options on) on
    /// the coordinator's file with injected carriers, and on synthetic
    /// signals: noise of 0.7 and 20 counts, unmodulated, the file's
    /// modulation (one-pole 3 kHz noise, 1.8 kHz rms) and the unit tests'
    /// speech (4th-order 3 kHz, 2.5 kHz peak). Prints the statistic's
    /// median with and without the carrier, the share of the carrier time
    /// open and the delay of the first opening.
    #[test]
    #[ignore]
    fn program_chain_diagnosis() {
        use crate::demod::Mode;
        use crate::receiver::Receiver;
        let fs = 2_000_000.0;
        // (statistic samples off, on), open time during on, first opening.
        let run = |iq: &[i8], off: f64, on_s: (f64, f64)| {
            let mut rx = Receiver::new(fs as u32);
            rx.set_mode(Mode::Nfm);
            rx.set_bandwidth(12_500.0);
            rx.set_offset(off);
            rx.set_squelch(Some(-60.0));
            rx.set_squelch_auto(true);
            let mut audio = Vec::new();
            let (mut st_off, mut st_on) = (Vec::new(), Vec::new());
            let (mut open_s, mut first, mut at) = (0.0f64, None, None::<f64>);
            let mut done = 0usize;
            for c in iq.chunks(20_000) {
                audio.clear();
                rx.process(c, &mut audio);
                done += c.len() / 2;
                let t = done as f64 / fs;
                let rate = rx.channel_rate();
                rx.take_squelch_events(|i, open| {
                    let ti = i as f64 / rate;
                    if open {
                        at = Some(ti);
                        if ti >= on_s.0 && first.is_none() {
                            first = Some(ti - on_s.0);
                        }
                    } else if let Some(s) = at.take() {
                        open_s += (ti.min(on_s.1) - s.max(on_s.0)).max(0.0);
                    }
                });
                let r = rx.noise_squelch_reading().1;
                if t > 1.0 && (t < on_s.0 - 0.5 || t > on_s.1 + 0.5) {
                    st_off.push(r);
                } else if t > on_s.0 + 0.5 && t < on_s.1 - 0.5 {
                    st_on.push(r);
                }
            }
            if let Some(s) = at {
                open_s += (on_s.1 - s.max(on_s.0)).max(0.0);
            }
            let med = |v: &mut Vec<f32>| {
                v.sort_by(|a, b| a.total_cmp(b));
                if v.is_empty() { f32::NAN } else { v[v.len() / 2] }
            };
            (med(&mut st_off), med(&mut st_on), 100.0 * open_s / (on_s.1 - on_s.0), first)
        };
        if let Ok(raw) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/portanti.iq")) {
            let raw: Vec<i8> = raw[..(58.0 * fs) as usize * 2].iter().map(|&b| b as i8).collect();
            for vfo in [172.5, 173.1, 172.45, 173.15, 172.4, 173.35, 172.35] {
                let (a, b, open, first) = run(&raw, (vfo - 172.8) * 1e6, (10.0, 50.0));
                println!("portanti.iq {vfo:.3} MHz: statistic without carrier {a:+.1} dB, with {b:+.1} dB; open {open:.1} %, first opening after {first:?} s");
            }
        }
        let mut rng = Rng(5);
        let lp = speech_like(((20.0 * RATE) as usize).max(1), &mut rng);
        for sigma in [0.7f64, 20.0] {
            for kind in ["unmodulated", "one pole 3 kHz 1.8 kHz rms", "speech 4th order 2.5 kHz peak"] {
                for snr in [6.0f64, 8.0, 10.0, 12.0] {
                    let n = (20.0 * fs) as usize;
                    let amp = (2.0 * sigma * sigma * 12_500.0 / fs * 10f64.powf(snr / 10.0)).sqrt();
                    let off = 100_000.0;
                    let a = (-2.0 * PI * 3000.0 / fs).exp();
                    let (mut m, mut ph) = (0.0f64, 0.0f64);
                    let mut iq = Vec::with_capacity(2 * n);
                    for k in 0..n {
                        let (x, y) = rng.gauss();
                        let (mut i, mut q) = (sigma * x, sigma * y);
                        let t = k as f64 / fs;
                        if (5.0..15.0).contains(&t) {
                            let f = match kind {
                                "unmodulated" => 0.0,
                                "one pole 3 kHz 1.8 kHz rms" => {
                                    m = a * m + (1.0 - a) * rng.gauss().0;
                                    2500.0 * m / 0.097
                                }
                                _ => {
                                    let p = (t - 5.0) * RATE;
                                    let j = (p as usize).min(lp.len() - 2);
                                    let fr = p - j as f64;
                                    2500.0 * (lp[j] * (1.0 - fr) + lp[j + 1] * fr)
                                }
                            };
                            ph += 2.0 * PI * (off + f) / fs;
                            i += amp * ph.cos();
                            q += amp * ph.sin();
                        }
                        iq.push(i.round().clamp(-127.0, 127.0) as i8);
                        iq.push(q.round().clamp(-127.0, 127.0) as i8);
                    }
                    let (a0, b0, open, first) = run(&iq, off, (5.0, 15.0));
                    println!("synthetic noise {sigma} counts, {kind}, {snr} dB: statistic without {a0:+.1} dB, with {b0:+.1} dB; open {open:.1} %, first opening after {first:?} s");
                }
            }
        }
    }

    /// Diagnosis (ignored): the statistic's floor on strong signals in the
    /// program's chain: the two synthetic modulations at 20-40 dB, and a
    /// real station (460.5342 MHz in uhf_462.0_4M.iq): percentiles 10, 50,
    /// 90 of the statistic while open.
    #[test]
    #[ignore]
    fn program_chain_floor() {
        use crate::demod::Mode;
        use crate::receiver::Receiver;
        let stats = |iq: &[i8], fs: f64, off: f64| {
            let mut rx = Receiver::new(fs as u32);
            rx.set_mode(Mode::Nfm);
            rx.set_bandwidth(12_500.0);
            rx.set_offset(off);
            rx.set_squelch(Some(-60.0));
            rx.set_squelch_auto(true);
            let mut audio = Vec::new();
            let mut v = Vec::new();
            let mut open = false;
            for c in iq.chunks(8_000) {
                audio.clear();
                rx.process(c, &mut audio);
                rx.take_squelch_events(|_, o| open = o);
                if open {
                    v.push(rx.noise_squelch_reading().1);
                }
            }
            v.sort_by(|a, b| a.total_cmp(b));
            if v.is_empty() {
                (f32::NAN, f32::NAN, f32::NAN)
            } else {
                (v[v.len() / 10], v[v.len() / 2], v[v.len() * 9 / 10])
            }
        };
        if let Ok(raw) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/uhf_462.0_4M.iq")) {
            let raw: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
            let (a, b, c) = stats(&raw, 4_000_000.0, (460.5342 - 462.0) * 1e6);
            println!("real station 460.5342 MHz, while open: statistic p10 {a:+.1} dB, median {b:+.1}, p90 {c:+.1}");
        }
        let fs = 2_000_000.0;
        let mut rng = Rng(9);
        let lp = speech_like((10.0 * RATE) as usize, &mut rng);
        for kind in ["one pole 3 kHz 1.8 kHz rms", "speech 4th order 2.5 kHz peak"] {
            for snr in [15.0f64, 20.0, 30.0, 40.0] {
                let sigma = 20.0;
                let n = (8.0 * fs) as usize;
                let amp = (2.0 * sigma * sigma * 12_500.0 / fs * 10f64.powf(snr / 10.0)).sqrt();
                let a = (-2.0 * PI * 3000.0 / fs).exp();
                let (mut m, mut ph) = (0.0f64, 0.0f64);
                let mut iq = Vec::with_capacity(2 * n);
                for k in 0..n {
                    let (x, y) = rng.gauss();
                    let t = k as f64 / fs;
                    let f = if kind.starts_with("one pole") {
                        m = a * m + (1.0 - a) * rng.gauss().0;
                        2500.0 * m / 0.097
                    } else {
                        let p = t * RATE;
                        let j = (p as usize).min(lp.len() - 2);
                        let fr = p - j as f64;
                        2500.0 * (lp[j] * (1.0 - fr) + lp[j + 1] * fr)
                    };
                    ph += 2.0 * PI * (100_000.0 + f) / fs;
                    iq.push((sigma * x + amp * ph.cos()).round().clamp(-127.0, 127.0) as i8);
                    iq.push((sigma * y + amp * ph.sin()).round().clamp(-127.0, 127.0) as i8);
                }
                let (a, b, c) = stats(&iq, fs, 100_000.0);
                println!("synthetic {kind}, {snr} dB: statistic p10 {a:+.1} dB, median {b:+.1}, p90 {c:+.1}");
            }
        }
    }

    /// Program-level sweep (ignored, slow): the program's chain (DDC to
    /// 48 kHz from the 8-bit recording vhf_172.8_2M.iq, NFM 12.5 kHz) with
    /// carriers injected on the empty channel 172.35 MHz the way
    /// portanti.py does (level from the recording's own noise in 12.5 kHz,
    /// 8-bit rounding), on 10-50 s of 60 s; and 10 minutes at 5 dB and of
    /// the empty channel (recording looped). For several averaging times
    /// and thresholds: % of the carrier time open, first opening, open/close
    /// transitions per minute, openings without carrier.
    #[test]
    #[ignore]
    fn program_contract_sweep() {
        use crate::ddc::Ddc;
        let Ok(raw) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/vhf_172.8_2M.iq")) else {
            println!("recording missing");
            return;
        };
        let fs = 2_000_000.0;
        let off = -450_000.0;
        // SWEEP_BW: channel width, Hz (12500); SWEEP_TUNINGS: "tau_ms:open_db,..."
        let bw: f64 = std::env::var("SWEEP_BW").ok().and_then(|v| v.parse().ok()).unwrap_or(12_500.0);
        let dec = (fs / bw).round() as usize;
        let tunings: Vec<(f64, f32, f32, f64)> = std::env::var("SWEEP_TUNINGS")
            .unwrap_or_else(|_| "8:-16,8:-15,8:-14,20:-15,20:-14,30:-14,20:-13".into())
            .split(',')
            .map(|p| {
                let v: Vec<f64> = p.split(':').map(|x| x.parse().expect("tau:open[:persist_ms]")).collect();
                (v[0] * 1e-3, v[1] as f32, CLOSE_DB, v.get(2).map_or(OPEN_PERSIST_S, |m| m * 1e-3))
            })
            .collect();
        let tunings = &tunings;
        // Noise of the recording in the channel width (boxcar of fs/bw
        // samples), median of 10 ms.
        let noise = {
            let mut p = Vec::new();
            let (mut acc, mut k, mut blk) = (Complex32::new(0.0, 0.0), 0usize, 0.0f64);
            for i in 0..(60.0 * fs) as usize {
                let ph = -2.0 * PI * off * (i as f64 / fs).rem_euclid(1.0);
                let z = Complex32::new(raw[2 * i] as i8 as f32, raw[2 * i + 1] as i8 as f32) * Complex32::new(ph.cos() as f32, ph.sin() as f32);
                acc += z;
                k += 1;
                if k == dec {
                    blk += (acc / dec as f32).norm_sqr() as f64;
                    acc = Complex32::new(0.0, 0.0);
                    k = 0;
                    if (i + 1) % 20_000 == 0 {
                        p.push(blk / (20_000 / dec) as f64);
                        blk = 0.0;
                    }
                }
            }
            p.sort_by(|a, b| a.total_cmp(b));
            p[p.len() / 2]
        };
        println!("noise at 172.35 MHz in {:.1} kHz: {noise:.4} counts^2", bw / 1e3);
        let mut rng = Rng(21);
        let lp = speech_like((600.0 * RATE) as usize, &mut rng);
        // The channel at the DDC output for `secs` s with a carrier at `snr`
        // (None: no carrier) on [a, b) s.
        let make = |secs: f64, snr: Option<f64>, kind: &str, a_s: f64, b_s: f64, seed: u64| {
            let mut rng = Rng(seed);
            let n = (secs * fs) as usize;
            let amp = snr.map(|s| ((noise + 0.167 / dec as f64) * 10f64.powf(s / 10.0)).sqrt()).unwrap_or(0.0);
            let a = (-2.0 * PI * 3000.0 / fs).exp();
            let (mut m, mut ph) = (0.0f64, 0.0f64);
            let src = raw.len() / 2;
            let mut iq = Vec::with_capacity(2 * 1_000_000);
            let mut ddc = Ddc::new(fs, 48_000.0, off);
            let mut ch = Vec::new();
            let mut macc = (0.0f64, 0.0f64);
            let mut msum = [(0.0f64, 0.0f64); 2];
            for i in 0..n {
                let j = i % src;
                let (mut x, mut y) = (raw[2 * j] as i8 as f64, raw[2 * j + 1] as i8 as f64);
                let t = i as f64 / fs;
                if amp > 0.0 && t >= a_s && t < b_s {
                    let f = match kind {
                        "unmodulated" => 0.0,
                        "one pole" => {
                            m = a * m + (1.0 - a) * rng.gauss().0;
                            2500.0 * m / 0.097
                        }
                        _ => {
                            let p = (t * RATE) % (lp.len() - 2) as f64;
                            let k = p as usize;
                            let fr = p - k as f64;
                            2500.0 * (lp[k] * (1.0 - fr) + lp[k + 1] * fr)
                        }
                    };
                    ph += 2.0 * PI * (off + f) / fs;
                    x += amp * ph.cos();
                    y += amp * ph.sin();
                }
                // Uniform dither over one count (as a receiver's own noise
                // does before its ADC): without it a carrier below half a
                // count vanishes in the rounding of the 8-bit samples.
                x += rng.uniform() - 0.5;
                y += rng.uniform() - 0.5;
                let (qx, qy) = (x.round().clamp(-127.0, 127.0), y.round().clamp(-127.0, 127.0));
                // S/N as misura.py measures it: 12.5 kHz boxcar, on vs off.
                let mp = -2.0 * PI * off * (t % 1.0);
                macc.0 += qx * mp.cos() - qy * mp.sin();
                macc.1 += qx * mp.sin() + qy * mp.cos();
                if (i + 1) % dec == 0 {
                    let p = (macc.0 * macc.0 + macc.1 * macc.1) / (dec * dec) as f64;
                    let k = usize::from(t >= a_s + 1.0 && t < b_s - 1.0) + 2 * usize::from(t < a_s - 1.0 || t >= b_s + 1.0);
                    if k > 0 {
                        msum[k - 1].0 += p;
                        msum[k - 1].1 += 1.0;
                    }
                    macc = (0.0, 0.0);
                }
                iq.push(qx as i8);
                iq.push(qy as i8);
                if iq.len() == 2 * 1_000_000 {
                    ddc.process(&iq, &mut ch);
                    iq.clear();
                }
            }
            ddc.process(&iq, &mut ch);
            let (on, off_p) = (msum[0].0 / msum[0].1.max(1.0), msum[1].0 / msum[1].1.max(1.0));
            let measured = if msum[0].1 > 0.0 && msum[1].1 > 0.0 { 10.0 * ((on - off_p).max(1e-12) / off_p).log10() } else { f64::NAN };
            (ch, ddc.output_rate(), measured)
        };
        // Open intervals for one tuning.
        let squelch = |ch: &[Complex32], rate: f64, t: (f64, f32, f32, f64)| {
            let mut d = Demodulator::new(Mode::Nfm, rate, bw as f32);
            d.set_squelch_kind(SquelchKind::Noise);
            d.set_squelch(Some(-60.0));
            let mut out = Vec::new();
            d.process(&ch[..1_000], &mut out);
            d.nsq.tune(t.0, t.1, t.2, t.3);
            let mut iv = Vec::new();
            let mut at = None;
            let mut st = Vec::new();
            for c in ch[1_000..].chunks(1_000) {
                out.clear();
                d.process(c, &mut out);
                st.push(d.noise_squelch_reading().1);
                d.take_squelch_events(|i, open| {
                    let ti = i as f64 / rate;
                    if open {
                        at = Some(ti);
                    } else if let Some(s) = at.take() {
                        iv.push((s, ti));
                    }
                });
            }
            if let Some(s) = at {
                iv.push((s, ch.len() as f64 / rate));
            }
            if std::env::var_os("SWEEP_DEBUG").is_some() {
                let pw = |r: std::ops::Range<f64>| ch[(r.start * rate) as usize..(r.end * rate) as usize].iter().map(|z| z.norm_sqr() as f64).sum::<f64>() / ((r.end - r.start) * rate);
                println!("debug: channel power 0-5 s {:.3e}, 20-40 s {:.3e}, rate {rate}", pw(0.0..5.0), pw(20.0..40.0));
                let k = st.len();
                let mut on: Vec<f32> = st[k / 3..k * 2 / 3].to_vec();
                on.sort_by(|a, b| a.total_cmp(b));
                println!("debug: {} readings, median at half {:+.1} dB, first {:+.1}, last {:+.1}", k, on[on.len() / 2], st[10], st[k - 1]);
            }
            iv
        };
        let kinds = ["unmodulated", "speech", "one pole"];
        let quick = std::env::var_os("SWEEP_DEBUG").is_some();
        let cases: Vec<(&str, f64)> = kinds.iter().filter(|_| !quick).copied().chain(quick.then_some("unmodulated")).collect::<Vec<_>>().iter().flat_map(|&k| [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0].map(move |s| (k, s))).collect();
        let results: Vec<String> = std::thread::scope(|sc| {
            let hs: Vec<_> = cases
                .iter()
                .enumerate()
                .map(|(ci, &(kind, snr))| {
                    let make = &make;
                    let squelch = &squelch;
                    sc.spawn(move || {
                        let (ch, rate, measured) = make(60.0, Some(snr), kind, 10.0, 50.0, 100 + ci as u64);
                        let mut lines = String::new();
                        for &t in tunings {
                            let iv = squelch(&ch, rate, t);
                            let (a, b) = (10.0, 50.0);
                            let open: f64 = iv.iter().map(|&(s, e)| (e.min(b) - s.max(a)).max(0.0)).sum();
                            let first = iv.iter().filter(|&&(_, e)| e > a).map(|&(s, _)| (s - a).max(0.0)).next();
                            let trans = iv.iter().map(|&(s, e)| ((s > a && s < b) as u32 + (e > a && e < b) as u32) as f64).sum::<f64>() / ((b - a) / 60.0);
                            let outside = iv.iter().filter(|&&(s, _)| s < a - 0.2 || s > b + 0.2).count();
                            lines += &format!(
                                "{kind:12} {snr:4.1} dB (measured {measured:4.1}) | tau {:4.1} ms opens {:5.1} closes {:5.1} pers {:2.0} ms | open {:5.1} %, first opening {}, transitions/min {trans:4.1}, openings without carrier {outside}\n",
                                t.0 * 1e3,
                                t.1,
                                t.2,
                                t.3 * 1e3,
                                100.0 * open / (b - a),
                                first.map_or("-".to_string(), |f| format!("{f:.3} s"))
                            );
                        }
                        lines
                    })
                })
                .collect();
            let mut long: Vec<_> = [("unmodulated", Some(4.0)), ("speech", Some(4.0)), ("empty channel", None)]
                .into_iter()
                .filter(|_| !quick)
                .enumerate()
                .map(|(ci, (kind, snr))| {
                    let make = &make;
                    let squelch = &squelch;
                    sc.spawn(move || {
                        let (ch, rate, _) = make(600.0, snr, kind, 0.0, 600.0, 900 + ci as u64);
                        let measured = snr.map(|s| make(60.0, Some(s), kind, 10.0, 50.0, 950 + ci as u64).2);
                        let mut lines = String::new();
                        for &t in tunings {
                            let iv = squelch(&ch, rate, t);
                            let n = iv.iter().filter(|&&(s, _)| s > 0.5).count();
                            let open: f64 = iv.iter().map(|&(s, e)| e - s).sum();
                            lines += &format!("10 minutes, {kind} {} (measured {measured:?}): tau {:4.1} ms opens {:5.1} closes {:5.1} pers {:2.0} ms | openings {n}, open {open:.3} s\n", snr.map_or(String::new(), |s| format!("{s} dB")), t.0 * 1e3, t.1, t.2, t.3 * 1e3);
                        }
                        lines
                    })
                })
                .collect();
            let mut v: Vec<String> = hs.into_iter().map(|h| h.join().expect("thread")).collect();
            v.extend(long.drain(..).map(|h| h.join().expect("thread")));
            v
        });
        for r in results {
            print!("{r}");
        }
    }
}
