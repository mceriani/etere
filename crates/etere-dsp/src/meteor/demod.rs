//! Carrier search, carrier and symbol tracking: samples near 0 Hz in, soft
//! channel bits out (two per symbol, the first from I).
//!
//! Search: the fourth power of the matched-filtered signal has a line at
//! four times the carrier offset (QPSK and OQPSK alike); spectra of 8192
//! points are added over about a quarter of a second. The same spectra tell
//! the modulation and the symbol rate: QPSK has a line in |x|^2 at the
//! symbol rate, OQPSK lines in x^2 at twice the carrier plus and minus the
//! symbol rate. Tracking: a second-order decision-directed carrier loop
//! (OQPSK: I of a symbol with Q half a symbol later) and a Gardner timing
//! loop on a cubic interpolator at two samples per symbol.

use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

use super::consts::{ROLL_OFF, SYMBOL_RATE, SYMBOL_RATE_INTERLEAVED};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modulation {
    Qpsk,
    Oqpsk,
}

impl Modulation {
    pub fn name(self) -> &'static str {
        match self {
            Modulation::Qpsk => "qpsk",
            Modulation::Oqpsk => "oqpsk",
        }
    }
}

/// A transmission variant the demodulator can be set to. The interleaved
/// mode is the one at 80,000 symbols/s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hypothesis {
    pub modulation: Modulation,
    pub interleaved: bool,
}

impl Hypothesis {
    pub const ALL: [Hypothesis; 4] = [
        Hypothesis { modulation: Modulation::Oqpsk, interleaved: false },
        Hypothesis { modulation: Modulation::Qpsk, interleaved: false },
        Hypothesis { modulation: Modulation::Oqpsk, interleaved: true },
        Hypothesis { modulation: Modulation::Qpsk, interleaved: true },
    ];

    pub fn symbol_rate(self) -> f64 {
        if self.interleaved {
            SYMBOL_RATE_INTERLEAVED
        } else {
            SYMBOL_RATE
        }
    }
}

/// Points of the search spectra, and spectra added per decision.
const NFFT: usize = 8192;
const SPECTRA: usize = 8;
/// A line this many times the median of its spectrum (summed over 3 bins).
const LINE_MIN: f32 = 12.0;
/// A feature (mode) line this many times its median.
const FEATURE_MIN: f32 = 5.0;

/// The outcome of one search over [`SPECTRA`] spectra.
#[derive(Clone, Copy, Debug)]
pub struct Search {
    /// Carrier found, Hz from the demodulator's current frequency.
    pub offset_hz: Option<f64>,
    /// Strength of the line (times the median).
    pub line: f32,
    /// Feature strength of each of [`Hypothesis::ALL`].
    pub scores: [f32; 4],
}

impl Search {
    /// The variant the features point to, if one stands out.
    pub fn best(&self) -> Option<Hypothesis> {
        let (i, &s) = self.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        (s >= FEATURE_MIN).then_some(Hypothesis::ALL[i])
    }
}

struct Acq {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    buf: Vec<Complex32>,
    work: [Vec<Complex32>; 3],
    scratch: Vec<Complex32>,
    /// Added spectra of x^4, x^2 and |x|^2 (natural FFT order).
    acc: [Vec<f32>; 3],
    spectra: usize,
}

impl Acq {
    fn new() -> Acq {
        let fft = FftPlanner::new().plan_fft_forward(NFFT);
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let window = (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()) as f32).collect();
        let z = || vec![Complex32::new(0.0, 0.0); NFFT];
        Acq { fft, window, buf: Vec::with_capacity(NFFT), work: [z(), z(), z()], scratch, acc: [vec![0.0; NFFT], vec![0.0; NFFT], vec![0.0; NFFT]], spectra: 0 }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.spectra = 0;
        for a in self.acc.iter_mut() {
            a.iter_mut().for_each(|v| *v = 0.0);
        }
    }

    fn heap_bytes(&self) -> usize {
        NFFT * (4 + 8 + 3 * 8 + 3 * 4) + self.scratch.len() * 8
    }

    /// One sample; a search result every SPECTRA blocks.
    fn push(&mut self, z: Complex32, fs: f64, search_hz: f64) -> Option<Search> {
        self.buf.push(z);
        if self.buf.len() < NFFT {
            return None;
        }
        // Normalise the block so that every block weighs the same.
        let p = self.buf.iter().map(|v| v.norm_sqr()).sum::<f32>() / NFFT as f32;
        let g = if p > 0.0 { 1.0 / p.sqrt() } else { 0.0 };
        for (i, &v) in self.buf.iter().enumerate() {
            let v = v * g;
            let w = self.window[i];
            let v2 = v * v;
            self.work[0][i] = v2 * v2 * w;
            self.work[1][i] = v2 * w;
            self.work[2][i] = Complex32::new(v.norm_sqr() * w, 0.0);
        }
        self.buf.clear();
        for k in 0..3 {
            self.fft.process_with_scratch(&mut self.work[k], &mut self.scratch);
            for (a, v) in self.acc[k].iter_mut().zip(self.work[k].iter()) {
                *a += v.norm_sqr();
            }
        }
        self.spectra += 1;
        if self.spectra < SPECTRA {
            return None;
        }
        let r = self.evaluate(fs, search_hz);
        self.reset();
        Some(r)
    }

    fn evaluate(&mut self, fs: f64, search_hz: f64) -> Search {
        let bin_hz = fs / NFFT as f64;
        let bin = |f: f64| -> usize { ((f / bin_hz).round() as i64).rem_euclid(NFFT as i64) as usize };
        let med = |a: &[f32]| -> f32 {
            let mut c = a.to_vec();
            let mid = c.len() / 2;
            *c.select_nth_unstable_by(mid, |x, y| x.total_cmp(y)).1
        };
        let line3 = |a: &[f32], k: usize| a[(k + NFFT - 1) % NFFT] + a[k] + a[(k + 1) % NFFT];
        let a4 = &self.acc[0];
        let m4 = med(a4).max(1e-30);
        let reach = ((4.0 * search_hz / bin_hz).ceil() as i64).min(NFFT as i64 / 2 - 2);
        let (mut best, mut bk) = (0f32, 0i64);
        for k in -reach..=reach {
            let v = line3(a4, k.rem_euclid(NFFT as i64) as usize);
            if v > best {
                best = v;
                bk = k;
            }
        }
        let line = best / (3.0 * m4);
        let mut scores = [0f32; 4];
        let offset_hz = if line >= LINE_MIN {
            let k = bk.rem_euclid(NFFT as i64) as usize;
            let (l, c, r) = (a4[(k + NFFT - 1) % NFFT].max(1e-30).ln(), a4[k].max(1e-30).ln(), a4[(k + 1) % NFFT].max(1e-30).ln());
            let den = l - 2.0 * c + r;
            let frac = if den.abs() > 1e-12 { (0.5 * (l - r) / den).clamp(-0.5, 0.5) } else { 0.0 };
            let fc = (bk as f64 + frac as f64) * bin_hz / 4.0;
            let (m2, ma) = (med(&self.acc[1]).max(1e-30), med(&self.acc[2]).max(1e-30));
            let peak = |a: &[f32], f: f64| -> f32 {
                let k = bin(f) as i64;
                (-2..=2).map(|d| a[(k + d).rem_euclid(NFFT as i64) as usize]).fold(0.0, f32::max)
            };
            for (i, h) in Hypothesis::ALL.iter().enumerate() {
                let rs = h.symbol_rate();
                scores[i] = match h.modulation {
                    Modulation::Qpsk => 0.5 * (peak(&self.acc[2], rs) + peak(&self.acc[2], -rs)) / ma,
                    Modulation::Oqpsk => 0.5 * (peak(&self.acc[1], 2.0 * fc + rs) + peak(&self.acc[1], 2.0 * fc - rs)) / m2,
                };
            }
            Some(fc)
        } else {
            None
        };
        Search { offset_hz, line, scores }
    }
}

/// Root-raised-cosine taps at `sps` samples per symbol, `span` symbols each side.
fn rrc(sps: f64, alpha: f64, span: f64) -> Vec<f32> {
    let n = (span * sps).ceil() as i64;
    let mut h: Vec<f64> = (-n..=n)
        .map(|i| {
            let t = i as f64 / sps;
            if t.abs() < 1e-9 {
                1.0 - alpha + 4.0 * alpha / std::f64::consts::PI
            } else if ((4.0 * alpha * t).abs() - 1.0).abs() < 1e-9 {
                alpha / 2f64.sqrt()
                    * ((1.0 + 2.0 / std::f64::consts::PI) * (std::f64::consts::PI / (4.0 * alpha)).sin()
                        + (1.0 - 2.0 / std::f64::consts::PI) * (std::f64::consts::PI / (4.0 * alpha)).cos())
            } else {
                let pt = std::f64::consts::PI * t;
                ((pt * (1.0 - alpha)).sin() + 4.0 * alpha * t * (pt * (1.0 + alpha)).cos()) / (pt * (1.0 - (4.0 * alpha * t).powi(2)))
            }
        })
        .collect();
    let s: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= s);
    h.into_iter().map(|v| v as f32).collect()
}

/// Loop gains of a second-order loop (normalised bandwidth `bt`, damping 0.707).
fn gains(bt: f64) -> (f64, f64) {
    let z = std::f64::consts::FRAC_1_SQRT_2;
    let th = bt / (z + 0.25 / z);
    let d = 1.0 + 2.0 * z * th + th * th;
    (4.0 * z * th / d, 4.0 * th * th / d)
}

/// Carrier loop bandwidth (Hz) and timing loop bandwidth (share of the symbol rate).
const PLL_HZ: f64 = 150.0;
const TIMING_BT: f64 = 0.004;
/// Soft values: the mean amplitude maps to this.
const SOFT_SCALE: f32 = 32.0;

pub struct Demod {
    fs: f64,
    hyp: Hypothesis,
    // Mixer (the carrier loop's oscillator).
    phasor: Complex64,
    step: Complex64,
    omega: f64,
    nco_n: u32,
    pll_on: bool,
    pll_kp: f64,
    pll_ki: f64,
    // Matched filter.
    taps: Vec<f32>,
    ring: Vec<Complex32>,
    rpos: usize,
    // Interpolator.
    hist: [Complex32; 8],
    n_mf: i64,
    t_next: f64,
    half: f64,
    t_int: f64,
    t_kp: f64,
    t_ki: f64,
    half_idx: u64,
    /// Last interpolated samples: [two back, one back].
    prev: [Complex32; 2],
    /// OQPSK: I of the symbol before.
    oq_i_prev: f32,
    amp: f32,
    /// Mean of -cos(4 phase error): about 1 when the carrier is held, 0 on noise.
    lock: f32,
    acq: Acq,
    searching: bool,
    search_hz: f64,
}

impl Demod {
    pub fn new(fs: f64, search_hz: f64) -> Demod {
        let mut d = Demod {
            fs,
            hyp: Hypothesis::ALL[0],
            phasor: Complex64::new(1.0, 0.0),
            step: Complex64::new(1.0, 0.0),
            omega: 0.0,
            nco_n: 0,
            pll_on: false,
            pll_kp: 0.0,
            pll_ki: 0.0,
            taps: Vec::new(),
            ring: Vec::new(),
            rpos: 0,
            hist: [Complex32::new(0.0, 0.0); 8],
            n_mf: 0,
            t_next: 4.0,
            half: 1.0,
            t_int: 0.0,
            t_kp: 0.0,
            t_ki: 0.0,
            half_idx: 0,
            prev: [Complex32::new(0.0, 0.0); 2],
            oq_i_prev: 0.0,
            amp: 0.0,
            lock: 0.0,
            acq: Acq::new(),
            searching: true,
            search_hz,
        };
        d.set_hypothesis(Hypothesis::ALL[0]);
        d
    }

    pub fn hypothesis(&self) -> Hypothesis {
        self.hyp
    }

    /// Sets the variant: matched filter and loops for its symbol rate.
    pub fn set_hypothesis(&mut self, h: Hypothesis) {
        self.hyp = h;
        let rs = h.symbol_rate();
        let sps = self.fs / rs;
        self.taps = rrc(sps, ROLL_OFF, 5.0);
        self.ring = vec![Complex32::new(0.0, 0.0); 2 * self.taps.len()];
        self.rpos = 0;
        self.half = sps / 2.0;
        self.t_int = 0.0;
        let (kp, ki) = gains(TIMING_BT);
        self.t_kp = kp * sps;
        self.t_ki = ki * sps;
        let (kp, ki) = gains(PLL_HZ / rs);
        // Phase detector gain about 2 after normalisation.
        self.pll_kp = kp / 2.0;
        self.pll_ki = ki / 2.0;
    }

    /// Carrier offset now (Hz from the stream's 0 Hz).
    pub fn freq_hz(&self) -> f64 {
        self.omega * self.fs / (2.0 * std::f64::consts::PI)
    }

    /// Moves the oscillator to `hz` and starts the carrier loop.
    pub fn set_freq_hz(&mut self, hz: f64) {
        self.omega = 2.0 * std::f64::consts::PI * hz / self.fs;
        self.step = Complex64::from_polar(1.0, self.omega);
        self.pll_on = true;
        self.lock = 0.0;
    }

    /// No carrier: the loop stops and the oscillator goes back to 0 Hz.
    pub fn drop_carrier(&mut self) {
        self.pll_on = false;
        self.omega = 0.0;
        self.step = Complex64::new(1.0, 0.0);
        self.lock = 0.0;
    }

    pub fn carrier_on(&self) -> bool {
        self.pll_on
    }

    pub fn lock_metric(&self) -> f32 {
        self.lock
    }

    /// Whether the carrier search runs (it costs three FFTs per 8192 samples).
    pub fn set_searching(&mut self, on: bool) {
        if on != self.searching {
            self.searching = on;
            self.acq.reset();
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.acq.heap_bytes() + self.ring.len() * 8 + self.taps.len() * 4
    }

    /// Samples in; soft pairs out (and search results, when one is due).
    pub fn process(&mut self, input: &[Complex32], soft: &mut Vec<[i8; 2]>, searches: &mut Vec<Search>) {
        let nt = self.taps.len();
        for &x in input {
            // Oscillator.
            let p = self.phasor;
            let y = Complex32::new((x.re as f64 * p.re + x.im as f64 * p.im) as f32, (x.im as f64 * p.re - x.re as f64 * p.im) as f32);
            self.phasor = p * self.step;
            self.nco_n += 1;
            if self.nco_n >= 1024 {
                self.nco_n = 0;
                self.phasor /= self.phasor.norm();
                self.step = Complex64::from_polar(1.0, self.omega);
            }
            // Matched filter.
            self.ring[self.rpos] = y;
            self.ring[self.rpos + nt] = y;
            self.rpos = (self.rpos + 1) % nt;
            let w = &self.ring[self.rpos..self.rpos + nt];
            let mut acc = Complex32::new(0.0, 0.0);
            for (v, &h) in w.iter().zip(self.taps.iter()) {
                acc += v * h;
            }
            if self.searching {
                if let Some(s) = self.acq.push(acc, self.fs, self.search_hz) {
                    searches.push(s);
                }
            }
            self.hist[(self.n_mf & 7) as usize] = acc;
            self.n_mf += 1;
            if !self.pll_on {
                // No carrier: nothing to demodulate (timing catches up when
                // one is found).
                continue;
            }
            // Interpolated samples due (needs t-1 .. t+2 in the history).
            while self.t_next <= (self.n_mf - 3) as f64 {
                if self.t_next < (self.n_mf - 7) as f64 {
                    // Far behind (start, or a jump): catch up.
                    self.t_next = (self.n_mf - 4) as f64;
                }
                let i = self.t_next.floor();
                let mu = (self.t_next - i) as f32;
                let i = i as i64;
                let g = |k: i64| self.hist[(k & 7) as usize];
                let c0 = -mu * (mu - 1.0) * (mu - 2.0) / 6.0;
                let c1 = (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0;
                let c2 = -(mu + 1.0) * mu * (mu - 2.0) / 2.0;
                let c3 = (mu + 1.0) * mu * (mu - 1.0) / 6.0;
                let z = g(i - 1) * c0 + g(i) * c1 + g(i + 1) * c2 + g(i + 2) * c3;
                self.t_next += self.half;
                self.half_sample(z, soft);
            }
        }
    }

    fn half_sample(&mut self, z: Complex32, soft: &mut Vec<[i8; 2]>) {
        let k = self.half_idx;
        self.half_idx += 1;
        let [p2, p1] = self.prev;
        self.prev = [p1, z];
        let (a, b, et) = match self.hyp.modulation {
            Modulation::Qpsk => {
                if k & 1 == 1 {
                    return;
                }
                // z on time, p1 mid, p2 the symbol before.
                let et = (z.re - p2.re) * p1.re + (z.im - p2.im) * p1.im;
                (z.re, z.im, et)
            }
            Modulation::Oqpsk => {
                if k & 1 == 0 {
                    return;
                }
                // p1: I on time (Q mid); z: Q on time (I mid of the next).
                // I: (p1 - I two back) * Q-time sample before p1, i.e. p2.
                // Q: (z - Q two back) * p1.
                let et = (p1.re - self.oq_i_prev) * p2.re + (z.im - p2.im) * p1.im;
                self.oq_i_prev = p1.re;
                (p1.re, z.im, et)
            }
        };
        let mag = 0.5 * (a.abs() + b.abs());
        self.amp = if self.amp == 0.0 { mag.max(1e-12) } else { self.amp + (mag - self.amp) / 512.0 };
        let amp = self.amp.max(1e-12);
        // Timing (e > 0: sampling late).
        let e = (et / (amp * amp)).clamp(-4.0, 4.0) as f64;
        self.t_int += self.t_ki * e;
        self.t_int = self.t_int.clamp(-0.01 * self.half, 0.01 * self.half);
        self.t_next -= self.t_kp * e + self.t_int;
        // Carrier.
        let (na, nb) = (a / amp, b / amp);
        let r2 = (na * na + nb * nb).max(1e-12);
        let re4 = (na * na - nb * nb).powi(2) - 4.0 * na * na * nb * nb;
        self.lock += (-re4 / (r2 * r2) - self.lock) / 2048.0;
        if self.pll_on {
            let ep = (na.signum() * nb - nb.signum() * na).clamp(-3.0, 3.0) as f64;
            let dphi = self.pll_kp * ep;
            let dom = self.pll_ki * ep / (2.0 * self.half);
            self.omega += dom;
            self.phasor *= Complex64::new(1.0 - 0.5 * dphi * dphi, dphi);
            self.step *= Complex64::new(1.0 - 0.5 * dom * dom, dom);
        }
        let q = |v: f32| (v * SOFT_SCALE).round().clamp(-127.0, 127.0) as i8;
        soft.push([q(na), q(nb)]);
    }
}
