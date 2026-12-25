//! From the samples of one channel to what one second of signal says about
//! the beacon: the carrier (frequency, level against the noise), then its
//! amplitude modulation, taken in phase with the carrier followed over a
//! sixth of a second (at 14 dBHz that costs less than 1 dB), in three parts:
//! around 30 Hz, around the sub-carrier, around the identifier's tone.
//!
//! Everything is divided by the noise density of its second, so seconds of
//! different level (fading, a gain that was changed) add up with the weight
//! they deserve: `g` below is the energy of the carrier over the noise
//! density, the tone of an amplitude modulation of depth m has amplitude
//! m/2 g, and the noise of such a sum has the variance g/2.

use crate::Decim;
use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};
use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::sync::Arc;

/// The carrier is searched this far from the channel, Hz: the station's own
/// error and the receiver's.
const SEARCH_HZ: f64 = 2_200.0;
/// The noise is measured between these distances from the carrier's channel.
const NOISE_LO_HZ: f64 = 3_200.0;
const NOISE_HI_HZ: f64 = 8_200.0;
/// Seconds of spectrum added up in the search.
const SPECTRA: usize = 6;
/// The peak of 1...6 seconds of spectrum is a carrier from this many times
/// the noise (once in 10^9 bins of noise alone).
const PEAK_MIN: [f32; SPECTRA] = [20.7, 12.2, 9.1, 7.5, 6.5, 5.8];
/// The sub-carrier's nominal frequency, Hz, taken to 0 in [`Second::sub`].
pub const SUBCARRIER_HZ: f64 = 9_960.0;
/// The identifier's tone, Hz, likewise.
pub const TONE_HZ: f64 = 1_020.0;
/// Rate of the identifier's stream, samples/s.
pub const TONE_RATE: f64 = 100.0;
/// Rate of the two narrow streams, samples/s, at least.
const NARROW_RATE: f64 = 1_600.0;

/// One second of the channel.
#[derive(Default)]
pub struct Second {
    /// Carrier: frequency in the channel, Hz; C/N0 as a ratio, this second
    /// (0 when nothing is there).
    pub carrier: Option<f64>,
    pub level: f64,
    /// Another carrier than the last second's (or the first one).
    pub new_carrier: bool,
    /// Energy of the carrier over the noise density.
    pub g: f64,
    /// Index of the first sample of `low` and `sub`.
    pub first: u64,
    /// The modulation up to several hundred Hz, and around the sub-carrier.
    pub low: Vec<f32>,
    pub sub: Vec<Complex32>,
    /// Around the identifier's tone, at [`TONE_RATE`].
    pub tone: Vec<Complex32>,
}

pub struct Front {
    fs: f64,
    /// Samples of a second.
    n: usize,
    fft: Arc<dyn Fft<f32>>,
    win: Vec<f32>,
    /// Sum of the squares of the window.
    win2: f64,
    buf: Vec<Complex32>,
    scratch: Vec<Complex32>,
    /// Power in the bins of the search, one per second, each over its noise.
    spectra: VecDeque<Vec<f32>>,
    sum: Vec<f32>,
    /// Carrier followed, Hz, and the oscillator's phase, turns.
    f0: Option<f64>,
    last_f: f64,
    phase: f64,
    /// Samples at 0 Hz, over the noise: the last ones wait for the carrier's
    /// mean around them.
    z: Vec<Complex32>,
    len: usize,
    am: Vec<Complex32>,
    dec: [Decim; 2],
    mixed: Vec<Complex32>,
    out: Vec<Complex32>,
    /// Oscillators of the sub-carrier and of the tone, turns.
    osc: [f64; 2],
    tone_acc: (Complex32, f64),
    count: u64,
}

impl Front {
    pub fn new(fs: f64) -> Front {
        let n = fs.round() as usize;
        let m = n.next_power_of_two();
        let fft = FftPlanner::new().plan_fft_forward(m);
        let win: Vec<f32> = (0..n).map(|i| (0.5 - 0.5 * (TAU * (i as f64 + 0.5) / n as f64).cos()) as f32).collect();
        let len = (fs / 6.0).round() as usize | 1;
        Front {
            fs,
            n,
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            fft,
            win2: win.iter().map(|w| f64::from(w * w)).sum(),
            win,
            buf: Vec::with_capacity(m),
            spectra: VecDeque::with_capacity(SPECTRA),
            sum: Vec::new(),
            f0: None,
            last_f: 0.0,
            phase: 0.0,
            z: vec![Complex32::default(); len - 1],
            len,
            am: Vec::with_capacity(n),
            dec: [Decim::new(fs, NARROW_RATE), Decim::new(fs, NARROW_RATE)],
            mixed: Vec::with_capacity(n),
            out: Vec::new(),
            osc: [0.0; 2],
            tone_acc: (Complex32::default(), 0.0),
            count: 0,
        }
    }

    /// Samples it takes at a time.
    pub fn block(&self) -> usize {
        self.n
    }

    /// Rate of [`Second::low`] and [`Second::sub`].
    pub fn narrow_rate(&self) -> f64 {
        self.dec[0].output_rate()
    }

    pub fn memory_bytes(&self) -> usize {
        8 * (self.buf.capacity() + self.z.capacity() + self.am.capacity() + self.mixed.capacity() + self.out.capacity() + self.scratch.len())
            + 4 * (self.win.len() + self.sum.capacity() + self.spectra.iter().map(|s| s.capacity()).sum::<usize>())
    }

    /// One second of the channel ([`Front::block`] samples).
    pub fn second(&mut self, x: &[Complex32]) -> Second {
        let mut s = Second { first: self.count, ..Default::default() };
        let noise = self.spectrum(x);
        self.find(&mut s);
        self.demodulate(x, noise, &mut s);
        self.count += s.low.len() as u64;
        s
    }

    fn bin_hz(&self) -> f64 {
        self.fs / self.win.len().next_power_of_two() as f64
    }

    /// The spectrum of the second, kept over its noise; the noise density
    /// (power per Hz, full scale 1).
    fn spectrum(&mut self, x: &[Complex32]) -> f64 {
        self.buf.clear();
        self.buf.extend(x.iter().zip(&self.win).map(|(a, w)| a * w));
        let m = self.fft.len();
        self.buf.resize(m, Complex32::default());
        self.fft.process_with_scratch(&mut self.buf, &mut self.scratch);
        let hz = self.bin_hz();
        let at = |f: f64| (f / hz).round() as i64;
        let p = |k: i64| self.buf[k.rem_euclid(m as i64) as usize].norm_sqr();
        let mut floor: Vec<f32> = (at(NOISE_LO_HZ)..at(NOISE_HI_HZ)).step_by(2).flat_map(|k| [p(k), p(-k)]).collect();
        let mid = floor.len() / 2;
        // Median of an exponential distribution: ln 2 times its mean.
        let mean = f64::from(*floor.select_nth_unstable_by(mid, f32::total_cmp).1).max(1e-20) / std::f64::consts::LN_2;
        let k = at(SEARCH_HZ + 10.0);
        let scale = (1.0 / mean) as f32;
        let row: Vec<f32> = (-k..=k).map(|i| p(i) * scale).collect();
        if self.spectra.len() == SPECTRA {
            self.spectra.pop_front();
        }
        self.spectra.push_back(row);
        mean / (self.win2 * self.fs)
    }

    /// The carrier: the strongest line of the last seconds, the one followed
    /// before unless another is twice as strong.
    fn find(&mut self, s: &mut Second) {
        let hz = self.bin_hz();
        let bins = self.spectra[0].len();
        let half = bins as i64 / 2;
        self.sum.clear();
        self.sum.resize(bins, 0.0);
        for r in &self.spectra {
            for (a, b) in self.sum.iter_mut().zip(r) {
                *a += b;
            }
        }
        let edge = ((10.0 / hz) as usize).max(1);
        let best = |lo: usize, hi: usize| (lo..hi).max_by(|&a, &b| self.sum[a].total_cmp(&self.sum[b])).expect("not empty");
        let mut top = best(edge, bins - edge);
        if let Some(f) = self.f0 {
            let k = ((f / hz).round() as i64 + half) as usize;
            let w = (4.0 / hz).ceil() as usize;
            let near = best(k.saturating_sub(w).max(edge), (k + w + 1).min(bins - edge));
            if self.sum[near] * 2.0 > self.sum[top] {
                top = near;
            }
        }
        let n = self.spectra.len();
        if self.sum[top] < PEAK_MIN[n - 1] * n as f32 {
            self.f0 = None;
            return;
        }
        let (a, b, c) = (self.sum[top - 1], self.sum[top], self.sum[top + 1]);
        let d = f64::from(0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-9)).clamp(-0.5, 0.5);
        let f = ((top as i64 - half) as f64 + d) * hz;
        s.new_carrier = self.f0.is_none_or(|o| (o - f).abs() > 6.0);
        self.f0 = Some(f);
        s.carrier = Some(f);
        // This second alone; a Hann window is 1.5 Hz wide.
        let w = (2.0 / hz) as usize;
        let row = self.spectra.back().expect("one was just added");
        let peak = row[top.saturating_sub(w)..(top + w + 1).min(bins)].iter().fold(0.0f32, |m, &v| m.max(v));
        s.level = 1.5 * f64::from(peak - 1.0).max(0.0);
    }

    fn demodulate(&mut self, x: &[Complex32], noise: f64, s: &mut Second) {
        // To 0 Hz, over the noise. Without a carrier the oscillator stays.
        let f = self.f0.unwrap_or(self.last_f);
        self.last_f = f;
        let scale = (1.0 / noise.max(1e-30)).sqrt();
        let step = Complex64::from_polar(1.0, -TAU * f / self.fs);
        let mut r = Complex64::from_polar(scale, -TAU * self.phase);
        self.z.extend(x.iter().map(|v| {
            let y = Complex32::new(r.re as f32, r.im as f32) * v;
            r *= step;
            y
        }));
        self.phase = (self.phase + f / self.fs * x.len() as f64).fract();
        // In phase with the mean over `len` samples around each, whose
        // response is zero at 30 Hz: neither the 30 Hz nor anything above
        // changes the reference.
        let half = self.len / 2;
        let inv = 1.0 / self.len as f64;
        let mut acc: Complex64 = self.z[..self.len - 1].iter().map(|v| Complex64::new(f64::from(v.re), f64::from(v.im))).sum();
        self.am.clear();
        let mut energy = 0.0;
        for i in 0..x.len() {
            let v = self.z[i + self.len - 1];
            acc += Complex64::new(f64::from(v.re), f64::from(v.im));
            let c = Complex32::new((acc.re * inv) as f32, (acc.im * inv) as f32);
            let o = self.z[i];
            acc -= Complex64::new(f64::from(o.re), f64::from(o.im));
            let y = self.z[i + half] - c;
            self.am.push(Complex32::new(y.re * c.re + y.im * c.im, 0.0));
            energy += f64::from(c.norm_sqr());
        }
        self.z.drain(..x.len());
        s.g = energy / self.fs;
        // Its three parts, through the same filter where they are compared.
        self.out.clear();
        self.dec[0].process(&self.am, &mut self.out);
        s.low = self.out.iter().map(|v| v.re).collect();
        self.mix(0, SUBCARRIER_HZ);
        s.sub = Vec::with_capacity(s.low.len() + 1);
        self.dec[1].process(&self.mixed, &mut s.sub);
        self.mix(1, TONE_HZ);
        s.tone = Vec::with_capacity(TONE_RATE as usize + 1);
        let per = TONE_RATE / self.fs;
        for v in &self.mixed {
            self.tone_acc.0 += v;
            self.tone_acc.1 += per;
            if self.tone_acc.1 >= 1.0 {
                self.tone_acc.1 -= 1.0;
                s.tone.push(self.tone_acc.0 * (1.0 / self.fs) as f32);
                self.tone_acc.0 = Complex32::default();
            }
        }
    }

    fn mix(&mut self, i: usize, hz: f64) {
        let step = Complex64::from_polar(1.0, -TAU * hz / self.fs);
        let mut r = Complex64::from_polar(1.0, -TAU * self.osc[i]);
        self.mixed.clear();
        self.mixed.extend(self.am.iter().map(|v| {
            let y = Complex32::new(r.re as f32 * v.re, r.im as f32 * v.re);
            r *= step;
            y
        }));
        self.osc[i] = (self.osc[i] + hz / self.fs * self.am.len() as f64).fract();
    }
}
