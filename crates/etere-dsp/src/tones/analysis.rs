//! Measurement tools for the survey (`--tone-test --analyse`): precise line
//! estimate in a band, DCS bit recovery on a stretch, tonal frames of the
//! voice branch. Batch functions on stored stretches, not the live
//! detectors.

use num_complex::Complex32;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// A spectral line found by [`line_in_band`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Line {
    pub hz: f64,
    /// Peak amplitude (Hz of deviation for a discriminator input).
    pub amp: f64,
    /// Line power over the median bin power in the band, dB.
    pub snr_db: f64,
}

fn hann(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / n as f64).cos()).collect()
}

/// Strongest line between `lo` and `hi` Hz in `x` (mean removed, Hann
/// window, zero-padded to at least 8x for a parabolic peak on a fine grid).
pub fn line_in_band(x: &[f32], rate: f64, lo: f64, hi: f64) -> Option<Line> {
    let n = x.len();
    if n < 16 {
        return None;
    }
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let w = hann(n);
    let wsum: f64 = w.iter().sum();
    let size = (8 * n).next_power_of_two().max(1 << 14);
    let mut buf = vec![Complex32::new(0.0, 0.0); size];
    for i in 0..n {
        buf[i].re = ((x[i] as f64 - mean) * w[i]) as f32;
    }
    FftPlanner::new().plan_fft_forward(size).process(&mut buf);
    let df = rate / size as f64;
    let (a, b) = (((lo / df).ceil() as usize).max(1), ((hi / df).floor() as usize).min(size / 2 - 2));
    if b <= a + 2 {
        return None;
    }
    let p: Vec<f64> = (a - 1..=b + 1).map(|k| buf[k].norm_sqr() as f64).collect();
    let mut kmax = 1;
    for k in 1..p.len() - 1 {
        if p[k] > p[kmax] {
            kmax = k;
        }
    }
    let (l, c, r) = (p[kmax - 1].max(1e-30).ln(), p[kmax].max(1e-30).ln(), p[kmax + 1].max(1e-30).ln());
    let den = l - 2.0 * c + r;
    let delta = if den.abs() > 1e-12 { (0.5 * (l - r) / den).clamp(-0.5, 0.5) } else { 0.0 };
    let peak = (c - 0.25 * (l - r) * delta).exp();
    let mut sorted = p[1..p.len() - 1].to_vec();
    sorted.sort_by(|u, v| u.total_cmp(v));
    let median = sorted[sorted.len() / 2].max(1e-30);
    Some(Line { hz: (a - 1 + kmax) as f64 * df + delta * df, amp: 2.0 * peak.sqrt() / wsum, snr_db: 10.0 * (peak / median).log10() })
}

/// Amplitude of the component at `hz` over `x` (rectangular window, mean
/// removed).
pub fn goertzel_amp(x: &[f32], rate: f64, hz: f64) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let w = 2.0 * PI * hz / rate;
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in x.iter().enumerate() {
        let a = w * i as f64;
        re += (v as f64 - mean) * a.cos();
        im -= (v as f64 - mean) * a.sin();
    }
    2.0 * (re * re + im * im).sqrt() / n as f64
}

/// DCS bit recovery on a stretch of the sub-audible branch: the moving
/// average over one word (23 bits, removes the carrier offset and the
/// word's own mean) is subtracted, then a Gardner timing loop samples one
/// value per bit. Returns the soft bit values (positive = 1) and the final
/// bit rate of the loop.
pub fn dcs_soft_bits(x: &[f32], rate: f64, bit_rate: f64) -> (Vec<f32>, f64) {
    let spb = rate / bit_rate;
    let l = (23.0 * spb).round() as usize;
    if x.len() < 2 * l {
        return (Vec::new(), bit_rate);
    }
    // Centred moving average over l samples.
    let mut cum = Vec::with_capacity(x.len() + 1);
    cum.push(0.0f64);
    for &v in x {
        cum.push(cum[cum.len() - 1] + v as f64);
    }
    let half = l / 2;
    let y: Vec<f32> = (0..x.len())
        .map(|i| {
            let lo = i.saturating_sub(half).min(x.len() - l);
            x[i] - ((cum[lo + l] - cum[lo]) / l as f64) as f32
        })
        .collect();
    let rms = (y.iter().map(|&v| (v * v) as f64).sum::<f64>() / y.len() as f64).sqrt().max(1e-6) as f32;
    let interp = |t: f64| -> f32 {
        let i = t.floor() as usize;
        let f = (t - i as f64) as f32;
        if i + 1 >= y.len() {
            return 0.0;
        }
        y[i] * (1.0 - f) + y[i + 1] * f
    };
    let mut out = Vec::new();
    let mut step = spb;
    let mut t = spb;
    let mut prev = interp(t - spb);
    while t + 1.0 < y.len() as f64 {
        let cur = interp(t);
        let mid = interp(t - step / 2.0);
        let e = ((cur - prev) * mid / (rms * rms)) as f64;
        let e = e.clamp(-1.0, 1.0);
        t -= 0.06 * e * spb * 0.5;
        step -= 0.002 * e * spb * 0.5;
        step = step.clamp(spb * 0.97, spb * 1.03);
        out.push(cur);
        prev = cur;
        t += step;
    }
    (out, rate / step)
}

/// One frame of the voice-band tone analysis.
#[derive(Clone, Copy, Debug, Default)]
pub struct ToneFrame {
    /// Rms of the frame, Hz of deviation (mean removed).
    pub rms: f32,
    /// Strongest and second strongest peak between 250 and 3500 Hz.
    pub f1: f32,
    pub f2: f32,
    /// Share of the 250-3500 Hz energy within +-1 bin of each peak.
    pub s1: f32,
    pub s2: f32,
    /// Peak amplitudes, Hz of deviation.
    pub a1: f32,
    pub a2: f32,
}

/// Tonal frames of the voice branch: FFT of 256 points (Hann), one frame
/// every `hop` samples.
pub struct ToneFrames {
    rate: f64,
    n: usize,
    hop: usize,
    buf: Vec<f32>,
    w: Vec<f32>,
    wsum: f32,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    tmp: Vec<Complex32>,
}

impl ToneFrames {
    pub fn new(rate: f64, hop_s: f64) -> Self {
        let n = 256;
        let w: Vec<f32> = hann(n).into_iter().map(|v| v as f32).collect();
        let wsum = w.iter().sum();
        ToneFrames { rate, n, hop: (hop_s * rate).round() as usize, buf: Vec::new(), w, wsum, fft: FftPlanner::new().plan_fft_forward(n), tmp: vec![Complex32::new(0.0, 0.0); n] }
    }

    pub fn hop(&self) -> usize {
        self.hop
    }

    pub fn push(&mut self, x: &[f32], out: &mut Vec<ToneFrame>) {
        self.buf.extend_from_slice(x);
        let n = self.n;
        let df = self.rate / n as f64;
        let (a, b) = ((250.0 / df).ceil() as usize, (3500.0 / df).floor() as usize);
        let mut start = 0;
        while start + n <= self.buf.len() {
            let fr = &self.buf[start..start + n];
            let mean = fr.iter().sum::<f32>() / n as f32;
            let mut e = 0.0;
            for i in 0..n {
                let v = fr[i] - mean;
                e += v * v;
                self.tmp[i] = Complex32::new(v * self.w[i], 0.0);
            }
            self.fft.process(&mut self.tmp);
            let p: Vec<f32> = (0..=n / 2).map(|k| self.tmp[k].norm_sqr()).collect();
            let band: f32 = p[a..=b].iter().sum::<f32>().max(1e-20);
            let peak = |excl: Option<usize>| -> usize {
                let mut km = a;
                let mut best = -1.0;
                for (k, &pk) in p.iter().enumerate().take(b + 1).skip(a) {
                    if excl.is_some_and(|x| k.abs_diff(x) <= 2) {
                        continue;
                    }
                    if pk > best {
                        best = pk;
                        km = k;
                    }
                }
                km
            };
            let k1 = peak(None);
            let k2 = peak(Some(k1));
            let est = |k: usize| -> (f32, f32, f32) {
                let (l, c, r) = (p[k - 1].max(1e-20).ln(), p[k].max(1e-20).ln(), p[k + 1].max(1e-20).ln());
                let den = l - 2.0 * c + r;
                let d = if den.abs() > 1e-9 { (0.5 * (l - r) / den).clamp(-0.5, 0.5) } else { 0.0 };
                let share = (p[k - 1] + p[k] + p[k + 1]) / band;
                let amp = 2.0 * (c - 0.25 * (l - r) * d).exp().sqrt() / self.wsum;
                ((k as f32 + d) * df as f32, share, amp)
            };
            let (f1, s1, a1) = est(k1);
            let (f2, s2, a2) = est(k2);
            out.push(ToneFrame { rms: (e / n as f32).sqrt(), f1, f2, s1, s2, a1, a2 });
            start += self.hop;
        }
        self.buf.drain(..start);
    }
}

/// Spectrum of |d/dt| of the discriminator (symbol-rate lines of digital
/// FSK modulations), averaged per chunk and reduced to 50 Hz bins between
/// 500 and 10000 Hz.
pub struct SymbolLines {
    rate: f64,
    n: usize,
    buf: Vec<f32>,
    prev: f32,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    tmp: Vec<Complex32>,
    /// One row per chunk.
    pub rows: Vec<Vec<f32>>,
}

pub const SYM_LO_HZ: f64 = 500.0;
pub const SYM_BIN_HZ: f64 = 50.0;
pub const SYM_BINS: usize = 190;

impl SymbolLines {
    /// `rate`: discriminator rate (>= 20 kHz); chunks of `n` = 2^k samples
    /// near 0.33 s.
    pub fn new(rate: f64) -> Self {
        let n = ((rate / 3.0) as usize).next_power_of_two();
        SymbolLines { rate, n, buf: Vec::new(), prev: 0.0, fft: FftPlanner::new().plan_fft_forward(n), tmp: vec![Complex32::new(0.0, 0.0); n], rows: Vec::new() }
    }

    pub fn chunk_s(&self) -> f64 {
        self.n as f64 / self.rate
    }

    pub fn push(&mut self, d: &[f32]) {
        for &v in d {
            self.buf.push((v - self.prev).abs());
            self.prev = v;
            if self.buf.len() == self.n {
                let m = self.buf.iter().sum::<f32>() / self.n as f32;
                for (t, &b) in self.tmp.iter_mut().zip(&self.buf) {
                    *t = Complex32::new(b - m, 0.0);
                }
                self.fft.process(&mut self.tmp);
                let df = self.rate / self.n as f64;
                let mut row = vec![0f32; SYM_BINS];
                for (k, t) in self.tmp.iter().enumerate().take(self.n / 2) {
                    let f = k as f64 * df;
                    let b = ((f - SYM_LO_HZ) / SYM_BIN_HZ).floor();
                    if b >= 0.0 && (b as usize) < SYM_BINS {
                        row[b as usize] = row[b as usize].max(t.norm_sqr());
                    }
                }
                self.rows.push(row);
                self.buf.clear();
            }
        }
    }

    /// Strongest line over rows `a..b`: (frequency of the bin centre, dB
    /// over the median bin).
    pub fn strongest(&self, a: usize, b: usize) -> Option<(f64, f32)> {
        let rows = self.rows.get(a..b.min(self.rows.len()))?;
        if rows.is_empty() {
            return None;
        }
        let mut acc = vec![0f64; SYM_BINS];
        for r in rows {
            for (x, &v) in acc.iter_mut().zip(r) {
                *x += v as f64;
            }
        }
        let mut s = acc.clone();
        s.sort_by(|x, y| x.total_cmp(y));
        let med = s[SYM_BINS / 2].max(1e-30);
        let (k, &m) = acc.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1))?;
        Some((SYM_LO_HZ + (k as f64 + 0.5) * SYM_BIN_HZ, (10.0 * (m / med).log10()) as f32))
    }
}
