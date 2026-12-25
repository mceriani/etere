//! FFT spectrum analyzer for the panorama / waterfall, plus the
//! bins-to-pixel-columns reducer.
//!
//! Meant to run at the display rate (20-60 frames/s), not on every block.

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

pub const MIN_SIZE: usize = 1024;
pub const MAX_SIZE: usize = 65536;
/// Value used for empty / silent bins.
pub const FLOOR_DB: f32 = -200.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Hann,
    BlackmanHarris,
}

pub struct Spectrum {
    size: usize,
    window_kind: Window,
    window: Vec<f32>,
    /// 1 / (sum of window)^2: a full-scale complex tone reads 0 dBFS.
    norm: f32,
    planner: FftPlanner<f32>,
    fft: Arc<dyn Fft<f32>>,
    buf: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

impl Spectrum {
    /// `size` is rounded to a power of two in `MIN_SIZE..=MAX_SIZE`.
    pub fn new(size: usize, window: Window) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(MIN_SIZE);
        let mut s = Spectrum {
            size: 0,
            window_kind: window,
            window: Vec::new(),
            norm: 1.0,
            planner,
            fft,
            buf: Vec::new(),
            scratch: Vec::new(),
        };
        s.set_size(size);
        s
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn window(&self) -> Window {
        self.window_kind
    }

    pub fn set_size(&mut self, size: usize) {
        let size = size.clamp(MIN_SIZE, MAX_SIZE).next_power_of_two().min(MAX_SIZE);
        if size == self.size {
            return;
        }
        self.size = size;
        self.fft = self.planner.plan_fft_forward(size);
        self.buf = vec![Complex32::new(0.0, 0.0); size];
        self.scratch = vec![Complex32::new(0.0, 0.0); self.fft.get_inplace_scratch_len()];
        self.build_window();
    }

    /// Equivalent noise bandwidth of the window, in bins.
    pub fn enbw(&self) -> f64 {
        let n = self.window.len() as f64;
        let s1: f64 = self.window.iter().map(|&w| w as f64).sum();
        let s2: f64 = self.window.iter().map(|&w| (w as f64) * (w as f64)).sum();
        n * s2 / (s1 * s1)
    }

    /// Noise at the ADC in LSB RMS per component (i8 counts), from the
    /// *median* of this analyzer's output over noise-dominated bins, where
    /// each output bin is the average of `frames_averaged` frames (1 if the
    /// frame is used as is). Uses this analyzer's size and window: white noise
    /// of complex power P counts^2 reads P * ENBW / (N * 128^2) per bin; the
    /// median of an average of K periodograms is (1 - 1/(9K))^3 of the mean
    /// (Wilson-Hilferty; ln 2 for K = 1). Meaningful only when fewer than
    /// half of the bins hold signals.
    pub fn noise_sigma_lsb(&self, median_floor_dbfs: f32, frames_averaged: u32) -> f32 {
        let k = frames_averaged.max(1) as f64;
        let median_to_mean = (1.0 - 1.0 / (9.0 * k)).powi(3);
        let mean_bin = 10f64.powf(median_floor_dbfs as f64 / 10.0) / median_to_mean;
        let p_counts = mean_bin * self.size as f64 * 128.0 * 128.0 / self.enbw();
        (p_counts / 2.0).sqrt() as f32
    }

    pub fn set_window(&mut self, window: Window) {
        if window != self.window_kind {
            self.window_kind = window;
            self.build_window();
        }
    }

    fn build_window(&mut self) {
        let n = self.size;
        let a: [f64; 4] = match self.window_kind {
            Window::Hann => [0.5, 0.5, 0.0, 0.0],
            Window::BlackmanHarris => [0.35875, 0.48829, 0.14128, 0.01168],
        };
        self.window = (0..n)
            .map(|i| {
                let x = 2.0 * PI * i as f64 / n as f64;
                (a[0] - a[1] * x.cos() + a[2] * (2.0 * x).cos() - a[3] * (3.0 * x).cos()) as f32
            })
            .collect();
        let sum: f64 = self.window.iter().map(|&w| w as f64).sum();
        // i8 -> [-1, 1) scale folded in.
        self.norm = (1.0 / (sum * sum * 128.0 * 128.0)) as f32;
    }

    /// Computes one frame from the most recent `size` complex samples of `iq`
    /// (interleaved i8). If `iq` holds fewer samples the frame is zero-padded
    /// (levels then read low by the missing fraction). The frame mean is
    /// removed first, which suppresses the HackRF DC spike. `out` is resized
    /// to `size` and receives power in dBFS, lowest frequency first
    /// (index `size/2` is the centre frequency).
    pub fn compute(&mut self, iq: &[i8], out: &mut Vec<f32>) {
        let n = self.size;
        let avail = iq.len() / 2;
        let take = avail.min(n);
        let src = &iq[(avail - take) * 2..avail * 2];
        let (mut sr, mut si) = (0i32, 0i32);
        for p in src.as_chunks::<2>().0.iter() {
            sr += p[0] as i32;
            si += p[1] as i32;
        }
        let (mr, mi) = if take > 0 {
            (sr as f32 / take as f32, si as f32 / take as f32)
        } else {
            (0.0, 0.0)
        };
        for ((b, p), &w) in self.buf.iter_mut().zip(src.as_chunks::<2>().0.iter()).zip(&self.window) {
            *b = Complex32::new((p[0] as f32 - mr) * w, (p[1] as f32 - mi) * w);
        }
        for b in &mut self.buf[take..] {
            *b = Complex32::new(0.0, 0.0);
        }
        self.fft.process_with_scratch(&mut self.buf, &mut self.scratch);
        out.clear();
        out.resize(n, 0.0);
        let half = n / 2;
        let norm = self.norm;
        let to_db = |c: &Complex32| power_db(c.norm_sqr() * norm);
        for (o, c) in out[..half].iter_mut().zip(&self.buf[half..]) {
            *o = to_db(c);
        }
        for (o, c) in out[half..].iter_mut().zip(&self.buf[..half]) {
            *o = to_db(c);
        }
    }
}

/// `10*log10(p)` for display, accurate to ~1e-4 dB, floored at -200 dB.
/// Branch-free so the conversion loop vectorizes (libm log10 does not).
#[inline(always)]
fn power_db(p: f32) -> f32 {
    let p = p.max(1e-20);
    let bits = p.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000); // [1, 2)
    // log2(m) = 2/ln2 * atanh(t), t = (m-1)/(m+1) in [0, 1/3)
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let s = t * (1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0)))));
    let log2 = e as f32 + s * std::f32::consts::LOG2_E * 2.0;
    // 10*log10(2) = 3.0103
    log2 * 3.010_3
}

/// Reduces `bins` to `columns.len()` pixel columns taking the maximum of the
/// bins that fall in each column (so narrow peaks never disappear). When there
/// are more columns than bins each column takes the bin under it.
pub fn reduce_max(bins: &[f32], columns: &mut [f32]) {
    let n = bins.len();
    let m = columns.len();
    if n == 0 {
        columns.fill(FLOOR_DB);
        return;
    }
    for (c, col) in columns.iter_mut().enumerate() {
        let a = c * n / m;
        let b = ((c + 1) * n / m).clamp(a + 1, n);
        *col = bins[a..b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_db_matches_log10() {
        let mut p = 1e-21f32;
        while p < 1e6 {
            let exact = 10.0 * (p.max(1e-20) as f64).log10();
            let fast = power_db(p) as f64;
            assert!((exact - fast).abs() < 1e-3, "p {p}: {exact} vs {fast}");
            p *= 1.37;
        }
    }
}
