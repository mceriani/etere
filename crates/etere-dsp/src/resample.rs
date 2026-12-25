//! Fractional resampler (polyphase windowed sinc with linear interpolation
//! between adjacent phases) for real audio.
//!
//! The read position is kept as an integer index plus a fractional part that
//! is advanced with the same operations whatever the block size, so output is
//! independent of how the input is split. Changing the trim only changes the
//! step, never the position: no clicks.

use crate::fir::{dot2, kaiser, kaiser_beta, kaiser_taps, pad_len, sinc, LANES};
use num_complex::Complex32;

const ATTEN_DB: f64 = 70.0;
const PHASES: usize = 256;
const CHUNK: usize = 4096;
/// Allowed trim range around 1.0.
pub const TRIM_RANGE: f64 = 0.01;

pub struct Resampler {
    in_rate: f64,
    out_rate: f64,
    trim: f64,
    taps: usize,
    table: Vec<f32>,
    step_int: usize,
    step_frac: f64,
    buf: Vec<f32>,
    /// Second channel of [`Resampler::process_iq`] (empty until used).
    buf_q: Vec<f32>,
    filled: usize,
    /// Buffer index of floor(t).
    idx: usize,
    /// t - floor(t), in [0, 1).
    frac: f64,
}

impl Resampler {
    /// `cutoff_hz` is the audio bandwidth to keep; it is limited to 45% of the
    /// lower of the two rates, so it also acts as the anti-alias filter.
    pub fn new(in_rate: f64, out_rate: f64, cutoff_hz: f64) -> Self {
        let lo = in_rate.min(out_rate);
        let fc = cutoff_hz.min(0.45 * lo).max(1.0);
        // Content above (out_rate - fc) would alias into the kept band; above
        // in_rate/2 there is nothing to remove.
        let stop = (out_rate - fc).min(in_rate / 2.0 + (in_rate / 2.0 - fc)).max(fc * 1.05);
        let ntaps = kaiser_taps(ATTEN_DB, (stop - fc) / in_rate);
        let taps = pad_len(ntaps.max(4), LANES);
        let half = taps as f64 / 2.0;
        let beta = kaiser_beta(ATTEN_DB);
        let cut = (fc + stop) / 2.0 / in_rate;
        let mut table = vec![0.0f32; (PHASES + 1) * taps];
        for p in 0..=PHASES {
            let f = p as f64 / PHASES as f64;
            let row = &mut table[p * taps..(p + 1) * taps];
            let mut sum = 0.0f64;
            let vals: Vec<f64> = (0..taps)
                .map(|m| {
                    let tau = f + half - 1.0 - m as f64;
                    let v = 2.0 * cut * sinc(2.0 * cut * tau) * kaiser(tau, half, beta);
                    sum += v;
                    v
                })
                .collect();
            for (r, v) in row.iter_mut().zip(vals) {
                *r = (v / sum) as f32;
            }
        }
        let h = taps / 2;
        let mut r = Resampler {
            in_rate,
            out_rate,
            trim: 1.0,
            taps,
            table,
            step_int: 0,
            step_frac: 0.0,
            buf: vec![0.0; taps + CHUNK],
            buf_q: Vec::new(),
            filled: h,
            idx: h - 1,
            frac: 0.0,
        };
        r.set_trim(1.0);
        r
    }

    /// Output rate becomes `out_rate * ratio`, `ratio` clamped to 1 +- 1%.
    /// Takes effect on the next output sample, without discontinuity.
    pub fn set_trim(&mut self, ratio: f64) {
        self.trim = ratio.clamp(1.0 - TRIM_RANGE, 1.0 + TRIM_RANGE);
        let step = self.in_rate / (self.out_rate * self.trim);
        self.step_int = step.floor() as usize;
        self.step_frac = step - step.floor();
    }

    pub fn trim(&self) -> f64 {
        self.trim
    }

    pub fn taps(&self) -> usize {
        self.taps
    }

    /// Appends resampled output to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let t = self.taps;
        let h = t / 2;
        for c in input.chunks(CHUNK) {
            self.buf[self.filled..self.filled + c.len()].copy_from_slice(c);
            self.filled += c.len();
            while self.idx + h < self.filled {
                let s = self.idx + 1 - h;
                let w = &self.buf[s..s + t];
                let pf = self.frac * PHASES as f64;
                let p = (pf as usize).min(PHASES - 1);
                let f = (pf - p as f64) as f32;
                let r0 = &self.table[p * t..(p + 1) * t];
                let r1 = &self.table[(p + 1) * t..(p + 2) * t];
                let (a, b) = dot2(w, r0, r1);
                out.push(a + (b - a) * f);
                self.frac += self.step_frac;
                if self.frac >= 1.0 {
                    self.frac -= 1.0;
                    self.idx += 1;
                }
                self.idx += self.step_int;
            }
            // Keep everything from the oldest sample the next output needs.
            let start = (self.idx + 1 - h).min(self.filled);
            if start > 0 {
                self.buf.copy_within(start..self.filled, 0);
                self.filled -= start;
                self.idx -= start;
            }
        }
    }

    /// Complex input: the real and imaginary parts resampled with one
    /// table and one read position (the same output, sample for sample, as
    /// two resamplers built alike, at half the table reads). A resampler is
    /// used either with `process` or with `process_iq`, not both.
    pub fn process_iq(&mut self, input: &[Complex32], out: &mut Vec<Complex32>) {
        let t = self.taps;
        let h = t / 2;
        if self.buf_q.len() != self.buf.len() {
            self.buf_q = vec![0.0; self.buf.len()];
        }
        for c in input.chunks(CHUNK) {
            for (k, z) in c.iter().enumerate() {
                self.buf[self.filled + k] = z.re;
                self.buf_q[self.filled + k] = z.im;
            }
            self.filled += c.len();
            while self.idx + h < self.filled {
                let s = self.idx + 1 - h;
                let pf = self.frac * PHASES as f64;
                let p = (pf as usize).min(PHASES - 1);
                let f = (pf - p as f64) as f32;
                let r0 = &self.table[p * t..(p + 1) * t];
                let r1 = &self.table[(p + 1) * t..(p + 2) * t];
                let (a, b) = dot2(&self.buf[s..s + t], r0, r1);
                let (aq, bq) = dot2(&self.buf_q[s..s + t], r0, r1);
                out.push(Complex32::new(a + (b - a) * f, aq + (bq - aq) * f));
                self.frac += self.step_frac;
                if self.frac >= 1.0 {
                    self.frac -= 1.0;
                    self.idx += 1;
                }
                self.idx += self.step_int;
            }
            let start = (self.idx + 1 - h).min(self.filled);
            if start > 0 {
                self.buf.copy_within(start..self.filled, 0);
                self.buf_q.copy_within(start..self.filled, 0);
                self.filled -= start;
                self.idx -= start;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn sine(rate: f64, f: f64, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * PI * f * i as f64 / rate).sin() as f32 * 0.5).collect()
    }

    #[test]
    fn output_count_follows_ratio_and_trim() {
        let mut r = Resampler::new(250_000.0, 48_000.0, 15_000.0);
        let x = sine(250_000.0, 1000.0, 250_000);
        let mut y = Vec::new();
        r.process(&x, &mut y);
        assert!((y.len() as i64 - 48_000).abs() < 40, "{}", y.len());
        r.set_trim(1.01);
        let mut y2 = Vec::new();
        r.process(&x, &mut y2);
        assert!((y2.len() as i64 - 48_480).abs() < 40, "{}", y2.len());
    }

    #[test]
    fn trim_change_has_no_click() {
        let fs = 50_000.0;
        let mut r = Resampler::new(fs, 48_000.0, 20_000.0);
        let x = sine(fs, 1000.0, 50_000);
        let mut y = Vec::new();
        r.process(&x[..20_000], &mut y);
        let sw = y.len();
        r.set_trim(0.99);
        r.process(&x[20_000..30_000], &mut y);
        r.set_trim(1.01);
        r.process(&x[30_000..], &mut y);
        // Second difference of a clean 1 kHz sine at 48 kHz is ~0.5*(2*pi/48)^2 = 0.0086.
        let d2max = y[200..]
            .windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(d2max < 0.0095, "d2max {d2max}");
        assert!(sw > 0);
    }

    #[test]
    fn iq_equals_two_real_resamplers() {
        let (fs, n) = (16_666.67, 20_000);
        let x: Vec<Complex32> = (0..n).map(|i| Complex32::from_polar(0.4, (2.0 * PI * 731.0 * i as f64 / fs) as f32) + Complex32::new(((i * 7919) % 101) as f32 * 1e-3, 0.0)).collect();
        let (mut a, mut b, mut c) = (Resampler::new(fs, 8000.0, 3520.0), Resampler::new(fs, 8000.0, 3520.0), Resampler::new(fs, 8000.0, 3520.0));
        let (mut yi, mut yq, mut y) = (Vec::new(), Vec::new(), Vec::new());
        for k in x.chunks(1389) {
            a.process(&k.iter().map(|z| z.re).collect::<Vec<_>>(), &mut yi);
            b.process(&k.iter().map(|z| z.im).collect::<Vec<_>>(), &mut yq);
            c.process_iq(k, &mut y);
        }
        assert_eq!(y.len(), yi.len());
        assert!(y.iter().zip(yi.iter().zip(&yq)).all(|(z, (i, q))| z.re == *i && z.im == *q));
    }

    #[test]
    fn chunking_does_not_change_output() {
        let x = sine(60_000.0, 1234.0, 30_000);
        let mut a = Resampler::new(60_000.0, 48_000.0, 20_000.0);
        let mut ya = Vec::new();
        a.process(&x, &mut ya);
        let mut b = Resampler::new(60_000.0, 48_000.0, 20_000.0);
        let mut yb = Vec::new();
        let mut pos = 0;
        let sizes = [1usize, 7, 333, 5000, 2];
        let mut i = 0;
        while pos < x.len() {
            let end = (pos + sizes[i % sizes.len()]).min(x.len());
            b.process(&x[pos..end], &mut yb);
            pos = end;
            i += 1;
        }
        assert_eq!(ya, yb);
    }
}
