//! From the slice holding several channels to one stream per channel at
//! exactly two samples per chip.
//!
//! One forward transform per three quarters of a block serves every channel of a
//! bandwidth (overlap-save filtering); its length is chosen so that the
//! channels' inverse transforms give the wanted rate as they are, with no
//! resampler behind.

use crate::fir::{kaiser_taps, lowpass};
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Channel filter, in bandwidths either side: flat to here (half a
/// bandwidth and an offset of a quarter), nothing from there.
const PASS: f64 = 0.75;
const STOP: f64 = 1.12;
const ATTEN_DB: f64 = 55.0;

pub struct Bank {
    fs: f64,
    n: usize,
    m: usize,
    taps: Vec<f32>,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    buf: Vec<Complex32>,
    spec: Vec<Complex32>,
    scratch: Vec<Complex32>,
    /// Steps of three quarters of a block done.
    blocks: u64,
}

/// One channel's part of the bank.
pub struct Tap {
    /// First bin (of the bank's transform) of the channel.
    k0: i64,
    /// Filter response on its bins, in the order of the inverse transform.
    w: Vec<Complex32>,
    rot: (f64, f64),
    step: (f64, f64),
    y: Vec<Complex32>,
}

/// `x` as a fraction with a small denominator and numerator (at most `max`).
fn ratio(x: f64, max: u64) -> (u64, u64) {
    let (mut p0, mut q0, mut p1, mut q1) = (1u64, 0u64, x.floor() as u64, 1u64);
    let mut r = x - x.floor();
    while r > 1e-9 && (p1 as f64 / q1 as f64 / x - 1.0).abs() > 1e-10 {
        let a = (1.0 / r).floor();
        let (p, q) = (a as u64 * p1 + p0, a as u64 * q1 + q0);
        if p > max {
            break;
        }
        (p0, q0, p1, q1) = (p1, q1, p, q);
        r = 1.0 / r - a;
    }
    (p1, q1)
}

impl Bank {
    /// `fs`: rate of the slice; `bw`: bandwidth of its channels.
    pub fn new(fs: f64, bw: f64) -> Bank {
        let taps = kaiser_taps(ATTEN_DB, (STOP - PASS) * bw / fs) | 1;
        let (p, q) = ratio(fs / (2.0 * bw), 4096);
        // The quarters whole numbers, and one of them holds the filter.
        let mut k = 4;
        while (k * p) < 8 * taps as u64 {
            k *= 2;
        }
        let (n, m) = ((k * p) as usize, (k * q) as usize);
        let mut pl = FftPlanner::new();
        let (fwd, inv) = (pl.plan_fft_forward(n), pl.plan_fft_inverse(m));
        let sc = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
        Bank {
            fs,
            n,
            m,
            taps: lowpass((PASS + STOP) / 2.0 * bw / fs, taps, ATTEN_DB),
            fwd,
            inv,
            // The first block's oldest quarter: silence.
            buf: vec![Complex32::default(); n / 4],
            spec: Vec::with_capacity(n),
            scratch: vec![Complex32::default(); sc],
            blocks: 0,
        }
    }

    /// A channel whose centre is at `hz` in the slice.
    pub fn tap(&self, hz: f64) -> Tap {
        let (n, m) = (self.n as f64, self.m as i64);
        let k0 = (hz * n / self.fs).round() as i64;
        let w = (0..m)
            .map(|i| {
                let k = if i < m / 2 { i } else { i - m };
                let f = 2.0 * PI * ((k0 + k) as f64 / n - hz / self.fs);
                let (mut re, mut im) = (0.0, 0.0);
                for (t, &h) in self.taps.iter().enumerate() {
                    let (s, c) = (f * t as f64).sin_cos();
                    re += h as f64 * c;
                    im -= h as f64 * s;
                }
                Complex32::new((re / n) as f32, (im / n) as f32)
            })
            .collect();
        let rate = self.fs * self.m as f64 / n;
        let d = -2.0 * PI * (hz - k0 as f64 * self.fs / n) / rate;
        Tap { k0, w, rot: (1.0, 0.0), step: (d.cos(), d.sin()), y: vec![Complex32::default(); self.m] }
    }

    /// Delay of the channel streams behind the slice, s.
    pub fn delay_s(&self) -> f64 {
        (self.taps.len() / 2) as f64 / self.fs
    }

    /// White noise in the slice comes out of a channel with this much
    /// bandwidth, Hz.
    pub fn noise_hz(&self) -> f64 {
        self.fs * self.taps.iter().map(|&h| (h * h) as f64).sum::<f64>()
    }

    /// Feeds the slice; after every step `each` gets the bank ready
    /// for [`Bank::pull`].
    pub fn process(&mut self, x: &[Complex32], mut each: impl FnMut(&mut Bank)) {
        let mut x = x;
        while !x.is_empty() {
            let take = (self.n - self.buf.len()).min(x.len());
            self.buf.extend_from_slice(&x[..take]);
            x = &x[take..];
            if self.buf.len() == self.n {
                self.spec.clear();
                self.spec.extend_from_slice(&self.buf);
                self.fwd.process_with_scratch(&mut self.spec, &mut self.scratch);
                each(self);
                self.blocks += 1;
                self.buf.drain(..self.n / 4 * 3);
            }
        }
    }

    /// The channel's samples of the step just done, appended to `out`.
    pub fn pull(&mut self, t: &mut Tap, out: &mut Vec<Complex32>) {
        let (n, m) = (self.n as i64, self.m);
        for (i, (y, w)) in t.y.iter_mut().zip(&t.w).enumerate() {
            let k = if i < m / 2 { i as i64 } else { i as i64 - m as i64 };
            *y = self.spec[(t.k0 + k).rem_euclid(n) as usize] * w;
        }
        self.inv.process_with_scratch(&mut t.y, &mut self.scratch);
        // The transform counts its phase from the block's first sample.
        let turn = [Complex32::new(1.0, 0.0), Complex32::new(0.0, -1.0), Complex32::new(-1.0, 0.0), Complex32::new(0.0, 1.0)][(t.k0 * (self.blocks as i64 % 4) * 3).rem_euclid(4) as usize];
        let (mut c, mut s) = t.rot;
        for y in &mut t.y[m / 4..] {
            let r = Complex32::new(c as f32, s as f32);
            *y *= r * turn;
            (c, s) = (c * t.step.0 - s * t.step.1, c * t.step.1 + s * t.step.0);
        }
        let g = 1.0 / (c * c + s * s).sqrt();
        t.rot = (c * g, s * g);
        out.extend_from_slice(&t.y[m / 4..]);
    }

    pub fn heap_bytes(&self) -> usize {
        // The two transforms' tables are about their length.
        8 * (self.buf.capacity() + self.spec.capacity() + self.scratch.capacity() + self.n + self.m) + 4 * self.taps.capacity()
    }
}

impl Tap {
    pub fn heap_bytes(&self) -> usize {
        8 * (self.w.capacity() + self.y.capacity())
    }
}

/// Takes the receiver's own spike off the slice: a steady carrier at a
/// known frequency, which in the middle of a channel would cover packets
/// weaker than the noise.
pub struct Spike {
    hz: f64,
    fs: f64,
    /// One turn of the carrier over a piece, and its phase at the next.
    wave: Vec<Complex32>,
    phase: f64,
    level: Complex32,
    pieces: u32,
    part: Vec<Complex32>,
}

/// Samples averaged at a time; the level follows over this long, s (a
/// chirp crossing the frequency hardly moves it).
const PIECE: usize = 128;
const SETTLE_S: f64 = 0.2;

impl Spike {
    pub fn new(hz: f64, fs: f64) -> Spike {
        let wave = (0..PIECE).map(|i| Complex32::from_polar(1.0, (2.0 * PI * (hz * i as f64 / fs).fract()) as f32)).collect();
        Spike { hz, fs, wave, phase: 0.0, level: Complex32::default(), pieces: 0, part: Vec::with_capacity(PIECE) }
    }

    /// `x` without the spike, appended to `out` (whole pieces; the rest
    /// waits for the next call).
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Complex32>) {
        let mut x = x;
        while !x.is_empty() {
            let take = (PIECE - self.part.len()).min(x.len());
            self.part.extend_from_slice(&x[..take]);
            x = &x[take..];
            if self.part.len() < PIECE {
                return;
            }
            let turn = Complex32::from_polar(1.0, (2.0 * PI * self.phase) as f32);
            let mean = self.part.iter().zip(&self.wave).map(|(z, w)| z * w.conj()).sum::<Complex32>() / PIECE as f32 * turn.conj();
            self.pieces = self.pieces.saturating_add(1);
            let slow = (PIECE as f64 / self.fs / SETTLE_S) as f32;
            self.level += (mean - self.level) * slow.max(1.0 / self.pieces as f32);
            let a = self.level * turn;
            out.extend(self.part.iter().zip(&self.wave).map(|(z, w)| z - w * a));
            self.part.clear();
            self.phase = (self.phase + self.hz * PIECE as f64 / self.fs).fract();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_samples_per_chip_exactly() {
        // The slices of every rate the board is used at.
        for (fs, bw) in [(500e3, 125e3), (12.5e6 / 28.0, 125e3), (12.5e6 / 12.0, 125e3), (2e6 / 7.0, 125e3), (2e6 / 3.0, 250e3), (2.4e6 / 5.0, 125e3)] {
            let b = Bank::new(fs, bw);
            assert!((fs * b.m as f64 / b.n as f64 / (2.0 * bw) - 1.0).abs() < 1e-9 && b.n.is_multiple_of(4) && b.m.is_multiple_of(4) && b.n < 20_000, "{fs}: {} {}", b.n, b.m);
        }
    }

    #[test]
    fn a_tone_in_a_channel() {
        let fs = 12.5e6 / 28.0;
        let mut b = Bank::new(fs, 125e3);
        let mut t = b.tap(-70_123.0);
        let x: Vec<Complex32> = (0..40_000).map(|i| Complex32::from_polar(0.5, (2.0 * PI * ((-70_123.0 + 30_000.0) * i as f64 / fs).fract()) as f32)).collect();
        let mut y = Vec::new();
        for c in x.chunks(777) {
            b.process(c, |b| b.pull(&mut t, &mut y));
        }
        // 30 kHz at 250 kS/s: 43.2 degrees a sample, everywhere.
        let want = Complex32::from_polar(1.0, (2.0 * PI * 0.12) as f32);
        for w in y[500..].windows(2) {
            assert!((w[1] / w[0] - want).norm() < 0.02 && (w[0].norm() - 0.5).abs() < 0.01, "{w:?}");
        }
        assert!((b.noise_hz() / 125e3 - 1.87).abs() < 0.1, "{}", b.noise_hz());
    }
}
