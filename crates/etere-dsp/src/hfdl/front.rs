//! From the slice holding many channels to one stream per channel at two
//! samples per symbol, the sub-carrier at 0 Hz.
//!
//! One forward transform per half block serves every channel (overlap-save
//! filtering); each channel costs a 64-point inverse transform and the
//! resampling to exactly 3600 Hz.

use crate::fir::{kaiser_taps, lowpass};
use crate::Resampler;
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Rate of a channel's stream: two samples per symbol.
pub const CHANNEL_RATE: f64 = 3600.0;
/// Channel filter: flat to here (the signal ends at 1179 Hz plus the tuning
/// error), nothing from there (the next channel is 3 kHz away).
const PASS_HZ: f64 = 1_330.0;
const STOP_HZ: f64 = 1_820.0;
const ATTEN_DB: f64 = 60.0;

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
    /// Half blocks done.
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
    re: Resampler,
    y: Vec<Complex32>,
}

impl Bank {
    pub fn new(fs: f64) -> Bank {
        let taps = kaiser_taps(ATTEN_DB, (STOP_HZ - PASS_HZ) / fs) | 1;
        let n = (2 * taps).next_power_of_two();
        let mut m = 16;
        while fs * m as f64 / (n as f64) < 2.0 * STOP_HZ {
            m *= 2;
        }
        let mut p = FftPlanner::new();
        let (fwd, inv) = (p.plan_fft_forward(n), p.plan_fft_inverse(m));
        let sc = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
        Bank {
            fs,
            n,
            m,
            taps: lowpass((PASS_HZ + STOP_HZ) / 2.0 / fs, taps, ATTEN_DB),
            fwd,
            inv,
            // The first block's older half: silence.
            buf: vec![Complex32::default(); n / 2],
            spec: Vec::with_capacity(n),
            scratch: vec![Complex32::default(); sc],
            blocks: 0,
        }
    }

    /// A channel whose sub-carrier is at `hz` in the slice.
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
        Tap { k0, w, rot: (1.0, 0.0), step: (d.cos(), d.sin()), re: Resampler::new(rate, CHANNEL_RATE, 1_620.0), y: vec![Complex32::default(); self.m] }
    }

    /// Signal between two calls of `each`, s.
    pub fn hop_s(&self) -> f64 {
        (self.n / 2) as f64 / self.fs
    }

    /// Delay of the channel streams behind the slice, s (filter, and the
    /// silence the resampler starts from).
    pub fn delay_s(&self) -> f64 {
        (self.taps.len() / 2) as f64 / self.fs
    }

    /// Feeds the slice; after every half block `each` gets the bank ready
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
                self.buf.drain(..self.n / 2);
            }
        }
    }

    /// The channel's samples of the half block just done, appended to `out`.
    pub fn pull(&mut self, t: &mut Tap, out: &mut Vec<Complex32>) {
        let (n, m) = (self.n as i64, self.m);
        for (i, (y, w)) in t.y.iter_mut().zip(&t.w).enumerate() {
            let k = if i < m / 2 { i as i64 } else { i as i64 - m as i64 };
            *y = self.spec[(t.k0 + k).rem_euclid(n) as usize] * w;
        }
        self.inv.process_with_scratch(&mut t.y, &mut self.scratch);
        // The transform counts its phase from the block's first sample.
        let turn = (t.k0 * (self.blocks as i64 % 2)).rem_euclid(2) == 1;
        let (mut c, mut s) = t.rot;
        for y in &mut t.y[m / 2..] {
            let r = Complex32::new(c as f32, s as f32);
            *y *= if turn { -r } else { r };
            (c, s) = (c * t.step.0 - s * t.step.1, c * t.step.1 + s * t.step.0);
        }
        let g = 1.0 / (c * c + s * s).sqrt();
        t.rot = (c * g, s * g);
        t.re.process_iq(&t.y[m / 2..], out);
    }

    pub fn heap_bytes(&self) -> usize {
        // The two transforms' tables are about their length.
        8 * (self.buf.capacity() + self.spec.capacity() + self.scratch.capacity() + self.n + self.m) + 4 * self.taps.capacity()
    }
}

impl Tap {
    pub fn heap_bytes(&self) -> usize {
        8 * (self.w.capacity() + self.y.capacity()) + 4 * self.re.taps() * 257 + 8 * (self.re.taps() + 4096)
    }
}
