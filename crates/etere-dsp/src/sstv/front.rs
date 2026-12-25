//! Input stage: the SSTV band (around [`CENTRE_HZ`]) brought to 0 Hz,
//! low-passed, decimated to about [`TARGET_RATE`], then the instantaneous
//! frequency and power of every sample.
//!
//! Real audio is mixed down by [`CENTRE_HZ`] (the low-pass also removes the
//! negative image). Complex input (the receiver's channel) is mixed by the
//! frequency where the audio's [`CENTRE_HZ`] lies in it. Block boundaries do
//! not change the output: every sample goes through the same steps.

use num_complex::Complex32;

use crate::fir::{kaiser_taps, lowpass};

/// Audio frequency brought to 0 Hz (middle of 1100-2300 Hz).
pub const CENTRE_HZ: f64 = 1700.0;
/// Decimation to at least this rate.
pub const TARGET_RATE: f64 = 6000.0;
/// Low-pass: flat to `PASS_HZ`, `ATTEN_DB` from `STOP_HZ` (around 0 Hz).
const PASS_HZ: f64 = 800.0;
const STOP_HZ: f64 = 1800.0;
const ATTEN_DB: f64 = 50.0;

/// What the front end takes out of the audio.
#[derive(Clone, Copy, Debug)]
pub struct Band {
    /// Audio frequency brought to 0 Hz.
    pub centre_hz: f64,
    /// Decimation to at least this rate.
    pub target_rate: f64,
    /// Low-pass: flat to `pass_hz`, `atten_db` from `stop_hz`.
    pub pass_hz: f64,
    pub stop_hz: f64,
    pub atten_db: f64,
}

/// SSTV's band.
pub const SSTV_BAND: Band = Band { centre_hz: CENTRE_HZ, target_rate: TARGET_RATE, pass_hz: PASS_HZ, stop_hz: STOP_HZ, atten_db: ATTEN_DB };

/// Two dot products of `t` with `a` and `b` (four partial sums each, so
/// the loop is not one chain of dependent additions).
#[inline]
pub fn dot2(t: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let (mut sa, mut sb) = ([0.0f32; 4], [0.0f32; 4]);
    let ((tc, tr), (ac, ar), (bc, br)) = (t.as_chunks::<4>(), a.as_chunks::<4>(), b.as_chunks::<4>());
    for ((t4, a4), b4) in tc.iter().zip(ac).zip(bc) {
        for j in 0..4 {
            sa[j] += t4[j] * a4[j];
            sb[j] += t4[j] * b4[j];
        }
    }
    let (mut x, mut y) = ((sa[0] + sa[1]) + (sa[2] + sa[3]), (sb[0] + sb[1]) + (sb[2] + sb[3]));
    for ((t, a), b) in tr.iter().zip(ar).zip(br) {
        x += t * a;
        y += t * b;
    }
    (x, y)
}

pub struct Front {
    centre: f64,
    rate: f64,
    mix: bool,
    d: usize,
    rate_out: f64,
    taps: Vec<f32>,
    /// History, written twice (at `pos` and `pos + n`) so that one window
    /// is always contiguous.
    re: Vec<f32>,
    im: Vec<f32>,
    pos: usize,
    phase: usize,
    rot: (f64, f64),
    step: (f64, f64),
    /// Mixer step, radians per input sample.
    w: f64,
    renorm: u32,
    prev: Complex32,
}

impl Front {
    /// `real`: real audio at `rate`, mixed by [`CENTRE_HZ`]; otherwise
    /// complex samples mixed by `shift_hz` (where [`CENTRE_HZ`] of the
    /// audio lies in them).
    pub fn new(rate: f64, real: bool, shift_hz: f64) -> Front {
        Self::with_band(rate, real, shift_hz, &SSTV_BAND)
    }

    /// The same for another band (weather fax).
    pub fn with_band(rate: f64, real: bool, shift_hz: f64, b: &Band) -> Front {
        let d = ((rate / b.target_rate).floor() as usize).max(1);
        let rate_out = rate / d as f64;
        let n = kaiser_taps(b.atten_db, (b.stop_hz - b.pass_hz) / rate) | 1;
        let taps = lowpass((b.pass_hz + b.stop_hz) / 2.0 / rate, n, b.atten_db);
        let shift = if real { b.centre_hz } else { shift_hz };
        let mut f = Front { centre: b.centre_hz, rate, mix: true, d, rate_out, re: vec![0.0; 2 * n], im: vec![0.0; 2 * n], taps, pos: 0, phase: 0, rot: (1.0, 0.0), step: (1.0, 0.0), w: 0.0, renorm: 0, prev: Complex32::new(0.0, 0.0) };
        f.set_shift(shift);
        f
    }

    /// A new mixing frequency (the mixer's phase goes on).
    pub fn set_shift(&mut self, shift_hz: f64) {
        let w = -2.0 * std::f64::consts::PI * shift_hz / self.rate;
        self.w = w;
        self.step = (w.cos(), w.sin());
        self.mix = shift_hz != 0.0;
    }

    pub fn output_rate(&self) -> f64 {
        self.rate_out
    }

    pub fn heap_bytes(&self) -> usize {
        (self.taps.capacity() + self.re.capacity() + self.im.capacity()) * 4
    }

    /// `n` input samples not looked at: the mixer moves on, the filter
    /// starts again from zero; returns the output samples they span.
    pub fn skip(&mut self, n: usize) -> usize {
        let k = (self.phase + n) / self.d;
        self.phase = (self.phase + n) % self.d;
        let a = (self.w * n as f64).rem_euclid(2.0 * std::f64::consts::PI);
        let (c, s) = (a.cos(), a.sin());
        let r = self.rot;
        self.rot = (r.0 * c - r.1 * s, r.0 * s + r.1 * c);
        self.re.fill(0.0);
        self.im.fill(0.0);
        self.prev = Complex32::new(0.0, 0.0);
        k
    }

    /// The mixer's value for this sample, then one step on.
    #[inline]
    fn turn(&mut self) -> (f64, f64) {
        let r = self.rot;
        let (sr, si) = self.step;
        self.rot = (r.0 * sr - r.1 * si, r.0 * si + r.1 * sr);
        self.renorm += 1;
        if self.renorm == 1024 {
            self.renorm = 0;
            let m = (self.rot.0 * self.rot.0 + self.rot.1 * self.rot.1).sqrt();
            self.rot = (self.rot.0 / m, self.rot.1 / m);
        }
        r
    }

    #[inline]
    fn push(&mut self, re: f32, im: f32, out: &mut Vec<(f32, f32)>) {
        let n = self.taps.len();
        self.re[self.pos] = re;
        self.re[self.pos + n] = re;
        self.im[self.pos] = im;
        self.im[self.pos + n] = im;
        self.pos += 1;
        if self.pos == n {
            self.pos = 0;
        }
        self.phase += 1;
        if self.phase < self.d {
            return;
        }
        self.phase = 0;
        // Oldest sample first: the window starts at `pos`.
        let (ar, ai) = dot2(&self.taps, &self.re[self.pos..self.pos + n], &self.im[self.pos..self.pos + n]);
        let z = Complex32::new(ar, ai);
        let d = z * self.prev.conj();
        self.prev = z;
        let hz = self.centre + d.im.atan2(d.re) as f64 * self.rate_out / (2.0 * std::f64::consts::PI);
        out.push((hz as f32, z.norm_sqr()));
    }

    /// Real audio: appends (frequency Hz, power) per output sample.
    pub fn process_real(&mut self, x: &[f32], out: &mut Vec<(f32, f32)>) {
        for &s in x {
            let (cr, ci) = self.turn();
            self.push((s as f64 * cr) as f32, (s as f64 * ci) as f32, out);
        }
    }

    /// Complex input.
    pub fn process_iq(&mut self, x: &[Complex32], out: &mut Vec<(f32, f32)>) {
        if !self.mix {
            for s in x {
                self.push(s.re, s.im, out);
            }
            return;
        }
        for s in x {
            let (cr, ci) = self.turn();
            let (re, im) = (s.re as f64, s.im as f64);
            self.push((re * cr - im * ci) as f32, (re * ci + im * cr) as f32, out);
        }
    }
}
