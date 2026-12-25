//! Small building blocks shared by the CW and RTTY decoders: a phase
//! rotator, a running-sum boxcar on complex samples and a triangular
//! integrate-and-dump decimator (a second-order CIC without the integrator
//! growth: weights applied directly).

use num_complex::{Complex32, Complex64};
use std::f64::consts::PI;

/// exp(j*2*pi*f*n/fs), advanced once per call; renormalised every 1024 steps.
#[derive(Clone, Debug)]
pub struct Rot {
    cur: (f64, f64),
    step: (f64, f64),
    n: u32,
}

impl Rot {
    pub fn new(freq_hz: f64, fs: f64) -> Self {
        let mut r = Rot { cur: (1.0, 0.0), step: (1.0, 0.0), n: 0 };
        r.set(freq_hz, fs);
        r
    }

    pub fn set(&mut self, freq_hz: f64, fs: f64) {
        let w = 2.0 * PI * freq_hz / fs;
        self.step = (w.cos(), w.sin());
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Complex32 {
        let (cr, ci) = self.cur;
        let out = Complex32::new(cr as f32, ci as f32);
        let (sr, si) = self.step;
        self.cur = (cr * sr - ci * si, cr * si + ci * sr);
        self.n += 1;
        if self.n == 1024 {
            self.n = 0;
            let m = (self.cur.0 * self.cur.0 + self.cur.1 * self.cur.1).sqrt();
            self.cur = (self.cur.0 / m, self.cur.1 / m);
        }
        out
    }
}

/// Moving average of the last `len` complex samples (running sum in f64).
#[derive(Clone, Debug)]
pub struct Boxcar {
    buf: Vec<Complex32>,
    len: usize,
    pos: usize,
    sum: Complex64,
}

impl Boxcar {
    /// `cap` is the longest length `reset` will be asked for.
    pub fn new(len: usize, cap: usize) -> Self {
        let cap = cap.max(len).max(1);
        Boxcar { buf: vec![Complex32::new(0.0, 0.0); cap], len: len.clamp(1, cap), pos: 0, sum: Complex64::new(0.0, 0.0) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.buf.capacity() * std::mem::size_of::<Complex32>()
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// New length (clamped to the capacity), history cleared.
    pub fn reset(&mut self, len: usize) {
        self.len = len.clamp(1, self.buf.len());
        self.pos = 0;
        self.sum = Complex64::new(0.0, 0.0);
        for v in &mut self.buf[..self.len] {
            *v = Complex32::new(0.0, 0.0);
        }
    }

    #[inline]
    pub fn push(&mut self, x: Complex32) -> Complex32 {
        let old = self.buf[self.pos];
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == self.len {
            self.pos = 0;
        }
        self.sum += Complex64::new(x.re as f64 - old.re as f64, x.im as f64 - old.im as f64);
        let k = 1.0 / self.len as f64;
        Complex32::new((self.sum.re * k) as f32, (self.sum.im * k) as f32)
    }
}

/// Sum of the squared taps of two cascaded normalised boxcars of length `k`
/// (noise power gain for unit-variance white input).
pub fn cascade_h2(k: usize) -> f64 {
    let k = k.max(1) as f64;
    (2.0 * k * k + 1.0) / (3.0 * k * k * k)
}

/// Triangular integrate-and-dump: decimation by `m` with weights 1..m..1
/// (frequency response ~ sinc^2, double zeros at multiples of the output
/// rate, so what folds onto the kept band is strongly attenuated). DC gain 1.
#[derive(Clone, Debug)]
pub struct TriDecim {
    m: usize,
    ph: usize,
    cur: Complex32,
    next: Complex32,
    norm: f32,
}

impl TriDecim {
    pub fn new(m: usize) -> Self {
        let m = m.max(1);
        TriDecim { m, ph: 0, cur: Complex32::new(0.0, 0.0), next: Complex32::new(0.0, 0.0), norm: 1.0 / (m * m) as f32 }
    }

    pub fn factor(&self) -> usize {
        self.m
    }

    /// Feeds one sample; returns an output every `m` samples.
    #[inline]
    pub fn push(&mut self, z: Complex32) -> Option<Complex32> {
        let p = self.ph;
        self.cur += z * (self.m - p) as f32;
        self.next += z * p as f32;
        self.ph += 1;
        if self.ph == self.m {
            self.ph = 0;
            let out = self.cur * self.norm;
            self.cur = self.next;
            self.next = Complex32::new(0.0, 0.0);
            Some(out)
        } else {
            None
        }
    }

    /// Output noise power at output frequency `f` (Hz) relative to DC, for
    /// white input at `fs_in`: what the decimation folds onto `f` divided by
    /// what it folds onto 0.
    pub fn noise_shape(&self, f: f64, fs_in: f64) -> f64 {
        let r = fs_in / self.m as f64;
        let fold = |f0: f64| -> f64 {
            let mut s = 0.0;
            let kmax = self.m as i64;
            for k in -kmax..=kmax {
                let ff = f0 + k as f64 * r;
                if ff.abs() >= fs_in / 2.0 {
                    continue;
                }
                s += self.gain2(ff, fs_in);
            }
            s
        };
        fold(f) / fold(0.0)
    }

    /// |H(f)|^2 of the weights (DC gain 1).
    fn gain2(&self, f: f64, fs_in: f64) -> f64 {
        let m = self.m;
        let (mut re, mut im) = (0.0, 0.0);
        // Weights over 2m samples: rising p for the previous block (p = 0..m-1)
        // then falling m-p for the current block.
        for n in 0..2 * m {
            let w = if n < m { n as f64 } else { (2 * m - n) as f64 };
            let ph = -2.0 * PI * f * n as f64 / fs_in;
            re += w * ph.cos();
            im += w * ph.sin();
        }
        let norm = (m * m) as f64;
        (re * re + im * im) / (norm * norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tri_decim_has_unit_dc_gain_and_rejects_the_fold() {
        let mut d = TriDecim::new(4);
        let mut last = Complex32::new(0.0, 0.0);
        for _ in 0..40 {
            if let Some(y) = d.push(Complex32::new(1.0, 0.0)) {
                last = y;
            }
        }
        assert!((last.re - 1.0).abs() < 1e-6);
        assert!(d.gain2(3950.0, 4000.0 * 4.0) < 1e-3);
        assert!(d.noise_shape(300.0, 4000.0) < 1.0);
    }

    #[test]
    fn boxcar_averages() {
        let mut b = Boxcar::new(4, 8);
        let mut y = Complex32::new(0.0, 0.0);
        for _ in 0..10 {
            y = b.push(Complex32::new(2.0, -1.0));
        }
        assert!((y.re - 2.0).abs() < 1e-6 && (y.im + 1.0).abs() < 1e-6);
        assert!((cascade_h2(1) - 1.0).abs() < 1e-12);
    }
}
