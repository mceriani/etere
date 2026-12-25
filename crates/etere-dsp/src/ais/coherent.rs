//! Burst demodulator: started by the wide path on the training or on the
//! start flag, it takes the channel samples from 20 bits before (replayed
//! from a short history) and
//!
//! 1. shifts them by the frequency offset measured on the wide path (the
//!    discriminator's mean), so a narrow filter fits the signal;
//! 2. filters them (Kaiser low-pass, +-6 kHz);
//! 3. on the first 32 bits finds the bit timing (of 8 trial phases, the one
//!    where `z_k = r_k^2 (-1)^k` rotates most steadily), the residual
//!    frequency (the mean rotation of `z_k`) and the phase;
//! 4. detects MSK coherently: GMSK with modulation index 0.5 is, to a good
//!    approximation (Laurent), symbols `c_k = b_k j^k e^{j phi0}` at the
//!    bit boundaries (`b_k` = +-1), so `b_k` is the sign of
//!    `Re(r_k e^{-j phi} (-j)^k)`, `z_k` does not depend on the bits, and
//!    the phase is then tracked by a second-order decision-directed loop.
//!    The frequency of bit k is `d_k = b_k b_{k-1}` and the NRZI data bit
//!    is 1 when `d_k = d_{k-1}`, i.e. `b_k = b_{k-2}` (a phase ambiguity of
//!    pi cancels).
//!
//! The data bits go to an HDLC deframer of its own. It stops at the end of
//! the frame, when no frame opened within 64 bits (a false start), or after
//! the longest frame.

use crate::data::{Hdlc, HdlcEvent};
use num_complex::Complex32;
use std::f64::consts::PI;

pub(crate) struct Coherent {
    /// Samples per bit.
    spb: f64,
    taps: Vec<f32>,
    ring: Vec<Complex32>,
    rpos: usize,
    /// Absolute index of the next narrow output sample.
    m: u64,
    /// Absolute (fractional) index of the next bit boundary sample.
    next_t: f64,
    nco: Complex32,
    nco_step: Complex32,
    nco_n: u32,
    /// Acquisition: every narrow output from `out_m0` on, until the
    /// training is covered; then the bit timing, frequency and phase.
    acquiring: bool,
    outs: Vec<Complex32>,
    out_m0: u64,
    pre: Vec<Complex32>,
    pre_need: usize,
    k: u64,
    phi: f32,
    nu: f32,
    alpha: f32,
    beta: f32,
    b1: i8,
    b2: i8,
    pub(crate) hdlc: Hdlc,
    pub(crate) active: bool,
    bits: u32,
    max_bits: u32,
}

impl Coherent {
    pub(crate) fn new(fs: f64, cut_hz: f64, trans_hz: f64, max_bytes: usize, min_bits: usize, alpha: f32, beta: f32) -> Self {
        let n = crate::fir::kaiser_taps(50.0, trans_hz / fs) | 1;
        let taps = crate::fir::lowpass(cut_hz / fs, n, 50.0);
        Coherent {
            spb: fs / super::BAUD,
            ring: vec![Complex32::new(0.0, 0.0); 2 * taps.len()],
            taps,
            rpos: 0,
            m: 0,
            next_t: 0.0,
            nco: Complex32::new(1.0, 0.0),
            nco_step: Complex32::new(1.0, 0.0),
            nco_n: 0,
            acquiring: false,
            outs: Vec::with_capacity((34.0 * fs / super::BAUD) as usize + 4),
            out_m0: 0,
            pre: Vec::with_capacity(40),
            pre_need: 32,
            k: 0,
            phi: 0.0,
            nu: 0.0,
            alpha,
            beta,
            b1: 1,
            b2: 1,
            hdlc: Hdlc::new(max_bytes, min_bits),
            active: false,
            bits: 0,
            max_bits: (max_bytes as u32 * 8 * 6) / 5 + 64,
        }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        4 * self.taps.len() + 8 * (self.ring.len() + self.pre.capacity() + self.outs.capacity())
    }

    /// Starts a burst: `offset_hz` to remove, `first_m`: absolute index of
    /// the first sample that will be pushed (the history from before the
    /// training).
    pub(crate) fn start(&mut self, fs: f64, offset_hz: f64, first_m: u64) {
        let w = -2.0 * PI * offset_hz / fs;
        self.nco = Complex32::new(1.0, 0.0);
        self.nco_step = Complex32::new(w.cos() as f32, w.sin() as f32);
        self.nco_n = 0;
        self.ring.fill(Complex32::new(0.0, 0.0));
        self.rpos = 0;
        self.m = first_m;
        self.out_m0 = first_m + self.taps.len() as u64;
        self.next_t = 0.0;
        self.acquiring = true;
        self.outs.clear();
        self.pre.clear();
        self.k = 0;
        self.phi = 0.0;
        self.nu = 0.0;
        self.hdlc.reset();
        self.active = true;
        self.bits = 0;
    }

    /// One channel sample (absolute index `self.m`); a frame candidate
    /// when the deframer closes one.
    #[inline]
    pub(crate) fn push(&mut self, c: Complex32) -> Option<(usize, bool)> {
        let x = c * self.nco;
        self.nco *= self.nco_step;
        self.nco_n += 1;
        if self.nco_n >= 1024 {
            self.nco_n = 0;
            self.nco /= self.nco.norm();
        }
        let n = self.taps.len();
        self.ring[self.rpos] = x;
        self.ring[self.rpos + n] = x;
        self.rpos += 1;
        if self.rpos == n {
            self.rpos = 0;
        }
        let m = self.m;
        self.m += 1;
        if self.acquiring {
            if m < self.out_m0 {
                return None;
            }
            let y = self.output();
            self.outs.push(y);
            if (self.outs.len() as f64) < (self.pre_need as f64 + 1.0) * self.spb + 1.0 {
                return None;
            }
            return self.acquire();
        }
        // Outputs are only needed at the bit boundaries.
        if (m as f64) < self.next_t.round() {
            return None;
        }
        self.next_t += self.spb;
        let y = self.output();
        self.decide(y)
    }

    #[inline]
    fn output(&self) -> Complex32 {
        let n = self.taps.len();
        let w = &self.ring[self.rpos..self.rpos + n];
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (v, &h) in w.iter().zip(self.taps.iter().rev()) {
            re += v.re * h;
            im += v.im * h;
        }
        Complex32::new(re, im)
    }

    /// The training is in `outs`: the bit timing (of 8 trial phases, the
    /// one where `z_i = r_i^2 (-1)^i` rotates most steadily), then
    /// frequency and phase, then the decisions so far.
    fn acquire(&mut self) -> Option<(usize, bool)> {
        self.acquiring = false;
        let z = |i: usize, v: &Complex32| if i.is_multiple_of(2) { v * v } else { -(v * v) };
        let len = self.outs.len();
        let (mut best, mut best_m) = (0.0f64, -1.0f32);
        for q in 0..8 {
            let tau = q as f64 * self.spb / 8.0;
            let mut w = Complex32::new(0.0, 0.0);
            let mut prev: Option<Complex32> = None;
            let mut i = 0;
            loop {
                let t = (tau + i as f64 * self.spb).round() as usize;
                if t >= len {
                    break;
                }
                let zi = z(i, &self.outs[t]);
                if let Some(p) = prev {
                    w += zi * p.conj();
                }
                prev = Some(zi);
                i += 1;
            }
            if w.norm() > best_m {
                best_m = w.norm();
                best = tau;
            }
        }
        self.pre.clear();
        let mut i = 0;
        loop {
            let t = best + i as f64 * self.spb;
            if t.round() as usize >= len {
                self.next_t = self.out_m0 as f64 + t;
                break;
            }
            self.pre.push(self.outs[t.round() as usize]);
            i += 1;
        }
        {
            // z_i = r_i^2 (-1)^i = e^{2j (phi0 + i delta)}: the residual
            // frequency (delta per bit, from the mean rotation of z), then
            // the phase at i = 0.
            let z = |i: usize, v: &Complex32| if i.is_multiple_of(2) { v * v } else { -(v * v) };
            let mut w = Complex32::new(0.0, 0.0);
            for i in 1..self.pre.len() {
                w += z(i, &self.pre[i]) * z(i - 1, &self.pre[i - 1]).conj();
            }
            let delta = 0.5 * w.im.atan2(w.re);
            let mut s = Complex32::new(0.0, 0.0);
            for (i, v) in self.pre.iter().enumerate() {
                let a = -2.0 * delta * i as f32;
                s += z(i, v) * Complex32::new(a.cos(), a.sin());
            }
            self.phi = 0.5 * s.im.atan2(s.re);
            self.nu = delta;
            let pre = std::mem::take(&mut self.pre);
            let mut out = None;
            for v in &pre {
                if let Some(c) = self.decide(*v) {
                    out = Some(c);
                }
            }
            self.pre = pre;
            out
        }
    }

    fn decide(&mut self, r: Complex32) -> Option<(usize, bool)> {
        // (-j)^k
        let rot = match self.k % 4 {
            0 => Complex32::new(1.0, 0.0),
            1 => Complex32::new(0.0, -1.0),
            2 => Complex32::new(-1.0, 0.0),
            _ => Complex32::new(0.0, 1.0),
        };
        self.k += 1;
        let (s, c) = self.phi.sin_cos();
        let v = r * Complex32::new(c, -s) * rot;
        let b: i8 = if v.re >= 0.0 { 1 } else { -1 };
        let mag = v.norm().max(1e-12);
        let err = v.im * b as f32 / mag;
        self.nu += self.beta * err;
        self.phi += self.alpha * err + self.nu;
        if self.phi > std::f32::consts::PI {
            self.phi -= 2.0 * std::f32::consts::PI;
        } else if self.phi < -std::f32::consts::PI {
            self.phi += 2.0 * std::f32::consts::PI;
        }
        let bit = (b == self.b2) as u8;
        self.b2 = self.b1;
        self.b1 = b;
        if self.k < 3 {
            return None;
        }
        self.bits += 1;
        // Nothing open after the training and flag, or too long: done.
        if self.bits > self.max_bits || (self.bits > 64 && !self.hdlc.in_frame()) {
            self.active = false;
            return None;
        }
        match self.hdlc.bit(bit) {
            HdlcEvent::Candidate { bits, whole } => {
                self.active = false;
                Some((bits, whole))
            }
            HdlcEvent::None => None,
        }
    }
}
