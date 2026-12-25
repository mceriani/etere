//! Synthetic 9600 bit/s G3RUH packets for the tests: invented AX.25 UI
//! frames (TLM, SAT001, TEST01, NOCALL), HDLC with stuffing, NRZI,
//! scrambler, Gaussian-shaped FSK (BT 0.5, +-3 kHz) with an offset that may
//! drift, and white noise for a given Eb/N0.

use super::{Scrambler, BAUD};
use crate::data::crc16_x25;
use crate::data::testutil::Rng;
use num_complex::Complex32;
use std::f64::consts::PI;

fn addr(call: &str, ssid: u8, last: bool) -> [u8; 7] {
    let mut a = [b' ' << 1; 7];
    for (i, c) in call.bytes().take(6).enumerate() {
        a[i] = c << 1;
    }
    a[6] = 0x60 | ((ssid & 15) << 1) | last as u8;
    a
}

/// Frame number `i` (without FCS): text or binary information of
/// `info_len` bytes (and two of the number when binary).
pub fn frame(i: u32, info_len: usize, binary: bool) -> Vec<u8> {
    let path = i.is_multiple_of(5);
    let mut f = Vec::new();
    f.extend_from_slice(&addr("TLM", 0, false));
    f.extend_from_slice(&addr(if i.is_multiple_of(3) { "TEST01" } else { "SAT001" }, (i % 16) as u8, !path));
    if path {
        f.extend_from_slice(&addr("NOCALL", 1, true));
    }
    f.extend_from_slice(&[0x03, 0xF0]);
    let mut rng = Rng(0x9600 + i as u64 * 7919);
    if binary {
        f.extend_from_slice(&[i as u8, (i >> 8) as u8]);
        for _ in 0..info_len {
            f.push((rng.next_u32() >> 8) as u8);
        }
    } else {
        f.extend_from_slice(format!("#{i:04} ").as_bytes());
        for _ in 0..info_len {
            f.push(0x30 + (rng.next_u32() % 0x4B) as u8);
        }
    }
    f
}

/// Bits of one transmission in the order sent (before NRZI).
fn hdlc_bits(frame: &[u8], preamble: usize) -> Vec<u8> {
    let fcs = crc16_x25(frame);
    let mut data = frame.to_vec();
    data.push(fcs as u8);
    data.push((fcs >> 8) as u8);
    let flag = |out: &mut Vec<u8>| (0..8).for_each(|k| out.push((0x7Eu8 >> k) & 1));
    let mut out = Vec::new();
    (0..preamble).for_each(|_| flag(&mut out));
    let mut ones = 0;
    for b in data {
        for k in 0..8 {
            let v = (b >> k) & 1;
            out.push(v);
            if v == 1 {
                ones += 1;
                if ones == 5 {
                    out.push(0);
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
    }
    (0..3).for_each(|_| flag(&mut out));
    out
}

/// The air: signal of amplitude 1, noise added by [`Air::take`].
pub struct Air {
    fs: f64,
    offset: f64,
    drift: f64,
    sigma: f64,
    rng: Rng,
    phase: f64,
    x: Vec<Complex32>,
    taps: Vec<f64>,
}

impl Air {
    /// `drift`: Hz/s; `ebn0`: dB (None: no noise).
    pub fn new(fs: f64, offset: f64, drift: f64, ebn0: Option<f64>, seed: u64) -> Air {
        let sigma = ebn0.map_or(0.0, |e| (fs / (BAUD * 2.0 * 10f64.powf(e / 10.0))).sqrt());
        let sps = fs / BAUD;
        let n = ((4.0 * sps) as usize) | 1;
        let a = (2f64.ln() / 2.0).sqrt() / 0.5;
        let mut taps: Vec<f64> = (0..n).map(|k| (k as f64 - (n / 2) as f64) / sps).map(|t| (-(PI * t / a).powi(2)).exp()).collect();
        let s: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|v| *v /= s);
        Air { fs, offset, drift, sigma, rng: Rng(seed | 1), phase: 0.0, x: Vec::new(), taps }
    }

    fn t(&self) -> f64 {
        self.x.len() as f64 / self.fs
    }

    pub fn silence(&mut self, s: f64) {
        let n = (s * self.fs) as usize;
        self.x.extend(std::iter::repeat_n(Complex32::new(0.0, 0.0), n));
    }

    /// One transmission of `frame` with `preamble` flags.
    pub fn burst(&mut self, frame: &[u8], preamble: usize) {
        let bits = hdlc_bits(frame, preamble);
        let mut scr = Scrambler::default();
        let mut level = 0u8;
        let line: Vec<f64> = bits
            .iter()
            .map(|&b| {
                if b == 0 {
                    level ^= 1;
                }
                if scr.bit(level) == 1 { 1.0 } else { -1.0 }
            })
            .collect();
        let sps = self.fs / BAUD;
        let m = (line.len() as f64 * sps) as usize;
        let nrz: Vec<f64> = (0..m).map(|k| line[((k as f64 / sps) as usize).min(line.len() - 1)]).collect();
        let h = self.taps.len() / 2;
        for k in 0..m {
            let mut v = 0.0;
            for (j, &t) in self.taps.iter().enumerate() {
                let i = k as isize + j as isize - h as isize;
                if i >= 0 && (i as usize) < m {
                    v += t * nrz[i as usize];
                }
            }
            let f = 3000.0 * v + self.offset + self.drift * self.t();
            self.phase = (self.phase + 2.0 * PI * f / self.fs) % (2.0 * PI);
            self.x.push(Complex32::new(self.phase.cos() as f32, self.phase.sin() as f32));
        }
    }

    /// An unmodulated carrier `off` Hz from the channel, `db` over the
    /// noise in 15 kHz, for `s` seconds.
    pub fn carrier(&mut self, off: f64, db: f64, s: f64) {
        let a = (10f64.powf(db / 10.0) * 2.0 * self.sigma * self.sigma * 15e3 / self.fs).sqrt().max(0.1);
        for _ in 0..(s * self.fs) as usize {
            self.phase = (self.phase + 2.0 * PI * off / self.fs) % (2.0 * PI);
            self.x.push(Complex32::new((a * self.phase.cos()) as f32, (a * self.phase.sin()) as f32));
        }
    }

    pub fn take(&mut self) -> Vec<Complex32> {
        let mut x = std::mem::take(&mut self.x);
        if self.sigma > 0.0 {
            for v in &mut x {
                let (p, q) = (self.rng.gauss(), self.rng.gauss());
                *v += Complex32::new((self.sigma * p) as f32, (self.sigma * q) as f32);
            }
        }
        x
    }
}
