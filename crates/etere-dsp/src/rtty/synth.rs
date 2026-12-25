//! Synthetic teleprinter signal for the tests: random ITA2 text, continuous
//! phase FSK, white noise at a signal-to-noise in a bandwidth equal to the
//! speed, optional fade of one tone.

use super::ita2::{self, FIGS, LTRS};
use crate::cw::synth::Rng;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Random text of letters, figures and spaces (no line controls): words of
/// 1-7 characters, a figure group now and then.
pub fn random_text(rng: &mut Rng, chars: usize) -> String {
    const L: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const F: &[u8] = b"0123456789-?:.,/()+='";
    let mut s = String::new();
    let mut n = 0;
    while n < chars {
        if !s.is_empty() {
            s.push(' ');
        }
        let figs = rng.uniform() < 0.25;
        let w = 1 + rng.below(7);
        for _ in 0..w.min(chars - n) {
            let c = if figs { F[rng.below(F.len())] } else { L[rng.below(L.len())] };
            s.push(c as char);
            n += 1;
        }
    }
    s
}

/// ITA2 codes of a text, with LTRS/FIGS inserted where the case changes
/// (and one LTRS at the start).
pub fn codes(text: &str) -> Vec<u8> {
    let mut v = vec![LTRS, LTRS];
    let mut figs = false;
    for c in text.chars() {
        let Some((code, case)) = ita2::encode(c) else { continue };
        if let Some(f) = case {
            if f != figs {
                v.push(if f { FIGS } else { LTRS });
                figs = f;
            }
        }
        v.push(code);
    }
    v
}

/// Bit levels (true = mark) in half-bit steps: idle, then per character
/// start (space), 5 data bits least significant first, stop (mark) of
/// `stop` bits.
pub fn half_bits(codes: &[u8], stop: f64, idle_bits: usize) -> Vec<bool> {
    let mut v = vec![true; 2 * idle_bits];
    let stop_half = (stop * 2.0).round() as usize;
    for &c in codes {
        v.extend([false, false]);
        for b in 0..5 {
            let one = (c >> b) & 1 == 1;
            v.extend([one, one]);
        }
        v.extend(std::iter::repeat_n(true, stop_half));
    }
    v.extend(std::iter::repeat_n(true, 2 * idle_bits));
    v
}

/// Streaming FSK: mark on the upper tone.
pub struct Fsk {
    half: Vec<bool>,
    fs: f64,
    baud: f64,
    f_lo: f64,
    f_hi: f64,
    phase: f64,
    n: u64,
    amp: f64,
    sigma: f64,
    /// Fade of one tone: (upper tone?, start s, length s, attenuation dB).
    pub fade: Option<(bool, f64, f64, f64)>,
    pub rng: Rng,
}

impl Fsk {
    pub fn new(half: Vec<bool>, fs: f64, baud: f64, f_lo: f64, f_hi: f64, snr_db: Option<f64>, seed: u64) -> Self {
        let amp = 0.1;
        let sigma = match snr_db {
            Some(s) => (amp * amp * fs / (baud * 10f64.powf(s / 10.0)) / 2.0).sqrt(),
            None => 0.0,
        };
        Fsk { half, fs, baud, f_lo, f_hi, phase: 0.0, n: 0, amp, sigma, fade: None, rng: Rng(seed) }
    }

    pub fn total_s(&self) -> f64 {
        self.half.len() as f64 / (2.0 * self.baud)
    }

    pub fn fill(&mut self, out: &mut Vec<Complex32>, n: usize) -> bool {
        out.clear();
        while out.len() < n {
            let t = self.n as f64 / self.fs;
            let hb = (t * 2.0 * self.baud) as usize;
            if hb >= self.half.len() {
                break;
            }
            let mark = self.half[hb];
            let f = if mark { self.f_hi } else { self.f_lo };
            self.phase = (self.phase + 2.0 * PI * f / self.fs).rem_euclid(2.0 * PI);
            let mut a = self.amp;
            if let Some((upper, t0, len, db)) = self.fade {
                if upper == mark && t >= t0 && t < t0 + len {
                    a *= 10f64.powf(-db / 20.0);
                }
            }
            let mut v = Complex32::new((a * self.phase.cos()) as f32, (a * self.phase.sin()) as f32);
            if self.sigma > 0.0 {
                let (x, y) = self.rng.gauss();
                v += Complex32::new((x * self.sigma) as f32, (y * self.sigma) as f32);
            }
            out.push(v);
            self.n += 1;
        }
        !out.is_empty()
    }
}
