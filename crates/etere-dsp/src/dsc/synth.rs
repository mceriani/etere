//! DSC transmitter for the tests: invented numbers only.

use super::rx::{code, phasing, SHIFT_HZ};
use crate::nx::synth::Rng;
use num_complex::Complex32;
use std::f64::consts::PI;

/// A call to send.
#[derive(Clone)]
pub struct Sent {
    /// From the format specifier (once) to the end character.
    pub symbols: Vec<u8>,
    /// Alternating bits before the phasing: 200 or 20.
    pub dots: usize,
    /// A character (of the message, the format counted twice) spoiled in
    /// both copies: another good character.
    pub spoiled: Option<usize>,
    /// Characters after the end, as an expansion sequence would send.
    pub more: Vec<u8>,
}

impl Sent {
    pub fn new(symbols: &[u8]) -> Sent {
        Sent { symbols: symbols.to_vec(), dots: 200, spoiled: None, more: Vec::new() }
    }

    /// The bits, first sent first; true is the lower tone.
    pub fn bits(&self) -> Vec<bool> {
        let check = self.symbols.iter().fold(0, |a, v| a ^ v);
        let end = self.symbols[self.symbols.len() - 1];
        let mut msg = vec![self.symbols[0]];
        msg.extend(&self.symbols);
        msg.push(check);
        if let Some(k) = self.spoiled {
            msg[k] ^= 3;
        }
        let mut place = vec![end; 2 * (8 + msg.len())];
        phasing().for_each(|(at, v)| place[at] = v);
        for (k, &v) in msg.iter().enumerate() {
            place[2 * (6 + k)] = v;
            place[2 * (8 + k) + 1] = v;
        }
        place.extend(&self.more);
        (0..self.dots).map(|k| k % 2 == 0).chain(place.into_iter().flat_map(code)).collect()
    }

    pub fn seconds(&self) -> f64 {
        self.bits().len() as f64 / 100.0
    }
}

/// Adds the bits to `out` from time `t` (s), centred on `freq_hz` of the
/// band, at amplitude `amp`; `ppm`: the transmitter's clock error.
pub fn add(out: &mut [Complex32], rate: f64, t: f64, bits: &[bool], freq_hz: f64, amp: f64, ppm: f64) {
    let bit = 100.0 * (1.0 + ppm * 1e-6) / rate;
    let (mut phase, first) = (0.0f64, (t * rate) as usize);
    for (n, s) in out.iter_mut().skip(first).enumerate() {
        let Some(&b) = bits.get((n as f64 * bit) as usize) else { break };
        let (y, x) = (2.0 * PI * phase).sin_cos();
        *s += Complex32::new((amp * x) as f32, (amp * y) as f32);
        phase = (phase + (freq_hz + if b { -SHIFT_HZ } else { SHIFT_HZ }) / rate).fract();
    }
}

/// White noise of unit power in 500 Hz: a call of amplitude 1 is then at 0
/// dB in 500 Hz.
pub fn noise(out: &mut [Complex32], rate: f64, rng: &mut Rng) {
    let g = (rate / 500.0 / 2.0).sqrt();
    for s in out {
        let (a, b) = rng.gauss();
        *s += Complex32::new((g * a) as f32, (g * b) as f32);
    }
}

/// Two paths 2 ms apart, each fading by itself with a Doppler spread of
/// `spread_hz`; the mean power stays.
pub fn fade(x: &mut [Complex32], rate: f64, spread_hz: f64, rng: &mut Rng) {
    // A sum of eight oscillators of random frequency per path.
    let mut path = || -> Vec<(f64, f64, f64)> {
        (0..8)
            .map(|_| {
                let (f, _) = rng.gauss();
                let (a, b) = rng.gauss();
                (f * spread_hz / 2.0, a, b)
            })
            .collect()
    };
    let (p1, p2) = (path(), path());
    let gain = |p: &[(f64, f64, f64)], t: f64| {
        p.iter().fold(Complex32::new(0.0, 0.0), |s, &(f, a, b)| {
            let (y, x) = (2.0 * PI * f * t).sin_cos();
            s + Complex32::new((a * x - b * y) as f32, (a * y + b * x) as f32) / 32.0f32.sqrt()
        })
    };
    let late = (0.002 * rate) as usize;
    let dry = x.to_vec();
    // The gains change slowly: one value per 5 ms.
    let hop = (0.005 * rate) as usize;
    for (k, c) in x.chunks_mut(hop).enumerate() {
        let t = (k * hop) as f64 / rate;
        let (g1, g2) = (gain(&p1, t), gain(&p2, t));
        for (n, s) in c.iter_mut().enumerate() {
            let at = k * hop + n;
            *s = dry[at] * g1 + if at >= late { dry[at - late] * g2 } else { Complex32::new(0.0, 0.0) };
        }
    }
}

/// Two decimal digits per character.
pub fn pairs(s: &str) -> Vec<u8> {
    s.as_bytes().chunks(2).map(|c| c.iter().fold(0, |a, d| 10 * a + d - b'0')).collect()
}

/// A nine-digit number as sent.
pub fn station(n: &str) -> Vec<u8> {
    pairs(&format!("{n}0"))
}

/// Invented calls of every kind the tests use.
pub fn samples() -> Vec<Vec<u8>> {
    let (a, b, c, d) = (station("235000111"), station("004400222"), station("636000333"), station("247000444"));
    let j = |parts: &[&[u8]]| parts.concat();
    let no = [126u8; 6];
    let place = pairs("1433000915");
    vec![
        j(&[&[112], &a, &[103], &place, &[13, 42, 109, 127]]),
        j(&[&[116, 112], &b, &[110], &a, &[103], &place, &[13, 42, 109, 127]]),
        j(&[&[102], &pairs("1450090505"), &[110], &b, &[109, 126, 6, 21, 50, 6, 21, 50, 127]]),
        j(&[&[120], &a, &[108], &c, &[118, 126], &no, &[117]]),
        j(&[&[120], &c, &[108], &a, &[118, 126], &no, &[122]]),
        j(&[&[120], &b, &[100], &d, &[109, 126, 8, 25, 50, 8, 77, 90, 117]]),
        j(&[&[120], &b, &[108], &d, &[121, 126], &pairs("2334515130"), &[126, 6, 15, 122]]),
        j(&[&[120], &b, &[100], &d, &[115, 126, 41, 26, 85, 50, 41, 26, 85, 50, 117]]),
        j(&[&[123], &b, &[100], &d, &[109, 126, 8, 25, 50, 8, 77, 90, 105, 0, 1, 23, 45, 117]]),
    ]
}
