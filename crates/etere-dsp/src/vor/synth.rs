//! Beacons for the tests, at the rate of a channel.

use crate::cw::morse::pattern_of;
use num_complex::Complex32;
use std::f64::consts::TAU;

/// xorshift64* with a normal distribution on top.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Noise {
        Noise(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Two independent normal values.
    pub fn pair(&mut self) -> (f64, f64) {
        let (r, a) = ((-2.0 * self.unit().ln()).sqrt(), TAU * self.unit());
        (r * a.cos(), r * a.sin())
    }
}

#[derive(Clone)]
pub struct Beacon {
    pub bearing: f64,
    /// Carrier over the noise density, dBHz.
    pub cn0: f64,
    pub sub_hz: f64,
    /// Rate of both modulations, Hz.
    pub rate: f64,
    pub offset_hz: f64,
    pub am: f64,
    pub sub: f64,
    pub ident: &'static str,
}

impl Default for Beacon {
    fn default() -> Self {
        Beacon { bearing: 0.0, cn0: 40.0, sub_hz: 9_960.0, rate: 30.0, offset_hz: -780.0, am: 0.3, sub: 0.3, ident: "" }
    }
}

/// `seconds` of the beacon from `t0` on, at `fs`, in noise of density 1/fs.
pub fn beacon(b: &Beacon, fs: f64, t0: f64, seconds: f64, noise: &mut Noise) -> Vec<Complex32> {
    let amp = (10f64.powf(b.cn0 / 10.0) / fs).sqrt();
    let keys = keying(b.ident);
    (0..(seconds * fs).round() as usize)
        .map(|i| {
            let t = t0 + i as f64 / fs;
            let w = TAU * b.rate * t;
            let mut e = 1.0 + b.am * (w - b.bearing.to_radians()).cos() + b.sub * (TAU * b.sub_hz * t + 16.0 * w.sin()).cos();
            if keys.iter().any(|k| k.contains(&(t % 10.0))) {
                e += 0.1 * (TAU * 1_020.0 * t).cos();
            }
            let (s, c) = (TAU * (b.offset_hz * t).fract()).sin_cos();
            let (x, y) = noise.pair();
            let n = std::f64::consts::FRAC_1_SQRT_2;
            Complex32::new((amp * e * c + n * x) as f32, (amp * e * s + n * y) as f32)
        })
        .collect()
}

/// The marks of an identifier at 7 words per minute, s.
fn keying(ident: &str) -> Vec<std::ops::Range<f64>> {
    let (dot, mut t, mut out) = (1.2 / 7.0, 0.0, Vec::new());
    for c in ident.chars() {
        for e in pattern_of(c).expect("a letter").chars() {
            let len = if e == '-' { 3.0 * dot } else { dot };
            out.push(t..t + len);
            t += len + dot;
        }
        t += 2.0 * dot;
    }
    out
}
