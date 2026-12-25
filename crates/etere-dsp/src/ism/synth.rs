//! Synthetic ISM bursts for the tests: on-off keying from a pulse/gap
//! timeline, 2-FSK from a bit string, into 8-bit IQ with Gaussian noise.

pub use crate::adsb::synth::Rng;
use std::f64::consts::PI;

/// Complex baseband under construction, at `rate`, values in full-scale units.
pub struct Scene {
    pub rate: f64,
    pub z: Vec<(f32, f32)>,
}

impl Scene {
    pub fn new(rate: f64, seconds: f64) -> Self {
        Self { rate, z: vec![(0.0, 0.0); (rate * seconds) as usize] }
    }

    /// OOK: `timeline` in us, positive = carrier on, negative = off, starting at `t0` s.
    pub fn ook(&mut self, t0: f64, offset_hz: f64, amp: f32, timeline: &[i32]) {
        let mut t = t0;
        let w = 2.0 * PI * offset_hz / self.rate;
        for &d in timeline {
            let len = d.unsigned_abs() as f64 * 1e-6;
            if d > 0 {
                let a = (t * self.rate).round() as usize;
                let b = ((t + len) * self.rate).round() as usize;
                for i in a..b.min(self.z.len()) {
                    let (s, c) = (w * i as f64).sin_cos();
                    self.z[i].0 += amp * c as f32;
                    self.z[i].1 += amp * s as f32;
                }
            }
            t += len;
        }
    }

    /// 2-FSK, phase-continuous: bits at `baud`, tones at offset +- dev (1 = upper).
    pub fn fsk(&mut self, t0: f64, offset_hz: f64, dev_hz: f64, baud: f64, amp: f32, bits: &[u8]) {
        let a = (t0 * self.rate).round() as usize;
        let n = (bits.len() as f64 / baud * self.rate).round() as usize;
        let mut ph = 0.0f64;
        for k in 0..n {
            let i = a + k;
            if i >= self.z.len() {
                break;
            }
            let bit = bits[((k as f64 / self.rate * baud) as usize).min(bits.len() - 1)];
            let f = offset_hz + if bit != 0 { dev_hz } else { -dev_hz };
            ph += 2.0 * PI * f / self.rate;
            let (s, c) = ph.sin_cos();
            self.z[i].0 += amp * c as f32;
            self.z[i].1 += amp * s as f32;
        }
    }

    /// Gaussian 2-FSK, phase-continuous: the ±`dev_hz` steps of the bits
    /// smoothed by a Gaussian of bandwidth-time product `bt` (computed at
    /// 16 points per bit, interpolated in between).
    #[allow(clippy::too_many_arguments)]
    pub fn gfsk(&mut self, t0: f64, offset_hz: f64, dev_hz: f64, baud: f64, bt: f64, amp: f32, bits: &[u8]) {
        const M: usize = 16;
        if bits.is_empty() {
            return;
        }
        let sigma = M as f64 * (2f64.ln()).sqrt() / (2.0 * PI * bt);
        let half = (3.0 * sigma).ceil() as i64;
        let kern: Vec<f64> = (-half..=half).map(|i| (-(i as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
        let ks: f64 = kern.iter().sum();
        let nrz = |i: i64| -> f64 {
            let b = (i.max(0) as usize / M).min(bits.len() - 1);
            if bits[b] != 0 {
                1.0
            } else {
                -1.0
            }
        };
        let n_sub = bits.len() * M;
        let shaped: Vec<f64> = (0..n_sub as i64).map(|i| kern.iter().enumerate().map(|(k, w)| w * nrz(i + k as i64 - half)).sum::<f64>() / ks).collect();
        let a = (t0 * self.rate).round() as usize;
        let n = (bits.len() as f64 / baud * self.rate).round() as usize;
        let mut ph = 0.0f64;
        for k in 0..n {
            let i = a + k;
            if i >= self.z.len() {
                break;
            }
            let u = k as f64 / self.rate * baud * M as f64 - 0.5;
            let j = (u.floor().max(0.0) as usize).min(n_sub - 1);
            let f = (u - j as f64).clamp(0.0, 1.0);
            let s = shaped[j] + f * (shaped[(j + 1).min(n_sub - 1)] - shaped[j]);
            ph += 2.0 * PI * (offset_hz + dev_hz * s) / self.rate;
            let (sn, cs) = ph.sin_cos();
            self.z[i].0 += amp * cs as f32;
            self.z[i].1 += amp * sn as f32;
        }
    }

    /// Adds Gaussian noise (rms per component, in counts) and quantises to i8.
    pub fn to_iq(&self, noise_counts: f64, rng: &mut Rng) -> Vec<i8> {
        let mut out = Vec::with_capacity(2 * self.z.len());
        for &(i, q) in &self.z {
            let (a, b) = rng.gauss();
            out.push((i as f64 * 128.0 + a * noise_counts).round().clamp(-128.0, 127.0) as i8);
            out.push((q as f64 * 128.0 + b * noise_counts).round().clamp(-128.0, 127.0) as i8);
        }
        out
    }
}

/// Amplitude (full scale) giving `snr_db` against noise of `noise_counts`
/// rms per component, measured in `bw_hz` at `rate`.
pub fn amplitude_for(snr_db: f64, noise_counts: f64, bw_hz: f64, rate: f64) -> f32 {
    let noise_power = 2.0 * (noise_counts / 128.0).powi(2) * bw_hz / rate;
    (noise_power * 10f64.powf(snr_db / 10.0)).sqrt() as f32
}

/// OOK pulse-width timeline: bit 1 = short pulse, as in [`super::analyse`].
pub fn pwm_timeline(bits: &[u8], short_us: i32, long_us: i32, period_us: i32) -> Vec<i32> {
    let mut t = Vec::new();
    for &b in bits {
        let p = if b != 0 { short_us } else { long_us };
        t.push(p);
        t.push(-(period_us - p));
    }
    t
}

/// OOK Manchester timeline (high-low = 1), half-bit `half_us`.
pub fn manchester_timeline(bits: &[u8], half_us: i32) -> Vec<i32> {
    let mut h = Vec::new();
    for &b in bits {
        if b != 0 {
            h.extend([1u8, 0]);
        } else {
            h.extend([0u8, 1]);
        }
    }
    levels_timeline(&h, half_us)
}

/// Timeline from levels at a fixed symbol period.
pub fn levels_timeline(h: &[u8], sym_us: i32) -> Vec<i32> {
    let mut t: Vec<i32> = Vec::new();
    for &v in h {
        let d = if v != 0 { sym_us } else { -sym_us };
        match t.last_mut() {
            Some(x) if (*x > 0) == (d > 0) => *x += d,
            _ => t.push(d),
        }
    }
    t
}
