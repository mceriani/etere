//! Synthetic FT8 transmissions for the tests (invented call signs only):
//! continuous-phase 8-GFSK (BT = 2, the published shaping of FT8) with a
//! short raised-cosine ramp at both ends, at any sample rate, with an
//! optional linear frequency drift.

use super::{NN, SYMBOL_S, TONE_HZ};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Bandwidth-time product of the Gaussian frequency shaping.
pub const BT: f64 = 2.0;
/// Points of the pulse table per symbol.
const TABLE_RES: usize = 256;

/// One transmission placed in a stream.
#[derive(Clone, Debug)]
pub struct Transmission {
    pub tones: [u8; NN],
    /// Frequency of tone 0 at the start (Hz, in the stream's baseband).
    pub freq_hz: f64,
    /// Start of the first symbol (s, stream time).
    pub start_s: f64,
    /// Amplitude (the stream's units).
    pub amp: f64,
    /// Total linear drift over the 79 symbols (Hz).
    pub drift_hz: f64,
    /// Initial phase (rad).
    pub phase: f64,
}

/// erf by Abramowitz and Stegun 7.1.26 (|error| < 1.5e-7).
fn erf(x: f64) -> f64 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0 - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t * (-x * x).exp();
    s * y
}

/// Gaussian-filtered rectangular frequency pulse of one symbol, centred
/// at 0, argument in symbols; tabulated over [-1.5, 1.5].
fn pulse_table() -> Vec<f64> {
    let c = PI * BT * (2.0 / std::f64::consts::LN_2).sqrt();
    (0..=3 * TABLE_RES)
        .map(|i| {
            let tau = i as f64 / TABLE_RES as f64 - 1.5;
            0.5 * (erf(c * (tau + 0.5)) - erf(c * (tau - 0.5)))
        })
        .collect()
}

/// Generator of transmissions into complex buffers at `rate`.
pub struct Modulator {
    rate: f64,
    table: Vec<f64>,
}

impl Modulator {
    pub fn new(rate: f64) -> Self {
        Modulator { rate, table: pulse_table() }
    }

    fn pulse(&self, tau: f64) -> f64 {
        if !(-1.5..1.5).contains(&tau) {
            return 0.0;
        }
        let x = (tau + 1.5) * TABLE_RES as f64;
        let i = x as usize;
        let f = x - i as f64;
        self.table[i] * (1.0 - f) + self.table[(i + 1).min(3 * TABLE_RES)] * f
    }

    /// Adds `tx` to `buf`, whose first sample is at stream time `t0` (s).
    /// The phase starts at `tx.phase` at the first sample written: a
    /// transmission split over several buffers is not phase-continuous.
    pub fn add(&self, buf: &mut [Complex32], t0: f64, tx: &Transmission) {
        let dur = NN as f64 * SYMBOL_S;
        let ramp = SYMBOL_S / 8.0;
        let i_start = ((tx.start_s - t0) * self.rate).ceil().max(0.0) as usize;
        let i_end = (((tx.start_s + dur - t0) * self.rate).floor().max(0.0) as usize).min(buf.len());
        let mut phase = tx.phase;
        let tone = |k: i64| -> f64 { tx.tones[k.clamp(0, NN as i64 - 1) as usize] as f64 };
        for (i, v) in buf.iter_mut().enumerate().take(i_end).skip(i_start) {
            let t = t0 + i as f64 / self.rate - tx.start_s;
            let ts = t / SYMBOL_S;
            let k0 = ts.floor() as i64;
            let mut dev = 0.0;
            for k in k0 - 1..=k0 + 1 {
                dev += tone(k) * self.pulse(ts - (k as f64 + 0.5));
            }
            let f = tx.freq_hz + TONE_HZ * dev + tx.drift_hz * (t / dur);
            let env = if t < ramp {
                0.5 * (1.0 - (PI * t / ramp).cos())
            } else if t > dur - ramp {
                0.5 * (1.0 - (PI * (dur - t) / ramp).cos())
            } else {
                1.0
            };
            let a = tx.amp * env;
            *v += Complex32::new((a * phase.cos()) as f32, (a * phase.sin()) as f32);
            phase += 2.0 * PI * f / self.rate;
            if phase > PI {
                phase -= 2.0 * PI;
            } else if phase < -PI {
                phase += 2.0 * PI;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulse_sums_to_one_over_symbols() {
        let m = Modulator::new(12_000.0);
        for tau in [0.0, 0.13, 0.37, 0.5] {
            let s: f64 = (-3..=3).map(|k| m.pulse(tau + k as f64)).sum();
            assert!((s - 1.0).abs() < 1e-3, "{tau}: {s}");
        }
    }

    #[test]
    fn steady_tone_has_the_expected_frequency() {
        let rate = 4_000.0;
        let m = Modulator::new(rate);
        let tx = Transmission { tones: [5; NN], freq_hz: 100.0, start_s: 0.0, amp: 1.0, drift_hz: 0.0, phase: 0.0 };
        let mut buf = vec![Complex32::new(0.0, 0.0); (rate * 12.0) as usize];
        m.add(&mut buf, 0.0, &tx);
        // Accumulated in f64: an f32 sum of 39000 terms drifts by ~1e-4 rad.
        let (mut re, mut im) = (0f64, 0f64);
        for w in buf[1000..40_000].windows(2) {
            let p = w[1] * w[0].conj();
            re += p.re as f64;
            im += p.im as f64;
        }
        let f = im.atan2(re) * rate / (2.0 * PI);
        assert!((f - (100.0 + 5.0 * TONE_HZ)).abs() < 0.01, "{f}");
    }
}
