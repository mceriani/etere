//! Synthetic FT4 transmissions for the tests (documentation call signs
//! only): continuous-phase 4-GFSK (BT = 1) with the ramp symbols at both
//! ends, at any sample rate, with an optional linear frequency drift.

use super::{NN, SYMBOL_S, TONE_HZ};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Bandwidth-time product of the Gaussian frequency shaping.
pub const BT: f64 = 1.0;
const TABLE_RES: usize = 256;

/// One transmission placed in a stream.
#[derive(Clone, Debug)]
pub struct Transmission {
    pub tones: [u8; NN],
    /// Frequency of tone 0 (Hz, in the stream's baseband).
    pub freq_hz: f64,
    /// Start of the first (ramp) symbol (s, stream time).
    pub start_s: f64,
    pub amp: f64,
    /// Total linear drift over the transmission (Hz).
    pub drift_hz: f64,
    pub phase: f64,
}

fn erf(x: f64) -> f64 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0 - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t * (-x * x).exp();
    s * y
}

/// The frequency pulse of one symbol, argument in symbols, over [-1.5, 1.5].
fn pulse_table() -> Vec<f64> {
    let c = PI * BT * (2.0 / std::f64::consts::LN_2).sqrt();
    (0..=3 * TABLE_RES)
        .map(|i| {
            let tau = i as f64 / TABLE_RES as f64 - 1.5;
            0.5 * (erf(c * (tau + 0.5)) - erf(c * (tau - 0.5)))
        })
        .collect()
}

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
    pub fn add(&self, buf: &mut [Complex32], t0: f64, tx: &Transmission) {
        let dur = NN as f64 * SYMBOL_S;
        let i_start = ((tx.start_s - t0) * self.rate).ceil().max(0.0) as usize;
        let i_end = (((tx.start_s + dur - t0) * self.rate).floor().max(0.0) as usize).min(buf.len());
        let mut phase = tx.phase;
        let tone = |k: i64| -> f64 {
            if k < 0 || k >= NN as i64 {
                0.0
            } else {
                tx.tones[k as usize] as f64
            }
        };
        for (i, v) in buf.iter_mut().enumerate().take(i_end).skip(i_start) {
            let t = t0 + i as f64 / self.rate - tx.start_s;
            let ts = t / SYMBOL_S;
            let k0 = ts.floor() as i64;
            let mut dev = 0.0;
            for k in k0 - 1..=k0 + 1 {
                dev += tone(k) * self.pulse(ts - (k as f64 + 0.5));
            }
            let f = tx.freq_hz + TONE_HZ * dev + tx.drift_hz * (t / dur - 0.5);
            let env = if t < SYMBOL_S {
                0.5 * (1.0 - (PI * t / SYMBOL_S).cos())
            } else if t > dur - SYMBOL_S {
                0.5 * (1.0 - (PI * (dur - t) / SYMBOL_S).cos())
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
