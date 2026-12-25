//! `--sim-watch`: extra simulator signals for the Sorveglianza test, with a
//! known schedule in stream time (samples handed out / rate). Off unless
//! the switch is given: the normal simulator is unchanged.
//!
//! * A, B: keyed NFM voice 200 kHz apart (`A_ON`, `B_ON`).
//! * C: a steady carrier.
//! * Every 40 s, from 20 s, the external noise rises by 6 dB for 12 s.

use std::sync::atomic::{AtomicBool, Ordering};

use super::{add_signal, to_i16, SimMod, SimSignal, LOOP_HZ};

pub static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub const A_HZ: f64 = 160_600_000.0;
pub const B_HZ: f64 = 160_800_000.0;
pub const C_HZ: f64 = 161_500_000.0;
/// A frequency with nothing on it.
pub const EMPTY_HZ: f64 = 159_300_000.0;
/// Suggested centre.
pub const CENTRE_HZ: f64 = 160_000_000.0;

/// On intervals, stream seconds.
pub const A_ON: &[(f64, f64)] = &[(5.0, 9.0), (30.0, 36.0), (50.0, 58.0), (85.0, 89.0), (105.0, 110.0)];
pub const B_ON: &[(f64, f64)] = &[(15.0, 19.0), (53.0, 56.0), (59.5, 66.0), (75.0, 80.0), (87.0, 92.0), (95.0, 100.0)];

pub fn noise_rise(t: f64) -> bool {
    t >= 20.0 && (t - 20.0).rem_euclid(40.0) < 12.0
}

fn on(sched: &[(f64, f64)], t: f64) -> bool {
    sched.iter().any(|&(a, b)| t >= a && t < b)
}

#[derive(Default)]
pub struct SimWatch {
    a: Vec<i16>,
    b: Vec<i16>,
    c: Vec<i16>,
    /// Complex samples handed out since the source was created.
    sent: u64,
    rate: f64,
}

impl SimWatch {
    /// Renders the loops for a tuning (`n` complex samples, aligned with the
    /// simulator's own loops).
    pub fn render(&mut self, fs: f64, centre: f64, n: usize) {
        self.rate = fs;
        let one = |f: f64, level: f64, modulation: SimMod, seed: u64| {
            let mut acc = vec![0f32; 2 * n];
            let off = f - centre;
            if off.abs() < fs * 0.5 {
                let sig = SimSignal { freq_hz: f, level, modulation, keyed: false };
                add_signal(&mut acc, fs, (off / LOOP_HZ).round() * LOOP_HZ, &sig, seed);
            }
            to_i16(&acc)
        };
        self.a = one(A_HZ, 0.006, SimMod::SpeechFm { deviation: 2_500.0 }, 0xA1);
        self.b = one(B_HZ, 0.004, SimMod::SpeechFm { deviation: 2_500.0 }, 0xB2);
        self.c = one(C_HZ, 0.01, SimMod::Carrier, 0xC3);
    }

    /// Adds the scheduled signals (and the noise rise) to the block `out`
    /// (converted i8), from loop position `pos`; `noise` is the simulator's
    /// external noise for the block, `g` its gain to counts.
    pub fn add(&mut self, out: &mut [i8], noise: &[i16], pos: usize, g: f32) {
        let len = out.len();
        if self.a.len() < pos + len || self.rate <= 0.0 {
            return;
        }
        let t = self.sent as f64 / self.rate;
        self.sent += (len / 2) as u64;
        let (a_on, b_on, rise) = (on(A_ON, t), on(B_ON, t), noise_rise(t));
        let (a, b, c) = (&self.a[pos..pos + len], &self.b[pos..pos + len], &self.c[pos..pos + len]);
        for i in 0..len {
            let mut v = c[i] as f32;
            if a_on {
                v += a[i] as f32;
            }
            if b_on {
                v += b[i] as f32;
            }
            if rise {
                // Twice the noise amplitude: +6 dB.
                v += noise[i] as f32;
            }
            out[i] = (out[i] as f32 + v * g).round().clamp(-128.0, 127.0) as i8;
        }
    }
}
