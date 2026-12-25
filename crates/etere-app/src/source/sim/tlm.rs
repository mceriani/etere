//! Test scene: a 300 Bd telemetry station, generated live. Off by default.
//!
//! Every [`PERIOD_S`] it sends one burst: 0.7 s of mark, then a made-up
//! frame. In scene [`BAD`] the frame's checksum is wrong: the modem is there,
//! no message ever is.

use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU8, Ordering};

use etere_dsp::tlm300::{synth::frame, Pair, BAUD};

use super::{filter_width, received_offset};

pub static SCENE: AtomicU8 = AtomicU8::new(OFF);
pub const OFF: u8 = 0;
pub const GOOD: u8 = 1;
pub const BAD: u8 = 2;

pub const STATION_HZ: f64 = 458_212_500.0;
pub const PERIOD_S: f64 = 2.0;
const LEAD_S: f64 = 0.7;
const TAIL_S: f64 = 0.05;
/// RMS level at the reference gain, as the DMR scene's stations.
const LEVEL: f64 = 0.02;
const DEVIATION_HZ: f64 = 2_500.0;

pub fn enabled() -> bool {
    SCENE.load(Ordering::Relaxed) != OFF
}

pub struct SimTlm {
    /// The frame in 8N1, start bit first; true = mark.
    bits: Vec<bool>,
    fs: f64,
    /// For the current tuning: offset (Hz) and amplitude factor.
    here: Option<(f64, f64)>,
    /// Stream time, s; phases of the audio tone and of the carrier.
    t: f64,
    tone: f64,
    carrier: f64,
}

impl Default for SimTlm {
    fn default() -> Self {
        let mut octets = frame(0x16, [0x5A, 0xC3], 0x21, &[0x10, 0x20, 0x30]);
        if SCENE.load(Ordering::Relaxed) == BAD {
            let k = octets.len() - 2;
            octets[k] ^= 0x04;
        }
        let bits = octets.iter().flat_map(|&o| std::iter::once(false).chain((0..8).map(move |k| (o >> k) & 1 == 1)).chain(std::iter::once(true))).collect();
        SimTlm { bits, fs: 1.0, here: None, t: 0.0, tone: 0.0, carrier: 0.0 }
    }
}

impl SimTlm {
    pub fn render(&mut self, fs: f64, centre: f64, bb_filter: u32, rate: u32) {
        self.fs = fs;
        self.here = received_offset(STATION_HZ - centre, fs, filter_width(bb_filter, rate)).filter(|(off, _)| off.abs() < 0.48 * fs);
    }

    /// Adds the station to the next block (see `SimDmr::add`).
    pub fn add(&mut self, out: &mut [i8], g: f32, scale: f32) {
        let n = out.len() / 2;
        let t0 = self.t;
        self.t += n as f64 / self.fs;
        let Some((off, att)) = self.here else { return };
        let sending = LEAD_S + self.bits.len() as f64 / BAUD + TAIL_S;
        if t0.rem_euclid(PERIOD_S) >= sending && t0.rem_euclid(PERIOD_S) + (n as f64 / self.fs) < PERIOD_S {
            return;
        }
        let amp = (LEVEL * 128.0 * att) as f32 * scale * g;
        for (i, p) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let t = (t0 + i as f64 / self.fs).rem_euclid(PERIOD_S);
            if t >= sending {
                continue;
            }
            let mark = t < LEAD_S || self.bits.get(((t - LEAD_S) * BAUD) as usize).copied().unwrap_or(true);
            let hz = if mark { Pair::High.mark_hz() } else { Pair::High.space_hz() };
            self.tone = (self.tone + TAU * hz / self.fs) % TAU;
            self.carrier = (self.carrier + TAU * (off + DEVIATION_HZ * self.tone.sin()) / self.fs) % TAU;
            let (s, c) = self.carrier.sin_cos();
            p[0] = (p[0] as f32 + amp * c as f32).round().clamp(-128.0, 127.0) as i8;
            p[1] = (p[1] as f32 + amp * s as f32).round().clamp(-128.0, 127.0) as i8;
        }
    }
}
