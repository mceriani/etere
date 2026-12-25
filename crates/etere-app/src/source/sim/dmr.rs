//! Test scene: DMR stations that transmit in bursts, generated live (a
//! burst is longer than the simulator's loop). Off by default.
//!
//! * Scene [`REAL`]: a repeater at [`BURST_HZ`] sending 0.18 s every 1.44 s
//!   (as 460.5375 MHz does on the board, colour code 5) and a handset
//!   without repeater at [`HANDSET_HZ`]: 27.5 ms on, 32.5 ms off, always
//!   (colour code 7).
//! * Scene [`COPY`]: only a strong bursting repeater at [`COPY_SOURCE_HZ`],
//!   outside the scanned range, whose copy one sample rate away (20 MS/s)
//!   lands on [`BURST_HZ`] with real DMR content.
//!
//! Time base: stream time (samples handed out / rate), so a burst stays
//! contiguous across blocks.

use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU8, Ordering};

use etere_dsp::synth::{generate_fsk4, Fsk4Frames, Fsk4Spec};

use super::{filter_width, received_offset};

pub static SCENE: AtomicU8 = AtomicU8::new(OFF);
pub const OFF: u8 = 0;
pub const REAL: u8 = 1;
pub const COPY: u8 = 2;

pub const BURST_HZ: f64 = 462_537_500.0;
pub const HANDSET_HZ: f64 = 463_037_500.0;
pub const COPY_SOURCE_HZ: f64 = BURST_HZ + 20_000_000.0;
pub const BURST_S: f64 = 0.18;
pub const PERIOD_S: f64 = 1.44;
/// RMS levels at the reference gain (full scale): about +30 dB over the
/// floor in the scan's spectrum (`scan_dmr_tests`). The copy's source is
/// so strong that its copy reaches the same level through the filter.
pub const LEVEL: f64 = 0.02;
pub const COPY_SOURCE_LEVEL: f64 = 3.0;
/// Handset: one 30 ms slot of every 60 ms carries a 27.5 ms burst.
const HANDSET_LOOP_S: f64 = 0.36;
const P: f64 = 0.25;

fn scene() -> u8 {
    SCENE.load(Ordering::Relaxed)
}

pub fn enabled() -> bool {
    scene() != OFF
}

struct Station {
    /// Baseband at 0 Hz, i8 at power `P`, for the current rate.
    wave: Vec<i8>,
    rate: f64,
    bursting: bool,
    freq_hz: f64,
    level: f64,
    cc: u8,
    /// For the current tuning: offset (Hz) and amplitude factor.
    here: Option<(f64, f64)>,
}

#[derive(Default)]
pub struct SimDmr {
    stations: Vec<Station>,
    fs: f64,
    /// Stream time, seconds, and the oscillator phase per station.
    t: f64,
    phase: Vec<f64>,
}

impl SimDmr {
    /// Prepares the stations for a tuning (`fs`, hardware `centre`,
    /// baseband filter as set).
    pub fn render(&mut self, fs: f64, centre: f64, bb_filter: u32, rate: u32) {
        if self.stations.is_empty() {
            let st = |freq_hz, level, bursting, cc| Station { wave: Vec::new(), rate: 0.0, bursting, freq_hz, level, cc, here: None };
            self.stations = match scene() {
                REAL => vec![st(BURST_HZ, LEVEL, true, 5), st(HANDSET_HZ, LEVEL, false, 7)],
                COPY => vec![st(COPY_SOURCE_HZ, COPY_SOURCE_LEVEL, true, 5)],
                _ => Vec::new(),
            };
        }
        self.fs = fs;
        let width = filter_width(bb_filter, rate);
        for s in &mut self.stations {
            s.here = received_offset(s.freq_hz - centre, fs, width).filter(|(off, _)| off.abs() < 0.48 * fs);
            if s.here.is_some() && s.rate != fs {
                let (frames, secs) = if s.bursting { (Fsk4Frames::DmrBs { cc: s.cc }, BURST_S) } else { (Fsk4Frames::DmrMs { cc: s.cc }, HANDSET_LOOP_S) };
                s.wave = generate_fsk4(&Fsk4Spec::new(fs, 0.0, P, frames, 0xD3 + s.cc as u64), (secs * fs).round() as usize);
                s.rate = fs;
            }
        }
    }

    /// Adds the stations to the next block `out` (converted i8); `g` is the
    /// simulator's gain from loop units to counts, `scale` the loop scale.
    pub fn add(&mut self, out: &mut [i8], g: f32, scale: f32) {
        let fs = self.fs;
        let n = out.len() / 2;
        let t = self.t;
        self.t += n as f64 / fs;
        self.phase.resize(self.stations.len(), 0.0);
        for (s, phase) in self.stations.iter().zip(self.phase.iter_mut()) {
            let w = TAU * s.here.map_or(0.0, |h| h.0) / fs;
            let ph0 = *phase;
            *phase = (ph0 + w * n as f64).rem_euclid(TAU);
            let Some((off, att)) = s.here else { continue };
            if s.wave.is_empty() {
                continue;
            }
            let len = s.wave.len() / 2;
            // Sample index into the wave of the block's first sample.
            let k0 = if s.bursting {
                let ph = t.rem_euclid(PERIOD_S);
                if ph >= BURST_S + n as f64 / fs {
                    continue;
                }
                (ph * fs).round() as usize
            } else {
                ((t * fs).round() as u64 % len as u64) as usize
            };
            let amp = (s.level / P.sqrt() * att) as f32 * scale * g;
            let w = TAU * off / fs;
            let (mut si, mut co) = ph0.sin_cos();
            let (ws, wc) = w.sin_cos();
            for i in 0..n {
                let k = if s.bursting {
                    let k = k0 + i;
                    if k >= len {
                        break;
                    }
                    k
                } else {
                    (k0 + i) % len
                };
                let (a, b) = (s.wave[2 * k] as f32, s.wave[2 * k + 1] as f32);
                let (c, d) = (co as f32, si as f32);
                let re = a * c - b * d;
                let im = a * d + b * c;
                out[2 * i] = (out[2 * i] as f32 + amp * re).round().clamp(-128.0, 127.0) as i8;
                out[2 * i + 1] = (out[2 * i + 1] as f32 + amp * im).round().clamp(-128.0, 127.0) as i8;
                let nc = co * wc - si * ws;
                si = si * wc + co * ws;
                co = nc;
            }
        }
    }
}
