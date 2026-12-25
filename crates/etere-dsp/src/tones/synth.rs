//! Synthetic FM transmissions carrying selective tones, for the tests and
//! `--tone-test --synth`: the modulating signal (Hz of deviation) is the sum
//! of the requested parts; the carrier is frequency-modulated at the channel
//! rate with an offset, and white noise is added at a stated S/N in 12.5 kHz.
//! Selective-call numbers and DTMF strings are whatever the caller asks for
//! (the tests use made-up ones).

use super::dcs::{word, BIT_RATE, WORD_BITS};
use super::tables::SelcallStandard;
use crate::nx::synth::Rng;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Corner of the 750 us pre-emphasis, Hz.
const PREEMPH_CORNER_HZ: f64 = 212.2;

/// One component of the modulating signal. Times are seconds from the
/// start of the carrier.
#[derive(Clone, Debug)]
pub enum Part {
    /// CTCSS tone for the whole carrier; `reverse_s` > 0 adds a reverse
    /// burst (180 degree phase step) that long before the end.
    Ctcss { hz: f64, dev: f64, reverse_s: f64 },
    /// DCS word repeated for the whole carrier; `turn_off_s` > 0 replaces
    /// the last part with the 134.4 Hz turn-off tone.
    Dcs { code: u16, inverted: bool, dev: f64, turn_off_s: f64 },
    /// Speech-like audio (300-2700 Hz) with this peak deviation.
    Speech { peak_dev: f64 },
    /// DTMF keys; each tone `dev` Hz before a 750 us pre-emphasis
    /// (normalised at 1 kHz), as a transmitter would send them.
    Dtmf { keys: String, start_s: f64, on_s: f64, off_s: f64, dev: f64 },
    /// Sequential call: symbols 0-9, A-F (raw, E = repeat tone).
    Selcall { standard: SelcallStandard, symbols: String, start_s: f64, period_s: f64, dev: f64 },
    /// Plain tone.
    Tone { hz: f64, start_s: f64, dur_s: f64, dev: f64 },
    /// Lines at k * base Hz with random phases.
    Comb { base: f64, ks: Vec<u32>, dev: f64 },
}

/// A transmission: noise for `lead_s`, carrier for `carrier_s`, noise for
/// `tail_s`.
#[derive(Clone, Debug)]
pub struct Tx {
    pub rate: f64,
    pub offset_hz: f64,
    /// S/N in 12.5 kHz; `None` = no noise.
    pub snr_db: Option<f64>,
    pub lead_s: f64,
    pub carrier_s: f64,
    pub tail_s: f64,
    pub seed: u64,
}

impl Tx {
    pub fn new(rate: f64, carrier_s: f64) -> Self {
        Tx { rate, offset_hz: 0.0, snr_db: None, lead_s: 0.3, carrier_s, tail_s: 0.5, seed: 1 }
    }

    /// Carrier start, seconds from the start of the output.
    pub fn key_up_s(&self) -> f64 {
        self.lead_s
    }
}

fn preemph_gain(f: f64) -> f64 {
    let g = |f: f64| (1.0 + (f / PREEMPH_CORNER_HZ).powi(2)).sqrt();
    g(f) / g(1000.0)
}

fn gate(t: f64, start: f64, dur: f64) -> bool {
    t >= start && t < start + dur
}

/// Modulating signal (Hz) of the carrier part, `n` samples at `rate`.
pub fn modulation(parts: &[Part], rate: f64, n: usize, seed: u64) -> Vec<f64> {
    let mut m = vec![0.0f64; n];
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let dur = n as f64 / rate;
    for p in parts {
        match p {
            Part::Ctcss { hz, dev, reverse_s } => {
                let ph0 = 2.0 * PI * rng.uniform();
                for (i, v) in m.iter_mut().enumerate() {
                    let t = i as f64 / rate;
                    let flip = if *reverse_s > 0.0 && t >= dur - reverse_s { PI } else { 0.0 };
                    *v += dev * (2.0 * PI * hz * t + ph0 + flip).sin();
                }
            }
            Part::Dcs { code, inverted, dev, turn_off_s } => {
                let w = word(*code);
                let w = if *inverted { !w } else { w };
                let t0 = rng.uniform() / BIT_RATE * WORD_BITS as f64;
                // NRZ through a one-pole low-pass at 300 Hz (radios filter
                // the code before the modulator).
                let a = 1.0 - (-2.0 * PI * 300.0 / rate).exp();
                let mut y = 0.0;
                for (i, v) in m.iter_mut().enumerate() {
                    let t = i as f64 / rate;
                    let x = if *turn_off_s > 0.0 && t >= dur - turn_off_s {
                        (2.0 * PI * 134.4 * t).sin()
                    } else {
                        let b = (((t + t0) * BIT_RATE) as u64 % WORD_BITS as u64) as u32;
                        if (w >> b) & 1 == 1 {
                            1.0
                        } else {
                            -1.0
                        }
                    };
                    y += a * (x - y);
                    *v += dev * y;
                }
            }
            Part::Speech { peak_dev } => {
                let s = crate::synth::speech(rate, n, rng.next_u64());
                for (v, x) in m.iter_mut().zip(s) {
                    *v += peak_dev * x as f64;
                }
            }
            Part::Dtmf { keys, start_s, on_s, off_s, dev } => {
                for (k, c) in keys.chars().enumerate() {
                    let Some((r, col)) = dtmf_pos(c) else {
                        continue;
                    };
                    let (fl, fh) = (super::tables::DTMF_ROWS[r] as f64, super::tables::DTMF_COLS[col] as f64);
                    let s = start_s + k as f64 * (on_s + off_s);
                    let (pl, phh) = (2.0 * PI * rng.uniform(), 2.0 * PI * rng.uniform());
                    add_tone(&mut m, rate, fl, s, *on_s, dev * preemph_gain(fl), pl);
                    add_tone(&mut m, rate, fh, s, *on_s, dev * preemph_gain(fh), phh);
                }
            }
            Part::Selcall { standard, symbols, start_s, period_s, dev } => {
                // Phase-continuous tones without gaps, as encoders send them.
                let mut ph = 2.0 * PI * rng.uniform();
                let syms: Vec<usize> = symbols.chars().filter_map(|c| super::tables::SELCALL_SYMBOLS.iter().position(|&s| s == c)).collect();
                let end = start_s + syms.len() as f64 * period_s;
                for (i, v) in m.iter_mut().enumerate() {
                    let t = i as f64 / rate;
                    if t < *start_s || t >= end {
                        continue;
                    }
                    let k = ((t - start_s) / period_s) as usize;
                    let f = standard.tones()[syms[k.min(syms.len() - 1)]] as f64;
                    ph += 2.0 * PI * f / rate;
                    *v += dev * ph.sin();
                }
            }
            Part::Tone { hz, start_s, dur_s, dev } => {
                let ph = 2.0 * PI * rng.uniform();
                add_tone(&mut m, rate, *hz, *start_s, *dur_s, *dev, ph);
            }
            Part::Comb { base, ks, dev } => {
                for &k in ks {
                    let ph = 2.0 * PI * rng.uniform();
                    add_tone(&mut m, rate, base * k as f64, 0.0, dur, *dev, ph);
                }
            }
        }
    }
    m
}

fn add_tone(m: &mut [f64], rate: f64, hz: f64, start: f64, dur: f64, dev: f64, ph: f64) {
    for (i, v) in m.iter_mut().enumerate() {
        let t = i as f64 / rate;
        if gate(t, start, dur) {
            *v += dev * (2.0 * PI * hz * (t - start) + ph).sin();
        }
    }
}

fn dtmf_pos(c: char) -> Option<(usize, usize)> {
    for (r, row) in super::tables::DTMF_KEYS.iter().enumerate() {
        if let Some(col) = row.iter().position(|&k| k == c) {
            return Some((r, col));
        }
    }
    None
}

/// Complex channel samples of the transmission.
pub fn transmit(tx: &Tx, parts: &[Part]) -> Vec<Complex32> {
    let r = tx.rate;
    let (nl, nc, nt) = ((tx.lead_s * r) as usize, (tx.carrier_s * r) as usize, (tx.tail_s * r) as usize);
    let m = modulation(parts, r, nc, tx.seed);
    let mut rng = Rng(tx.seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
    let sigma = tx.snr_db.map(|s| (r / 12_500.0 * 10f64.powf(-s / 10.0) / 2.0).sqrt()).unwrap_or(0.0);
    let mut out = Vec::with_capacity(nl + nc + nt);
    let mut ph = 2.0 * PI * rng.uniform();
    for i in 0..nl + nc + nt {
        let mut z = if i >= nl && i < nl + nc {
            ph += 2.0 * PI * (tx.offset_hz + m[i - nl]) / r;
            if ph > PI {
                ph -= 2.0 * PI * (ph / (2.0 * PI)).round();
            }
            Complex32::new(ph.cos() as f32, ph.sin() as f32)
        } else {
            Complex32::new(0.0, 0.0)
        };
        if sigma > 0.0 {
            let (a, b) = rng.gauss();
            z += Complex32::new((sigma * a) as f32, (sigma * b) as f32);
        }
        out.push(z);
    }
    out
}
