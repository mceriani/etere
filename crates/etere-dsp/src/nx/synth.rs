//! Synthetic NXDN transmissions for the tests and `--nx-test --synth`:
//! frames built with [`super::nxdn::encode`] and a 4FSK modulator
//! (root-raised-cosine shaped frequency, roll-off 0.2) with carrier offset
//! and white noise at a stated S/N in 6.25 kHz.
//!
//! Voice payload: the EHR test patterns of NXDN TS 1-A clause 7.2.1 (a
//! 1031 Hz tone and silence), so the vocoder path is exercised with frames
//! the specification itself defines.

use super::nxdn::{encode, Lich};
use super::{FRAME_SYMBOLS, SYMBOL_RATE};
use crate::fsk4;
use num_complex::Complex32;
use std::f64::consts::PI;

/// EHR tone test pattern (1031 Hz), 49 bits (TS 1-A 7.2.1.1).
pub const TONE_49: u64 = 0xF_EE21_2121_2100 >> 3;
/// EHR silence test pattern, 49 bits (TS 1-A 7.2.1.2).
pub const SILENCE_49: u64 = 0xF_801A_99F8_CE08 >> 3;

/// Small deterministic generator (xorshift64*).
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0.max(1);
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Two independent standard normal values.
    pub fn gauss(&mut self) -> (f64, f64) {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        let r = (-2.0 * u.ln()).sqrt();
        (r * (2.0 * PI * v).cos(), r * (2.0 * PI * v).sin())
    }
}

/// LICH of a conventional repeater (RDCH, outbound): non-superframe SACCH
/// with two FACCH1 (header, release, idle).
pub const LICH_FACCH: Lich = Lich { raw: 0b100_0001 };
/// RDCH outbound, superframe SACCH, four VCH.
pub const LICH_VOICE: Lich = Lich { raw: 0b101_0111 };

/// A voice call to synthesise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallSpec {
    pub ran: u8,
    /// Call type bits (1 = conference/group, 4 = individual).
    pub call_type: u8,
    pub source: u16,
    pub destination: u16,
    /// Cipher type bits (0 = in clear).
    pub cipher: u8,
    pub key_id: u8,
    /// Frames with VCALL in both FACCH1 before the voice.
    pub header_frames: usize,
    /// Voice superframes (4 frames, 16 VCH each).
    pub superframes: usize,
    /// 49-bit voice frame repeated in every VCH.
    pub voice: u64,
}

impl Default for CallSpec {
    fn default() -> Self {
        CallSpec { ran: 7, call_type: 1, source: 1001, destination: 55, cipher: 0, key_id: 0, header_frames: 2, superframes: 10, voice: TONE_49 }
    }
}

fn octets10(m: &[u8]) -> [u8; 10] {
    let mut o = [0u8; 10];
    o[..m.len().min(10)].copy_from_slice(&m[..m.len().min(10)]);
    o
}

/// The 18 bits of a single (non-superframe) SACCH: the first 18 bits of a
/// message.
fn first18(m: &[u8]) -> u32 {
    ((m[0] as u32) << 10 | (m[1] as u32) << 2 | (m[2] as u32) >> 6) & 0x3FFFF
}

/// Payload of a frame with a single SACCH and two FACCH1.
fn facch_payload(ran: u8, sacch_msg: &[u8], facch: &[u8]) -> Vec<u8> {
    let mut p = encode::sacch(0, ran, first18(sacch_msg));
    let f = encode::facch1(&octets10(facch));
    p.extend_from_slice(&f);
    p.extend_from_slice(&f);
    p
}

/// TX_REL octets.
pub fn tx_rel(call_type: u8, source: u16, destination: u16) -> [u8; 10] {
    let s = source.to_be_bytes();
    let d = destination.to_be_bytes();
    [0x08, 0, (call_type & 7) << 5, s[0], s[1], d[0], d[1], 0, 0, 0]
}

/// IDLE octets.
pub const IDLE: [u8; 10] = [0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Symbol levels of a complete call: header frames, voice superframes and
/// one release frame.
pub fn call_frames(c: &CallSpec) -> Vec<Vec<i8>> {
    let vcall = encode::vcall(c.call_type, c.source, c.destination, c.cipher, c.key_id);
    let mut frames = Vec::new();
    for _ in 0..c.header_frames {
        frames.push(encode::frame(LICH_FACCH, &facch_payload(c.ran, &vcall, &vcall)));
    }
    let vch = encode::vch(c.voice);
    for _ in 0..c.superframes {
        for k in 0..4 {
            let mut p = encode::sacch(3 - k as u8, c.ran, encode::sacch_part(&vcall, k));
            for _ in 0..4 {
                p.extend_from_slice(&vch);
            }
            frames.push(encode::frame(LICH_VOICE, &p));
        }
    }
    let rel = tx_rel(c.call_type, c.source, c.destination);
    frames.push(encode::frame(LICH_FACCH, &facch_payload(c.ran, &rel, &rel)));
    frames
}

/// A repeater's idle transmission as heard here: `n - 1` frames of IDLE
/// (SACCH and both FACCH1) and a last frame with TX_REL (call type
/// "unspecified", IDs 0).
pub fn idle_frames(ran: u8, n: usize) -> Vec<Vec<i8>> {
    let mut frames = Vec::new();
    for _ in 1..n {
        frames.push(encode::frame(LICH_FACCH, &facch_payload(ran, &IDLE, &IDLE)));
    }
    let rel = tx_rel(2, 0, 0);
    frames.push(encode::frame(LICH_FACCH, &facch_payload(ran, &IDLE, &rel)));
    frames
}

/// Modulator settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModSpec {
    pub rate: f64,
    /// Outer (+-3) deviation, Hz.
    pub deviation_hz: f64,
    pub offset_hz: f64,
    /// S/N in 6.25 kHz; `None`: no noise.
    pub snr_db: Option<f64>,
    /// Silence (noise only) before and after the transmission, seconds.
    pub lead_s: f64,
    pub tail_s: f64,
    /// Carrier amplitude.
    pub amplitude: f64,
    pub seed: u64,
}

impl ModSpec {
    pub fn new(rate: f64) -> Self {
        ModSpec { rate, deviation_hz: crate::nx::OUTER_DEVIATION_HZ, offset_hz: 0.0, snr_db: None, lead_s: 0.2, tail_s: 0.3, amplitude: 1.0, seed: 1 }
    }
}

/// Noise standard deviation (per real component) for S/N `snr_db` in
/// 6.25 kHz with carrier amplitude `amplitude` at `rate`.
pub fn noise_sigma(rate: f64, amplitude: f64, snr_db: f64) -> f64 {
    let total = amplitude * amplitude * rate / 6_250.0 * 10f64.powf(-snr_db / 10.0);
    (total / 2.0).sqrt()
}

/// Complex baseband of the symbol levels (one transmission).
pub fn modulate(levels: &[i8], m: &ModSpec) -> Vec<Complex32> {
    let sps = m.rate / SYMBOL_RATE;
    let half = (4.0 * sps).ceil() as i64;
    // Pulse sampled at the output rate; one symbol apart the pulses of a
    // constant level add up to that level (unit area in symbol units).
    let pulse: Vec<f64> = (-half..=half).map(|k| fsk4::rrc(k as f64 / sps, fsk4::ROLLOFF)).collect();
    let norm = sps / pulse.iter().sum::<f64>();
    let lead = (m.lead_s * m.rate) as usize;
    let body = (levels.len() as f64 * sps).ceil() as usize + 2 * half as usize;
    let tail = (m.tail_s * m.rate) as usize;
    let n = lead + body + tail;
    let mut out = Vec::with_capacity(n);
    let mut rng = Rng(m.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let sigma = m.snr_db.map(|s| noise_sigma(m.rate, m.amplitude, s)).unwrap_or(0.0);
    let mut phase = 0f64;
    let a = m.deviation_hz / 3.0;
    for i in 0..n {
        let mut s = Complex32::new(0.0, 0.0);
        if i >= lead && i < lead + body {
            // Time in samples from the first symbol's centre.
            let t = (i - lead) as f64 - half as f64;
            let k0 = ((t - half as f64) / sps).ceil().max(0.0) as usize;
            let k1 = (((t + half as f64) / sps).floor() as i64).min(levels.len() as i64 - 1);
            let mut f = 0.0;
            if k1 >= 0 {
                for (k, &l) in levels.iter().enumerate().take(k1 as usize + 1).skip(k0) {
                    let d = (t - k as f64 * sps).round() as i64 + half;
                    if (0..pulse.len() as i64).contains(&d) {
                        f += l as f64 * pulse[d as usize];
                    }
                }
            }
            let freq = f * norm * a + m.offset_hz;
            phase += 2.0 * PI * freq / m.rate;
            if phase > PI {
                phase -= 2.0 * PI;
            } else if phase < -PI {
                phase += 2.0 * PI;
            }
            s = Complex32::new((m.amplitude * phase.cos()) as f32, (m.amplitude * phase.sin()) as f32);
        }
        if sigma > 0.0 {
            let (g1, g2) = rng.gauss();
            s += Complex32::new((sigma * g1) as f32, (sigma * g2) as f32);
        }
        out.push(s);
    }
    out
}

/// Concatenated levels of frames.
pub fn levels(frames: &[Vec<i8>]) -> Vec<i8> {
    let mut v = Vec::with_capacity(frames.len() * FRAME_SYMBOLS);
    for f in frames {
        v.extend_from_slice(f);
    }
    v
}

/// HackRF-format i8 IQ of a complex signal, `scale` counts per unit.
pub fn to_i8(x: &[Complex32], scale: f32) -> Vec<i8> {
    let q = |v: f32| (v * scale).round().clamp(-127.0, 127.0) as i8;
    let mut o = Vec::with_capacity(2 * x.len());
    for c in x {
        o.push(q(c.re));
        o.push(q(c.im));
    }
    o
}
