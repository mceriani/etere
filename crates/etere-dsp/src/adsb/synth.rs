//! Mode S test signal: frames as 1090 MHz pulses in complex baseband at any
//! rate, offset, amplitude and noise, plus the detection measurement used by
//! the tests and by `etere --adsb-test --synth`.
//!
//! Pulses are trapezoids (0.05 µs rise and fall, 0.5 µs at half amplitude);
//! each output sample is the average of the signal over one sample period
//! centred on it (computed on 16 sub-samples), as an integrate-and-dump
//! anti-alias filter would give.

use super::frame::{crc24, RawFrame};
use super::demod::{FrontEnd, Gate};
use super::{AdsbConfig, AdsbDecoder, AdsbFrame, AdsbStats};
use std::f64::consts::PI;

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn gauss(&mut self) -> (f64, f64) {
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let (s, c) = (2.0 * PI * self.uniform()).sin_cos();
        (r * c, r * s)
    }
}

/// A random DF17 frame with a valid parity.
pub fn random_df17(rng: &mut Rng) -> RawFrame {
    let mut b = [0u8; 14];
    b[0] = (17 << 3) | 5;
    for v in b.iter_mut().take(11).skip(1) {
        *v = rng.next_u64() as u8;
    }
    let p = crc24(&b[..11]);
    b[11] = (p >> 16) as u8;
    b[12] = (p >> 8) as u8;
    b[13] = p as u8;
    RawFrame::new(&b).expect("14 bytes")
}

/// A frame placed in the signal.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub frame: RawFrame,
    /// Start of the preamble (s).
    pub start: f64,
    /// Peak amplitude (full scale = 1).
    pub amplitude: f64,
    /// Carrier offset from the centre (Hz).
    pub offset_hz: f64,
    pub phase: f64,
}

/// Envelope (0..1) of a frame at time `t` µs from the preamble start.
fn envelope(f: &RawFrame, t: f64) -> f64 {
    const EDGE: f64 = 0.05;
    let pulse = |start: f64| -> f64 {
        // 0.5 µs at half amplitude, linear edges of EDGE µs.
        let a = start - EDGE / 2.0;
        let b = start + 0.5 + EDGE / 2.0;
        if t <= a || t >= b {
            0.0
        } else if t < a + EDGE {
            (t - a) / EDGE
        } else if t > b - EDGE {
            (b - t) / EDGE
        } else {
            1.0
        }
    };
    if t < -0.1 {
        return 0.0;
    }
    if t < 8.0 {
        return [0.0, 1.0, 3.5, 4.5].iter().map(|&s| pulse(s)).sum();
    }
    let k = ((t - 8.0) / 1.0).floor();
    let nbits = f.bits() as f64;
    let mut v = 0.0;
    for i in [k - 1.0, k, k + 1.0] {
        if i < 0.0 || i >= nbits {
            continue;
        }
        let bit = (f.bytes[i as usize / 8] >> (7 - i as usize % 8)) & 1;
        let s = 8.0 + i + if bit == 1 { 0.0 } else { 0.5 };
        v += pulse(s);
    }
    v
}

/// Complex noise rms (full scale) that gives `snr_db` = peak pulse power
/// over noise power in 2 MHz, for a pulse amplitude `amplitude` at `rate`.
pub fn noise_for_snr(amplitude: f64, rate: f64, snr_db: f64) -> f64 {
    let n2m = amplitude * amplitude / 10f64.powf(snr_db / 10.0);
    (n2m * rate / 2.0e6).sqrt()
}

/// A train of pulses (Mode A/C replies) placed in the signal.
#[derive(Clone, Debug)]
pub struct Pulses {
    /// Time of the first pulse (s).
    pub start: f64,
    /// Pulse starts (µs from `start`) and amplitudes (full scale = 1).
    pub pulses: Vec<(f64, f64)>,
    /// Pulse width at half amplitude (µs).
    pub width_us: f64,
    pub offset_hz: f64,
    pub phase: f64,
}

/// The pulses of a Mode A/C reply with code `code` (0oABCD), the ident
/// pulse when `spi`, all of amplitude `amplitude`.
pub fn ac_reply(start: f64, code: u16, spi: bool, amplitude: f64, offset_hz: f64, phase: f64) -> Pulses {
    let digit = |shift: u16| (code >> shift) & 7;
    let (a, b, c, d) = (digit(9), digit(6), digit(3), digit(0));
    // C1 A1 C2 A2 C4 A4 X B1 D1 B2 D2 B4 D4.
    let bits = [c & 1, a & 1, c & 2, a & 2, c & 4, a & 4, 0, b & 1, d & 1, b & 2, d & 2, b & 4, d & 4];
    let mut pulses = vec![(0.0, amplitude)];
    for (k, &v) in bits.iter().enumerate() {
        if v != 0 {
            pulses.push(((k + 1) as f64 * 1.45, amplitude));
        }
    }
    pulses.push((20.3, amplitude));
    if spi {
        pulses.push((24.65, amplitude));
    }
    Pulses { start, pulses, width_us: 0.45, offset_hz, phase }
}

fn pulse_env(t: f64, start: f64, width: f64) -> f64 {
    const EDGE: f64 = 0.05;
    let a = start - EDGE / 2.0;
    let b = start + width + EDGE / 2.0;
    if t <= a || t >= b {
        0.0
    } else if t < a + EDGE {
        (t - a) / EDGE
    } else if t > b - EDGE {
        (b - t) / EDGE
    } else {
        1.0
    }
}

/// Interleaved i8 IQ of `n` samples at `rate` with the frames and complex
/// Gaussian noise of total rms `noise_rms` (full scale = 1).
pub fn generate(rate: f64, n: usize, frames: &[Placed], noise_rms: f64, seed: u64) -> Vec<i8> {
    generate_with_pulses(rate, n, frames, &[], noise_rms, seed)
}

/// As [`generate`], with pulse trains (Mode A/C replies) added.
pub fn generate_with_pulses(rate: f64, n: usize, frames: &[Placed], trains: &[Pulses], noise_rms: f64, seed: u64) -> Vec<i8> {
    let mut x = vec![(0.0f64, 0.0f64); n];
    for p in trains {
        let first = p.pulses.iter().map(|q| q.0).fold(0.0, f64::min) - 0.2;
        let last = p.pulses.iter().map(|q| q.0).fold(0.0, f64::max) + p.width_us + 0.2;
        let s0 = ((p.start + first * 1e-6) * rate).floor().max(0.0) as usize;
        let s1 = (((p.start + last * 1e-6) * rate).ceil() as usize + 1).min(n);
        let w = 2.0 * PI * p.offset_hz;
        const SUB: usize = 16;
        for (k, v) in x.iter_mut().enumerate().take(s1).skip(s0) {
            let tc = k as f64 / rate;
            let mut e = 0.0;
            for j in 0..SUB {
                let ts = (tc + ((j as f64 + 0.5) / SUB as f64 - 0.5) / rate - p.start) * 1e6;
                e += p.pulses.iter().map(|&(s, amp)| amp * pulse_env(ts, s, p.width_us)).sum::<f64>();
            }
            e /= SUB as f64;
            let (s, c) = (w * tc + p.phase).sin_cos();
            v.0 += e * c;
            v.1 += e * s;
        }
    }
    const SUB: usize = 16;
    for p in frames {
        let dur = 8.0 + p.frame.bits() as f64 + 0.2;
        let s0 = ((p.start - 0.2e-6) * rate).floor().max(0.0) as usize;
        let s1 = (((p.start + dur * 1e-6) * rate).ceil() as usize + 1).min(n);
        let w = 2.0 * PI * p.offset_hz;
        for (k, v) in x.iter_mut().enumerate().take(s1).skip(s0) {
            let tc = k as f64 / rate;
            let mut e = 0.0;
            for j in 0..SUB {
                let ts = tc + ((j as f64 + 0.5) / SUB as f64 - 0.5) / rate;
                e += envelope(&p.frame, (ts - p.start) * 1e6);
            }
            e *= p.amplitude / SUB as f64;
            let (s, c) = (w * tc + p.phase).sin_cos();
            v.0 += e * c;
            v.1 += e * s;
        }
    }
    let mut rng = Rng(seed.max(1));
    let sd = noise_rms / 2f64.sqrt();
    let q = |v: f64| (v * 128.0).round().clamp(-128.0, 127.0) as i8;
    let mut out = Vec::with_capacity(2 * n);
    for (i, qv) in x {
        let (a, b) = rng.gauss();
        out.push(q(i + a * sd));
        out.push(q(qv + b * sd));
    }
    out
}

/// Result of [`measure`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Detection {
    pub sent: usize,
    /// Sent frames found with a valid parity at the right time.
    pub decoded: usize,
    /// Of those, identical to what was sent.
    pub exact: usize,
    /// Accepted frames that match no sent frame.
    pub spurious: usize,
    /// Preambles tried and 112-bit attempts that failed the parity.
    pub preambles: u64,
    pub long_failed: u64,
}

/// Sends `count` random DF17 frames at random times (non-overlapping) at
/// `rate`, with the carrier `offset_hz` away from where the decoder is told
/// it is, at `snr_db` (peak pulse power over noise in 2 MHz), and counts
/// what the decoder accepts.
pub fn measure(rate: f64, offset_hz: f64, snr_db: f64, count: usize, seed: u64) -> Detection {
    measure_gate(rate, offset_hz, snr_db, count, seed, Gate::default())
}

/// [`measure`] with given gate thresholds.
pub fn measure_gate(rate: f64, offset_hz: f64, snr_db: f64, count: usize, seed: u64, gate: Gate) -> Detection {
    measure_with(rate, offset_hz, snr_db, count, seed, gate, FrontEnd::Fir)
}

/// [`measure`] with given gate thresholds and front end.
pub fn measure_with(rate: f64, offset_hz: f64, snr_db: f64, count: usize, seed: u64, gate: Gate, front: FrontEnd) -> Detection {
    let mut rng = Rng(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15);
    let amp = 0.3;
    let noise = noise_for_snr(amp, rate, snr_db);
    let mut frames = Vec::with_capacity(count);
    let mut t = 300e-6;
    for _ in 0..count {
        frames.push(Placed { frame: random_df17(&mut rng), start: t, amplitude: amp, offset_hz, phase: 2.0 * PI * rng.uniform() });
        t += 130e-6 + 300e-6 * rng.uniform();
    }
    let n = ((t + 300e-6) * rate) as usize;
    let iq = generate(rate, n, &frames, noise, seed);
    let (got, st) = run_front(rate, &iq, gate, front);
    Detection { preambles: st.demod.preambles, long_failed: st.demod.long_failed, ..score(&frames, &got) }
}

/// Pairs of overlapping frames, the second 6 dB weaker, at random relative
/// delays of 2-100 µs in either order; counts how often the stronger is decoded.
pub fn measure_overlap(rate: f64, strong_snr_db: f64, pairs: usize, seed: u64) -> Detection {
    measure_overlap_gate(rate, strong_snr_db, pairs, seed, Gate::default(), 0)
}

/// [`measure_overlap`] with given gates; `order`: 0 both, 1 only the
/// stronger first, 2 only the stronger second.
pub fn measure_overlap_gate(rate: f64, strong_snr_db: f64, pairs: usize, seed: u64, gate: Gate, order: u8) -> Detection {
    let mut rng = Rng(seed.max(1) ^ 0x5151_7A7A);
    let amp = 0.3;
    let weak = amp / 2.0;
    let noise = noise_for_snr(amp, rate, strong_snr_db);
    let mut frames = Vec::new();
    let mut strong = Vec::new();
    let mut t = 300e-6;
    for _ in 0..pairs {
        let sign = match order {
            1 => -1.0,
            2 => 1.0,
            _ if rng.uniform() < 0.5 => -1.0,
            _ => 1.0,
        };
        let d = (2e-6 + 98e-6 * rng.uniform()) * sign;
        let s = Placed { frame: random_df17(&mut rng), start: t + d.max(0.0), amplitude: amp, offset_hz: -30e3, phase: 2.0 * PI * rng.uniform() };
        let w = Placed { frame: random_df17(&mut rng), start: t + (-d).max(0.0), amplitude: weak, offset_hz: 50e3, phase: 2.0 * PI * rng.uniform() };
        frames.push(s);
        frames.push(w);
        strong.push(s);
        t += 250e-6 + 300e-6 * rng.uniform();
    }
    let n = ((t + 300e-6) * rate) as usize;
    let iq = generate(rate, n, &frames, noise, seed);
    let (got, st) = run_stats(rate, &iq, gate);
    let mut d = Detection { preambles: st.demod.preambles, long_failed: st.demod.long_failed, ..score(&strong, &got) };
    // Frames of the weaker set are not spurious.
    d.spurious = got.iter().filter(|g| !frames.iter().any(|p| (g.time - p.start).abs() < 1.5e-6)).count();
    d
}

/// Decodes `iq` in blocks of 2^17 samples, as the board delivers them.
pub fn run(rate: f64, iq: &[i8]) -> Vec<AdsbFrame> {
    run_stats(rate, iq, Gate::default()).0
}

/// [`run`] with the decoder counters.
pub fn run_stats(rate: f64, iq: &[i8], gate: Gate) -> (Vec<AdsbFrame>, super::AdsbStats) {
    run_front(rate, iq, gate, FrontEnd::Fir)
}

/// [`run_stats`] with a given front end.
pub fn run_front(rate: f64, iq: &[i8], gate: Gate, front: FrontEnd) -> (Vec<AdsbFrame>, super::AdsbStats) {
    let mut dec = AdsbDecoder::new(AdsbConfig { front_end: front, ..AdsbConfig::new(rate, 0.0) });
    *dec.gate_mut() = gate;
    let mut out = Vec::new();
    for b in iq.chunks(1 << 18) {
        dec.process_iq(b, &mut out);
    }
    dec.flush(&mut out);
    (out, dec.stats())
}

fn score(sent: &[Placed], got: &[AdsbFrame]) -> Detection {
    let mut d = Detection { sent: sent.len(), ..Default::default() };
    for p in sent {
        if let Some(g) = got.iter().find(|g| (g.time - p.start).abs() < 1.5e-6) {
            d.decoded += 1;
            if g.frame == p.frame {
                d.exact += 1;
            }
        }
    }
    d.spurious = got.iter().filter(|g| !sent.iter().any(|p| (g.time - p.start).abs() < 1.5e-6)).count();
    d
}

/// Gaussian noise only (10 counts rms per component), `seconds` at `rate`:
/// the decoder counters and the frames it accepted (all false).
pub fn noise_only(rate: f64, seconds: f64, gate: Gate, fix_single_bit: bool, seed: u64) -> (AdsbStats, Vec<AdsbFrame>) {
    let mut dec = AdsbDecoder::new(AdsbConfig { fix_single_bit, ..AdsbConfig::new(rate, 0.0) });
    *dec.gate_mut() = gate;
    let mut rng = Rng(seed.max(1));
    let block = 1usize << 17;
    let mut iq = vec![0i8; 2 * block];
    let mut out = Vec::new();
    let total = (seconds * rate) as usize;
    let mut done = 0;
    while done < total {
        for v in iq.as_chunks_mut::<2>().0 {
            let (a, b) = rng.gauss();
            v[0] = (a * 10.0).round().clamp(-128.0, 127.0) as i8;
            v[1] = (b * 10.0).round().clamp(-128.0, 127.0) as i8;
        }
        dec.process_iq(&iq, &mut out);
        done += block;
    }
    dec.flush(&mut out);
    (dec.stats(), out)
}
