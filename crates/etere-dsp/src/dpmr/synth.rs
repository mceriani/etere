//! Synthetic dPMR for the tests and `--dpmr-test --make-iq`: transmissions
//! built with the encoders of [`super`] (header, superframes, end frame) and
//! the 4FSK modulator of [`crate::ysf::synth::C4fm`] at 2400 symbols/s.
//! Only invented identifiers.

use super::*;
use crate::nx::synth::Rng;
use crate::ysf::synth::C4fm;
use num_complex::Complex32;

/// One transmission.
#[derive(Clone, Debug)]
pub struct TxSpec {
    /// Header information; its mode and format go into every CCH.
    pub hi: Hi,
    /// Channel code index (0..63).
    pub channel: usize,
    pub superframes: usize,
    /// Late entry: no header, the payload frames from this index on.
    pub late_from: Option<usize>,
    /// Slow-data text (mode 001), repeated.
    pub slow_text: Vec<u8>,
    pub end: Option<EndInfo>,
    pub preamble_bits: usize,
}

impl TxSpec {
    pub fn voice(called: u32, own: u32, channel: usize, superframes: usize) -> TxSpec {
        TxSpec {
            hi: Hi { ht: HT_START, called, own, mode: M_VOICE, format: 1, ..Hi::default() },
            channel,
            superframes,
            late_from: None,
            slow_text: Vec::new(),
            end: Some(EndInfo::default()),
            preamble_bits: PREAMBLE_BITS,
        }
    }
}

/// Bits, the voice frames sent (time from the start of the transmission,
/// 72 bits) and the data units (type 1: 36 bytes per frame; type 2: 5 bytes
/// per block).
pub struct TxOut {
    pub bits: Vec<u8>,
    pub voice: Vec<(f64, [u8; 72])>,
    pub data: Vec<Vec<u8>>,
}

fn push(v: u64, n: usize, out: &mut Vec<u8>) {
    conv::push_bits(v, n, out);
}

/// The header (preamble, FS1 or FS4, HI0, channel code, HI1).
pub fn header_bits(hi: &Hi, channel: usize, preamble_bits: usize, packet: bool) -> Vec<u8> {
    let mut b = Vec::with_capacity(preamble_bits + HEADER_BITS);
    for _ in 0..preamble_bits.div_ceil(8) {
        push(PREAMBLE_BYTE, 8, &mut b);
    }
    push(if packet { FS4 } else { FS1 }, 48, &mut b);
    let h = hi_encode(hi);
    b.extend_from_slice(&h);
    push(channel_air(CHANNEL_CODES[channel]), 24, &mut b);
    b.extend_from_slice(&h);
    b
}

/// The bits of a transmission; `voice` gives each 72-bit voice frame.
pub fn tx_bits(spec: &TxSpec, voice: &mut dyn FnMut() -> [u8; 72], rng: &mut Rng) -> TxOut {
    let mut bits = Vec::new();
    let mut out_voice = Vec::new();
    let mut data = Vec::new();
    if spec.late_from.is_none() {
        bits.extend(header_bits(&spec.hi, spec.channel, spec.preamble_bits, false));
    }
    let n = 4 * spec.superframes;
    let slow = sld_for_text(&spec.slow_text, n);
    for (k, &slow_k) in slow.iter().enumerate().skip(spec.late_from.unwrap_or(0)) {
        let fn_ = (k % 4) as u8;
        if fn_.is_multiple_of(2) {
            push(FS2, 24, &mut bits);
        } else {
            push(channel_air(CHANNEL_CODES[spec.channel]), 24, &mut bits);
        }
        let id = match fn_ {
            0 => spec.hi.called >> 12,
            1 => spec.hi.called,
            2 => spec.hi.own >> 12,
            _ => spec.hi.own,
        } as u16
            & 0xFFF;
        let m = spec.hi.mode;
        let last = k + 1 == n;
        let sld = match m {
            M_VOICE_SLD => slow_k,
            M_DATA1 => 0b11 << 11 | (last as u32) << 6 | 36,
            M_DATA2 => 0b11 << 11 | (last as u32) << 6 | 20,
            _ => 0,
        };
        let c = Cch { fn_, id, mode: m, version: spec.hi.version, format: spec.hi.format, reserved: 0, sld };
        match m {
            M_DATA1 => {
                let tch: Vec<u8> = (0..TCH_BITS).map(|_| (rng.next_u64() >> 40 & 1) as u8).collect();
                data.push(tch.chunks(8).map(|b| conv::value(b) as u8).collect());
                bits.extend(data_frame_encode(&c, &tch));
            }
            M_DATA2 => {
                let mut by = [0u8; 20];
                for x in by.iter_mut() {
                    *x = rng.next_u64() as u8;
                }
                for blk in by.chunks(5) {
                    data.push(blk.to_vec());
                }
                bits.extend(data_frame_encode(&c, &data2_encode(&by)));
            }
            _ => {
                bits.extend(cch_encode(&c));
                for j in 0..4 {
                    let v = voice();
                    let t = (bits.len() as f64) / BIT_RATE;
                    let _ = j;
                    out_voice.push((t, v));
                    bits.extend_from_slice(&v);
                }
            }
        }
    }
    if let Some(e) = spec.end {
        push(FS3, 24, &mut bits);
        bits.extend(end_encode(&e));
    }
    TxOut { bits, voice: out_voice, data }
}

/// Symbol levels of air bits (two per symbol).
pub fn levels(bits: &[u8]) -> Vec<i8> {
    crate::ysf::synth::levels(bits)
}

/// The 4FSK transmitter of dPMR (outer deviation 1050 Hz).
pub fn modulator(fs: f64, offset_hz: f64, amplitude: f64) -> C4fm {
    C4fm::with_symbol_rate(fs, SYMBOL_RATE, OUTER_DEVIATION_HZ, offset_hz, amplitude)
}

/// Carrier amplitude for `ebn0_db` (per bit, 4800 bit/s) with noise
/// `sigma` per component at `fs`.
pub fn amplitude_for(fs: f64, sigma: f64, ebn0_db: f64) -> f64 {
    let ebn0 = 10f64.powf(ebn0_db / 10.0);
    (ebn0 * 2.0 * sigma * sigma * BIT_RATE / fs).sqrt()
}

/// Invented group B pair `k` as B2 values (called, own): own seven digits
/// from 7000000 up, called "123456*" (a group with `*`), another invented
/// seven-digit number or "2468000".
pub fn invented_b(k: u32) -> (u32, u32) {
    let own = format!("{:07}", 7_000_000 + (k * 7_919) % 999_983);
    let called = match k % 3 {
        0 => "123456*".to_string(),
        1 => format!("{:07}", 1_000_000 + (k * 104_729) % 8_999_999),
        _ => "2468000".to_string(),
    };
    (b2(&called).expect("valid"), b2(&own).expect("digits"))
}

/// Complex baseband of a list of transmissions separated by silence (no
/// noise; tests).
pub fn baseband(fs: f64, offset_hz: f64, txs: &[Vec<u8>], gap_s: f64) -> Vec<Complex32> {
    let mut m = modulator(fs, offset_hz, 1.0);
    let mut x = Vec::new();
    m.silence(gap_s, &mut x);
    for t in txs {
        m.burst(&levels(t), &mut x);
        m.silence(gap_s, &mut x);
    }
    x
}
