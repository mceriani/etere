//! Synthetic D-STAR for the tests and `--dstar-test --make-iq`: a voice
//! transmission as bits (bit sync, frame sync, coded header, frames with
//! random voice bits, sync patterns and slow data, end pattern) and the GMSK
//! modulator of [`crate::ais::synth::Gmsk`] at 4800 bit/s, BT 0.5, without
//! NRZI. Only invented call signs: the "QX" prefix is not allocated to any
//! country.

use super::{encode_header, slow_air, Header, DATA_BITS, END_LEN, END_PATTERN, HEADER_BITS, SUPERFRAME, SYNC_PATTERN, VOICE_BITS};
use crate::ais::synth::Gmsk;
use crate::nx::synth::Rng;

/// Bits of bit sync sent before the frame sync.
pub const PREAMBLE_BITS: usize = 64;
/// Extra bits before the bit sync and after the end (the amplitude ramps).
const RAMP_BITS: usize = 8;

/// One transmission.
#[derive(Clone, Debug)]
pub struct TxSpec {
    pub header: Header,
    /// The 20-character text message, if any.
    pub text: Option<[u8; 20]>,
    /// Voice frames (20 ms each).
    pub frames: usize,
    /// Bits left out at the start (late entry: the receiver arrives in the
    /// middle); 0 = the whole transmission.
    pub cut_bits: usize,
}

/// Bits from the start of the transmission to the end of the header.
pub fn header_end_bits() -> usize {
    RAMP_BITS + PREAMBLE_BITS + 15 + HEADER_BITS
}

/// The slow-data blocks sent in a cycle: the four text parts (if any), then
/// the header copy (eight blocks of 5 bytes, one of 1 byte).
pub fn slow_blocks(h: &Header, text: Option<[u8; 20]>) -> Vec<[u8; 6]> {
    let mut v = Vec::new();
    if let Some(t) = text {
        for k in 0..4 {
            let mut b = [0x40 | k as u8, 0, 0, 0, 0, 0];
            b[1..].copy_from_slice(&t[5 * k..5 * k + 5]);
            v.push(b);
        }
    }
    for chunk in h.bytes.chunks(5) {
        let mut b = [0x66u8; 6];
        b[0] = 0x50 | chunk.len() as u8;
        b[1..1 + chunk.len()].copy_from_slice(chunk);
        v.push(b);
    }
    v
}

fn push_pattern(bits: &mut Vec<u8>, pat: u64, len: u32) {
    for k in (0..len).rev() {
        bits.push((pat >> k & 1) as u8);
    }
}

/// The bits of a transmission (1 = upper frequency).
pub fn tx_bits(spec: &TxSpec, rng: &mut Rng) -> Vec<u8> {
    let mut bits = Vec::with_capacity(header_end_bits() + spec.frames * 96 + 80);
    for k in 0..RAMP_BITS + PREAMBLE_BITS {
        bits.push(((k + 1) % 2) as u8);
    }
    push_pattern(&mut bits, 0b111011001010000, 15);
    bits.extend(encode_header(&spec.header));
    let blocks = slow_blocks(&spec.header, spec.text);
    let mut half = [0u8; 3];
    for f in 0..spec.frames {
        for _ in 0..VOICE_BITS / 8 {
            let r = rng.next_u64();
            for k in 0..8 {
                bits.push((r >> (8 + k) & 1) as u8);
            }
        }
        let (sf, no) = (f / SUPERFRAME, f % SUPERFRAME);
        let air = if no == 0 {
            SYNC_PATTERN as u32
        } else {
            let b = blocks[(sf * 10 + (no - 1) / 2) % blocks.len()];
            if no % 2 == 1 {
                half = [b[3], b[4], b[5]];
                slow_air([b[0], b[1], b[2]])
            } else {
                slow_air(half)
            }
        };
        push_pattern(&mut bits, air as u64, DATA_BITS as u32);
    }
    push_pattern(&mut bits, END_PATTERN, END_LEN);
    for k in 0..RAMP_BITS {
        bits.push(((k + 1) % 2) as u8);
    }
    bits.split_off(spec.cut_bits.min(bits.len()))
}

/// The GMSK transmitter of D-STAR.
pub fn modulator(fs: f64, offset_hz: f64, amplitude: f64) -> Gmsk {
    Gmsk::with(fs, super::BAUD, 0.5, false, offset_hz, amplitude)
}

/// Carrier amplitude for `ebn0_db` with noise `sigma` per component at `fs`.
pub fn amplitude_for(fs: f64, sigma: f64, ebn0_db: f64) -> f64 {
    let ebn0 = 10f64.powf(ebn0_db / 10.0);
    (ebn0 * 2.0 * sigma * sigma * super::BAUD / fs).sqrt()
}

/// Invented station number `k`: header (via a repeater, invented call
/// signs) and a 20-character text.
pub fn invented(k: u32) -> (Header, [u8; 20]) {
    let l = |v: u32| (b'A' + (v % 26) as u8) as char;
    let own = format!("QX{}{}{}{}", k % 10, l(k / 10), l(k / 260), l(k / 6760 + 7));
    let sfx = format!("{:02}", k % 100);
    let companion = if k.is_multiple_of(3) { "CQCQCQ".to_string() } else { format!("QX{}{}{}{}", (k + 5) % 10, l(k + 3), l(k + 11), l(k + 17)) };
    let h = Header::build([0x40, 0, 0], "QX0RPT G", "QX0RPT B", &companion, &own, &sfx);
    let mut text = [b' '; 20];
    let t = format!("ETERE TEST NO. {:05}", k % 100_000);
    for (i, c) in t.bytes().take(20).enumerate() {
        text[i] = c;
    }
    (h, text)
}
