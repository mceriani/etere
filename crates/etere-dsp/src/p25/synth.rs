//! Synthetic P25 for the tests: units built with the encoders of
//! [`super::coding`], and the C4FM modulator with the system's own pulse.
//! Only invented identifiers.

use super::coding::*;
use super::*;
use crate::fsk4::dibit_level;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Status dibit put after every 35.
const STATUS: u8 = 2;

fn dibits(v: u64, n: usize, out: &mut Vec<u8>) {
    out.extend((0..n).rev().map(|i| (v >> (2 * i) & 3) as u8));
}

/// Octets as six-bit symbols (the length a multiple of three octets).
fn six(b: &[u8]) -> Vec<u8> {
    b.as_chunks::<3>().0.iter().flat_map(|c| (0..4).rev().map(|i| (be(c) >> (6 * i) & 63) as u8)).collect()
}

/// A unit on the air: sync, identifier, body, filling, status dibits.
pub fn unit(nac: u16, duid: u8, body: &[u8]) -> Vec<u8> {
    let mut d = Vec::with_capacity(BODY + body.len() + 35);
    dibits(SYNC, SYNC_SYMBOLS, &mut d);
    dibits(nid_encode(nac, duid), NID_SYMBOLS, &mut d);
    d.extend_from_slice(body);
    d.resize(d.len().next_multiple_of(35), 0);
    d.chunks(35).flat_map(|c| c.iter().copied().chain([STATUS])).collect()
}

pub fn header(nac: u16, mfid: u8, alg: u8, key: u16, group: u16) -> Vec<u8> {
    let mut b = vec![if alg == ALG_CLEAR { 0 } else { 0x5A }; 9];
    b.extend([mfid, alg, (key >> 8) as u8, key as u8, (group >> 8) as u8, group as u8]);
    // Two dibits do not fit an 18-bit word: through the bits.
    let bits: Vec<u8> = rs_encode(&six(&b), 16).iter().flat_map(|&s| (0..18).rev().map(move |i| (golay18_encode(s) >> i & 1) as u8)).collect();
    unit(nac, DUID_HEADER, &bits.chunks(2).map(|c| c[0] << 1 | c[1]).collect::<Vec<_>>())
}

/// A voice unit: the first kind with a link control (9 octets), the second
/// with an encryption word (12).
pub fn voice_unit(nac: u16, info: &[u8], frames: &[decoder::VoiceFrame]) -> Vec<u8> {
    let (duid, check) = if info.len() == 9 { (DUID_LDU1, 12) } else { (DUID_LDU2, 8) };
    let mut body = vec![0u8; VOICE_BODY];
    for (at, f) in VOICE_AT.iter().zip(frames) {
        body[*at..at + VOICE_DIBITS].copy_from_slice(f);
    }
    let w = rs_encode(&six(info), check);
    for (at, c) in LINK_AT.iter().zip(w.chunks(4)) {
        let v = c.iter().fold(0u64, |v, &s| v << 10 | hamming_encode(s) as u64);
        let mut d = Vec::new();
        dibits(v, 20, &mut d);
        body[*at..at + 20].copy_from_slice(&d);
    }
    unit(nac, duid, &body)
}

pub fn encryption(alg: u8, key: u16) -> [u8; 12] {
    let mi = if alg == ALG_CLEAR { 0 } else { 0xA5 };
    [mi, mi, mi, mi, mi, mi, mi, mi, mi, alg, (key >> 8) as u8, key as u8]
}

pub fn end(nac: u16, lc: Option<&[u8; 9]>) -> Vec<u8> {
    let mut body = Vec::new();
    if let Some(lc) = lc {
        for c in rs_encode(&six(lc), 12).chunks(2) {
            dibits(crate::dmr::fec::golay24_encode((c[0] as u16) << 6 | c[1] as u16) as u64, 12, &mut body);
        }
    }
    unit(nac, if lc.is_some() { DUID_END_LC } else { DUID_END }, &body)
}

fn blocks(nac: u16, duid: u8, b: &[[u8; 12]]) -> Vec<u8> {
    let body: Vec<u8> = b.iter().flat_map(|b| trellis_encode(b).map(crate::fsk4::level_dibit)).collect();
    unit(nac, duid, &body)
}

/// A control message: first octet (without the last-block flag), MFID,
/// arguments, CRC.
pub fn message(first: u8, mfid: u8, args: u64) -> [u8; 12] {
    let mut b = [0u8; 12];
    b[0] = first;
    b[1] = mfid;
    b[2..10].copy_from_slice(&args.to_be_bytes());
    crate::dmr::fec::put_ccitt(&mut b, 0);
    b
}

/// A control unit of up to three messages.
pub fn control(nac: u16, messages: &[[u8; 12]]) -> Vec<u8> {
    let mut m = messages.to_vec();
    if let Some(l) = m.last_mut() {
        l[0] |= 0x80;
        crate::dmr::fec::put_ccitt(l, 0);
    }
    blocks(nac, DUID_CONTROL, &m)
}

/// An unconfirmed data packet.
pub fn packet(nac: u16, sap: u8, to: u32, data: &[u8]) -> Vec<u8> {
    let pad = (data.len() + 4).next_multiple_of(12) - data.len() - 4;
    let mut d = data.to_vec();
    d.resize(data.len() + pad, 0);
    d.extend(crc32(&d).to_be_bytes());
    let mut h = [0x35, 0xC0 | sap, 0, (to >> 16) as u8, (to >> 8) as u8, to as u8, 0x80 | (d.len() / 12) as u8, pad as u8, 0, 0, 0, 0];
    crate::dmr::fec::put_ccitt(&mut h, 0);
    let mut b = vec![h];
    b.extend(d.as_chunks::<12>().0);
    blocks(nac, DUID_PACKET, &b)
}

pub fn group_call(options: u8, group: u16, source: u32) -> [u8; 9] {
    let (g, s) = (group.to_be_bytes(), source.to_be_bytes());
    [0, 0, options, 0, g[0], g[1], s[1], s[2], s[3]]
}

pub fn unit_call(options: u8, target: u32, source: u32) -> [u8; 9] {
    let (t, s) = (target.to_be_bytes(), source.to_be_bytes());
    [3, 0, options, t[1], t[2], t[3], s[1], s[2], s[3]]
}

/// Units as a signal of amplitude 1 at `fs`, `offset_hz` from the centre
/// (`invert`: the other polarity).
pub fn modulate(dibits: &[u8], fs: f64, offset_hz: f64, invert: bool) -> Vec<Complex32> {
    // The pulse: raised cosine of roll-off 0.2 times (pi f T) / sin(pi f T),
    // +-6 symbols, 16 values per symbol.
    const OS: usize = 16;
    const SPAN: usize = 6;
    let pulse: Vec<f64> = (0..=2 * SPAN * OS)
        .map(|i| {
            let t = i as f64 / OS as f64 - SPAN as f64;
            (0..=600)
                .map(|k| {
                    // In cycles per symbol, up to 0.6.
                    let f = k as f64 / 1000.0;
                    let rc = if f <= 0.4 { 1.0 } else { 0.5 + 0.5 * (PI * (f - 0.4) / 0.2).cos() };
                    let up = if k == 0 { 0.5 } else { PI * f / (PI * f).sin() };
                    2.0 * rc * up * (2.0 * PI * f * t).cos() / 1000.0
                })
                .sum()
        })
        .collect();
    let mut hz = vec![0f64; (dibits.len() + 2 * SPAN) * OS + 2];
    for (k, &d) in dibits.iter().enumerate() {
        let l = dibit_level(d) as f64 * OUTER_HZ / 3.0 * if invert { -1.0 } else { 1.0 };
        for (h, p) in hz[k * OS..].iter_mut().zip(&pulse) {
            *h += l * p;
        }
    }
    let n = ((hz.len() - 2) as f64 * fs / (OS as f64 * SYMBOL_RATE)) as usize;
    let mut phase = 0f64;
    (0..n)
        .map(|i| {
            let x = i as f64 * OS as f64 * SYMBOL_RATE / fs;
            let j = x as usize;
            let f = hz[j] + (x - j as f64) * (hz[j + 1] - hz[j]) + offset_hz;
            phase = (phase + 2.0 * PI * f / fs) % (2.0 * PI);
            Complex32::new(phase.cos() as f32, phase.sin() as f32)
        })
        .collect()
}
