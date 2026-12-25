//! Tyre pressure sensors (TPMS) of cars sold in Europe, 433.92 MHz, 2-FSK.
//! Frame layouts from the format descriptions in the comments of the
//! rtl_433 device files (`tpms_citroen.c`, `tpms_renault.c`,
//! `tpms_hyundai_vdo.c`, `tpms_toyota.c`, `tpms_bmw.c`, `tpms_ford.c`); no
//! code copied, every decoder written from the description.
//!
//! All six send chips of about 52 us (BMW: 25 us), Manchester or
//! differential Manchester coded. The chip stream is read in the polarity
//! in which the sync word appears (the sync and its complement are
//! different patterns, so the polarity is not a free alternative).
//!
//! Chip conventions (as in the descriptions, after their polarity choice):
//! Manchester "01" = 1, "10" = 0 (BMW: inverted after decoding);
//! differential Manchester: a transition at every cell boundary, no
//! mid-cell transition = 1.
//!
//! - PSA / Fiat (VDO): sync AAAAA9, 10 bytes `UU IIIIIIII FR PP TT BB XX`,
//!   XOR of bytes 1..9 = 0; pressure 1.364 kPa, temperature - 50 °C.
//! - Renault: sync AAA9, 9 bytes `FP PP TT II II II ?? ?? CC`, 10-bit pressure
//!   0.75 kPa, temperature - 30 °C, id little-endian, CRC-8 0x07 init 0.
//! - Hyundai / Kia (VDO): sync AAA9, 10 bytes as PSA, pressure 1.375 kPa,
//!   CRC-8 0x07 init 0xAA over bytes 0..8.
//! - Toyota (PMV-C210, Auris): sync 0101 0101 0011 11, 72 bits differential
//!   Manchester: id 32, state 1, pressure 8 (1/4 psi - 7 psi),
//!   temperature 8 (- 40 °C), state 7, inverted pressure 8, CRC-8 0x07 init 0x80.
//! - BMW / Audi: 25 us chips, sync AA59, 11 bytes (BMW) or 8 bytes (Audi
//!   pressure alert): maker, id 4, pressure 2.45 kPa, temperature - 52 °C,
//!   (BMW: 3 flag bytes), CRC-8 0x2F init 0xAA over the whole frame = 0.
//! - Ford: sync AAAAA9, 8 bytes `II II II II PP TT FF CC`, sum of bytes 0..6
//!   = byte 7; pressure 9 bits (bit 0x20 of FF on top) in 1/4 psi;
//!   temperature (TT & 0x7F) - 56 °C when TT bit 7 is clear; FF & 0x4C:
//!   0x08 learn, 0x04 at rest, 0x44 moving; FF & 0x90 = 0.
//!
//! A sync position is tried by every format that shares its sync; a frame
//! accepted by more than one is dropped as ambiguous. The identifier
//! identifies a vehicle: only its last two hex digits are ever shown.

use super::{crc8, short_id, Input, Outcome};

pub const NAME_PSA: &str = "tyre pressure (PSA type)";
pub const NAME_RENAULT: &str = "tyre pressure (Renault type)";
pub const NAME_HYUNDAI: &str = "tyre pressure (Hyundai/Kia type)";
pub const NAME_TOYOTA: &str = "tyre pressure (Toyota type)";
pub const NAME_BMW: &str = "tyre pressure (BMW type)";
pub const NAME_FORD: &str = "tyre pressure (Ford type)";

/// The six formats, in the order of the tables.
pub const NAMES: &[&str] = &[NAME_PSA, NAME_RENAULT, NAME_HYUNDAI, NAME_TOYOTA, NAME_BMW, NAME_FORD];

/// A tyre sensor protocol (its identifier is masked like a remote control's).
pub fn is_tyre(protocol: &str) -> bool {
    NAMES.contains(&protocol)
}

/// Plausible tyre temperatures (°C) for the formats with an 8-bit check.
const TEMP_MIN: i32 = -40;
const TEMP_MAX: i32 = 125;

/// Chip lengths (us): 52 for all but the BMW type, 25 for it.
const CHIP_US: f32 = 52.0;
const CHIP_BMW_US: f32 = 25.0;

/// Sync words in the chip stream (MSB first).
const SYNC_AAA9: (u64, usize) = (0xAAA9, 16);
const SYNC_AAAAA9: (u64, usize) = (0xAA_AAA9, 24);
const SYNC_BMW: (u64, usize) = (0xAA59, 16);
/// Toyota: the last 11 chips of 0101 0101 0011 11.
const SYNC_TOYOTA: (u64, usize) = (0b101_0100_1111, 11);

/// Manchester decode of `n` bits from `at` ("01" = 1, "10" = 0); stops at
/// the first invalid pair.
pub fn manchester01(c: &[u8], at: usize, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    let mut i = at;
    while out.len() < n && i + 1 < c.len() {
        match (c[i], c[i + 1]) {
            (0, 1) => out.push(1),
            (1, 0) => out.push(0),
            _ => break,
        }
        i += 2;
    }
    out
}

/// Differential Manchester decode of `n` bits from `at`: every cell must
/// start with a transition from the chip before it; no mid-cell
/// transition = 1.
pub fn diff_manchester(c: &[u8], at: usize, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    if at == 0 {
        return out;
    }
    let mut i = at;
    while out.len() < n && i + 1 < c.len() {
        if c[i] == c[i - 1] {
            break;
        }
        out.push((c[i] == c[i + 1]) as u8);
        i += 2;
    }
    out
}

fn to_bytes(b: &[u8]) -> Vec<u8> {
    b.as_chunks::<8>().0.iter().map(|c| c.iter().fold(0u8, |a, &x| (a << 1) | x)).collect()
}

fn value(c: &[u8]) -> u64 {
    c.iter().fold(0u64, |a, &x| (a << 1) | x as u64)
}

/// Positions just after every occurrence of `sync` in `c`.
fn after_sync(c: &[u8], sync: (u64, usize)) -> Vec<usize> {
    let (p, n) = sync;
    let mask = (1u64 << n) - 1;
    let mut w = 0u64;
    let mut out = Vec::new();
    for (i, &x) in c.iter().enumerate() {
        w = ((w << 1) | x as u64) & mask;
        if i + 1 >= n && w == p {
            out.push(i + 1);
        }
    }
    out
}

/// A frame read at one sync position: (protocol, identifier, fields, validation, key for the agreement of repeats).
struct Read {
    protocol: &'static str,
    id: u32,
    fields: Vec<(&'static str, String)>,
    validation: &'static str,
    /// Frames of the checksum formats: repeats in the burst must agree on this.
    weak: bool,
}

fn bar(kpa: f64) -> String {
    format!("{:.2} bar", kpa / 100.0)
}

fn celsius(t: i32) -> String {
    format!("{t} °C")
}

const PSI_KPA: f64 = 6.894_757;

fn psa(b: &[u8]) -> Option<Read> {
    if b.len() < 10 || b[1..10].iter().fold(0, |a, &x| a ^ x) != 0 || b[6] == 0 || b[7] == 0 {
        return None;
    }
    let t = b[7] as i32 - 50;
    if !(TEMP_MIN..=TEMP_MAX).contains(&t) {
        return None;
    }
    let id = u32::from_be_bytes([b[1], b[2], b[3], b[4]]);
    let f = vec![("pressure", bar(b[6] as f64 * 1.364)), ("temperature", celsius(t))];
    Some(Read { protocol: NAME_PSA, id, fields: f, validation: "XOR checksum, preamble, plausible values", weak: true })
}

fn hyundai(b: &[u8]) -> Option<Read> {
    if b.len() < 10 || crc8(&b[..9], 0x07, 0xAA) != b[9] {
        return None;
    }
    let id = u32::from_be_bytes([b[1], b[2], b[3], b[4]]);
    let f = vec![("pressure", bar(b[6] as f64 * 1.375)), ("temperature", celsius(b[7] as i32 - 50))];
    Some(Read { protocol: NAME_HYUNDAI, id, fields: f, validation: "CRC-8", weak: false })
}

fn renault(b: &[u8]) -> Option<Read> {
    if b.len() < 9 || crc8(&b[..8], 0x07, 0) != b[8] {
        return None;
    }
    let p = ((b[0] as u32 & 3) << 8) | b[1] as u32;
    let id = u32::from_le_bytes([b[3], b[4], b[5], 0]);
    let f = vec![("pressure", bar(p as f64 * 0.75)), ("temperature", celsius(b[2] as i32 - 30))];
    Some(Read { protocol: NAME_RENAULT, id, fields: f, validation: "CRC-8", weak: false })
}

fn ford(b: &[u8]) -> Option<Read> {
    if b.len() < 8 || b[..7].iter().fold(0u8, |a, &x| a.wrapping_add(x)) != b[7] {
        return None;
    }
    let ff = b[6];
    let state = match ff & 0x4C {
        0x08 => "learn",
        0x04 => "at rest",
        0x44 => "moving",
        _ => return None,
    };
    if ff & 0x90 != 0 {
        return None;
    }
    let p = (((ff as u32) & 0x20) << 3) | b[4] as u32;
    let mut f = vec![("pressure", bar(p as f64 * 0.25 * PSI_KPA))];
    if b[5] & 0x80 == 0 {
        let t = (b[5] & 0x7F) as i32 - 56;
        if !(TEMP_MIN..=TEMP_MAX).contains(&t) {
            return None;
        }
        f.push(("temperature", celsius(t)));
    }
    f.push(("state", state.into()));
    let id = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Read { protocol: NAME_FORD, id, fields: f, validation: "checksum, preamble, flags, plausible values", weak: true })
}

fn toyota(bits: &[u8]) -> Option<Read> {
    if bits.len() < 72 {
        return None;
    }
    let b = to_bytes(&bits[..72]);
    if crc8(&b[..8], 0x07, 0x80) != b[8] {
        return None;
    }
    let v = |s: usize, n: usize| bits[s..s + n].iter().fold(0u32, |a, &x| (a << 1) | x as u32);
    let p = v(33, 8);
    if p != (!b[7]) as u32 {
        return None;
    }
    let psi = p as f64 * 0.25 - 7.0;
    let f = vec![("pressure", bar(psi.max(0.0) * PSI_KPA)), ("temperature", celsius(v(41, 8) as i32 - 40))];
    Some(Read { protocol: NAME_TOYOTA, id: v(0, 32), fields: f, validation: "CRC-8, inverted pressure copy", weak: false })
}

fn bmw(bits: &[u8]) -> Option<Read> {
    // Inverted after Manchester decoding ("01" = 0).
    let inv: Vec<u8> = bits.iter().map(|&x| 1 - x).collect();
    let b = if inv.len() >= 88 {
        to_bytes(&inv[..88])
    } else if inv.len() >= 64 {
        to_bytes(&inv[..64])
    } else {
        return None;
    };
    if crc8(&b, 0x2F, 0xAA) != 0 {
        return None;
    }
    let id = u32::from_be_bytes([b[1], b[2], b[3], b[4]]);
    let f = vec![("pressure", bar(b[5] as f64 * 2.45)), ("temperature", celsius(b[6] as i32 - 52))];
    Some(Read { protocol: NAME_BMW, id, fields: f, validation: "CRC-8", weak: false })
}

/// The frames read from one burst.
pub fn decode(inp: &Input, o: &mut Outcome) {
    let rows = inp.a.rows.iter().map(|row| row.raw.as_ref().unwrap_or(&row.bits).to_vec());
    let (reads, seen_sync) = read_chips(rows, inp.a.symbol_us);
    // The bits of a tyre sensor carry its identifier: masked like a
    // remote's, also when not read: a sync seen, or a short FSK burst in
    // the 433 MHz band at the chip lengths of tyre sensors (15-60 us).
    let a = inp.a;
    let shaped = a.on_s < 0.03 && (15.0..=60.0).contains(&a.symbol_us) && (433.05e6..=434.79e6).contains(&inp.freq_hz);
    if seen_sync || shaped {
        o.remote = true;
    }
    for r in reads {
        o.messages.push(inp.message(r.protocol, r.protocol != NAME_TOYOTA, short_id(r.id as u64), r.fields, r.validation.to_string()));
    }
}

/// The valid frames of the chip rows of one burst (chip length `us`), and
/// whether a sync word of these formats was seen.
fn read_chips(rows: impl Iterator<Item = Vec<u8>>, us: f32) -> (Vec<Read>, bool) {
    let mut reads: Vec<Read> = Vec::new();
    let mut seen_sync = false;
    // The chip length tells the BMW type (25 us) from the others (52 us).
    let (slow, fast) = ((CHIP_US * 0.85..=CHIP_US * 1.15).contains(&us), (CHIP_BMW_US * 0.85..=CHIP_BMW_US * 1.15).contains(&us));
    if !slow && !fast {
        return (reads, false);
    }
    for chips in rows {
        if chips.len() < 100 {
            continue;
        }
        // (sync position, end of the frame in chips, frame) of every valid read.
        let mut cand: Vec<(usize, usize, Read)> = Vec::new();
        for pol in [0u8, 1] {
            let c: Vec<u8> = chips.iter().map(|&x| x ^ pol).collect();
            // Formats behind AAA9: every one that reads the position; more than one = ambiguous.
            for p in after_sync(&c, SYNC_AAA9).into_iter().filter(|_| slow) {
                seen_sync = true;
                let long = p >= SYNC_AAAAA9.1 && value(&c[p - SYNC_AAAAA9.1..p]) == SYNC_AAAAA9.0;
                let b = to_bytes(&manchester01(&c, p, 80));
                let mut ok: Vec<(usize, Read)> = Vec::new();
                ok.extend(renault(&b).map(|r| (9, r)));
                ok.extend(hyundai(&b).map(|r| (10, r)));
                if long {
                    ok.extend(psa(&b).map(|r| (10, r)));
                    ok.extend(ford(&b).map(|r| (8, r)));
                }
                if ok.len() == 1 {
                    let (n, r) = ok.pop().expect("one");
                    cand.push((p, p + 16 * n, r));
                }
            }
            for p in after_sync(&c, SYNC_BMW).into_iter().filter(|_| fast) {
                seen_sync = true;
                let bits = manchester01(&c, p, 88);
                let n = if bits.len() >= 88 { 88 } else { 64 };
                cand.extend(bmw(&bits).map(|r| (p, p + 2 * n, r)));
            }
            for p in after_sync(&c, SYNC_TOYOTA).into_iter().filter(|_| slow) {
                seen_sync = true;
                cand.extend(toyota(&diff_manchester(&c, p, 72)).map(|r| (p, p + 144, r)));
            }
        }
        // A sensor's frames do not overlap: a sync inside a frame already
        // read (in either polarity) is part of its data.
        cand.sort_by_key(|x| x.0);
        let mut end = 0;
        for (p, e, r) in cand {
            if p >= end {
                end = e;
                reads.push(r);
            }
        }
    }
    // One burst is one transmission: frames of two formats in it are ambiguous.
    if reads.iter().any(|r| r.protocol != reads[0].protocol) {
        reads.clear();
    }
    // Checksum formats: the repeats in a burst must agree.
    for proto in [NAME_PSA, NAME_FORD] {
        let mut it = reads.iter().filter(|r| r.weak && r.protocol == proto);
        if let Some(first) = it.next() {
            if it.any(|r| r.id != first.id || r.fields != first.fields) {
                reads.retain(|r| r.protocol != proto);
            }
        }
    }
    (reads, seen_sync)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ism::gen::{self, tyre_chips};
    use crate::ism::synth::Rng;

    fn bits_of(b: &[u8]) -> Vec<u8> {
        b.iter().flat_map(|&x| (0..8).rev().map(move |k| (x >> k) & 1)).collect()
    }

    const GENS: [&str; 6] = ["tpms-psa", "tpms-renault", "tpms-hyundai", "tpms-toyota", "tpms-bmw", "tpms-ford"];

    fn chip_us(name: &str) -> f32 {
        if name == "tpms-bmw" { CHIP_BMW_US } else { CHIP_US }
    }

    #[test]
    fn manchester_conventions() {
        assert_eq!(manchester01(&[0, 1, 1, 0, 0, 1, 1, 1], 0, 8), vec![1, 0, 1]);
        // prev chip 1; cells 01 (0), 00 (1), 11 (1).
        assert_eq!(diff_manchester(&[1, 0, 1, 0, 0, 1, 1], 1, 8), vec![0, 1, 1]);
        assert_eq!(to_bytes(&bits_of(&[0xA5, 0x3C])), vec![0xA5, 0x3C]);
    }

    /// Encode -> decode over the generators' ranges (random values, both
    /// polarities): protocol, short identifier and every field come back.
    /// A frame that also passes the check of a format with the same sync
    /// is dropped as ambiguous (about 1 in 128 for the 52 us formats).
    #[test]
    fn round_trip() {
        let mut r = Rng(31);
        for name in GENS {
            let mut read = 0;
            for _ in 0..1000 {
                let f = gen::make(name, &mut r).unwrap();
                let gen::Wave::Fsk { bits, .. } = &f.wave else { panic!() };
                let (reads, sync) = read_chips(std::iter::once(bits.clone()), chip_us(name));
                assert!(sync);
                assert!(reads.len() <= 1, "{name}");
                for x in &reads {
                    assert_eq!((x.protocol, short_id(x.id as u64)), (f.protocol, f.id.clone()));
                    assert_eq!(x.fields, f.fields, "{name}");
                    read += 1;
                }
            }
            assert!(read >= 980, "{name}: {read} of 1000");
        }
    }

    /// Fixed frames of every format (invented identifiers).
    fn frames() -> Vec<(&'static str, Vec<u8>)> {
        let mut v = Vec::new();
        let mut d = vec![0x21, 0x1E, 0x2D, 0x3C, 0x4B, 0x02, 0xB4, 0x46, 0x55];
        d.push(d[1..].iter().fold(0, |a, &x| a ^ x));
        v.push((NAME_PSA, d));
        let mut d = vec![0xC1, 0x10, 0x40, 0x4B, 0x3C, 0x2D, 0xFF, 0xFF];
        d.push(crc8(&d, 0x07, 0));
        v.push((NAME_RENAULT, d));
        let mut d = vec![0x22, 0x1E, 0x2D, 0x3C, 0x4B, 0x01, 0xA0, 0x46, 0x34];
        d.push(crc8(&d, 0x07, 0xAA));
        v.push((NAME_HYUNDAI, d));
        // Toyota: id, state 0, pressure 0x90, temperature 0x41, state 0, !pressure.
        let bits: Vec<u8> = bits_of(&[0x1E, 0x2D, 0x3C, 0x4B]).into_iter().chain([0]).chain(bits_of(&[0x90, 0x41])).chain([0; 7]).chain(bits_of(&[!0x90u8])).collect();
        let mut d = to_bytes(&bits);
        d.push(crc8(&d, 0x07, 0x80));
        v.push((NAME_TOYOTA, d));
        let mut d = vec![0x03, 0x1E, 0x2D, 0x3C, 0x4B, 0x6E, 0x4C, 0x00, 0x07, 0x5A];
        d.push(crc8(&d, 0x2F, 0xAA));
        v.push((NAME_BMW, d));
        let mut d = vec![0x1E, 0x2D, 0x3C, 0x4B, 0x84, 0x50, 0x44];
        d.push(d.iter().fold(0u8, |a, &x| a.wrapping_add(x)));
        v.push((NAME_FORD, d));
        v
    }

    fn us_of(p: &str) -> f32 {
        if p == NAME_BMW { CHIP_BMW_US } else { CHIP_US }
    }

    /// Every single-bit error of a frame is rejected (the bits the check
    /// covers: all but byte 0 of the PSA type, which its check leaves out
    /// and which is not shown).
    #[test]
    fn single_bit_errors_rejected() {
        for (p, d) in frames() {
            let (ok, _) = read_chips(std::iter::once(tyre_chips(p, &d)), us_of(p));
            assert_eq!(ok.len(), 1, "{p}");
            let from = if p == NAME_PSA { 8 } else { 0 };
            for k in from..8 * d.len() {
                let mut e = d.clone();
                e[k / 8] ^= 0x80 >> (k % 8);
                let (bad, _) = read_chips(std::iter::once(tyre_chips(p, &e)), us_of(p));
                assert!(bad.iter().all(|r| r.protocol != p), "{p} bit {k}");
            }
        }
    }

    /// The full identifier never appears in a message: only its last two
    /// hex digits.
    #[test]
    fn identifier_masked() {
        use crate::ism::analyse::{Analysis, ModClass, Row};
        use crate::ism::bits::Bits;
        let mut a = Analysis::empty_for_tests(ModClass::Fsk);
        for (p, d) in frames() {
            a.symbol_us = us_of(p);
            a.rows = vec![Row { bits: Bits::from_bits(&tyre_chips(p, &d)), raw: None, preamble: 0 }];
            let mut o = Outcome::default();
            decode(&super::super::Input { time: 0.0, freq_hz: 433.92e6, truncated: false, a: &a }, &mut o);
            assert_eq!(o.messages.len(), 1, "{p}");
            assert!(o.remote);
            let m = &o.messages[0];
            assert_eq!(m.id, "…4B", "{p}");
            let all = format!("{} {:?} {} {:?}", m.id, m.fields, m.validation, m.raw);
            for full in ["1E2D3C4B", "2D3C4B", "3C4B", "4B3C2D", "4B3C"] {
                assert!(!all.to_uppercase().contains(full), "{p}: {all}");
            }
        }
    }
}
