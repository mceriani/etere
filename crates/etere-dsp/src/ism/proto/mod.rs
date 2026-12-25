//! Device formats on top of the generic burst analysis: each decoder reads
//! the bits (FSK rows, OOK Manchester rows) or the pulse/gap timeline of a
//! burst and returns messages that passed their validation (CRC, checksum,
//! or identical repeats inside the same train for formats without one).
//!
//! Remote controls (fixed and rolling code) are only typed: their code is
//! never shown in full, only a short identifier (the last two hex digits).
//! Tyre pressure sensors identify a vehicle, meters a household: the same
//! short identifier (meters: the last two digits).

pub mod cc1101;
pub mod ev1527;
pub mod fineoffset;
pub mod jack;
pub mod keeloq;
pub mod lacrosse;
pub mod misc;
pub mod nexus;
pub mod oregon;
pub mod tpms;
pub mod wmbus;

use super::analyse::Analysis;
use super::bits::Bits;

/// One decoded message.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// Start of the burst carrying it (s from the start of the stream).
    pub time: f64,
    pub freq_hz: f64,
    pub protocol: &'static str,
    /// The decoder was only ever tried on synthetic signals.
    pub synthetic_only: bool,
    /// Device identifier (short identifier for remote controls).
    pub id: String,
    /// Fields with their units, in the order they are shown.
    pub fields: Vec<(&'static str, String)>,
    /// How the message was validated.
    pub validation: String,
    /// Signal over noise of the burst (dB).
    pub level_db: f32,
    /// The validated frame, when the fields do not show all of it: two
    /// messages are repeats only if these bytes are equal too.
    pub raw: Vec<u8>,
}

/// The protocols, with "tried on real signals" (false = synthetic only).
pub const PROTOCOLS: &[(&str, bool)] = &[
    (oregon::NAME_V1, true),
    (jack::NAME, true),
    (cc1101::NAME, true),
    (keeloq::NAME, true),
    (misc::CARRIER, true),
    (misc::LORA, false),
    (oregon::NAME_V21, false),
    (oregon::NAME_V3, false),
    (nexus::NAME, false),
    (lacrosse::NAME, false),
    (fineoffset::NAME_WH2, false),
    (fineoffset::NAME_WH1080, false),
    (wmbus::NAME_T1, false),
    (wmbus::NAME_C1, false),
    (ev1527::NAME, false),
    (tpms::NAME_PSA, false),
    (tpms::NAME_RENAULT, false),
    (tpms::NAME_HYUNDAI, false),
    (tpms::NAME_TOYOTA, true),
    (tpms::NAME_BMW, false),
    (tpms::NAME_FORD, false),
    (wmbus::NAME_N, super::nmode::PROVEN),
];

/// What the decoders made of one burst.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub messages: Vec<Message>,
    /// The burst is (part of) a remote control code: its bits must be masked.
    pub remote: bool,
    /// A label for bursts that are recognised but give no message.
    pub label: Option<&'static str>,
}

/// The burst as the decoders see it.
pub struct Input<'a> {
    pub time: f64,
    pub freq_hz: f64,
    pub truncated: bool,
    pub a: &'a Analysis,
}

impl Input<'_> {
    fn message(&self, protocol: &'static str, synthetic_only: bool, id: String, fields: Vec<(&'static str, String)>, validation: String) -> Message {
        Message { time: self.time, freq_hz: self.freq_hz, protocol, synthetic_only, id, fields, validation, level_db: self.a.level_db, raw: Vec::new() }
    }
}

/// The decoders, with the state that spans bursts.
#[derive(Default)]
pub struct Decoders {
    keeloq: keeloq::Trains,
    jack: jack::Recent,
}

impl Decoders {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn decode(&mut self, inp: &Input) -> Outcome {
        let mut o = Outcome::default();
        let a = inp.a;
        use super::analyse::ModClass;
        match a.class {
            ModClass::Fsk => {
                jack::decode(inp, &mut self.jack, &mut o);
                cc1101::decode(inp, &mut o);
                lacrosse::decode(inp, &mut o);
                wmbus::decode(inp, &mut o);
                tpms::decode(inp, &mut o);
            }
            ModClass::Ook => {
                oregon::decode_v1(inp, &mut o);
                oregon::decode_v2_v3(inp, &mut o);
                keeloq::decode(inp, &mut self.keeloq, &mut o);
                ev1527::decode(inp, &mut o);
                nexus::decode(inp, &mut o);
                fineoffset::decode(inp, &mut o);
            }
            ModClass::Carrier => misc::carrier(inp, &mut o),
            ModClass::Chirp => misc::lora(inp, &mut o),
            ModClass::Other => {}
        }
        dedup(&mut o.messages);
        o
    }
}

/// Identical messages of one burst (repeats) become one, with the count.
fn dedup(m: &mut Vec<Message>) {
    let mut out: Vec<(Message, usize)> = Vec::new();
    for x in m.drain(..) {
        match out.iter_mut().find(|(y, _)| y.protocol == x.protocol && y.id == x.id && y.fields == x.fields && y.raw == x.raw) {
            Some((_, c)) => *c += 1,
            None => out.push((x, 1)),
        }
    }
    for (mut x, c) in out {
        if c > 1 {
            x.validation += &format!(", sent {c} times in the burst");
        }
        m.push(x);
    }
}

/// CRC-16, MSB first, no reflection.
pub fn crc16(data: &[u8], poly: u16, init: u16) -> u16 {
    let mut c = init;
    for &b in data {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ poly } else { c << 1 };
        }
    }
    c
}

/// CRC-8, MSB first, no reflection.
pub fn crc8(data: &[u8], poly: u8, init: u8) -> u8 {
    let mut c = init;
    for &b in data {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 { (c << 1) ^ poly } else { c << 1 };
        }
    }
    c
}

/// Whole bytes of `bits` from bit `start` (MSB first).
pub fn bytes_from(bits: &Bits, start: usize) -> Vec<u8> {
    let n = bits.len().saturating_sub(start) / 8;
    (0..n).map(|k| bits.value(start + 8 * k, 8).expect("in range") as u8).collect()
}

/// Positions of every occurrence of the `n`-bit pattern `p` in `bits`.
pub fn find_all(bits: &Bits, p: u64, n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if bits.len() < n {
        return out;
    }
    let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let mut w = 0u64;
    for i in 0..bits.len() {
        w = ((w << 1) | bits.bit(i) as u64) & mask;
        if i + 1 >= n && w == p {
            out.push(i + 1 - n);
        }
    }
    out
}

/// Hex of a byte slice, upper case.
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02X}")).collect()
}

/// Splits an OOK timeline (us, + pulse, - gap) into (pulse, following gap)
/// pairs; the last pulse gets a gap of 0.
pub fn pairs(tl: &[i32]) -> Vec<(f32, f32)> {
    let mut out: Vec<(f32, f32)> = Vec::new();
    for &d in tl {
        if d > 0 {
            out.push((d as f32, 0.0));
        } else if let Some(l) = out.last_mut() {
            l.1 += -d as f32;
        }
    }
    out
}

/// Removes glitches from an OOK timeline: a pulse or gap shorter than
/// a quarter of the median pulse is merged, with the next element, into the
/// previous one.
pub fn deglitched(tl: &[i32]) -> Vec<i32> {
    let mut pw: Vec<f32> = tl.iter().filter(|&&d| d > 0).map(|&d| d as f32).collect();
    let min = 0.25 * median(&mut pw);
    let mut out: Vec<i32> = Vec::with_capacity(tl.len());
    let mut i = 0;
    while i < tl.len() {
        let d = tl[i];
        if (d.unsigned_abs() as f32) < min && i + 1 < tl.len() {
            if let Some(l) = out.last_mut() {
                *l += l.signum() * (d.abs() + tl[i + 1].abs());
                i += 2;
                continue;
            }
        }
        out.push(d);
        i += 1;
    }
    out
}

/// Splits pairs into rows at the gaps longer than `sep` us (the gap that
/// ends a row is kept on its last pair).
pub fn rows_of(p: &[(f32, f32)], sep: f32) -> Vec<&[(f32, f32)]> {
    let mut out = Vec::new();
    let mut s = 0;
    for (i, x) in p.iter().enumerate() {
        if x.1 > sep || i + 1 == p.len() {
            out.push(&p[s..=i]);
            s = i + 1;
        }
    }
    out
}

/// Median of a sample (0 if empty).
pub fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let m = v.len() / 2;
    *v.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
}

/// Two-level split of durations: (short mean, long mean, threshold), when
/// the two groups are apart by at least `ratio`.
pub fn two_widths(v: &[f32], ratio: f32) -> Option<(f32, f32, f32)> {
    if v.len() < 4 {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    // Largest jump between consecutive sorted values.
    let (mut best, mut at) = (0.0f32, 0);
    for i in 1..s.len() {
        let r = s[i] / s[i - 1].max(1.0);
        if r > best {
            best = r;
            at = i;
        }
    }
    if best < 1.2 {
        return None;
    }
    let lo = s[..at].iter().sum::<f32>() / at as f32;
    let hi = s[at..].iter().sum::<f32>() / (s.len() - at) as f32;
    (hi >= ratio * lo).then_some((lo, hi, (lo * hi).sqrt()))
}

/// The last two hex digits of a code, as shown for remote controls.
pub fn short_id(v: u64) -> String {
    format!("…{:02X}", v & 0xFF)
}

/// Masks a bit string except for its last two hex digits (remote controls).
pub fn masked(b: &Bits) -> String {
    let h = b.hex();
    let keep = h.len().min(2);
    format!("{{{}}}{}{}", b.len(), "x".repeat(h.len() - keep), &h[h.len() - keep..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crcs() {
        // CRC-16/UMTS (BUYPASS) and CRC-16/EN-13757 check values on "123456789".
        assert_eq!(crc16(b"123456789", 0x8005, 0), 0xFEE8);
        assert_eq!(crc16(b"123456789", 0x3D65, 0) ^ 0xFFFF, 0xC2B7);
        // CRC-8/NRSC-5 (poly 0x31, init 0xFF).
        assert_eq!(crc8(b"123456789", 0x31, 0xFF), 0xF7);
        assert_eq!(masked(&Bits::from_bits(&[1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1])), "{12}x3D");
    }
}
