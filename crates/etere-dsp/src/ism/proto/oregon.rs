//! Oregon Scientific sensors (format descriptions: comments of the rtl_433
//! oregon_scientific_v1 and oregon_scientific decoders).
//!
//! v1: OOK Manchester, bit 2930 us, 12 preamble bits, a sync of 4.2 ms gap,
//! 5.8 ms pulse, 5.2 ms gap, then 32 bits; each byte sent LSB first.
//! Nibbles: 0 identifier, 1 channel (bits 2-3) and two unknown bits, 2-4
//! temperature digits (tenths, units, tens), 5 flags (bit 3 battery low,
//! bit 1 negative), 6-7 checksum = sum of bytes 0-2 with end-around carry
//! (0 rejected).
//!
//! v2.1 / v3: OOK Manchester at 1024 Hz; v2.1 sends each bit twice (its
//! complement, then the bit) and the whole message twice, v3 sends the bits
//! once. A preamble of equal bits, a 4-bit sync, then nibbles sent LSB
//! first: 0-3 sensor type, 4 channel, 5-6 rolling code, 7 flags (bit 2
//! battery low), 8-10 temperature digits (tenths, units, tens), 11 sign
//! (bit 3), [12-13 humidity (units, tens)], then the checksum: the sum of
//! the nibbles before it, in two nibbles, low first. The Manchester
//! polarity of these versions is not stated in the descriptions: both are
//! tried, the sensor type and the checksum decide.

use super::{Input, Outcome};
use crate::ism::analyse::LineCode;

pub const NAME_V1: &str = "Oregon Scientific v1";
pub const NAME_V21: &str = "Oregon Scientific v2.1";
pub const NAME_V3: &str = "Oregon Scientific v3";

/// v1 reading from 32 bits (transmission order).
pub struct V1 {
    pub id: u8,
    pub channel: u8,
    pub temp_c: f32,
    pub battery_low: bool,
}

pub fn parse_v1(bits: &[u8]) -> Option<V1> {
    if bits.len() != 32 {
        return None;
    }
    // Bytes LSB first.
    let b: Vec<u8> = (0..4).map(|k| (0..8).fold(0u8, |a, i| a | (bits[8 * k + i] << i))).collect();
    if b.iter().all(|&x| x == 0xFF) || b[3] == 0 {
        return None;
    }
    let s = b[0] as u16 + b[1] as u16 + b[2] as u16;
    if ((s & 0xFF) + (s >> 8)) as u8 != b[3] {
        return None;
    }
    let n = |i: usize| if i.is_multiple_of(2) { b[i / 2] & 15 } else { b[i / 2] >> 4 };
    if n(2) > 9 || n(3) > 9 || n(4) > 9 {
        return None;
    }
    let mut t = n(4) as f32 * 10.0 + n(3) as f32 + n(2) as f32 / 10.0;
    if n(5) & 2 != 0 {
        t = -t;
    }
    Some(V1 { id: n(0), channel: ((n(1) >> 2) & 3) + 1, temp_c: t, battery_low: n(5) & 8 != 0 })
}

/// v1 data from the timeline: after the sync pulse (longer than 3.3 half
/// bits) the gap is 5.2 ms when the first bit is 1, a half bit more when it
/// is 0; the half bits then follow from the durations. Pulses come out
/// longer than the gaps by a constant (set by the slicing level), taken
/// from the short pulse and gap clusters.
pub fn v1_from_timeline(a: &crate::ism::analyse::Analysis) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let (Some(p1), Some(g1)) = (a.pulses.first(), a.gaps.first()) else { return out };
    let half = 0.5 * (p1.us + g1.us);
    let w = 0.5 * (p1.us - g1.us);
    if !(1000.0..2000.0).contains(&half) {
        return out;
    }
    let tl = &a.timeline;
    for (i, &d) in tl.iter().enumerate() {
        if d <= 0 || (d as f32 - w) < 3.3 * half || i + 1 >= tl.len() {
            continue;
        }
        let gap = -tl[i + 1] as f32 + w;
        let extra = ((gap - 5200.0) / half).round();
        if !(0.0..=1.0).contains(&extra) {
            continue;
        }
        let mut h: Vec<u8> = vec![0; extra as usize];
        for &x in &tl[i + 2..] {
            let len = if x > 0 { x as f32 - w } else { -x as f32 + w };
            let k = (len / half).round().max(1.0) as usize;
            if k > 2 {
                break;
            }
            h.extend(std::iter::repeat_n((x > 0) as u8, k));
        }
        // A trailing 1 ends with its low half, which merges with the silence after the burst.
        if h.len() % 2 == 1 {
            h.push(0);
        }
        let bits: Vec<u8> = h.chunks(2).take_while(|c| c[0] != c[1]).map(|c| c[0]).collect();
        if bits.len() >= 32 {
            out.push(bits[..32].to_vec());
        }
    }
    out
}

pub fn decode_v1(inp: &Input, o: &mut Outcome) {
    if inp.a.class != crate::ism::analyse::ModClass::Ook {
        return;
    }
    for bits in v1_from_timeline(inp.a) {
        if let Some(r) = parse_v1(&bits) {
            push_v1(inp, o, r);
            return;
        }
    }
    if inp.a.code != LineCode::Manchester {
        return;
    }
    for row in &inp.a.rows {
        let v = row.bits.to_vec();
        if v.len() < 32 || v.len() > 40 {
            continue;
        }
        let at = if v.len() == 32 { vec![0] } else { vec![v.len() - 32, 0] };
        for s in at {
            if let Some(r) = parse_v1(&v[s..s + 32]) {
                push_v1(inp, o, r);
                break;
            }
        }
    }
}

fn push_v1(inp: &Input, o: &mut Outcome, r: V1) {
    let f = vec![
        ("channel", r.channel.to_string()),
        ("temperature", format!("{:.1} °C", r.temp_c)),
        ("battery", if r.battery_low { "low" } else { "ok" }.into()),
    ];
    o.messages.push(inp.message(NAME_V1, false, format!("{:X}", r.id), f, "checksum".into()));
}

/// Known sensor types: (type, mask, model, checksum position in nibbles, humidity).
const TYPES: &[(u16, u16, &str, usize, bool)] = &[
    (0x1D20, 0xFFFF, "THGR122N/THGR228N", 15, true),
    (0xEC40, 0xFFFF, "THN132N", 12, false),
    (0xF024, 0xF0FF, "THGR810", 15, true),
];

/// A v2.1/v3 reading.
#[derive(Debug, PartialEq)]
pub struct V2 {
    pub model: &'static str,
    pub channel: u8,
    pub rolling: u8,
    pub temp_c: f32,
    pub humidity: Option<u8>,
    pub battery_low: bool,
}

/// Parses the data bits (after any un-doubling) of a v2.1/v3 message.
pub fn parse_v2(d: &[u8]) -> Option<V2> {
    // Preamble: a run of >= 12 equal bits; the sync nibble follows it.
    let mut i = 0;
    while i < d.len() {
        let mut j = i;
        while j < d.len() && d[j] == d[i] {
            j += 1;
        }
        if j - i >= 12 {
            // The first sync bit may equal the preamble bits (and be part of the run).
            for s in [j + 4, j + 3] {
                if let Some(r) = nibbles_at(d, s) {
                    return Some(r);
                }
            }
        }
        i = j.max(i + 1);
    }
    None
}

fn nibbles_at(d: &[u8], s: usize) -> Option<V2> {
    let nib = |k: usize| -> Option<u8> {
        let a = s + 4 * k;
        (a + 4 <= d.len()).then(|| d[a] | d[a + 1] << 1 | d[a + 2] << 2 | d[a + 3] << 3)
    };
    let ty = (0..4).try_fold(0u16, |a, k| Some((a << 4) | nib(k)? as u16))?;
    let &(_, _, model, cpos, hum) = TYPES.iter().find(|t| ty & t.1 == t.0)?;
    let n: Vec<u8> = (0..cpos + 2).map(nib).collect::<Option<Vec<u8>>>()?;
    let sum: u32 = n[..cpos].iter().map(|&x| x as u32).sum();
    if (sum & 0xFF) as u8 != n[cpos] | (n[cpos + 1] << 4) {
        return None;
    }
    if n[8] > 9 || n[9] > 9 || n[10] > 9 {
        return None;
    }
    let mut t = n[10] as f32 * 10.0 + n[9] as f32 + n[8] as f32 / 10.0;
    if n[11] & 8 != 0 {
        t = -t;
    }
    let humidity = if hum {
        if n[12] > 9 || n[13] > 9 {
            return None;
        }
        Some(n[13] * 10 + n[12])
    } else {
        None
    };
    let channel = match n[4] {
        4 => 3,
        c => c,
    };
    Some(V2 { model, channel, rolling: n[5] << 4 | n[6], temp_c: t, humidity, battery_low: n[7] & 4 != 0 })
}

/// v2.1 un-doubling: the phase where the pairs are complementary over the
/// longest stretch; the second bit of each pair.
pub fn undouble(m: &[u8]) -> Vec<u8> {
    let mut best: (usize, Vec<u8>) = (0, Vec::new());
    for ph in 0..2 {
        let mut cur: Vec<u8> = Vec::new();
        let mut k = ph;
        while k + 1 < m.len() {
            if m[k] != m[k + 1] {
                cur.push(m[k + 1]);
            } else {
                if cur.len() > best.0 {
                    best = (cur.len(), cur.clone());
                }
                cur.clear();
            }
            k += 2;
        }
        if cur.len() > best.0 {
            best = (cur.len(), cur);
        }
    }
    best.1
}

pub fn decode_v2_v3(inp: &Input, o: &mut Outcome) {
    if inp.a.code != LineCode::Manchester {
        return;
    }
    for row in &inp.a.rows {
        if row.bits.len() < 60 {
            continue;
        }
        let m = row.bits.to_vec();
        for inv in [false, true] {
            let m: Vec<u8> = if inv { m.iter().map(|&x| 1 - x).collect() } else { m.clone() };
            let mut found = None;
            if let Some(r) = parse_v2(&undouble(&m)) {
                found = Some((NAME_V21, r));
            } else if let Some(r) = parse_v2(&m) {
                found = Some((NAME_V3, r));
            }
            if let Some((name, r)) = found {
                let mut f = vec![
                    ("model", r.model.to_string()),
                    ("channel", r.channel.to_string()),
                    ("temperature", format!("{:.1} °C", r.temp_c)),
                ];
                if let Some(h) = r.humidity {
                    f.push(("humidity", format!("{h} %")));
                }
                f.push(("battery", if r.battery_low { "low" } else { "ok" }.into()));
                o.messages.push(inp.message(name, true, format!("{:02X}", r.rolling), f, "checksum".into()));
                break;
            }
        }
    }
}
