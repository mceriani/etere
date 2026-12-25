//! FLEX transmitter for the tests: invented numbers and texts.

use super::page::Body;
use super::rx::{sync_word, Mode, BLOCKS, FRAME_S, MODES, WORDS};
use super::word::{encode, groups};
use num_complex::Complex32;
use std::f64::consts::PI;

const NUMERIC: &[u8; 16] = b"0123456789?U -][";

/// Sets the 4-bit check (the low bits) of a word.
pub fn checked(v: u32) -> u32 {
    let v = v & !15;
    let s: u32 = (1..6).map(|k| v >> (4 * k) & 15).sum();
    v | (15u32.wrapping_sub(s) & 15)
}

/// The words of the address `number`.
pub fn address(number: u64) -> Vec<u32> {
    let w = 32_768;
    let v = match number {
        0..=1_933_312 => vec![number + w],
        1_933_313..=1_075_843_072 => {
            let x = number - 2_068_481;
            vec![x % w + 1, 2_097_151 - x / w]
        }
        1_075_843_073..=3_223_326_720 => {
            let x = number - 2_068_481;
            vec![x % w + 1, x / w + 1_933_312]
        }
        _ => {
            let x = number - 2_068_479;
            vec![x % w + 2_064_383, x / w + 1_867_776]
        }
    };
    v.into_iter().map(|v| v as u32).collect()
}

/// A message to send: vector type, high bits of the vector, words.
#[derive(Clone)]
pub struct Item {
    kind: u32,
    high: u32,
    words: Vec<u32>,
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks(21).map(|c| c.iter().enumerate().fold(0, |a, (k, &b)| a | (b as u32) << k)).collect()
}

fn push(b: &mut Vec<u8>, v: u32, n: u32) {
    b.extend((0..n).map(|k| (v >> k & 1) as u8));
}

fn long(kind: u32, head: u32, body: Vec<u32>, mask: u32) -> Item {
    let k = !(groups(head) + body.iter().map(|&w| groups(w)).sum::<u32>()) & mask;
    let words: Vec<u32> = std::iter::once(head | k).chain(body).collect();
    Item { kind, high: (words.len() as u32) << 14, words }
}

pub fn signature(s: &str) -> u32 {
    !s.bytes().map(|c| c as u32).sum::<u32>() & 127
}

/// One fragment of text (`index` 3: the first, with its signature).
pub fn text(s: &str, index: u32, more: bool, message: u32, sign: u32) -> Item {
    let mut b = Vec::new();
    if index == 3 {
        push(&mut b, sign, 7);
    }
    s.bytes().for_each(|c| push(&mut b, c as u32, 7));
    while !b.len().is_multiple_of(21) {
        push(&mut b, 3, 7);
    }
    long(5, (more as u32) << 10 | index << 11 | message << 13, words(&b), 1023)
}

pub fn whole(s: &str) -> Item {
    text(s, 3, false, 0, signature(s))
}

pub fn secure(chars: usize) -> Item {
    long(0, 3 << 11, words(&vec![1; chars.div_ceil(3) * 21]), 1023)
}

/// Bits in fours, blocking length 1.
pub fn binary(nibbles: &[u8]) -> Item {
    let mut b = Vec::new();
    nibbles.iter().for_each(|&n| push(&mut b, n as u32, 4));
    let sum: u32 = nibbles.chunks(2).map(|c| c[0] as u32 | (c.get(1).copied().unwrap_or(0) as u32) << 4).sum();
    let fill = 1 - b[b.len() - 1];
    b.push(fill);
    while !b.len().is_multiple_of(21) {
        b.push(fill);
    }
    let mut w = vec![1 << 4 | (!sum & 255) << 13];
    w.extend(words(&b));
    long(6, 3 << 13, w, 4095)
}

/// A number: vector type 3, 4 or (with a message number) 7.
pub fn numeric(s: &str, kind: u32) -> Item {
    let mut b = vec![0, 0];
    if kind == 7 {
        push(&mut b, 33, 6);
        push(&mut b, 1, 2);
    }
    let code = |c: u8| NUMERIC.iter().position(|&n| n == c).expect("numeric character") as u32;
    s.bytes().for_each(|c| push(&mut b, code(c), 4));
    while !b.len().is_multiple_of(21) {
        if 21 - b.len() % 21 >= 4 { push(&mut b, 12, 4) } else { b.push(0) }
    }
    let mut w = words(&b);
    let q = w.iter().map(|&w| groups(w)).sum::<u32>() & 255;
    let q = !((q & 63) + (q >> 6)) & 63;
    w[0] |= q >> 4;
    Item { kind, high: (w.len() as u32 - 1) << 14 | (q & 15) << 17, words: w }
}

/// A message held in the vector: `d` above the type; `extra`: the second
/// vector word of a long address.
pub fn held(kind: u32, d: u32, extra: u32) -> Item {
    Item { kind, high: d << 7, words: vec![extra] }
}

/// The short numeric page of at most three characters (eight on a long
/// address).
pub fn short(s: &str) -> Item {
    let v: Vec<u32> = (0..8).map(|k| s.as_bytes().get(k).map_or(12, |&c| NUMERIC.iter().position(|&n| n == c).expect("numeric character") as u32)).collect();
    let join = |v: &[u32]| v.iter().enumerate().fold(0, |a, (k, &x)| a | x << (4 * k));
    held(2, join(&v[..3]) << 2, join(&v[3..]))
}

/// The words of one phase.
pub fn phase(info: &[(u32, u32)], items: &[(u64, Item)]) -> Vec<u32> {
    let ads: Vec<Vec<u32>> = items.iter().map(|i| address(i.0)).collect();
    let n: usize = ads.iter().map(Vec::len).sum();
    let vectors = 1 + info.len() + n;
    let mut place = vectors + n;
    let (mut v, mut m) = (Vec::new(), Vec::new());
    for ((_, it), a) in items.iter().zip(&ads) {
        let in_vector = matches!(it.kind, 1 | 2);
        v.push(checked(it.kind << 4 | it.high | if in_vector { 0 } else { (place as u32) << 7 }));
        let rest = if a.len() == 2 {
            v.push(it.words[0]);
            &it.words[1..]
        } else {
            &it.words[..]
        };
        if !in_vector {
            m.extend_from_slice(rest);
            place += rest.len();
        }
    }
    let mut w = vec![checked((info.len() as u32) << 8 | (vectors as u32) << 10)];
    w.extend(info.iter().map(|&(f, s)| checked(f << 4 | s << 7)));
    w.extend(ads.into_iter().flatten());
    w.extend(v);
    w.extend(m);
    assert!(w.len() <= WORDS && vectors < 64, "{}", w.len());
    w
}

/// The symbols of a frame, (level, seconds); `phases` in the order the mode
/// carries them.
pub fn frame(mode: Mode, cycle: u32, number: u32, repeat: bool, phases: &[Vec<u32>]) -> Vec<(f32, f64)> {
    let code = MODES.iter().find(|m| m.1 == mode).expect("mode").0;
    let (slow, fast) = (1.0 / 1600.0, 1.0 / mode.rate as f64);
    let sign = |b: bool| if b { 1.0f32 } else { -1.0 };
    let sync = sync_word(code);
    let mut out: Vec<(f32, f64)> = (0..112).rev().map(|k| (sign(sync >> k & 1 != 0), slow)).collect();
    let info = encode(checked(cycle << 4 | number << 8 | (repeat as u32) << 16));
    out.extend((0..32).rev().map(|k| (sign(info >> k & 1 != 0), slow)));
    // Sync 2: only alternation here.
    out.extend((0..mode.rate / 40).map(|k| (sign(k % 2 == 0), fast)));
    let sent = |p: usize, k: usize| encode(phases[p].get(k).copied().unwrap_or(if k % 2 == 1 { 0x1F_FFFF } else { 0 }));
    for b in 0..BLOCKS {
        for c in 0..32 {
            for r in 0..8 {
                let bit = |p: usize| sent(p, b * 8 + r) >> (31 - c) & 1 != 0;
                let four = |a: usize| sign(bit(a)) * if bit(a + 1) { 1.0 / 3.0 } else { 1.0 };
                match (mode.rate, mode.levels) {
                    (1600, 2) => out.push((sign(bit(0)), fast)),
                    (3200, 2) => out.extend([(sign(bit(0)), fast), (sign(bit(1)), fast)]),
                    (1600, _) => out.push((four(0), fast)),
                    _ => out.extend([(four(0), fast), (four(2), fast)]),
                }
            }
        }
    }
    out
}

/// A transmission: frames at their starts (s), on the air.
pub struct Air {
    pub fs: f64,
    pub offset_hz: f64,
    pub inverted: bool,
    pub ppm: f64,
    /// Signal to noise ratio in 12.5 kHz, dB.
    pub snr_db: Option<f64>,
    pub seed: u64,
}

pub fn modulate(air: &Air, frames: &[(f64, Vec<(f32, f64)>)]) -> Vec<Complex32> {
    let end = frames.iter().map(|f| f.0).fold(0.0, f64::max) + FRAME_S + 0.3;
    let n = (end * air.fs) as usize;
    let mut level = vec![None; n];
    for (start, symbols) in frames {
        let mut t = *start;
        for &(l, d) in symbols {
            let u = t + d * (1.0 + air.ppm * 1e-6);
            for v in &mut level[(t * air.fs).ceil() as usize..(u * air.fs).ceil() as usize] {
                *v = Some(l);
            }
            t = u;
        }
    }
    let side = if air.inverted { -1.0 } else { 1.0 };
    let mut ph = 0.0f64;
    let mut x: Vec<Complex32> = level
        .iter()
        .map(|l| match l {
            Some(l) => {
                ph += 2.0 * PI * (side * *l as f64 * 4800.0 + air.offset_hz) / air.fs;
                Complex32::new(ph.cos() as f32, ph.sin() as f32)
            }
            None => Complex32::new(0.0, 0.0),
        })
        .collect();
    if let Some(s) = air.snr_db {
        let sigma = (10f64.powf(-s / 10.0) * air.fs / 12_500.0 / 2.0).sqrt();
        let mut rng = crate::data::testutil::Rng(air.seed | 1);
        for v in &mut x {
            *v += Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32);
        }
    }
    x
}

/// Pages of a list of events, as (number, body, incomplete).
pub fn pages(ev: &[crate::data::DataEvent]) -> Vec<(u64, Body, bool)> {
    ev.iter()
        .filter_map(|e| match &e.message {
            crate::data::Message::Flex(super::FlexMessage::Page { number, body, incomplete, .. }) => Some((*number, body.clone(), *incomplete)),
            _ => None,
        })
        .collect()
}
