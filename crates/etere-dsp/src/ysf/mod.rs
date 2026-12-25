//! YSF ("Yaesu System Fusion", C4FM amateur digital voice): recognition of
//! the transmissions on the tuned channel, who is talking (call sign data)
//! and the voice bits of the common mode ("DN", V/D mode type 2). Nothing in
//! this system is encrypted.
//!
//! # Format (Yaesu "System Fusion" air interface text, sections 4.1-4.7 and
//! appendices A-B)
//!
//! C4FM, 4800 symbols/s, dibit 00 = +1, 01 = +3, 10 = -1, 11 = -3 (the
//! DMR mapping, [`crate::fsk4::dibit_level`]); outer deviation +-2700 Hz
//! ("wide") or half of it ("narrow", FICH bit Dev). Frames of 960 bits
//! (100 ms): frame sync `D471C9634D` (40 bits), FICH (200 bits), payload
//! (720 bits). A transmission is a header frame (FICH FI = 00), the
//! communication frames (FI = 01) and a terminator frame (FI = 10).
//!
//! * FICH: 32 bits (FI 2, CS 2, CM 2, BN 2, BT 2, FN 3, FT 3, reserved 1,
//!   Dev 1, MR 3, VoIP 1, DT 2, SQL 1, SC 7, most significant first), CRC-16
//!   (x^16 + x^12 + x^5 + 1, register zero, result inverted, sent most
//!   significant first), four extended Golay (24,12) words (appendix A: the
//!   code of [`crate::dmr::fec::golay24_encode`], checked against the rows
//!   of the appendix in the tests), 4 zero tail bits, the convolutional
//!   code rate 1/2 K = 5 (G1 = 1 + D^3 + D^4, G2 = 1 + D + D^2 + D^4, G1
//!   first: the code of NXDN, [`crate::nx::conv`]), 100 dibits written in
//!   rows of 5 and read by columns (S0 S5 S10 ... S95 S1 ...).
//! * DCH unit: 20 bytes (10 in V/D mode type 2), whitened with the PN(9,5)
//!   sequence (register S08..S00 = 111001001, a(n+9) = a(n) xor a(n+4),
//!   output S00, restarted for every unit: first bytes 0x93 0xD7 0x51),
//!   CRC-16 as above on the whitened bits, 4 tail bits, the same
//!   convolutional code, dibits in rows of 9 (5) by 20 rows, read by
//!   columns; spread over the five DCH slots of the frame.
//! * V/D mode type 2 voice (per 20 ms): 49 voice bits; the first 27 sent
//!   three times each, then the other 22, then one 0 (104 bits); whitened
//!   with the same sequence from its start; written in rows of 26 bits (4
//!   rows) and read by columns (S0 S26 S52 S78 S1 ...): 72 bits in VCH and 32
//!   in VeCH, contiguous. Majority vote on the triples; no other protection.
//! * Payload layouts (section 4.2-4.4): header, terminator and Data FR
//!   communication frames: 5 x (DCH-1 72 bits, DCH-2 72 bits); V/D type 1:
//!   5 x (DCH 72, VCH 72); V/D type 2: 5 x (DCH 40, VCH 72, VeCH 32); Voice
//!   FR: 5 x VCH 144, except its first communication frame after the header
//!   (FN = 0, FT = 1: DCH 5 x 72, 72 reserved, VCH 144 x 2).
//! * Call sign data (10 ASCII bytes each, padded with spaces): header and
//!   terminator carry CSD1 (destination, source) in DCH-1 and CSD2
//!   (downlink, uplink) in DCH-2. Communication frames by FN: V/D type 2:
//!   0 destination, 1 source, 2 downlink, 3 uplink, 4 Rem1+Rem2, 5
//!   Rem3+Rem4, 6-7 data; V/D type 1: 0 CSD1, 1 CSD2, 2 CSD3 (Rem1-4), then
//!   data; Data FR (two units per frame, table 4-5): 0 CSD1 + CSD2, 1 CSD3 +
//!   DT1, then data; Voice FR: CSD3 in the first communication frame only.
//!
//! A value is shown only when its unit's CRC-16 is valid (and its Viterbi
//! decoder corrected at most [`MAX_CORRECTED_PER_8`] bits in 8): nothing is
//! read from a unit that fails, and nothing is guessed. The contents of the
//! data units (position and similar) are not public: they are counted and
//! printed in hexadecimal by the command line, not interpreted.

pub mod decoder;
pub mod synth;

use crate::dmr::fec::{golay24_decode, golay24_encode};
use crate::nx::conv;

pub use decoder::{EndReason, YsfDecoder, YsfEvent, YsfStats};

pub const SYMBOL_RATE: f64 = 4800.0;
pub const BIT_RATE: f64 = 9600.0;
pub const FRAME_BITS: usize = 960;
pub const FRAME_SYMBOLS: usize = 480;
/// Frame sync, 40 bits (20 symbols).
pub const SYNC: u64 = 0xD4_71C9_634D;
pub const SYNC_BITS: usize = 40;
pub const SYNC_SYMBOLS: usize = 20;
pub const FICH_BITS: usize = 200;
pub const PAYLOAD_BITS: usize = 720;
/// First payload bit of the frame.
pub const PAYLOAD_START: usize = SYNC_BITS + FICH_BITS;
/// Outer (+-3) deviation, Hz: wide; narrow is half.
pub const WIDE_OUTER_HZ: f64 = 2700.0;
pub const NARROW_OUTER_HZ: f64 = 1350.0;
/// A DCH unit decoded with more corrected bits than this per 8 coded bits
/// is not accepted even with a valid CRC.
pub const MAX_CORRECTED_PER_8: usize = 1;

/// The amateur bands where YSF is searched in automatic mode: those of
/// D-STAR (144-146, 430-440, 1240-1300 MHz).
pub fn in_band(hz: f64) -> bool {
    crate::dstar::in_band(hz)
}

// ------------------------------------------------------------------ CRC, PN

/// CRC-16 of `bits` (0/1, most significant first): x^16 + x^12 + x^5 + 1,
/// register zero at the start, the result inverted.
pub fn crc16(bits: &[u8]) -> u16 {
    let mut reg = 0u16;
    for &b in bits {
        let fb = (b as u16 & 1) ^ (reg >> 15);
        reg <<= 1;
        if fb == 1 {
            reg ^= 0x1021;
        }
    }
    !reg
}

/// The PN(9,5) whitening sequence (figure 4-28): bits, the first output
/// first. 160 bits cover the longest unit (20 bytes) and the 104 voice bits.
pub const WHITENING: [u8; 160] = pn9();

const fn pn9() -> [u8; 160] {
    // S08..S00 = 1 1 1 0 0 1 0 0 1; bit k of `reg` is S0k = a(k).
    let mut reg: u16 = 0b1_1100_1001;
    let mut out = [0u8; 160];
    let mut i = 0;
    while i < 160 {
        let a = reg & 1;
        out[i] = a as u8;
        let fb = a ^ (reg >> 4 & 1);
        reg = reg >> 1 | fb << 8;
        i += 1;
    }
    out
}

/// The whitening sequence as bytes (first bit = most significant).
pub fn whitening_bytes(n: usize) -> Vec<u8> {
    WHITENING.chunks(8).take(n).map(|c| c.iter().fold(0u8, |v, &b| v << 1 | b)).collect()
}

fn byte_bits(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        for k in (0..8).rev() {
            out.push(b >> k & 1);
        }
    }
}

fn bits_bytes(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8).map(|c| c.iter().fold(0u8, |v, &b| v << 1 | (b & 1))).collect()
}

// ------------------------------------------------------------------ coding

/// Convolutional code + dibit interleaving (`rows` x `cols` dibits written
/// by rows, sent by columns) of `bits` (tail added here): air bits.
fn code_and_interleave(bits: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut x = bits.to_vec();
    x.extend([0, 0, 0, 0]);
    let coded = conv::encode(&x);
    debug_assert_eq!(coded.len(), 2 * rows * cols);
    let pairs: Vec<(u8, u8)> = coded.chunks(2).map(|p| (p[0], p[1])).collect();
    let tx = conv::interleave(&pairs, rows, cols);
    tx.into_iter().flat_map(|(a, b)| [a, b]).collect()
}

/// Inverse of [`code_and_interleave`] on soft values (positive = 1):
/// decoded bits (tail removed) and the coded positions corrected.
fn deinterleave_and_decode(soft: &[f32], rows: usize, cols: usize, pairs: &mut Vec<(f32, f32)>, flat: &mut Vec<f32>, dec: &mut Vec<u8>) -> u32 {
    let rx: Vec<(f32, f32)> = soft.chunks(2).map(|p| (p[0], p[1])).collect();
    conv::deinterleave(&rx, rows, cols, pairs);
    flat.clear();
    flat.extend(pairs.iter().flat_map(|p| [p.0, p.1]));
    let e = conv::viterbi(flat, dec);
    dec.truncate(dec.len().saturating_sub(4));
    e
}

// ------------------------------------------------------------------ FICH

/// Frame information channel (32 bits).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fich {
    /// Frame type: 0 header, 1 communication, 2 terminator, 3 test.
    pub fi: u8,
    /// Call sign information (2 = call signs 1, 2 and 3 assigned).
    pub cs: u8,
    /// Call mode: 0 group/CQ, 1 radio ID, 3 individual.
    pub cm: u8,
    pub bn: u8,
    pub bt: u8,
    /// Frame number and frame total (the cycle is FT + 1 frames).
    pub fn_: u8,
    pub ft: u8,
    /// The reserved bit (kept so that the word round-trips).
    pub rsv: bool,
    /// Narrow deviation.
    pub dev: bool,
    /// Message routing: 0 direct, 1 downlink (uplink not busy), 2 downlink
    /// (uplink busy), others reserved.
    pub mr: u8,
    /// Via the internet.
    pub voip: bool,
    /// Data type: 0 V/D type 1, 1 Data FR, 2 V/D type 2, 3 Voice FR.
    pub dt: u8,
    /// SQL type: false = squelch code enabled.
    pub sql: bool,
    /// Squelch code (0 = no value, 1-126, 127 = break-out code).
    pub sc: u8,
}

pub const FI_HEADER: u8 = 0;
pub const FI_COMM: u8 = 1;
pub const FI_TERM: u8 = 2;
pub const FI_TEST: u8 = 3;
pub const DT_VD1: u8 = 0;
pub const DT_DATA_FR: u8 = 1;
pub const DT_VD2: u8 = 2;
pub const DT_VOICE_FR: u8 = 3;

impl Fich {
    pub fn to_u32(self) -> u32 {
        (self.fi as u32 & 3) << 30
            | (self.cs as u32 & 3) << 28
            | (self.cm as u32 & 3) << 26
            | (self.bn as u32 & 3) << 24
            | (self.bt as u32 & 3) << 22
            | (self.fn_ as u32 & 7) << 19
            | (self.ft as u32 & 7) << 16
            | (self.rsv as u32) << 15
            | (self.dev as u32) << 14
            | (self.mr as u32 & 7) << 11
            | (self.voip as u32) << 10
            | (self.dt as u32 & 3) << 8
            | (self.sql as u32) << 7
            | (self.sc as u32 & 0x7F)
    }

    pub fn from_u32(v: u32) -> Fich {
        Fich {
            fi: (v >> 30 & 3) as u8,
            cs: (v >> 28 & 3) as u8,
            cm: (v >> 26 & 3) as u8,
            bn: (v >> 24 & 3) as u8,
            bt: (v >> 22 & 3) as u8,
            fn_: (v >> 19 & 7) as u8,
            ft: (v >> 16 & 7) as u8,
            rsv: v >> 15 & 1 == 1,
            dev: v >> 14 & 1 == 1,
            mr: (v >> 11 & 7) as u8,
            voip: v >> 10 & 1 == 1,
            dt: (v >> 8 & 3) as u8,
            sql: v >> 7 & 1 == 1,
            sc: (v & 0x7F) as u8,
        }
    }

    /// The payload layout of a frame with this FICH (`None`: test frame).
    pub fn layout(&self) -> Option<Layout> {
        Some(match (self.fi, self.dt) {
            (FI_HEADER | FI_TERM, _) => Layout::TwoDch,
            (FI_COMM, DT_VD1) => Layout::Vd1,
            (FI_COMM, DT_DATA_FR) => Layout::TwoDch,
            (FI_COMM, DT_VD2) => Layout::Vd2,
            (FI_COMM, _) if self.fn_ == 0 && self.ft == 1 => Layout::VoiceFrFirst,
            (FI_COMM, _) => Layout::VoiceFr,
            _ => return None,
        })
    }

    /// The radios' name of the mode.
    pub fn mode_text(&self) -> &'static str {
        match self.dt {
            DT_VD2 => "mode DN",
            DT_VOICE_FR => "mode VW",
            DT_DATA_FR => "mode data FR",
            _ => "mode V/D type 1",
        }
    }

    /// Route: "diretto", "tramite ripetitore [downlink]", "via internet";
    /// `None` for a reserved MR value.
    pub fn route_text(&self, downlink: Option<&str>) -> Option<String> {
        if self.voip {
            return Some("via internet".to_string());
        }
        match self.mr {
            0 => Some("direct".to_string()),
            1 | 2 => Some(match downlink {
                Some(d) => format!("via repeater {d}"),
                None => "via repeater".to_string(),
            }),
            _ => None,
        }
    }

    /// The squelch code, when the FICH says it is enabled and has a value.
    pub fn squelch_text(&self) -> Option<String> {
        match (self.sql, self.sc) {
            (false, 1..=126) => Some(format!("squelch code {}", self.sc)),
            (false, 127) => Some("squelch code break-out".to_string()),
            _ => None,
        }
    }
}

/// Air bits of a FICH (200).
pub fn fich_encode(f: &Fich) -> Vec<u8> {
    let mut bits = Vec::with_capacity(48);
    conv::push_bits(f.to_u32() as u64, 32, &mut bits);
    let c = crc16(&bits);
    conv::push_bits(c as u64, 16, &mut bits);
    let mut g = Vec::with_capacity(96);
    for w in bits.chunks(12) {
        conv::push_bits(golay24_encode(conv::value(w) as u16) as u64, 24, &mut g);
    }
    code_and_interleave(&g, 20, 5)
}

/// Scratch buffers of the decoders.
#[derive(Default)]
pub struct Scratch {
    pairs: Vec<(f32, f32)>,
    flat: Vec<f32>,
    dec: Vec<u8>,
    bits: Vec<u8>,
}

/// A FICH from its 200 soft air values (positive = 1): the word with a
/// valid CRC and no Golay word beyond 3 errors, and the bits corrected
/// (Viterbi, Golay).
pub fn fich_decode(soft: &[f32], s: &mut Scratch) -> Option<(Fich, u32)> {
    let ev = deinterleave_and_decode(soft, 20, 5, &mut s.pairs, &mut s.flat, &mut s.dec);
    if s.dec.len() < 96 {
        return None;
    }
    s.bits.clear();
    let mut eg = 0;
    for w in s.dec[..96].chunks(24) {
        let (d, e) = golay24_decode(conv::value(w) as u32);
        if e > 3 {
            return None;
        }
        eg += e;
        conv::push_bits(d as u64, 12, &mut s.bits);
    }
    let word = conv::value(&s.bits[..32]) as u32;
    let crc = conv::value(&s.bits[32..48]) as u16;
    (crc16(&s.bits[..32]) == crc).then(|| (Fich::from_u32(word), ev + eg))
}

// ------------------------------------------------------------------ DCH

/// Air bits of a DCH unit of 20 bytes (360 bits) or 10 bytes (200 bits).
pub fn dch_encode(unit: &[u8]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(176);
    byte_bits(unit, &mut bits);
    for (b, w) in bits.iter_mut().zip(WHITENING.iter()) {
        *b ^= w;
    }
    let c = crc16(&bits);
    conv::push_bits(c as u64, 16, &mut bits);
    let cols = if unit.len() == 20 { 9 } else { 5 };
    code_and_interleave(&bits, 20, cols)
}

/// A DCH unit from its soft air values (360 or 200): the bytes (whitening
/// removed) with a valid CRC, and the coded bits corrected.
pub fn dch_decode(soft: &[f32], s: &mut Scratch) -> Option<(Vec<u8>, u32)> {
    let cols = soft.len() / 40;
    let nbytes = if cols == 9 { 20 } else { 10 };
    let e = deinterleave_and_decode(soft, 20, cols, &mut s.pairs, &mut s.flat, &mut s.dec);
    if s.dec.len() < nbytes * 8 + 16 || e as usize > MAX_CORRECTED_PER_8 * soft.len() / 8 {
        return None;
    }
    let n = nbytes * 8;
    let crc = conv::value(&s.dec[n..n + 16]) as u16;
    if crc16(&s.dec[..n]) != crc {
        return None;
    }
    let mut bits = s.dec[..n].to_vec();
    for (b, w) in bits.iter_mut().zip(WHITENING.iter()) {
        *b ^= w;
    }
    Some((bits_bytes(&bits), e))
}

// ------------------------------------------------------------------ voice

pub const VD2_VOICE_BITS: usize = 104;

/// Air bits (104: VCH then VeCH) of a V/D type 2 voice frame; `bits49` has
/// the first voice bit in bit 48.
pub fn vd2_encode(bits49: u64) -> Vec<u8> {
    let b = |i: usize| (bits49 >> (48 - i) & 1) as u8;
    let mut x = Vec::with_capacity(VD2_VOICE_BITS);
    for i in 0..27 {
        x.extend([b(i); 3]);
    }
    for i in 27..49 {
        x.push(b(i));
    }
    x.push(0);
    for (v, w) in x.iter_mut().zip(WHITENING.iter()) {
        *v ^= w;
    }
    conv::interleave(&x, 4, 26)
}

/// The 49 voice bits (first in bit 48) from the 104 soft air values after
/// the majority vote, and the number of triples whose three copies did not
/// all agree.
pub fn vd2_decode(soft: &[f32]) -> (u64, u32) {
    let mut x: Vec<u8> = Vec::with_capacity(VD2_VOICE_BITS);
    conv::deinterleave(&soft.iter().map(|&v| (v > 0.0) as u8).collect::<Vec<u8>>(), 4, 26, &mut x);
    for (v, w) in x.iter_mut().zip(WHITENING.iter()) {
        *v ^= w;
    }
    let mut bits = 0u64;
    let mut dis = 0u32;
    for i in 0..27 {
        let t = &x[3 * i..3 * i + 3];
        let n = t.iter().map(|&v| v as u32).sum::<u32>();
        dis += (n != 0 && n != 3) as u32;
        bits = bits << 1 | (n >= 2) as u64;
    }
    for &v in &x[81..103] {
        bits = bits << 1 | v as u64;
    }
    (bits, dis)
}

/// The 49 bits as the four vocoder info vectors u0 (12) u1 (12) u2 (11)
/// u3 (14), in natural order (the working hypothesis, see the docs).
pub fn vd2_vectors(bits49: u64) -> [u16; 4] {
    [(bits49 >> 37) as u16 & 0xFFF, (bits49 >> 25) as u16 & 0xFFF, (bits49 >> 14) as u16 & 0x7FF, bits49 as u16 & 0x3FFF]
}

/// Inverse of [`vd2_vectors`].
pub fn vd2_from_vectors(v: &[u16]) -> u64 {
    (v[0] as u64 & 0xFFF) << 37 | (v[1] as u64 & 0xFFF) << 25 | (v[2] as u64 & 0x7FF) << 14 | (v[3] as u64 & 0x3FFF)
}

/// The 49 bits as characters 0/1, first bit first.
pub fn bits49_text(b: u64) -> String {
    (0..49).map(|i| if b >> (48 - i) & 1 == 1 { '1' } else { '0' }).collect()
}

// ------------------------------------------------------------------ layout

/// Payload layouts (section 4.2-4.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Header, terminator, Data FR communication: 5 x (DCH-1 72, DCH-2 72).
    TwoDch,
    /// V/D type 1: 5 x (DCH 72, VCH 72).
    Vd1,
    /// V/D type 2: 5 x (DCH 40, VCH 72 + VeCH 32).
    Vd2,
    /// Voice FR, first communication frame: DCH 360, 72 reserved, 2 x VCH 144.
    VoiceFrFirst,
    /// Voice FR: 5 x VCH 144.
    VoiceFr,
}

impl Layout {
    /// Payload bit ranges (start, length) of the DCH units, in order.
    pub fn dch_parts(self) -> Vec<Vec<(usize, usize)>> {
        match self {
            Layout::TwoDch => vec![(0..5).map(|i| (i * 144, 72)).collect(), (0..5).map(|i| (i * 144 + 72, 72)).collect()],
            Layout::Vd1 => vec![(0..5).map(|i| (i * 144, 72)).collect()],
            Layout::Vd2 => vec![(0..5).map(|i| (i * 144, 40)).collect()],
            Layout::VoiceFrFirst => vec![vec![(0, 360)]],
            Layout::VoiceFr => vec![],
        }
    }

    /// Payload bit ranges of the voice frames (20 ms each), in order.
    pub fn voice_parts(self) -> Vec<(usize, usize)> {
        match self {
            Layout::TwoDch => vec![],
            Layout::Vd1 => (0..5).map(|i| (i * 144 + 72, 72)).collect(),
            Layout::Vd2 => (0..5).map(|i| (i * 144 + 40, 104)).collect(),
            Layout::VoiceFrFirst => vec![(432, 144), (576, 144)],
            Layout::VoiceFr => (0..5).map(|i| (i * 144, 144)).collect(),
        }
    }
}

/// What a DCH unit carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// CSD1: destination and source (20 bytes).
    Csd1,
    /// CSD2: downlink and uplink.
    Csd2,
    /// CSD3: Rem1-Rem4 (5 bytes each).
    Csd3,
    /// V/D type 2 single fields (10 bytes).
    Dest,
    Src,
    Down,
    Up,
    Rem12,
    Rem34,
    /// Data unit DT`n` (1-based).
    Data(u8),
}

/// The meaning of DCH unit `k` (0 or 1) of a frame with FICH `f`.
pub fn unit_of(f: &Fich, k: usize) -> Option<Unit> {
    let n = f.fn_;
    Some(match (f.fi, f.dt) {
        (FI_HEADER | FI_TERM, _) => [Unit::Csd1, Unit::Csd2][k.min(1)],
        (FI_COMM, DT_VD2) => match n {
            0 => Unit::Dest,
            1 => Unit::Src,
            2 => Unit::Down,
            3 => Unit::Up,
            4 => Unit::Rem12,
            5 => Unit::Rem34,
            _ => Unit::Data(n - 5),
        },
        (FI_COMM, DT_VD1) => match n {
            0 => Unit::Csd1,
            1 => Unit::Csd2,
            2 => Unit::Csd3,
            _ => Unit::Data(n - 2),
        },
        (FI_COMM, DT_DATA_FR) => match (n, k) {
            (0, 0) => Unit::Csd1,
            (0, _) => Unit::Csd2,
            (1, 0) => Unit::Csd3,
            (1, _) => Unit::Data(1),
            _ => Unit::Data(2 * n - 2 + k as u8),
        },
        (FI_COMM, _) if f.fn_ == 0 && f.ft == 1 => Unit::Csd3,
        _ => return None,
    })
}

// ------------------------------------------------------------------ CSD

/// Call sign data known for a transmission (raw fields; text through the
/// accessors).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Csd {
    pub dest: Option<[u8; 10]>,
    pub src: Option<[u8; 10]>,
    pub down: Option<[u8; 10]>,
    pub up: Option<[u8; 10]>,
    pub rem: [Option<[u8; 5]>; 4],
}

/// A call sign field as text: trailing spaces removed; `None` when empty
/// or with a character that is not printable ASCII.
pub fn field_text(raw: &[u8]) -> Option<String> {
    if raw.iter().any(|&c| !(0x20..0x7F).contains(&c)) {
        return None;
    }
    let s = String::from_utf8_lossy(raw).trim_end().to_string();
    (!s.trim().is_empty()).then_some(s)
}

fn arr10(b: &[u8]) -> [u8; 10] {
    let mut a = [0u8; 10];
    a.copy_from_slice(&b[..10]);
    a
}

fn arr5(b: &[u8]) -> [u8; 5] {
    let mut a = [0u8; 5];
    a.copy_from_slice(&b[..5]);
    a
}

impl Csd {
    pub fn dest(&self) -> Option<String> {
        self.dest.as_ref().and_then(|v| field_text(v))
    }
    pub fn src(&self) -> Option<String> {
        self.src.as_ref().and_then(|v| field_text(v))
    }
    pub fn down(&self) -> Option<String> {
        self.down.as_ref().and_then(|v| field_text(v))
    }
    pub fn up(&self) -> Option<String> {
        self.up.as_ref().and_then(|v| field_text(v))
    }
    /// Rem`i` (0-based) as text.
    pub fn rem(&self, i: usize) -> Option<String> {
        self.rem[i].as_ref().and_then(|v| field_text(v))
    }

    /// Stores what a valid unit carries; true if something changed.
    pub fn apply(&mut self, unit: Unit, bytes: &[u8]) -> bool {
        let before = *self;
        match unit {
            Unit::Csd1 => {
                self.dest = Some(arr10(&bytes[..10]));
                self.src = Some(arr10(&bytes[10..20]));
            }
            Unit::Csd2 => {
                self.down = Some(arr10(&bytes[..10]));
                self.up = Some(arr10(&bytes[10..20]));
            }
            Unit::Csd3 => {
                for i in 0..4 {
                    self.rem[i] = Some(arr5(&bytes[5 * i..]));
                }
            }
            Unit::Dest => self.dest = Some(arr10(bytes)),
            Unit::Src => self.src = Some(arr10(bytes)),
            Unit::Down => self.down = Some(arr10(bytes)),
            Unit::Up => self.up = Some(arr10(bytes)),
            Unit::Rem12 => {
                self.rem[0] = Some(arr5(bytes));
                self.rem[1] = Some(arr5(&bytes[5..]));
            }
            Unit::Rem34 => {
                self.rem[2] = Some(arr5(bytes));
                self.rem[3] = Some(arr5(&bytes[5..]));
            }
            Unit::Data(_) => {}
        }
        *self != before
    }

    /// "from ZZ1AAA to ALL" (the parts known).
    pub fn call_text(&self) -> String {
        match (self.src(), self.dest()) {
            (Some(s), Some(d)) => format!("from {s} to {d}"),
            (Some(s), None) => format!("from {s}"),
            (None, Some(d)) => format!("to {d}"),
            (None, None) => String::new(),
        }
    }

    /// Rem1+Rem2 (`i` = 0) or Rem3+Rem4 (`i` = 1): the ten bytes as text.
    pub fn rem_pair(&self, i: usize) -> Option<String> {
        let (Some(a), Some(b)) = (self.rem[2 * i], self.rem[2 * i + 1]) else { return None };
        let mut v = [0u8; 10];
        v[..5].copy_from_slice(&a);
        v[5..].copy_from_slice(&b);
        field_text(&v)
    }

    /// "Rem1+2 AbC12XyZ89, Rem3+4 ...", when any is known.
    pub fn rem_text(&self) -> Option<String> {
        let parts: Vec<String> = (0..2).filter_map(|i| self.rem_pair(i).map(|t| format!("Rem{}+{} {t}", 2 * i + 1, 2 * i + 2))).collect();
        (!parts.is_empty()).then(|| parts.join(", "))
    }
}

/// The 10-byte field of a call sign (padded with spaces).
pub fn field(s: &str) -> [u8; 10] {
    let mut a = [b' '; 10];
    for (i, c) in s.bytes().take(10).enumerate() {
        a[i] = c;
    }
    a
}

#[cfg(test)]
mod tests;
