//! D-STAR digital voice ("DV", amateur radio, JARL): recognition of the
//! transmissions on the tuned channel, the radio header (who is talking,
//! through which repeater) and the short text message carried beside the
//! voice. The voice itself (AMBE 2020) is not decoded.
//!
//! # Format (JARL "D-STAR System", section 2.1 and annexes AP1-AP3)
//!
//! GMSK 4800 bit/s, BT 0.5, modulation index 0.5 (+-1200 Hz). A voice
//! transmission is:
//!
//! * bit sync: 1010... (64 bits; radios send more or fewer);
//! * frame sync, 15 bits `111011001010000`;
//! * the radio header, 41 bytes (flags 1-3, destination repeater, departure
//!   repeater, companion call, own call 1 of 8 characters each, own call 2
//!   of 4, P_FCS), convolutionally coded (rate 1/2, K = 3, G1 = 1 + D + D^2,
//!   G2 = 1 + D^2, bytes fed least significant bit first, two zero tail
//!   bits: 330 -> 660 bits), interleaved (24 rows written column by column,
//!   read row by row: 12 rows of 28 and 12 of 27) and scrambled
//!   (S(x) = x^7 + x^4 + 1, register all ones at the start);
//! * frames of 72 voice bits + 24 data bits (20 ms). The data part of the
//!   first frame and of every 21st after it is the sync pattern
//!   `1010101010 1101000 1101000` (bytes 0x55 0x2D 0x16 sent least
//!   significant bit first); the other data parts carry the "slow data",
//!   scrambled with the scrambler restarted for every frame (the first 24
//!   bits of its sequence, as bytes least significant bit first:
//!   0x70 0x4F 0x93);
//! * the end: 32 bits of 1010... + `000100110101111` + `0` (bytes 0x55 x 4,
//!   0xC8, 0x7A), in place of a voice frame.
//!
//! P_FCS is the CRC-CCITT of the first 39 bytes, computed as the HDLC FCS
//! ([`crate::data::crc16_x25`]: reflected, register preset to all ones,
//! final complement) and sent low byte first.
//!
//! Slow data: the two data parts of frames 1-2, 3-4, ... 19-20 of a
//! superframe form blocks of 6 bytes; the high nibble of the first byte is
//! the type, the low nibble a length or index: 0x4n = part n (0-3) of the
//! 20-character text message (5 characters each), 0x5n = n bytes of a copy
//! of the radio header (late entry), 0x3n = n bytes of GPS / D-PRS text,
//! 0x66 = filler. Slow data carries no checksum of its own: the header copy
//! is accepted only when 41 consecutive bytes give a valid P_FCS, the text
//! only when its characters are printable.
//!
//! # Method
//!
//! [`demod`]: channel -> soft bits (FM discriminator after an automatic
//! frequency correction, so the board's +-3 kHz of offset is tolerated).
//! [`Framer`]: frame sync + header (Viterbi, CRC) opens a transmission; or,
//! late entry, two sync patterns 2016 bits (one superframe) apart. Then
//! frame by frame: the sync pattern every 21 frames (alignment kept within
//! +-1 bit), the slow data, the end pattern; three sync patterns missed in
//! a row (1.26 s) end it as lost.

pub mod demod;
pub mod synth;

use crate::data::fcs_ok;
use num_complex::Complex32;

pub const BAUD: f64 = 4800.0;
/// Header bytes, with P_FCS.
pub const HEADER_BYTES: usize = 41;
/// Coded header bits on air.
pub const HEADER_BITS: usize = 660;
pub const VOICE_BITS: usize = 72;
pub const DATA_BITS: usize = 24;
pub const FRAME_BITS: usize = VOICE_BITS + DATA_BITS;
/// Frames of a superframe (one sync pattern each).
pub const SUPERFRAME: usize = 21;
pub const SUPERFRAME_BITS: usize = SUPERFRAME * FRAME_BITS;

/// The amateur bands where D-STAR is looked for in automatic mode, MHz.
pub const BANDS_MHZ: [(f64, f64); 3] = [(144.0, 146.0), (430.0, 440.0), (1240.0, 1300.0)];

/// True when `hz` is in one of [`BANDS_MHZ`].
pub fn in_band(hz: f64) -> bool {
    let mhz = hz / 1e6;
    BANDS_MHZ.iter().any(|&(a, b)| (a..=b).contains(&mhz))
}

/// A bit pattern written as on air (first bit first) -> value with the first
/// bit as the most significant.
const fn pattern(s: &[u8]) -> u64 {
    let mut v = 0u64;
    let mut i = 0;
    while i < s.len() {
        v = v << 1 | (s[i] - b'0') as u64;
        i += 1;
    }
    v
}

/// The last 16 bits of the bit sync and the frame sync (31 bits).
const FS_PATTERN: u64 = pattern(b"1010101010101010111011001010000");
const FS_LEN: u32 = 31;
/// Sync pattern of the data part of every 21st frame.
pub const SYNC_PATTERN: u64 = pattern(b"101010101011010001101000");
/// End of a transmission (48 bits).
pub const END_PATTERN: u64 = pattern(b"101010101010101010101010101010100001001101011110");
const END_LEN: u32 = 48;

/// Errors accepted: frame sync (31 bits) at the start, the sync pattern of a
/// candidate (late entry), of its confirmation and of a locked stream, the
/// end pattern.
const FS_MAX_ERR: u32 = 3;
const SYNC_CAND_ERR: u32 = 1;
const SYNC_CONFIRM_ERR: u32 = 3;
const SYNC_LOCKED_ERR: u32 = 4;
const END_MAX_ERR: u32 = 5;
/// Sync patterns missed in a row that end a transmission (1.26 s).
const MAX_MISSES: u32 = 3;

// ------------------------------------------------------------------ scrambler

/// The scrambler sequence (S(x) = x^7 + x^4 + 1, register all ones), first
/// `n` bits: `s[k] = s[k-4] ^ s[k-7]`.
pub fn scrambler(n: usize) -> Vec<u8> {
    let mut reg = [1u8; 7];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        // reg[0] = s[k-1] ... reg[6] = s[k-7].
        let b = reg[3] ^ reg[6];
        out.push(b);
        reg.copy_within(0..6, 1);
        reg[0] = b;
    }
    out
}

/// The first 24 bits of the scrambler sequence (one data part), first bit
/// in bit 23.
fn data_scrambler() -> u32 {
    scrambler(DATA_BITS).iter().fold(0u32, |v, &b| v << 1 | b as u32)
}

// ------------------------------------------------------------------ coding

/// Transmitted position of coded header bit `c` (written column by column
/// into 24 rows, read row by row; rows 0-11 have 28 columns, 12-23 27).
pub fn interleave_pos(c: usize) -> usize {
    let (row, col) = (c % 24, c / 24);
    if row < 12 {
        row * 28 + col
    } else {
        12 * 28 + (row - 12) * 27 + col
    }
}

/// Convolutional code, rate 1/2, K = 3: outputs (G1, G2) of input `b` in
/// state `s` (bit 0 = previous input, bit 1 = the one before).
#[inline]
fn conv_out(s: u8, b: u8) -> (u8, u8) {
    let (x1, x2) = (s & 1, s >> 1 & 1);
    (b ^ x1 ^ x2, b ^ x2)
}

/// Encodes `bits` (tail included by the caller), G1 first.
pub fn conv_encode(bits: &[u8]) -> Vec<u8> {
    let mut s = 0u8;
    let mut out = Vec::with_capacity(2 * bits.len());
    for &b in bits {
        let (g1, g2) = conv_out(s, b & 1);
        out.push(g1);
        out.push(g2);
        s = (b & 1) | (s & 1) << 1;
    }
    out
}

/// Soft Viterbi decoder of [`conv_encode`] (`soft` positive = 1, two values
/// per input bit), ending in state 0. Returns the input bits.
pub fn viterbi(soft: &[f32]) -> Vec<u8> {
    let n = soft.len() / 2;
    let mut metric = [0.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let mut dec = vec![0u8; n];
    for (i, d) in dec.iter_mut().enumerate() {
        let (a, b) = (soft[2 * i], soft[2 * i + 1]);
        let mut next = [f32::NEG_INFINITY; 4];
        for ns in 0..4u8 {
            let bit = ns & 1;
            let x1 = ns >> 1;
            for x2 in 0..2u8 {
                let s = x1 | x2 << 1;
                let m = metric[s as usize];
                if m == f32::NEG_INFINITY {
                    continue;
                }
                let (g1, g2) = conv_out(s, bit);
                let v = m + if g1 == 1 { a } else { -a } + if g2 == 1 { b } else { -b };
                if v > next[ns as usize] {
                    next[ns as usize] = v;
                    *d = (*d & !(1 << ns)) | x2 << ns;
                }
            }
        }
        metric = next;
    }
    let mut out = vec![0u8; n];
    let mut s = 0u8;
    for i in (0..n).rev() {
        out[i] = s & 1;
        let x2 = dec[i] >> s & 1;
        s = (s >> 1) | x2 << 1;
    }
    out
}

/// The 660 bits on air of a header (coded, interleaved, scrambled).
pub fn encode_header(h: &Header) -> Vec<u8> {
    let mut bits = Vec::with_capacity(2 * HEADER_BYTES * 8 + 4);
    for &byte in &h.bytes {
        for k in 0..8 {
            bits.push(byte >> k & 1);
        }
    }
    bits.extend([0, 0]);
    let coded = conv_encode(&bits);
    let mut air = vec![0u8; HEADER_BITS];
    for (c, &v) in coded.iter().enumerate() {
        air[interleave_pos(c)] = v;
    }
    for (a, s) in air.iter_mut().zip(scrambler(HEADER_BITS)) {
        *a ^= s;
    }
    air
}

/// Decodes the 660 soft values on air of a header (positive = 1). Returns
/// the header if its P_FCS is valid, and the coded bits the decoder
/// corrected.
pub fn decode_header(air: &[f32]) -> (Option<Header>, u32) {
    if air.len() < HEADER_BITS {
        return (None, 0);
    }
    let scr = scrambler(HEADER_BITS);
    let mut coded = vec![0.0f32; HEADER_BITS];
    for (c, v) in coded.iter_mut().enumerate() {
        let t = interleave_pos(c);
        let x = air[t].clamp(-2.0, 2.0);
        *v = if scr[t] == 1 { -x } else { x };
    }
    let bits = viterbi(&coded);
    let re = conv_encode(&bits);
    let corrected = re.iter().zip(&coded).filter(|(&r, &s)| (s > 0.0) != (r == 1)).count() as u32;
    let mut bytes = [0u8; HEADER_BYTES];
    for (i, b) in bytes.iter_mut().enumerate() {
        for k in 0..8 {
            *b |= bits[8 * i + k] << k;
        }
    }
    (Header::parse(&bytes), corrected)
}

// ------------------------------------------------------------------ header

/// The radio header (41 bytes, P_FCS valid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub bytes: [u8; HEADER_BYTES],
}

/// A call sign field: printable ASCII, trailing blanks removed; `None` if
/// empty or with any other byte (never guessed).
pub fn field(raw: &[u8]) -> Option<String> {
    if raw.iter().any(|&c| !(0x20..0x7F).contains(&c)) {
        return None;
    }
    let s = String::from_utf8_lossy(raw).trim().to_string();
    (!s.is_empty()).then_some(s)
}

impl Header {
    /// The header if `bytes` carries a valid P_FCS.
    pub fn parse(bytes: &[u8]) -> Option<Header> {
        if bytes.len() != HEADER_BYTES || !fcs_ok(bytes) {
            return None;
        }
        let mut b = [0u8; HEADER_BYTES];
        b.copy_from_slice(bytes);
        Some(Header { bytes: b })
    }

    /// Builds a header with its P_FCS (fields padded with blanks).
    pub fn build(flags: [u8; 3], destination: &str, departure: &str, companion: &str, own1: &str, own2: &str) -> Header {
        let mut b = [b' '; HEADER_BYTES];
        b[..3].copy_from_slice(&flags);
        let mut put = |at: usize, len: usize, s: &str| {
            for (i, c) in s.bytes().take(len).enumerate() {
                b[at + i] = c;
            }
        };
        put(3, 8, destination);
        put(11, 8, departure);
        put(19, 8, companion);
        put(27, 8, own1);
        put(35, 4, own2);
        let c = crate::data::crc16_x25(&b[..39]);
        b[39] = c as u8;
        b[40] = (c >> 8) as u8;
        Header { bytes: b }
    }

    /// Every byte of the five call sign fields is a capital letter, a
    /// digit, a blank or a slash (what radios send).
    pub fn call_sign_characters_only(&self) -> bool {
        self.bytes[3..39].iter().all(|&c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b' ' || c == b'/')
    }

    pub fn flags(&self) -> [u8; 3] {
        [self.bytes[0], self.bytes[1], self.bytes[2]]
    }

    /// Flag 1 bit 6: through a repeater (otherwise direct).
    pub fn via_repeater(&self) -> bool {
        self.bytes[0] & 0x40 != 0
    }

    /// Flag 1 bit 7: data, not voice.
    pub fn is_data(&self) -> bool {
        self.bytes[0] & 0x80 != 0
    }

    /// Flag 1 bit 3: urgent priority.
    pub fn urgent(&self) -> bool {
        self.bytes[0] & 0x08 != 0
    }

    /// "Destination repeater" (RPT2).
    pub fn destination(&self) -> Option<String> {
        field(&self.bytes[3..11])
    }

    /// "Departure repeater" (RPT1).
    pub fn departure(&self) -> Option<String> {
        field(&self.bytes[11..19])
    }

    /// "Companion" (UR).
    pub fn companion(&self) -> Option<String> {
        field(&self.bytes[19..27])
    }

    /// "Own call 1" (MY).
    pub fn own(&self) -> Option<String> {
        field(&self.bytes[27..35])
    }

    /// "Own call 2" (the suffix shown after a slash).
    pub fn suffix(&self) -> Option<String> {
        field(&self.bytes[35..39])
    }

    /// "QX1ABC/52", "QX1ABC"; None without own call 1.
    pub fn own_text(&self) -> Option<String> {
        let own = self.own()?;
        Some(match self.suffix() {
            Some(s) => format!("{own}/{s}"),
            None => own,
        })
    }

    /// The repeater part: "ripetitore QX0RPT B, verso QX0RPT G" (departure,
    /// destination; the window's font has no arrow), "diretto"; None when
    /// the fields say nothing usable.
    pub fn route_text(&self) -> Option<String> {
        let rep = |f: Option<String>| f.filter(|s| s != "DIRECT");
        let (dep, dst) = (rep(self.departure()), rep(self.destination()));
        match (dep, dst) {
            (Some(a), Some(b)) => Some(format!("repeater {a}, towards {b}")),
            (Some(a), None) => Some(format!("repeater {a}")),
            (None, Some(b)) => Some(format!("towards the repeater {b}")),
            (None, None) if !self.via_repeater() => Some("direct".to_string()),
            (None, None) => None,
        }
    }

    /// "from QX1ABC/52 to CQCQCQ"; the absent parts left out.
    pub fn call_text(&self) -> String {
        let mut p = Vec::new();
        if let Some(o) = self.own_text() {
            p.push(format!("from {o}"));
        }
        if let Some(c) = self.companion() {
            p.push(format!("to {c}"));
        }
        if p.is_empty() {
            "call signs not readable".to_string()
        } else {
            p.join(" ")
        }
    }

    /// "from QX1ABC/52 to CQCQCQ · repeater QX0RPT B, towards QX0RPT G".
    pub fn text(&self) -> String {
        let mut s = self.call_text();
        if let Some(r) = self.route_text() {
            s.push_str(" · ");
            s.push_str(&r);
        }
        if self.urgent() {
            s.push_str(" · urgent");
        }
        if self.is_data() {
            s.push_str(" · data");
        }
        s
    }
}

// ------------------------------------------------------------------ slow data

/// The spill of each neighbouring bit into a soft value of the slow data,
/// taken out before the decision (measured on synthetic transmissions:
/// late-entry identity at 12 dB 49/60 with 0, 59-60/60 with 0.1-0.15, worse
/// from 0.2).
const ISI_C: f32 = 0.12;

/// Least sure bits tried turned when the summed header copy fails its
/// P_FCS (6: 21 more checks).
const WEAK_BITS: usize = 6;

/// What a slow-data block gave.
#[derive(Clone, Debug, PartialEq)]
pub enum SlowOut {
    Header(Header),
    Text(String),
}

/// One 5-byte part of the slow data seen more than once: the latest copy,
/// and the one received twice identically (slow data has no checksum: two
/// equal copies are its proof).
#[derive(Clone, Copy, Debug, Default)]
struct Copies {
    last: Option<[u8; 5]>,
    agreed: Option<[u8; 5]>,
}

impl Copies {
    fn add(&mut self, b: [u8; 5]) {
        if self.last == Some(b) {
            self.agreed = Some(b);
        }
        self.last = Some(b);
    }
}

/// Slow data of one transmission: text parts, header copy.
#[derive(Clone, Debug, Default)]
pub struct SlowData {
    text: [Copies; 4],
    text_done: Option<String>,
    /// Header bytes in arrival order (a copy received whole and intact
    /// proves itself with its P_FCS).
    hdr: Vec<u8>,
    /// Header blocks since the last non-header one (soft values of their
    /// 40 payload bits), and the soft sums of the copies by position in the
    /// header (8 blocks of 5 bytes, the last of 1): weak copies, each with
    /// errors, add up to a readable one, proven by its P_FCS.
    run: Vec<[f32; 40]>,
    acc: Vec<[f32; 40]>,
    seen: [u16; 9],
    copies: u32,
    header: Option<Header>,
    /// Blocks by type: text, header, GPS, filler, other.
    pub counts: [u32; 5],
}

impl SlowData {
    /// One 6-byte block (hard bytes only: every bit equally sure).
    pub fn block(&mut self, b: &[u8; 6]) -> Option<SlowOut> {
        let mut soft = [0f32; 48];
        for (k, v) in soft.iter_mut().enumerate() {
            *v = if b[k / 8] >> (k % 8) & 1 == 1 { 1.0 } else { -1.0 };
        }
        self.block_soft(b, &soft)
    }

    /// One 6-byte block with the soft value of each bit (index 8 * byte +
    /// bit, least significant first; positive = 1).
    pub fn block_soft(&mut self, b: &[u8; 6], soft: &[f32; 48]) -> Option<SlowOut> {
        let (kind, n) = (b[0] >> 4, (b[0] & 0x0F) as usize);
        let mut part = [0u8; 5];
        part.copy_from_slice(&b[1..]);
        // Header blocks: 0x55 (5 bytes) and the final 0x51, type byte exact
        // (one damaged bit would turn a text type 0x41/0x45 into one of
        // these; a 0x55 damaged into 0x51 is caught by the run length).
        let hdr_kind = match b[0] {
            0x51 => Some(1),
            0x55 => Some(5),
            _ => None,
        };
        if let Some(k) = hdr_kind {
            self.counts[1] += 1;
            if self.header.is_some() {
                return None;
            }
            let mut s40 = [0f32; 40];
            s40.copy_from_slice(&soft[8..]);
            if let Some(h) = self.exact(&part[..k]) {
                return Some(h);
            }
            self.run.push(s40);
            if k == 5 {
                if self.run.len() > 8 {
                    self.run.remove(0);
                }
                return None;
            }
            // The final block: positions counted back from it. A whole copy
            // has eight 0x55 blocks before it; a shorter run is accepted
            // only for the first copy (entered in the middle of it).
            let run = std::mem::take(&mut self.run);
            if run.len() != 9 && !(self.copies == 0 && run.len() < 9) {
                return None;
            }
            self.copies += 1;
            if self.acc.is_empty() {
                self.acc = vec![[0f32; 40]; 9];
            }
            for (j, s) in run.iter().rev().enumerate() {
                let pos = 8 - j;
                for (a, v) in self.acc[pos].iter_mut().zip(s) {
                    *a += v;
                }
                self.seen[pos] += 1;
            }
            return self.assemble();
        }
        self.run.clear();
        match kind {
            0x4 => {
                self.counts[0] += 1;
                // Printable characters only, and each part received twice
                // the same before the text is shown.
                if n >= 4 || part.iter().any(|&c| !(0x20..0x7F).contains(&c)) {
                    return None;
                }
                self.text[n].add(part);
                if self.text_done.is_none() && self.text.iter().all(|t| t.agreed.is_some()) {
                    let all: Vec<u8> = self.text.iter().flat_map(|t| t.agreed.unwrap_or_default()).collect();
                    let s = String::from_utf8_lossy(&all).trim_end().to_string();
                    self.text_done = Some(s.clone());
                    if !s.is_empty() {
                        return Some(SlowOut::Text(s));
                    }
                }
                None
            }
            0x5 => {
                // Another header length (not used by the copy as sent).
                self.counts[1] += 1;
                None
            }
            0x3 => {
                self.counts[2] += 1;
                None
            }
            0x6 => {
                self.counts[3] += 1;
                None
            }
            _ => {
                self.counts[4] += 1;
                None
            }
        }
    }

    /// The header bytes in arrival order: a copy received whole and intact.
    fn exact(&mut self, bytes: &[u8]) -> Option<SlowOut> {
        self.hdr.extend_from_slice(bytes);
        if self.hdr.len() > 2 * HEADER_BYTES {
            let cut = self.hdr.len() - HEADER_BYTES;
            self.hdr.drain(..cut);
        }
        if self.hdr.len() >= HEADER_BYTES {
            if let Some(h) = Header::parse(&self.hdr[self.hdr.len() - HEADER_BYTES..]) {
                self.header = Some(h);
                return Some(SlowOut::Header(h));
            }
        }
        None
    }

    /// The header from the soft sums by position, once every position was
    /// seen; proven by its P_FCS.
    fn assemble(&mut self) -> Option<SlowOut> {
        if self.seen.contains(&0) {
            return None;
        }
        let mut bytes = [0u8; 45];
        // The least sure bits of the 41 bytes (bit index, |sum|).
        let mut weak = [(0usize, f32::MAX); WEAK_BITS];
        for (pos, a) in self.acc.iter().enumerate() {
            for (k, v) in a.iter().enumerate() {
                let i = pos * 40 + k;
                if i >= HEADER_BYTES * 8 {
                    break;
                }
                if *v > 0.0 {
                    bytes[i / 8] |= 1 << (i % 8);
                }
                let m = v.abs();
                if m < weak[WEAK_BITS - 1].1 {
                    weak[WEAK_BITS - 1] = (i, m);
                    weak.sort_by(|x, y| x.1.total_cmp(&y.1));
                }
            }
        }
        // As read; else with one or two of the least sure bits turned. The
        // 21 extra checks would let a badly received copy pass the P_FCS by
        // chance 21 times more often (about 1 in 3000 attempts): a turned
        // copy counts only if its call signs are made of call sign
        // characters, which a copy with many errors is not.
        let flip = |b: &mut [u8; 45], i: usize| b[i / 8] ^= 1 << (i % 8);
        let mut tries: Vec<(usize, Option<usize>)> = vec![];
        for x in 0..WEAK_BITS {
            tries.push((weak[x].0, None));
            for y in x + 1..WEAK_BITS {
                tries.push((weak[x].0, Some(weak[y].0)));
            }
        }
        let mut h = Header::parse(&bytes[..HEADER_BYTES]);
        for (x, y) in tries {
            if h.is_some() {
                break;
            }
            let mut b = bytes;
            flip(&mut b, x);
            if let Some(y) = y {
                flip(&mut b, y);
            }
            h = Header::parse(&b[..HEADER_BYTES]).filter(Header::call_sign_characters_only);
        }
        let h = h?;
        self.header = Some(h);
        Some(SlowOut::Header(h))
    }

    /// The text message, when complete.
    pub fn text(&self) -> Option<&str> {
        self.text_done.as_deref().filter(|s| !s.is_empty())
    }
}

/// The three slow-data bytes of a data part (24 bits on air, first bit in
/// bit 23), descrambled.
pub fn slow_bytes(air: u32) -> [u8; 3] {
    let v = air ^ data_scrambler();
    let mut out = [0u8; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let byte = (v >> (16 - 8 * i)) & 0xFF;
        // First bit on air = least significant bit.
        *o = (byte as u8).reverse_bits();
    }
    out
}

/// The 24 bits on air of three slow-data bytes (inverse of [`slow_bytes`]).
pub fn slow_air(bytes: [u8; 3]) -> u32 {
    let v = bytes.iter().fold(0u32, |v, &b| v << 8 | b.reverse_bits() as u32);
    v ^ data_scrambler()
}

// ------------------------------------------------------------------ events

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    /// The end pattern.
    Terminator,
    /// Sync patterns missed.
    SyncLost,
    /// A new header while the transmission was followed.
    NewHeader,
    /// End of the input (tests).
    EndOfInput,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DstarEvent {
    /// A transmission begins: with its header (frame sync + valid P_FCS),
    /// or entered late (two sync patterns a superframe apart; `header` None).
    Start { time: f64, header: Option<Header> },
    /// The header copy of the slow data (late entry; only when the header
    /// was not read at the start).
    Identity { time: f64, header: Header },
    /// The text message, complete.
    Text { time: f64, text: String },
    /// The transmission ended.
    End { time: f64, reason: EndReason, duration: f64, frames: u64, header: Option<Header>, text: Option<String> },
}

impl DstarEvent {
    pub fn time(&self) -> f64 {
        match self {
            DstarEvent::Start { time, .. } | DstarEvent::Identity { time, .. } | DstarEvent::Text { time, .. } | DstarEvent::End { time, .. } => *time,
        }
    }
}

/// Counts of the framer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DstarStats {
    /// Frame syncs found, and their headers with a valid / invalid P_FCS.
    pub frame_syncs: u64,
    pub headers_ok: u64,
    pub headers_bad: u64,
    /// Transmissions entered late.
    pub late: u64,
    pub transmissions: u64,
    /// Sync patterns found / missed while following.
    pub syncs: u64,
    pub sync_missed: u64,
    pub frames: u64,
    /// Header bits corrected in the last valid header.
    pub last_corrected: u32,
}

// ------------------------------------------------------------------ framer

const RING: usize = 4096;
const RING_MASK: u64 = RING as u64 - 1;

/// A transmission being followed.
#[derive(Debug)]
struct Lock {
    inverted: bool,
    /// Absolute bit index of the next frame's first bit, and its number in
    /// the superframe (0 = the one with the sync pattern).
    next: u64,
    frame_no: usize,
    misses: u32,
    start: f64,
    last_good: f64,
    frames: u64,
    header: Option<Header>,
    slow: SlowData,
    half: Option<([u8; 3], [f32; 24])>,
}

/// Bits -> transmissions (see the module documentation).
pub struct Framer {
    soft: Vec<f32>,
    time: Vec<f64>,
    /// Bits received; hard decisions of the latest 64, newest in bit 0.
    n: u64,
    hist: u64,
    /// Frame syncs waiting for their header: (first header bit, inverted).
    pending: Vec<(u64, bool)>,
    /// Late-entry candidates: (index of the sync pattern's last bit, inverted).
    cands: Vec<(u64, bool)>,
    lock: Option<Lock>,
    stats: DstarStats,
    /// Time of the last valid header or sync pattern.
    alive: Option<f64>,
}

impl Default for Framer {
    fn default() -> Self {
        Self::new()
    }
}

impl Framer {
    pub fn new() -> Framer {
        Framer { soft: vec![0.0; RING], time: vec![0.0; RING], n: 0, hist: 0, pending: Vec::with_capacity(4), cands: Vec::with_capacity(8), lock: None, stats: DstarStats::default(), alive: None }
    }

    pub fn stats(&self) -> DstarStats {
        self.stats
    }

    /// A transmission is being followed.
    pub fn locked(&self) -> bool {
        self.lock.is_some()
    }

    /// Time of the last valid header or sync pattern.
    pub fn last_alive(&self) -> Option<f64> {
        self.alive
    }

    /// The header of the transmission followed now.
    pub fn header(&self) -> Option<Header> {
        self.lock.as_ref().and_then(|l| l.header)
    }

    #[inline]
    fn hard(&self, i: u64) -> u64 {
        (self.soft[(i & RING_MASK) as usize] > 0.0) as u64
    }

    #[inline]
    fn t(&self, i: u64) -> f64 {
        self.time[(i & RING_MASK) as usize]
    }

    /// Bits `from..from+len` as a value, the first bit most significant.
    fn word(&self, from: u64, len: u32) -> u64 {
        (0..len as u64).fold(0u64, |v, k| v << 1 | self.hard(from + k))
    }

    fn errors(&self, from: u64, pat: u64, len: u32, inverted: bool) -> u32 {
        let mask = if len == 64 { u64::MAX } else { (1u64 << len) - 1 };
        let w = self.word(from, len) ^ if inverted { mask } else { 0 };
        (w ^ pat).count_ones()
    }

    /// One soft bit (positive = 1) at `time` s.
    pub fn push(&mut self, soft: f32, time: f64, out: &mut Vec<DstarEvent>) {
        let i = self.n;
        self.soft[(i & RING_MASK) as usize] = soft;
        self.time[(i & RING_MASK) as usize] = time;
        self.n += 1;
        self.hist = self.hist << 1 | (soft > 0.0) as u64;
        // Frame sync: a header follows.
        let m31 = (1u64 << FS_LEN) - 1;
        let w = self.hist & m31;
        for inv in [false, true] {
            let e = (w ^ if inv { m31 } else { 0 } ^ FS_PATTERN).count_ones();
            if e <= FS_MAX_ERR && self.pending.len() < 4 && !self.pending.iter().any(|p| p.0 + 2 > self.n) {
                self.stats.frame_syncs += 1;
                self.pending.push((self.n, inv));
            }
        }
        // Late entry: sync patterns (not while a transmission is followed).
        if self.lock.is_none() {
            let m24 = (1u64 << DATA_BITS) - 1;
            let w = self.hist & m24;
            for inv in [false, true] {
                let e = (w ^ if inv { m24 } else { 0 } ^ SYNC_PATTERN).count_ones();
                if e <= SYNC_CAND_ERR && self.cands.len() < 8 {
                    self.cands.push((i, inv));
                }
            }
        }
        self.headers(out);
        if self.lock.is_none() {
            self.late_entry(out);
        }
        self.frames(out);
    }

    fn headers(&mut self, out: &mut Vec<DstarEvent>) {
        let mut k = 0;
        while k < self.pending.len() {
            let (start, inv) = self.pending[k];
            if self.n < start + HEADER_BITS as u64 {
                k += 1;
                continue;
            }
            self.pending.remove(k);
            let soft: Vec<f32> = (start..start + HEADER_BITS as u64).map(|i| {
                let v = self.soft[(i & RING_MASK) as usize];
                if inv { -v } else { v }
            }).collect();
            let (h, corrected) = decode_header(&soft);
            let Some(h) = h else {
                self.stats.headers_bad += 1;
                continue;
            };
            self.stats.headers_ok += 1;
            self.stats.last_corrected = corrected;
            let t0 = self.t(start.saturating_sub(16));
            if self.lock.is_some() {
                self.end(EndReason::NewHeader, out);
            }
            self.pending.clear();
            self.cands.clear();
            self.alive = Some(self.t(start + HEADER_BITS as u64 - 1));
            self.stats.transmissions += 1;
            self.lock = Some(Lock { inverted: inv, next: start + HEADER_BITS as u64, frame_no: 0, misses: 0, start: t0, last_good: self.t(start + HEADER_BITS as u64 - 1), frames: 0, header: Some(h), slow: SlowData::default(), half: None });
            out.push(DstarEvent::Start { time: t0, header: Some(h) });
            return;
        }
    }

    /// A candidate whose next sync pattern is where it should be: locked,
    /// the superframe between them replayed for its slow data.
    fn late_entry(&mut self, out: &mut Vec<DstarEvent>) {
        let n = self.n;
        // Candidates older than a superframe and the slip are done with.
        let mut found = None;
        let mut k = 0;
        while k < self.cands.len() {
            let (end, inv) = self.cands[k];
            let target = end + SUPERFRAME_BITS as u64;
            if n < target + 2 {
                k += 1;
                continue;
            }
            self.cands.remove(k);
            let best = (-1i64..=1).map(|o| ((target as i64 + o) as u64, self.errors((target as i64 + o) as u64 + 1 - DATA_BITS as u64, SYNC_PATTERN, DATA_BITS as u32, inv))).min_by_key(|x| x.1);
            if let Some((e2, err)) = best {
                if err <= SYNC_CONFIRM_ERR && found.is_none() {
                    found = Some((end, e2, inv));
                }
            }
        }
        let Some((first_end, _, inv)) = found else { return };
        self.cands.clear();
        self.stats.late += 1;
        self.stats.transmissions += 1;
        // The frame holding the first sync pattern starts 95 bits before its
        // last bit.
        let start = first_end + 1 - FRAME_BITS as u64;
        let t0 = self.t(start);
        self.alive = Some(self.t(first_end));
        self.lock = Some(Lock { inverted: inv, next: start, frame_no: 0, misses: 0, start: t0, last_good: t0, frames: 0, header: None, slow: SlowData::default(), half: None });
        out.push(DstarEvent::Start { time: t0, header: None });
    }

    /// The frames of the transmission followed, as their bits arrive (one
    /// bit of look-ahead for the alignment).
    fn frames(&mut self, out: &mut Vec<DstarEvent>) {
        while let Some(l) = self.lock.as_ref() {
            let s = l.next;
            if self.n < s + FRAME_BITS as u64 + 2 {
                return;
            }
            let (inv, frame_no) = (l.inverted, l.frame_no);
            // End pattern in place of the voice.
            let end = (-1i64..=1).map(|o| self.errors((s as i64 + o).max(0) as u64, END_PATTERN, END_LEN, inv)).min().unwrap_or(u32::MAX);
            if end <= END_MAX_ERR {
                let t = self.t(s + END_LEN as u64);
                if let Some(l) = self.lock.as_mut() {
                    l.last_good = t;
                }
                self.alive = Some(t);
                self.end(EndReason::Terminator, out);
                return;
            }
            let mut s = s;
            if frame_no == 0 {
                let d = s + VOICE_BITS as u64;
                let (o, e) = (-1i64..=1).map(|o| (o, self.errors((d as i64 + o) as u64, SYNC_PATTERN, DATA_BITS as u32, inv))).min_by_key(|x| x.1).unwrap_or((0, u32::MAX));
                let l = self.lock.as_mut().expect("locked");
                l.half = None;
                if e <= SYNC_LOCKED_ERR {
                    s = (s as i64 + o) as u64;
                    let t = self.time[((s + FRAME_BITS as u64 - 1) & RING_MASK) as usize];
                    let l = self.lock.as_mut().expect("locked");
                    l.misses = 0;
                    l.last_good = t;
                    self.alive = Some(t);
                    self.stats.syncs += 1;
                } else {
                    self.stats.sync_missed += 1;
                    l.misses += 1;
                    if l.misses >= MAX_MISSES {
                        self.end(EndReason::SyncLost, out);
                        return;
                    }
                }
            } else {
                let d = s + VOICE_BITS as u64;
                // Soft values with the neighbours' spill taken out (the
                // slow data has no code: an isolated bit, as in 1010, is
                // the weak one), descrambled, in byte-bit order (= air
                // order: each byte is sent least significant bit first).
                let scr = data_scrambler();
                let c = ISI_C;
                let at = |i: u64| self.soft[(i & RING_MASK) as usize];
                let mut soft = [0f32; 24];
                let mut air = 0u32;
                for (k, v) in soft.iter_mut().enumerate() {
                    let i = d + k as u64;
                    let x = at(i) - c * (at(i - 1) + at(i + 1));
                    air = air << 1 | ((x > 0.0) ^ inv) as u32;
                    let flip = inv ^ (scr >> (23 - k) & 1 == 1);
                    *v = if flip { -x } else { x };
                }
                let bytes = slow_bytes(air);
                let t = self.t(d + DATA_BITS as u64 - 1);
                let l = self.lock.as_mut().expect("locked");
                if frame_no % 2 == 1 {
                    l.half = Some((bytes, soft));
                } else if let Some((h, hs)) = l.half.take() {
                    let b = [h[0], h[1], h[2], bytes[0], bytes[1], bytes[2]];
                    let mut s48 = [0f32; 48];
                    s48[..24].copy_from_slice(&hs);
                    s48[24..].copy_from_slice(&soft);
                    match l.slow.block_soft(&b, &s48) {
                        Some(SlowOut::Text(text)) => out.push(DstarEvent::Text { time: t, text }),
                        Some(SlowOut::Header(h)) if l.header.is_none() => {
                            l.header = Some(h);
                            out.push(DstarEvent::Identity { time: t, header: h });
                        }
                        _ => {}
                    }
                }
            }
            self.stats.frames += 1;
            let l = self.lock.as_mut().expect("locked");
            l.frames += 1;
            l.frame_no = (frame_no + 1) % SUPERFRAME;
            l.next = s + FRAME_BITS as u64;
        }
    }

    fn end(&mut self, reason: EndReason, out: &mut Vec<DstarEvent>) {
        if let Some(l) = self.lock.take() {
            let text = l.slow.text().map(str::to_string);
            out.push(DstarEvent::End { time: l.last_good, reason, duration: (l.last_good - l.start).max(0.0), frames: l.frames, header: l.header, text });
        }
    }

    /// End of the input: the transmission followed, if any, is closed.
    pub fn finish(&mut self, out: &mut Vec<DstarEvent>) {
        self.end(EndReason::EndOfInput, out);
    }
}

// ------------------------------------------------------------------ decoder

/// Channel samples -> D-STAR transmissions.
pub struct DstarDecoder {
    demod: demod::Demod,
    framer: Framer,
    bits: Vec<(f32, f64)>,
}

impl DstarDecoder {
    /// `sample_rate`: complex channel samples, the signal near 0 Hz (20 to
    /// 400 kHz).
    pub fn new(sample_rate: f64) -> DstarDecoder {
        DstarDecoder { demod: demod::Demod::new(sample_rate), framer: Framer::new(), bits: Vec::with_capacity(2048) }
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<DstarEvent>) {
        self.bits.clear();
        self.demod.process(x, &mut self.bits);
        for &(s, t) in &self.bits {
            self.framer.push(s, t, out);
        }
    }

    pub fn finish(&mut self, out: &mut Vec<DstarEvent>) {
        self.framer.finish(out);
    }

    pub fn locked(&self) -> bool {
        self.framer.locked()
    }

    pub fn last_alive(&self) -> Option<f64> {
        self.framer.last_alive()
    }

    pub fn stats(&self) -> DstarStats {
        self.framer.stats()
    }

    /// Channel time processed, s.
    pub fn time(&self) -> f64 {
        self.demod.time()
    }

    /// Heap held, bytes (approximate).
    pub fn heap_bytes(&self) -> usize {
        self.demod.heap_bytes() + RING * 12 + self.bits.capacity() * 16
    }
}

#[cfg(test)]
mod tests {
    use super::synth::{self, TxSpec};
    use super::*;
    use crate::nx::synth::Rng;

    fn test_header() -> Header {
        Header::build([0x40, 0, 0], "QX0RPT G", "QX0RPT B", "CQCQCQ", "QX1ABC", "PROV")
    }

    #[test]
    fn scrambler_first_bytes_are_the_published_ones() {
        // First 24 bits as bytes least significant bit first: the slow-data
        // values; most significant bit first: the header sequence.
        let s = scrambler(24);
        let lsb: Vec<u8> = s.chunks(8).map(|c| c.iter().enumerate().fold(0u8, |v, (k, &b)| v | b << k)).collect();
        let msb: Vec<u8> = s.chunks(8).map(|c| c.iter().fold(0u8, |v, &b| v << 1 | b)).collect();
        assert_eq!(lsb, [0x70, 0x4F, 0x93]);
        assert_eq!(msb, [0x0E, 0xF2, 0xC9]);
        // Period 127.
        let long = scrambler(254);
        assert_eq!(long[..127], long[127..]);
    }

    #[test]
    fn patterns_as_bytes() {
        // Sync pattern = 0x55 0x2D 0x16, end = 0x55 x4 0xC8 0x7A, all sent
        // least significant bit first.
        let air = |bytes: &[u8]| bytes.iter().fold(0u64, |v, &b| v << 8 | b.reverse_bits() as u64);
        assert_eq!(air(&[0x55, 0x2D, 0x16]), SYNC_PATTERN);
        assert_eq!(air(&[0x55, 0x55, 0x55, 0x55, 0xC8, 0x7A]), END_PATTERN);
        assert_eq!(slow_bytes(SYNC_PATTERN as u32 ^ data_scrambler()), [0x55, 0x2D, 0x16]);
    }

    #[test]
    fn interleaver_is_a_permutation_with_the_two_row_lengths() {
        let mut seen = vec![false; HEADER_BITS];
        for c in 0..HEADER_BITS {
            let t = interleave_pos(c);
            assert!(!seen[t]);
            seen[t] = true;
        }
        // The first row: coded bits 0, 24, ..., 648 (28); row 12 starts at 12.
        assert_eq!(interleave_pos(648), 27);
        assert_eq!(interleave_pos(1), 28);
        assert_eq!(interleave_pos(12), 336);
        assert_eq!(interleave_pos(636), 336 + 26);
        assert_eq!(interleave_pos(13), 336 + 27);
    }

    #[test]
    fn header_round_trip() {
        let h = test_header();
        let air = encode_header(&h);
        assert_eq!(air.len(), HEADER_BITS);
        let soft: Vec<f32> = air.iter().map(|&b| if b == 1 { 1.0 } else { -1.0 }).collect();
        let (got, corrected) = decode_header(&soft);
        assert_eq!(got, Some(h));
        assert_eq!(corrected, 0);
        assert_eq!(h.text(), "from QX1ABC/PROV to CQCQCQ · repeater QX0RPT B, towards QX0RPT G");
        let d = Header::build([0, 0, 0], "DIRECT", "DIRECT", "CQCQCQ", "QX2DEF", "");
        assert_eq!(d.text(), "from QX2DEF to CQCQCQ · direct");
    }

    /// Scattered bit errors in the 660 bits: the decoder corrects them up to
    /// a point, and beyond it the P_FCS rejects the header (never a wrong
    /// one). Returns the success fraction for `k` errors.
    fn corrected_fraction(k: usize, trials: u32, rng: &mut Rng) -> (f64, u32) {
        let h = test_header();
        let air = encode_header(&h);
        let (mut ok, mut wrong) = (0u32, 0u32);
        for _ in 0..trials {
            let mut soft: Vec<f32> = air.iter().map(|&b| if b == 1 { 1.0 } else { -1.0 }).collect();
            let mut flipped = 0;
            while flipped < k {
                let i = (rng.next_u64() % HEADER_BITS as u64) as usize;
                if soft[i] * if air[i] == 1 { 1.0 } else { -1.0 } > 0.0 {
                    soft[i] = -soft[i];
                    flipped += 1;
                }
            }
            match decode_header(&soft).0 {
                Some(g) if g == h => ok += 1,
                Some(_) => wrong += 1,
                None => {}
            }
        }
        (ok as f64 / trials as f64, wrong)
    }

    #[test]
    fn viterbi_corrects_scattered_errors() {
        let mut rng = Rng(77);
        let mut all_ok_up_to = 0;
        let mut half_at = None;
        for k in (2..=80).step_by(2) {
            let (f, wrong) = corrected_fraction(k, 200, &mut rng);
            assert_eq!(wrong, 0, "{k} errors: a wrong header passed the P_FCS");
            if f == 1.0 && all_ok_up_to == k - 2 {
                all_ok_up_to = k;
            }
            if f < 0.5 && half_at.is_none() {
                half_at = Some(k);
            }
        }
        println!("Viterbi: 200/200 headers up to {all_ok_up_to} scattered errors in 660; under 50 % from {half_at:?}");
        assert!(all_ok_up_to >= 6, "{all_ok_up_to}");
        assert!(half_at.is_some_and(|k| k >= 24), "{half_at:?}");
    }

    #[test]
    fn crc_rejects_a_damaged_header() {
        let h = test_header();
        assert!(Header::parse(&h.bytes).is_some());
        for i in 0..HEADER_BYTES {
            for bit in [0x01u8, 0x10, 0x80] {
                let mut b = h.bytes;
                b[i] ^= bit;
                assert!(Header::parse(&b).is_none(), "byte {i} bit {bit:#x}");
            }
        }
        // Through the coding: a burst far beyond the code's reach.
        let air = encode_header(&h);
        let mut soft: Vec<f32> = air.iter().map(|&b| if b == 1 { 1.0 } else { -1.0 }).collect();
        for v in soft.iter_mut().skip(100).step_by(3).take(120) {
            *v = -*v;
        }
        assert_eq!(decode_header(&soft).0, None);
    }

    #[test]
    fn slow_data_text_and_header_reassembly() {
        let h = test_header();
        let blocks = synth::slow_blocks(&h, Some(*b"HELLO FROM ETERE OK "));
        assert_eq!(blocks.len(), 13);
        let mut s = SlowData::default();
        let mut got = Vec::new();
        // Out of order start: from the middle of the cycle, twice round
        // (the text needs each part twice).
        for k in 0..26 {
            if let Some(o) = s.block(&blocks[(k + 6) % 13]) {
                got.push(o);
            }
        }
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(got.contains(&SlowOut::Header(h)) && got.contains(&SlowOut::Text("HELLO FROM ETERE OK".into())), "{got:?}");
        // Through the scrambled air bits.
        for b in &blocks {
            let a = slow_air([b[0], b[1], b[2]]);
            assert_eq!(slow_bytes(a), [b[0], b[1], b[2]]);
        }
        // A damaged character: the part is not taken; a printable but wrong
        // one is not shown until two copies agree.
        let mut s = SlowData::default();
        let mut bad = blocks[1];
        bad[2] = 0x07;
        let mut wrong = blocks[2];
        wrong[3] ^= 0x02;
        for b in [blocks[0], bad, wrong, blocks[3], blocks[0], bad, blocks[2], blocks[3]] {
            assert_eq!(s.block(&b), None);
        }
        assert_eq!(s.text(), None);
        assert_eq!(s.block(&blocks[1]), None);
        assert_eq!(s.block(&blocks[2]), None);
        assert_eq!(s.block(&blocks[1]), Some(SlowOut::Text("HELLO FROM ETERE OK".into())));
        // Header copies each with one damaged block, in different places:
        // the sums by position give it at the second copy (hard bits: the
        // damaged bits sum to 0, the least sure, and are tried turned).
        let mut s = SlowData::default();
        let hb = &blocks[4..];
        let mut out = Vec::new();
        for round in 0..4 {
            for (k, b) in hb.iter().enumerate() {
                let mut b = *b;
                if k == round * 2 {
                    b[3] ^= 0x40;
                }
                if let Some(o) = s.block(&b) {
                    out.push((round, o));
                }
            }
        }
        assert_eq!(out, vec![(1, SlowOut::Header(h))]);
        // The same with a character radios do not send in a call sign: the
        // copy with turned bits is not trusted, the header comes one copy
        // later, when the sums read right as they are.
        let odd = Header::build([0, 0, 0], "QX0RPT G", "QX0RPT B", "CQCQCQ", "qx1abc", "TEST");
        assert!(h.call_sign_characters_only() && !odd.call_sign_characters_only());
        let blocks = synth::slow_blocks(&odd, None);
        let hb = &blocks[blocks.len() - 9..];
        let mut s = SlowData::default();
        let mut out = Vec::new();
        for round in 0..4 {
            for (k, b) in hb.iter().enumerate() {
                let mut b = *b;
                if k == round * 2 {
                    b[3] ^= 0x40;
                }
                if let Some(o) = s.block(&b) {
                    out.push((round, o));
                }
            }
        }
        assert_eq!(out, vec![(2, SlowOut::Header(odd))]);
    }

    fn air(spec: &TxSpec, fs: f64, offset: f64, ebn0: Option<f64>, seed: u64) -> Vec<Complex32> {
        let sigma = 0.1;
        let a = ebn0.map_or(1.0, |e| synth::amplitude_for(fs, sigma, e));
        let mut g = synth::modulator(fs, offset, a);
        let mut rng = Rng(seed | 1);
        let mut x = Vec::new();
        g.silence(0.2, &mut x);
        g.burst(&synth::tx_bits(spec, &mut rng), &mut x);
        g.silence(0.3, &mut x);
        if ebn0.is_some() {
            for v in &mut x {
                let (p, q) = rng.gauss();
                *v += Complex32::new((sigma * p) as f32, (sigma * q) as f32);
            }
        }
        x
    }

    fn run(fs: f64, x: &[Complex32]) -> (Vec<DstarEvent>, DstarStats) {
        let mut d = DstarDecoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(2731) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        (ev, d.stats())
    }

    #[test]
    fn clean_transmission_at_several_rates() {
        let (h, text) = synth::invented(3);
        let spec = TxSpec { header: h, text: Some(text), frames: 120, cut_bits: 0 };
        for fs in [72_000.0, 24_000.0, 48_000.0, 100_000.0] {
            let (ev, st) = run(fs, &air(&spec, fs, 0.0, None, 1));
            assert!(matches!(ev.first(), Some(DstarEvent::Start { header: Some(g), .. }) if *g == h), "fs {fs}: {ev:#?}");
            assert!(ev.iter().any(|e| matches!(e, DstarEvent::Text { text: t, .. } if t.as_bytes() == text.trim_ascii_end())), "fs {fs}: {ev:#?}");
            match ev.last() {
                Some(DstarEvent::End { reason, frames, duration, .. }) => {
                    assert_eq!(*reason, EndReason::Terminator, "fs {fs}");
                    assert_eq!(*frames, 120, "fs {fs}");
                    assert!((duration - 120.0 * 0.02 - 0.15).abs() < 0.05, "fs {fs}: {duration}");
                }
                e => panic!("fs {fs}: {e:?}"),
            }
            assert_eq!(st.sync_missed, 0, "fs {fs}");
        }
    }

    #[test]
    fn offsets_and_noise() {
        for off in [-3_000.0, 0.0, 3_000.0] {
            let mut ok = 0;
            for k in 0..10u32 {
                let (h, text) = synth::invented(k);
                let spec = TxSpec { header: h, text: Some(text), frames: 60, cut_bits: 0 };
                let (ev, _) = run(72_000.0, &air(&spec, 72_000.0, off, Some(14.0), 100 + k as u64));
                if ev.iter().any(|e| matches!(e, DstarEvent::Start { header: Some(g), .. } if *g == h)) {
                    ok += 1;
                }
                // Never a header that was not sent.
                assert!(ev.iter().all(|e| !matches!(e, DstarEvent::Start { header: Some(g), .. } | DstarEvent::Identity { header: g, .. } if *g != h)));
            }
            assert!(ok >= 9, "offset {off}: {ok}/10");
        }
    }

    #[test]
    fn late_entry_gets_the_identity_from_the_slow_data() {
        let (h, text) = synth::invented(5);
        for cut in [0usize, 700, 1500] {
            let spec = TxSpec { header: h, text: Some(text), frames: 150, cut_bits: synth::header_end_bits() + cut };
            let (ev, st) = run(72_000.0, &air(&spec, 72_000.0, 1_500.0, Some(16.0), 9 + cut as u64));
            assert!(matches!(ev.first(), Some(DstarEvent::Start { header: None, .. })), "{ev:#?}");
            assert!(ev.iter().any(|e| matches!(e, DstarEvent::Identity { header: g, time } if *g == h && *time < 0.2 + 3.0)), "{ev:#?}");
            assert_eq!(st.late, 1);
        }
    }

    #[test]
    fn late_entry_identity_at_12_db() {
        // Weak copies of the header in the slow data add up (soft sums by
        // position), the neighbours' spill taken out.
        let mut ok = 0;
        for k in 0..20u32 {
            let (h, text) = synth::invented(k);
            let spec = TxSpec { header: h, text: Some(text), frames: 147, cut_bits: synth::header_end_bits() };
            let (ev, _) = run(72_000.0, &air(&spec, 72_000.0, 0.0, Some(12.0), 3 + k as u64));
            for e in &ev {
                if let DstarEvent::Identity { header, .. } = e {
                    assert_eq!(*header, h);
                }
            }
            if ev.iter().any(|e| matches!(e, DstarEvent::Identity { time, .. } if *time < 3.2)) {
                ok += 1;
            }
        }
        assert!(ok >= 18, "{ok}/20");
    }

    #[test]
    fn noise_alone_gives_nothing() {
        let mut rng = Rng(99);
        let x: Vec<Complex32> = (0..(72_000 * 20))
            .map(|_| {
                let (a, b) = rng.gauss();
                Complex32::new(a as f32, b as f32)
            })
            .collect();
        let (ev, st) = run(72_000.0, &x);
        assert!(ev.is_empty(), "{ev:?} {st:?}");
    }

    #[test]
    fn bands() {
        assert!(in_band(145.375e6) && in_band(438.5e6) && in_band(1_297.0e6));
        assert!(!in_band(146.5e6) && !in_band(446.0e6) && !in_band(161.975e6));
    }
}
