//! dPMR (ETSI TS 102 490, the licence-free digital radios at 446 MHz):
//! recognition of the transmissions on the tuned channel, who is calling
//! whom, the mode, the channel code, the short user text ("slow data"), the
//! end-of-call status and the voice frames. Nothing in TS 102 490 is
//! encrypted.
//!
//! # Format (TS 102 490 V1.9.1)
//!
//! 4FSK, 2400 symbols/s, the dibit mapping of DMR and NXDN (01 = +3 =
//! +1050 Hz, 00 = +1, 10 = -1, 11 = -3; table 12.1), root raised cosine
//! 0.2, 6.25 kHz channels: the modulation of NXDN 4800, so the front end of
//! [`crate::nx`] is shared. Every field is sent most significant bit first
//! (clause 9.0).
//!
//! * Header (384 bits with the minimum preamble, clause 5.2, 9.5): preamble
//!   (`5F` repeated, at least 72 bits), FS1 `57FF5F75D577` (FS4
//!   `FD55F5DF7FDD`, its symbol-wise negation, for a packet-data header),
//!   HI0 120 bits, channel code 24 bits, HI1 120 bits (the same as HI0).
//!   HI: HT 4, called ID 24, own ID 24, M 3, V 2, F 2, reserved 2, CI 11 =
//!   72 bits, CRC-8 (x^8 + x^2 + x + 1) = 80, each byte a shortened Hamming
//!   (12,8) word (table 7.1) = 120, interleaver 12 x 10 (table 7.3: written
//!   by columns, read by rows), scrambled (clause 7.4).
//! * Payload frame (384 bits, 80 ms; four make a 320 ms superframe, clause
//!   4.2.2, 5.1): FS2 `5FF77D` (frames 1 and 3) or the channel code (frames
//!   2 and 4), CCH 72 bits, TCH 4 x 72 bits. CCH: FN 2, an ID half 12 (FN 0
//!   called upper, 1 called lower, 2 own upper, 3 own lower), M 3, V 2, F
//!   2, reserved 2, SLD 18 = 41 bits, CRC-7 (x^7 + x^3 + 1) = 48, Hamming per
//!   byte = 72, interleaver 12 x 6 (table 7.2), scrambled. Voice: only the
//!   CCH is scrambled, the TCH is four 72-bit vocoder frames as they are
//!   (clause 9.1). Type 1 / 2 data: CCH and the 288 payload bits are
//!   scrambled as one block (clauses 9.2, 9.3); type 2: four blocks of 5
//!   bytes + one 0 bit + CRC-7, Hamming per byte, 12 x 6 interleaver.
//! * End frame (96 bits, clause 5.3, 9.6): FS3 `7DDFF5`, then twice the
//!   same 36 bits (ET 2, ARQ 2, WAIT 4, STAT 5, reserved 4 = 17, CRC-7 = 24,
//!   Hamming = 36), each copy scrambled from the scrambler's start.
//! * Scrambler (clause 7.4, figure 3): x^9 + x^5 + 1, register all ones at
//!   the start of every block: FF 83 DF 17 ...
//! * CRCs: register zero, most significant bit first, remainder appended
//!   as it is (the specification gives only the polynomials; the open
//!   decoder dsdcc `dpmr.cpp` checks them the same way).
//! * Channel code (clause 6.1.5, tables 6.1 / 6.2): 63 words of 12 bits,
//!   each bit sent as a dibit (0 -> 01, 1 -> 11). Table order: 16 of group A
//!   (initial mode, ISF), 31 reserved, 16 of group B (configured mode, CSF).
//! * Addresses: group A (clause 8.1.1): common ID (8 bits) and sixteen
//!   ones; group B (annex A.2): seven characters through the function B2
//!   ([`b2`]); all-call values of table A.3.
//!
//! What is not in the text: the vocoder of the TCH (see [`VoiceJudge`]) and
//! the meaning of user data (slow data, type 1 / 2 / 3 payload, status
//! numbers): user data is shown only as printable text when a slow-data
//! message is complete, otherwise counted.

pub mod decoder;
pub mod synth;
#[cfg(test)]
mod tests;

use crate::dmr::ambe::AmbeFrame;
use crate::nx::conv;

pub use decoder::{DpmrCore, DpmrDecoder, DpmrEvent, DpmrStats, EndReason};

pub const SYMBOL_RATE: f64 = 2400.0;
pub const BIT_RATE: f64 = 4800.0;
pub const FRAME_BITS: usize = 384;
pub const FRAME_SYMBOLS: usize = 192;
/// Frame syncs (clause 6.1).
pub const FS1: u64 = 0x57FF_5F75_D577;
pub const FS4: u64 = 0xFD55_F5DF_7FDD;
pub const FS2: u64 = 0x5F_F77D;
pub const FS3: u64 = 0x7D_DFF5;
pub const FS1_SYMBOLS: usize = 24;
pub const FS2_SYMBOLS: usize = 12;
/// Preamble byte (clause 6.1.6) and the minimum preamble, bits.
pub const PREAMBLE_BYTE: u64 = 0x5F;
pub const PREAMBLE_BITS: usize = 72;
/// Header after the preamble: FS1 48, HI0 120, CC 24, HI1 120.
pub const HEADER_BITS: usize = 312;
pub const HI_BITS: usize = 120;
pub const CCH_BITS: usize = 72;
pub const TCH_BITS: usize = 288;
pub const END_BITS: usize = 96;
/// Outer (+-3) deviation, Hz (clause 12.2.2.1).
pub const OUTER_DEVIATION_HZ: f64 = 1050.0;

/// The frequency band of dPMR 446 (clause 12.1.1).
pub fn in_band(hz: f64) -> bool {
    (446.0e6..=446.2e6).contains(&hz)
}

// ------------------------------------------------------------------ CRC, scrambler, Hamming

/// CRC of `bits` (0/1, most significant first), `n` bits, generator `poly`
/// without its x^n term, register zero at the start.
pub fn crc(bits: &[u8], poly: u32, n: u32) -> u32 {
    let mask = (1u32 << n) - 1;
    let mut reg = 0u32;
    for &b in bits {
        let fb = (b as u32 & 1) ^ (reg >> (n - 1) & 1);
        reg = (reg << 1) & mask;
        if fb == 1 {
            reg ^= poly;
        }
    }
    reg
}

/// x^7 + x^3 + 1 (CCH, END, type 2 data blocks).
pub const CRC7: (u32, u32) = (0x09, 7);
/// x^8 + x^2 + x + 1 (HI).
pub const CRC8: (u32, u32) = (0x07, 8);

/// XORs the scrambler sequence (x^9 + x^5 + 1, register all ones) onto
/// `bits` from the sequence's start.
pub fn scramble(bits: &mut [u8]) {
    // S9..S1 in bits 8..0; output S1, new S9 = S5 xor S1.
    let mut s: u16 = 0x1FF;
    for b in bits.iter_mut() {
        let o = s & 1;
        *b ^= o as u8;
        let fb = o ^ (s >> 4 & 1);
        s = s >> 1 | fb << 8;
    }
}

/// Parity C3..C0 of each data bit X7..X1, 1 (table 7.1); equal to x^(i+4)
/// mod (x^4 + x + 1) for data bit i.
const HAMMING_ROWS: [u8; 8] = [0b1110, 0b0111, 0b1010, 0b0101, 0b1011, 0b1100, 0b0110, 0b0011];

fn hamming_parity(d: u8) -> u8 {
    let mut p = 0u8;
    for (i, row) in HAMMING_ROWS.iter().enumerate() {
        if d >> (7 - i) & 1 == 1 {
            p ^= row;
        }
    }
    p
}

/// Shortened Hamming (12,8): the byte followed by its 4 parity bits.
pub fn hamming_encode(d: u8) -> u16 {
    (d as u16) << 4 | hamming_parity(d) as u16
}

/// Decodes a 12-bit word: the byte and the bits corrected (0 or 1), `None`
/// if the syndrome is not that of a single error.
pub fn hamming_decode(w: u16) -> Option<(u8, u32)> {
    let d = (w >> 4) as u8;
    let syn = hamming_parity(d) ^ (w & 0xF) as u8;
    if syn == 0 {
        return Some((d, 0));
    }
    if syn.count_ones() == 1 {
        return Some((d, 1));
    }
    let i = HAMMING_ROWS.iter().position(|&r| r == syn)?;
    Some((d ^ (0x80 >> i), 1))
}

/// Interleaver of `rows` = 12 by `cols` (tables 7.2 / 7.3): written by
/// columns, read by rows; on-air bit `k` is coded bit `(k mod cols) * 12 +
/// k div cols`.
pub fn interleave_index(k: usize, cols: usize) -> usize {
    (k % cols) * 12 + k / cols
}

pub fn interleave(coded: &[u8], cols: usize) -> Vec<u8> {
    (0..coded.len()).map(|k| coded[interleave_index(k, cols)]).collect()
}

pub fn deinterleave(air: &[u8], cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; air.len()];
    for (k, &b) in air.iter().enumerate() {
        out[interleave_index(k, cols)] = b;
    }
    out
}

/// Bits + CRC, Hamming per byte (bits must be a multiple of 8).
fn fec_encode(bits: &[u8], crc_spec: (u32, u32)) -> Vec<u8> {
    let mut b = bits.to_vec();
    conv::push_bits(crc(bits, crc_spec.0, crc_spec.1) as u64, crc_spec.1 as usize, &mut b);
    let mut out = Vec::with_capacity(b.len() / 8 * 12);
    for byte in b.chunks(8) {
        conv::push_bits(hamming_encode(conv::value(byte) as u8) as u64, 12, &mut out);
    }
    out
}

/// Inverse of [`fec_encode`]: the data bits (without the CRC) and the bits
/// corrected, if every word decodes and the CRC holds.
fn fec_decode(coded: &[u8], data_bits: usize, crc_spec: (u32, u32)) -> Option<(Vec<u8>, u32)> {
    let mut b = Vec::with_capacity(coded.len() / 12 * 8);
    let mut fixed = 0;
    for w in coded.chunks(12) {
        let (d, e) = hamming_decode(conv::value(w) as u16)?;
        fixed += e;
        conv::push_bits(d as u64, 8, &mut b);
    }
    let rx = conv::value(&b[data_bits..data_bits + crc_spec.1 as usize]) as u32;
    (crc(&b[..data_bits], crc_spec.0, crc_spec.1) == rx).then(|| {
        b.truncate(data_bits);
        (b, fixed)
    })
}

// ------------------------------------------------------------------ fields

/// Header information (clause 5.2, 9.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hi {
    pub ht: u8,
    pub called: u32,
    pub own: u32,
    pub mode: u8,
    pub version: u8,
    pub format: u8,
    pub reserved: u8,
    pub ci: u16,
}

impl Hi {
    pub fn bits(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(72);
        conv::push_bits(self.ht as u64, 4, &mut b);
        conv::push_bits(self.called as u64, 24, &mut b);
        conv::push_bits(self.own as u64, 24, &mut b);
        conv::push_bits(self.mode as u64, 3, &mut b);
        conv::push_bits(self.version as u64, 2, &mut b);
        conv::push_bits(self.format as u64, 2, &mut b);
        conv::push_bits(self.reserved as u64, 2, &mut b);
        conv::push_bits(self.ci as u64, 11, &mut b);
        b
    }

    pub fn from_bits(b: &[u8]) -> Hi {
        let v = |a: usize, n: usize| conv::value(&b[a..a + n]);
        Hi {
            ht: v(0, 4) as u8,
            called: v(4, 24) as u32,
            own: v(28, 24) as u32,
            mode: v(52, 3) as u8,
            version: v(55, 2) as u8,
            format: v(57, 2) as u8,
            reserved: v(59, 2) as u8,
            ci: v(61, 11) as u16,
        }
    }

    /// A header after which superframes follow (table 5.11).
    pub fn superframes_follow(&self) -> bool {
        matches!(self.ht, HT_START | HT_SYS_ACK | HT_SYS_DELIVERY)
    }

    /// A header after which an end frame follows.
    pub fn end_follows(&self) -> bool {
        matches!(self.ht, HT_CONNECT | HT_UNCONNECT | HT_SYS_REQUEST | HT_STATUS_RESPONSE | HT_STATUS_REQUEST)
    }
}

/// Header types (table 5.11).
pub const HT_START: u8 = 0;
pub const HT_CONNECT: u8 = 1;
pub const HT_UNCONNECT: u8 = 2;
pub const HT_ACK: u8 = 3;
pub const HT_SYS_REQUEST: u8 = 4;
pub const HT_SYS_ACK: u8 = 5;
pub const HT_SYS_DELIVERY: u8 = 6;
pub const HT_STATUS_RESPONSE: u8 = 7;
pub const HT_STATUS_REQUEST: u8 = 8;

/// Communication modes (table 5.7).
pub const M_VOICE: u8 = 0;
pub const M_VOICE_SLD: u8 = 1;
pub const M_DATA1: u8 = 2;
pub const M_DATA2: u8 = 3;
pub const M_DATA3: u8 = 4;
pub const M_VOICE_APPENDED: u8 = 5;

/// A mode whose payload frames carry voice (frames of mode 101 carry type 2
/// data when their SLD says so).
pub fn mode_has_voice(m: u8) -> bool {
    matches!(m, M_VOICE | M_VOICE_SLD | M_VOICE_APPENDED)
}

/// HI0 / HI1 on air (120 bits).
pub fn hi_encode(hi: &Hi) -> Vec<u8> {
    let mut air = interleave(&fec_encode(&hi.bits(), CRC8), 10);
    scramble(&mut air);
    air
}

/// One HI copy (120 air bits): the fields and the bits corrected.
pub fn hi_decode(air: &[u8]) -> Option<(Hi, u32)> {
    let mut a = air[..HI_BITS].to_vec();
    scramble(&mut a);
    let (b, e) = fec_decode(&deinterleave(&a, 10), 72, CRC8)?;
    Some((Hi::from_bits(&b), e))
}

/// Control channel of a payload frame (clause 5.1, 7.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cch {
    pub fn_: u8,
    pub id: u16,
    pub mode: u8,
    pub version: u8,
    pub format: u8,
    pub reserved: u8,
    pub sld: u32,
}

impl Cch {
    pub fn bits(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(48);
        conv::push_bits(self.fn_ as u64, 2, &mut b);
        conv::push_bits(self.id as u64, 12, &mut b);
        conv::push_bits(self.mode as u64, 3, &mut b);
        conv::push_bits(self.version as u64, 2, &mut b);
        conv::push_bits(self.format as u64, 2, &mut b);
        conv::push_bits(self.reserved as u64, 2, &mut b);
        conv::push_bits(self.sld as u64, 18, &mut b);
        b
    }

    pub fn from_bits(b: &[u8]) -> Cch {
        let v = |a: usize, n: usize| conv::value(&b[a..a + n]);
        Cch { fn_: v(0, 2) as u8, id: v(2, 12) as u16, mode: v(14, 3) as u8, version: v(17, 2) as u8, format: v(19, 2) as u8, reserved: v(21, 2) as u8, sld: v(23, 18) as u32 }
    }

    /// Slow data of mode 001 (clause 5.9.1): (flag, byte) twice.
    pub fn sld_bytes(&self) -> [(bool, u8); 2] {
        let s = self.sld;
        [(s >> 17 & 1 == 1, (s >> 9) as u8), (s >> 8 & 1 == 1, s as u8)]
    }

    /// The SLD of type 1 / 2 data (clause 5.9.2): (DP, format, cont,
    /// length).
    pub fn sld_data(&self) -> (u8, u8, bool, u8) {
        let s = self.sld;
        ((s >> 11 & 3) as u8, (s >> 7 & 0xF) as u8, s >> 6 & 1 == 1, (s & 0x3F) as u8)
    }
}

/// A CCH (72 air bits, already descrambled): fields and bits corrected.
pub fn cch_decode_clear(air: &[u8]) -> Option<(Cch, u32)> {
    let (b, e) = block41_decode(air)?;
    Some((Cch::from_bits(&b), e))
}

/// 41 bits + CRC-7 through Hamming and the 12 x 6 interleaver (72 bits, not
/// scrambled): the 41 bits and the bits corrected.
pub fn block41_decode(air: &[u8]) -> Option<(Vec<u8>, u32)> {
    let coded = deinterleave(&air[..72], 6);
    let mut b = Vec::with_capacity(48);
    let mut fixed = 0;
    for w in coded.chunks(12) {
        let (d, e) = hamming_decode(conv::value(w) as u16)?;
        fixed += e;
        conv::push_bits(d as u64, 8, &mut b);
    }
    let rx = conv::value(&b[41..48]) as u32;
    (crc(&b[..41], CRC7.0, CRC7.1) == rx).then(|| {
        b.truncate(41);
        (b, fixed)
    })
}

/// 41 bits to 72 coded bits (CRC-7, Hamming, 12 x 6), not scrambled.
pub fn block41_encode(bits41: &[u8]) -> Vec<u8> {
    let mut b = bits41[..41].to_vec();
    conv::push_bits(crc(&b, CRC7.0, CRC7.1) as u64, 7, &mut b);
    let mut coded = Vec::with_capacity(72);
    for byte in b.chunks(8) {
        conv::push_bits(hamming_encode(conv::value(byte) as u8) as u64, 12, &mut coded);
    }
    interleave(&coded, 6)
}

/// CCH on air, voice frame (scrambled alone).
pub fn cch_encode(c: &Cch) -> Vec<u8> {
    let mut a = block41_encode(&c.bits());
    scramble(&mut a);
    a
}

/// CCH and TCH of a type 1 / 2 data frame on air: the 72 coded CCH bits and
/// the 288 payload bits scrambled as one block.
pub fn data_frame_encode(c: &Cch, tch: &[u8]) -> Vec<u8> {
    let mut a = block41_encode(&c.bits());
    a.extend_from_slice(&tch[..TCH_BITS]);
    scramble(&mut a);
    a
}

/// The 288 payload bits of a data frame from its 360 air bits after the
/// sync (CCH + TCH, descrambled as one block).
pub fn data_tch(air360: &[u8]) -> Vec<u8> {
    let mut a = air360[..CCH_BITS + TCH_BITS].to_vec();
    scramble(&mut a);
    a.split_off(CCH_BITS)
}

/// Type 2 payload (288 bits, descrambled) from 20 bytes: four blocks of 5
/// bytes, one 0 bit, CRC-7, Hamming, 12 x 6 (clause 9.3).
pub fn data2_encode(bytes: &[u8; 20]) -> Vec<u8> {
    let mut out = Vec::with_capacity(TCH_BITS);
    for blk in bytes.chunks(5) {
        let mut b = Vec::with_capacity(41);
        for &x in blk {
            conv::push_bits(x as u64, 8, &mut b);
        }
        b.push(0);
        out.extend(block41_encode(&b));
    }
    out
}

/// The four blocks of a type 2 payload: 5 bytes each when the block's CRC
/// holds and its null bit is 0.
pub fn data2_decode(tch: &[u8]) -> [Option<[u8; 5]>; 4] {
    let mut out = [None; 4];
    for (k, o) in out.iter_mut().enumerate() {
        if let Some((b, _)) = block41_decode(&tch[72 * k..72 * k + 72]) {
            if b[40] == 0 {
                let mut v = [0u8; 5];
                for (i, x) in v.iter_mut().enumerate() {
                    *x = conv::value(&b[8 * i..8 * i + 8]) as u8;
                }
                *o = Some(v);
            }
        }
    }
    out
}

/// End information (clause 5.3, 9.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EndInfo {
    pub et: u8,
    pub arq: u8,
    pub wait: u8,
    pub stat: u8,
    pub reserved: u8,
}

impl EndInfo {
    pub fn bits(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(17);
        conv::push_bits(self.et as u64, 2, &mut b);
        conv::push_bits(self.arq as u64, 2, &mut b);
        conv::push_bits(self.wait as u64, 4, &mut b);
        conv::push_bits(self.stat as u64, 5, &mut b);
        conv::push_bits(self.reserved as u64, 4, &mut b);
        b
    }

    pub fn from_bits(b: &[u8]) -> EndInfo {
        let v = |a: usize, n: usize| conv::value(&b[a..a + n]) as u8;
        EndInfo { et: v(0, 2), arq: v(2, 2), wait: v(4, 4), stat: v(8, 5), reserved: v(13, 4) }
    }

    /// The status number, when the end type says one is sent.
    pub fn status(&self) -> Option<u8> {
        (self.et == 1).then_some(self.stat)
    }
}

/// The 72 END bits after FS3: twice the same 36 bits, each scrambled.
pub fn end_encode(e: &EndInfo) -> Vec<u8> {
    let mut b = e.bits();
    conv::push_bits(crc(&b, CRC7.0, CRC7.1) as u64, 7, &mut b);
    let mut coded = Vec::with_capacity(36);
    for byte in b.chunks(8) {
        conv::push_bits(hamming_encode(conv::value(byte) as u8) as u64, 12, &mut coded);
    }
    scramble(&mut coded);
    let mut out = coded.clone();
    out.extend_from_slice(&coded);
    out
}

fn end_copy(air: &[u8]) -> Option<(EndInfo, u32)> {
    let mut a = air[..36].to_vec();
    scramble(&mut a);
    let mut b = Vec::with_capacity(24);
    let mut fixed = 0;
    for w in a.chunks(12) {
        let (d, e) = hamming_decode(conv::value(w) as u16)?;
        fixed += e;
        conv::push_bits(d as u64, 8, &mut b);
    }
    let rx = conv::value(&b[17..24]) as u32;
    (crc(&b[..17], CRC7.0, CRC7.1) == rx).then(|| (EndInfo::from_bits(&b[..17]), fixed))
}

/// The END field (72 air bits after FS3): either copy valid; two valid
/// copies must agree.
/// How many of the two END copies decode (0, 1 or 2).
pub fn end_copies_valid(air: &[u8]) -> usize {
    end_copy(&air[..36]).is_some() as usize + end_copy(&air[36..72]).is_some() as usize
}

pub fn end_decode(air: &[u8]) -> Option<(EndInfo, u32)> {
    match (end_copy(&air[..36]), end_copy(&air[36..72])) {
        (Some(a), Some(b)) => (a.0 == b.0).then_some((a.0, a.1.min(b.1))),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

// ------------------------------------------------------------------ channel codes

/// The 63 channel codes (12 bits) in the order of tables 6.1 / 6.2: 16 of
/// group A, 31 reserved, 16 of group B. Taken from the binary column of the
/// text (the hexadecimal one is shifted by the extraction).
pub const CHANNEL_CODES: [u16; 63] = [
    0b000101000101, 0b000110100100, 0b000111010100, 0b000000010110, 0b000001100110, 0b000010000111, 0b000011110111, 0b001100000011, 0b001101110011, 0b001110010010, 0b001111100010, 0b001000100000, 0b001001010000,
    0b001010110001, 0b001011000001, 0b010100101001, 0b010101011001, 0b010110111000, 0b010111001000, 0b010000001010, 0b010001111010, 0b010010011011, 0b010011101011, 0b011100011111, 0b011101101111, 0b011110001110,
    0b011111111110, 0b011000111100, 0b011001001100, 0b011010101101, 0b011011011101, 0b100100001101, 0b100101111101, 0b100110011100, 0b100111101100, 0b100000101110, 0b100001011110, 0b100010111111, 0b100011001111,
    0b101100111011, 0b101101001011, 0b101110101010, 0b101111011010, 0b101000011000, 0b101001101000, 0b101010001001, 0b101011111001, 0b110100010001, 0b110101100001, 0b110110000000, 0b110111110000, 0b110000110010,
    0b110001000010, 0b110010100011, 0b110011010011, 0b111100100111, 0b111101010111, 0b111110110110, 0b111111000110, 0b111000000100, 0b111001110100, 0b111010010101, 0b111011100101,
];

/// Smallest number of differing bits between two channel codes: one wrong
/// symbol never turns a code into another one (a code is accepted only
/// exactly).
pub const MIN_CC_DISTANCE: u32 = 3;

/// Channel code group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// Initial mode (ISF): common-ID addresses.
    A,
    /// Reserved codes.
    Reserved,
    /// Configured mode (CSF): B2 addresses.
    B,
}

/// Index (0..63) of a channel code word.
pub fn channel_index(code: u16) -> Option<usize> {
    CHANNEL_CODES.iter().position(|&c| c == code)
}

/// Group and channel number (1-16 within the group) of a code index.
pub fn channel_of(index: usize) -> (Group, usize) {
    match index {
        0..=15 => (Group::A, index + 1),
        16..=46 => (Group::Reserved, index - 15),
        _ => (Group::B, index - 46),
    }
}

/// Code index of channel `n` (1-16) of a group.
pub fn channel_code_index(group: Group, n: usize) -> usize {
    match group {
        Group::A => n - 1,
        Group::Reserved => 15 + n,
        Group::B => 46 + n,
    }
}

/// The 24 air bits of a 12-bit code (0 -> 01, 1 -> 11).
pub fn channel_air(code: u16) -> u64 {
    (0..12).fold(0u64, |v, i| v << 2 | if code >> (11 - i) & 1 == 1 { 0b11 } else { 0b01 })
}

/// A 12-bit code from 24 air bits; `None` unless every dibit is 01 or 11.
pub fn channel_from_air(bits: &[u8]) -> Option<u16> {
    let mut c = 0u16;
    for d in bits[..24].chunks(2) {
        if d[1] != 1 {
            return None;
        }
        c = c << 1 | d[0] as u16;
    }
    Some(c)
}

/// "channel 1 group B", "reserved channel code 3".
pub fn channel_text(index: usize) -> String {
    match channel_of(index) {
        (Group::A, n) => format!("channel {n} group A"),
        (Group::B, n) => format!("channel {n} group B"),
        (Group::Reserved, n) => format!("reserved channel code {n}"),
    }
}

// ------------------------------------------------------------------ addresses

/// B2 of annex A.2.1.1.6: seven characters (`0`-`9`, the last four also
/// `*` = 10) to the 24-bit air address.
pub fn b2(s: &str) -> Option<u32> {
    let c: Vec<char> = s.chars().collect();
    if c.len() != 7 {
        return None;
    }
    const W: [u32; 7] = [1_464_100, 146_410, 14_641, 1_331, 121, 11, 1];
    let mut v = 0u32;
    for (i, ch) in c.iter().enumerate() {
        let k = match ch {
            '0'..='9' => *ch as u32 - '0' as u32,
            '*' if i >= 3 => 10,
            _ => return None,
        };
        v += k * W[i];
    }
    Some(v)
}

/// Highest value of B2 ("999****").
pub const B2_MAX: u32 = 0xDF_6767;
/// All call within prefix n ("n******", table A.3): `ALL_PREFIX + n`.
pub const ALL_PREFIX: u32 = 0xF8_339C;
/// All call ("*******").
pub const ALL_CALL: u32 = 0xF8_33A6;

/// Inverse of [`b2`] for 1..=[`B2_MAX`].
pub fn b2_inverse(v: u32) -> Option<String> {
    if v == 0 || v > B2_MAX {
        return None;
    }
    const W: [u32; 7] = [1_464_100, 146_410, 14_641, 1_331, 121, 11, 1];
    let mut r = v;
    let mut s = String::with_capacity(7);
    for w in W {
        let k = r / w;
        r %= w;
        s.push(if k == 10 { '*' } else { char::from(b'0' + k as u8) });
    }
    Some(s)
}

/// An address as shown: by the group of the channel code (unknown group:
/// hexadecimal).
pub fn address_text(id: u32, group: Option<Group>) -> String {
    match group {
        Some(Group::A) if id & 0xFFFF == 0xFFFF && id >> 16 != 0 => match id >> 16 {
            255 => "all (common ID 255)".to_string(),
            c => format!("common ID {c}"),
        },
        Some(Group::B) => match id {
            ALL_CALL => "all".to_string(),
            v if (ALL_PREFIX..ALL_PREFIX + 10).contains(&v) => format!("all with prefix {}", v - ALL_PREFIX),
            v => b2_inverse(v).unwrap_or_else(|| format!("{v:06X} (hexadecimal)")),
        },
        _ => format!("{id:06X} (hexadecimal)"),
    }
}

// ------------------------------------------------------------------ slow data

/// Assembles the slow-data bytes of mode 001 (clause 5.9.1): a message ends
/// with the byte after a flag 1. A message is complete only if its start is
/// known (the start of a transmission with header, or the end of the
/// previous message) and no frame of it was lost.
#[derive(Clone, Debug, Default)]
pub struct SlowData {
    buf: Vec<u8>,
    started: bool,
    intact: bool,
}

/// Longest message kept, bytes.
pub const SLD_MAX: usize = 255;

/// A slow-data message: its bytes, complete (start known, no frame lost).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlowMessage {
    pub bytes: Vec<u8>,
    pub complete: bool,
}

impl SlowMessage {
    /// The text, if complete and every byte printable ASCII.
    pub fn text(&self) -> Option<String> {
        (self.complete && !self.bytes.is_empty() && self.bytes.iter().all(|&b| (0x20..0x7F).contains(&b))).then(|| String::from_utf8_lossy(&self.bytes).into_owned())
    }
}

impl SlowData {
    /// A new transmission; `from_start`: its first payload frame is the
    /// first of the transmission (with header).
    pub fn new(from_start: bool) -> SlowData {
        SlowData { buf: Vec::new(), started: from_start, intact: from_start }
    }

    /// One frame's SLD (`None`: the frame's CCH was not valid); finished
    /// messages are appended to `out`.
    pub fn frame(&mut self, sld: Option<[(bool, u8); 2]>, out: &mut Vec<SlowMessage>) {
        let Some(pairs) = sld else {
            self.intact = false;
            return;
        };
        for (last, byte) in pairs {
            self.buf.push(byte);
            if last {
                out.push(SlowMessage { bytes: std::mem::take(&mut self.buf), complete: self.started && self.intact });
                self.started = true;
                self.intact = true;
            } else if self.buf.len() > SLD_MAX {
                self.buf.clear();
                self.started = false;
                self.intact = false;
            }
        }
    }

    /// Bytes in an unfinished message.
    pub fn pending(&self) -> usize {
        self.buf.len()
    }
}

/// The slow-data bytes of a text repeated over `frames` frames (two bytes
/// each, flag 1 before the text's last byte).
pub fn sld_for_text(text: &[u8], frames: usize) -> Vec<u32> {
    let mut v = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut s = 0u32;
        for k in 0..2 {
            let j = 2 * f + k;
            let (flag, byte) = if text.is_empty() { (false, 0u8) } else { (j % text.len() == text.len() - 1, text[j % text.len()]) };
            s = s << 9 | (flag as u32) << 8 | byte as u32;
        }
        v.push(s);
    }
    v
}

// ------------------------------------------------------------------ voice

/// The voice proof rule. TS 102 490 does not name the vocoder. Working
/// hypothesis: AMBE+2 3600 bit/s (49 voice + 23 FEC bits), the 72 bits
/// arranged as in DMR and NXDN ([`crate::dmr::ambe::decode_frame`]; the
/// open decoder dsdcc reads dPMR voice with the same schedule). A frame is
/// *good* when its two Golay words report at most [`GOOD_MAX_ERRORS`]
/// errors together; random bits are good with probability 564.5 / 2^22 =
/// 1.35e-4 (Golay (23,12) is perfect: 1, 23, 253 and 1771 of the 2048
/// syndromes mean 0-3 errors; the extended word adds a parity error half of
/// the time). The voice is proven after [`PROVE_RUN`] good frames in a row
/// (random bits: 2.5e-12 per frame); it is withdrawn after
/// [`WITHDRAW_RUN`] frames in a row that are not good, and must then be
/// proven again. Frames before the proof are not played.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoiceJudge {
    good_run: u32,
    bad_run: u32,
    proven: bool,
}

pub const GOOD_MAX_ERRORS: u32 = 2;
pub const PROVE_RUN: u32 = 3;
pub const WITHDRAW_RUN: u32 = 16;

impl VoiceJudge {
    /// Judges one frame: true if it is to be played.
    pub fn frame(&mut self, f: &AmbeFrame) -> bool {
        if f.errors() <= GOOD_MAX_ERRORS {
            self.good_run += 1;
            self.bad_run = 0;
            if self.good_run >= PROVE_RUN {
                self.proven = true;
            }
        } else {
            self.good_run = 0;
            self.bad_run += 1;
            if self.bad_run >= WITHDRAW_RUN {
                self.proven = false;
            }
        }
        self.proven
    }

    pub fn proven(&self) -> bool {
        self.proven
    }
}

/// 72 bits as text of 0 and 1.
pub fn bits_text(bits: &[u8]) -> String {
    bits.iter().map(|&b| if b & 1 == 1 { '1' } else { '0' }).collect()
}
