//! TETRA V+D downlink lower MAC (ETSI EN 300 392-2 clauses 8, 9 and 21.4.7).
//!
//! Takes the whole bursts found by [`crate::tetra::Tetra`] (enable them
//! with [`crate::tetra::Tetra::enable_bursts`]) and decodes their logical
//! channels:
//! * synchronisation burst: BSCH (block 1, SYNC PDU), AACH (broadcast
//!   block, ACCESS-ASSIGN PDU), BNCH or SCH/HD (block 2, SB2);
//! * normal burst, training sequence 1: one full-slot block (SCH/F, or TCH
//!   when the slot's AACH says traffic) and the AACH;
//! * normal burst, training sequence 2: two half-slot blocks (SCH/HD, STCH
//!   or half a TCH) and the AACH.
//!
//! Channel coding of the signalling blocks (clause 8.2): type-1 bits plus
//! CRC-16 plus 4 tail bits (type 2), rate-1/4 mother code punctured to 2/3
//! (type 3), block interleaving (type 4), scrambling with the extended
//! colour code (type 5). The AACH is a Reed-Muller RM(30,14) word, scrambled, not
//! interleaved. A block is accepted only with an exact CRC-16; an AACH only
//! when the received word is exactly a codeword.
//!
//! The extended colour code (MCC, MNC, colour code) comes from the BSCH of
//! the same carrier: blocks seen before the first valid BSCH are skipped.
//! Decoded blocks with an exact CRC go to the upper MAC
//! ([`crate::tetra_pdu::UpperMac`]). Traffic (TCH) is not decoded here;
//! with the feature `tetra-voice` and [`LowerMac::tch`] set, the traffic
//! slots go, descrambled, to [`crate::tetra_voice::TchDecoder`], which
//! applies the encryption rule before any decoding.

use std::sync::OnceLock;

use crate::tetra::{crc16, decode_bsch, punct_index, scrambling, viterbi, Burst, BurstKind, NetworkId, BSCH_BITS, CRC_GOOD, SLOT_BITS};
use crate::tetra_pdu::{Channel, UpperMac};

/// Block geometry: type-5 bits, type-1 bits, interleaver parameter `a`
/// (clause 8.2.4.1 and table 8.? of each logical channel).
#[derive(Clone, Copy, Debug)]
pub struct BlockCode {
    pub k5: usize,
    pub k1: usize,
    pub a: usize,
}

/// BNCH and SCH/HD (and STCH): 124 type-1 bits in a half slot.
pub const HALF: BlockCode = BlockCode { k5: 216, k1: 124, a: 101 };
/// SCH/F: 268 type-1 bits in a full slot.
pub const FULL: BlockCode = BlockCode { k5: 432, k1: 268, a: 103 };

/// Bit offsets in the 510-bit slot (clause 9.4.4.3): synchronisation burst
/// block 1 (BSCH), broadcast block (AACH), block 2.
const SB_BLK1: usize = 94;
const SB_BBK: usize = 252;
const SB_BLK2: usize = 282;
/// Normal burst: block 1, the two parts of the broadcast block (14 + 16
/// bits around the training sequence), block 2.
const NDB_BLK1: usize = 14;
const NDB_BBK1: usize = 230;
const NDB_BBK2: usize = 266;
const NDB_BLK2: usize = 282;

/// Scrambling register initialisation for the extended colour code (clause
/// 8.2.5.2): p(k) = e(1-k) for k = -29..0 and p(-31) = p(-30) = 1, with the
/// 30-bit extended colour code e = MCC (10) | MNC (14) | colour code (6),
/// e(1) its most significant bit. In the history convention of
/// [`scrambling`] (bit i = p(k-1-i)): e(1) is the newest bit.
pub fn scrambling_init(id: NetworkId) -> u32 {
    let e = ((id.mcc as u32 & 0x3FF) << 20) | ((id.mnc as u32 & 0x3FFF) << 6) | (id.colour_code as u32 & 0x3F);
    // p(-31), p(-30) oldest (bits 31, 30); e(30) .. e(1) in bits 29 .. 0.
    0xC000_0000 | (e.reverse_bits() >> 2)
}

/// Decodes one signalling block: `soft5` the received type-5 bits (positive
/// = 0), `scr` the scrambling sequence (at least `soft5.len()` bits).
/// Returns the type-1 bits and whether the CRC-16 is exact.
pub fn decode_block(soft5: &[f32], scr: &[u8], code: BlockCode) -> (Vec<u8>, bool) {
    debug_assert_eq!(soft5.len(), code.k5);
    let k2 = code.k1 + 16 + 4;
    let mut mother = vec![0f32; 4 * k2];
    // Descramble + de-interleave (b4(k) = b3(i), k = 1 + (a*i mod K)) +
    // de-puncture into the mother code.
    for i in 0..code.k5 {
        let k = (code.a * (i + 1)) % code.k5;
        let v = if scr[k] == 1 { -soft5[k] } else { soft5[k] };
        mother[punct_index(i)] = v;
    }
    let b2 = viterbi(&mother, k2);
    let ok = crc16(&b2[..code.k1 + 16]) == CRC_GOOD;
    (b2[..code.k1].to_vec(), ok)
}

/// Encoder of [`decode_block`] (tests and synthetic signals): type-1 bits
/// -> type-5 bits.
pub fn encode_block(type1: &[u8], scr: &[u8], code: BlockCode) -> Vec<u8> {
    assert_eq!(type1.len(), code.k1);
    let mut b2 = type1.to_vec();
    let fcs = !crc16(type1);
    b2.extend((0..16).map(|i| ((fcs >> i) & 1) as u8));
    b2.extend([0u8; 4]);
    let mut mother = Vec::with_capacity(4 * b2.len());
    let mut s = 0usize;
    for &u in &b2 {
        mother.extend(crate::tetra::conv_out(s, u));
        s = ((s << 1) | u as usize) & 15;
    }
    let mut b5 = vec![0u8; code.k5];
    for i in 0..code.k5 {
        let k = (code.a * (i + 1)) % code.k5;
        b5[k] = mother[punct_index(i)] ^ scr[k];
    }
    b5
}

// ---------------------------------------------------------------------------
// AACH: RM(30,14) (clause 8.2.3.2), systematic: codeword = 14 information
// bits followed by 16 parity bits. Parity rows as in osmo-tetra
// (tetra_rm3014.c); validated on the recordings by the rate of received words
// that are exact codewords.

const RM_PARITY: [u16; 14] = [
    0b1001101101100000,
    0b0010110111100000,
    0b1111110000100000,
    0b1110000000111100,
    0b1001100000111010,
    0b0101010000110110,
    0b0010110000101110,
    0b1111111111011111,
    0b1000001100111001,
    0b0100001010110101,
    0b0010000110101101,
    0b0001001001110011,
    0b0000100101101011,
    0b0000010011100111,
];

/// RM(30,14) codeword of 14 information bits (bit 13 = first transmitted).
pub fn rm3014_encode(data: u16) -> u32 {
    let mut parity = 0u16;
    for (i, row) in RM_PARITY.iter().enumerate() {
        if data >> (13 - i) & 1 != 0 {
            parity ^= row;
        }
    }
    ((data as u32 & 0x3FFF) << 16) | parity as u32
}

fn rm_table() -> &'static [u32] {
    static T: OnceLock<Vec<u32>> = OnceLock::new();
    T.get_or_init(|| (0..1u32 << 14).map(|d| rm3014_encode(d as u16)).collect())
}

/// Nearest RM(30,14) codeword of a hard 30-bit word (bit 29 = first bit):
/// (information bits, Hamming distance).
pub fn rm3014_decode(word: u32) -> (u16, u32) {
    let t = rm_table();
    let mut best = (0u16, u32::MAX);
    for (d, &c) in t.iter().enumerate() {
        let dist = (c ^ word).count_ones();
        if dist < best.1 {
            best = (d as u16, dist);
            if dist == 0 {
                break;
            }
        }
    }
    best
}

/// Downlink usage of a slot (ACCESS-ASSIGN, clause 21.4.7.2, frames 1-17).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DlUsage {
    Unallocated,
    AssignedControl,
    CommonControl,
    Reserved,
    /// Traffic with its usage marker (4..=63).
    Traffic(u8),
}

impl DlUsage {
    pub fn from_marker(m: u8) -> Self {
        match m {
            0 => DlUsage::Unallocated,
            1 => DlUsage::AssignedControl,
            2 => DlUsage::CommonControl,
            3 => DlUsage::Reserved,
            m => DlUsage::Traffic(m),
        }
    }
}

/// ACCESS-ASSIGN PDU (14 bits): header 2, field 1 (6), field 2 (6). In
/// frames 1-17 header 00 means downlink common control (both fields are
/// uplink access fields); headers 01, 10, 11 carry the downlink usage
/// marker in field 1. In frame 18 the PDU describes the uplink only.
pub fn access_assign(data: u16, frame18: bool) -> Option<DlUsage> {
    if frame18 {
        return None;
    }
    let header = (data >> 12) & 3;
    let field1 = ((data >> 6) & 0x3F) as u8;
    Some(if header == 0 { DlUsage::CommonControl } else { DlUsage::from_marker(field1) })
}

/// Hard bits of soft values (positive = 0) as a word, first bit highest.
fn hard_word(soft: impl Iterator<Item = f32>) -> u32 {
    soft.fold(0u32, |a, v| (a << 1) | (v < 0.0) as u32)
}

// ---------------------------------------------------------------------------

/// Decoded / exact-CRC counts of one kind of block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCount {
    pub decoded: u64,
    pub crc_ok: u64,
}

impl BlockCount {
    fn add(&mut self, ok: bool) {
        self.decoded += 1;
        self.crc_ok += ok as u64;
    }
}

/// Lower MAC counters of one carrier.
#[derive(Clone, Debug)]
pub struct MacStats {
    /// Bursts received: normal with training sequence 1, 2, synchronisation.
    pub bursts: [u64; 3],
    /// Bursts skipped because no BSCH had given the colour code yet.
    pub before_identity: u64,
    pub bsch: BlockCount,
    /// Block 2 of the synchronisation burst.
    pub bnch: BlockCount,
    /// AACH: `crc_ok` counts the words that are exact codewords.
    pub aach: BlockCount,
    /// AACH words at distance 1..=3 from a codeword (not used).
    pub aach_near: u64,
    pub sch_hd: BlockCount,
    pub sch_f: BlockCount,
    /// Full slots / second half slots left alone as traffic (TCH).
    pub tch_full: u64,
    pub tch_half: u64,
    /// Downlink usage markers from exact AACH words, frames 1-17 (index =
    /// marker; header 00 counted as common control, 2).
    pub usage: [u64; 64],
    /// Exact AACH words in frame 18 (uplink-only meaning).
    pub aach_frame18: u64,
}

impl Default for MacStats {
    fn default() -> Self {
        MacStats {
            bursts: [0; 3],
            before_identity: 0,
            bsch: BlockCount::default(),
            bnch: BlockCount::default(),
            aach: BlockCount::default(),
            aach_near: 0,
            sch_hd: BlockCount::default(),
            sch_f: BlockCount::default(),
            tch_full: 0,
            tch_half: 0,
            usage: [0; 64],
            aach_frame18: 0,
        }
    }
}

/// TDMA position: absolute slot number within the hyperframe of 60
/// multiframes x 18 frames x 4 slots.
const HYPER_SLOTS: u64 = 60 * 18 * 4;

/// Lower MAC of one carrier.
pub struct LowerMac {
    id: Option<NetworkId>,
    scr: Vec<u8>,
    /// Reference for the TDMA position: (symbol of a slot start, its
    /// absolute slot number).
    tdma: Option<(u64, u64)>,
    pub stats: MacStats,
    pub upper: UpperMac,
    /// Traffic decoding (feature `tetra-voice`); None = traffic left alone.
    #[cfg(feature = "tetra-voice")]
    pub tch: Option<crate::tetra_voice::TchDecoder>,
    /// TDMA reference of the speech time axis (feature `tetra-voice`).
    #[cfg(feature = "tetra-voice")]
    period_ref: Option<(u64, u64)>,
}

impl Default for LowerMac {
    fn default() -> Self {
        Self::new()
    }
}

impl LowerMac {
    pub fn new() -> Self {
        LowerMac {
            id: None,
            scr: Vec::new(),
            tdma: None,
            stats: MacStats::default(),
            upper: UpperMac::new(),
            #[cfg(feature = "tetra-voice")]
            tch: None,
            #[cfg(feature = "tetra-voice")]
            period_ref: None,
        }
    }

    /// Sets the network identity (normally read from the BSCH).
    pub fn set_network(&mut self, id: NetworkId) {
        self.id = Some(id);
        self.scr = scrambling(scrambling_init(id), FULL.k5);
    }

    /// Network identity in use for the scrambling.
    pub fn network(&self) -> Option<NetworkId> {
        self.id
    }

    /// (timeslot 1..=4, frame 1..=18) of the slot starting at `symbol`.
    fn position(&self, symbol: u64) -> Option<(u8, u8)> {
        let (s0, n0) = self.tdma?;
        let d = (symbol as f64 - s0 as f64) / crate::tetra::SLOT_SYMBOLS as f64;
        let n = (n0 as i64 + d.round() as i64).rem_euclid(HYPER_SLOTS as i64) as u64;
        Some(((n % 4) as u8 + 1, ((n / 4) % 18) as u8 + 1))
    }

    /// Index of the first 30 ms speech period of the slot starting at
    /// `symbol`: 34 periods per multiframe (two per frame, frames 1..=17),
    /// counted from the start of the hyperframe of the first TDMA reference,
    /// not wrapped.
    #[cfg(feature = "tetra-voice")]
    fn speech_period(&mut self, symbol: u64) -> u64 {
        // The first TDMA reference is kept: a later one restarts from a
        // position inside the hyperframe and would move the axis back.
        if self.period_ref.is_none() {
            self.period_ref = self.tdma;
        }
        let Some((s0, n0)) = self.period_ref else { return 0 };
        let d = (symbol as f64 - s0 as f64) / crate::tetra::SLOT_SYMBOLS as f64;
        let n = (n0 as i64 + d.round() as i64).max(0) as u64;
        let f = n / 4;
        (f / 18) * 34 + (f % 18).min(16) * 2
    }

    fn aach(&mut self, soft: impl Iterator<Item = f32>, frame18: bool) -> Option<DlUsage> {
        let scr = self.scr[..30].iter().fold(0u32, |a, &b| (a << 1) | b as u32);
        let w = hard_word(soft) ^ scr;
        let (data, dist) = rm3014_decode(w);
        self.stats.aach.add(dist == 0);
        if dist != 0 {
            if dist <= 3 {
                self.stats.aach_near += 1;
            }
            return None;
        }
        if frame18 {
            self.stats.aach_frame18 += 1;
            return None;
        }
        let u = access_assign(data, false)?;
        let m = match u {
            DlUsage::Unallocated => 0,
            DlUsage::AssignedControl => 1,
            DlUsage::CommonControl => 2,
            DlUsage::Reserved => 3,
            DlUsage::Traffic(m) => m,
        };
        self.stats.usage[m as usize] += 1;
        Some(u)
    }

    /// One burst from the demodulator.
    pub fn process(&mut self, b: &Burst) {
        if b.soft.len() != SLOT_BITS {
            return;
        }
        let s = &b.soft;
        match b.kind {
            BurstKind::Normal1 => self.stats.bursts[0] += 1,
            BurstKind::Normal2 => self.stats.bursts[1] += 1,
            BurstKind::Sync => self.stats.bursts[2] += 1,
        }
        if b.kind == BurstKind::Sync {
            let blk: &[f32; BSCH_BITS] = s[SB_BLK1..SB_BLK1 + BSCH_BITS].try_into().expect("BSCH length");
            let pdu = decode_bsch(blk);
            self.stats.bsch.add(pdu.is_some());
            if let Some(p) = pdu {
                let id = p.network();
                if self.id != Some(id) {
                    self.set_network(id);
                }
                let n = ((p.multiframe.max(1) as u64 - 1) * 18 + (p.frame.max(1) as u64 - 1)) * 4 + (p.timeslot as u64 - 1);
                self.tdma = Some((b.symbol, n));
            }
        }
        if self.id.is_none() {
            self.stats.before_identity += 1;
            return;
        }
        let pos = self.position(b.symbol);
        let tn = pos.map(|p| p.0);
        let frame18 = pos.is_some_and(|p| p.1 == 18);
        #[cfg(feature = "tetra-voice")]
        if self.tch.is_some() && self.upper.declarations.is_none() {
            self.upper.declarations = Some(Vec::with_capacity(16));
        }
        self.burst(b, tn, frame18);
        #[cfg(feature = "tetra-voice")]
        self.declarations(b.symbol);
    }

    /// The encryption declarations of the burst's blocks go to the traffic
    /// decoding (feature `tetra-voice`).
    #[cfg(feature = "tetra-voice")]
    fn declarations(&mut self, symbol: u64) {
        if self.upper.declarations.as_ref().is_none_or(|d| d.is_empty()) {
            return;
        }
        let per = self.speech_period(symbol);
        let (Some(t), Some(ds)) = (self.tch.as_mut(), self.upper.declarations.as_mut()) else { return };
        for d in ds.drain(..) {
            t.declare(&d, per);
        }
    }

    /// The AACH of the burst for the traffic decoding: the assignment of
    /// its timeslot (feature `tetra-voice`).
    #[cfg(feature = "tetra-voice")]
    fn usage(&mut self, symbol: u64, tn: Option<u8>, u: Option<DlUsage>) {
        let (Some(tn), Some(u)) = (tn, u) else { return };
        if self.tch.is_none() {
            return;
        }
        let per = self.speech_period(symbol);
        let m = match u {
            DlUsage::Traffic(m) => Some(m),
            _ => None,
        };
        let cell = self.upper.cell_encryption;
        if let Some(t) = self.tch.as_mut() {
            t.cell_encryption = cell;
            t.aach(tn, m, per);
        }
    }

    fn burst(&mut self, b: &Burst, tn: Option<u8>, frame18: bool) {
        let s = &b.soft;
        match b.kind {
            BurstKind::Sync => {
                let _u = self.aach(s[SB_BBK..SB_BBK + 30].iter().copied(), frame18);
                #[cfg(feature = "tetra-voice")]
                self.usage(b.symbol, tn, _u);
                let (bits, ok) = decode_block(&s[SB_BLK2..SB_BLK2 + HALF.k5], &self.scr, HALF);
                self.stats.bnch.add(ok);
                if ok {
                    self.upper.block(&bits, Channel::Bnch, tn);
                }
            }
            BurstKind::Normal1 => {
                let bbk = s[NDB_BBK1..NDB_BBK1 + 14].iter().chain(&s[NDB_BBK2..NDB_BBK2 + 16]).copied();
                let usage = self.aach(bbk, frame18);
                #[cfg(feature = "tetra-voice")]
                self.usage(b.symbol, tn, usage);
                if let Some(DlUsage::Traffic(_marker)) = usage {
                    self.stats.tch_full += 1;
                    #[cfg(feature = "tetra-voice")]
                    let per = self.speech_period(b.symbol);
                    #[cfg(feature = "tetra-voice")]
                    if let (Some(t), Some(tn)) = (self.tch.as_mut(), tn) {
                        let mut soft = [0f32; FULL.k5];
                        let blocks = s[NDB_BLK1..NDB_BLK1 + HALF.k5].iter().chain(&s[NDB_BLK2..NDB_BLK2 + HALF.k5]);
                        for ((o, &v), &p) in soft.iter_mut().zip(blocks).zip(&self.scr) {
                            *o = if p == 1 { -v } else { v };
                        }
                        t.full_slot(tn, _marker, per, &soft);
                    }
                    return;
                }
                let blk: Vec<f32> = s[NDB_BLK1..NDB_BLK1 + HALF.k5].iter().chain(&s[NDB_BLK2..NDB_BLK2 + HALF.k5]).copied().collect();
                let (bits, ok) = decode_block(&blk, &self.scr, FULL);
                self.stats.sch_f.add(ok);
                if ok {
                    self.upper.block(&bits, Channel::SchF, tn);
                }
            }
            BurstKind::Normal2 => {
                let bbk = s[NDB_BBK1..NDB_BBK1 + 14].iter().chain(&s[NDB_BBK2..NDB_BBK2 + 16]).copied();
                let usage = self.aach(bbk, frame18);
                #[cfg(feature = "tetra-voice")]
                self.usage(b.symbol, tn, usage);
                let traffic = matches!(usage, Some(DlUsage::Traffic(_)));
                let ch = if traffic { Channel::Stch } else { Channel::SchHd };
                let (bits, ok) = decode_block(&s[NDB_BLK1..NDB_BLK1 + HALF.k5], &self.scr, HALF);
                self.stats.sch_hd.add(ok);
                let mut second_stolen = false;
                if ok {
                    second_stolen = self.upper.block(&bits, ch, tn).second_half_stolen;
                }
                // A declaration on the stolen first half applies to the
                // speech of the second.
                #[cfg(feature = "tetra-voice")]
                self.declarations(b.symbol);
                if traffic && !second_stolen {
                    // The second half slot carries speech.
                    self.stats.tch_half += 1;
                    #[cfg(feature = "tetra-voice")]
                    let per = self.speech_period(b.symbol);
                    #[cfg(feature = "tetra-voice")]
                    if let (Some(t), Some(tn), Some(DlUsage::Traffic(m))) = (self.tch.as_mut(), tn, usage) {
                        let mut soft = [0f32; HALF.k5];
                        for ((o, &v), &p) in soft.iter_mut().zip(&s[NDB_BLK2..NDB_BLK2 + HALF.k5]).zip(&self.scr) {
                            *o = if p == 1 { -v } else { v };
                        }
                        t.half_slot(tn, m, per, &soft);
                    }
                    return;
                }
                #[cfg(feature = "tetra-voice")]
                if let (Some(t), Some(tn), Some(DlUsage::Traffic(m))) = (self.tch.as_mut(), tn, usage) {
                    t.both_halves_stolen(tn, m);
                }
                let (bits, ok) = decode_block(&s[NDB_BLK2..NDB_BLK2 + HALF.k5], &self.scr, HALF);
                self.stats.sch_hd.add(ok);
                if ok {
                    self.upper.block(&bits, ch, tn);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex32;
    use crate::tetra::tests::{modulate, sync_pdu, Rng, ID};
    use crate::tetra::encode_bsch;
    use crate::tetra::{Tetra, SEQ_N, SEQ_P, SEQ_Q, SEQ_Y};
    use crate::tetra_pdu::tests::{release_sdu, resource_block, setup_block, sysinfo_bits};

    fn soft(bits: &[u8]) -> Vec<f32> {
        bits.iter().map(|&b| if b == 0 { 1.0 } else { -1.0 }).collect()
    }

    #[test]
    fn scrambling_init_matches_the_bsch_convention() {
        // Colour code 0, MCC 0, MNC 0: only the two fixed ones.
        assert_eq!(scrambling_init(NetworkId { mcc: 0, mnc: 0, colour_code: 0 }), crate::tetra::BSCH_SCRAMB_INIT);
        // e(1) (MCC MSB) is the newest bit, e(30) (colour LSB) the oldest of
        // the 30.
        assert_eq!(scrambling_init(NetworkId { mcc: 0x200, mnc: 0, colour_code: 0 }), 0xC000_0001);
        assert_eq!(scrambling_init(NetworkId { mcc: 0, mnc: 0, colour_code: 1 }), 0xE000_0000);
    }

    #[test]
    fn scrambler_round_trip() {
        let scr = scrambling(scrambling_init(ID), 432);
        let mut rng = Rng(5);
        let x: Vec<u8> = (0..432).map(|_| rng.bit()).collect();
        let y: Vec<u8> = x.iter().zip(&scr).map(|(a, b)| a ^ b).collect();
        let z: Vec<u8> = y.iter().zip(&scr).map(|(a, b)| a ^ b).collect();
        assert_eq!(x, z);
        assert_ne!(x, y);
        // A different colour code gives a different sequence.
        let other = scrambling(scrambling_init(NetworkId { colour_code: ID.colour_code ^ 1, ..ID }), 432);
        assert_ne!(scr, other);
    }

    #[test]
    fn block_round_trips_with_errors() {
        let scr = scrambling(scrambling_init(ID), 432);
        let mut rng = Rng(11);
        for code in [HALF, FULL] {
            for _ in 0..20 {
                let t1: Vec<u8> = (0..code.k1).map(|_| rng.bit()).collect();
                let b5 = encode_block(&t1, &scr, code);
                let mut s = soft(&b5);
                let (got, ok) = decode_block(&s, &scr, code);
                assert!(ok);
                assert_eq!(got, t1);
                // Spread errors are corrected.
                for k in (7..code.k5).step_by(37) {
                    s[k] = -s[k];
                }
                let (got, ok) = decode_block(&s, &scr, code);
                assert!(ok, "{code:?}");
                assert_eq!(got, t1);
                // Wrong colour code: CRC fails.
                let wrong = scrambling(scrambling_init(NetworkId { colour_code: ID.colour_code ^ 2, ..ID }), 432);
                assert!(!decode_block(&soft(&b5), &wrong, code).1);
            }
        }
    }

    #[test]
    fn random_blocks_never_pass_the_crc() {
        let scr = scrambling(scrambling_init(ID), 432);
        let mut rng = Rng(3);
        let mut ok = 0;
        for i in 0..20_000 {
            let code = if i % 2 == 0 { HALF } else { FULL };
            let r: Vec<f32> = (0..code.k5).map(|_| rng.gauss() as f32).collect();
            ok += decode_block(&r, &scr, code).1 as u32;
        }
        assert!(ok <= 2, "{ok} random blocks passed the CRC");
    }

    #[test]
    fn rm3014_round_trip_and_correction() {
        let t = rm_table();
        // Minimum distance of the code is 8.
        let dmin = t[1..].iter().map(|c| c.count_ones()).min().unwrap();
        assert_eq!(dmin, 8);
        for d in [0u16, 1, 0x2AAA, 0x3FFF, 0x1234] {
            let c = rm3014_encode(d);
            assert_eq!(rm3014_decode(c), (d, 0));
            assert_eq!(rm3014_decode(c ^ 0b1000_0000_0100_0000_0000_0000_0010), (d, 3));
        }
    }

    /// Scrambled AACH bits of an ACCESS-ASSIGN.
    fn aach_bits(data: u16, scr: &[u8]) -> Vec<u8> {
        let w = rm3014_encode(data);
        (0..30).map(|i| ((w >> (29 - i)) & 1) as u8 ^ scr[i]).collect()
    }

    /// A continuous downlink of `slots` slots: every 4th a synchronisation
    /// burst (BSCH + AACH + BNCH with SYSINFO), then normal bursts: training
    /// sequence 1 with the D-SETUP in SCH/F, sequence 2 with a D-RELEASE in
    /// each SCH/HD, sequence 1 again.
    fn downlink(slots: usize, rng: &mut Rng) -> Vec<u8> {
        let scr = scrambling(scrambling_init(ID), 432);
        let si = encode_block(&sysinfo_bits(1205, 3611, 3, true), &scr, HALF);
        let setup = encode_block(&setup_block(0), &scr, FULL);
        let release = encode_block(&resource_block(0, &release_sdu(), 124), &scr, HALF);
        let mut out = Vec::new();
        for s in 0..slots {
            let mut b: Vec<u8> = (0..510).map(|_| rng.bit()).collect();
            b[..12].copy_from_slice(&SEQ_Q[10..]);
            b[500..].copy_from_slice(&SEQ_Q[..10]);
            let tn = (s % 4) as u8 + 1;
            let fnum = ((s / 4) % 17) as u8 + 1;
            // Header 01, DL usage 2 (common control).
            let aach = aach_bits(0b01_000010_000000, &scr);
            if s % 4 == 0 {
                b[94..214].copy_from_slice(&encode_bsch(&sync_pdu(ID, tn, fnum, 1)));
                b[214..252].copy_from_slice(&SEQ_Y);
                b[252..282].copy_from_slice(&aach);
                b[282..498].copy_from_slice(&si);
            } else {
                let p = s % 4 == 2;
                b[14..230].copy_from_slice(if p { &release } else { &setup[..216] });
                b[230..244].copy_from_slice(&aach[..14]);
                b[244..266].copy_from_slice(if p { &SEQ_P } else { &SEQ_N });
                b[266..282].copy_from_slice(&aach[14..]);
                b[282..498].copy_from_slice(if p { &release } else { &setup[216..] });
            }
            out.extend(b);
        }
        out
    }

    fn demodulate(x: &[Complex32], fs: f64, mac: &mut LowerMac) {
        let mut t = Tetra::new(fs);
        t.enable_bursts();
        for c in x.chunks(4000) {
            t.process(c);
            for b in t.take_bursts() {
                mac.process(&b);
            }
        }
    }

    #[test]
    fn synthetic_downlink_end_to_end() {
        let fs = 76_923.0;
        let mut rng = Rng(808);
        let bits = downlink(120, &mut rng);
        let x = modulate(&bits, fs, 1_500.0, 15.0, &mut rng);
        let mut mac = LowerMac::new();
        demodulate(&x, fs, &mut mac);
        let m = &mac.stats;
        eprintln!("{m:?}\n{:?}", mac.upper.stats);
        assert_eq!(mac.network(), Some(ID));
        assert!(m.bsch.crc_ok >= 25 && m.bnch.crc_ok >= 25, "{m:?}");
        assert!(m.sch_hd.crc_ok >= 55 && m.sch_f.crc_ok >= 55, "{m:?}");
        assert!(m.aach.crc_ok * 10 >= m.aach.decoded * 9, "{m:?}");
        assert_eq!(m.usage[2], m.aach.crc_ok);
        let si: Vec<_> = mac.upper.sysinfo.keys().collect();
        assert_eq!(si.len(), 1);
        assert_eq!((si[0].location_area, si[0].main_carrier, si[0].band, si[0].encryption_service()), (1205, 3611, 3, true));
        let calls = &mac.upper.calls;
        assert_eq!(calls.len(), 1);
        assert_eq!((calls[0].id, calls[0].addressed, calls[0].calling), (1234, Some(9_001), Some(7_654_321)));
        assert_eq!(mac.upper.stats.cmce[7], m.sch_f.crc_ok);
        assert_eq!(mac.upper.stats.cmce[6], m.sch_hd.crc_ok);
        assert!(mac.upper.stats.not_decoded.is_empty(), "{:?}", mac.upper.stats.not_decoded);
    }

    #[test]
    fn noise_and_four_level_fsk_give_no_valid_blocks() {
        let fs = 76_923.0;
        let secs = if cfg!(debug_assertions) { 5.0 } else { 60.0 };
        let n = (secs * fs) as usize;
        let mut rng = Rng(4711);
        // White noise.
        let noise: Vec<Complex32> = (0..n).map(|_| Complex32::new(rng.gauss() as f32, rng.gauss() as f32)).collect();
        // Four-level FSK at 4800 symbols/s.
        let dev = [-1944.0, -648.0, 648.0, 1944.0];
        let (mut ph, mut f, mut next) = (0.0f64, 0.0f64, 0.0f64);
        let fsk: Vec<Complex32> = (0..n)
            .map(|i| {
                if i as f64 >= next {
                    f = dev[(rng.next() >> 40) as usize & 3];
                    next += fs / 4800.0;
                }
                ph = (ph + 2.0 * std::f64::consts::PI * f / fs) % (2.0 * std::f64::consts::PI);
                Complex32::new((ph.cos() + 0.05 * rng.gauss()) as f32, (ph.sin() + 0.05 * rng.gauss()) as f32)
            })
            .collect();
        for x in [&noise, &fsk] {
            let mut mac = LowerMac::new();
            // Scrambling known in advance: every burst is decoded.
            mac.set_network(ID);
            demodulate(x, fs, &mut mac);
            let m = &mac.stats;
            eprintln!("{m:?}");
            assert_eq!(m.bsch.crc_ok + m.bnch.crc_ok + m.sch_hd.crc_ok + m.sch_f.crc_ok + m.aach.crc_ok, 0, "{m:?}");
        }
        // Random bursts straight into the lower MAC.
        let mut mac = LowerMac::new();
        mac.set_network(ID);
        for i in 0..6000u64 {
            let kind = [BurstKind::Normal1, BurstKind::Normal2, BurstKind::Sync][i as usize % 3];
            let soft: Vec<f32> = (0..SLOT_BITS).map(|_| rng.gauss() as f32).collect();
            mac.process(&Burst { kind, symbol: i * 255, soft });
        }
        // A CRC-16 passes a random block with probability 2^-16, an AACH
        // word is a codeword with probability 2^-16 too: about 0.2 of the
        // 14 000 blocks expected; this seed gives 2.
        let m = &mac.stats;
        eprintln!("random bursts: {m:?}");
        assert!(m.bsch.crc_ok + m.bnch.crc_ok + m.sch_hd.crc_ok + m.sch_f.crc_ok + m.aach.crc_ok <= 2, "{m:?}");
        assert!(m.bsch.decoded == 2000 && m.sch_f.decoded > 0 && m.sch_hd.decoded >= 4000, "{m:?}");
    }

    #[test]
    fn access_assign_fields() {
        // Header 01, DL usage marker 9 (traffic), field 2 anything.
        assert_eq!(access_assign(0b01_001001_000011, false), Some(DlUsage::Traffic(9)));
        assert_eq!(access_assign(0b11_000000_000011, false), Some(DlUsage::Unallocated));
        assert_eq!(access_assign(0b10_000001_000000, false), Some(DlUsage::AssignedControl));
        assert_eq!(access_assign(0b00_101010_010101, false), Some(DlUsage::CommonControl));
        assert_eq!(access_assign(0b01_001001_000011, true), None);
    }
}
