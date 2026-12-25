//! TETRA traffic channel (TCH/S) in clear (feature `tetra-voice`).
//!
//! The lower MAC ([`crate::tetra_mac::LowerMac`]) hands over the traffic
//! slots it finds (AACH usage marker 4..63): full slots (432 bits, two
//! speech frames) and second half slots after a stolen first half (216
//! bits, one speech frame, the slot's second). Their soft bits arrive
//! descrambled with the cell's scrambling code, positive = 0.
//!
//! Each timeslot's traffic is followed as an *assignment*: the usage
//! marker the access-assignment channel (AACH) shows on the slot, from its
//! first traffic slot until the AACH no longer shows it there for more
//! than [`ASSIGN_END_PERIODS`] (1.02 s) or its call is released. What the
//! network declares about encryption (fields read from blocks with an
//! exact CRC, [`crate::tetra_pdu::Declaration`]) belongs to an assignment:
//! * declared encrypted (a MAC-RESOURCE with encryption mode != 0 that
//!   addresses the usage marker or comes on the traffic slot's stolen half,
//!   or a call on that marker whose CMCE signalling sets the end-to-end
//!   encryption flag of the basic service or the encryption control of
//!   D-TX-GRANTED): the slot is NEVER passed on, only counted; the frames
//!   held while waiting (below) are dropped;
//! * declared clear (the call's encryption flag or encryption control at
//!   0): decoded and passed on;
//! * nothing declared yet, on a cell whose SYSINFO says it offers air
//!   interface encryption (or before any SYSINFO): the frames are held,
//!   not passed on, for [`WAIT_PERIODS`]; a declaration of clear passes
//!   them on to prime the speech decoder (marked [`SpeechFrame::prime`],
//!   never played), one of encrypted drops them; at the end of the wait
//!   they prime the decoder and the traffic is passed on labelled
//!   "cifratura non dichiarata";
//! * nothing declared, on a cell that says it offers no encryption: passed
//!   on at once (after priming), marked [`SpeechFrame::cell_clear`]. A
//!   later declaration still wins: of clear, the frames are declared clear;
//!   of encrypted, the traffic stops at once (a frame with verdict
//!   [`FrameVerdict::Encrypted`] and no bits tells the caller).
//!
//! A declaration for a usage marker that no slot shows yet (the channel
//! allocation on the control channel) waits up to [`PENDING_PERIODS`] for
//! the traffic it announces; one that arrived during an assignment ends
//! with it, so a later assignment that reuses the marker starts
//! undeclared.
//!
//! There is no key handling and no attempt to read encrypted traffic.
//!
//! Decoding here is the channel decoding (EN 300 395-2 clause 5, crate
//! `etere-tetra-codec`): speech frames of 137 bits with their bad frame
//! indicator. The ACELP speech decoder is not part of this crate: the frames
//! can be written in the input format of the reference package's speech
//! decoder, and the application plays them through the unmodified ETSI
//! reference decoder built as a DLL outside the repository.

pub use etere_tetra_codec;
use etere_tetra_codec::channel::{ChannelDecoder, FRAME_BITS, HALF_BITS, SLOT_BITS};

use crate::tetra_pdu::{DeclKind, Declaration};

/// Speech periods (30 ms, 34 per multiframe of 1.02 s) of the time axis.
pub const PERIODS_PER_S: f64 = 34.0 / 1.02;
/// An assignment ends when the AACH has not shown its usage marker on its
/// timeslot for more than this (1.02 s).
pub const ASSIGN_END_PERIODS: u64 = 34;
/// Traffic with no encryption declaration, on a cell that offers
/// encryption, is held this long (periods) from the start of its
/// assignment before it is played as not declared: 13.3 s, 1.5 times the
/// longest gap between declarations measured on the encrypted network of
/// 390.525 / 390.475 MHz (8.88 s).
pub const WAIT_PERIODS: u64 = 444;
/// A declaration for a usage marker not on the air yet applies to an
/// assignment of that marker starting within this (periods): 1.53 s, 1.5
/// times the longest measured time from a control channel declaration to
/// the start of its traffic (1.02 s, 390.475 MHz).
pub const PENDING_PERIODS: u64 = 51;
/// Frames held per timeslot for priming (the latest ones).
pub const HELD_MAX: usize = 16;

/// What the network declared about the encryption of a traffic channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Declared encrypted; the text says by which PDU.
    Encrypted(String),
    /// Declared clear; the text says by which PDU.
    Clear(String),
    /// No declaration seen.
    Undeclared,
}

/// The verdict a declaration gives (None: it declares nothing, a release).
pub fn declaration_verdict(d: &Declaration) -> Option<Verdict> {
    Some(match d.kind {
        DeclKind::EncryptedPdu { mode, address } => Verdict::Encrypted(match (d.marker, d.stch) {
            (Some(m), _) => format!("MAC-RESOURCE with encryption mode {mode} for usage marker {m}"),
            (None, _) => format!("MAC-RESOURCE with encryption mode {mode} on the stolen half slot of the traffic (address {})", address.unwrap_or(0)),
        }),
        DeclKind::CallFlag { call, encrypted: true, service: true, pdu } => Verdict::Encrypted(format!("call {call}: service encryption flag at 1 in {pdu}")),
        DeclKind::CallFlag { call, encrypted: true, service: false, .. } => Verdict::Encrypted(format!("call {call}: encryption control at 1 in D-TX-GRANTED")),
        DeclKind::CallFlag { call, encrypted: false, service, pdu } => {
            let field = if service { "service encryption flag at 0" } else { "encryption control at 0" };
            Verdict::Clear(format!("call {call}: {field} in {pdu}"))
        }
        DeclKind::Release { .. } => return None,
    })
}

/// Whether a declaration says encrypted (None: a release).
fn declares_encrypted(d: &Declaration) -> Option<bool> {
    match d.kind {
        DeclKind::EncryptedPdu { .. } => Some(true),
        DeclKind::CallFlag { encrypted, .. } => Some(encrypted),
        DeclKind::Release { .. } => None,
    }
}

/// One speech frame recovered by the channel decoder.
#[derive(Clone, Copy, Debug)]
pub struct SpeechFrame {
    /// Timeslot 1..=4.
    pub tn: u8,
    /// Index of the slot's first 30 ms speech period (34 per multiframe,
    /// from the lower MAC's TDMA reference): the time axis.
    pub period: u64,
    /// 0 = first speech frame of the slot, 1 = second.
    pub index: u8,
    pub bfi: bool,
    pub bits: [u8; FRAME_BITS],
    /// The verdict of the slot when it was decoded (never
    /// [`FrameVerdict::Encrypted`]: such slots are not decoded; the variant
    /// exists so that a counter next to the speech decoder can show it).
    pub verdict: FrameVerdict,
    /// Held while the encryption was not declared, passed on late: only to
    /// prime the speech decoder, never to be played.
    pub prime: bool,
    /// Not declared, passed on at once because the cell says it offers no
    /// encryption.
    pub cell_clear: bool,
}

/// The encryption verdict a speech frame was decoded under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameVerdict {
    Clear,
    Undeclared,
    Encrypted,
}

/// Counters of one timeslot.
#[derive(Clone, Debug, Default)]
pub struct SlotStats {
    /// Traffic slots seen: full slots, second half slots after a stolen
    /// first half.
    pub full: u64,
    pub half: u64,
    /// Half slots stolen for signalling (STCH).
    pub stolen_halves: u64,
    /// Usage markers of the traffic slots (index = marker).
    pub markers: Vec<(u8, u64)>,
    /// Slots by verdict: declared encrypted, declared clear, not declared
    /// (after the wait), waiting for a declaration.
    pub slots_encrypted: u64,
    pub slots_clear: u64,
    pub slots_undeclared: u64,
    pub slots_waiting: u64,
    /// Assignments of the slot (traffic stretches) started.
    pub assignments: u64,
    /// The PDU behind the last verdict of each kind.
    pub encrypted_source: Option<String>,
    pub clear_source: Option<String>,
    /// Speech frames handed to the decoder, by verdict of their slot. The
    /// encrypted entry is incremented next to the decoder call, so it would
    /// show any encrypted slot that reached it: it stays 0 by construction.
    pub frames_to_decoder_clear: u64,
    pub frames_to_decoder_undeclared: u64,
    pub frames_to_decoder_encrypted: u64,
    /// Speech frames withheld because their slot was declared encrypted
    /// (those held while waiting included).
    pub frames_withheld: u64,
    /// Speech frames held while waiting for a declaration.
    pub frames_held: u64,
    /// Speech frames decoded and those with the bad frame indicator set.
    pub frames: u64,
    pub frames_bfi: u64,
}

impl SlotStats {
    fn marker(&mut self, m: u8) {
        match self.markers.iter_mut().find(|x| x.0 == m) {
            Some(x) => x.1 += 1,
            None => self.markers.push((m, 1)),
        }
    }
}

/// The traffic of one timeslot under one usage marker.
#[derive(Clone, Copy, Debug)]
struct Assign {
    marker: u8,
    /// Speech periods of its first and latest traffic AACH.
    start: u64,
    last: u64,
    /// What was declared for it: encrypted (sticky) or clear.
    encrypted: Option<bool>,
    /// The frames held while waiting, in total (the latest [`HELD_MAX`]
    /// are kept).
    held: u64,
    /// The wait ended without a declaration.
    expired: bool,
}

/// Traffic decoding of one carrier, four timeslots.
pub struct TchDecoder {
    dec: ChannelDecoder,
    pub slots: [SlotStats; 4],
    /// Decoded frames waiting for the caller (only when `keep_frames`).
    pub frames: Vec<SpeechFrame>,
    pub keep_frames: bool,
    /// Full traffic slots (descrambled soft bits) waiting for the caller,
    /// with timeslot and speech period (only when `keep_soft`).
    pub soft: Vec<(u8, u64, Box<[f32; SLOT_BITS]>)>,
    pub keep_soft: bool,
    assign: [Option<Assign>; 4],
    /// Declarations for usage markers not on the air: (encrypted, period).
    pending: [Option<(bool, u64)>; 64],
    /// Frames held per timeslot while waiting.
    held: [Vec<SpeechFrame>; 4],
    /// Diagnostics: one line per assignment start or end and per
    /// declaration (`period;event;...`), when set.
    pub trace: Option<Vec<String>>,
    /// The cell's SYSINFO: it offers air interface encryption (None: no
    /// SYSINFO yet). Set by the lower MAC.
    pub cell_encryption: Option<bool>,
}

impl Default for TchDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TchDecoder {
    pub fn new() -> Self {
        TchDecoder {
            dec: ChannelDecoder::new(),
            slots: Default::default(),
            frames: Vec::new(),
            keep_frames: false,
            soft: Vec::new(),
            keep_soft: false,
            assign: [None; 4],
            pending: [None; 64],
            held: std::array::from_fn(|_| Vec::with_capacity(HELD_MAX)),
            trace: None,
            cell_encryption: None,
        }
    }

    fn note(&mut self, s: impl FnOnce() -> String) {
        if let Some(t) = self.trace.as_mut() {
            t.push(s());
        }
    }

    /// An exact AACH of timeslot `tn` (1..=4) outside frame 18 at speech
    /// period `per`: `marker` the traffic usage marker it shows (None: not
    /// traffic).
    pub fn aach(&mut self, tn: u8, marker: Option<u8>, per: u64) {
        let i = (tn as usize).wrapping_sub(1);
        let Some(a) = self.assign.get(i).copied() else { return };
        match (a, marker) {
            (Some(a), Some(m)) if a.marker == m && per.saturating_sub(a.last) <= ASSIGN_END_PERIODS => {
                if let Some(x) = self.assign[i].as_mut() {
                    x.last = x.last.max(per);
                }
            }
            (a, Some(m)) => {
                if a.is_some() {
                    self.end(i, per);
                }
                self.start(i, m & 63, per);
            }
            (Some(a), None) if per.saturating_sub(a.last) > ASSIGN_END_PERIODS => self.end(i, per),
            _ => {}
        }
    }

    fn start(&mut self, i: usize, m: u8, per: u64) {
        let pend = self.pending[m as usize].take().filter(|&(_, at)| per.saturating_sub(at) <= PENDING_PERIODS);
        self.assign[i] = Some(Assign { marker: m, start: per, last: per, encrypted: pend.map(|p| p.0), held: 0, expired: false });
        self.slots[i].assignments += 1;
        self.held[i].clear();
        self.note(|| format!("{per};start;{};{m};{}", i + 1, pend.map_or("-".to_string(), |(e, at)| format!("{}@{at}", if e { "encrypted" } else { "clear" }))));
    }

    fn end(&mut self, i: usize, per: u64) {
        if let Some(a) = self.assign[i].take() {
            if a.encrypted.is_none() {
                // Never declared nor played: what was held goes.
                self.held[i].clear();
            }
            self.pending[a.marker as usize] = None;
            self.note(|| format!("{per};end;{};{};{}", i + 1, a.marker, a.last));
        }
    }

    /// A declaration read at speech period `per`.
    pub fn declare(&mut self, d: &Declaration, per: u64) {
        let enc = declares_encrypted(d);
        // The assignments it is about: those of its usage marker, or the
        // one of the slot whose stolen half carried it.
        let mut hit = false;
        for i in 0..4 {
            let Some(a) = self.assign[i] else { continue };
            let mine = match d.marker {
                Some(m) => a.marker == m,
                None => d.stch && d.slot == Some(i as u8 + 1),
            };
            if !mine {
                continue;
            }
            hit = true;
            match enc {
                None => self.end(i, per),
                Some(e) => self.apply(i, e, d),
            }
        }
        if let (false, Some(m), Some(e)) = (hit, d.marker, enc) {
            let p = &mut self.pending[m as usize & 63];
            // Encrypted wins over clear for the same announcement.
            let e = e || p.is_some_and(|(pe, at)| pe && per.saturating_sub(at) <= PENDING_PERIODS);
            *p = Some((e, per));
        }
        if let (false, Some(m), None) = (hit, d.marker, enc) {
            self.pending[m as usize & 63] = None;
        }
        self.note(|| {
            format!(
                "{per};declaration;{};{};{};{}",
                d.slot.map_or("-".into(), |s| s.to_string()),
                d.marker.map_or("-".into(), |m| m.to_string()),
                if d.stch { "stch" } else { "control" },
                match enc {
                    Some(true) => "encrypted",
                    Some(false) => "clear",
                    None => "release",
                }
            )
        });
    }

    /// A declaration of encrypted (`e`) or clear for the assignment of slot
    /// index `i`.
    fn apply(&mut self, i: usize, e: bool, d: &Declaration) {
        let Some(a) = self.assign[i].as_mut() else { return };
        let was = a.encrypted;
        if was == Some(true) {
            return;
        }
        a.encrypted = Some(e);
        let held = std::mem::replace(&mut a.held, 0);
        let st = &mut self.slots[i];
        if let Some(Verdict::Encrypted(src) | Verdict::Clear(src)) = declaration_verdict(d) {
            if e {
                st.encrypted_source = Some(src);
            } else {
                st.clear_source = Some(src);
            }
        }
        if e {
            st.frames_withheld += held;
            self.held[i].clear();
            // Traffic being passed on (not declared) stops at once.
            if was.is_none() && a.expired && self.keep_frames {
                let tn = i as u8 + 1;
                self.frames.push(SpeechFrame { tn, period: a.last, index: 0, bfi: true, bits: [0; FRAME_BITS], verdict: FrameVerdict::Encrypted, prime: false, cell_clear: false });
            }
        } else if was.is_none() {
            self.release_held(i, FrameVerdict::Clear);
        }
    }

    /// The frames held on slot index `i` go out to prime the decoder,
    /// under verdict `v`.
    fn release_held(&mut self, i: usize, v: FrameVerdict) {
        for _ in 0..self.held[i].len() {
            Self::count_to_decoder(&mut self.slots[i], v);
        }
        if self.keep_frames {
            self.frames.extend(self.held[i].drain(..).map(|f| SpeechFrame { prime: true, verdict: v, ..f }));
        }
        self.held[i].clear();
    }

    /// The verdict for a traffic slot of slot index `i` at period `per`.
    fn verdict(&mut self, i: usize, marker: u8, per: u64) -> FrameVerdict {
        if self.assign[i].is_none_or(|a| a.marker != marker) {
            // Traffic without its AACH seen (the lower MAC calls `aach`
            // first): an assignment of its own.
            self.aach(i as u8 + 1, Some(marker), per);
        }
        let Some(a) = self.assign[i].as_mut() else { return FrameVerdict::Undeclared };
        match a.encrypted {
            Some(true) => FrameVerdict::Encrypted,
            Some(false) => FrameVerdict::Clear,
            None if a.expired => FrameVerdict::Undeclared,
            None if self.cell_encryption == Some(false) || per.saturating_sub(a.start) >= WAIT_PERIODS => {
                a.expired = true;
                a.held = 0;
                self.release_held(i, FrameVerdict::Undeclared);
                FrameVerdict::Undeclared
            }
            // Waiting: held (returned as Undeclared with `held` set below).
            None => FrameVerdict::Undeclared,
        }
    }

    fn waiting(&self, i: usize) -> bool {
        self.assign[i].is_some_and(|a| a.encrypted.is_none() && !a.expired)
    }

    fn count_to_decoder(st: &mut SlotStats, v: FrameVerdict) {
        match v {
            FrameVerdict::Encrypted => st.frames_to_decoder_encrypted += 1,
            FrameVerdict::Clear => st.frames_to_decoder_clear += 1,
            FrameVerdict::Undeclared => st.frames_to_decoder_undeclared += 1,
        }
    }

    /// Counts a slot by verdict; false when it is not to be decoded.
    fn admit(&mut self, i: usize, v: FrameVerdict, frames: u64) -> bool {
        let waiting = self.waiting(i);
        let st = &mut self.slots[i];
        match v {
            FrameVerdict::Encrypted => {
                st.slots_encrypted += 1;
                st.frames_withheld += frames;
                return false;
            }
            FrameVerdict::Clear => st.slots_clear += 1,
            FrameVerdict::Undeclared if waiting => st.slots_waiting += 1,
            FrameVerdict::Undeclared => st.slots_undeclared += 1,
        }
        true
    }

    /// A decoded frame: passed on, or held while waiting.
    fn put(&mut self, i: usize, f: SpeechFrame) {
        if self.waiting(i) {
            self.slots[i].frames_held += 1;
            if let Some(a) = self.assign[i].as_mut() {
                a.held += 1;
            }
            let h = &mut self.held[i];
            if h.len() == HELD_MAX {
                h.remove(0);
            }
            h.push(f);
            return;
        }
        Self::count_to_decoder(&mut self.slots[i], f.verdict);
        if self.keep_frames {
            self.frames.push(f);
        }
    }

    /// A full traffic slot: timeslot `tn` (1..=4), usage marker, speech
    /// period of the slot, the 432 descrambled soft bits (blocks 1 and 2).
    pub fn full_slot(&mut self, tn: u8, marker: u8, period: u64, soft: &[f32; SLOT_BITS]) {
        let i = (tn as usize - 1) % 4;
        self.slots[i].full += 1;
        self.slots[i].marker(marker);
        let v = self.verdict(i, marker, period);
        if !self.admit(i, v, 2) {
            return;
        }
        let out = self.dec.decode_full(soft);
        let st = &mut self.slots[i];
        st.frames += 2;
        st.frames_bfi += out.bfi.iter().filter(|&&b| b).count() as u64;
        if self.keep_soft {
            self.soft.push((tn, period, Box::new(*soft)));
        }
        for k in 0..2 {
            self.put(i, SpeechFrame { tn, period, index: k as u8, bfi: out.bfi[k], bits: out.frames[k], verdict: v, prime: false, cell_clear: self.cell_encryption == Some(false) });
        }
    }

    /// The second half of a traffic slot whose first half was stolen: 216
    /// descrambled soft bits (block 2).
    pub fn half_slot(&mut self, tn: u8, marker: u8, period: u64, soft: &[f32; HALF_BITS]) {
        let i = (tn as usize - 1) % 4;
        self.slots[i].half += 1;
        self.slots[i].stolen_halves += 1;
        self.slots[i].marker(marker);
        let v = self.verdict(i, marker, period);
        if !self.admit(i, v, 1) {
            return;
        }
        let (bits, bfi) = self.dec.decode_stolen(soft);
        self.slots[i].frames += 1;
        self.slots[i].frames_bfi += bfi as u64;
        self.put(i, SpeechFrame { tn, period, index: 1, bfi, bits, verdict: v, prime: false, cell_clear: self.cell_encryption == Some(false) });
    }

    /// A traffic slot whose two halves were both stolen for signalling.
    pub fn both_halves_stolen(&mut self, tn: u8, marker: u8) {
        let st = &mut self.slots[(tn as usize - 1) % 4];
        st.stolen_halves += 2;
        st.marker(marker);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_tetra_codec::channel::{encode_full, encode_stolen};

    fn enc(marker: Option<u8>) -> Declaration {
        Declaration { marker, slot: None, stch: false, kind: DeclKind::EncryptedPdu { mode: 3, address: Some(1) } }
    }

    fn flag(marker: u8, encrypted: bool) -> Declaration {
        Declaration { marker: Some(marker), slot: Some(1), stch: false, kind: DeclKind::CallFlag { call: 1974, encrypted, service: true, pdu: "D-SETUP" } }
    }

    fn slots() -> ([f32; SLOT_BITS], [f32; HALF_BITS], [[u8; FRAME_BITS]; 2]) {
        let frames = [[1u8; FRAME_BITS], [0u8; FRAME_BITS]];
        let soft = encode_full(&frames).map(|b| if b == 0 { 1.0 } else { -1.0 });
        let half = encode_stolen(&frames[0]).map(|b| if b == 0 { 1.0 } else { -1.0 });
        (soft, half, frames)
    }

    fn dec() -> TchDecoder {
        let mut t = TchDecoder::new();
        t.keep_frames = true;
        t
    }

    /// One traffic slot of `tn` with usage marker `m` at period `per`.
    fn traffic(t: &mut TchDecoder, tn: u8, m: u8, per: u64) {
        let (soft, _, _) = slots();
        t.aach(tn, Some(m), per);
        t.full_slot(tn, m, per, &soft);
    }

    #[test]
    fn verdict_texts() {
        assert!(matches!(declaration_verdict(&enc(Some(57))), Some(Verdict::Encrypted(s)) if s.contains("57")));
        assert!(matches!(declaration_verdict(&flag(30, true)), Some(Verdict::Encrypted(s)) if s.contains("D-SETUP")));
        assert!(matches!(declaration_verdict(&flag(30, false)), Some(Verdict::Clear(s)) if s.contains("1974")));
        let r = Declaration { marker: Some(3), slot: None, stch: false, kind: DeclKind::Release { call: 1 } };
        assert_eq!(declaration_verdict(&r), None);
    }

    #[test]
    fn encrypted_slots_never_reach_the_decoder() {
        let (soft, half, frames) = slots();
        let mut t = dec();
        t.aach(2, Some(40), 0);
        t.declare(&enc(Some(40)), 0);
        for p in 0..10 {
            t.aach(2, Some(40), 2 * p);
            t.full_slot(2, 40, 2 * p, &soft);
            t.half_slot(2, 40, 2 * p, &half);
        }
        let s = &t.slots[1];
        assert_eq!((s.full, s.half, s.slots_encrypted, s.frames_withheld), (10, 10, 20, 30));
        assert_eq!((s.frames, s.frames_to_decoder_encrypted, t.frames.len()), (0, 0, 0));
        // Another marker on another slot, declared clear before its
        // traffic: decoded.
        t.declare(&flag(41, false), 20);
        t.aach(3, Some(41), 22);
        t.full_slot(3, 41, 22, &soft);
        t.half_slot(3, 41, 24, &half);
        let s = &t.slots[2];
        assert_eq!((s.frames, s.frames_bfi, s.frames_to_decoder_clear), (3, 0, 3));
        assert_eq!(t.frames[0].bits, frames[0]);
        assert_eq!(t.frames[2].bits, frames[0]);
        assert!(t.frames.iter().all(|f| !f.prime && f.verdict == FrameVerdict::Clear));
    }

    #[test]
    fn held_then_declared_clear_primes_and_plays() {
        let mut t = dec();
        for p in 0..10 {
            traffic(&mut t, 1, 20, 2 * p);
        }
        assert!(t.frames.is_empty());
        assert_eq!((t.slots[0].frames_held, t.slots[0].slots_waiting), (20, 10));
        t.declare(&flag(20, false), 20);
        // The latest HELD_MAX frames, to prime only.
        assert_eq!(t.frames.len(), HELD_MAX);
        assert!(t.frames.iter().all(|f| f.prime && f.verdict == FrameVerdict::Clear));
        assert_eq!(t.frames[0].period, 4);
        t.frames.clear();
        traffic(&mut t, 1, 20, 20);
        assert_eq!(t.frames.len(), 2);
        assert!(t.frames.iter().all(|f| !f.prime && f.verdict == FrameVerdict::Clear));
    }

    #[test]
    fn held_then_declared_encrypted_plays_nothing() {
        let mut t = dec();
        for p in 0..10 {
            traffic(&mut t, 4, 34, 2 * p);
        }
        t.declare(&enc(Some(34)), 20);
        traffic(&mut t, 4, 34, 20);
        assert!(t.frames.is_empty());
        let s = &t.slots[3];
        assert_eq!((s.frames_withheld, s.frames_to_decoder_clear + s.frames_to_decoder_undeclared), (22, 0));
        // On the stolen half of the slot, without a usage marker, too.
        let mut t = dec();
        traffic(&mut t, 3, 33, 0);
        t.declare(&Declaration { marker: None, slot: Some(3), stch: true, kind: DeclKind::EncryptedPdu { mode: 3, address: Some(7) } }, 1);
        traffic(&mut t, 3, 33, 2);
        assert!(t.frames.is_empty());
        assert_eq!(t.slots[2].frames_withheld, 4);
    }

    #[test]
    fn wait_expired_plays_as_not_declared() {
        let mut t = dec();
        let mut p = 0;
        while p < WAIT_PERIODS {
            traffic(&mut t, 2, 50, p);
            p += 2;
        }
        assert!(t.frames.is_empty());
        traffic(&mut t, 2, 50, p);
        let prime = t.frames.iter().filter(|f| f.prime).count();
        assert_eq!(prime, HELD_MAX);
        assert!(t.frames.iter().all(|f| f.verdict == FrameVerdict::Undeclared));
        assert_eq!(t.frames.iter().filter(|f| !f.prime).count(), 2);
        assert!(t.slots[1].slots_undeclared >= 1);
    }

    #[test]
    fn cell_without_encryption_plays_undeclared_traffic_at_once() {
        let mut t = dec();
        t.cell_encryption = Some(false);
        traffic(&mut t, 2, 50, 0);
        assert_eq!(t.frames.len(), 2);
        assert!(t.frames.iter().all(|f| !f.prime && f.cell_clear && f.verdict == FrameVerdict::Undeclared));
        // A later declaration of clear changes the verdict.
        t.declare(&flag(50, false), 2);
        traffic(&mut t, 2, 50, 4);
        assert!(t.frames[2..].iter().all(|f| f.verdict == FrameVerdict::Clear));
        // One of encrypted stops the traffic at once.
        let mut t = dec();
        t.cell_encryption = Some(false);
        traffic(&mut t, 2, 51, 0);
        t.frames.clear();
        t.declare(&enc(Some(51)), 2);
        assert_eq!(t.frames.len(), 1);
        assert_eq!(t.frames[0].verdict, FrameVerdict::Encrypted);
        traffic(&mut t, 2, 51, 4);
        assert_eq!(t.frames.len(), 1);
        assert_eq!(t.slots[1].frames_withheld, 2);
    }

    #[test]
    fn cell_with_encryption_or_no_sysinfo_holds_the_traffic() {
        for cell in [Some(true), None] {
            let mut t = dec();
            t.cell_encryption = cell;
            let mut p = 0;
            while p < WAIT_PERIODS {
                traffic(&mut t, 2, 50, p);
                p += 2;
            }
            assert!(t.frames.is_empty(), "{cell:?}");
            traffic(&mut t, 2, 50, p);
            assert_eq!(t.frames.iter().filter(|f| !f.prime).count(), 2, "{cell:?}");
            assert!(t.frames.iter().all(|f| !f.cell_clear));
        }
    }

    #[test]
    fn a_declaration_ends_with_its_assignment() {
        let mut t = dec();
        t.declare(&flag(17, false), 0);
        traffic(&mut t, 1, 17, 2);
        assert_eq!(t.frames.len(), 2);
        // The AACH shows something else on the slot for more than 1 s.
        for p in 3..40 {
            t.aach(1, None, p);
        }
        t.frames.clear();
        // The marker reused: undeclared, held.
        traffic(&mut t, 1, 17, 60);
        assert!(t.frames.is_empty());
        assert_eq!(t.slots[0].assignments, 2);
        // A release ends an assignment too; the next one waits again.
        t.declare(&flag(17, false), 62);
        traffic(&mut t, 1, 17, 64);
        assert!(t.frames.iter().any(|f| !f.prime));
        t.declare(&Declaration { marker: Some(17), slot: Some(1), stch: false, kind: DeclKind::Release { call: 1974 } }, 66);
        t.frames.clear();
        traffic(&mut t, 1, 17, 68);
        assert!(t.frames.is_empty());
        assert_eq!(t.slots[0].assignments, 3);
    }

    #[test]
    fn a_declaration_before_the_traffic_applies_to_it() {
        let mut t = dec();
        t.declare(&enc(Some(9)), 0);
        traffic(&mut t, 2, 9, 30);
        assert!(t.frames.is_empty());
        assert_eq!(t.slots[1].frames_withheld, 2);
        // Too old: not this traffic's.
        let mut t = dec();
        t.declare(&flag(9, false), 0);
        traffic(&mut t, 2, 9, PENDING_PERIODS + 1);
        assert!(t.frames.is_empty());
        assert_eq!(t.slots[1].frames_held, 2);
    }
}
