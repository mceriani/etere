//! From soft channel bits to frames: the interleaved mode's markers and
//! de-interleaver, the frame sync word looked for in every one of the
//! receiver's ambiguities, and the Viterbi decoder, frame by frame.
//!
//! The ambiguities: the carrier loop may sit at any of four phases and the
//! spectrum may be inverted; for the stream of bits that means a swap of
//! the two bits of a symbol (QPSK), a shift by one bit (OQPSK), and the
//! inversion of either rail. The search runs on the stream as it comes
//! (all offsets, so shifts are covered) and on the stream with the bits of
//! each symbol swapped, with the four sign patterns, and on both streams
//! differentially decoded (where the signs cancel).

use super::consts::{CADU_BYTES, CADU_CODED_BITS, INT_BRANCHES, INT_DATA, INT_GROUP, INT_MARKER, INT_STEP, SYNC_CODED, SYNC_CODED_UNSURE};
use super::viterbi::Viterbi;

/// Bits of the sync pattern compared (the first ones depend on the frame before).
const PATTERN_BITS: u32 = 64 - SYNC_CODED_UNSURE;
const PATTERN_MASK: u64 = (1u64 << PATTERN_BITS) - 1;
/// Mismatches allowed: a candidate, its confirmation one frame later, and
/// the check of each frame while locked.
const T_CAND: u8 = 8;
const T_CONF: u8 = 12;
const T_TRACK: u8 = 16;
/// Positions either side of the expected one where the sync may be.
const SLACK: u64 = 3;
/// Missed syncs in a row before the lock is let go.
const MISSES: u32 = 8;
/// Pairs decoded past the end of a frame before its bits are decided.
const TAIL_PAIRS: usize = 96;
const RING: usize = 1 << 16;
const MM_RING: usize = 256;
const VARIANTS: usize = 12;

/// One of the receiver's ambiguities, as a way to read the bit stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    /// The two bits of each symbol swapped.
    pub swap: bool,
    /// Differentially decoded (then the signs do not matter, but the
    /// complement is kept as a case).
    pub diff: bool,
    /// Bit 0: invert bits at even positions; bit 1: at odd positions.
    pub flip: u8,
}

impl Variant {
    fn index(self) -> usize {
        match (self.diff, self.swap) {
            (false, false) => self.flip as usize,
            (false, true) => 4 + self.flip as usize,
            (true, false) => 8 + (self.flip == 3) as usize,
            (true, true) => 10 + (self.flip == 3) as usize,
        }
    }

    fn from_index(i: usize) -> Variant {
        match i {
            0..=3 => Variant { swap: false, diff: false, flip: i as u8 },
            4..=7 => Variant { swap: true, diff: false, flip: (i - 4) as u8 },
            8 | 9 => Variant { swap: false, diff: true, flip: if i == 9 { 3 } else { 0 } },
            _ => Variant { swap: true, diff: true, flip: if i == 11 { 3 } else { 0 } },
        }
    }
}

/// A frame read off the stream.
pub struct FrameBits {
    /// Position of its first channel bit in the stream given to [`FrameSync`].
    pub start: u64,
    pub variant: Variant,
    pub bytes: [u8; CADU_BYTES],
    /// Channel bits compared after encoding the decision again, and how many differed.
    pub compared: u64,
    pub corrected: u64,
    /// The sync word at the expected place (false: frame read where it should be).
    pub sync_seen: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Searching,
    Locked { variant: Variant, next: u64, misses: u32 },
}

pub struct FrameSync {
    ring: Vec<i8>,
    pos: u64,
    reg: [u64; 4],
    /// Mismatches of each variant for the last positions (pattern ending there).
    mm: Vec<[u8; VARIANTS]>,
    cands: Vec<(u64, usize)>,
    state: State,
    vit: Viterbi,
    bits: Vec<u8>,
}

impl Default for FrameSync {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameSync {
    pub fn new() -> FrameSync {
        FrameSync {
            ring: vec![0; RING],
            pos: 0,
            reg: [0; 4],
            mm: vec![[255; VARIANTS]; MM_RING],
            cands: Vec::with_capacity(32),
            state: State::Searching,
            vit: Viterbi::new(),
            bits: Vec::with_capacity(CADU_CODED_BITS / 2 + 2 * TAIL_PAIRS + 512),
        }
    }

    pub fn locked(&self) -> bool {
        matches!(self.state, State::Locked { .. })
    }

    pub fn variant(&self) -> Option<Variant> {
        match self.state {
            State::Locked { variant, .. } => Some(variant),
            State::Searching => None,
        }
    }

    /// Back to searching (a hole in the stream).
    pub fn unlock(&mut self) {
        self.state = State::Searching;
        self.cands.clear();
    }

    pub fn heap_bytes(&self) -> usize {
        RING + MM_RING * VARIANTS + 2048 * 9 + self.bits.capacity()
    }

    /// One symbol's two soft values (positions 2k and 2k + 1).
    pub fn push_pair(&mut self, a: i8, b: i8, out: &mut Vec<FrameBits>) {
        let m = self.pos;
        self.ring[(m as usize) & (RING - 1)] = a;
        self.ring[(m as usize + 1) & (RING - 1)] = b;
        let (ha, hb) = ((a < 0) as u64, (b < 0) as u64);
        // Normal stream, then the one with the two bits of the symbol swapped.
        for (k, bits) in [[ha, hb], [hb, ha]].into_iter().enumerate() {
            for x in bits {
                self.reg[k] = (self.reg[k] << 1) | x;
                let d = (self.reg[k] ^ (self.reg[k] >> 2)) & 1;
                self.reg[2 + k] = (self.reg[2 + k] << 1) | d;
            }
        }
        self.pos = m + 2;
        self.compute(m, 1);
        self.compute(m + 1, 0);
        self.after(m, out);
        self.after(m + 1, out);
    }

    /// Mismatches of every variant for the pattern ending at `m`; the
    /// registers are `lag` bits past it (register bit j = position m - j
    /// after the shift).
    fn compute(&mut self, m: u64, lag: u32) {
        let p = SYNC_CODED & PATTERN_MASK;
        let fe = if m & 1 == 0 { 0x5555_5555_5555_5555u64 } else { 0xAAAA_AAAA_AAAA_AAAAu64 };
        let n = PATTERN_BITS as u8;
        let mut r = [0u8; VARIANTS];
        for k in 0..2 {
            let w = self.reg[k] >> lag;
            let v0 = ((w ^ p) & PATTERN_MASK).count_ones() as u8;
            let v1 = ((w ^ p ^ fe) & PATTERN_MASK).count_ones() as u8;
            r[4 * k] = v0;
            r[4 * k + 1] = v1;
            r[4 * k + 2] = n - v1;
            r[4 * k + 3] = n - v0;
            let wd = self.reg[2 + k] >> lag;
            let d = ((wd ^ p) & PATTERN_MASK).count_ones() as u8;
            r[8 + 2 * k] = d;
            r[8 + 2 * k + 1] = n - d;
        }
        self.mm[(m as usize) % MM_RING] = r;
    }

    /// Best (mismatches, start) of variant `v` for a pattern starting within
    /// SLACK of `at`.
    fn best_near(&self, at: u64, v: usize) -> (u8, u64) {
        let mut best = (255u8, at);
        for q in (at - SLACK)..=(at + SLACK) {
            let x = self.mm[((q + 63) as usize) % MM_RING][v];
            if x < best.0 || (x == best.0 && q == at) {
                best = (x, q);
            }
        }
        best
    }

    /// Searching and tracking after the pattern ending at `m` is known.
    fn after(&mut self, m: u64, out: &mut Vec<FrameBits>) {
        if m < 63 + SLACK {
            return;
        }
        let start = m - 63;
        let n = CADU_CODED_BITS as u64;
        match self.state {
            State::Searching => {
                // Confirm candidates whose next frame's pattern is known now.
                let mut confirmed: Option<(u64, usize)> = None;
                let mut i = 0;
                while i < self.cands.len() {
                    let (s, v) = self.cands[i];
                    if start < s + n + SLACK {
                        i += 1;
                        continue;
                    }
                    self.cands.swap_remove(i);
                    if confirmed.is_none() && self.best_near(s + n, v).0 <= T_CONF {
                        confirmed = Some((s, v));
                    }
                }
                if let Some((s, v)) = confirmed {
                    self.cands.clear();
                    self.state = State::Locked { variant: Variant::from_index(v), next: s, misses: 0 };
                    return;
                }
                let r = self.mm[(m as usize) % MM_RING];
                for (v, &x) in r.iter().enumerate() {
                    if x <= T_CAND && self.cands.len() < 32 && !self.cands.iter().any(|&(s, w)| w == v && s + 2 * SLACK >= start) {
                        self.cands.push((start, v));
                    }
                }
            }
            State::Locked { variant, next, misses } => {
                // The frame at `next` is decoded once the decoder's tail past
                // its end is in; then the sync of the frame after it decides.
                if m < next + n + 2 * TAIL_PAIRS as u64 {
                    return;
                }
                self.decode(next, variant, misses == 0, out);
                let after = next + n;
                let (x, q) = self.best_near(after, variant.index());
                if x <= T_TRACK {
                    self.state = State::Locked { variant, next: q, misses: 0 };
                    return;
                }
                // Another reading of the stream (a slip of the carrier loop)?
                let mut other: Option<(u8, u64, usize)> = None;
                for v in 0..VARIANTS {
                    let (x, q) = self.best_near(after, v);
                    if x <= T_CAND && other.is_none_or(|o| x < o.0) {
                        other = Some((x, q, v));
                    }
                }
                if let Some((_, q, v)) = other {
                    self.state = State::Locked { variant: Variant::from_index(v), next: q, misses: 0 };
                } else if misses + 1 >= MISSES {
                    self.unlock();
                } else {
                    self.state = State::Locked { variant, next: after, misses: misses + 1 };
                }
            }
        }
    }

    /// Canonical soft value at `p` under `v`.
    #[inline]
    fn canon(&self, p: u64, v: Variant) -> i32 {
        let get = |q: u64| -> i32 {
            let q = if v.swap { q ^ 1 } else { q };
            self.ring[(q as usize) & (RING - 1)] as i32
        };
        if v.diff {
            let (x, y) = (get(p), get(p.wrapping_sub(2)));
            let s = if (x < 0) != (y < 0) { -1 } else { 1 };
            let m = x.abs().min(y.abs());
            if v.flip == 3 {
                -s * m
            } else {
                s * m
            }
        } else {
            let x = get(p);
            let f = if p & 1 == 0 { v.flip & 1 } else { v.flip & 2 };
            if f != 0 {
                -x
            } else {
                x
            }
        }
    }

    fn decode(&mut self, start: u64, v: Variant, sync_seen: bool, out: &mut Vec<FrameBits>) {
        self.vit.reset();
        self.bits.clear();
        let _ = self.vit.take_counts();
        let pairs = CADU_CODED_BITS / 2 + TAIL_PAIRS;
        for i in 0..pairs as u64 {
            let p = start + 2 * i;
            let (a, b) = (self.canon(p, v), self.canon(p + 1, v));
            self.vit.push(a, b, &mut self.bits);
        }
        self.vit.flush(&mut self.bits);
        let (compared, corrected) = self.vit.take_counts();
        let mut bytes = [0u8; CADU_BYTES];
        for (i, byte) in bytes.iter_mut().enumerate() {
            let mut x = 0u8;
            for &b in &self.bits[i * 8..i * 8 + 8] {
                x = (x << 1) | b;
            }
            *byte = x;
        }
        out.push(FrameBits { start, variant: v, bytes, compared, corrected, sync_seen });
    }
}

/// The interleaved mode: markers found in the stream, then the 36 branches
/// put back in order. Output: the coded stream (with erasures, 0, where
/// nothing was received), to a [`FrameSync`].
pub struct Deinterleaver {
    ring: Vec<i8>,
    pos: u64,
    reg: [u32; 2],
    counts: Vec<u16>,
    /// Locked marker: (stream swapped, flip, phase = position mod 80 of the
    /// marker's last bit).
    lock: Option<(bool, u8, usize)>,
    /// The phase of the groups, kept after the markers are lost.
    phase: Option<usize>,
    weak: u32,
    group: u64,
    in_group: usize,
    pending: Option<i8>,
    last_pair: [i8; 2],
}

/// Groups per marker evaluation and the exact matches needed (of that many).
const MARK_GROUPS: u64 = 32;
const MARK_MIN: u16 = 12;
const MARK_LOST: u16 = 6;

impl Default for Deinterleaver {
    fn default() -> Self {
        Self::new()
    }
}

impl Deinterleaver {
    pub fn new() -> Deinterleaver {
        Deinterleaver {
            ring: vec![0; INT_BRANCHES * INT_STEP],
            pos: 0,
            reg: [0; 2],
            counts: vec![0; 2 * 4 * INT_GROUP],
            lock: None,
            phase: None,
            weak: 0,
            group: 0,
            in_group: 0,
            pending: None,
            last_pair: [0; 2],
        }
    }

    pub fn locked(&self) -> bool {
        self.lock.is_some()
    }

    /// The markers are let go (a hole in the stream); the groups go on.
    pub fn unlock(&mut self) {
        self.lock = None;
        self.counts.iter_mut().for_each(|c| *c = 0);
    }

    pub fn heap_bytes(&self) -> usize {
        self.ring.len() + self.counts.len() * 2
    }

    /// One symbol's soft values; de-interleaved pairs go to `fs`.
    pub fn push_pair(&mut self, a: i8, b: i8, fs: &mut FrameSync, out: &mut Vec<FrameBits>) {
        self.last_pair = [a, b];
        for (i, v) in [a, b].into_iter().enumerate() {
            let m = self.pos;
            self.pos += 1;
            let h = (v < 0) as u32;
            let other = self.last_pair[1 - i];
            let hs = (other < 0) as u32;
            self.reg[0] = (self.reg[0] << 1) | h;
            self.reg[1] = (self.reg[1] << 1) | hs;
            self.marker(m);
            self.data(m, fs, out);
        }
    }

    fn marker(&mut self, m: u64) {
        let fe: u32 = if m & 1 == 0 { 0x55 } else { 0xAA };
        let ph = (m % INT_GROUP as u64) as usize;
        for s in 0..2 {
            let w = self.reg[s] & 0xFF;
            let v0 = (w ^ INT_MARKER as u32).count_ones();
            let v1 = (w ^ INT_MARKER as u32 ^ fe).count_ones();
            for (flip, mm) in [(0usize, v0), (1, v1), (2, 8 - v1), (3, 8 - v0)] {
                if mm == 0 {
                    let c = &mut self.counts[(s * 4 + flip) * INT_GROUP + ph];
                    *c = c.saturating_add(1);
                }
            }
        }
        let span = MARK_GROUPS * INT_GROUP as u64;
        if m % span != span - 1 {
            return;
        }
        let (mut best, mut bi) = (0u16, 0usize);
        for (i, &c) in self.counts.iter().enumerate() {
            if c > best {
                best = c;
                bi = i;
            }
        }
        self.counts.iter_mut().for_each(|c| *c = 0);
        let found = (bi / (4 * INT_GROUP) == 1, ((bi / INT_GROUP) % 4) as u8, bi % INT_GROUP);
        if best >= MARK_MIN {
            self.weak = 0;
            if self.lock != Some(found) {
                self.lock = Some(found);
                self.set_phase(found.2);
            }
        } else if self.lock.is_some() && best < MARK_LOST {
            self.weak += 1;
            if self.weak >= 2 {
                self.lock = None;
            }
        }
    }

    fn set_phase(&mut self, ph: usize) {
        if self.phase != Some(ph) {
            // A group cut short is finished with erasures by `data`.
            self.phase = Some(ph);
        }
    }

    fn data(&mut self, m: u64, fs: &mut FrameSync, out: &mut Vec<FrameBits>) {
        let Some(ph) = self.phase else { return };
        let k = ((m + INT_GROUP as u64 - ph as u64) % INT_GROUP as u64) as usize;
        if k == 0 {
            // Marker's last bit: a group cut short by a change of phase is
            // completed with erasures.
            while self.in_group != 0 {
                self.put(0, fs, out);
            }
            return;
        }
        if k > INT_DATA {
            return;
        }
        let v = match self.lock {
            Some((swap, flip, _)) => {
                // Value of position m in the chosen stream, with its sign.
                let x = if swap {
                    if m & 1 == 0 {
                        self.last_pair[1]
                    } else {
                        self.last_pair[0]
                    }
                } else if m & 1 == 0 {
                    self.last_pair[0]
                } else {
                    self.last_pair[1]
                };
                let f = if m & 1 == 0 { flip & 1 } else { flip & 2 };
                if f != 0 {
                    x.saturating_neg()
                } else {
                    x
                }
            }
            None => 0,
        };
        if self.in_group != k - 1 {
            // Out of step (phase change): finish the group, start again.
            while self.in_group != 0 && self.in_group < k - 1 {
                self.put(0, fs, out);
            }
            if self.in_group != k - 1 {
                while self.in_group != 0 {
                    self.put(0, fs, out);
                }
                for _ in 0..k - 1 {
                    self.put(0, fs, out);
                }
            }
        }
        self.put(v, fs, out);
    }

    fn put(&mut self, v: i8, fs: &mut FrameSync, out: &mut Vec<FrameBits>) {
        let l = self.ring.len() as u64;
        let j = self.group * INT_DATA as u64 + self.in_group as u64;
        let b = (j % INT_BRANCHES as u64) as usize;
        let w = (j + ((INT_BRANCHES - 1 - b) * INT_STEP) as u64) % l;
        self.ring[w as usize] = v;
        let r = (j % l) as usize;
        let o = self.ring[r];
        self.ring[r] = 0;
        self.in_group += 1;
        if self.in_group == INT_DATA {
            self.in_group = 0;
            self.group += 1;
        }
        match self.pending.take() {
            None => self.pending = Some(o),
            Some(first) => fs.push_pair(first, o, out),
        }
    }
}
