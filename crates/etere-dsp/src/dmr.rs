//! DMR (ETSI TS 102 361) decoder: burst stream, signalling and voice
//! frames, from the FM discriminator output.
//!
//! What is transmitted in clear is decoded: colour code, slot, link control
//! (talk group / target and source), CSBK, data headers and short data,
//! talker alias, GPS, and the AMBE+2 voice frames (49 parameter bits each).
//! Nothing protected is ever decoded or attempted: a call is reported as
//! encrypted only when the transmission declares it in a field received
//! with a valid checksum (a PI header, or the privacy service option of a
//! full LC / embedded LC); its voice frames are counted and dropped. A call
//! whose protection state has not (yet) been declared keeps its frames on
//! hold until a checksum-valid field says it is in clear (an LC with the
//! privacy option off, or QR-valid EMBs with the privacy indicator off); if
//! none does, they are dropped too. Anything that merely fails to decode is reported as not
//! decoded, never as encrypted.
//!
//! # Method
//!
//! Input: instantaneous frequency (Hz) at any rate >= ~20 kHz ([`Dmr`]), or
//! complex baseband through [`DmrFrontEnd`] (channel filter and
//! discriminator, as in [`crate::fsk4`]). A root-raised-cosine matched filter
//! (roll-off 0.2) gives the symbol stream. Sync words (TS 102 361-1 table
//! 9.2 and the direct-mode words, see [`crate::fsk4`]) are searched at every
//! sample by normalised correlation (fit `a * pattern + b`: `a` is the level
//! spacing, `b` the carrier offset). A validated sync starts a burst grid
//! (one burst every 30 ms = 144 symbols: 12 CACH/guard symbols then 132
//! burst symbols with the sync or EMB field at symbols 54..78). Each grid
//! burst is re-timed on its own sync when it has one; voice bursts B-F
//! (EMB instead of sync) keep the grid timing. The two time slots are the
//! grid parities; in BS mode the CACH TACT says which is which, in direct
//! mode the TS1/TS2 sync words do, in MS mode the slot is unknown.
//!
//! The burst layouts, slot type, EMB, CACH and the FEC/CRC sources are cited
//! in [`fec`], [`ambe`], [`pdu`] and [`crate::fsk4`].

pub mod ambe;
pub mod fec;
pub mod pdu;
#[cfg(test)]
pub(crate) mod tests;

use crate::fir::{kaiser_taps, lowpass, FirStage};
use crate::fsk4::{self, level_dibit, SyncKind};
use num_complex::Complex32;
use std::collections::VecDeque;

pub use ambe::AmbeFrame;
pub use pdu::{Csbk, CsbkKind, DataHeader, Dpf, Gps, Lc, PiHeader};

pub const SYMBOL_RATE: f64 = 4_800.0;
/// Symbols from one burst to the next (30 ms).
const BURST: f64 = 144.0;
/// Burst symbols before the sync/EMB field.
const BEFORE_SYNC: i32 = 54;
/// CACH symbols before a burst (BS mode).
const CACH: i32 = 12;
/// Free search: correlation needed to look at a candidate.
const R_SEARCH: f32 = 0.85;
/// On the grid: correlation accepted for a sync (expected anywhere), when
/// voice burst B-F is expected (an EMB field), and when burst A is due.
const R_GRID: f32 = 0.75;
const R_GRID_IN_VOICE: f32 = 0.9;
const R_GRID_VOICE_A: f32 = 0.6;
/// A voice sync alone (no slot type to check) starts a grid only this good.
const R_VOICE_ACQUIRE: f32 = 0.92;
/// Outer deviation accepted: nominal 1944 Hz within this factor.
const DEVIATION_FACTOR: f64 = 1.5;
/// Sync symbols must lie within this many level units of their level.
const SYNC_TOLERANCE: f32 = 0.9;
/// Bursts without any valid field after which the grid is dropped.
const LOST_AFTER: u64 = 25;
/// A grid with nothing valid for this many bursts gives way to an off-grid sync.
const WEAK_AFTER: u64 = 3;
/// A call with no voice burst for this many grid bursts has ended.
const CALL_TIMEOUT: u64 = 14;
/// Frames held while the protection state is unknown (one minute).
const MAX_PENDING: usize = 3000;
/// Identical readings of a checksum-failing voice LC needed to report it as
/// an unverified identity, and the error-free share of the call's voice
/// frames required (a clean signal: the failure is not noise).
const UNVERIFIED_READINGS: u32 = 3;
const UNVERIFIED_CLEAN: f64 = 0.9;
/// Distinct checksum-failing LCs remembered per slot.
const UNVERIFIED_KEEP: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Base station (repeater) outbound: CACH present, both slots.
    Bs,
    /// Mobile station sourced.
    Ms,
    /// Direct mode (TDMA) time slot 1 / 2.
    Direct,
}

/// Which signalling carried an LC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LcOrigin {
    Header,
    Terminator,
    Embedded,
}

/// How the transmission declared protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declaration {
    /// PI header with valid CRC.
    PiHeader { algorithm: u8, key_id: u8 },
    /// Privacy service option of a checksum-valid LC.
    LcPrivacy(LcOrigin),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Privacy {
    /// Declared in clear by a checksum-valid field: an LC with the privacy
    /// option off, or at least two QR-valid EMBs with the privacy indicator
    /// off (and no PI header, no LC privacy option, no EMB indicator set).
    Clear,
    Declared(Declaration),
    /// The EMB privacy indicator is set (QR-valid) without a PI header or
    /// LC declaring it: not labelled encrypted, but nothing is decoded.
    EmbIndicator,
    /// Nothing checksum-valid said yet.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallInfo {
    pub lc: Option<Lc>,
    pub origin: Option<LcOrigin>,
    pub privacy: Privacy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallSummary {
    pub lc: Option<Lc>,
    pub privacy: Privacy,
    /// Voice frames received and how many needed no correction.
    pub frames: u32,
    pub frames_clean: u32,
    pub corrected_bits: u32,
    /// Frames dropped (protected or protection never declared).
    pub withheld: u32,
}

/// Fields that could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    PiHeader,
    VoiceHeader,
    Terminator,
    Csbk,
    DataHeader,
    DataBlock,
    DataPacket,
    EmbeddedLc,
    Rate1Data,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// Too many errors for the FEC.
    Fec,
    /// FEC passed but the checksum did not.
    Crc,
    /// A data block with no header before it, or a packet cut short.
    Incomplete,
    /// Not implemented here.
    Unsupported,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Colour code and mode, when first seen or changed.
    Carrier { colour_code: u8, mode: Mode },
    /// Identity or protection state of the call on a slot (new or changed).
    Call(CallInfo),
    CallEnd(CallSummary),
    /// A voice frame of a call in clear.
    Voice(AmbeFrame),
    Pi(PiHeader),
    Csbk(Csbk),
    /// An LC that is not a voice call LC (other FLCO, other FID).
    OtherLc { lc: Lc, origin: LcOrigin },
    DataHeader(DataHeader),
    /// A reassembled data packet with a valid CRC-32: user data without pad.
    Data { header: DataHeader, payload: Vec<u8>, text: Option<String> },
    TalkerAlias(String),
    Gps(Gps),
    /// CACH short LC (28 bits: SLCO 4 bits, data 24 bits).
    ShortLc(u32),
    Undecoded { field: Field, why: Failure },
    /// A call whose LCs all failed their checksum, but whose voice LC
    /// information bits (72) were read identically `readings` times on the
    /// slot with a clean signal: a network with a non-standard checksum.
    /// The identity is unverified; the LC's service options are not used
    /// (privacy comes from the call's checksum-valid fields only).
    UnverifiedCall { lc: Lc, readings: u32, privacy: Privacy },
}

#[derive(Clone, Debug, PartialEq)]
pub struct DmrEvent {
    /// Seconds from the start of the input.
    pub time: f64,
    /// Time slot 1 or 2 when known.
    pub slot: Option<u8>,
    pub event: Event,
}

// ------------------------------------------------------------------ front end

/// Channel filter and FM discriminator: complex baseband (the emission
/// centred, rate ~50 kHz) to instantaneous frequency in Hz.
pub struct DmrFrontEnd {
    chan: FirStage,
    fs: f64,
    tmp: Vec<f32>,
    prev: Complex32,
}

impl DmrFrontEnd {
    pub fn new(rate: f64) -> Self {
        let mut chan = FirStage::new(1, 4096);
        chan.set_real_taps(&lowpass(7_000.0 / rate, kaiser_taps(50.0, 3_000.0 / rate), 50.0));
        DmrFrontEnd { chan, fs: rate, tmp: Vec::new(), prev: Complex32::new(1.0, 0.0) }
    }

    pub fn rate(&self) -> f64 {
        self.fs
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<f32>) {
        self.tmp.clear();
        self.chan.process_complex(x, &mut self.tmp);
        let k = self.fs as f32 / (2.0 * std::f32::consts::PI);
        for p in self.tmp.as_chunks::<2>().0 {
            let c = Complex32::new(p[0], p[1]);
            out.push((c * self.prev.conj()).arg() * k);
            self.prev = c;
        }
    }
}

// ------------------------------------------------------------------ decoder

#[derive(Clone, Copy, Debug)]
struct Cand {
    pos: f64,
    pat: usize,
    r: f32,
    a: f32,
    b: f32,
}

#[derive(Clone, Copy, Debug)]
struct Grid {
    /// Absolute sample position of the next burst's sync symbol 0.
    pos: f64,
    /// Burst counter (parity = slot index).
    n: u64,
    a: f32,
    b: f32,
    mode: Mode,
    /// Last burst with any valid field.
    last_good: u64,
}

/// What was last announced for a call: (FLCO, group/target, source) and privacy.
type Announced = (Option<(u8, u32, u32)>, Privacy);

#[derive(Default)]
struct Call {
    lc: Option<Lc>,
    lc_origin: Option<LcOrigin>,
    declared: Option<Declaration>,
    clear_lc: bool,
    emb_pi: bool,
    /// QR-valid EMBs with the privacy indicator off.
    emb_clear: u32,
    announced: Option<Announced>,
    frames: u32,
    frames_clean: u32,
    corrected: u32,
    withheld: u32,
    pending: Vec<AmbeFrame>,
    last_voice: u64,
}

impl Call {
    fn privacy(&self) -> Privacy {
        if let Some(d) = self.declared {
            Privacy::Declared(d)
        } else if self.emb_pi {
            Privacy::EmbIndicator
        } else if self.clear_lc || self.emb_clear >= 2 {
            Privacy::Clear
        } else {
            Privacy::Unknown
        }
    }
}

struct DataRx {
    header: DataHeader,
    bytes: Vec<u8>,
    got: u8,
    /// Confirmed blocks whose CRC-9 failed.
    bad_blocks: u32,
    /// A proprietary header was one of the blocks.
    proprietary: bool,
}

#[derive(Default)]
struct SlotState {
    /// Position in the voice superframe of the last voice burst (0 = A).
    voice_pos: Option<u8>,
    /// Embedded signalling fragments being assembled.
    emb: Vec<u8>,
    call: Option<Call>,
    data: Option<DataRx>,
    alias: pdu::TalkerAlias,
    /// Slot number told by the CACH or a direct-mode sync.
    number: Option<u8>,
    /// Identity of the last LC announced (to report a terminator once).
    last_lc: Option<(u8, u32, u32)>,
    /// Checksum-failing voice LCs (72 information bits) read on this slot
    /// since the carrier was acquired, with how many times each was read.
    readings: Vec<([u8; 9], u32)>,
    /// The checksum-failing LCs read during the current call.
    recent: Vec<[u8; 9]>,
}

pub struct Dmr {
    fs: f64,
    sps: f64,
    taps: Vec<f32>,
    xin: Vec<f32>,
    /// Matched-filter output and the absolute index of `y[0]`.
    y: Vec<f32>,
    y_base: usize,
    search_at: usize,
    cands: VecDeque<Cand>,
    patterns: [[f32; 24]; 4],
    pat_sum: [f32; 4],
    pat_var: [f32; 4],
    grid: Option<Grid>,
    inverted: bool,
    slots: [SlotState; 2],
    cc_seen: Option<u8>,
    carrier: Option<(u8, Mode)>,
    cach_buf: Vec<u8>,
    soft: Vec<f32>,
    short_lc: Option<u32>,
    /// Time of the last colour code read twice in a row from checksum-valid
    /// fields (slot type, EMB), seconds.
    confirmed_at: Option<f64>,
    out: Vec<DmrEvent>,
}

/// Data sync patterns searched (voice ones are their complements).
const PATTERN_KINDS: [SyncKind; 4] = [SyncKind::BsData, SyncKind::MsData, SyncKind::Ts1Data, SyncKind::Ts2Data];

impl Dmr {
    /// `rate`: sample rate of the frequency samples given to [`Dmr::process`].
    pub fn new(rate: f64) -> Self {
        let sps = rate / SYMBOL_RATE;
        let half = (4.0 * sps).ceil() as i32;
        // Root-raised-cosine matched filter (the transmitter uses the same shape).
        let taps: Vec<f32> = (-half..=half).map(|k| (fsk4::rrc(k as f64 / sps, fsk4::ROLLOFF) / sps) as f32).collect();
        let mut patterns = [[0f32; 24]; 4];
        let mut pat_sum = [0f32; 4];
        let mut pat_var = [0f32; 4];
        for (i, k) in PATTERN_KINDS.iter().enumerate() {
            let (bits, n) = fsk4::sync_word(*k);
            for (j, l) in fsk4::bits_to_levels(bits, n).into_iter().enumerate() {
                patterns[i][j] = l as f32;
            }
            pat_sum[i] = patterns[i].iter().sum();
            let spp: f32 = patterns[i].iter().map(|v| v * v).sum();
            pat_var[i] = spp - pat_sum[i] * pat_sum[i] / 24.0;
        }
        Dmr {
            fs: rate,
            sps,
            taps,
            xin: Vec::new(),
            y: Vec::new(),
            y_base: 0,
            search_at: 0,
            cands: VecDeque::new(),
            patterns,
            pat_sum,
            pat_var,
            grid: None,
            inverted: false,
            slots: Default::default(),
            cc_seen: None,
            carrier: None,
            cach_buf: Vec::new(),
            soft: Vec::new(),
            short_lc: None,
            confirmed_at: None,
            out: Vec::new(),
        }
    }

    /// Feeds instantaneous frequency samples (Hz); decoded events are
    /// appended to `out` in time order.
    pub fn process(&mut self, freq_hz: &[f32], out: &mut Vec<DmrEvent>) {
        self.xin.extend_from_slice(freq_hz);
        let nt = self.taps.len();
        if self.xin.len() >= nt {
            let n = self.xin.len() - nt + 1;
            self.y.reserve(n);
            for i in 0..n {
                let w = &self.xin[i..i + nt];
                let mut s = 0.0f32;
                for (a, b) in w.iter().zip(&self.taps) {
                    s += a * b;
                }
                self.y.push(s);
            }
            self.xin.drain(..n);
        }
        self.search();
        self.run();
        self.trim();
        out.append(&mut self.out);
    }

    /// Time (seconds from the start of the input) of the last burst whose
    /// colour code, read from a checksum-valid slot type or EMB, agreed with
    /// the previous one: the carrier is DMR.
    pub fn confirmed_at(&self) -> Option<f64> {
        self.confirmed_at
    }

    /// Ends the input: closes open calls.
    pub fn finish(&mut self, out: &mut Vec<DmrEvent>) {
        let t = self.y_end() as f64 / self.fs;
        for k in 0..2 {
            self.end_call(k, t);
            self.slots[k].voice_pos = None;
        }
        out.append(&mut self.out);
    }

    fn y_end(&self) -> usize {
        self.y_base + self.y.len()
    }

    fn at(&self, pos: f64) -> Option<f32> {
        let t = pos - self.y_base as f64;
        if t < 0.0 {
            return None;
        }
        let i = t.floor() as usize;
        if i + 1 >= self.y.len() {
            return None;
        }
        let u = (t - i as f64) as f32;
        Some(self.y[i] + u * (self.y[i + 1] - self.y[i]))
    }

    /// Fit of pattern `p` at `pos`: (r, a, b).
    fn fit(&self, pos: f64, p: usize) -> Option<(f32, f32, f32)> {
        let (mut sv, mut svv, mut spv) = (0f32, 0f32, 0f32);
        for k in 0..24 {
            let v = self.at(pos + k as f64 * self.sps)?;
            sv += v;
            svv += v * v;
            spv += self.patterns[p][k] * v;
        }
        let cov = spv - self.pat_sum[p] * sv / 24.0;
        let varv = svv - sv * sv / 24.0;
        if varv <= 0.0 {
            return Some((0.0, 0.0, 0.0));
        }
        let r = cov / (self.pat_var[p] * varv).sqrt();
        let a = cov / self.pat_var[p];
        Some((r, a, (sv - a * self.pat_sum[p]) / 24.0))
    }

    fn deviation_ok(a: f32, b: f32) -> bool {
        let d = 3.0 * a.abs() as f64;
        (fsk4::DMR_OUTER_DEVIATION_HZ / DEVIATION_FACTOR..=fsk4::DMR_OUTER_DEVIATION_HZ * DEVIATION_FACTOR).contains(&d) && (b as f64).abs() <= fsk4::MAX_OFFSET_HZ
    }

    fn sync_symbols_ok(&self, pos: f64, p: usize, a: f32, b: f32) -> bool {
        (0..24).all(|k| self.at(pos + k as f64 * self.sps).is_some_and(|v| ((v - b) / a - self.patterns[p][k]).abs() <= SYNC_TOLERANCE))
    }

    /// Best fit around `pos` (+-`span` samples) over the four patterns, with
    /// a parabolic refinement of the timing.
    fn best_fit(&self, pos: f64, span: i32) -> Option<Cand> {
        let mut best: Option<(f64, usize, f32)> = None;
        for d in -span..=span {
            let q = pos + d as f64;
            for p in 0..4 {
                let (r, _, _) = self.fit(q, p)?;
                if best.is_none_or(|b| r.abs() > b.2.abs()) {
                    best = Some((q, p, r));
                }
            }
        }
        let (q, p, r) = best?;
        let mut pos = q;
        if let (Some((rm, _, _)), Some((rp, _, _))) = (self.fit(q - 1.0, p), self.fit(q + 1.0, p)) {
            let (rm, rp, r0) = (rm.abs() as f64, rp.abs() as f64, r.abs() as f64);
            let den = rm - 2.0 * r0 + rp;
            if den < 0.0 {
                pos += (0.5 * (rm - rp) / den).clamp(-0.5, 0.5);
            }
        }
        let (r, a, b) = self.fit(pos, p)?;
        Some(Cand { pos, pat: p, r, a, b })
    }

    /// Free search for sync words up to the end of the filtered samples.
    fn search(&mut self) {
        let span = (23.0 * self.sps).ceil() as usize + 2;
        let offs: Vec<usize> = (0..24).map(|k| (k as f64 * self.sps).round() as usize).collect();
        let end = self.y_end().saturating_sub(span + self.sps.ceil() as usize + 2);
        let mut i = self.search_at.max(self.y_base);
        while i < end {
            let base = i - self.y_base;
            let (mut sv, mut svv) = (0f32, 0f32);
            let mut spv = [0f32; 4];
            for (k, &o) in offs.iter().enumerate() {
                let v = self.y[base + o];
                sv += v;
                svv += v * v;
                for p in 0..4 {
                    spv[p] += self.patterns[p][k] * v;
                }
            }
            let varv = svv - sv * sv / 24.0;
            let mut hit = false;
            if varv > 0.0 {
                for p in 0..4 {
                    let r = (spv[p] - self.pat_sum[p] * sv / 24.0) / (self.pat_var[p] * varv).sqrt();
                    if r.abs() >= R_SEARCH {
                        hit = true;
                    }
                }
            }
            if !hit {
                i += 1;
                continue;
            }
            // Best within one symbol.
            let c = self.best_fit(i as f64 + (self.sps / 2.0).floor(), (self.sps / 2.0).ceil() as i32);
            match c {
                Some(c) if c.r.abs() >= R_SEARCH && Self::deviation_ok(c.a, c.b) && self.sync_symbols_ok(c.pos, c.pat, c.a, c.b) => {
                    self.cands.push_back(c);
                    i = c.pos as usize + (20.0 * self.sps) as usize;
                }
                _ => i += 1,
            }
        }
        self.search_at = i.max(self.search_at);
    }

    fn trim(&mut self) {
        let mut keep = self.search_at.saturating_sub(4);
        if let Some(g) = &self.grid {
            keep = keep.min((g.pos - (BEFORE_SYNC + CACH + 4) as f64 * self.sps).max(0.0) as usize);
        }
        if let Some(c) = self.cands.front() {
            keep = keep.min((c.pos - (BEFORE_SYNC + CACH + 4) as f64 * self.sps).max(0.0) as usize);
        }
        if keep > self.y_base + 65_536 {
            let d = keep - self.y_base;
            self.y.drain(..d);
            self.y_base = keep;
        }
    }

    /// Symbol levels -> dibits -> bits of `nsym` symbols from symbol `k0`
    /// relative to `pos`.
    /// `level`: the fit (a, b) of the symbol levels.
    fn read_bits(&self, pos: f64, k0: i32, nsym: i32, level: (f32, f32), out: &mut Vec<u8>, mut soft: Option<&mut Vec<f32>>) -> Option<()> {
        let (a, b) = level;
        for k in k0..k0 + nsym {
            let u = (self.at(pos + k as f64 * self.sps)? - b) / a;
            if let Some(v) = soft.as_mut() {
                v.push(u);
            }
            let l = if u >= 2.0 {
                3
            } else if u >= 0.0 {
                1
            } else if u >= -2.0 {
                -1
            } else {
                -3
            };
            let d = level_dibit(l);
            out.push(d >> 1);
            out.push(d & 1);
        }
        Some(())
    }

    /// Whether candidate `c` read as a data sync in sense `inverted` has a
    /// valid slot type.
    fn data_sync_valid(&self, c: &Cand, inverted: bool) -> Option<u8> {
        let a = if inverted { -c.a.abs() } else { c.a.abs() };
        if (c.a > 0.0) == inverted {
            return None; // a voice sync in this sense
        }
        let mut bits = Vec::with_capacity(264);
        self.read_bits(c.pos, -BEFORE_SYNC, 132, (a, c.b), &mut bits, None)?;
        slot_type_decode(&bits).map(|(cc, _)| cc)
    }

    fn run(&mut self) {
        let burst = BURST * self.sps;
        loop {
            let Some(mut g) = self.grid else {
                // Acquire on the next candidate that proves itself.
                let Some(c) = self.cands.pop_front() else { return };
                let need = c.pos + (BEFORE_SYNC + 26) as f64 * self.sps + 4.0;
                if need >= self.y_end() as f64 {
                    self.cands.push_front(c);
                    return;
                }
                if let Some(inv) = self.acquire_sense(&c) {
                    self.inverted = inv;
                    let n = 0;
                    self.grid = Some(Grid { pos: c.pos, n, a: c.a, b: c.b, mode: mode_of(c.pat), last_good: n });
                    // The burst parities restart: the slot numbers will be told again.
                    for s in &mut self.slots {
                        s.number = None;
                    }
                }
                continue;
            };
            let need = g.pos + (BEFORE_SYNC + 26) as f64 * self.sps + 8.0;
            if need >= self.y_end() as f64 {
                return;
            }
            // Candidates up to half a burst after this one: off the grid, a
            // proven one takes over a weak grid (a new transmission).
            let mut relock = None;
            while let Some(c) = self.cands.front().copied() {
                if c.pos > g.pos + burst / 2.0 || c.pos + (BEFORE_SYNC + 26) as f64 * self.sps + 8.0 >= self.y_end() as f64 {
                    break;
                }
                self.cands.pop_front();
                let d = c.pos - g.pos;
                let m = (d / burst).round();
                let off_grid = (d - m * burst).abs() > 1.5 * self.sps;
                if !off_grid {
                    continue;
                }
                let weak = g.n.saturating_sub(g.last_good) >= WEAK_AFTER;
                let proven_data = self.data_sync_valid(&c, self.inverted).is_some();
                if (weak && self.acquire_sense(&c) == Some(self.inverted)) || proven_data {
                    relock = Some(c);
                    break;
                }
            }
            if let Some(c) = relock {
                let t = c.pos / self.fs;
                for k in 0..2 {
                    self.end_call(k, t);
                    self.slots[k].voice_pos = None;
                    self.slots[k].emb.clear();
                    self.slots[k].number = None;
                }
                g = Grid { pos: c.pos, n: g.n + 1, a: c.a, b: c.b, mode: mode_of(c.pat), last_good: g.n + 1 };
            }
            self.decode_burst(&mut g);
            g.pos += burst;
            g.n += 1;
            // Calls without voice for a while have ended.
            for k in 0..2 {
                if self.slots[k].call.as_ref().is_some_and(|c| g.n.saturating_sub(c.last_voice) > CALL_TIMEOUT) {
                    self.end_call(k, g.pos / self.fs);
                    self.slots[k].voice_pos = None;
                }
            }
            if g.n.saturating_sub(g.last_good) > LOST_AFTER {
                for k in 0..2 {
                    self.end_call(k, g.pos / self.fs);
                    self.slots[k].voice_pos = None;
                    self.slots[k].emb.clear();
                    self.slots[k].readings.clear();
                }
                self.grid = None;
                // Old candidates (before here) are not used again.
                while self.cands.front().is_some_and(|c| c.pos < g.pos) {
                    self.cands.pop_front();
                }
            } else {
                self.grid = Some(g);
            }
        }
    }

    /// The sense in which candidate `c` proves itself: a data sync with a
    /// valid slot type, or a very clean voice sync (current sense).
    fn acquire_sense(&self, c: &Cand) -> Option<bool> {
        for inv in [self.inverted, !self.inverted] {
            if self.data_sync_valid(c, inv).is_some() {
                return Some(inv);
            }
        }
        // A voice sync in the current sense.
        let voice_here = (c.a > 0.0) == self.inverted;
        (voice_here && c.r.abs() >= R_VOICE_ACQUIRE).then_some(self.inverted)
    }

    fn emit(&mut self, time: f64, slot: Option<u8>, event: Event) {
        self.out.push(DmrEvent { time, slot, event });
    }

    fn decode_burst(&mut self, g: &mut Grid) {
        let k = (g.n & 1) as usize;
        let time = g.pos / self.fs;
        let vp = self.slots[k].voice_pos;
        let expect_emb = vp.is_some_and(|p| p < 5);
        let expect_a = vp == Some(5);
        // Sync on this burst?
        let mut sync: Option<(usize, bool)> = None; // (pattern, is data)
        if let Some(c) = self.best_fit(g.pos, 3) {
            let is_data = (c.a > 0.0) != self.inverted;
            let thr = if expect_emb {
                R_GRID_IN_VOICE
            } else if expect_a && !is_data {
                R_GRID_VOICE_A
            } else {
                R_GRID
            };
            if c.r.abs() >= thr && Self::deviation_ok(c.a, c.b) {
                sync = Some((c.pat, is_data));
                g.pos = c.pos;
                g.a = c.a;
                g.b = c.b;
                g.mode = mode_of(c.pat);
            }
        }
        let a = if self.inverted { -g.a.abs() } else { g.a.abs() };
        let mut bits = Vec::with_capacity(288);
        let mut soft = std::mem::take(&mut self.soft);
        soft.clear();
        let read = self.read_bits(g.pos, -BEFORE_SYNC - CACH, 144, (a, g.b), &mut bits, Some(&mut soft));
        // Soft symbol levels of the 98 info symbols (rate 3/4 trellis).
        let mut info_soft = [0f32; 98];
        if soft.len() == 144 {
            let burst_soft = &soft[CACH as usize..];
            info_soft[..49].copy_from_slice(&burst_soft[..49]);
            info_soft[49..].copy_from_slice(&burst_soft[83..132]);
        }
        self.soft = soft;
        if read.is_none() {
            return;
        }
        let (cach, burst) = bits.split_at(24);
        let mut good = sync.is_some();
        // Slot numbers.
        if g.mode == Mode::Bs {
            if let Some(tc) = self.cach(cach, time) {
                good = true;
                self.slots[k].number = Some(tc + 1);
                self.slots[1 - k].number = Some(2 - tc);
            }
        } else if let Some((p, _)) = sync {
            match PATTERN_KINDS[p] {
                SyncKind::Ts1Data => {
                    self.slots[k].number = Some(1);
                    self.slots[1 - k].number = Some(2);
                }
                SyncKind::Ts2Data => {
                    self.slots[k].number = Some(2);
                    self.slots[1 - k].number = Some(1);
                }
                _ => {}
            }
        }
        let slot = if g.mode == Mode::Ms { None } else { self.slots[k].number };
        match sync {
            Some((_, true)) => {
                self.slots[k].voice_pos = None;
                self.slots[k].emb.clear();
                if let Some((cc, dt)) = slot_type_decode(burst) {
                    good = true;
                    self.note_cc(cc, g.mode, time, slot);
                    self.data_burst(k, slot, time, dt, burst, &info_soft, g.n);
                }
            }
            Some((_, false)) => {
                self.slots[k].voice_pos = Some(0);
                self.slots[k].emb.clear();
                self.voice_burst(k, slot, time, burst, None, g.n);
            }
            None => {
                let emb_word = (fec::bits_value(&burst[108..116]) << 8 | fec::bits_value(&burst[148..156])) as u16;
                let emb = emb_decode(emb_word);
                if expect_emb {
                    let pos = vp.unwrap_or(0) + 1;
                    self.slots[k].voice_pos = Some(pos);
                    let emb = emb.filter(|e| e.3 <= 1);
                    if let Some((cc, ..)) = emb {
                        good = true;
                        self.note_cc(cc, g.mode, time, slot);
                    }
                    self.voice_burst(k, slot, time, burst, emb.map(|e| (e.0, e.1, e.2)), g.n);
                } else if let Some((cc, pi, lcss, 0)) = emb {
                    // A voice burst B-F met without its burst A (joined
                    // mid-superframe): accepted on an exact EMB of the
                    // carrier's colour code.
                    if self.cc_seen.is_none_or(|c| c == cc) {
                        good = true;
                        let pos = match lcss {
                            1 => 1,
                            3 => 2,
                            2 => 4,
                            _ => 5,
                        };
                        self.slots[k].voice_pos = Some(pos);
                        if lcss != 3 {
                            self.slots[k].emb.clear();
                        }
                        self.voice_burst(k, slot, time, burst, Some((cc, pi, lcss)), g.n);
                    }
                } else {
                    self.slots[k].voice_pos = None;
                }
            }
        }
        if good {
            g.last_good = g.n;
        }
    }

    /// CACH: TACT (Hamming (7,4)) and short LC assembly. Returns the TC bit
    /// (slot of this burst: 0 = slot 1).
    fn cach(&mut self, cach: &[u8], time: f64) -> Option<u8> {
        // TACT bits at CACH positions 0, 4, 8, 12, 14, 18, 22 (TS 102 361-1
        // clause 9.1.4 / figure 9.?); the other 17 carry the payload.
        const TACT_POS: [usize; 7] = [0, 4, 8, 12, 14, 18, 22];
        let mut tact = [0u8; 7];
        for (i, &p) in TACT_POS.iter().enumerate() {
            tact[i] = cach[p];
        }
        fec::H7_4.correct(&mut tact)?;
        let (tc, lcss) = (tact[1], tact[2] << 1 | tact[3]);
        let payload: Vec<u8> = (0..24).filter(|p| !TACT_POS.contains(p)).map(|p| cach[p]).collect();
        match lcss {
            1 => {
                self.cach_buf.clear();
                self.cach_buf.extend_from_slice(&payload);
            }
            3 if (17..=34).contains(&self.cach_buf.len()) => self.cach_buf.extend_from_slice(&payload),
            2 if self.cach_buf.len() == 51 => {
                self.cach_buf.extend_from_slice(&payload);
                let mut raw = [0u8; 68];
                raw.copy_from_slice(&self.cach_buf);
                if let Some(v) = fec::short_lc_decode(&raw) {
                    if self.short_lc != Some(v) {
                        self.short_lc = Some(v);
                        self.emit(time, None, Event::ShortLc(v));
                    }
                }
                self.cach_buf.clear();
            }
            _ => self.cach_buf.clear(),
        }
        Some(tc)
    }

    fn note_cc(&mut self, cc: u8, mode: Mode, time: f64, slot: Option<u8>) {
        let prev = self.cc_seen.replace(cc);
        if prev == Some(cc) {
            self.confirmed_at = Some(time);
        }
        // Twice in a row before it is announced.
        if prev == Some(cc) && self.carrier != Some((cc, mode)) {
            self.carrier = Some((cc, mode));
            self.emit(time, slot, Event::Carrier { colour_code: cc, mode });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn data_burst(&mut self, k: usize, slot: Option<u8>, time: f64, dt: u8, burst: &[u8], info_soft: &[f32; 98], n: u64) {
        let mut raw = [0u8; 196];
        raw[..98].copy_from_slice(&burst[..98]);
        raw[98..].copy_from_slice(&burst[166..264]);
        let bptc = || fec::bptc196_decode(&raw);
        match dt {
            0 => match bptc() {
                Some(d) if fec::check_ccitt(&d.data, fec::CRC_MASK_PI) => {
                    let pi = PiHeader::parse(&d.data);
                    self.emit(time, slot, Event::Pi(pi));
                    let call = self.slots[k].call.get_or_insert_with(|| Call { last_voice: n, ..Default::default() });
                    call.declared = Some(Declaration::PiHeader { algorithm: pi.algorithm, key_id: pi.key_id });
                    self.update_call(k, slot, time, false);
                }
                Some(_) => self.emit(time, slot, Event::Undecoded { field: Field::PiHeader, why: Failure::Crc }),
                None => self.emit(time, slot, Event::Undecoded { field: Field::PiHeader, why: Failure::Fec }),
            },
            1 | 2 => {
                let (mask, field, origin) = if dt == 1 {
                    (fec::RS_MASK_VOICE_HEADER, Field::VoiceHeader, LcOrigin::Header)
                } else {
                    (fec::RS_MASK_TERMINATOR, Field::Terminator, LcOrigin::Terminator)
                };
                match bptc() {
                    Some(d) => {
                        let mut w = [0u8; 12];
                        w.copy_from_slice(&d.data);
                        match fec::rs129_decode(&w, mask) {
                            Some(lc) => self.lc(k, slot, time, Lc::parse(&lc.data), &lc.data, origin, n),
                            None => {
                                self.emit(time, slot, Event::Undecoded { field, why: Failure::Crc });
                                let mut info = [0u8; 9];
                                info.copy_from_slice(&w[..9]);
                                self.note_failing_lc(k, info);
                            }
                        }
                    }
                    None => self.emit(time, slot, Event::Undecoded { field, why: Failure::Fec }),
                }
                if dt == 2 {
                    self.end_call(k, time);
                }
            }
            3 | 4 => {
                let mask = if dt == 3 { fec::CRC_MASK_CSBK } else { fec::CRC_MASK_MBC_HEADER };
                match bptc() {
                    Some(d) if fec::check_ccitt(&d.data, mask) => self.emit(time, slot, Event::Csbk(Csbk::parse(&d.data))),
                    Some(_) => self.emit(time, slot, Event::Undecoded { field: Field::Csbk, why: Failure::Crc }),
                    None => self.emit(time, slot, Event::Undecoded { field: Field::Csbk, why: Failure::Fec }),
                }
            }
            6 => match bptc() {
                Some(d) if fec::check_ccitt(&d.data, fec::CRC_MASK_DATA_HEADER) => {
                    let h = DataHeader::parse(&d.data);
                    self.emit(time, slot, Event::DataHeader(h));
                    match h.dpf {
                        // A proprietary header after the first header is one
                        // of the blocks that follow it (its content is not
                        // user data).
                        Dpf::Proprietary => {
                            if let Some(rx) = self.slots[k].data.as_mut() {
                                rx.got += 1;
                                rx.proprietary = true;
                            }
                        }
                        Dpf::Unconfirmed | Dpf::Confirmed | Dpf::ShortDefined | Dpf::ShortRaw | Dpf::Response => {
                            self.slots[k].data = (h.blocks > 0).then(|| DataRx { header: h, bytes: Vec::new(), got: 0, bad_blocks: 0, proprietary: false });
                        }
                        _ => self.slots[k].data = None,
                    }
                }
                Some(_) => self.emit(time, slot, Event::Undecoded { field: Field::DataHeader, why: Failure::Crc }),
                None => self.emit(time, slot, Event::Undecoded { field: Field::DataHeader, why: Failure::Fec }),
            },
            7 => match bptc() {
                Some(d) => self.data_block(k, slot, time, &d.data, fec::CRC9_MASK_RATE_12),
                None => self.emit(time, slot, Event::Undecoded { field: Field::DataBlock, why: Failure::Fec }),
            },
            8 => match fec::trellis34_decode_soft(info_soft) {
                Some(d) => self.data_block(k, slot, time, &d.data, fec::CRC9_MASK_RATE_34),
                None => self.emit(time, slot, Event::Undecoded { field: Field::DataBlock, why: Failure::Fec }),
            },
            10 => {
                self.slots[k].data = None;
                self.emit(time, slot, Event::Undecoded { field: Field::Rate1Data, why: Failure::Unsupported });
            }
            _ => {}
        }
    }

    fn data_block(&mut self, k: usize, slot: Option<u8>, time: f64, b: &[u8], crc9_mask: u16) {
        let Some(rx) = self.slots[k].data.as_mut() else {
            self.emit(time, slot, Event::Undecoded { field: Field::DataBlock, why: Failure::Incomplete });
            return;
        };
        let confirmed = rx.header.dpf == Dpf::Confirmed;
        if rx.header.dpf == Dpf::Response {
            // Response data (selective retry bitmap): consumed, not shown.
            rx.got += 1;
            if rx.got >= rx.header.blocks {
                self.slots[k].data = None;
            }
            return;
        }
        if confirmed {
            let serial = b[0] >> 1;
            let crc = ((b[0] & 1) as u16) << 8 | b[1] as u16;
            if fec::crc9(&b[2..], serial, crc9_mask) != crc {
                rx.bad_blocks += 1;
            }
            rx.bytes.extend_from_slice(&b[2..]);
        } else {
            rx.bytes.extend_from_slice(b);
        }
        rx.got += 1;
        if rx.got < rx.header.blocks {
            return;
        }
        let rx = self.slots[k].data.take().expect("present");
        let n = rx.bytes.len();
        if n < 4 {
            return;
        }
        if rx.proprietary {
            // A vendor-defined packet: its CRC-32 coverage is not public.
            self.emit(time, slot, Event::Undecoded { field: Field::DataPacket, why: Failure::Unsupported });
            return;
        }
        if rx.bad_blocks > 0 {
            self.emit(time, slot, Event::Undecoded { field: Field::DataPacket, why: Failure::Crc });
            return;
        }
        let rx_crc = u32::from_le_bytes([rx.bytes[n - 4], rx.bytes[n - 3], rx.bytes[n - 2], rx.bytes[n - 1]]);
        if fec::crc32_packet(&rx.bytes[..n - 4]) != rx_crc {
            self.emit(time, slot, Event::Undecoded { field: Field::DataPacket, why: Failure::Crc });
            return;
        }
        let h = rx.header;
        let mut payload = rx.bytes[..n - 4].to_vec();
        match h.dpf {
            Dpf::ShortDefined | Dpf::ShortRaw => {
                let keep_bits = (payload.len() * 8).saturating_sub(h.pad_bits as usize);
                payload.truncate(keep_bits.div_ceil(8));
            }
            _ => {
                let keep = payload.len().saturating_sub(h.pad_octets as usize);
                payload.truncate(keep);
            }
        }
        let text = match (h.dd_format, h.sap) {
            (Some(f), _) => pdu::defined_text(f, &payload),
            (None, 4) => pdu::ip_text(&payload),
            _ => None,
        };
        self.emit(time, slot, Event::Data { header: h, payload, text });
    }

    /// A checksum-valid LC from a header, terminator or embedded signalling.
    #[allow(clippy::too_many_arguments)]
    fn lc(&mut self, k: usize, slot: Option<u8>, time: f64, lc: Lc, raw: &[u8; 9], origin: LcOrigin, n: u64) {
        if lc.protect {
            // A protected LC carries nothing readable.
            self.emit(time, slot, Event::OtherLc { lc, origin });
            return;
        }
        if !lc.is_voice() {
            match lc.flco {
                4..=7 => {
                    if let Some(s) = self.slots[k].alias.push(raw) {
                        self.emit(time, slot, Event::TalkerAlias(s));
                    }
                }
                8 => {
                    if let Some(gps) = Gps::parse(raw) {
                        self.emit(time, slot, Event::Gps(gps));
                    }
                }
                _ => self.emit(time, slot, Event::OtherLc { lc, origin }),
            }
            return;
        }
        let id = (lc.flco, lc.target, lc.source);
        if origin == LcOrigin::Terminator && self.slots[k].call.is_none() {
            // Hang time after a call: the identity is reported once.
            if self.slots[k].last_lc != Some(id) {
                self.slots[k].last_lc = Some(id);
                let privacy = if lc.privacy() { Privacy::Declared(Declaration::LcPrivacy(origin)) } else { Privacy::Clear };
                self.emit(time, slot, Event::Call(CallInfo { lc: Some(lc), origin: Some(origin), privacy }));
            }
            return;
        }
        // A different identity on the slot is a new call.
        if self.slots[k].call.as_ref().and_then(|c| c.lc).is_some_and(|old| (old.flco, old.target, old.source) != id) {
            self.end_call(k, time);
        }
        let call = self.slots[k].call.get_or_insert_with(|| Call { last_voice: n, ..Default::default() });
        call.lc = Some(lc);
        call.lc_origin = Some(origin);
        if lc.privacy() {
            if call.declared.is_none() {
                call.declared = Some(Declaration::LcPrivacy(origin));
            }
        } else {
            call.clear_lc = true;
        }
        self.slots[k].last_lc = Some(id);
        self.update_call(k, slot, time, false);
    }

    /// Announces a changed call state; releases or drops held frames.
    fn update_call(&mut self, k: usize, slot: Option<u8>, time: f64, closing: bool) {
        let Some(call) = self.slots[k].call.as_mut() else { return };
        let privacy = call.privacy();
        match privacy {
            Privacy::Clear => {
                let held = std::mem::take(&mut call.pending);
                for f in held {
                    self.out.push(DmrEvent { time, slot, event: Event::Voice(f) });
                }
            }
            Privacy::Declared(_) | Privacy::EmbIndicator => {
                call.withheld += call.pending.len() as u32;
                call.pending.clear();
            }
            Privacy::Unknown => {}
        }
        let call = self.slots[k].call.as_mut().expect("present");
        let key = (call.lc.map(|l| (l.flco, l.target, l.source)), privacy);
        // "In clear" is said once voice flows (a PI header may still follow
        // a voice header); a declaration is said at once.
        let due = match privacy {
            Privacy::Declared(_) | Privacy::EmbIndicator => true,
            Privacy::Clear => call.frames > 0 || closing,
            Privacy::Unknown => call.lc.is_some() && closing,
        };
        if due && call.announced != Some(key) {
            call.announced = Some(key);
            let info = CallInfo { lc: call.lc, origin: call.lc_origin, privacy };
            self.emit(time, slot, Event::Call(info));
        }
    }

    fn voice_burst(&mut self, k: usize, slot: Option<u8>, time: f64, burst: &[u8], emb: Option<(u8, bool, u8)>, n: u64) {
        let frames = ambe::burst_frames(burst);
        let call = self.slots[k].call.get_or_insert_with(|| Call { last_voice: n, ..Default::default() });
        call.last_voice = n;
        match emb {
            Some((_, true, _)) => call.emb_pi = true,
            Some((_, false, _)) => call.emb_clear += 1,
            None => {}
        }
        for f in frames {
            call.frames += 1;
            call.corrected += f.errors();
            if f.errors() == 0 {
                call.frames_clean += 1;
            }
        }
        match call.privacy() {
            Privacy::Clear => {
                for f in frames {
                    self.out.push(DmrEvent { time, slot, event: Event::Voice(f) });
                }
            }
            Privacy::Unknown if call.pending.len() < MAX_PENDING => call.pending.extend_from_slice(&frames),
            _ => call.withheld += 3,
        }
        self.update_call(k, slot, time, false);
        // Embedded signalling (bursts B-E carry the embedded LC).
        if let Some((_, _, lcss)) = emb {
            let frag = &burst[116..148];
            let st = &mut self.slots[k];
            match lcss {
                1 => {
                    st.emb.clear();
                    st.emb.extend_from_slice(frag);
                }
                3 if st.emb.len() == 32 || st.emb.len() == 64 => st.emb.extend_from_slice(frag),
                2 if st.emb.len() == 96 => {
                    st.emb.extend_from_slice(frag);
                    let mut raw = [0u8; 128];
                    raw.copy_from_slice(&st.emb);
                    st.emb.clear();
                    match fec::embedded_lc_fec(&raw) {
                        Some((d, true)) => self.lc(k, slot, time, Lc::parse(&d.data), &d.data, LcOrigin::Embedded, n),
                        Some((d, false)) => {
                            self.emit(time, slot, Event::Undecoded { field: Field::EmbeddedLc, why: Failure::Crc });
                            self.note_failing_lc(k, d.data);
                        }
                        None => self.emit(time, slot, Event::Undecoded { field: Field::EmbeddedLc, why: Failure::Fec }),
                    }
                }
                _ => st.emb.clear(),
            }
        }
    }

    /// A voice LC whose FEC passed but whose checksum failed: counted, never
    /// trusted on its own (see [`Event::UnverifiedCall`]).
    fn note_failing_lc(&mut self, k: usize, info: [u8; 9]) {
        let lc = Lc::parse(&info);
        if lc.protect || !lc.is_voice() {
            return;
        }
        let st = &mut self.slots[k];
        if let Some(r) = st.readings.iter_mut().find(|r| r.0 == info) {
            r.1 += 1;
        } else if st.readings.len() < UNVERIFIED_KEEP {
            st.readings.push((info, 1));
        }
        if !st.recent.contains(&info) && st.recent.len() < UNVERIFIED_KEEP {
            st.recent.push(info);
        }
    }

    fn end_call(&mut self, k: usize, time: f64) {
        if self.slots[k].call.is_none() {
            self.slots[k].recent.clear();
            return;
        }
        let slot = self.slots[k].number;
        self.update_call(k, slot, time, true);
        let Some(mut call) = self.slots[k].call.take() else { return };
        let recent = std::mem::take(&mut self.slots[k].recent);
        let clean = call.frames > 0 && call.frames_clean as f64 >= UNVERIFIED_CLEAN * call.frames as f64;
        if call.lc.is_none() && clean {
            let st = &self.slots[k];
            let best = recent
                .iter()
                .filter_map(|r| st.readings.iter().find(|x| x.0 == *r))
                .filter(|x| x.1 >= UNVERIFIED_READINGS)
                .max_by_key(|x| x.1);
            if let Some(&(info, readings)) = best {
                self.emit(time, slot, Event::UnverifiedCall { lc: Lc::parse(&info), readings, privacy: call.privacy() });
            }
        }
        call.withheld += call.pending.len() as u32;
        if call.frames > 0 || call.lc.is_some() || call.declared.is_some() {
            let s = CallSummary {
                lc: call.lc,
                privacy: call.privacy(),
                frames: call.frames,
                frames_clean: call.frames_clean,
                corrected_bits: call.corrected,
                withheld: call.withheld,
            };
            self.emit(time, slot, Event::CallEnd(s));
        }
    }
}

fn mode_of(p: usize) -> Mode {
    match PATTERN_KINDS[p] {
        SyncKind::BsData => Mode::Bs,
        SyncKind::MsData => Mode::Ms,
        _ => Mode::Direct,
    }
}

/// Slot type of a data burst's 264 bits: (colour code, data type), Golay
/// (20,8) decoded to the nearest codeword within 2 bits (the code's
/// distance is 8).
pub fn slot_type_decode(burst: &[u8]) -> Option<(u8, u8)> {
    let w = (fec::bits_value(&burst[98..108]) << 10 | fec::bits_value(&burst[156..166])) as u32;
    let (mut best, mut dist) = (0u8, u32::MAX);
    for info in 0..=255u8 {
        let d = (fsk4::golay_20_8(info) ^ w).count_ones();
        if d < dist {
            best = info;
            dist = d;
        }
    }
    (dist <= 2).then_some((best >> 4, best & 15))
}

/// EMB word: (colour code, PI, LCSS, bits corrected) within 2 bits (QR
/// (16,7), distance 6).
pub fn emb_decode(w: u16) -> Option<(u8, bool, u8, u32)> {
    let (mut best, mut dist) = (0u8, u32::MAX);
    for info in 0..128u8 {
        let d = (fsk4::qr_16_7(info) ^ w).count_ones();
        if d < dist {
            best = info;
            dist = d;
        }
    }
    (dist <= 2).then_some((best >> 3, best & 4 != 0, best & 3, dist))
}
