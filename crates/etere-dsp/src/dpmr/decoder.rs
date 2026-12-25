//! The dPMR receiver on the symbol stream of the NXDN front end
//! ([`crate::nx::NxFrontEnd`], [`SymbolStream`] at 2400 symbols/s):
//! header, superframes, end frame.
//!
//! [`DpmrCore`] reads a stream it does not own, so that in the live engine
//! NXDN and dPMR share one channel filter, discriminator and matched filter;
//! [`DpmrDecoder`] is the same with its own front end (command line, tests).
//!
//! # Method
//!
//! * Search, at every sample of the matched-filtered frequency: FS1 (24
//!   symbols; a negative correlation is FS4, its negation) and FS2 (12
//!   symbols, late entry). A quick correlation at whole samples first, the
//!   exact fit ([`crate::nx::fit`]: position, level spacing, carrier
//!   offset) where it is close; a candidate needs a correlation of at least
//!   [`ACQUIRE_R1`] / [`ACQUIRE_R2`] in the polarity of table 12.1, an outer
//!   deviation between [`MIN_OUTER_HZ`] and [`MAX_OUTER_HZ`], an offset
//!   within [`MAX_OFFSET_HZ`] and an eye ([`MAX_EYE_RMS`]) of a 4FSK signal.
//! * A transmission starts with a header whose HI has a valid CRC-8 (either
//!   copy; two valid copies must agree) or, without a header (late entry),
//!   with two consecutive payload frames with valid CCH (CRC-7 after
//!   Hamming), consecutive frame numbers and a valid channel code word in
//!   the one that carries it. The frame before an FS2 frame is looked at
//!   too, so the transmission starts at the first of the pair.
//! * Then frame by frame (80 ms): the sync (FS2) or the channel code (once
//!   known) re-times the grid within +-1.5 symbols; FS3 is looked for at
//!   every frame boundary and a valid END closes the transmission. The grid
//!   is dropped after [`MAX_MISSES`] frames in a row with neither a sync nor
//!   a valid CCH, or [`MAX_BAD`] frames in a row without a valid CCH.
//! * IDs from a header are given at once; IDs assembled from the CCH of the
//!   superframes only when each 12-bit half was received twice with the
//!   same value.
//! * Voice frames go out as received with the verdict of
//!   [`super::VoiceJudge`].

use super::*;
use crate::dmr::ambe;
use crate::nx::{fit, nearest_level, pattern, refit_levels, Fit, NxFrontEnd, SymbolStream};
use num_complex::Complex32;

/// Rate of the symbol stream (10 samples per symbol).
pub const WORK_HZ: f64 = 24_000.0;
pub const ACQUIRE_R1: f32 = 0.80;
pub const ACQUIRE_R2: f32 = 0.85;
pub const TRACK_R: f32 = 0.6;
/// FS3 must correlate at least this much (and better than the expected
/// sync) before its END is read.
pub const END_R: f32 = 0.7;
/// Corrected Hamming words allowed in a header taken from one HI copy.
const HI_ONE_COPY_FIXED: u32 = 1;
/// FS3 correlation needed when only one END copy decodes.
const END_ONE_COPY_R: f32 = 0.85;
pub const MIN_OUTER_HZ: f64 = OUTER_DEVIATION_HZ / 1.6;
pub const MAX_OUTER_HZ: f64 = OUTER_DEVIATION_HZ * 1.35;
pub const MAX_OFFSET_HZ: f32 = 2_500.0;
/// Symbols farther than this from the four levels (rms, level units): not
/// a 4FSK signal of this kind, or too weak (the limit of NXDN).
pub const MAX_EYE_RMS: f32 = 0.7;
pub const MAX_MISSES: u32 = 3;
pub const MAX_BAD: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    /// A valid end frame.
    EndFrame,
    SyncLost,
    /// A new header after payload frames.
    NewHeader,
    EndOfInput,
    /// A packet-data header (FS4): its frames are not followed.
    Packet,
    /// A header with nothing after it (acknowledgement).
    Single,
}

/// What is known of a transmission (absent: not received valid).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TxInfo {
    pub ht: Option<u8>,
    pub ci: Option<u16>,
    pub called: Option<u32>,
    pub own: Option<u32>,
    pub mode: Option<u8>,
    pub format: Option<u8>,
    /// Channel code index (0..63).
    pub channel: Option<usize>,
    pub packet: bool,
}

impl TxInfo {
    pub fn group(&self) -> Option<Group> {
        self.channel.map(|c| channel_of(c).0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DpmrEvent {
    /// A transmission begins; `header`: with a header (otherwise taken in
    /// the middle).
    Start { time: f64, header: bool, info: TxInfo },
    /// IDs completed or changed from the superframes (late entry), or the
    /// channel code learned.
    Identity { time: f64, info: TxInfo },
    /// A slow-data message ended.
    Slow { time: f64, msg: SlowMessage },
    /// A voice frame (20 ms): the 72 bits as received, the AMBE decoding
    /// and whether it is to be played.
    Voice { time: f64, bits: [u8; 72], frame: ambe::AmbeFrame, play: bool },
    /// Data of a payload frame: type 1 (36 bytes, `ok` = the frame's CCH
    /// valid) or one type 2 block (5 bytes, `ok` = its CRC valid).
    Data { time: f64, mode: u8, bytes: Vec<u8>, ok: bool },
    End { time: f64, reason: EndReason, end: Option<EndInfo>, info: TxInfo, header: bool, duration: f64, frames: u32, bad: u32, voice: u32, played: u32, data: u32, slow: u32 },
}

impl DpmrEvent {
    pub fn time(&self) -> f64 {
        match self {
            DpmrEvent::Start { time, .. }
            | DpmrEvent::Identity { time, .. }
            | DpmrEvent::Slow { time, .. }
            | DpmrEvent::Voice { time, .. }
            | DpmrEvent::Data { time, .. }
            | DpmrEvent::End { time, .. } => *time,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpmrStats {
    pub candidates: u32,
    pub headers: u32,
    pub headers_bad: u32,
    pub cch_ok: u32,
    pub cch_bad: u32,
    pub ends: u32,
    pub transmissions: u32,
    pub late: u32,
    pub voice: u32,
    pub played: u32,
    pub data: u32,
    pub slow: u32,
}

#[derive(Clone, Copy, Debug)]
struct Grid {
    pos: f64,
    sps: f64,
    a: f32,
    b: f32,
    misses: u32,
    bad: u32,
    next_fn: u8,
    last_found: Option<f64>,
    /// A header with only an end frame after it.
    expect_end: bool,
    /// Position of the first frame of the current run of misses.
    miss_from: Option<f64>,
}

/// One 12-bit ID half: the value received twice the same, and the last.
#[derive(Clone, Copy, Debug, Default)]
struct Half {
    confirmed: Option<u16>,
    last: Option<u16>,
}

impl Half {
    fn add(&mut self, v: u16) {
        if self.last == Some(v) {
            self.confirmed = Some(v);
        }
        self.last = Some(v);
    }
}

struct Tx {
    start: f64,
    last: f64,
    info: TxInfo,
    header: bool,
    halves: [Half; 4],
    frames: u32,
    bad: u32,
    voice: u32,
    played: u32,
    data: u32,
    slow: u32,
    judge: VoiceJudge,
    sld: SlowData,
    payload: bool,
}

impl Tx {
    fn new(start: f64, info: TxInfo, header: bool) -> Tx {
        Tx {
            start,
            last: start,
            info,
            header,
            halves: [Half::default(); 4],
            frames: 0,
            bad: 0,
            voice: 0,
            played: 0,
            data: 0,
            slow: 0,
            judge: VoiceJudge::default(),
            sld: SlowData::new(header),
            payload: false,
        }
    }

    fn assembled(&self, k: usize) -> Option<u32> {
        Some((self.halves[2 * k].confirmed? as u32) << 12 | self.halves[2 * k + 1].confirmed? as u32)
    }
}

/// A sync pattern for the quick search: levels, offsets at whole samples,
/// sum and variance.
struct Pat {
    levels: Vec<f32>,
    offs: Vec<usize>,
    sum: f32,
    var: f32,
}

impl Pat {
    fn new(bits: u64, n: usize, sps: f64) -> Pat {
        let levels = pattern(bits, n);
        let offs = (0..n).map(|k| (k as f64 * sps).round() as usize).collect();
        let sum: f32 = levels.iter().sum();
        let var = levels.iter().map(|v| v * v).sum::<f32>() - sum * sum / n as f32;
        Pat { levels, offs, sum, var }
    }

    /// Signed normalised correlation at absolute sample `i`.
    fn quick(&self, s: &SymbolStream, i: usize) -> f32 {
        let (y, base) = s.values();
        let Some(j) = i.checked_sub(base) else { return 0.0 };
        if j + self.offs[self.offs.len() - 1] >= y.len() {
            return 0.0;
        }
        let (mut sv, mut svv, mut spv) = (0f32, 0f32, 0f32);
        for (o, p) in self.offs.iter().zip(&self.levels) {
            let v = y[j + o];
            sv += v;
            svv += v * v;
            spv += p * v;
        }
        let n = self.levels.len() as f32;
        let cov = spv - self.sum * sv / n;
        let varv = svv - sv * sv / n;
        if varv <= 0.0 {
            return 0.0;
        }
        cov / (self.var * varv).sqrt()
    }
}

fn plausible(f: &Fit) -> bool {
    let d = 3.0 * f.a as f64;
    f.a > 0.0 && (MIN_OUTER_HZ..=MAX_OUTER_HZ).contains(&d) && f.b.abs() <= MAX_OFFSET_HZ
}

/// A frame read from the stream: hard bits and the fitted levels.
struct Read {
    a: f32,
    b: f32,
    eye: f32,
}

/// The dPMR decoder on a borrowed [`SymbolStream`] (2400 symbols/s).
pub struct DpmrCore {
    sps: f64,
    fs1: Pat,
    fs4: Pat,
    fs2: Pat,
    fs3: Vec<f32>,
    search_at: usize,
    grid: Option<Grid>,
    tx: Option<Tx>,
    stats: DpmrStats,
    last_alive: Option<f64>,
    out: Vec<DpmrEvent>,
    v: Vec<f32>,
    bits: Vec<u8>,
    msgs: Vec<SlowMessage>,
}

impl DpmrCore {
    /// `sps`: samples per symbol of the stream it will read.
    pub fn new(sps: f64) -> DpmrCore {
        DpmrCore {
            sps,
            fs1: Pat::new(FS1, FS1_SYMBOLS, sps),
            fs4: Pat::new(FS4, FS1_SYMBOLS, sps),
            fs2: Pat::new(FS2, FS2_SYMBOLS, sps),
            fs3: pattern(FS3, FS2_SYMBOLS),
            search_at: 0,
            grid: None,
            tx: None,
            stats: DpmrStats::default(),
            last_alive: None,
            out: Vec::new(),
            v: Vec::with_capacity(FRAME_SYMBOLS),
            bits: Vec::with_capacity(FRAME_BITS),
            msgs: Vec::new(),
        }
    }

    /// Reads what the stream holds; events are appended to `out`.
    pub fn run(&mut self, s: &SymbolStream, out: &mut Vec<DpmrEvent>) {
        loop {
            let progressed = if self.grid.is_some() { self.track(s) } else { self.search(s) };
            if !progressed {
                break;
            }
        }
        out.append(&mut self.out);
    }

    /// The oldest stream index still needed (one frame back for the look-
    /// back of the late entry).
    pub fn keep_from(&self) -> usize {
        let m = (FRAME_SYMBOLS as f64 + 8.0) * self.sps;
        let p = match self.grid {
            Some(g) => g.miss_from.unwrap_or(g.pos).min(g.pos) - 4.0 * g.sps,
            None => self.search_at as f64 - m,
        };
        p.max(0.0) as usize
    }

    /// End of input: the open transmission is closed.
    pub fn finish(&mut self, out: &mut Vec<DpmrEvent>) {
        self.grid = None;
        self.close(EndReason::EndOfInput, None);
        out.append(&mut self.out);
    }

    /// A transmission is followed: the signal must keep being fed.
    pub fn locked(&self) -> bool {
        self.grid.is_some()
    }

    /// Decoder time (s) of the end of the last frame with a valid header,
    /// CCH or END.
    pub fn last_alive(&self) -> Option<f64> {
        self.last_alive
    }

    pub fn stats(&self) -> DpmrStats {
        self.stats
    }

    pub fn heap_bytes(&self) -> usize {
        4 * (self.v.capacity() + self.fs1.levels.len() * 4) + self.bits.capacity() + 2000
    }

    fn time_of(s: &SymbolStream, pos: f64) -> f64 {
        (pos + s.delay()) / s.rate()
    }

    fn margin(&self) -> f64 {
        4.0 * self.sps + 4.0
    }

    /// Reads `n` symbols from `pos` into hard bits (`self.bits`), levels
    /// refitted from `a`, `b`.
    fn read(&mut self, s: &SymbolStream, pos: f64, sps: f64, a: f32, b: f32, n: usize) -> Read {
        self.v.clear();
        for k in 0..n {
            self.v.push(s.at(pos + k as f64 * sps).unwrap_or(b));
        }
        let (a, b) = refit_levels(&self.v, a, b);
        self.bits.clear();
        let mut e2 = 0f32;
        for &x in &self.v {
            let u = if a != 0.0 { (x - b) / a } else { 0.0 };
            let l = nearest_level(u);
            e2 += (u - l as f32) * (u - l as f32);
            let d = crate::fsk4::level_dibit(l);
            self.bits.push(d >> 1);
            self.bits.push(d & 1);
        }
        Read { a, b, eye: (e2 / n.max(1) as f32).sqrt() }
    }

    /// Exact fit of `levels` around integer `i` (best within one symbol,
    /// parabola through the correlation).
    fn best_fit(&self, s: &SymbolStream, i: usize, levels: &[f32]) -> Option<(f64, Fit)> {
        let sps = self.sps;
        let mut best: Option<(usize, f32)> = None;
        for j in i..i + sps.ceil() as usize {
            if let Some(g) = fit(s, j as f64, sps, levels) {
                if best.is_none_or(|b| g.r > b.1) {
                    best = Some((j, g.r));
                }
            }
        }
        let (j, _) = best?;
        let pos = refine(s, j, sps, levels);
        Some((pos, fit(s, pos, sps, levels)?))
    }

    fn search(&mut self, s: &SymbolStream) -> bool {
        let sps = self.sps;
        let span1 = (156.0 * sps + 2.0 * sps.ceil() + self.margin()) as usize;
        let start = self.search_at.max(s.start() + 1);
        if s.end() < start + span1 {
            return false;
        }
        let last = s.end() - span1;
        let mut i = start;
        while i <= last {
            let r1 = self.fs1.quick(s, i);
            if r1.abs() >= ACQUIRE_R1 - 0.1 {
                let packet = r1 < 0.0;
                let levels = if packet { self.fs4.levels.clone() } else { self.fs1.levels.clone() };
                if let Some((pos, f)) = self.best_fit(s, i, &levels) {
                    if f.r >= ACQUIRE_R1 && plausible(&f) {
                        self.stats.candidates += 1;
                        if self.header(s, pos, f, packet) {
                            return true;
                        }
                    }
                }
            }
            if self.fs2.quick(s, i) >= ACQUIRE_R2 - 0.1 {
                let levels = self.fs2.levels.clone();
                if let Some((pos, f)) = self.best_fit(s, i, &levels) {
                    if f.r >= ACQUIRE_R2 && plausible(&f) {
                        self.stats.candidates += 1;
                        match self.late_entry(s, pos, f) {
                            Some(true) => return true,
                            Some(false) => {}
                            None => {
                                // The next frame is not there yet.
                                self.search_at = i;
                                return false;
                            }
                        }
                    }
                }
            }
            i += 1;
        }
        self.search_at = last + 1;
        false
    }

    /// A header candidate at FS1 / FS4 position `pos`; true if it opened a
    /// transmission (or was taken into the open one).
    fn header(&mut self, s: &SymbolStream, pos: f64, f: Fit, packet: bool) -> bool {
        let sps = self.sps;
        let rd = self.read(s, pos, sps, f.a, f.b, 156);
        if rd.eye > MAX_EYE_RMS {
            return false;
        }
        let h0 = hi_decode(&self.bits[48..168]);
        let h1 = hi_decode(&self.bits[192..312]);
        // Both copies valid must agree. One copy alone is taken only with
        // at most one corrected Hamming word: with more, a miscorrected
        // copy passes the CRC-8 once in 256 (seen at Eb/N0 8 dB).
        let hi = match (h0, h1) {
            (Some(a), Some(b)) => (a.0 == b.0).then_some(a.0),
            (Some(a), None) | (None, Some(a)) => (a.1 <= HI_ONE_COPY_FIXED).then_some(a.0),
            (None, None) => None,
        };
        let Some(hi) = hi else {
            self.stats.headers_bad += 1;
            return false;
        };
        self.stats.headers += 1;
        let channel = channel_from_air(&self.bits[168..192]).and_then(channel_index);
        let t = Self::time_of(s, pos);
        let t_end = Self::time_of(s, pos + 156.0 * sps);
        self.last_alive = Some(t_end);
        let info = TxInfo { ht: Some(hi.ht), ci: Some(hi.ci), called: Some(hi.called), own: Some(hi.own), mode: Some(hi.mode), format: Some(hi.format), channel, packet };
        // A repeated header (wake-up headers) before any payload frame
        // belongs to the open transmission.
        let same = self.tx.as_ref().is_some_and(|x| !x.payload && x.header && x.info.called == info.called && x.info.own == info.own && x.info.ht == info.ht);
        if same {
            if let Some(x) = self.tx.as_mut() {
                x.last = t_end;
                if x.info.channel.is_none() {
                    x.info.channel = channel;
                }
            }
        } else {
            if self.tx.is_some() {
                self.close(EndReason::NewHeader, None);
            }
            self.open(t, info, true);
        }
        if let Some(x) = self.tx.as_mut() {
            x.last = t_end;
        }
        let next = pos + 156.0 * sps;
        let wakeup = hi.ci >> 8 == 0b111 && hi.ci & 0xF > 0;
        if packet || hi.ht == HT_ACK || (!hi.superframes_follow() && !hi.end_follows()) {
            self.close(if packet { EndReason::Packet } else { EndReason::Single }, None);
            self.search_at = next as usize;
        } else if wakeup {
            // Another header follows: found by the search.
            self.search_at = next as usize;
        } else {
            self.grid = Some(Grid { pos: next, sps, a: rd.a, b: rd.b, misses: 0, bad: 0, next_fn: 0, last_found: None, expect_end: !hi.superframes_follow(), miss_from: None });
        }
        true
    }

    fn open(&mut self, t: f64, info: TxInfo, header: bool) {
        self.stats.transmissions += 1;
        if !header {
            self.stats.late += 1;
        }
        self.tx = Some(Tx::new(t, info, header));
        self.out.push(DpmrEvent::Start { time: t, header, info });
    }

    /// The CCH of a payload frame at `pos` (sync / channel code symbol 0):
    /// (CCH, channel code index) read with the levels `a`, `b`.
    fn frame_cch(&mut self, s: &SymbolStream, pos: f64, a: f32, b: f32) -> (Option<Cch>, Option<usize>, Read) {
        let rd = self.read(s, pos, self.sps, a, b, 48);
        let mut c = self.bits[24..96].to_vec();
        scramble(&mut c);
        let cch = cch_decode_clear(&c).map(|x| x.0);
        let ch = channel_from_air(&self.bits[0..24]).and_then(channel_index);
        (cch, ch, rd)
    }

    /// An FS2 candidate: Some(true) a late entry opened, Some(false) not
    /// one, None: wait for more samples.
    fn late_entry(&mut self, s: &SymbolStream, pos: f64, f: Fit) -> Option<bool> {
        let fsym = FRAME_SYMBOLS as f64 * self.sps;
        let (cch, _, rd) = self.frame_cch(s, pos, f.a, f.b);
        let Some(c) = cch else { return Some(false) };
        if c.fn_ % 2 == 1 || rd.eye > MAX_EYE_RMS {
            return Some(false);
        }
        // The frame before (a channel code frame, number one less). Its
        // channel code may be damaged by the switch-on of the transmitter:
        // then the one of the frame after proves the channel.
        let back = pos - fsym;
        let mut first_back = None;
        if back >= s.start() as f64 + 2.0 {
            let (cb, chb, rdb) = self.frame_cch(s, back, f.a, f.b);
            if let Some(cb) = cb {
                if cb.fn_ == (c.fn_ + 3) % 4 && rdb.eye <= MAX_EYE_RMS {
                    if let Some(ch) = chb {
                        self.start_late(s, back, rdb, cb, ch);
                        return Some(true);
                    }
                    first_back = Some((rdb, cb));
                }
            }
        }
        // The frame after.
        let ahead = pos + fsym;
        if (s.end() as f64) < ahead + 48.0 * self.sps + 2.0 * self.sps + self.margin() {
            return None;
        }
        let (ca, cha, rda) = self.frame_cch(s, ahead, f.a, f.b);
        if let (Some(ca), Some(ch)) = (ca, cha) {
            if ca.fn_ == (c.fn_ + 1) % 4 && rda.eye <= MAX_EYE_RMS {
                match first_back {
                    Some((rdb, cb)) => self.start_late(s, back, rdb, cb, ch),
                    None => self.start_late(s, pos, rd, c, ch),
                }
                return Some(true);
            }
        }
        Some(false)
    }

    fn start_late(&mut self, s: &SymbolStream, pos: f64, rd: Read, first: Cch, ch: usize) {
        let t = Self::time_of(s, pos);
        let info = TxInfo { mode: Some(first.mode), format: Some(first.format), channel: Some(ch), ..TxInfo::default() };
        if self.tx.is_some() {
            self.close(EndReason::NewHeader, None);
        }
        self.open(t, info, false);
        self.grid = Some(Grid { pos, sps: self.sps, a: rd.a, b: rd.b, misses: 0, bad: 0, next_fn: first.fn_, last_found: None, expect_end: false, miss_from: None });
    }

    /// Best fit of `levels` within +-1.5 symbols of `pred`.
    fn find_near(&self, s: &SymbolStream, pred: f64, sps: f64, levels: &[f32], min_r: f32) -> Option<(f64, Fit)> {
        let lo = (pred - 1.5 * sps).floor().max(s.start() as f64 + 1.0) as usize;
        let hi = (pred + 1.5 * sps).ceil() as usize;
        let mut best: Option<(usize, f32)> = None;
        for j in lo..=hi {
            let Some(g) = fit(s, j as f64, sps, levels) else { continue };
            if best.is_none_or(|b| g.r > b.1) {
                best = Some((j, g.r));
            }
        }
        let (j, r) = best?;
        if r < min_r {
            return None;
        }
        let pos = refine(s, j, sps, levels);
        let f = fit(s, pos, sps, levels)?;
        plausible(&f).then_some((pos, f))
    }

    /// One frame on the grid; true if consumed.
    fn track(&mut self, s: &SymbolStream) -> bool {
        let mut g = self.grid.expect("tracking");
        let fsym = FRAME_SYMBOLS as f64 * g.sps;
        if (s.end() as f64) < g.pos + fsym + 2.0 * g.sps + self.margin() {
            return false;
        }
        // The expected sync: FS2 in frames 1 and 3, the channel code (when
        // known) in frames 2 and 4.
        let expected: Option<Vec<f32>> = if g.next_fn.is_multiple_of(2) {
            Some(self.fs2.levels.clone())
        } else {
            self.tx.as_ref().and_then(|x| x.info.channel).map(|c| pattern(channel_air(CHANNEL_CODES[c]), 12))
        };
        let near = expected.as_ref().and_then(|l| self.find_near(s, g.pos, g.sps, l, TRACK_R));
        // The end frame, at any frame boundary: FS3 must fit better than
        // the expected sync, at the level spacing of the transmission, and
        // with one copy only it must fit well (random payload bits pass the
        // CRC-7 and Hamming check of one copy about once in 200 tries).
        let fs3 = self.fs3.clone();
        let r_sync = near.map_or(-1.0, |(_, f)| f.r);
        if let Some((p3, f3)) = self.find_near(s, g.pos, g.sps, &fs3, END_R).filter(|(_, f)| f.r > r_sync && f.a > 0.6 * g.a && f.a < 1.6 * g.a) {
            let rd = self.read(s, p3, g.sps, f3.a, f3.b, 48);
            let copies = end_copies_valid(&self.bits[24..96]);
            let decoded = end_decode(&self.bits[24..96]).filter(|_| copies == 2 || f3.r >= END_ONE_COPY_R);
            if let Some((e, _)) = decoded {
                self.stats.ends += 1;
                let t_end = Self::time_of(s, p3 + 48.0 * g.sps);
                let _ = rd;
                self.last_alive = Some(t_end);
                if let Some(x) = self.tx.as_mut() {
                    x.last = t_end;
                }
                self.grid = None;
                self.search_at = (p3 + 48.0 * g.sps) as usize;
                self.close(EndReason::EndFrame, Some(e));
                return true;
            }
        }
        if g.expect_end {
            // Only an end frame was announced: one frame's wait.
            self.grid = None;
            self.search_at = g.pos as usize;
            self.close(EndReason::SyncLost, None);
            return true;
        }
        let (pos, a, b, found) = match near {
            Some((p, f)) => (p, f.a, f.b, true),
            None => (g.pos, g.a, g.b, false),
        };
        let mut sps = g.sps;
        if found {
            if let Some(prev) = g.last_found {
                let n = ((pos - prev) / fsym).round().max(1.0);
                let meas = (pos - prev) / (n * FRAME_SYMBOLS as f64);
                sps = (0.8 * sps + 0.2 * meas).clamp(self.sps * 0.995, self.sps * 1.005);
            }
        }
        let rd = self.read(s, pos, sps, a, b, FRAME_SYMBOLS);
        let mut c = self.bits[24..96].to_vec();
        scramble(&mut c);
        let cch = cch_decode_clear(&c).map(|x| x.0);
        let ch = if g.next_fn % 2 == 1 { channel_from_air(&self.bits[0..24]).and_then(channel_index) } else { None };
        let t = Self::time_of(s, pos);
        g.sps = sps;
        g.last_found = found.then_some(pos);
        if cch.is_some() {
            g.a = rd.a;
            g.b = rd.b;
        }
        self.payload_frame(s, t, cch, ch, found);
        if found || cch.is_some() {
            g.misses = 0;
            g.miss_from = None;
        } else {
            g.misses += 1;
            g.miss_from.get_or_insert(pos);
        }
        if cch.is_some() {
            g.bad = 0;
        } else {
            g.bad += 1;
        }
        g.next_fn = match cch {
            Some(c) => (c.fn_ + 1) % 4,
            None => (g.next_fn + 1) % 4,
        };
        if g.misses >= MAX_MISSES || g.bad >= MAX_BAD {
            self.grid = None;
            self.search_at = g.miss_from.unwrap_or(pos).max(0.0) as usize;
            self.close(EndReason::SyncLost, None);
        } else {
            g.pos = pos + FRAME_SYMBOLS as f64 * sps;
            self.grid = Some(g);
        }
        true
    }

    /// The payload frame just read (`self.bits`, 384 bits) at time `t`.
    fn payload_frame(&mut self, s: &SymbolStream, t: f64, cch: Option<Cch>, ch: Option<usize>, found: bool) {
        let _ = s;
        let frame_s = FRAME_BITS as f64 / BIT_RATE;
        match cch {
            Some(_) => self.stats.cch_ok += 1,
            None => self.stats.cch_bad += 1,
        }
        let Some(x) = self.tx.as_mut() else { return };
        x.frames += 1;
        x.payload = true;
        if cch.is_none() {
            x.bad += 1;
        }
        if !(found || cch.is_some()) {
            return;
        }
        // The transmission lasts until its last frame with a valid CCH (a
        // sync found in the noise after a lost end frame does not count).
        if cch.is_some() {
            x.last = t + frame_s;
            self.last_alive = Some(t + frame_s);
        }
        let mut changed = false;
        if let Some(c) = cch {
            if x.info.mode.is_none() || !x.header {
                x.info.mode = Some(c.mode);
                x.info.format = Some(c.format);
            }
            x.halves[c.fn_ as usize].add(c.id);
            if !x.header {
                for k in 0..2 {
                    let v = x.assembled(k);
                    let cur = if k == 0 { &mut x.info.called } else { &mut x.info.own };
                    if v.is_some() && *cur != v {
                        *cur = v;
                        changed = true;
                    }
                }
            }
        }
        if let Some(chi) = ch {
            if x.info.channel.is_none() {
                x.info.channel = Some(chi);
                changed = true;
            }
        }
        if changed {
            self.out.push(DpmrEvent::Identity { time: t, info: x.info });
        }
        let mode = cch.map(|c| c.mode).or(x.info.mode).unwrap_or(M_VOICE);
        let appended_data = mode == M_VOICE_APPENDED && cch.is_some_and(|c| c.sld_data().0 == 3);
        if mode_has_voice(mode) && !appended_data {
            if mode == M_VOICE_SLD {
                self.msgs.clear();
                x.sld.frame(cch.map(|c| c.sld_bytes()), &mut self.msgs);
                for m in self.msgs.drain(..) {
                    x.slow += 1;
                    self.stats.slow += 1;
                    self.out.push(DpmrEvent::Slow { time: t, msg: m });
                }
            }
            for k in 0..4 {
                let mut bits = [0u8; 72];
                bits.copy_from_slice(&self.bits[96 + 72 * k..168 + 72 * k]);
                let frame = ambe::decode_frame(&bits);
                let play = x.judge.frame(&frame);
                x.voice += 1;
                x.played += play as u32;
                self.stats.voice += 1;
                self.stats.played += play as u32;
                self.out.push(DpmrEvent::Voice { time: t + (48.0 + 36.0 * k as f64) / SYMBOL_RATE, bits, frame, play });
            }
        } else if matches!(mode, M_DATA1 | M_DATA2 | M_VOICE_APPENDED) {
            let tch = data_tch(&self.bits[24..FRAME_BITS]);
            if mode == M_DATA1 {
                let bytes: Vec<u8> = tch.chunks(8).map(|b| conv::value(b) as u8).collect();
                x.data += 1;
                self.stats.data += 1;
                self.out.push(DpmrEvent::Data { time: t, mode, bytes, ok: cch.is_some() });
            } else {
                for blk in data2_decode(&tch) {
                    x.data += 1;
                    self.stats.data += 1;
                    let (bytes, ok) = match blk {
                        Some(v) => (v.to_vec(), true),
                        None => (Vec::new(), false),
                    };
                    self.out.push(DpmrEvent::Data { time: t, mode: M_DATA2, bytes, ok });
                }
            }
        } else {
            // Type 3 or reserved: counted.
            x.data += 1;
            self.stats.data += 1;
        }
    }

    fn close(&mut self, reason: EndReason, end: Option<EndInfo>) {
        let Some(x) = self.tx.take() else { return };
        self.out.push(DpmrEvent::End {
            time: x.last,
            reason,
            end,
            info: x.info,
            header: x.header,
            duration: x.last - x.start,
            frames: x.frames,
            bad: x.bad,
            voice: x.voice,
            played: x.played,
            data: x.data,
            slow: x.slow,
        });
    }
}

/// Fractional position of `levels` around integer `i`.
fn refine(s: &SymbolStream, i: usize, sps: f64, levels: &[f32]) -> f64 {
    let r = |k: usize| fit(s, k as f64, sps, levels).map(|f| f.r as f64).unwrap_or(0.0);
    let (rm, r0, rp) = (r(i.saturating_sub(1)), r(i), r(i + 1));
    let den = rm - 2.0 * r0 + rp;
    let mut pos = i as f64;
    if i > 0 && den < 0.0 {
        pos += (0.5 * (rm - rp) / den).clamp(-0.5, 0.5);
    }
    pos
}

/// The decoder with its own front end: complex channel in, events out.
pub struct DpmrDecoder {
    fe: NxFrontEnd,
    fm: Vec<f32>,
    s: SymbolStream,
    core: DpmrCore,
}

impl DpmrDecoder {
    /// `sample_rate`: rate of the complex channel (the emission centred,
    /// at least ~24 kHz).
    pub fn new(sample_rate: f64) -> DpmrDecoder {
        let decim = ((sample_rate / WORK_HZ).round() as usize).max(1);
        let fe = NxFrontEnd::decimating(sample_rate, decim);
        let s = SymbolStream::new(fe.rate());
        let core = DpmrCore::new(s.sps());
        DpmrDecoder { fe, fm: Vec::new(), s, core }
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<DpmrEvent>) {
        self.fm.clear();
        self.fe.process(x, &mut self.fm, None);
        self.s.push(&self.fm);
        self.core.run(&self.s, out);
        self.s.discard_before(self.core.keep_from());
    }

    pub fn finish(&mut self, out: &mut Vec<DpmrEvent>) {
        self.core.finish(out);
    }

    pub fn locked(&self) -> bool {
        self.core.locked()
    }

    pub fn last_alive(&self) -> Option<f64> {
        self.core.last_alive()
    }

    pub fn stats(&self) -> DpmrStats {
        self.core.stats()
    }

    pub fn time(&self) -> f64 {
        self.s.end() as f64 / self.s.rate()
    }

    pub fn heap_bytes(&self) -> usize {
        self.s.heap_bytes() + 4 * self.fm.capacity() + self.core.heap_bytes()
    }
}
