//! The P25 receiver: channel filter and discriminator ([`DmrFrontEnd`]: the
//! same as DMR's, whose samples serve both when both are searched), the
//! receive filter at 4800 symbols/s ([`SymbolStream`]), then unit by unit:
//! sync, network identifier, body.
//!
//! # Method
//!
//! * Receive filter: the average over a symbol (sinc), cut where the
//!   transmitter's pulse ends (2880 Hz): beyond there is only the
//!   discriminator's noise.
//! * Search: the 24-symbol sync is fitted (`a * pattern + b`) at every
//!   sample, in the normal polarity only; a candidate needs a correlation of
//!   [`ACQUIRE_R`], a plausible deviation and offset, and a network
//!   identifier with at most [`coding::NID_MAX_ERRORS`] wrong bits.
//! * The length of a unit is known from its kind (control messages and
//!   packets: block by block), so the next sync is looked for in its place,
//!   with a lower correlation ([`TRACK_R`]) or none at all if the identifier
//!   reads the same NAC. In a transmission [`MAX_MISSES`] units may be missed
//!   in a row; elsewhere the search is free again at once.
//! * Nothing is told before the carrier is proven: by a Reed-Solomon word,
//!   a message with a valid CRC, or a second identifier with the same NAC in
//!   the place where the first unit ends.
//!
//! # The rule on encryption
//!
//! [`P25Event::Voice`], the only event meant for a vocoder, is given only
//! while this transmission has declared the algorithm "clear" in a header or
//! an encryption word that Reed-Solomon accepts, and has declared neither
//! another algorithm nor the protected option. Frames that come before any
//! declaration are held, two units at most, and given if it turns out clear;
//! otherwise they are dropped here. A transmission found off the place where
//! the last one would go on starts undeclared.

use super::*;
use crate::dmr::DmrFrontEnd;
use crate::nx::{fit, pattern, refit_levels, soft_dibit, Fit, SymbolStream};
use num_complex::Complex32;
use std::collections::VecDeque;

/// Rate after the receive filter, about (5 to 6 samples per symbol).
const WORK_HZ: f64 = 26_000.0;
/// Edges of the receive filter's roll-off, Hz.
const PULSE_END_HZ: f64 = 2_880.0;
const FILTER_END_HZ: f64 = 3_800.0;
pub const ACQUIRE_R: f32 = 0.78;
pub const TRACK_R: f32 = 0.55;
const MIN_OUTER_HZ: f64 = 1_100.0;
const MAX_OUTER_HZ: f64 = 2_700.0;
/// Slope that opens the exact fit in the search (the deviation measured at
/// rounded instants is lower).
const SEARCH_SLOPE: f32 = 0.8 * MIN_OUTER_HZ as f32 / 3.0;
const MAX_OFFSET_HZ: f32 = 3_000.0;
pub const MAX_MISSES: u32 = 2;
/// The carrier is the same one (its proof holds) for units of its NAC
/// within this long of the last.
const CARRIER_S: f64 = 1.0;
/// Frames held before the declaration: two units.
const HOLD: usize = 2 * UNIT_VOICE;
/// Symbols needed to read an identifier.
const HEAD: usize = on_air(BODY - 1) + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    /// Its end unit.
    Terminator,
    SyncLost,
    /// Another transmission, or messages, in its place.
    NewUnit,
    EndOfInput,
}

/// A voice frame as received: 72 dibits.
pub type VoiceFrame = [u8; VOICE_DIBITS];

#[derive(Clone, Debug, PartialEq)]
pub enum P25Event {
    /// A P25 carrier is proven.
    Found { time: f64, nac: u16 },
    /// A transmission begins (`header`: with its header unit, otherwise
    /// taken midway).
    Start { time: f64, talk: Talk, header: bool },
    /// Something new was declared: who, emergency, encryption.
    Talk { time: f64, talk: Talk },
    /// A voice frame of a transmission declared clear, for the vocoder;
    /// `None`: its unit was lost.
    Voice { time: f64, frame: Option<VoiceFrame> },
    End { time: f64, talk: Talk, reason: EndReason, duration: f64, frames: u32, played: u32 },
    /// A control message with a valid CRC.
    Message { time: f64, nac: u16, block: [u8; 12] },
    /// A data packet: its header block (CRC valid), and whether the CRC-32
    /// over the whole is right.
    Packet { time: f64, nac: u16, head: [u8; 12], crc_ok: bool },
    /// The carrier went away.
    Lost { time: f64 },
    /// Test output (see [`P25Decoder::raw`]).
    Raw { time: f64, raw: Raw },
}

/// The words of the units as read, for the command line.
#[derive(Clone, Debug, PartialEq)]
pub enum Raw {
    Header { nac: u16, mfid: u8, alg: u8, key: u16, group: u16 },
    LinkControl([u8; 9]),
    /// Message indicator, algorithm, key.
    Encryption([u8; 12]),
    /// A voice frame, encrypted ones included.
    Voice(VoiceFrame),
    End(Option<[u8; 9]>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct P25Stats {
    pub candidates: u32,
    /// Units with a good identifier, and places where one was missed.
    pub units: u32,
    pub missed: u32,
    /// Reed-Solomon words read / not read.
    pub rs_ok: u32,
    pub rs_bad: u32,
    /// Blocks with a right / wrong CRC-16.
    pub crc_ok: u32,
    pub crc_bad: u32,
    pub transmissions: u32,
    pub late: u32,
    pub voice: u32,
    pub played: u32,
}

/// The unit being read.
#[derive(Clone, Copy, Debug)]
struct Unit {
    pos: f64,
    a: f32,
    b: f32,
    duid: u8,
    /// Block being read (control messages, packets).
    block: usize,
    /// The block before it failed: the unit may have ended there.
    doubt: bool,
}

/// Where the next unit should be.
#[derive(Clone, Copy, Debug)]
struct Next {
    pos: f64,
    a: f32,
    b: f32,
    misses: u32,
}

/// The carrier followed.
struct Carrier {
    nac: u16,
    proven: bool,
    /// Decoder time of the end of its last unit.
    last: f64,
}

struct Call {
    talk: Talk,
    told: Talk,
    start: f64,
    last: f64,
    frames: u32,
    played: u32,
    held: VecDeque<(f64, VoiceFrame)>,
}

struct Pdu {
    head: [u8; 12],
    data: Vec<u8>,
}

pub struct P25Decoder {
    rate: f64,
    /// Made by the first [`P25Decoder::process`].
    fe: Option<DmrFrontEnd>,
    fm: Vec<f32>,
    s: SymbolStream,
    sync: Vec<f32>,
    /// Sync symbol offsets rounded to samples, and their weights in the slope.
    offs: Vec<(usize, f32)>,
    slope: Vec<f32>,
    search_at: usize,
    unit: Option<Unit>,
    next: Option<Next>,
    carrier: Option<Carrier>,
    call: Option<Call>,
    pdu: Option<Pdu>,
    /// Events of a carrier not proven yet.
    held: Vec<P25Event>,
    out: Vec<P25Event>,
    stats: P25Stats,
    last_alive: Option<f64>,
    /// Gives [`P25Event::Raw`] too.
    pub raw: bool,
    /// Received values of the dibits read (then their levels), soft bits.
    v: Vec<f32>,
    soft: Vec<f32>,
}

/// The receive filter (see the module's method) at input rate `rate`, +-4
/// symbols.
fn receive_taps(rate: f64) -> Vec<f32> {
    use std::f64::consts::PI;
    let half = (4.0 * rate / SYMBOL_RATE).ceil() as i32;
    let step = 10.0;
    let taps: Vec<f64> = (-half..=half)
        .map(|k| {
            let t = k as f64 / rate;
            let sum: f64 = (0..=(FILTER_END_HZ / step) as i32)
                .map(|i| {
                    let f = i as f64 * step;
                    let x = PI * f / SYMBOL_RATE;
                    let sinc = if i == 0 { 0.5 } else { x.sin() / x };
                    let roll = if f <= PULSE_END_HZ { 1.0 } else { 0.5 + 0.5 * (PI * (f - PULSE_END_HZ) / (FILTER_END_HZ - PULSE_END_HZ)).cos() };
                    sinc * roll * (2.0 * PI * f * t).cos()
                })
                .sum();
            sum * (0.54 + 0.46 * (PI * k as f64 / (half + 1) as f64).cos())
        })
        .collect();
    let dc: f64 = taps.iter().sum();
    taps.into_iter().map(|v| (v / dc) as f32).collect()
}

fn plausible(f: &Fit) -> bool {
    f.a > 0.0 && (MIN_OUTER_HZ..=MAX_OUTER_HZ).contains(&(3.0 * f.a as f64)) && f.b.abs() <= MAX_OFFSET_HZ
}

/// Dibit of a level.
fn dibit(u: f32) -> u8 {
    crate::fsk4::level_dibit(crate::nx::nearest_level(u))
}

/// Six-bit symbols packed into octets.
fn octets<const N: usize>(w: &[u8]) -> [u8; N] {
    let bit = |i: usize| w[i / 6] >> (5 - i % 6) & 1;
    std::array::from_fn(|k| (0..8).fold(0, |v, i| v << 1 | bit(8 * k + i)))
}

impl P25Decoder {
    /// `sample_rate`: rate of the channel samples given to [`Self::process`]
    /// or [`Self::process_frequency`] (at least ~36 kHz).
    pub fn new(sample_rate: f64) -> P25Decoder {
        let decim = ((sample_rate / WORK_HZ).round() as usize).max(1);
        let s = SymbolStream::with_taps(sample_rate, decim, SYMBOL_RATE, receive_taps(sample_rate));
        let sync = pattern(SYNC, SYNC_SYMBOLS);
        let mean = sync.iter().sum::<f32>() / SYNC_SYMBOLS as f32;
        let var: f32 = sync.iter().map(|v| (v - mean).powi(2)).sum();
        P25Decoder {
            offs: sync.iter().enumerate().map(|(k, v)| ((k as f64 * s.sps()).round() as usize, (v - mean) / var)).collect(),
            slope: Vec::new(),
            rate: sample_rate,
            fe: None,
            fm: Vec::new(),
            s,
            sync,
            search_at: 0,
            unit: None,
            next: None,
            carrier: None,
            call: None,
            pdu: None,
            held: Vec::new(),
            out: Vec::new(),
            stats: P25Stats::default(),
            last_alive: None,
            raw: false,
            v: Vec::new(),
            soft: Vec::new(),
        }
    }

    /// Channel samples, the emission centred.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<P25Event>) {
        let mut fm = std::mem::take(&mut self.fm);
        fm.clear();
        self.fe.get_or_insert_with(|| DmrFrontEnd::new(self.rate)).process(x, &mut fm);
        self.process_frequency(&fm, out);
        self.fm = fm;
    }

    /// The channel's instantaneous frequency (Hz) from a [`DmrFrontEnd`].
    pub fn process_frequency(&mut self, freq_hz: &[f32], out: &mut Vec<P25Event>) {
        self.s.push(freq_hz);
        self.run();
        out.append(&mut self.out);
        let sps = self.s.sps();
        let mut keep = self.next.map_or(f64::MAX, |n| n.pos).min(self.search_at as f64);
        if let Some(u) = self.unit {
            // Read block by block: what was read goes.
            keep = u.pos + if u.block > 0 { on_air(BODY + (u.block - 1) * coding::BLOCK_SYMBOLS) as f64 * sps } else { 0.0 };
        }
        self.s.discard_before((keep - 4.0 * sps).max(0.0) as usize);
    }

    /// End of input: the open transmission is closed.
    pub fn finish(&mut self, out: &mut Vec<P25Event>) {
        self.close(EndReason::EndOfInput);
        self.lose();
        self.unit = None;
        self.next = None;
        out.append(&mut self.out);
    }

    /// A carrier is followed: the signal must keep being fed without gaps.
    pub fn locked(&self) -> bool {
        self.carrier.is_some()
    }

    /// Time (decoder seconds) of the end of the last unit of a proven carrier.
    pub fn last_alive(&self) -> Option<f64> {
        self.last_alive
    }

    pub fn stats(&self) -> P25Stats {
        self.stats
    }

    pub fn heap_bytes(&self) -> usize {
        self.s.heap_bytes() + 4 * (self.fm.capacity() + self.slope.capacity() + self.v.capacity() + self.soft.capacity()) + 2000
    }

    fn time_of(&self, pos: f64) -> f64 {
        (pos + self.s.delay()) / self.s.rate()
    }

    /// The samples up to `n` symbols after `pos` are there.
    fn have(&self, pos: f64, n: usize) -> bool {
        self.s.end() as f64 > pos + n as f64 * self.s.sps() + 3.0
    }

    fn emit(&mut self, e: P25Event) {
        if self.carrier.as_ref().is_some_and(|c| c.proven) {
            self.out.push(e);
        } else {
            self.held.push(e);
        }
    }

    fn emit_raw(&mut self, time: f64, raw: Raw) {
        if self.raw {
            self.emit(P25Event::Raw { time, raw });
        }
    }

    // -------------------------------------------------------------- units

    fn run(&mut self) {
        let sps = self.s.sps();
        loop {
            if let Some(u) = self.unit {
                if !self.have(u.pos, self.needed(&u)) {
                    return;
                }
                self.read_unit(u);
                continue;
            }
            // Free search up to where the next unit is expected.
            let limit = self.next.map_or(usize::MAX, |n| (n.pos - 1.5 * sps).max(0.0) as usize);
            if self.search_at < limit {
                if self.search(limit) {
                    continue;
                }
                if self.search_at < limit {
                    self.expire();
                    return;
                }
            }
            let Some(n) = self.next else { return };
            if !self.have(n.pos, HEAD + 2) {
                return;
            }
            self.expected(n);
        }
    }

    /// Symbols of the unit needed for its next step.
    fn needed(&self, u: &Unit) -> usize {
        let last = match u.duid {
            DUID_HEADER => BODY + HEADER_BODY,
            DUID_LDU1 | DUID_LDU2 => BODY + VOICE_BODY,
            DUID_CONTROL | DUID_PACKET => BODY + (u.block + 1) * coding::BLOCK_SYMBOLS,
            DUID_END_LC => BODY + END_BODY,
            _ => BODY,
        };
        on_air(last - 1) + 1
    }

    /// Looks for a sync with a good identifier from `search_at` to `limit`:
    /// true if a unit was opened.
    fn search(&mut self, limit: usize) -> bool {
        let sps = self.s.sps();
        let win = sps.ceil() as usize;
        let span = ((HEAD + 4) as f64 * sps) as usize + 2 * win;
        let start = self.search_at.max(self.s.start() + 1);
        let last = self.s.end().saturating_sub(span).min(limit);
        if start >= last {
            self.search_at = start.max(self.search_at);
            return false;
        }
        self.slopes(start, last - start);
        let mut i = start;
        while i < last {
            // The deviation alone first (symbol instants rounded to samples):
            // most of the noise stops here. The exact fit only where it is
            // close.
            if self.slope[i - start] < SEARCH_SLOPE {
                i += 1;
                continue;
            }
            let r = |j: usize| fit(&self.s, j as f64, sps, &self.sync).map_or(0.0, |f| f.r);
            if r(i) < ACQUIRE_R {
                i += 1;
                continue;
            }
            let best = (i..i + win).max_by(|&a, &b| r(a).total_cmp(&r(b))).unwrap_or(i);
            self.stats.candidates += 1;
            let pos = self.refine(best);
            if let Some(f) = fit(&self.s, pos, sps, &self.sync).filter(plausible) {
                if let Some((nac, duid)) = self.identifier(pos, f.a, f.b, None) {
                    self.open(pos, f.a, f.b, nac, duid, false);
                    return true;
                }
            }
            i = best + 1;
        }
        self.search_at = i;
        false
    }

    /// The fitted slope (Hz per level) of the sync at the `n` samples from
    /// absolute sample `from`, one symbol at a time over all of them.
    fn slopes(&mut self, from: usize, n: usize) {
        let (y, base) = self.s.values();
        self.slope.clear();
        self.slope.resize(n, 0.0);
        for &(o, w) in &self.offs {
            let from = from - base + o;
            for (s, v) in self.slope.iter_mut().zip(&y[from..from + n]) {
                *s += w * v;
            }
        }
    }

    /// Fractional position of the sync around sample `i`.
    fn refine(&self, i: usize) -> f64 {
        let r = |k: usize| fit(&self.s, k as f64, self.s.sps(), &self.sync).map_or(0.0, |f| f.r as f64);
        let (rm, r0, rp) = (r(i.saturating_sub(1)), r(i), r(i + 1));
        let den = rm - 2.0 * r0 + rp;
        i as f64 + if den < 0.0 { (0.5 * (rm - rp) / den).clamp(-0.5, 0.5) } else { 0.0 }
    }

    /// The best sync within +-1.5 symbols of `pred`.
    fn find_near(&self, pred: f64) -> Option<(f64, Fit)> {
        let sps = self.s.sps();
        let lo = (pred - 1.5 * sps).floor().max(self.s.start() as f64 + 1.0) as usize;
        let hi = (pred + 1.5 * sps).ceil() as usize;
        let r = |j: usize| fit(&self.s, j as f64, sps, &self.sync).map_or(0.0, |f| f.r);
        let j = (lo..=hi).max_by(|&a, &b| r(a).total_cmp(&r(b)))?;
        if r(j) < TRACK_R {
            return None;
        }
        let pos = self.refine(j);
        let f = fit(&self.s, pos, sps, &self.sync)?;
        plausible(&f).then_some((pos, f))
    }

    /// Received value at `t`: the cubic through the four samples around it.
    fn at(&self, t: f64) -> Option<f32> {
        let (y, base) = self.s.values();
        let r = t - base as f64;
        if r < 1.0 {
            return None;
        }
        let i = r as usize;
        let &[p, a, b, n] = y.get(i - 1..i + 3)? else { return None };
        let u = (r - i as f64) as f32;
        Some(a + u * (b - p / 3.0 - a / 2.0 - n / 6.0 + u * ((p + b) / 2.0 - a + u * ((n - p) / 6.0 + (a - b) / 2.0))))
    }

    /// Reads dibits `from..to` of the unit at `pos` (status ones left out)
    /// into `v`.
    fn read(&mut self, pos: f64, from: usize, to: usize, fill: f32) {
        self.v.clear();
        for k in from..to {
            let x = self.at(pos + on_air(k) as f64 * self.s.sps()).unwrap_or(fill);
            self.v.push(x);
        }
    }

    fn identifier(&mut self, pos: f64, a: f32, b: f32, near: Option<u16>) -> Option<(u16, u8)> {
        self.read(pos, 0, BODY, b);
        let (a, b) = refit_levels(&self.v, a, b);
        let w = self.v[SYNC_SYMBOLS..].iter().fold(0u64, |w, x| w << 2 | dibit((x - b) / a) as u64);
        let (nac, duid, _) = coding::nid_decode(w, near)?;
        matches!(duid, DUID_HEADER | DUID_END | DUID_LDU1 | DUID_CONTROL | DUID_LDU2 | DUID_PACKET | DUID_END_LC).then_some((nac, duid))
    }

    /// The unit expected at `n.pos`.
    fn expected(&mut self, mut n: Next) {
        let sps = self.s.sps();
        let nac = self.carrier.as_ref().map(|c| c.nac);
        let (pos, a, b) = self.find_near(n.pos).map_or((n.pos, n.a, n.b), |(p, f)| (p, f.a, f.b));
        if let Some((nac, duid)) = self.identifier(pos, a, b, nac).filter(|i| Some(i.0) == nac) {
            self.open(pos, a, b, nac, duid, true);
            return;
        }
        // Not there: searched freely from here on (another carrier may have
        // taken its place).
        self.search_at = (n.pos - 1.5 * sps).max(0.0) as usize;
        self.next = None;
        if self.call.is_none() {
            return;
        }
        self.stats.missed += 1;
        n.misses += 1;
        if n.misses > MAX_MISSES {
            self.close(EndReason::SyncLost);
            return;
        }
        if self.call.as_ref().is_some_and(|c| c.talk.cipher == Cipher::Clear) {
            for at in VOICE_AT {
                let time = self.time_of(n.pos + on_air(BODY + at) as f64 * sps);
                self.emit(P25Event::Voice { time, frame: None });
            }
        }
        n.pos += unit_symbols(VOICE_BODY) as f64 * sps;
        self.next = Some(n);
    }

    /// A unit with a good identifier; `in_place`: where the one before it
    /// said it would be.
    fn open(&mut self, pos: f64, a: f32, b: f32, nac: u16, duid: u8, in_place: bool) {
        self.stats.units += 1;
        let t = self.time_of(pos);
        if !in_place {
            // Off its place a voice unit belongs to another transmission.
            self.close(EndReason::SyncLost);
        }
        match self.carrier.as_ref() {
            Some(c) if c.nac == nac && in_place => self.prove(t),
            Some(c) if c.nac == nac && c.proven && t - c.last <= CARRIER_S => {}
            _ => {
                self.lose();
                self.carrier = Some(Carrier { nac, proven: false, last: t });
            }
        }
        self.next = None;
        self.unit = Some(Unit { pos, a, b, duid, block: 0, doubt: false });
    }

    /// The carrier is P25.
    fn prove(&mut self, time: f64) {
        let Some(c) = self.carrier.as_mut().filter(|c| !c.proven) else { return };
        c.proven = true;
        let nac = c.nac;
        let time = self.held.first().map_or(time, |e| e.time().min(time));
        self.out.push(P25Event::Found { time, nac });
        self.out.append(&mut self.held);
    }

    /// The carrier is gone (or was none).
    fn lose(&mut self) {
        self.close(EndReason::SyncLost);
        if let Some(c) = self.carrier.take().filter(|c| c.proven) {
            self.out.push(P25Event::Lost { time: c.last });
        }
        self.held.clear();
    }

    fn expire(&mut self) {
        let now = self.time_of(self.search_at as f64);
        if self.next.is_none() && self.carrier.as_ref().is_some_and(|c| now - c.last > CARRIER_S) {
            self.lose();
        }
    }

    /// The unit ended, `body` dibits long: the next one follows it.
    fn finish_unit(&mut self, u: &Unit, body: usize) {
        let end = u.pos + unit_symbols(body) as f64 * self.s.sps();
        self.unit = None;
        self.next = Some(Next { pos: end, a: u.a, b: u.b, misses: 0 });
        self.search_at = (end - 1.5 * self.s.sps()) as usize;
        let t = self.time_of(end);
        if let Some(c) = self.carrier.as_mut() {
            c.last = t;
            if c.proven {
                self.last_alive = Some(t);
            }
        }
        if let Some(c) = self.call.as_mut() {
            c.last = t;
        }
    }

    // -------------------------------------------------------------- bodies

    /// Body dibits `from..to` as levels in `v` and soft bits in `soft`; the
    /// levels are fitted again on them.
    fn read_body(&mut self, u: &mut Unit, from: usize, to: usize) {
        self.read(u.pos, BODY + from, BODY + to, u.b);
        (u.a, u.b) = refit_levels(&self.v, u.a, u.b);
        self.soft.clear();
        for x in &mut self.v {
            *x = (*x - u.b) / u.a;
            let (s1, s2) = soft_dibit(*x);
            self.soft.extend([s1, s2]);
        }
    }

    fn rs(&mut self, w: &mut [u8], check: usize) -> bool {
        let ok = coding::rs_decode(w, check).is_some();
        self.stats.rs_ok += ok as u32;
        self.stats.rs_bad += !ok as u32;
        ok
    }

    fn read_unit(&mut self, mut u: Unit) {
        let t = self.time_of(u.pos);
        let body = match u.duid {
            DUID_HEADER => HEADER_BODY,
            DUID_LDU1 | DUID_LDU2 => VOICE_BODY,
            DUID_END => 0,
            DUID_END_LC => END_BODY,
            _ => return self.block_unit(t, u),
        };
        if body > 0 {
            self.read_body(&mut u, 0, body);
        }
        match u.duid {
            DUID_HEADER => self.header(t),
            DUID_LDU1 | DUID_LDU2 => self.voice_unit(t, u.duid),
            _ => self.end_unit(t, u.duid == DUID_END_LC),
        }
        self.finish_unit(&u, body);
    }

    fn header(&mut self, t: f64) {
        self.close(EndReason::NewUnit);
        let mut w: Vec<u8> = self.soft.as_chunks::<18>().0.iter().map(|c| coding::golay18_decode(c).0).collect();
        let nac = self.carrier.as_ref().map_or(0, |c| c.nac);
        let mut talk = Talk { nac, ..Talk::default() };
        if self.rs(&mut w, 16) {
            self.prove(t);
            let b: [u8; 15] = octets(&w);
            let (alg, key, group) = (b[10], be(&b[11..13]) as u16, be(&b[13..15]) as u16);
            self.emit_raw(t, Raw::Header { nac, mfid: b[9], alg, key, group });
            talk.group = (group != 0).then_some(group);
            talk.declare(alg, key);
        }
        self.start(t, talk, true);
    }

    fn start(&mut self, time: f64, talk: Talk, header: bool) {
        self.stats.transmissions += 1;
        self.stats.late += !header as u32;
        self.call = Some(Call { talk, told: talk, start: time, last: time, frames: 0, played: 0, held: VecDeque::new() });
        self.emit(P25Event::Start { time, talk, header });
    }

    fn voice_unit(&mut self, t: f64, duid: u8) {
        let mut w: Vec<u8> = Vec::with_capacity(24);
        for at in LINK_AT {
            w.extend(self.soft[2 * at..2 * at + 40].as_chunks::<10>().0.iter().map(|c| coding::hamming_decode(c).0));
        }
        let first = duid == DUID_LDU1;
        let ok = self.rs(&mut w, if first { 12 } else { 8 });
        if ok {
            self.prove(t);
        }
        if self.call.is_none() {
            // Taken midway: told with what this unit says.
            let mut talk = Talk { nac: self.carrier.as_ref().map_or(0, |c| c.nac), ..Talk::default() };
            if ok && first {
                talk.apply(&LinkControl::parse(&octets(&w)));
            }
            self.start(t, talk, false);
        }
        if ok && first {
            let lc: [u8; 9] = octets(&w);
            self.emit_raw(t, Raw::LinkControl(lc));
            self.learn(t, |k| k.apply(&LinkControl::parse(&lc)));
        } else if ok {
            let es: [u8; 12] = octets(&w);
            self.emit_raw(t, Raw::Encryption(es));
            self.learn(t, |k| k.declare(es[9], be(&es[10..12]) as u16));
        }
        for at in VOICE_AT {
            let frame: VoiceFrame = std::array::from_fn(|i| dibit(self.v[at + i]));
            self.voice(t + on_air(BODY + at) as f64 / SYMBOL_RATE, frame);
        }
    }

    /// Takes a declaration into the open transmission, tells what changed,
    /// and settles the frames held.
    fn learn(&mut self, time: f64, f: impl FnOnce(&mut Talk)) {
        let Some(c) = self.call.as_mut() else { return };
        f(&mut c.talk);
        let talk = c.talk;
        let held = if talk.cipher == Cipher::Undeclared { VecDeque::new() } else { std::mem::take(&mut c.held) };
        let news = c.told != talk;
        c.told = talk;
        if news {
            self.emit(P25Event::Talk { time, talk });
        }
        if talk.cipher == Cipher::Clear {
            for (t, frame) in held {
                self.play(t, frame);
            }
        }
    }

    /// The rule on encryption (see the module documentation).
    fn voice(&mut self, time: f64, frame: VoiceFrame) {
        self.stats.voice += 1;
        self.emit_raw(time, Raw::Voice(frame));
        let Some(c) = self.call.as_mut() else { return };
        c.frames += 1;
        match c.talk.cipher {
            Cipher::Clear => self.play(time, frame),
            Cipher::Undeclared => {
                if c.held.len() >= HOLD {
                    c.held.pop_front();
                }
                c.held.push_back((time, frame));
            }
            Cipher::Encrypted(_) => {}
        }
    }

    fn play(&mut self, time: f64, frame: VoiceFrame) {
        self.stats.played += 1;
        if let Some(c) = self.call.as_mut() {
            c.played += 1;
        }
        self.emit(P25Event::Voice { time, frame: Some(frame) });
    }

    fn end_unit(&mut self, t: f64, with_lc: bool) {
        let mut lc = None;
        if with_lc {
            let mut w = Vec::with_capacity(24);
            for c in self.soft.as_chunks::<24>().0 {
                let g = c.iter().fold(0u32, |g, &s| g << 1 | (s > 0.0) as u32);
                let (d, _) = crate::dmr::fec::golay24_decode(g);
                w.extend([(d >> 6) as u8, d as u8 & 63]);
            }
            if self.rs(&mut w, 12) {
                self.prove(t);
                let b: [u8; 9] = octets(&w);
                lc = Some(b);
                self.learn(t, |k| k.apply(&LinkControl::parse(&b)));
            }
        }
        if self.call.is_some() && (!with_lc || lc.is_some()) {
            self.emit_raw(t, Raw::End(lc));
        }
        self.close(EndReason::Terminator);
    }

    fn close(&mut self, reason: EndReason) {
        let Some(c) = self.call.take() else { return };
        self.emit(P25Event::End { time: c.last, talk: c.talk, reason, duration: c.last - c.start, frames: c.frames, played: c.played });
    }

    /// One block of a control or packet unit.
    fn block_unit(&mut self, t: f64, mut u: Unit) {
        const N: usize = coding::BLOCK_SYMBOLS;
        self.close(EndReason::NewUnit);
        let k = u.block;
        let nac = self.carrier.as_ref().map_or(0, |c| c.nac);
        if u.doubt {
            // The block before failed: a new unit where it would have ended?
            let end = u.pos + unit_symbols(k * N) as f64 * self.s.sps();
            if let Some((p, f)) = self.find_near(end) {
                if self.identifier(p, f.a, f.b, Some(nac)).is_some_and(|i| i.0 == nac) {
                    return self.finish_unit(&u, k * N);
                }
            }
        }
        self.read_body(&mut u, k * N, (k + 1) * N);
        let block = coding::trellis_decode(&self.v).map(|b| b.0);
        if let Some(p) = self.pdu.as_mut().filter(|_| u.duid == DUID_PACKET && k > 0) {
            // A block of the packet's data: only the CRC looks at it.
            p.data.extend(block.unwrap_or_default());
            if k < Packet::parse(&p.head).blocks as usize {
                u.block += 1;
                self.unit = Some(u);
                return;
            }
            let n = p.data.len() - 4;
            let (head, crc_ok) = (p.head, coding::crc32(&p.data[..n]) == be(&p.data[n..]));
            self.pdu = None;
            self.emit(P25Event::Packet { time: t, nac, head, crc_ok });
            return self.finish_unit(&u, (k + 1) * N);
        }
        let good = block.filter(|b| crate::dmr::fec::check_ccitt(b, 0));
        self.stats.crc_ok += good.is_some() as u32;
        self.stats.crc_bad += good.is_none() as u32;
        if good.is_some() {
            self.prove(t);
        }
        let more = match (u.duid, good) {
            (DUID_PACKET, Some(head)) => {
                let more = Packet::parse(&head).blocks > 0;
                if more {
                    self.pdu = Some(Pdu { head, data: Vec::new() });
                } else {
                    self.emit(P25Event::Packet { time: t, nac, head, crc_ok: false });
                }
                more
            }
            (DUID_PACKET, None) => false,
            (_, Some(block)) => {
                self.emit(P25Event::Message { time: t, nac, block });
                block[0] & 0x80 == 0 && k < 2
            }
            (_, None) => k < 2,
        };
        if more {
            u.block += 1;
            u.doubt = good.is_none();
            self.unit = Some(u);
        } else {
            self.finish_unit(&u, (k + 1) * N);
        }
    }
}

impl P25Event {
    pub fn time(&self) -> f64 {
        match self {
            P25Event::Found { time, .. }
            | P25Event::Start { time, .. }
            | P25Event::Talk { time, .. }
            | P25Event::Voice { time, .. }
            | P25Event::End { time, .. }
            | P25Event::Message { time, .. }
            | P25Event::Packet { time, .. }
            | P25Event::Lost { time }
            | P25Event::Raw { time, .. } => *time,
        }
    }
}
