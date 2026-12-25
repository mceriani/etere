//! APRS / AX.25 decoder: 1200 Bd AFSK (Bell 202, mark 1200 Hz, space
//! 2200 Hz) on narrow FM, NRZI, HDLC with bit stuffing, FCS CRC-16-CCITT.
//!
//! # Method
//!
//! Complex baseband (any rate 24-400 kHz; [`CHANNEL_RATE`] = 48 kHz is the
//! design point) -> channel filter +-8 kHz decimated to ~24 kHz -> FM
//! discriminator (Hz) -> band-pass 700-2900 Hz -> mark and space correlators
//! (complex, one bit long) -> several slicers in parallel, each with its own
//! DPLL bit clock, NRZI decoder and HDLC deframer:
//! * one on the difference of the tone magnitudes normalised by a per-tone
//!   peak/valley AGC (independent of the transmitter's audio tilt);
//! * five on `|mark| - g |space|` with `g` from 0.5 to 2 (fixed tilts: a
//!   pre-emphasised transmitter received without de-emphasis has its space
//!   tone ~5 dB higher).
//!
//! A frame counts only if its FCS is valid (no bit-flip "repair": with a
//! 16-bit check it would let wrong frames through). Copies of the same
//! frame from several slicers are reported once. A burst of energy in the
//! channel that gave no valid frame is reported once as not decoded, with
//! what the slicers saw (preamble flags, frame candidates and their length).
//!
//! APRS: positions are read from the plain (`!`, `=`, `/`, `@`) and
//! compressed base-91 formats and from Mic-E (latitude in the destination
//! address, longitude in the information field). Reference: APRS Protocol
//! Reference 1.0.1, chapters 8 (positions), 9 (compressed), 10 (Mic-E);
//! AX.25 2.2 clause 3 (frame, addresses), 3.8 (FCS).

use crate::data::{bandpass, crc16_x25, fcs_ok, printable, Burst, BurstBook, BurstGate, Check, DataDecoder, DataEvent, DataStats, DataSystem, Hdlc, HdlcEvent, Message, RealFir};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Design channel rate (Hz). Accepted: 24 kHz to 400 kHz.
pub const CHANNEL_RATE: f64 = 48_000.0;
pub const BAUD: f64 = 1200.0;
const MARK: f64 = 1200.0;
const SPACE: f64 = 2200.0;
/// Fixed space-tone gains of the plain slicers.
const GAINS: [f32; 5] = [0.5, 0.71, 1.0, 1.41, 2.0];
const SLICERS: usize = GAINS.len() + 1;
/// Minimum frame: two addresses + control + FCS.
const MIN_BITS: usize = 17 * 8;
const MAX_BYTES: usize = 400;

// ------------------------------------------------------------------ frame

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Address {
    pub call: String,
    pub ssid: u8,
    /// H bit of a digipeater ("has been repeated", shown as `*`).
    pub repeated: bool,
}

impl Address {
    fn parse(b: &[u8]) -> Address {
        let mut call = String::new();
        for &c in &b[..6] {
            let ch = (c >> 1) as char;
            if ch != ' ' {
                call.push(if ch.is_ascii_graphic() { ch } else { '?' });
            }
        }
        Address { call, ssid: (b[6] >> 1) & 0x0F, repeated: b[6] & 0x80 != 0 }
    }

    /// `CALL`, `CALL-7`, `CALL-7*`; a suffix that is not a number from 1 to
    /// 15 (`CALL-L1`) stays with the call sign.
    fn from_text(t: &str) -> Option<Address> {
        let (t, repeated) = t.strip_suffix('*').map_or((t, false), |t| (t, true));
        let ok = |t: &str, max: usize| (1..=max).contains(&t.len()) && t.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        let (call, tail) = t.split_once('-').map_or((t, None), |(c, s)| (c, Some(s)));
        if !ok(call, 9) || tail.is_some_and(|s| !ok(s, 2)) {
            return None;
        }
        let number = tail.map_or(Some(0), |s| s.parse::<u8>().ok().filter(|n| (1..=15).contains(n) && !s.starts_with('0')));
        Some(match number {
            Some(ssid) => Address { call: call.to_string(), ssid, repeated },
            None => Address { call: t.to_string(), ssid: 0, repeated },
        })
    }

    pub fn text(&self) -> String {
        if self.ssid == 0 {
            self.call.clone()
        } else {
            format!("{}-{}", self.call, self.ssid)
        }
    }

    /// Plausible amateur callsign / alias: upper-case letters and digits only.
    pub fn well_formed(&self) -> bool {
        !self.call.is_empty() && self.call.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    /// Degrees, north positive.
    pub lat: f64,
    /// Degrees, east positive.
    pub lon: f64,
    /// "normal", "compressed", "Mic-E".
    pub format: &'static str,
    pub symbol: (char, char),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub dest: Address,
    pub source: Address,
    pub path: Vec<Address>,
    pub control: u8,
    pub pid: Option<u8>,
    pub info: Vec<u8>,
    pub position: Option<Position>,
    /// Raw frame without FCS.
    pub raw: Vec<u8>,
}

impl Frame {
    /// Parses a frame whose FCS was already checked (bytes without FCS).
    pub fn parse(raw: &[u8]) -> Option<Frame> {
        // Address field: 7-byte groups until the extension bit is set.
        let mut n = 0;
        loop {
            if raw.len() < (n + 1) * 7 + 1 {
                return None;
            }
            n += 1;
            if raw[n * 7 - 1] & 1 != 0 || n == 10 {
                break;
            }
        }
        if n < 2 || raw[n * 7 - 1] & 1 == 0 {
            return None;
        }
        let dest = Address::parse(&raw[0..7]);
        let source = Address::parse(&raw[7..14]);
        let path = (2..n).map(|i| Address::parse(&raw[i * 7..i * 7 + 7])).collect();
        let control = raw[n * 7];
        let mut p = n * 7 + 1;
        // I frames (bit 0 = 0) and UI (0x03 / 0x13) carry a PID.
        let pid = if control & 1 == 0 || control & 0xEF == 0x03 {
            let v = raw.get(p).copied();
            p += 1;
            v
        } else {
            None
        };
        let info = raw.get(p..).unwrap_or(&[]).to_vec();
        let mut f = Frame { dest, source, path, control, pid, info, position: None, raw: raw.to_vec() };
        if f.control & 0xEF == 0x03 {
            f.position = parse_position(&f.dest, &f.info);
        }
        Some(f)
    }

    /// A packet written as text, `SRC>DST,PATH:info` (APRS over LoRa, as
    /// on the internet). `strict`: every name must look like a station's
    /// (nothing else said that this is APRS).
    pub fn from_text(b: &[u8], strict: bool) -> Option<Frame> {
        let colon = b.iter().position(|&c| c == b':')?;
        let (head, info) = (std::str::from_utf8(&b[..colon]).ok()?, &b[colon + 1..]);
        let (source, rest) = head.split_once('>')?;
        let mut names = rest.split(',');
        let source = Address::from_text(source)?;
        let dest = Address::from_text(names.next()?)?;
        let path = names.map(Address::from_text).collect::<Option<Vec<_>>>()?;
        let station = |a: &Address| (3..=9).contains(&a.call.len()) && a.call.bytes().any(|c| c.is_ascii_digit()) && a.call.bytes().any(|c| c.is_ascii_uppercase());
        if info.is_empty() || source.repeated || dest.repeated || (strict && !(station(&source) && dest.call.len() >= 4)) {
            return None;
        }
        let position = parse_position(&dest, info);
        Some(Frame { dest, source, path, control: 0x03, pid: Some(0xF0), info: info.to_vec(), position, raw: b.to_vec() })
    }

    pub fn is_ui(&self) -> bool {
        self.control & 0xEF == 0x03
    }

    /// One line for display.
    pub fn text(&self) -> String {
        self.text_with(&printable(&self.info))
    }

    /// As [`Frame::text`], with the information field shown as `info`.
    pub fn text_with(&self, info: &str) -> String {
        let mut s = format!("{} > {}", self.source.text(), self.dest.text());
        if !self.path.is_empty() {
            let p: Vec<String> = self.path.iter().map(|a| format!("{}{}", a.text(), if a.repeated { "*" } else { "" })).collect();
            s.push_str(&format!(" via {}", p.join(",")));
        }
        if !self.is_ui() {
            s.push_str(&format!(" [control 0x{:02X}]", self.control));
        }
        s.push_str(&format!(": {info}"));
        if let Some(p) = &self.position {
            s.push_str(&format!(
                " | position ({}): {:.5} {}, {:.5} {}",
                p.format,
                p.lat.abs(),
                if p.lat >= 0.0 { 'N' } else { 'S' },
                p.lon.abs(),
                if p.lon >= 0.0 { 'E' } else { 'W' }
            ));
        }
        s
    }
}

// ------------------------------------------------------------------ APRS

fn parse_position(dest: &Address, info: &[u8]) -> Option<Position> {
    let t = *info.first()?;
    match t {
        b'!' | b'=' => position_body(&info[1..]),
        b'/' | b'@' => position_body(info.get(8..)?),
        b'\'' | b'`' | 0x1C | 0x1D => mic_e(dest, info),
        // Object: 9-char name, live/killed flag, 7-char timestamp.
        b';' => position_body(info.get(18..)?),
        // Item: 3-9 char name ended by '!' (live) or '_' (killed).
        b')' => {
            let end = info.iter().skip(4).position(|&c| c == b'!' || c == b'_')? + 4;
            (end <= 10).then_some(())?;
            position_body(info.get(end + 1..)?)
        }
        // Third-party: "SRC>DST,PATH:info", depth one.
        b'}' => {
            let colon = info.iter().position(|&c| c == b':')?;
            let hdr = &info[1..colon];
            let gt = hdr.iter().position(|&c| c == b'>')?;
            let dst_end = hdr[gt + 1..].iter().position(|&c| c == b',').map(|p| p + gt + 1).unwrap_or(hdr.len());
            let inner = &info[colon + 1..];
            if inner.first() == Some(&b'}') {
                return None;
            }
            let call = String::from_utf8_lossy(&hdr[gt + 1..dst_end]).split('-').next().unwrap_or("").to_string();
            parse_position(&Address { call, ssid: 0, repeated: false }, inner)
        }
        _ => None,
    }
}

fn position_body(b: &[u8]) -> Option<Position> {
    let c = *b.first()?;
    if c.is_ascii_digit() || c == b' ' {
        uncompressed(b)
    } else {
        compressed(b)
    }
}

/// `DDMM.hhN/DDDMM.hhE$` (spaces = position ambiguity, read as 0).
fn uncompressed(b: &[u8]) -> Option<Position> {
    if b.len() < 19 {
        return None;
    }
    let num = |s: &[u8]| -> Option<f64> {
        let t: String = s.iter().map(|&c| if c == b' ' { '0' } else { c as char }).collect();
        if !t.bytes().all(|c| c.is_ascii_digit() || c == b'.') {
            return None;
        }
        t.parse().ok()
    };
    if b[4] != b'.' || b[14] != b'.' {
        return None;
    }
    let lat = num(&b[0..2])? + num(&b[2..7])? / 60.0;
    let lat = match b[7] {
        b'N' => lat,
        b'S' => -lat,
        _ => return None,
    };
    let lon = num(&b[9..12])? + num(&b[12..17])? / 60.0;
    let lon = match b[17] {
        b'E' => lon,
        b'W' => -lon,
        _ => return None,
    };
    if lat.abs() > 90.0 || lon.abs() > 180.0 {
        return None;
    }
    Some(Position { lat, lon, format: "normal", symbol: (b[8] as char, b[18] as char) })
}

/// Compressed: table, 4 chars latitude and 4 longitude in base 91, code.
fn compressed(b: &[u8]) -> Option<Position> {
    if b.len() < 13 {
        return None;
    }
    let table = b[0];
    if !(table == b'/' || table == b'\\' || table.is_ascii_uppercase() || (b'a'..=b'j').contains(&table)) {
        return None;
    }
    let b91 = |s: &[u8]| -> Option<f64> {
        let mut v = 0u32;
        for &c in s {
            if !(33..=124).contains(&c) {
                return None;
            }
            v = v * 91 + (c - 33) as u32;
        }
        Some(v as f64)
    };
    let lat = 90.0 - b91(&b[1..5])? / 380_926.0;
    let lon = -180.0 + b91(&b[5..9])? / 190_463.0;
    if lat.abs() > 90.0 || lon.abs() > 180.0 {
        return None;
    }
    Some(Position { lat, lon, format: "compressed", symbol: (table as char, b[9] as char) })
}

/// Mic-E: latitude and N/S, longitude offset and E/W in the destination;
/// longitude in info bytes 1-3.
fn mic_e(dest: &Address, info: &[u8]) -> Option<Position> {
    let d = dest.call.as_bytes();
    if d.len() != 6 || info.len() < 9 {
        return None;
    }
    let mut digits = [0u8; 6];
    for (i, &c) in d.iter().enumerate() {
        digits[i] = match c {
            b'0'..=b'9' => c - b'0',
            b'A'..=b'J' => c - b'A',
            b'P'..=b'Y' => c - b'P',
            b'K' | b'L' | b'Z' => 0,
            _ => return None,
        };
    }
    let lat = (digits[0] * 10 + digits[1]) as f64 + ((digits[2] * 10 + digits[3]) as f64 + (digits[4] * 10 + digits[5]) as f64 / 100.0) / 60.0;
    let north = (b'P'..=b'Z').contains(&d[3]);
    let lon_off = (b'P'..=b'Z').contains(&d[4]);
    let west = (b'P'..=b'Z').contains(&d[5]);
    let mut deg = info[1] as i32 - 28;
    if lon_off {
        deg += 100;
    }
    if (180..=189).contains(&deg) {
        deg -= 80;
    } else if (190..=199).contains(&deg) {
        deg -= 190;
    }
    let mut min = info[2] as i32 - 28;
    if min >= 60 {
        min -= 60;
    }
    let hun = info[3] as i32 - 28;
    if !(0..=179).contains(&deg) || !(0..=59).contains(&min) || !(0..=99).contains(&hun) || lat > 90.0 {
        return None;
    }
    let lon = deg as f64 + (min as f64 + hun as f64 / 100.0) / 60.0;
    Some(Position {
        lat: if north { lat } else { -lat },
        lon: if west { -lon } else { lon },
        format: "Mic-E",
        symbol: (info[8] as char, info[7] as char),
    })
}

// ------------------------------------------------------------------ demodulator

struct Slicer {
    phase: f32,
    prev_d: f32,
    last_bit: u8,
    hdlc: Hdlc,
}

#[derive(Default, Clone, Copy)]
struct BurstDiag {
    max_flags: u32,
    candidates: u32,
    longest: usize,
    whole: u32,
}

pub struct Ax25Decoder {
    fs_in: f64,
    fs: f64,
    chan: FirStage,
    tmp: Vec<f32>,
    prev: Complex32,
    disc_k: f32,
    bp: RealFir,
    ring: Vec<f32>,
    rpos: usize,
    hm: Vec<f32>,
    hs: Vec<f32>,
    agc: [(f32, f32); 2],
    agc_attack: f32,
    agc_decay: f32,
    step: f32,
    slicers: Vec<Slicer>,
    gate: BurstGate,
    book: BurstBook,
    diag: BurstDiag,
    n: u64,
    recent: Vec<(f64, u16, usize)>,
    stats: DataStats,
    closed: Vec<Burst>,
    pending_diag: Vec<(f64, BurstDiag)>,
}

impl Ax25Decoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs_in = sample_rate.clamp(24_000.0, 400_000.0);
        let d = (fs_in / 24_000.0).floor().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let mut chan = FirStage::new(d, 4096);
        chan.set_real_taps(&lowpass(8_000.0 / fs_in, kaiser_taps(50.0, 4_000.0 / fs_in), 50.0));
        let nbp = kaiser_taps(40.0, 500.0 / fs) | 1;
        let bp = RealFir::new(&bandpass(700.0, 2_900.0, fs, nbp, 40.0));
        let l = (fs / BAUD).round() as usize;
        let tone = |f: f64| -> Vec<f32> {
            let mut h = Vec::with_capacity(2 * l);
            for k in 0..l {
                let p = 2.0 * PI * f * k as f64 / fs;
                h.push(p.cos() as f32);
                h.push(p.sin() as f32);
            }
            h
        };
        let slicers = (0..SLICERS).map(|_| Slicer { phase: 0.0, prev_d: 0.0, last_bit: 0, hdlc: Hdlc::new(MAX_BYTES, MIN_BITS) }).collect();
        Ax25Decoder {
            fs_in,
            fs,
            chan,
            tmp: Vec::with_capacity(8192),
            prev: Complex32::new(1.0, 0.0),
            disc_k: (fs / (2.0 * PI)) as f32,
            bp,
            ring: vec![0.0; 2 * l],
            rpos: 0,
            hm: tone(MARK),
            hs: tone(SPACE),
            agc: [(0.0, 0.0); 2],
            agc_attack: 0.5,
            agc_decay: (240.0 / fs) as f32,
            step: (BAUD / fs) as f32,
            slicers,
            gate: BurstGate::new(fs, 0.01, 6.0, 0.08, 0.1),
            book: BurstBook::new(0.4, 0.3),
            diag: BurstDiag::default(),
            n: 0,
            recent: Vec::with_capacity(32),
            stats: DataStats::default(),
            closed: Vec::with_capacity(4),
            pending_diag: Vec::with_capacity(8),
        }
    }

    pub fn work_rate(&self) -> f64 {
        self.fs
    }

    fn now(&self) -> f64 {
        self.n as f64 / self.fs
    }

    #[inline]
    fn tones(&mut self, a: f32) -> (f32, f32) {
        let l = self.ring.len() / 2;
        self.ring[self.rpos] = a;
        self.ring[self.rpos + l] = a;
        self.rpos += 1;
        if self.rpos == l {
            self.rpos = 0;
        }
        let w = &self.ring[self.rpos..self.rpos + l];
        let (mut mr, mut mi, mut sr, mut si) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (k, &x) in w.iter().enumerate() {
            mr += x * self.hm[2 * k];
            mi += x * self.hm[2 * k + 1];
            sr += x * self.hs[2 * k];
            si += x * self.hs[2 * k + 1];
        }
        ((mr * mr + mi * mi).sqrt(), (sr * sr + si * si).sqrt())
    }

    #[inline]
    fn agc(&mut self, i: usize, v: f32) -> f32 {
        let (mut pk, mut va) = self.agc[i];
        if v >= pk {
            pk += (v - pk) * self.agc_attack;
        } else {
            pk += (v - pk) * self.agc_decay;
        }
        if v <= va {
            va += (v - va) * self.agc_attack;
        } else {
            va += (v - va) * self.agc_decay;
        }
        self.agc[i] = (pk, va);
        if pk - va > 1e-6 {
            (v - 0.5 * (pk + va)) / (pk - va)
        } else {
            0.0
        }
    }

    fn sample(&mut self, c: Complex32, out: &mut Vec<DataEvent>) {
        self.n += 1;
        if let Some(b) = self.gate.push(c.norm_sqr()) {
            self.closed.push(b);
        }
        let f = (c * self.prev.conj()).arg() * self.disc_k;
        self.prev = c;
        let a = self.bp.push(f);
        let (m, s) = self.tones(a);
        let mn = self.agc(0, m);
        let sn = self.agc(1, s);
        for k in 0..SLICERS {
            let d = if k == 0 { mn - sn } else { m - GAINS[k - 1] * s };
            if let Some((bits, whole)) = self.slicer_step(k, d) {
                self.candidate(k, bits, whole, out);
            }
        }
    }

    /// One sample into slicer `k`; returns a frame candidate.
    #[inline]
    fn slicer_step(&mut self, k: usize, d: f32) -> Option<(usize, bool)> {
        let sl = &mut self.slicers[k];
        if (d >= 0.0) != (sl.prev_d >= 0.0) {
            let inertia = if sl.hdlc.flag_run > 0 || sl.hdlc.in_frame() { 0.7 } else { 0.45 };
            sl.phase *= inertia;
        }
        sl.prev_d = d;
        sl.phase += self.step;
        if sl.phase < 0.5 {
            return None;
        }
        sl.phase -= 1.0;
        let raw = (d >= 0.0) as u8;
        let bit = (raw == sl.last_bit) as u8;
        sl.last_bit = raw;
        let ev = sl.hdlc.bit(bit);
        let flags = sl.hdlc.flag_run;
        if flags > self.diag.max_flags && self.gate.is_active() {
            self.diag.max_flags = flags;
        }
        match ev {
            HdlcEvent::Candidate { bits, whole } => Some((bits, whole)),
            HdlcEvent::None => None,
        }
    }

    fn candidate(&mut self, k: usize, bits: usize, whole: bool, out: &mut Vec<DataEvent>) {
        let now = self.now();
        let t0 = now - bits as f64 / BAUD;
        let frame = self.slicers[k].hdlc.frame(bits);
        if !(whole && fcs_ok(frame)) {
            if self.gate.is_active() {
                self.diag.candidates += 1;
                self.diag.longest = self.diag.longest.max(bits);
                self.diag.whole += whole as u32;
            }
            return;
        }
        let body = &frame[..frame.len() - 2];
        let fcs = crc16_x25(body);
        self.recent.retain(|r| now - r.0 < 1.0);
        if self.recent.iter().any(|r| r.1 == fcs && r.2 == body.len()) {
            return;
        }
        if self.recent.len() < 32 {
            self.recent.push((now, fcs, body.len()));
        }
        self.book.valid(t0, now);
        let time = self.gate.open_start().filter(|&s| s <= t0 && t0 - s < 2.0).unwrap_or(t0);
        match Frame::parse(body) {
            Some(fr) => {
                self.stats.valid += 1;
                let text = format!("APRS {}", fr.text());
                out.push(DataEvent { time, system: DataSystem::Aprs, check: Check::Valid { corrected: 0 }, message: Message::Ax25(fr), text });
            }
            None => {
                // FCS valid but not an AX.25 address field: not shown as content.
                self.stats.failed += 1;
                out.push(DataEvent {
                    time,
                    system: DataSystem::Aprs,
                    check: Check::Failed,
                    message: Message::Undecoded { reason: "invalid address field".into(), detail: format!("{} bytes", body.len()) },
                    text: format!("APRS: frame of {} bytes with valid FCS but addresses not AX.25: not decoded", body.len()),
                });
            }
        }
    }

    fn settle(&mut self, out: &mut Vec<DataEvent>, end: bool) {
        for b in self.closed.drain(..) {
            self.book.closed(b);
            // Diagnostics belong to the burst that just closed.
            self.pending_diag.push((b.start, self.diag));
            self.diag = BurstDiag::default();
        }
        let now = if end { f64::INFINITY } else { self.now() };
        let mut failed = Vec::new();
        self.book.expire(now, |b| failed.push(b));
        for b in failed {
            let d = self.pending_diag.iter().find(|p| p.0 == b.start).map(|p| p.1).unwrap_or_default();
            self.stats.failed += 1;
            let (reason, detail) = if d.candidates > 0 {
                (
                    "bad checksum",
                    format!("preamble: {} consecutive flags; candidate frames {} (of whole length {}), the longest {} bits", d.max_flags, d.candidates, d.whole, d.longest),
                )
            } else if d.max_flags >= 2 {
                ("no complete frame", format!("preamble: {} consecutive flags, no closed frame", d.max_flags))
            } else {
                ("no AX.25 frame", format!("{} consecutive flags at most", d.max_flags))
            };
            out.push(DataEvent {
                time: b.start,
                system: DataSystem::Aprs,
                check: Check::Failed,
                message: Message::Undecoded { reason: reason.into(), detail: detail.clone() },
                text: format!("APRS: burst of {:.2} s at +{:.0} dB not decoded ({reason}; {detail})", b.end - b.start, b.peak_db),
            });
        }
        let keep = self.now() - 5.0;
        self.pending_diag.retain(|p| p.0 >= keep || end);
    }
}

impl DataDecoder for Ax25Decoder {
    fn system(&self) -> DataSystem {
        DataSystem::Aprs
    }

    fn sample_rate(&self) -> f64 {
        self.fs_in
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<DataEvent>) {
        let mut tmp = std::mem::take(&mut self.tmp);
        for blk in x.chunks(4096) {
            tmp.clear();
            self.chan.process_complex(blk, &mut tmp);
            for p in tmp.as_chunks::<2>().0 {
                self.sample(Complex32::new(p[0], p[1]), out);
            }
        }
        self.tmp = tmp;
        self.settle(out, false);
    }

    fn finish(&mut self, out: &mut Vec<DataEvent>) {
        if let Some(b) = self.gate.finish() {
            self.closed.push(b);
        }
        self.settle(out, true);
    }

    fn stats(&self) -> DataStats {
        DataStats { bursts: self.gate.count, ..self.stats }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::data::testutil::Rng;

    fn addr(call: &str, ssid: u8, last: bool, h: bool) -> [u8; 7] {
        let mut a = [b' ' << 1; 7];
        for (i, c) in call.bytes().enumerate() {
            a[i] = c << 1;
        }
        a[6] = 0x60 | (ssid << 1) | last as u8 | if h { 0x80 } else { 0 };
        a
    }

    /// AX.25 UI frame with FCS.
    pub fn ui_frame(src: (&str, u8), dst: (&str, u8), path: &[(&str, u8, bool)], info: &[u8]) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend(addr(dst.0, dst.1, false, false));
        f.extend(addr(src.0, src.1, path.is_empty(), false));
        for (i, p) in path.iter().enumerate() {
            f.extend(addr(p.0, p.1, i + 1 == path.len(), p.2));
        }
        f.push(0x03);
        f.push(0xF0);
        f.extend_from_slice(info);
        let c = crc16_x25(&f);
        f.push(c as u8);
        f.push((c >> 8) as u8);
        f
    }

    /// HDLC bits (flags, stuffing), LSB first.
    pub fn hdlc_bits(frame: &[u8], pre: usize, post: usize, flip: Option<usize>) -> Vec<u8> {
        let mut bits = Vec::new();
        let flag = |bits: &mut Vec<u8>| {
            for k in 0..8 {
                bits.push((0x7Eu8 >> k) & 1);
            }
        };
        for _ in 0..pre {
            flag(&mut bits);
        }
        let mut ones = 0;
        for (i, &b) in frame.iter().enumerate() {
            for k in 0..8 {
                let mut v = (b >> k) & 1;
                if flip == Some(i * 8 + k) {
                    v ^= 1;
                }
                bits.push(v);
                if v == 1 {
                    ones += 1;
                    if ones == 5 {
                        bits.push(0);
                        ones = 0;
                    }
                } else {
                    ones = 0;
                }
            }
        }
        for _ in 0..post {
            flag(&mut bits);
        }
        bits
    }

    pub struct Air {
        pub fs: f64,
        pub offset_hz: f64,
        pub ppm: f64,
        /// Carrier-to-noise ratio in 12.5 kHz, dB (None = clean).
        pub cnr_db: Option<f64>,
        /// Space tone level relative to mark (dB): transmitter tilt.
        pub tilt_db: f64,
        pub seed: u64,
    }

    /// AFSK 1200 on FM (3 kHz deviation), NRZI, with gaps of noise.
    pub fn modulate(air: &Air, frames: &[Vec<u8>], gap_s: f64, flip: Option<usize>) -> Vec<Complex32> {
        let fs = air.fs;
        let mut rng = Rng(air.seed | 1);
        let sigma = air.cnr_db.map(|c| (10f64.powf(-c / 10.0) * fs / 12_500.0 / 2.0).sqrt()).unwrap_or(0.0);
        let space_amp = 10f64.powf(air.tilt_db / 20.0);
        let mut out = Vec::new();
        let (mut ph, mut tone_ph) = (0.0f64, 0.0f64);
        let gap = (gap_s * fs) as usize;
        let bit_len = fs / (BAUD * (1.0 + air.ppm * 1e-6));
        let push = |out: &mut Vec<Complex32>, rng: &mut Rng, ph: f64, on: bool| {
            let s = if on { Complex32::new(ph.cos() as f32, ph.sin() as f32) } else { Complex32::new(0.0, 0.0) };
            out.push(s + Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32));
        };
        for f in frames {
            for _ in 0..gap {
                push(&mut out, &mut rng, 0.0, false);
            }
            let bits = hdlc_bits(f, 30, 3, flip);
            let mut level = 0u8;
            let mut t = 0.0f64;
            for &b in &bits {
                if b == 0 {
                    level ^= 1;
                }
                let end = bit_len;
                let (freq, amp) = if level == 1 { (MARK, 1.0) } else { (SPACE, space_amp) };
                while t < end {
                    tone_ph += 2.0 * PI * freq / fs;
                    let a = amp * tone_ph.sin() / space_amp.max(1.0);
                    ph += 2.0 * PI * (air.offset_hz + 3_000.0 * a) / fs;
                    push(&mut out, &mut rng, ph, true);
                    t += 1.0;
                }
                t -= end;
            }
        }
        for _ in 0..gap {
            push(&mut out, &mut rng, 0.0, false);
        }
        out
    }

    pub fn run(fs: f64, x: &[Complex32]) -> (Vec<DataEvent>, DataStats) {
        let mut d = Ax25Decoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(3001) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        (ev, d.stats())
    }

    fn sample_frames(n: usize) -> Vec<Vec<u8>> {
        (0..n)
            .map(|i| {
                let info = format!("!4527.{:02}N/00911.{:02}E-Etere prova {i}", i % 100, (i * 7) % 100);
                ui_frame(("IU2ABC", 9), ("APRS", 0), &[("WIDE1", 1, false), ("WIDE2", 2, false)], info.as_bytes())
            })
            .collect()
    }

    fn valid(ev: &[DataEvent]) -> Vec<&Frame> {
        ev.iter()
            .filter_map(|e| match (&e.check, &e.message) {
                (Check::Valid { .. }, Message::Ax25(f)) => Some(f),
                _ => None,
            })
            .collect()
    }

    fn air(fs: f64) -> Air {
        Air { fs, offset_hz: 0.0, ppm: 0.0, cnr_db: None, tilt_db: 0.0, seed: 7 }
    }

    #[test]
    fn clean_round_trip() {
        let frames = sample_frames(3);
        let x = modulate(&air(CHANNEL_RATE), &frames, 0.4, None);
        let (ev, st) = run(CHANNEL_RATE, &x);
        let v = valid(&ev);
        assert_eq!(v.len(), 3, "{ev:#?}");
        assert_eq!(st.failed, 0);
        let f = v[0];
        assert_eq!(f.source.text(), "IU2ABC-9");
        assert_eq!(f.dest.text(), "APRS");
        assert_eq!(f.path.len(), 2);
        assert_eq!(f.info, b"!4527.00N/00911.00E-Etere prova 0");
        let p = f.position.as_ref().expect("position");
        assert!((p.lat - (45.0 + 27.0 / 60.0)).abs() < 1e-9 && (p.lon - (9.0 + 11.0 / 60.0)).abs() < 1e-9);
        assert!(ev[0].text.contains("45.45000 N, 9.18333 E"), "{}", ev[0].text);
    }

    #[test]
    fn other_channel_rates() {
        for fs in [25_000.0, 50_000.0, 62_500.0, 100_000.0] {
            let frames = sample_frames(2);
            let x = modulate(&air(fs), &frames, 0.3, None);
            assert_eq!(valid(&run(fs, &x).0).len(), 2, "fs {fs}");
        }
    }

    #[test]
    fn noise_offset_clock_and_tilt() {
        let frames = sample_frames(10);
        for (off, ppm, tilt) in [(0.0, 0.0, 0.0), (2_000.0, 100.0, 0.0), (-2_000.0, -100.0, 6.0), (1_000.0, 0.0, -6.0)] {
            let a = Air { offset_hz: off, ppm, cnr_db: Some(12.0), tilt_db: tilt, seed: 11, ..air(CHANNEL_RATE) };
            let x = modulate(&a, &frames, 0.3, None);
            let (ev, _) = run(CHANNEL_RATE, &x);
            let n = valid(&ev).len();
            assert!(n >= 9, "offset {off} ppm {ppm} tilt {tilt}: {n}/10");
        }
    }

    #[test]
    fn corrupted_bit_fails_and_shows_nothing() {
        let frames = sample_frames(1);
        let x = modulate(&air(CHANNEL_RATE), &frames, 0.4, Some(100));
        let (ev, st) = run(CHANNEL_RATE, &x);
        assert!(valid(&ev).is_empty(), "{ev:#?}");
        assert_eq!(st.failed, 1, "{ev:#?}");
        assert!(ev[0].text.contains("bad checksum"), "{}", ev[0].text);
        assert!(!ev[0].text.contains("IU2ABC"));
    }

    #[test]
    fn noise_alone_gives_nothing_valid() {
        let mut rng = Rng(99);
        let sigma = (CHANNEL_RATE / 12_500.0 / 2.0f64).sqrt();
        let x: Vec<Complex32> = (0..(CHANNEL_RATE as usize * 20)).map(|_| Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32)).collect();
        let (ev, _) = run(CHANNEL_RATE, &x);
        assert!(valid(&ev).is_empty());
    }

    #[test]
    fn positions() {
        let d = Address { call: "APRS".into(), ssid: 0, repeated: false };
        let p = parse_position(&d, b"=4530.50N\\00912.25E#PHG").unwrap();
        assert!((p.lat - 45.508333).abs() < 1e-5 && (p.lon - 9.204167).abs() < 1e-5);
        let p = parse_position(&d, b"@092345z4530.50S/00912.25W>").unwrap();
        assert!(p.lat < 0.0 && p.lon < 0.0);
        // APRS 1.0.1 chapter 9 example: 49 30' N, 72 45' W.
        let p = parse_position(&d, b"!/5L!!<*e7>7P[").unwrap();
        assert_eq!(p.format, "compressed");
        assert!((p.lat - 49.5).abs() < 1e-3 && (p.lon + 72.75).abs() < 1e-3, "{p:?}");
        // Mic-E: 45 27.12 N, 9 11.34 E (no offset, east): digits 4,5,2,7,1,2
        // with N in char 4 (P-Y) -> "452W12"; lon 9 -> 9+28 = '%', 11 -> 39 = '\'',
        // 34 -> 62 = '>'.
        let d = Address { call: "452W12".into(), ssid: 0, repeated: false };
        let p = parse_position(&d, b"`%'>l \x1c>/").unwrap();
        assert_eq!(p.format, "Mic-E");
        let d0 = Address { call: "APRS".into(), ssid: 0, repeated: false };
        let o = parse_position(&d0, b";IK2XDE-15*082309z4541.99N/00904.98E?WX").unwrap();
        assert!((o.lat - 45.69983).abs() < 1e-4 && (o.lon - 9.083).abs() < 1e-4);
        let o = parse_position(&d0, b")AID#2!4903.50N/07201.75WA").unwrap();
        assert!((o.lat - 49.058333).abs() < 1e-4 && (o.lon + 72.029167).abs() < 1e-4);
        let o = parse_position(&d0, b"}IW2GOB-3>APJIW4,TCPIP,IW2GOB-2*:/082307z4517.96N/00931.24E_255").unwrap();
        assert!((o.lat - 45.29933).abs() < 1e-4);
        assert!((p.lat - (45.0 + 27.12 / 60.0)).abs() < 1e-6 && (p.lon - (9.0 + 11.34 / 60.0)).abs() < 1e-6, "{p:?}");
    }
}
