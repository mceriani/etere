//! VDL Mode 2 decoder: D8PSK at 10 500 symbols/s, training sequence,
//! header with transmission length, bit scrambling, interleaved RS(255,249)
//! blocks, AVLC frames (HDLC bit stuffing, FCS).
//!
//! # Method
//!
//! Complex baseband (any rate 50-400 kHz; [`CHANNEL_RATE`] = 105 kHz is the
//! design point) -> channel filter +-10.5 kHz decimated to ~52-100 kHz ->
//! energy gate: each burst is buffered (with 3 ms before the gate opened)
//! and processed as a block:
//! * symbol timing from the symbol-rate line of `|x|^2` (Oerder-Meyr), per
//!   segment of 256 symbols (follows a clock error of 100 ppm);
//! * differential detection `d_k = s_k conj(s_(k-1))`; the carrier offset
//!   modulo pi/4 from the 8th power of `d_k`, refined by a decision-directed
//!   loop; the remaining multiple of pi/4 and the burst start come from the
//!   unique word (at most 3 of 16 symbols wrong);
//! * phase steps to bits, descrambling, header, de-interleaving, RS decoding
//!   with the untransmitted parity octets as erasures, HDLC deframing, FCS.
//!
//! # Constants and their sources
//!
//! From ETSI EN 301 841-1 V1.4.1 clause 5.3-5.4: D8PSK, raised cosine
//! alpha 0.6, 3 bits per symbol "least significant bit first", ramp-up of 5
//! symbols "000", 16-symbol unique word, reserved symbol, 17-bit
//! transmission length, 5-bit header FEC. The rest is from memory of ICAO
//! Annex 10 Vol. III and **confirmed or derived on the recordings of
//! 2026-12-09** (`vdl2_136.85_2M.iq`), see the report:
//! * Gray mapping step (multiple of pi/4) <- tribit: 000 0, 001 1, 011 2,
//!   010 3, 110 4, 111 5, 101 6, 100 7; first bit in time = the leftmost.
//!   Confirmed: with it the unique word read on the air is exactly
//!   000 010 011 110 000 001 101 110 001 100 011 111 101 111 100 010.
//! * Scrambler: 15-bit LFSR, seed 1101 0010 1011 001, output = feedback
//!   = s14 xor s0 of the right-shifting register (x^15 + x + 1), started
//!   at the reserved symbol. Confirmed: reserved bits read 000 and the data
//!   start with the AVLC flag.
//! * RS over GF(256) with field polynomial 0x187, codeword
//!   `c(x) = sum d_i x^(6+i) + sum f_j x^j` (data octet i, parity octet j in
//!   order of transmission), roots alpha^130..alpha^135. Derived: syndromes
//!   are zero on the recorded bursts only with these values.
//! * Last block: <= 2 octets no parity, 3-30 two, 31-67 four, 68-249 six
//!   parity octets (the first ones of the six); confirmed for four.
//! * Octets are sent least significant bit first; interleaving: octet i of
//!   every block, then octet i+1 (parity octets after all data octets).
//! * Header parity: see [`HEADER_COLS`] (partly derived).

use crate::data::{fcs_ok, hex, BurstBook, BurstGate, Check, DataDecoder, DataEvent, DataStats, DataSystem, Hdlc, HdlcEvent, Message};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use std::f32::consts::PI;

/// Design channel rate (Hz). Accepted: 50 kHz to 400 kHz.
pub const CHANNEL_RATE: f64 = 105_000.0;
pub const SYMBOL_RATE: f64 = 10_500.0;
/// Unique word as phase steps (multiples of pi/4).
pub const UNIQUE_WORD: [u8; 16] = [0, 3, 2, 4, 0, 1, 6, 4, 1, 7, 2, 5, 6, 5, 7, 3];
/// Phase step -> tribit (first bit in time = bit 2).
const STEP_BITS: [u8; 8] = [0b000, 0b001, 0b011, 0b010, 0b110, 0b111, 0b101, 0b100];
const SCRAMBLER_SEED: u16 = 0b110_1001_0101_1001;
/// Header (25,20) code: syndrome (bit r = parity check r) produced by each
/// of the 25 header bits in order of transmission (bits 0-2 reserved, 3-19
/// length LSB first, 20-24 parity). Parity bit 20+r checks row r. The
/// columns of length bits 0-10 (header bits 3-13) were **derived from the
/// recordings** (12 distinct headers of transmissions whose RS and FCS were
/// valid, linear system of rank 11, consistent); those of the reserved bits
/// and of length bits 11-16 (lengths >= 2048 bits) could not be derived
/// (0 here, see [`HEADER_KNOWN`]).
pub const HEADER_COLS: [u8; 25] = [0, 0, 0, 10, 26, 6, 14, 30, 17, 25, 21, 13, 3, 19, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16];
/// Header bits whose column is known.
pub const HEADER_KNOWN: u32 = 0x1F0_3FF8;
const MAX_UW_ERRORS: usize = 3;
/// Low-pass applied to a burst once re-centred (signal: +-8.4 kHz).
const RX_CUTOFF_HZ: f64 = 7_000.0;
const MAX_BURST_S: f64 = 1.0;
const MAX_FRAME_BYTES: usize = 4096;

// ------------------------------------------------------------------ GF(256) / RS

struct Gf {
    exp: [u8; 512],
    log: [u8; 256],
}

const fn gf_tables() -> Gf {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    let mut x: u16 = 1;
    let mut i = 0;
    while i < 255 {
        exp[i] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if x & 0x100 != 0 {
            x ^= 0x187;
        }
        i += 1;
    }
    while i < 512 {
        exp[i] = exp[i - 255];
        i += 1;
    }
    Gf { exp, log }
}

static GF: Gf = gf_tables();
const FCR: usize = 130;
const NROOTS: usize = 6;

#[inline]
fn gmul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        GF.exp[GF.log[a as usize] as usize + GF.log[b as usize] as usize]
    }
}

#[inline]
fn ginv(a: u8) -> u8 {
    GF.exp[255 - GF.log[a as usize] as usize]
}

/// alpha^e for any e >= 0.
#[inline]
fn apow(e: usize) -> u8 {
    GF.exp[e % 255]
}

/// Value of the codeword at alpha^e: coefficient `cw[k]` of degree k.
fn eval(cw: &[u8], e: usize) -> u8 {
    let x = apow(e);
    let mut s = 0u8;
    for &c in cw.iter().rev() {
        s = gmul(s, x) ^ c;
    }
    s
}

/// Parity octets (degree 0..5) of the data octets (degree 6..): encoder,
/// used by the tests and to document the code.
pub fn rs_parity(data: &[u8]) -> [u8; NROOTS] {
    // g(x) = prod (x + alpha^(FCR+k)), coefficients by degree.
    let mut g = [0u8; NROOTS + 1];
    g[0] = 1;
    for k in 0..NROOTS {
        let r = apow(FCR + k);
        for i in (1..=k + 1).rev() {
            g[i] = g[i - 1] ^ gmul(g[i], r);
        }
        g[0] = gmul(g[0], r);
    }
    let mut rem = vec![0u8; NROOTS + data.len()];
    rem[NROOTS..].copy_from_slice(data);
    for i in (NROOTS..rem.len()).rev() {
        let c = rem[i];
        if c != 0 {
            for j in 0..=NROOTS {
                rem[i - NROOTS + j] ^= gmul(c, g[j]);
            }
        }
    }
    let mut p = [0u8; NROOTS];
    p.copy_from_slice(&rem[..NROOTS]);
    p
}

/// Errors-and-erasures decoding in place of a codeword stored by degree
/// (`cw.len()` <= 255). Returns the number of corrected symbols (erasures
/// filled included), or None if not decodable.
pub fn rs_decode(cw: &mut [u8], erasures: &[usize]) -> Option<u32> {
    let n = cw.len();
    if n > 255 || erasures.len() > NROOTS {
        return None;
    }
    let mut s = [0u8; NROOTS];
    let mut any = false;
    for (k, v) in s.iter_mut().enumerate() {
        *v = eval(cw, FCR + k);
        any |= *v != 0;
    }
    if !any {
        return Some(0);
    }
    // Erasure locator.
    let mut lambda = [0u8; NROOTS + 1];
    lambda[0] = 1;
    for &p in erasures {
        let x = apow(p);
        for i in (1..=NROOTS).rev() {
            lambda[i] ^= gmul(lambda[i - 1], x);
        }
    }
    let mut b = lambda;
    let mut l = erasures.len();
    let mut m = 1usize;
    let mut bb = 1u8;
    for r in erasures.len()..NROOTS {
        let mut delta = 0u8;
        for i in 0..=r.min(NROOTS) {
            delta ^= gmul(lambda[i], s[r - i]);
        }
        if delta == 0 {
            m += 1;
            continue;
        }
        let coef = gmul(delta, ginv(bb));
        let t = lambda;
        for i in m..=NROOTS {
            lambda[i] ^= gmul(coef, b[i - m]);
        }
        if 2 * l <= r + erasures.len() {
            l = r + 1 + erasures.len() - l;
            b = t;
            bb = delta;
            m = 1;
        } else {
            m += 1;
        }
    }
    let deg = (0..=NROOTS).rev().find(|&i| lambda[i] != 0).unwrap_or(0);
    if deg == 0 || 2 * (deg - erasures.len().min(deg)) + erasures.len() > NROOTS {
        return None;
    }
    // Omega = S * Lambda mod x^NROOTS.
    let mut omega = [0u8; NROOTS];
    for i in 0..NROOTS {
        for j in 0..=i {
            omega[i] ^= gmul(s[j], lambda[i - j]);
        }
    }
    let mut found = 0;
    let mut fixes = [(0usize, 0u8); NROOTS];
    for pos in 0..n {
        // Root of Lambda at X^-1 = alpha^-pos.
        let xinv = apow(255 - pos % 255);
        let mut v = 0u8;
        for i in (0..=deg).rev() {
            v = gmul(v, xinv) ^ lambda[i];
        }
        if v != 0 {
            continue;
        }
        if found == NROOTS {
            return None;
        }
        // Forney: e = X^(1-FCR) Omega(X^-1) / Lambda'(X^-1).
        let mut num = 0u8;
        for i in (0..NROOTS).rev() {
            num = gmul(num, xinv) ^ omega[i];
        }
        let mut den = 0u8;
        let mut i = 1;
        while i <= deg {
            // odd terms of the derivative: lambda[i] x^(i-1)
            let mut t = lambda[i];
            for _ in 0..i - 1 {
                t = gmul(t, xinv);
            }
            den ^= t;
            i += 2;
        }
        if den == 0 {
            return None;
        }
        let xpow = apow((pos * (255 + 1 - FCR % 255)) % 255);
        let e = gmul(gmul(num, ginv(den)), xpow);
        fixes[found] = (pos, e);
        found += 1;
    }
    if found != deg {
        return None;
    }
    for &(p, e) in &fixes[..found] {
        cw[p] ^= e;
    }
    for k in 0..NROOTS {
        if eval(cw, FCR + k) != 0 {
            for &(p, e) in &fixes[..found] {
                cw[p] ^= e;
            }
            return None;
        }
    }
    Some(found as u32)
}

/// Parity octets sent for a (last) block of `n` data octets.
pub fn fec_octets(n: usize) -> usize {
    match n {
        0..=2 => 0,
        3..=30 => 2,
        31..=67 => 4,
        _ => 6,
    }
}

// ------------------------------------------------------------------ header

/// Syndrome of a 25-bit header (bit i = i-th bit sent) over the known columns.
pub fn header_syndrome(h: u32) -> u8 {
    let mut s = 0u8;
    for (i, &c) in HEADER_COLS.iter().enumerate() {
        if h & (1 << i) != 0 {
            s ^= c;
        }
    }
    s
}

/// Header for reserved bits 0 and length `len` (parity from the known
/// columns: exact for lengths < 2048 bits).
pub fn header_encode(len: u32) -> u32 {
    let data = (len & 0x1_FFFF) << 3;
    data | (header_syndrome(data) as u32) << 20
}

/// Checks the header and corrects one bit. Returns (header, corrected
/// bits, verified): a header with length bits 11-16 set cannot be verified
/// (columns unknown) and is passed unchanged; RS and FCS still protect what
/// follows. None = not valid.
pub fn header_correct(h: u32) -> Option<(u32, u32, bool)> {
    if h & !HEADER_KNOWN & 0x1FF_FFF8 != 0 {
        return Some((h, 0, false));
    }
    let s = header_syndrome(h);
    if s == 0 {
        return (h & 7 == 0).then_some((h, 0, true));
    }
    let i = HEADER_COLS.iter().position(|&c| c == s)?;
    let f = h ^ (1 << i);
    (f & 7 == 0).then_some((f, 1, true))
}

// ------------------------------------------------------------------ AVLC

/// Address type (3 bits of the AVLC address).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddrType {
    Aircraft,
    GroundAdministered,
    GroundDelegated,
    All,
    Reserved(u8),
}

impl AddrType {
    fn from(v: u8) -> Self {
        match v {
            1 => AddrType::Aircraft,
            4 => AddrType::GroundAdministered,
            5 => AddrType::GroundDelegated,
            7 => AddrType::All,
            o => AddrType::Reserved(o),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            AddrType::Aircraft => "aircraft",
            AddrType::GroundAdministered => "ground station",
            AddrType::GroundDelegated => "ground station (delegated)",
            AddrType::All => "all",
            AddrType::Reserved(_) => "reserved type",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address {
    pub addr: u32,
    pub kind: AddrType,
    /// C/R bit (destination) or A/G bit (source).
    pub flag: bool,
}

impl Address {
    /// 4 octets: 7 bits each (bit 0 of an octet is the extension bit),
    /// first sent first: status bit (C/R or A/G), type (3 bits, MSB
    /// first), address (24 bits, MSB first). Derived on the recordings:
    /// with this layout the source of the ACARS downlinks of OE-LKX reads
    /// "aircraft 440C36" (Austrian ICAO block 0x440000-0x447FFF) and their
    /// destination "ground station 1090BA"; the status bit is the only one
    /// that changes between commands and responses of the same pair.
    fn parse(b: &[u8]) -> Address {
        let mut v = 0u32;
        for &o in &b[..4] {
            for k in 1..8 {
                v = v << 1 | ((o >> k) & 1) as u32;
            }
        }
        Address { addr: v & 0xFF_FFFF, kind: AddrType::from((v >> 24) as u8 & 7), flag: v & (1 << 27) != 0 }
    }

    pub fn text(&self) -> String {
        format!("{} {:06X}", self.kind.name(), self.addr)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Payload {
    None,
    Acars(crate::acars::AcarsMessage),
    /// Named protocol (Italian) and raw octets.
    Other { protocol: String, data: Vec<u8> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub dest: Address,
    pub source: Address,
    pub control: u8,
    pub info: Vec<u8>,
    pub payload: Payload,
}

/// Name of an AVLC control field (ISO/IEC 13239 commands).
pub fn control_name(c: u8) -> String {
    if c & 1 == 0 {
        format!("I N(S)={} N(R)={}{}", (c >> 1) & 7, c >> 5, if c & 0x10 != 0 { " P" } else { "" })
    } else if c & 3 == 1 {
        let n = ["RR", "RNR", "REJ", "SREJ"][((c >> 2) & 3) as usize];
        format!("S {n} N(R)={}{}", c >> 5, if c & 0x10 != 0 { " P/F" } else { "" })
    } else {
        let n = match c & 0xEF {
            0x03 => "UI",
            0x0F => "DM",
            0x2F => "SABM",
            0x43 => "DISC",
            0x63 => "UA",
            0x87 => "FRMR",
            0xAF => "XID",
            0xE3 => "TEST",
            _ => "U",
        };
        format!("U {n}{}", if c & 0x10 != 0 { " P/F" } else { "" })
    }
}

fn x25_name(p: &[u8]) -> String {
    if p.len() < 3 {
        return "ISO 8208 (X.25)".into();
    }
    let t = p[2];
    let kind = if t & 1 == 0 {
        match p.get(3) {
            Some(0x81) => "data, CLNP (ATN)".to_string(),
            Some(0x82) => "data, ES-IS (ATN)".to_string(),
            Some(0x85) => "data, IDRP (ATN)".to_string(),
            Some(&v) => format!("data, protocol 0x{v:02X}"),
            None => "data".to_string(),
        }
    } else {
        match t {
            0x0B => "call request".into(),
            0x0F => "call accepted".into(),
            0x13 => "clear request".into(),
            0x17 => "clear confirmation".into(),
            0x1B => "reset".into(),
            0x1F => "reset confirmation".into(),
            0xFB => "restart".into(),
            0xFF => "restart confirmation".into(),
            _ if t & 0x1F == 0x01 => "RR".into(),
            _ if t & 0x1F == 0x05 => "RNR".into(),
            _ => format!("packet 0x{t:02X}"),
        }
    };
    format!("ISO 8208 (X.25) {kind}")
}

impl Frame {
    /// Parses an AVLC frame whose FCS was checked (octets without FCS).
    pub fn parse(raw: &[u8]) -> Option<Frame> {
        if raw.len() < 9 {
            return None;
        }
        // Extension bits: 0 in octets 0-6, 1 in octet 7.
        if raw[..7].iter().any(|o| o & 1 != 0) || raw[7] & 1 == 0 {
            return None;
        }
        let dest = Address::parse(&raw[0..4]);
        let source = Address::parse(&raw[4..8]);
        let control = raw[8];
        let info = raw[9..].to_vec();
        let payload = if info.is_empty() {
            Payload::None
        } else if info.len() >= 3 && info[0] == 0xFF && info[1] == 0xFF && info[2] == 0x01 {
            match crate::acars::AcarsMessage::parse_avlc(&info[3..]) {
                Some(m) => Payload::Acars(m),
                None => Payload::Other { protocol: "ACARS (not interpretable)".into(), data: info.clone() },
            }
        } else if control & 0xEF == 0xAF {
            Payload::Other { protocol: "XID (link management)".into(), data: info.clone() }
        } else if control & 1 == 0 {
            Payload::Other { protocol: x25_name(&info), data: info.clone() }
        } else {
            Payload::Other { protocol: "unknown".into(), data: info.clone() }
        };
        Some(Frame { dest, source, control, info, payload })
    }

    pub fn text(&self) -> String {
        let mut s = format!("{} from {} to {}", control_name(self.control), self.source.text(), self.dest.text());
        match &self.payload {
            Payload::None => {}
            Payload::Acars(m) => s.push_str(&format!(": ACARS {}", m.text())),
            Payload::Other { protocol, data } => s.push_str(&format!(": {protocol}, {} bytes: {}", data.len(), hex(data))),
        }
        s
    }
}

// ------------------------------------------------------------------ decoder

pub struct Vdl2Decoder {
    fs_in: f64,
    fs: f64,
    sps: f32,
    chan: FirStage,
    tmp: Vec<f32>,
    gate: BurstGate,
    book: BurstBook,
    hist: Vec<Complex32>,
    hpos: usize,
    buf: Vec<Complex32>,
    /// The burst re-centred and filtered narrowly (see `recentre`).
    fbuf: Vec<Complex32>,
    rx_taps: Vec<f32>,
    collecting: bool,
    buf_t0: f64,
    n: u64,
    sym: Vec<Complex32>,
    steps: Vec<u8>,
    /// Distance of each step from the decision boundary (radians).
    margin: Vec<f32>,
    bits: Vec<u8>,
    octets: Vec<u8>,
    cw: Vec<u8>,
    data: Vec<u8>,
    hdlc: Hdlc,
    stats: DataStats,
    /// Diagnostics of the last processed burst (for tests and debugging).
    pub last: BurstReport,
    debug: bool,
}

/// What the last processed burst gave.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BurstReport {
    pub uw_found: bool,
    pub uw_errors: u8,
    pub header_ok: bool,
    pub length: u32,
    pub rs_ok: bool,
    pub rs_corrected: u32,
    pub frames_valid: u32,
    pub frames_failed: u32,
}

impl Vdl2Decoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs_in = sample_rate.clamp(50_000.0, 400_000.0);
        let d = (fs_in / 50_000.0).floor().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let mut chan = FirStage::new(d, 4096);
        chan.set_real_taps(&lowpass(10_500.0 / fs_in, kaiser_taps(50.0, 4_000.0 / fs_in), 50.0));
        let pre = (0.003 * fs) as usize;
        Vdl2Decoder {
            fs_in,
            fs,
            sps: (fs / SYMBOL_RATE) as f32,
            chan,
            tmp: Vec::with_capacity(8192),
            gate: BurstGate::new(fs, 0.001, 6.0, 0.004, 0.002),
            book: BurstBook::new(0.05, 0.01),
            hist: vec![Complex32::new(0.0, 0.0); pre.max(1)],
            hpos: 0,
            buf: Vec::with_capacity((MAX_BURST_S * fs) as usize + pre + 16),
            fbuf: Vec::with_capacity((MAX_BURST_S * fs) as usize + pre + 16),
            rx_taps: lowpass(RX_CUTOFF_HZ / fs, kaiser_taps(40.0, 3_000.0 / fs) | 1, 40.0),
            collecting: false,
            buf_t0: 0.0,
            n: 0,
            sym: Vec::with_capacity(12_000),
            steps: Vec::with_capacity(12_000),
            margin: Vec::with_capacity(12_000),
            bits: Vec::with_capacity(36_000),
            octets: Vec::with_capacity(4_600),
            cw: Vec::with_capacity(255),
            data: Vec::with_capacity(4_600),
            hdlc: Hdlc::new(MAX_FRAME_BYTES, 11 * 8),
            stats: DataStats::default(),
            last: BurstReport::default(),
            debug: std::env::var_os("ETERE_VDL2_DEBUG").is_some(),
        }
    }

    pub fn work_rate(&self) -> f64 {
        self.fs
    }

    fn sample(&mut self, c: Complex32, out: &mut Vec<DataEvent>) {
        self.n += 1;
        let was = self.gate.is_active();
        let closed = self.gate.push(c.norm_sqr());
        if self.gate.is_active() && !was {
            // Gate opened: start with the pre-roll.
            self.collecting = true;
            self.buf.clear();
            let h = self.hist.len();
            for i in 0..h {
                self.buf.push(self.hist[(self.hpos + i) % h]);
            }
            self.buf_t0 = (self.n as f64 - h as f64) / self.fs;
        }
        if self.collecting && self.buf.len() < self.buf.capacity() {
            self.buf.push(c);
        }
        self.hist[self.hpos] = c;
        self.hpos = (self.hpos + 1) % self.hist.len();
        if let Some(b) = closed {
            self.collecting = false;
            self.book.closed(b);
            self.process_burst(b.peak_db, out);
        } else if self.collecting && !self.gate.is_active() {
            // Too short for the gate: dropped.
            self.collecting = false;
        }
    }

    /// Carrier offset of the buffered burst (mean phase advance per sample,
    /// the spectrum of D8PSK being symmetric), removed; then a narrower
    /// low-pass (`RX_CUTOFF_HZ`) than the channel filter, which must leave
    /// room for +-2 kHz of tuning error.
    fn recentre(&mut self) {
        let mut acc = Complex32::new(0.0, 0.0);
        for w in self.buf.windows(2) {
            acc += w[1] * w[0].conj();
        }
        let step = -acc.arg();
        let n = self.rx_taps.len();
        let half = n / 2;
        self.fbuf.clear();
        let len = self.buf.len();
        let (sc, cc) = step.sin_cos();
        let rot_step = Complex32::new(cc, sc);
        let mut rot = Complex32::new(1.0, 0.0);
        // Re-centre in place, then filter (zero-phase: output aligned).
        for (i, v) in self.buf.iter_mut().enumerate() {
            *v *= rot;
            rot *= rot_step;
            if i % 1024 == 1023 {
                rot /= rot.norm();
            }
        }
        for i in 0..len {
            let mut a = Complex32::new(0.0, 0.0);
            let lo = (i + half).saturating_sub(len - 1);
            let hi = (i + half + 1).min(n);
            for k in lo..hi {
                a += self.buf[i + half - k] * self.rx_taps[k];
            }
            self.fbuf.push(a);
        }
    }

    /// Symbol timing (Oerder-Meyr per 256-symbol segment) and interpolation.
    fn symbols(&mut self, from: usize) {
        self.sym.clear();
        let x = &self.fbuf[from..];
        let sps = self.sps;
        let w = 2.0 * PI / sps;
        let seg = (256.0 * sps) as usize;
        let mut prev_tau: Option<f32> = None;
        let mut start = 0usize;
        while start + (8.0 * sps) as usize <= x.len() {
            let end = (start + seg).min(x.len());
            let mut acc = Complex32::new(0.0, 0.0);
            for (i, v) in x[start..end].iter().enumerate() {
                let p = w * (start + i) as f32;
                let (s, c) = p.sin_cos();
                acc += Complex32::new(c, -s) * v.norm_sqr();
            }
            // Symbol centres at tau + k*sps (absolute sample index).
            let mut tau = (-acc.arg() / w).rem_euclid(sps);
            if let Some(pt) = prev_tau {
                // Continue the previous segment's clock without a jump.
                let d = (tau - pt + sps / 2.0).rem_euclid(sps) - sps / 2.0;
                tau = pt + d;
            }
            prev_tau = Some(tau);
            let mut k = ((start as f32 - tau) / sps).ceil().max(0.0);
            loop {
                let t = tau + k * sps;
                if t >= end as f32 || t + 1.0 >= x.len() as f32 {
                    break;
                }
                if t >= 0.0 {
                    let i = t as usize;
                    let f = t - i as f32;
                    self.sym.push(x[i] * (1.0 - f) + x[i + 1] * f);
                }
                k += 1.0;
            }
            start = end;
        }
    }

    /// Phase steps (multiples of pi/4) from the symbols, the carrier offset
    /// removed modulo pi/4 per symbol. `coherent`: symbol decisions with a
    /// decision-directed phase loop, then differences of the decisions
    /// (about 3 dB better than differential detection when the loop holds);
    /// otherwise differential detection.
    fn steps(&mut self, coherent: bool) {
        self.steps.clear();
        self.margin.clear();
        if self.sym.len() < 2 {
            return;
        }
        let mut acc = Complex32::new(0.0, 0.0);
        for w in self.sym.windows(2) {
            let d = w[1] * w[0].conj();
            let m = d.norm();
            if m > 0.0 {
                let u = d / m;
                let u2 = u * u;
                let u4 = u2 * u2;
                acc += u4 * u4 * m;
            }
        }
        let q = PI / 4.0;
        let mut e2 = 0.0f32;
        let mut ne = 0u32;
        if !coherent {
            let mut theta = acc.arg() / 8.0;
            self.steps.push(0);
            self.margin.push(0.0);
            for w in self.sym.windows(2) {
                let d = w[1] * w[0].conj();
                let a = d.arg() - theta;
                let k = (a / q).round();
                let err = a - k * q;
                theta += 0.03 * err;
                if d.norm() > 1e-6 {
                    e2 += err * err;
                    ne += 1;
                }
                self.steps.push((k as i32).rem_euclid(8) as u8);
                self.margin.push(q / 2.0 - err.abs());
            }
        } else {
            let w = acc.arg() / 8.0;
            // Start of the signal: first symbol over half the median level.
            let mut mags: [f32; 64] = [0.0; 64];
            let n = self.sym.len().min(64);
            let stride = (self.sym.len() / n).max(1);
            for (i, m) in mags.iter_mut().take(n).enumerate() {
                *m = self.sym[(i * stride).min(self.sym.len() - 1)].norm();
            }
            mags[..n].sort_by(|a, b| a.total_cmp(b));
            let thr = 0.5 * mags[n / 2];
            let start = self.sym.iter().position(|v| v.norm() > thr).unwrap_or(0);
            let rot = |k: usize| {
                let (s, c) = (w * k as f32).sin_cos();
                Complex32::new(c, -s)
            };
            let mut a8 = Complex32::new(0.0, 0.0);
            for (k, &v) in self.sym.iter().enumerate().take(start + 24).skip(start) {
                let z = v * rot(k);
                let m = z.norm();
                if m > 0.0 {
                    let u = z / m;
                    let u2 = u * u;
                    let u4 = u2 * u2;
                    a8 += u4 * u4;
                }
            }
            let mut ph = a8.arg() / 8.0;
            let mut fi = 0.0f32;
            let mut prev = 0i32;
            let mut prev_m = 0.0f32;
            for k in 0..self.sym.len() {
                if k < start {
                    self.steps.push(0);
                    self.margin.push(0.0);
                    continue;
                }
                let z = self.sym[k] * rot(k);
                let a = z.arg() - ph;
                let kk = (a / q).round();
                let err = a - kk * q;
                fi += 0.001 * err;
                ph += 0.05 * err + fi;
                let dec = kk as i32;
                self.steps.push((dec - prev).rem_euclid(8) as u8);
                let m = q / 2.0 - err.abs();
                self.margin.push(m.min(prev_m));
                prev_m = m;
                prev = dec;
                e2 += err * err;
                ne += 1;
            }
        }
        if self.debug {
            eprintln!("vdl2 steps ({}): rms phase error {:.1} deg over {} symbols", if coherent { "coherent" } else { "differential" }, (e2 / ne.max(1) as f32).sqrt().to_degrees(), ne);
        }
    }

    /// Finds the unique word: (position of its first symbol, rotation, errors).
    fn find_uw(&self, from: usize) -> Option<(usize, u8, usize)> {
        let s = &self.steps;
        if s.len() < from + 16 + 9 {
            return None;
        }
        let mut best: Option<(usize, u8, usize)> = None;
        for p in from..s.len() - 16 - 9 {
            for r in 0..8u8 {
                let mut e = 0;
                for (j, &u) in UNIQUE_WORD.iter().enumerate() {
                    if (s[p + j] + r) & 7 != u {
                        e += 1;
                        if e > MAX_UW_ERRORS {
                            break;
                        }
                    }
                }
                if e <= MAX_UW_ERRORS && best.is_none_or(|b| e < b.2) {
                    best = Some((p, r, e));
                }
            }
            if let Some(b) = best {
                if b.2 == 0 || p > b.0 + 2 {
                    return best;
                }
            }
        }
        best
    }

    fn process_burst(&mut self, peak_db: f32, out: &mut Vec<DataEvent>) {
        let t0 = self.buf_t0;
        self.last = BurstReport::default();
        let mut valid_here = 0u32;
        let mut first_fail: Option<String> = None;
        self.recentre();
        self.symbols(0);
        let mut decoded_any = false;
        // Differential detection first; coherent detection if it gave nothing.
        for coherent in [false, true] {
            self.steps(coherent);
            let mut from = 0usize;
            while let Some((p, r, e)) = self.find_uw(from) {
                self.last.uw_found = true;
                self.last.uw_errors = e as u8;
                let t = t0 + p as f64 / SYMBOL_RATE;
                match self.transmission(p + 16, r, t, out) {
                    Ok((used_syms, nvalid)) => {
                        decoded_any = true;
                        valid_here += nvalid;
                        from = p + 16 + used_syms;
                    }
                    Err(why) => {
                        if first_fail.is_none() || coherent {
                            first_fail = Some(why);
                        }
                        from = p + 16;
                    }
                }
            }
            if valid_here > 0 || !self.last.uw_found {
                break;
            }
        }
        if self.debug {
            eprintln!("vdl2 burst t={t0:.4} peak {peak_db:.1} dB syms {} report {:?}", self.sym.len(), self.last);
        }
        if valid_here > 0 {
            return;
        }
        // Nothing valid: one line for the burst.
        let reason = match (&first_fail, self.last.uw_found, decoded_any) {
            (Some(w), _, _) => w.clone(),
            (None, true, true) => "frames with bad FCS".to_string(),
            (None, _, _) => "sync sequence not found".to_string(),
        };
        // Bursts without a unique word are reported only when clearly over
        // the noise and long enough for a frame (a transmission with the
        // shortest AVLC frame lasts about 15 ms).
        let dur = self.buf.len() as f64 / self.fs;
        if !self.last.uw_found && (peak_db < 12.0 || dur < 0.012) {
            return;
        }
        self.stats.failed += 1;
        out.push(DataEvent {
            time: t0,
            system: DataSystem::Vdl2,
            check: Check::Failed,
            message: Message::Undecoded { reason: reason.clone(), detail: format!("{:?}", self.last) },
            text: format!("VDL2: burst of {:.1} ms at +{:.0} dB not decoded ({reason})", dur * 1e3, peak_db),
        });
    }

    /// Decodes one transmission whose header starts at symbol `h`.
    /// Returns (symbols used after the unique word, valid frames).
    fn transmission(&mut self, h: usize, rot: u8, t: f64, out: &mut Vec<DataEvent>) -> Result<(usize, u32), String> {
        // Bits from the reserved symbol on, descrambled.
        self.bits.clear();
        let mut lfsr = SCRAMBLER_SEED;
        for &s in &self.steps[h..] {
            let tri = STEP_BITS[((s + rot) & 7) as usize];
            for k in (0..3).rev() {
                let fb = ((lfsr >> 14) ^ lfsr) & 1;
                lfsr = (lfsr >> 1) | (fb << 14);
                self.bits.push(((tri >> k) & 1) ^ fb as u8);
            }
        }
        if self.bits.len() < 25 {
            return Err("incomplete header".into());
        }
        let mut hdr = 0u32;
        for (i, &b) in self.bits[..25].iter().enumerate() {
            hdr |= (b as u32) << i;
        }
        if self.debug {
            eprintln!("vdl2 header {:025b} (bit 0 on the right)", hdr);
        }
        let (hdr, hdr_fix, _verified) = header_correct(hdr).ok_or_else(|| "invalid header (code (25,20))".to_string())?;
        if hdr & 7 != 0 {
            return Err("invalid header (reserved symbol)".into());
        }
        let len = (hdr >> 3) & 0x1_FFFF;
        self.last.header_ok = true;
        self.last.length = len;
        let nd = len.div_ceil(8) as usize;
        let nb = nd.div_ceil(249).max(1);
        let last_n = nd - 249 * (nb - 1);
        let fec_last = fec_octets(last_n);
        let total = nd + 6 * (nb - 1) + fec_last;
        if len == 0 || 25 + total * 8 > self.bits.len() {
            return Err(format!("length {len} bits beyond the end of the burst"));
        }
        self.octets.clear();
        for o in 0..total {
            let mut v = 0u8;
            for k in 0..8 {
                v |= self.bits[25 + o * 8 + k] << k;
            }
            self.octets.push(v);
        }
        // De-interleave and RS-decode block by block.
        self.data.clear();
        self.data.resize(nd, 0);
        let size = |b: usize| if b + 1 == nb { last_n } else { 249 };
        let fec = |b: usize| if b + 1 == nb { fec_last } else { 6 };
        let mut corrected = hdr_fix;
        let mut rs_failed = false;
        for b in 0..nb {
            let n = size(b);
            let f = fec(b);
            self.cw.clear();
            self.cw.resize(NROOTS + n, 0);
            // Data octet i of block b is at interleaved index sum over earlier i.
            for i in 0..n {
                self.cw[NROOTS + i] = self.octets[interleaved_index(i, b, nb, last_n)];
            }
            for j in 0..f {
                self.cw[j] = self.octets[nd + interleaved_fec_index(j, b, nb, fec_last)];
            }
            if f > 0 {
                let mut er = [0usize; NROOTS];
                for (k, e) in (f..NROOTS).enumerate() {
                    er[k] = e;
                }
                let missing = NROOTS - f;
                match rs_decode(&mut self.cw, &er[..missing]) {
                    Some(c) => corrected += c.saturating_sub(missing as u32),
                    None => {
                        // Generalized minimum distance: erase the least
                        // reliable octets (2, 4, ...) and try again; what
                        // comes out is still checked by the FCS.
                        let mut rel = [(0.0f32, 0u16); 255];
                        let mut m = 0;
                        let octet_rel = |o: usize| -> f32 {
                            let a = h + (25 + o * 8) / 3;
                            let z = h + (25 + o * 8 + 7) / 3;
                            self.margin[a.min(self.margin.len() - 1)..=z.min(self.margin.len() - 1)].iter().fold(f32::MAX, |x, &y| x.min(y))
                        };
                        for i in 0..n {
                            rel[m] = (octet_rel(interleaved_index(i, b, nb, last_n)), (NROOTS + i) as u16);
                            m += 1;
                        }
                        for j in 0..f {
                            rel[m] = (octet_rel(nd + interleaved_fec_index(j, b, nb, fec_last)), j as u16);
                            m += 1;
                        }
                        rel[..m].sort_by(|a, b| a.0.total_cmp(&b.0));
                        let mut ok = false;
                        let mut extra = 2;
                        while missing + extra <= NROOTS && extra <= m {
                            for (k, r) in rel[..extra].iter().enumerate() {
                                er[missing + k] = r.1 as usize;
                            }
                            if let Some(c) = rs_decode(&mut self.cw, &er[..missing + extra]) {
                                corrected += c.saturating_sub(missing as u32);
                                ok = true;
                                break;
                            }
                            extra += 2;
                        }
                        if !ok {
                            rs_failed = true;
                        }
                    }
                }
            }
            let base = b * 249;
            self.data[base..base + n].copy_from_slice(&self.cw[NROOTS..NROOTS + n]);
        }
        let used = (25 + total * 8).div_ceil(3);
        self.last.rs_ok = !rs_failed;
        self.last.rs_corrected = corrected;
        if rs_failed {
            if self.debug {
                eprintln!("vdl2 rs-fail L={len} nb={nb} octets {}", hex(&self.octets));
            }
            return Err("Reed-Solomon: too many errors".into());
        }
        // HDLC over the L data bits (LSB first).
        let mut valid = 0u32;
        let mut failed = 0u32;
        self.hdlc.reset();
        for i in 0..len as usize {
            let b = (self.data[i / 8] >> (i % 8)) & 1;
            if let HdlcEvent::Candidate { bits, whole } = self.hdlc.bit(b) {
                let fr = self.hdlc.frame(bits);
                if whole && fcs_ok(fr) {
                    let body = &fr[..fr.len() - 2];
                    if self.debug {
                        eprintln!("vdl2 frame {}", hex(body));
                    }
                    match Frame::parse(body) {
                        Some(f) => {
                            valid += 1;
                            self.stats.valid += 1;
                            let text = format!("VDL2 {}", f.text());
                            out.push(DataEvent { time: t, system: DataSystem::Vdl2, check: Check::Valid { corrected }, message: Message::Vdl2(f), text });
                        }
                        None => {
                            failed += 1;
                            self.stats.failed += 1;
                            out.push(DataEvent {
                                time: t,
                                system: DataSystem::Vdl2,
                                check: Check::Failed,
                                message: Message::Undecoded { reason: "invalid AVLC addresses".into(), detail: format!("{} bytes", body.len()) },
                                text: format!("VDL2: frame of {} bytes with valid FCS but addresses not AVLC: not decoded", body.len()),
                            });
                        }
                    }
                } else {
                    failed += 1;
                }
            }
        }
        self.last.frames_valid += valid;
        self.last.frames_failed += failed;
        if valid > 0 {
            self.book.valid(t, t + used as f64 / SYMBOL_RATE);
            Ok((used, valid))
        } else if failed > 0 {
            Err("bad FCS".into())
        } else {
            Err("no closed AVLC frame".into())
        }
    }
}

/// Position in the interleaved data octets of octet `i` of block `b`
/// (`nb` blocks, all of 249 octets except the last of `last_n`).
fn interleaved_index(i: usize, b: usize, nb: usize, last_n: usize) -> usize {
    // Rows before i: full rows of nb octets for indices < last_n, then nb-1.
    let rows_full = i.min(last_n);
    let rows_short = i - rows_full;
    let before = rows_full * nb + rows_short * (nb - 1);
    before + b
}

/// Position among the interleaved parity octets of parity octet `j` of block `b`.
fn interleaved_fec_index(j: usize, b: usize, nb: usize, fec_last: usize) -> usize {
    let rows_full = j.min(fec_last);
    let rows_short = j - rows_full;
    rows_full * nb + rows_short * (nb - 1) + b
}

impl DataDecoder for Vdl2Decoder {
    fn system(&self) -> DataSystem {
        DataSystem::Vdl2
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
        let now = self.n as f64 / self.fs;
        self.book.expire(now, |_| {});
    }

    fn finish(&mut self, out: &mut Vec<DataEvent>) {
        if let Some(b) = self.gate.finish() {
            self.collecting = false;
            self.book.closed(b);
            self.process_burst(b.peak_db, out);
        }
    }

    fn stats(&self) -> DataStats {
        DataStats { bursts: self.gate.count, ..self.stats }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::data::crc16_x25;
    use crate::data::testutil::Rng;
    use std::f64::consts::PI as PI64;

    fn addr_octets(addr: u32, kind: u8, flag: bool, last: bool) -> [u8; 4] {
        let v: u32 = (flag as u32) << 27 | (kind as u32 & 7) << 24 | (addr & 0xFF_FFFF);
        let mut o = [0u8; 4];
        for i in 0..28 {
            let bit = ((v >> (27 - i)) & 1) as u8;
            o[i / 7] |= bit << (1 + i % 7);
        }
        if last {
            o[3] |= 1;
        }
        o
    }

    /// AVLC frame with FCS.
    pub fn avlc(dst: (u32, u8), src: (u32, u8), ctrl: u8, info: &[u8]) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend(addr_octets(dst.0, dst.1, false, false));
        f.extend(addr_octets(src.0, src.1, false, true));
        f.push(ctrl);
        f.extend_from_slice(info);
        let c = crc16_x25(&f);
        f.push(c as u8);
        f.push((c >> 8) as u8);
        f
    }

    #[derive(Default, Clone)]
    pub struct Faults {
        /// (index among the transmitted octets, xor mask)
        pub octets: Vec<(usize, u8)>,
        /// Header bit to flip.
        pub header_bit: Option<usize>,
        /// Frame bit to flip after the FCS was computed: (frame, bit).
        pub frame_bit: Option<(usize, usize)>,
    }

    /// Phase steps after the unique word (reserved symbol on).
    pub fn transmission_steps(frames: &[Vec<u8>], faults: &Faults) -> Vec<u8> {
        let mut bits: Vec<u8> = Vec::new();
        let flag = |bits: &mut Vec<u8>| {
            for k in 0..8 {
                bits.push((0x7Eu8 >> k) & 1);
            }
        };
        flag(&mut bits);
        for (fi, f) in frames.iter().enumerate() {
            let mut ones = 0;
            for (i, &b) in f.iter().enumerate() {
                for k in 0..8 {
                    let mut v = (b >> k) & 1;
                    if faults.frame_bit == Some((fi, i * 8 + k)) {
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
            flag(&mut bits);
        }
        let len = bits.len();
        let nd = len.div_ceil(8);
        let mut data = vec![0u8; nd];
        for (i, &b) in bits.iter().enumerate() {
            data[i / 8] |= b << (i % 8);
        }
        let nb = nd.div_ceil(249);
        let last_n = nd - 249 * (nb - 1);
        let size = |b: usize| if b + 1 == nb { last_n } else { 249 };
        let fec = |b: usize| if b + 1 == nb { fec_octets(last_n) } else { 6 };
        let par: Vec<[u8; 6]> = (0..nb).map(|b| rs_parity(&data[b * 249..b * 249 + size(b)])).collect();
        let mut tx = Vec::new();
        for i in 0..249 {
            for b in 0..nb {
                if i < size(b) {
                    tx.push(data[b * 249 + i]);
                }
            }
        }
        for j in 0..6 {
            for (b, p) in par.iter().enumerate().take(nb) {
                if j < fec(b) {
                    tx.push(p[j]);
                }
            }
        }
        for &(i, m) in &faults.octets {
            tx[i] ^= m;
        }
        let mut hdr = header_encode(len as u32);
        if let Some(b) = faults.header_bit {
            hdr ^= 1 << b;
        }
        let mut out: Vec<u8> = (0..25).map(|i| ((hdr >> i) & 1) as u8).collect();
        for o in &tx {
            for k in 0..8 {
                out.push((o >> k) & 1);
            }
        }
        let mut lfsr = SCRAMBLER_SEED;
        for b in out.iter_mut() {
            let fb = ((lfsr >> 14) ^ lfsr) & 1;
            lfsr = (lfsr >> 1) | (fb << 14);
            *b ^= fb as u8;
        }
        while !out.len().is_multiple_of(3) {
            out.push(0);
        }
        let mut inv = [0u8; 8];
        for (s, &t) in STEP_BITS.iter().enumerate() {
            inv[t as usize] = s as u8;
        }
        out.chunks(3).map(|c| inv[(c[0] << 2 | c[1] << 1 | c[2]) as usize]).collect()
    }

    pub struct Air {
        pub fs: f64,
        pub offset_hz: f64,
        pub ppm: f64,
        pub ebn0_db: Option<f64>,
        pub seed: u64,
    }

    fn rc(t: f64) -> f64 {
        let a = 0.6;
        let s = if t.abs() < 1e-9 { 1.0 } else { (PI64 * t).sin() / (PI64 * t) };
        let d = 1.0 - (2.0 * a * t).powi(2);
        if d.abs() < 1e-6 {
            PI64 / 4.0 * s
        } else {
            s * (PI64 * a * t).cos() / d
        }
    }

    /// Bursts (ramp, unique word, `steps`) separated by 20 ms of noise.
    pub fn modulate(air: &Air, bursts: &[Vec<u8>]) -> Vec<Complex32> {
        let fs = air.fs;
        let ts = 1.0 / (SYMBOL_RATE * (1.0 + air.ppm * 1e-6));
        let gap = 0.02;
        let mut syms: Vec<(f64, Complex32)> = Vec::new();
        let mut t = gap;
        for b in bursts {
            let mut ph = 0.0f64;
            let all: Vec<u8> = [0u8; 5].iter().chain(UNIQUE_WORD.iter()).chain(b.iter()).copied().collect();
            for s in all {
                ph += s as f64 * PI64 / 4.0;
                syms.push((t, Complex32::new(ph.cos() as f32, ph.sin() as f32)));
                t += ts;
            }
            t += gap;
        }
        let n = (t * fs) as usize;
        let mut x = vec![Complex32::new(0.0, 0.0); n];
        for &(ts0, a) in &syms {
            let c = (ts0 * fs) as i64;
            let span = (6.0 * fs / SYMBOL_RATE) as i64;
            for i in (c - span).max(0)..(c + span).min(n as i64) {
                let tt = (i as f64 / fs - ts0) * SYMBOL_RATE;
                x[i as usize] += a * rc(tt) as f32;
            }
        }
        let mut ph = 0.0f64;
        for v in x.iter_mut() {
            *v *= Complex32::new(ph.cos() as f32, ph.sin() as f32);
            ph += 2.0 * PI64 * air.offset_hz / fs;
        }
        if let Some(e) = air.ebn0_db {
            // Signal power over the symbols' span.
            let p: f64 = syms.iter().map(|&(t0, _)| x[((t0 * fs) as usize).min(n - 1)].norm_sqr() as f64).sum::<f64>() / syms.len() as f64;
            let eb = p / (3.0 * SYMBOL_RATE);
            let n0 = eb / 10f64.powf(e / 10.0);
            let sigma = (n0 * fs / 2.0).sqrt();
            let mut rng = Rng(air.seed | 1);
            for v in x.iter_mut() {
                *v += Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32);
            }
        }
        x
    }

    pub fn run(fs: f64, x: &[Complex32]) -> (Vec<DataEvent>, DataStats) {
        let mut d = Vdl2Decoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(5003) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        (ev, d.stats())
    }

    fn valid(ev: &[DataEvent]) -> Vec<(&Frame, u32)> {
        ev.iter()
            .filter_map(|e| match (&e.check, &e.message) {
                (Check::Valid { corrected }, Message::Vdl2(f)) => Some((f, *corrected)),
                _ => None,
            })
            .collect()
    }

    fn acars_info() -> Vec<u8> {
        let mut v = vec![0xFF, 0xFF, 0x01];
        let body = b"2.OE-LKX\x15H1\x36\x02F33AEC79BL#M1BPOSN45396E009107\x03";
        v.extend(body.iter().map(|&c| crate::acars::with_parity(c)));
        v
    }

    fn sample_frames() -> Vec<Vec<u8>> {
        vec![
            avlc((0x1090BA, 5), (0x440C36, 1), 0x00, &acars_info()),
            avlc((0x440C36, 1), (0x1090BA, 5), 0x81, &[]),
        ]
    }

    fn air(fs: f64) -> Air {
        Air { fs, offset_hz: 0.0, ppm: 0.0, ebn0_db: None, seed: 3 }
    }

    #[test]
    fn rs_round_trip_and_corrections() {
        let data: Vec<u8> = (0..100u8).map(|i| i.wrapping_mul(29).wrapping_add(7)).collect();
        let p = rs_parity(&data);
        let mut cw: Vec<u8> = p.iter().chain(data.iter()).copied().collect();
        assert_eq!(rs_decode(&mut cw.clone(), &[]), Some(0));
        cw[10] ^= 0x55;
        cw[50] ^= 0x01;
        cw[2] ^= 0xFF;
        let mut c2 = cw.clone();
        assert_eq!(rs_decode(&mut c2, &[]), Some(3));
        assert_eq!(&c2[6..], &data[..]);
        cw[70] ^= 0x10;
        let mut c3 = cw.clone();
        assert!(rs_decode(&mut c3, &[]).is_none_or(|_| c3[6..] != data[..]));
        // Two parity octets sent: four erasures plus one error.
        let mut c4: Vec<u8> = p.iter().chain(data.iter()).copied().collect();
        for v in &mut c4[2..6] {
            *v = 0;
        }
        c4[40] ^= 0x33;
        assert!(rs_decode(&mut c4, &[2, 3, 4, 5]).is_some());
        assert_eq!(&c4[6..], &data[..]);
    }

    #[test]
    fn header_code_corrects_one_bit() {
        for len in [104u32, 783, 1617, 2000] {
            let h = header_encode(len);
            assert_eq!(header_correct(h), Some((h, 0, true)));
            for b in 0..25 {
                if !HEADER_KNOWN & (1 << b) != 0 {
                    continue;
                }
                assert_eq!(header_correct(h ^ (1 << b)), Some((h, 1, true)), "len {len} bit {b}");
            }
        }
    }

    #[test]
    fn clean_round_trip() {
        let frames = sample_frames();
        let steps = transmission_steps(&frames, &Faults::default());
        let x = modulate(&air(CHANNEL_RATE), &[steps]);
        let (ev, st) = run(CHANNEL_RATE, &x);
        let v = valid(&ev);
        assert_eq!(v.len(), 2, "{ev:#?}");
        assert_eq!(st.failed, 0);
        let (f, c) = v[0];
        assert_eq!(c, 0);
        assert_eq!(f.source, Address { addr: 0x440C36, kind: AddrType::Aircraft, flag: false });
        assert_eq!(f.dest.addr, 0x1090BA);
        assert_eq!(f.dest.kind, AddrType::GroundDelegated);
        match &f.payload {
            Payload::Acars(m) => {
                assert_eq!(m.registration, ".OE-LKX");
                assert_eq!(m.label, "H1");
                assert_eq!(m.flight.as_deref(), Some("EC79BL"));
                assert_eq!(m.text, "#M1BPOSN45396E009107");
            }
            p => panic!("{p:?}"),
        }
        assert_eq!(control_name(v[1].0.control), "S RR N(R)=4");
        assert!(ev[0].text.contains("ACARS"), "{}", ev[0].text);
    }

    #[test]
    fn long_transmission_three_blocks() {
        let info: Vec<u8> = (0..600u32).map(|i| (i * 7 + 3) as u8).collect();
        let frames = vec![avlc((0x440C36, 1), (0x1090BA, 5), 0x22, &info)];
        let steps = transmission_steps(&frames, &Faults::default());
        let x = modulate(&air(CHANNEL_RATE), &[steps]);
        let (ev, _) = run(CHANNEL_RATE, &x);
        let v = valid(&ev);
        assert_eq!(v.len(), 1, "{ev:#?}");
        assert_eq!(v[0].0.info, info);
    }

    #[test]
    fn noise_offset_clock() {
        let frames = sample_frames();
        let steps = transmission_steps(&frames, &Faults::default());
        for (fs, off, ppm) in [(105_000.0, 0.0, 0.0), (125_000.0, 2_000.0, 100.0), (105_000.0, -2_000.0, -100.0), (62_500.0, 1_000.0, 50.0)] {
            let bursts: Vec<Vec<u8>> = (0..10).map(|_| steps.clone()).collect();
            let a = Air { fs, offset_hz: off, ppm, ebn0_db: Some(14.0), seed: 5 };
            let x = modulate(&a, &bursts);
            let (ev, _) = run(fs, &x);
            let n = valid(&ev).len();
            assert!(n >= 18, "fs {fs} offset {off} ppm {ppm}: {n}/20 frames");
        }
    }

    /// Eb/N0 10 dB is below what D8PSK with differential decoding and
    /// RS(255,249) can carry (about 12-13 dB needed for most frames, see
    /// the `ebn0_sweep` test): some frames pass, every one exactly right,
    /// RS corrections happen, nothing wrong is shown.
    #[test]
    fn noise_10db_ebn0() {
        let frames = vec![avlc((0x1090BA, 5), (0x440C36, 1), 0x00, &[0x55; 60])];
        let steps = transmission_steps(&frames, &Faults::default());
        let bursts: Vec<Vec<u8>> = (0..40).map(|_| steps.clone()).collect();
        let a = Air { fs: CHANNEL_RATE, offset_hz: 1_000.0, ppm: 50.0, ebn0_db: Some(10.0), seed: 9 };
        let (ev, st) = run(CHANNEL_RATE, &modulate(&a, &bursts));
        let v = valid(&ev);
        assert!(v.len() >= 4, "{} valid", v.len());
        assert!(v.iter().all(|(f, _)| f.info == [0x55; 60] && f.source.addr == 0x440C36));
        assert!(v.iter().any(|&(_, c)| c > 0));
        assert_eq!(v.len() as u64 + st.failed, 40);
    }

    #[test]
    fn corrected_octets_and_header() {
        let frames = sample_frames();
        // 3 octet errors in the (single, 6-parity) block and a header bit.
        let steps = transmission_steps(&frames, &Faults { octets: vec![(0, 0x5A), (17, 0x01), (40, 0xFF)], header_bit: Some(5), frame_bit: None });
        let (ev, _) = run(CHANNEL_RATE, &modulate(&air(CHANNEL_RATE), &[steps]));
        let v = valid(&ev);
        assert_eq!(v.len(), 2, "{ev:#?}");
        assert_eq!(v[0].1, 4);
    }

    #[test]
    fn uncorrectable_octets_show_nothing() {
        let frames = sample_frames();
        let steps = transmission_steps(&frames, &Faults { octets: vec![(0, 0x5A), (17, 0x01), (40, 0xFF), (41, 0x80)], ..Faults::default() });
        let (ev, st) = run(CHANNEL_RATE, &modulate(&air(CHANNEL_RATE), &[steps]));
        assert!(valid(&ev).is_empty(), "{ev:#?}");
        assert_eq!(st.failed, 1);
        assert!(ev[0].text.contains("not decoded"), "{}", ev[0].text);
        assert!(!ev[0].text.contains("440C36"));
    }

    #[test]
    fn corrupted_frame_bit_fails_fcs() {
        let frames = vec![sample_frames()[0].clone()];
        let steps = transmission_steps(&frames, &Faults { frame_bit: Some((0, 100)), ..Faults::default() });
        let (ev, st) = run(CHANNEL_RATE, &modulate(&air(CHANNEL_RATE), &[steps]));
        assert!(valid(&ev).is_empty(), "{ev:#?}");
        assert_eq!(st.failed, 1);
        assert!(ev[0].text.contains("bad FCS"), "{}", ev[0].text);
    }

    #[test]
    fn noise_alone_gives_nothing() {
        let mut rng = Rng(77);
        let x: Vec<Complex32> = (0..(CHANNEL_RATE as usize * 5)).map(|_| Complex32::new(0.1 * rng.gauss() as f32, 0.1 * rng.gauss() as f32)).collect();
        let (ev, _) = run(CHANNEL_RATE, &x);
        assert!(valid(&ev).is_empty());
    }
}

#[cfg(test)]
mod sweep {
    use super::tests::*;
    #[test]
    #[ignore]
    fn ebn0_sweep() {
        let frames = vec![avlc((0x1090BA, 5), (0x440C36, 1), 0x00, &[0x55; 60])];
        let steps = transmission_steps(&frames, &Faults::default());
        for e in [8.0, 10.0, 11.0, 12.0, 13.0, 14.0, 16.0] {
            let bursts: Vec<Vec<u8>> = (0..40).map(|_| steps.clone()).collect();
            let a = Air { fs: 105_000.0, offset_hz: 0.0, ppm: 0.0, ebn0_db: Some(e), seed: 9 };
            let x = modulate(&a, &bursts);
            let (ev, st) = run(105_000.0, &x);
            let n = ev.iter().filter(|e| e.is_valid()).count();
            println!("Eb/N0 {e} dB: {n}/40 valid, failed {}", st.failed);
        }
    }
}
