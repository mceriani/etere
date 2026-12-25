//! POCSAG pager decoder (ITU-R M.584): 2-FSK +-4.5 kHz at 512, 1200 or 2400
//! bit/s on narrow FM, preamble, sync codeword 0x7CD215D8, batches of 8
//! frames of two 32-bit codewords, BCH(31,21) + even parity.
//!
//! # Method
//!
//! Complex baseband (any rate 24-400 kHz; [`CHANNEL_RATE`] = 48 kHz is the
//! design point) -> channel filter +-9.5 kHz decimated to ~24 kHz -> FM
//! discriminator -> three receivers in parallel, one per bit rate: moving
//! average over one bit (matched filter of NRZ), slicer at the middle of a
//! peak/valley tracker (follows the carrier offset), DPLL bit clock. The
//! sync codeword is searched in both polarities (at most 2 bits wrong);
//! after it 16 codewords are read, then the next sync is expected (at most
//! 4 bits wrong) or the transmission ends.
//!
//! Codewords: BCH(31,21) with generator x^10+x^9+x^8+x^6+x^5+x^3+1 plus an
//! even parity bit. One error is corrected; two only when the overall
//! parity agrees (a 3-error pattern can look like 2: then it is refused).
//! A message is reported decoded only if its address codeword and all its
//! message codewords are valid. RIC = 18 address bits * 8 + frame number.
//! Numeric: 4-bit BCD, first bit sent = LSB, "0123456789*U -)(". Alpha-
//! numeric: 7-bit ASCII, first bit sent = LSB. Type: function 3 =
//! alphanumeric, 0 = numeric, 1-2 decided by the content; no message
//! codewords = tone only.
//!
//! In automatic mode the decoder also holds a FLEX receiver
//! ([`PocsagDecoder::with_flex`]), which works on the same channel samples.
//! While a FLEX frame lasts nothing is reported as POCSAG.

use crate::data::{Burst, BurstBook, BurstGate, Check, DataDecoder, DataEvent, DataStats, DataSystem, Message};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use crate::flex::Flex;
use num_complex::Complex32;

/// Design channel rate (Hz). Accepted: 24 kHz to 400 kHz.
pub const CHANNEL_RATE: f64 = 48_000.0;
pub const BAUDS: [u32; 3] = [512, 1200, 2400];
pub const SYNC: u32 = 0x7CD2_15D8;
pub const IDLE: u32 = 0x7A89_C197;
const GEN: u32 = 0x769;
const MAX_SYNC_ERRORS: u32 = 2;
const MAX_RESYNC_ERRORS: u32 = 4;
const NUMERIC: &[u8; 16] = b"0123456789*U -)(";

/// BCH(31,21) remainder of the 31 high bits of a codeword.
fn bch_syndrome(cw: u32) -> u32 {
    let mut v = cw >> 1;
    for i in (10..31).rev() {
        if v & (1 << i) != 0 {
            v ^= GEN << (i - 10);
        }
    }
    v
}

/// Complete codeword (BCH parity and even parity) for 21 data bits
/// (bits 31..11 of the result).
pub fn encode(data21: u32) -> u32 {
    let hi = (data21 & 0x1F_FFFF) << 11;
    let p = bch_syndrome(hi);
    let cw = hi | (p << 1);
    cw | (cw.count_ones() & 1)
}

/// Syndrome -> error pattern (bits of the 32-bit codeword, parity excluded)
/// for one or two errors.
pub struct BchTable {
    table: Vec<u32>,
}

impl BchTable {
    pub fn new() -> Self {
        let mut table = vec![0u32; 1024];
        for i in 1..32 {
            table[bch_syndrome(1 << i) as usize] = 1 << i;
        }
        for i in 1..32 {
            for j in i + 1..32 {
                let e = (1u32 << i) | (1 << j);
                let s = bch_syndrome(e) as usize;
                if table[s] == 0 {
                    table[s] = e;
                }
            }
        }
        BchTable { table }
    }

    /// Corrected codeword and number of bits corrected, or None.
    pub fn correct(&self, cw: u32) -> Option<(u32, u32)> {
        let s = bch_syndrome(cw);
        let (fixed, nb) = if s == 0 {
            (cw, 0)
        } else {
            let e = self.table[s as usize];
            if e == 0 {
                return None;
            }
            (cw ^ e, e.count_ones())
        };
        let parity_bad = fixed.count_ones() & 1 != 0;
        let total = nb + parity_bad as u32;
        if total > 2 {
            return None;
        }
        Some((fixed ^ parity_bad as u32, total))
    }
}

impl Default for BchTable {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Tone,
    Numeric,
    Alpha,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PocsagMessage {
    pub ric: u32,
    pub function: u8,
    pub kind: Kind,
    pub text: String,
    pub baud: u32,
    /// Bits corrected over the address and message codewords.
    pub corrected: u32,
}

impl PocsagMessage {
    pub fn line(&self) -> String {
        let k = match self.kind {
            Kind::Tone => "tone only",
            Kind::Numeric => "numeric",
            Kind::Alpha => "alphanumeric",
        };
        let mut s = format!("RIC {} function {} ({k}, {} bit/s)", self.ric, self.function, self.baud);
        if self.kind != Kind::Tone {
            s.push_str(&format!(": \"{}\"", self.text));
        }
        s
    }
}

fn numeric_text(bits: &[u8]) -> String {
    let mut s = String::new();
    for c in bits.as_chunks::<4>().0 {
        let v = c[0] | c[1] << 1 | c[2] << 2 | c[3] << 3;
        s.push(NUMERIC[v as usize] as char);
    }
    s.trim_end().to_string()
}

fn alpha_text(bits: &[u8]) -> (String, bool) {
    let mut s = String::new();
    let mut clean = true;
    for c in bits.as_chunks::<7>().0 {
        let v = c.iter().enumerate().fold(0u8, |a, (i, &b)| a | b << i);
        match v {
            0x20..=0x7E => s.push(v as char),
            b'\n' | b'\r' => s.push('|'),
            0 | 0x03 | 0x04 | 0x17 => {}
            _ => {
                clean = false;
                s.push_str(&format!("<{v:02X}>"));
            }
        }
    }
    (s, clean)
}

// ------------------------------------------------------------------ receiver per rate

#[derive(Clone, Copy, PartialEq, Eq)]
enum RxState {
    Hunt,
    Batch,
}

struct Rx {
    baud: u32,
    len: usize,
    sum: f64,
    step: f32,
    phase: f32,
    prev: f32,
    pk: f32,
    va: f32,
    sr: u32,
    state: RxState,
    invert: bool,
    nbits: u32,
    cw_index: u32,
    cur: u32,
    /// Current message: address codeword fields and collected payload bits.
    msg: Option<Pending>,
}

#[derive(Clone)]
struct Pending {
    t: f64,
    ric: u32,
    function: u8,
    bits: Vec<u8>,
    corrected: u32,
    bad: bool,
    /// Sync lost while the message was open.
    lost: bool,
    /// Codewords of the message received without any error.
    exact: u32,
    codewords: u32,
}

pub struct PocsagDecoder {
    fs_in: f64,
    fs: f64,
    chan: FirStage,
    tmp: Vec<f32>,
    prev: Complex32,
    k: f32,
    ring: Vec<f32>,
    rpos: usize,
    rx: Vec<Rx>,
    bch: BchTable,
    gate: BurstGate,
    book: BurstBook,
    closed: Vec<Burst>,
    fail: Vec<(f64, String)>,
    n: u64,
    stats: DataStats,
    agc_a: f32,
    agc_d: f32,
    flex: Option<Box<Flex>>,
    /// Samples of a block and their frequency, for the FLEX receiver.
    samples: Vec<Complex32>,
    freq: Vec<f32>,
}

impl PocsagDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs_in = sample_rate.clamp(24_000.0, 400_000.0);
        let d = (fs_in / 24_000.0).floor().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let mut chan = FirStage::new(d, 4096);
        chan.set_real_taps(&lowpass(9_500.0 / fs_in, kaiser_taps(50.0, 4_000.0 / fs_in), 50.0));
        let rx: Vec<Rx> = BAUDS
            .iter()
            .map(|&b| Rx {
                baud: b,
                len: (fs / b as f64).round().max(1.0) as usize,
                sum: 0.0,
                step: (b as f64 / fs) as f32,
                phase: 0.0,
                prev: 0.0,
                pk: 0.0,
                va: 0.0,
                sr: 0,
                state: RxState::Hunt,
                invert: false,
                nbits: 0,
                cw_index: 0,
                cur: 0,
                msg: None,
            })
            .collect();
        let rlen = rx.iter().map(|r| r.len).max().unwrap_or(1) + 1;
        PocsagDecoder {
            fs_in,
            fs,
            chan,
            tmp: Vec::with_capacity(8192),
            prev: Complex32::new(1.0, 0.0),
            k: (fs / (2.0 * std::f64::consts::PI)) as f32,
            ring: vec![0.0; rlen],
            rpos: 0,
            rx,
            bch: BchTable::new(),
            gate: BurstGate::new(fs, 0.01, 6.0, 0.1, 0.1),
            book: BurstBook::new(0.5, 0.3),
            closed: Vec::with_capacity(4),
            fail: Vec::with_capacity(8),
            n: 0,
            stats: DataStats::default(),
            agc_a: 0.3,
            agc_d: (5.0 / fs) as f32,
            flex: None,
            samples: Vec::new(),
            freq: Vec::new(),
        }
    }

    /// POCSAG and FLEX together.
    pub fn with_flex(sample_rate: f64) -> Self {
        let mut d = Self::new(sample_rate);
        d.flex = Some(Box::new(Flex::new(d.fs)));
        d
    }

    /// Runs `f` on the FLEX receiver, if there is one; a frame it finds
    /// accounts for its burst.
    fn run_flex(&mut self, f: impl FnOnce(&mut Flex, &[Complex32], &[f32])) {
        if let Some(r) = self.flex.as_mut() {
            let before = r.last_span();
            f(r, &self.samples, &self.freq);
            if let Some((a, b)) = r.last_span().filter(|&s| Some(s) != before) {
                self.book.valid(a, b);
            }
        }
    }

    /// The time `t` belongs to a FLEX frame.
    fn is_flex(&self, t: f64) -> bool {
        self.flex.as_ref().is_some_and(|f| f.covers(t))
    }

    fn now(&self) -> f64 {
        self.n as f64 / self.fs
    }

    fn sample(&mut self, c: Complex32, out: &mut Vec<DataEvent>) {
        self.n += 1;
        if let Some(b) = self.gate.push(c.norm_sqr()) {
            self.closed.push(b);
        }
        let f = (c * self.prev.conj()).arg() * self.k;
        self.prev = c;
        if self.flex.is_some() {
            self.samples.push(c);
            self.freq.push(f);
        }
        let rl = self.ring.len();
        self.ring[self.rpos] = f;
        for i in 0..self.rx.len() {
            let len = self.rx[i].len;
            let old = self.ring[(self.rpos + rl - len) % rl];
            let r = &mut self.rx[i];
            r.sum += (f - old) as f64;
            let v = (r.sum / len as f64) as f32;
            if v >= r.pk {
                r.pk += (v - r.pk) * self.agc_a;
            } else {
                r.pk += (v - r.pk) * self.agc_d;
            }
            if v <= r.va {
                r.va += (v - r.va) * self.agc_a;
            } else {
                r.va += (v - r.va) * self.agc_d;
            }
            let d = v - 0.5 * (r.pk + r.va);
            if (d >= 0.0) != (r.prev >= 0.0) {
                r.phase *= if r.state == RxState::Hunt { 0.6 } else { 0.85 };
            }
            r.prev = d;
            r.phase += r.step;
            if r.phase >= 0.5 {
                r.phase -= 1.0;
                // Lower frequency = 1 (ITU-R M.584); polarity found by the sync.
                let bit = (d < 0.0) as u32;
                self.bit(i, bit, out);
            }
        }
        self.rpos = (self.rpos + 1) % rl;
        if self.n.is_multiple_of(1 << 16) {
            // Refresh the running sums (float drift).
            for r in &mut self.rx {
                let mut s = 0.0f64;
                for k in 0..r.len {
                    s += self.ring[(self.rpos + rl - 1 - k) % rl] as f64;
                }
                r.sum = s;
            }
        }
    }

    fn bit(&mut self, i: usize, bit: u32, out: &mut Vec<DataEvent>) {
        let now = self.now();
        let r = &mut self.rx[i];
        match r.state {
            RxState::Hunt => {
                r.sr = r.sr << 1 | bit;
                let e = (r.sr ^ SYNC).count_ones();
                let ei = (r.sr ^ !SYNC).count_ones();
                if e <= MAX_SYNC_ERRORS || ei <= MAX_SYNC_ERRORS {
                    r.invert = ei < e;
                    r.state = RxState::Batch;
                    r.nbits = 0;
                    r.cw_index = 0;
                    r.cur = 0;
                }
            }
            RxState::Batch => {
                let b = bit ^ r.invert as u32;
                r.cur = r.cur << 1 | b;
                r.nbits += 1;
                if r.nbits < 32 {
                    return;
                }
                let cw = r.cur;
                r.nbits = 0;
                r.cur = 0;
                if r.cw_index == 16 {
                    // Expect the next sync codeword.
                    if (cw ^ SYNC).count_ones() <= MAX_RESYNC_ERRORS {
                        r.cw_index = 0;
                    } else {
                        r.state = RxState::Hunt;
                        r.sr = 0;
                        // The message may continue in the lost batch: it
                        // cannot be shown as complete.
                        if let Some(m) = &mut r.msg {
                            m.bad = true;
                            m.lost = true;
                        }
                        self.end_message(i, out);
                    }
                    return;
                }
                let frame = r.cw_index / 2;
                r.cw_index += 1;
                self.codeword(i, cw, frame, now, out);
            }
        }
    }

    fn codeword(&mut self, i: usize, raw: u32, frame: u32, now: f64, out: &mut Vec<DataEvent>) {
        let fixed = self.bch.correct(raw);
        let baud = self.rx[i].baud;
        match fixed {
            Some((cw, _)) if cw == IDLE => self.end_message(i, out),
            Some((cw, n)) if cw & 0x8000_0000 == 0 => {
                self.end_message(i, out);
                let ric = ((cw >> 13) & 0x3_FFFF) << 3 | frame;
                let function = ((cw >> 11) & 3) as u8;
                let t = now - 32.0 / baud as f64;
                self.rx[i].msg = Some(Pending { t, ric, function, bits: Vec::with_capacity(160), corrected: n, bad: false, lost: false, exact: (n == 0) as u32, codewords: 0 });
            }
            Some((cw, n)) => {
                if let Some(m) = &mut self.rx[i].msg {
                    for k in (11..31).rev() {
                        m.bits.push(((cw >> k) & 1) as u8);
                    }
                    m.corrected += n;
                    m.exact += (n == 0) as u32;
                    m.codewords += 1;
                }
            }
            None => {
                let r = &mut self.rx[i];
                match &mut r.msg {
                    Some(m) => {
                        m.bad = true;
                        m.codewords += 1;
                    }
                    None => {
                        // An uncorrectable codeword outside a message.
                        let t = now - 32.0 / baud as f64;
                        if self.fail.len() < 8 {
                            self.fail.push((t, format!("BCH code not correctable ({baud} bit/s)")));
                        }
                    }
                }
            }
        }
    }

    fn end_message(&mut self, i: usize, out: &mut Vec<DataEvent>) {
        let Some(m) = self.rx[i].msg.take() else { return };
        if self.is_flex(m.t) {
            return;
        }
        let baud = self.rx[i].baud;
        // A random 32-bit word is within two errors of a codeword about one
        // time in four: a message made only of corrected codewords with
        // more than one corrected bit in all is not trusted.
        let doubtful = m.exact == 0 && m.corrected > 1;
        if m.bad || doubtful {
            self.stats.failed += 1;
            // The burst is accounted for by this line.
            self.book.valid(m.t, m.t + 0.1);
            let why = if m.lost {
                "sync lost in mid message"
            } else if m.bad {
                "bad checksum: BCH code not correctable"
            } else {
                "too many corrections without an exact word"
            };
            out.push(DataEvent {
                time: m.t,
                system: DataSystem::Pocsag,
                check: Check::Failed,
                message: Message::Undecoded { reason: why.into(), detail: format!("{} words", m.codewords) },
                text: format!("POCSAG: message not decoded ({why}, {baud} bit/s)"),
            });
            return;
        }
        let (kind, text) = if m.bits.is_empty() {
            (Kind::Tone, String::new())
        } else {
            let (alpha, clean) = alpha_text(&m.bits);
            let num = numeric_text(&m.bits);
            let numeric_clean = num.chars().all(|c| c.is_ascii_digit() || " -()".contains(c));
            match m.function {
                3 => (Kind::Alpha, alpha),
                0 => (Kind::Numeric, num),
                _ if clean && !numeric_clean => (Kind::Alpha, alpha),
                _ => (Kind::Numeric, num),
            }
        };
        let msg = PocsagMessage { ric: m.ric, function: m.function, kind, text, baud, corrected: m.corrected };
        self.stats.valid += 1;
        self.book.valid(m.t, m.t + 0.1);
        let text = format!("POCSAG {} [corrected bits {}]", msg.line(), m.corrected);
        out.push(DataEvent { time: m.t, system: DataSystem::Pocsag, check: Check::Valid { corrected: m.corrected }, message: Message::Pocsag(msg), text });
    }

    fn settle(&mut self, out: &mut Vec<DataEvent>, end: bool) {
        for b in self.closed.drain(..) {
            self.book.closed(b);
        }
        let now = if end { f64::INFINITY } else { self.now() };
        let mut failed = Vec::new();
        self.book.expire(now, |b| failed.push(b));
        for b in failed {
            let why = self.fail.iter().find(|f| f.0 >= b.start - 0.3 && f.0 <= b.end + 0.3).map(|f| f.1.clone()).unwrap_or_else(|| "sync word not found".into());
            self.stats.failed += 1;
            out.push(DataEvent {
                time: b.start,
                system: DataSystem::Pocsag,
                check: Check::Failed,
                message: Message::Undecoded { reason: why.clone(), detail: String::new() },
                text: format!("POCSAG: burst of {:.2} s at +{:.0} dB not decoded ({why})", b.end - b.start, b.peak_db),
            });
        }
        let keep = self.now() - 5.0;
        self.fail.retain(|f| f.0 >= keep);
    }
}

impl DataDecoder for PocsagDecoder {
    fn system(&self) -> DataSystem {
        DataSystem::Pocsag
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
            self.run_flex(|r, z, f| r.process(z, f, out));
            self.samples.clear();
            self.freq.clear();
        }
        self.tmp = tmp;
        self.settle(out, false);
    }

    fn idle(&mut self, seconds: f64, out: &mut Vec<DataEvent>) {
        self.run_flex(|r, _, _| r.idle(seconds, out));
    }

    fn flex_stats(&self) -> Option<DataStats> {
        self.flex.as_ref().map(|f| f.stats())
    }

    fn finish(&mut self, out: &mut Vec<DataEvent>) {
        self.run_flex(|r, _, _| r.finish(out));
        for i in 0..self.rx.len() {
            self.end_message(i, out);
        }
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
    use std::f64::consts::PI;

    pub enum Content<'a> {
        Tone,
        Numeric(&'a str),
        Alpha(&'a str),
    }

    fn payload_bits(c: &Content) -> Vec<u8> {
        let mut bits = Vec::new();
        match c {
            Content::Tone => {}
            Content::Numeric(s) => {
                for ch in s.bytes() {
                    let v = NUMERIC.iter().position(|&n| n == ch).expect("numeric char") as u8;
                    for k in 0..4 {
                        bits.push((v >> k) & 1);
                    }
                }
                while !bits.len().is_multiple_of(20) {
                    // pad with spaces (0xC)
                    for k in 0..4 {
                        bits.push((0xCu8 >> k) & 1);
                    }
                }
            }
            Content::Alpha(s) => {
                for ch in s.bytes().chain([0x04]) {
                    for k in 0..7 {
                        bits.push((ch >> k) & 1);
                    }
                }
                while !bits.len().is_multiple_of(20) {
                    bits.push(0);
                }
            }
        }
        bits
    }

    /// Codewords (sync included) of one transmission; `flip` = (codeword
    /// index after the first sync, bit mask) applied after encoding.
    pub fn codewords(msgs: &[(u32, u8, Content)], flips: &[(usize, u32)]) -> Vec<u32> {
        let mut cws: Vec<u32> = Vec::new();
        for (ric, func, c) in msgs {
            let frame = (ric & 7) as usize;
            while cws.len() % 16 != frame * 2 {
                cws.push(IDLE);
            }
            cws.push(encode((ric >> 3) << 2 | *func as u32));
            for chunk in payload_bits(c).chunks(20) {
                let v = chunk.iter().fold(0u32, |a, &b| a << 1 | b as u32);
                cws.push(encode(1 << 20 | v));
            }
        }
        while !cws.len().is_multiple_of(16) || cws.is_empty() {
            cws.push(IDLE);
        }
        for &(i, m) in flips {
            cws[i] ^= m;
        }
        let mut out = Vec::new();
        for (i, c) in cws.iter().enumerate() {
            if i % 16 == 0 {
                out.push(SYNC);
            }
            out.push(*c);
        }
        out
    }

    pub struct Air {
        pub fs: f64,
        pub baud: u32,
        pub offset_hz: f64,
        pub ppm: f64,
        /// Eb/N0 on the RF signal, dB.
        pub ebn0_db: Option<f64>,
        pub seed: u64,
    }

    /// 2-FSK +-4.5 kHz (1 = lower frequency), preamble of 576 bits.
    pub fn modulate(air: &Air, cws: &[u32]) -> Vec<Complex32> {
        let fs = air.fs;
        let mut bits: Vec<u8> = (0..576).map(|i| (i % 2 == 0) as u8).collect();
        for c in cws {
            for k in (0..32).rev() {
                bits.push(((c >> k) & 1) as u8);
            }
        }
        let bit_len = fs / (air.baud as f64 * (1.0 + air.ppm * 1e-6));
        let gap = (0.3 * fs) as usize;
        let mut x = vec![Complex32::new(0.0, 0.0); gap];
        let (mut ph, mut t) = (0.0f64, 0.0f64);
        for &b in &bits {
            let end = bit_len;
            let f = air.offset_hz + if b == 1 { -4_500.0 } else { 4_500.0 };
            while t < end {
                ph += 2.0 * PI * f / fs;
                x.push(Complex32::new(ph.cos() as f32, ph.sin() as f32));
                t += 1.0;
            }
            t -= end;
        }
        x.extend(std::iter::repeat_n(Complex32::new(0.0, 0.0), gap));
        if let Some(e) = air.ebn0_db {
            let n0 = 1.0 / air.baud as f64 / 10f64.powf(e / 10.0);
            let sigma = (n0 * fs / 2.0).sqrt();
            let mut rng = Rng(air.seed | 1);
            for v in x.iter_mut() {
                *v += Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32);
            }
        }
        x
    }

    pub fn run(fs: f64, x: &[Complex32]) -> (Vec<DataEvent>, DataStats) {
        let mut d = PocsagDecoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(2999) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        (ev, d.stats())
    }

    fn valid(ev: &[DataEvent]) -> Vec<(&PocsagMessage, u32)> {
        ev.iter()
            .filter_map(|e| match (&e.check, &e.message) {
                (Check::Valid { corrected }, Message::Pocsag(m)) => Some((m, *corrected)),
                _ => None,
            })
            .collect()
    }

    fn sample() -> Vec<(u32, u8, Content<'static>)> {
        vec![(1_234_567, 0, Content::Numeric("0331 234-567")), (200_013, 3, Content::Alpha("Prova Etere: allarme 12")), (8, 1, Content::Tone)]
    }

    fn air(baud: u32) -> Air {
        Air { fs: CHANNEL_RATE, baud, offset_hz: 0.0, ppm: 0.0, ebn0_db: None, seed: 1 }
    }

    fn check_sample(ev: &[DataEvent], baud: u32) {
        let v = valid(ev);
        assert_eq!(v.len(), 3, "{baud}: {ev:#?}");
        assert_eq!((v[0].0.ric, v[0].0.function, v[0].0.kind), (1_234_567, 0, Kind::Numeric));
        assert_eq!(v[0].0.text, "0331 234-567");
        assert_eq!((v[1].0.ric, v[1].0.kind), (200_013, Kind::Alpha));
        assert_eq!(v[1].0.text, "Prova Etere: allarme 12");
        assert_eq!((v[2].0.ric, v[2].0.kind), (8, Kind::Tone));
        assert!(v.iter().all(|m| m.0.baud == baud));
    }

    #[test]
    fn bch_encode_and_table() {
        assert_eq!(bch_syndrome(SYNC), 0);
        assert_eq!(bch_syndrome(IDLE), 0);
        assert_eq!(SYNC.count_ones() % 2, 0);
        let t = BchTable::new();
        let c = encode(0x1_2345);
        assert_eq!(t.correct(c), Some((c, 0)));
        assert_eq!(t.correct(c ^ 1), Some((c, 1)));
        assert_eq!(t.correct(c ^ (1 << 20)), Some((c, 1)));
        assert_eq!(t.correct(c ^ (1 << 20) ^ (1 << 3)), Some((c, 2)));
        // A BCH double error plus the parity bit (3 errors): refused.
        assert_eq!(t.correct(c ^ (1 << 20) ^ (1 << 3) ^ 1), None);
    }

    #[test]
    fn clean_round_trip_all_rates() {
        for baud in BAUDS {
            let x = modulate(&air(baud), &codewords(&sample(), &[]));
            let (ev, st) = run(CHANNEL_RATE, &x);
            check_sample(&ev, baud);
            assert_eq!(st.failed, 0);
            assert!(ev[1].text.contains("alphanumeric"), "{}", ev[1].text);
        }
    }

    #[test]
    fn noise_offset_clock() {
        for baud in BAUDS {
            for (off, ppm) in [(2_000.0, 100.0), (-2_000.0, -100.0)] {
                let a = Air { offset_hz: off, ppm, ebn0_db: Some(EBN0_TEST_DB(baud)), seed: baud as u64, ..air(baud) };
                let x = modulate(&a, &codewords(&sample(), &[]));
                let (ev, _) = run(CHANNEL_RATE, &x);
                check_sample(&ev, baud);
            }
        }
    }

    /// Eb/N0 of the noise test: the FM discriminator needs a carrier-to-
    /// noise ratio over its threshold in the +-9.5 kHz channel filter; the
    /// test uses C/N 12 dB in 19 kHz, i.e. Eb/N0 = 12 + 10 log10(19000/baud).
    #[allow(non_snake_case)]
    fn EBN0_TEST_DB(baud: u32) -> f64 {
        12.0 + 10.0 * (19_000.0 / baud as f64).log10()
    }

    #[test]
    fn single_and_double_errors_corrected() {
        // RIC 1234567 is in frame 7: address at codeword 14, data at 15-17.
        let flips = [(14usize, 1u32 << 7), (15, (1 << 30) | (1 << 2)), (16, 1 << 25)];
        let x = modulate(&air(1200), &codewords(&sample(), &flips));
        let (ev, _) = run(CHANNEL_RATE, &x);
        check_sample(&ev, 1200);
        let v = valid(&ev);
        assert_eq!(v[0].1, 1 + 2 + 1);
    }

    #[test]
    fn uncorrectable_codeword_shows_nothing() {
        // Three errors in the second codeword of the numeric message.
        let flips = [(15usize, (1u32 << 30) | (1 << 2) | (1 << 12))];
        let x = modulate(&air(1200), &codewords(&sample()[..1], &flips));
        let (ev, st) = run(CHANNEL_RATE, &x);
        assert!(valid(&ev).is_empty(), "{ev:#?}");
        assert_eq!(st.failed, 1, "{ev:#?}");
        assert!(ev.iter().all(|e| !e.text.contains("0331")));
        assert!(ev[0].text.contains("not decoded"), "{}", ev[0].text);
    }

    #[test]
    fn tone_with_two_corrections_is_not_trusted() {
        // RIC 8: frame 0, address at codeword 0, nothing else exact in it.
        let msgs = [(8u32, 1u8, Content::Tone)];
        let x = modulate(&air(1200), &codewords(&msgs, &[(0, (1 << 20) | (1 << 5))]));
        let (ev, st) = run(CHANNEL_RATE, &x);
        assert!(valid(&ev).is_empty(), "{ev:#?}");
        assert_eq!(st.failed, 1);
        let x = modulate(&air(1200), &codewords(&msgs, &[(0, 1 << 20)]));
        assert_eq!(valid(&run(CHANNEL_RATE, &x).0).len(), 1);
    }

    #[test]
    fn noise_alone_gives_nothing() {
        let mut rng = Rng(5);
        let x: Vec<Complex32> = (0..(CHANNEL_RATE as usize * 20)).map(|_| Complex32::new(rng.gauss() as f32, rng.gauss() as f32)).collect();
        let (ev, _) = run(CHANNEL_RATE, &x);
        assert!(valid(&ev).is_empty());
    }
}
