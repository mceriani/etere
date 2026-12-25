//! ACARS decoder (ARINC 618 air-ground, plain old ACARS): 2400 bit/s MSK
//! (1200 / 2400 Hz) on AM, 7-bit characters with odd parity sent least
//! significant bit first, pre-key, bit sync `+*`, character sync SYN SYN,
//! SOH, mode, registration (7), acknowledgement, label (2), block id, STX,
//! text, ETX or ETB, block check sequence (2 octets), DEL.
//!
//! # Method
//!
//! Complex baseband (any rate 24-400 kHz; [`CHANNEL_RATE`] = 48 kHz is the
//! design point) -> channel filter +-5 kHz decimated to ~24 kHz -> envelope
//! (AM detection, independent of the carrier offset) -> DC removal -> the
//! audio mixed down by 1800 Hz (centre of the two tones) and low-pass
//! filtered -> one-bit differential detector `Im(z[n] conj(z[n-T]))`: the
//! MSK phase turns by +-90 degrees per bit, the sign gives the tone ->
//! DPLL bit clock. The tone carries the data differentially: 2400 Hz = the
//! bit is the same as the previous one, 1200 Hz = it changes (derived from
//! the recordings; the pre-key, a steady 2400 Hz, is then a run of equal
//! bits). The 40 bits `+ * SYN SYN SOH` (with their parity bits)
//! are searched in both polarities with at most 2 bits wrong; then
//! characters are read until ETX/ETB, BCS and DEL.
//!
//! BCS: CRC-16 CCITT reflected (polynomial 0x8408, initial value 0) over the
//! octets after SOH up to ETX/ETB included, as transmitted (parity bits
//! included); the BCS octets follow low octet first, so the CRC over the
//! whole run including them is 0 (verified on a recorded message). A
//! message is shown as decoded only when the BCS is valid; the count of
//! characters with wrong parity is given.

use crate::data::{bandpass, printable, Burst, BurstBook, BurstGate, Check, DataDecoder, DataEvent, DataStats, DataSystem, Message, RealFir};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Design channel rate (Hz). Accepted: 24 kHz to 400 kHz.
pub const CHANNEL_RATE: f64 = 48_000.0;
pub const BAUD: f64 = 2400.0;
const CENTRE_HZ: f64 = 1800.0;
const STX: u8 = 0x02;
const ETX: u8 = 0x03;
const ETB: u8 = 0x17;
/// `+ * SYN SYN SOH` with odd parity, as sent (first octet in the low bits).
const SYNC: [u8; 5] = [0xAB, 0x2A, 0x16, 0x16, 0x01];
const MAX_SYNC_ERRORS: u32 = 2;
/// Characters after SOH up to ETX: 1 + 7 + 1 + 2 + 1 + 1 + 220 + 1.
const MAX_CHARS: usize = 240;

/// Odd parity added to a 7-bit character.
pub fn with_parity(c: u8) -> u8 {
    let c = c & 0x7F;
    if c.count_ones().is_multiple_of(2) {
        c | 0x80
    } else {
        c
    }
}

/// CRC-16 CCITT reflected, initial value 0 ("Kermit").
pub fn bcs(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &b in data {
        crc ^= b as u16;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0x8408 } else { crc >> 1 };
        }
    }
    crc
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcarsMessage {
    pub mode: char,
    /// Aircraft registration as sent (7 characters, leading dots kept).
    pub registration: String,
    /// Technical acknowledgement (NAK = 0x15 shown as "NAK").
    pub ack: String,
    pub label: String,
    pub block_id: char,
    /// Downlink only (block id is a digit): message number and flight id.
    pub msg_no: Option<String>,
    pub flight: Option<String>,
    pub text: String,
    /// ETB instead of ETX: more blocks follow.
    pub more: bool,
    /// Characters with wrong parity (in a message whose BCS is valid).
    pub parity_errors: u32,
}

fn chars(b: &[u8]) -> String {
    b.iter().map(|&c| c & 0x7F).map(|c| if (0x20..0x7F).contains(&c) { c as char } else { '.' }).collect()
}

impl AcarsMessage {
    /// Parses the characters after SOH up to (excluding) ETX/ETB; parity
    /// bits may be present.
    pub fn parse_fields(b: &[u8], more: bool) -> Option<AcarsMessage> {
        if b.len() < 12 {
            return None;
        }
        let parity_errors = b.iter().filter(|&&c| c.count_ones() % 2 == 0).count() as u32;
        let mode = (b[0] & 0x7F) as char;
        let registration = chars(&b[1..8]);
        let ack = if b[8] & 0x7F == 0x15 { "NAK".to_string() } else { chars(&b[8..9]) };
        // Label `_` DEL (general response) is written "_d" by convention.
        let label: String = b[9..11].iter().map(|&c| if c & 0x7F == 0x7F { 'd' } else { chars(&[c]).chars().next().unwrap_or('.') }).collect();
        let block_id = (b[11] & 0x7F) as char;
        let mut text_b: &[u8] = &[];
        if b.len() > 12 {
            if b[12] & 0x7F != STX {
                return None;
            }
            text_b = &b[13..];
        }
        let stripped: Vec<u8> = text_b.iter().map(|&c| c & 0x7F).collect();
        let (mut msg_no, mut flight) = (None, None);
        let mut text = printable(&stripped);
        if block_id.is_ascii_digit() && stripped.len() >= 10 {
            msg_no = Some(chars(&stripped[0..4]));
            flight = Some(chars(&stripped[4..10]));
            text = printable(&stripped[10..]);
        }
        Some(AcarsMessage { mode, registration, ack, label, block_id, msg_no, flight, text, more, parity_errors })
    }

    /// ACARS carried in AVLC (after the `FF FF 01` marker): mode ... text,
    /// ETX/ETB, optionally the BCS and DEL.
    pub fn parse_avlc(b: &[u8]) -> Option<AcarsMessage> {
        let end = b.iter().position(|&c| matches!(c & 0x7F, ETX | ETB)).unwrap_or(b.len());
        let more = b.get(end).is_some_and(|&c| c & 0x7F == ETB);
        Self::parse_fields(&b[..end], more)
    }

    pub fn text(&self) -> String {
        let mut s = format!("mode {} registration {} label {} block {}", self.mode, self.registration.trim_start_matches('.'), self.label, self.block_id);
        if self.ack != "NAK" {
            s.push_str(&format!(" ack {}", self.ack));
        }
        if let (Some(m), Some(f)) = (&self.msg_no, &self.flight) {
            s.push_str(&format!(" message {m} flight {}", f.trim()));
        }
        if !self.text.is_empty() {
            s.push_str(&format!(": \"{}\"", self.text));
        }
        if self.more {
            s.push_str(" (continues)");
        }
        s
    }
}

// ------------------------------------------------------------------ decoder

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Hunt,
    Chars,
    Bcs(u8),
}

pub struct AcarsDecoder {
    fs_in: f64,
    fs: f64,
    chan: FirStage,
    tmp: Vec<f32>,
    dc: f32,
    dc_a: f32,
    bp: RealFir,
    lp_i: RealFir,
    lp_q: RealFir,
    nco: (f64, f64),
    nco_step: (f64, f64),
    renorm: u32,
    delay: Vec<Complex32>,
    dpos: usize,
    phase: f32,
    step: f32,
    prev_v: f32,
    data_bit: u8,
    sr: u64,
    state: State,
    invert: bool,
    nbit: u32,
    cur: u8,
    msg: Vec<u8>,
    bcs_bytes: [u8; 2],
    msg_t: f64,
    gate: BurstGate,
    book: BurstBook,
    closed: Vec<Burst>,
    /// Failures seen during the open burst (reason, parity errors).
    fail: Option<(String, u32)>,
    pending_fail: Vec<(f64, Option<(String, u32)>)>,
    n: u64,
    stats: DataStats,
}

impl AcarsDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs_in = sample_rate.clamp(24_000.0, 400_000.0);
        let d = (fs_in / 24_000.0).floor().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let mut chan = FirStage::new(d, 4096);
        chan.set_real_taps(&lowpass(6_000.0 / fs_in, kaiser_taps(50.0, 4_000.0 / fs_in), 50.0));
        let nbp = kaiser_taps(40.0, 400.0 / fs) | 1;
        let nlp = kaiser_taps(40.0, 1_200.0 / fs) | 1;
        let lp = lowpass(2_000.0 / fs, nlp, 40.0);
        let l = (fs / BAUD).round() as usize;
        let w = -2.0 * PI * CENTRE_HZ / fs;
        AcarsDecoder {
            fs_in,
            fs,
            chan,
            tmp: Vec::with_capacity(8192),
            dc: 0.0,
            dc_a: (2.0 * PI * 30.0 / fs) as f32,
            bp: RealFir::new(&bandpass(700.0, 3_000.0, fs, nbp, 40.0)),
            lp_i: RealFir::new(&lp),
            lp_q: RealFir::new(&lp),
            nco: (1.0, 0.0),
            nco_step: (w.cos(), w.sin()),
            renorm: 0,
            delay: vec![Complex32::new(0.0, 0.0); l.max(1)],
            dpos: 0,
            phase: 0.0,
            step: (BAUD / fs) as f32,
            prev_v: 0.0,
            data_bit: 0,
            sr: 0,
            state: State::Hunt,
            invert: false,
            nbit: 0,
            cur: 0,
            msg: Vec::with_capacity(MAX_CHARS + 4),
            bcs_bytes: [0; 2],
            msg_t: 0.0,
            gate: BurstGate::new(fs, 0.01, 6.0, 0.05, 0.1),
            book: BurstBook::new(0.5, 0.3),
            closed: Vec::with_capacity(4),
            fail: None,
            pending_fail: Vec::with_capacity(8),
            n: 0,
            stats: DataStats::default(),
        }
    }

    fn now(&self) -> f64 {
        self.n as f64 / self.fs
    }

    fn sample(&mut self, c: Complex32, out: &mut Vec<DataEvent>) {
        self.n += 1;
        if let Some(b) = self.gate.push(c.norm_sqr()) {
            self.closed.push(b);
        }
        let env = c.norm();
        self.dc += (env - self.dc) * self.dc_a;
        let a = self.bp.push(env - self.dc);
        let (cr, ci) = self.nco;
        let zr = self.lp_i.push(a * cr as f32);
        let zi = self.lp_q.push(a * ci as f32);
        let (sr, si) = self.nco_step;
        self.nco = (cr * sr - ci * si, cr * si + ci * sr);
        self.renorm += 1;
        if self.renorm == 1024 {
            self.renorm = 0;
            let m = (self.nco.0 * self.nco.0 + self.nco.1 * self.nco.1).sqrt();
            self.nco = (self.nco.0 / m, self.nco.1 / m);
        }
        let z = Complex32::new(zr, zi);
        let old = self.delay[self.dpos];
        self.delay[self.dpos] = z;
        self.dpos = (self.dpos + 1) % self.delay.len();
        let v = (z * old.conj()).im;
        // DPLL: transitions expected at phase 0, bit sampled at the wrap.
        if (v >= 0.0) != (self.prev_v >= 0.0) {
            let inertia = if self.state == State::Hunt { 0.6 } else { 0.8 };
            self.phase *= inertia;
        }
        self.prev_v = v;
        self.phase += self.step;
        if self.phase >= 0.5 {
            self.phase -= 1.0;
            // 2400 Hz (v > 0): the data bit repeats; 1200 Hz: it changes
            // (found on the recordings: `+* SYN SYN SOH` with no error).
            self.data_bit ^= (v <= 0.0) as u8;
            self.bit(self.data_bit, out);
        }
    }

    fn bit(&mut self, b: u8, out: &mut Vec<DataEvent>) {
        match self.state {
            State::Hunt => {
                self.sr = (self.sr >> 1) | ((b as u64) << 39);
                let mut pat = 0u64;
                for (i, &o) in SYNC.iter().enumerate() {
                    pat |= (o as u64) << (8 * i);
                }
                let e = (self.sr ^ pat).count_ones();
                let ei = (self.sr ^ !pat & ((1u64 << 40) - 1)).count_ones();
                if e <= MAX_SYNC_ERRORS || ei <= MAX_SYNC_ERRORS {
                    self.invert = ei < e;
                    self.state = State::Chars;
                    self.msg.clear();
                    self.nbit = 0;
                    self.cur = 0;
                    self.msg_t = self.now() - 40.0 / BAUD;
                }
            }
            State::Chars | State::Bcs(_) => {
                let b = if self.invert { b ^ 1 } else { b };
                self.cur |= b << self.nbit;
                self.nbit += 1;
                if self.nbit < 8 {
                    return;
                }
                let c = self.cur;
                self.nbit = 0;
                self.cur = 0;
                self.char(c, out);
            }
        }
    }

    fn char(&mut self, c: u8, out: &mut Vec<DataEvent>) {
        match self.state {
            State::Chars => {
                self.msg.push(c);
                let k = c & 0x7F;
                if self.msg.len() >= 12 && (k == ETX || k == ETB) {
                    self.state = State::Bcs(0);
                } else if self.msg.len() >= MAX_CHARS {
                    self.note_fail("ETX not found".into(), 0);
                    self.state = State::Hunt;
                    self.sr = 0;
                }
            }
            State::Bcs(i) => {
                self.bcs_bytes[i as usize] = c;
                if i == 0 {
                    self.state = State::Bcs(1);
                } else {
                    self.message(out);
                    self.state = State::Hunt;
                    self.sr = 0;
                }
            }
            State::Hunt => {}
        }
    }

    fn note_fail(&mut self, why: String, parity: u32) {
        if self.fail.is_none() {
            self.fail = Some((why, parity));
        }
    }

    fn message(&mut self, out: &mut Vec<DataEvent>) {
        let mut crc = bcs(&self.msg);
        for &b in &self.bcs_bytes {
            crc ^= b as u16;
            for _ in 0..8 {
                crc = if crc & 1 != 0 { (crc >> 1) ^ 0x8408 } else { crc >> 1 };
            }
        }
        let parity = self.msg.iter().filter(|&&c| c.count_ones() % 2 == 0).count() as u32;
        if crc != 0 {
            self.note_fail(format!("bad checksum (BCS), {} characters with bad parity out of {}", parity, self.msg.len()), parity);
            return;
        }
        let n = self.msg.len();
        let more = self.msg[n - 1] & 0x7F == ETB;
        match AcarsMessage::parse_fields(&self.msg[..n - 1], more) {
            Some(m) => {
                self.stats.valid += 1;
                let t1 = self.now();
                self.book.valid(self.msg_t, t1);
                let text = format!("ACARS {} [valid BCS, bad parity in {} characters]", m.text(), m.parity_errors);
                out.push(DataEvent { time: self.msg_t, system: DataSystem::Acars, check: Check::Valid { corrected: 0 }, message: Message::Acars(m), text });
            }
            None => self.note_fail("valid BCS but fields not ACARS".into(), parity),
        }
    }

    fn settle(&mut self, out: &mut Vec<DataEvent>, end: bool) {
        for b in self.closed.drain(..) {
            self.book.closed(b);
            self.pending_fail.push((b.start, self.fail.take()));
        }
        let now = if end { f64::INFINITY } else { self.now() };
        let mut failed = Vec::new();
        self.book.expire(now, |b| failed.push(b));
        for b in failed {
            let f = self.pending_fail.iter().find(|p| p.0 == b.start).and_then(|p| p.1.clone());
            // Without a sync, only bursts that could be an ACARS message
            // are reported: clearly over the noise, 0.1 to 2 s long.
            let dur = b.end - b.start;
            if f.is_none() && (b.peak_db < 10.0 || !(0.1..=2.0).contains(&dur)) {
                continue;
            }
            self.stats.failed += 1;
            let reason = f.map(|f| f.0).unwrap_or_else(|| "sync (+* SYN SYN SOH) not found".into());
            out.push(DataEvent {
                time: b.start,
                system: DataSystem::Acars,
                check: Check::Failed,
                message: Message::Undecoded { reason: reason.clone(), detail: String::new() },
                text: format!("ACARS: burst of {:.2} s at +{:.0} dB not decoded ({reason})", b.end - b.start, b.peak_db),
            });
        }
        let keep = self.now() - 5.0;
        self.pending_fail.retain(|p| p.0 >= keep && !end);
    }
}

impl DataDecoder for AcarsDecoder {
    fn system(&self) -> DataSystem {
        DataSystem::Acars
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
mod tests {
    use super::*;
    use crate::data::testutil::Rng;

    /// Octets of a whole message from `+` to DEL (pre-key not included).
    fn message(reg: &str, label: &str, block: u8, text: &str, flip: Option<usize>) -> Vec<u8> {
        let mut body = vec![with_parity(b'2')];
        body.extend(format!("{reg:.>7}").bytes().map(with_parity));
        body.push(with_parity(0x15));
        body.extend(label.bytes().map(with_parity));
        body.push(with_parity(block));
        body.push(with_parity(STX));
        body.extend(text.bytes().map(with_parity));
        body.push(with_parity(ETX));
        let c = bcs(&body);
        let mut m = vec![0xAB, 0x2A, 0x16, 0x16, 0x01];
        m.extend(&body);
        m.extend([c as u8, (c >> 8) as u8, 0xFF]);
        if let Some(bit) = flip {
            // A bit of the body (after SOH).
            m[5 + bit / 8] ^= 1 << (bit % 8);
        }
        m
    }

    struct Air {
        fs: f64,
        offset_hz: f64,
        ppm: f64,
        /// Eb/N0 of the AM signal (carrier power included in Eb), dB.
        ebn0_db: Option<f64>,
        seed: u64,
    }

    /// AM (depth 0.8) with the MSK audio: pre-key of 128 equal bits, then
    /// the octets LSB first; 1200 Hz where the data bit changes.
    fn modulate(air: &Air, msgs: &[Vec<u8>]) -> Vec<Complex32> {
        let fs = air.fs;
        let bit_len = fs / (BAUD * (1.0 + air.ppm * 1e-6));
        let gap = (0.4 * fs) as usize;
        let mut x = vec![Complex32::new(0.0, 0.0); gap];
        let mut rng = Rng(air.seed | 1);
        let (mut aph, mut cph) = (0.0f64, 0.0f64);
        for m in msgs {
            let mut bits = vec![1u8; 128];
            for &o in m {
                for k in 0..8 {
                    bits.push((o >> k) & 1);
                }
            }
            let mut prev = 1u8;
            let mut t = 0.0f64;
            for &b in &bits {
                let f = if b == prev { 2400.0 } else { 1200.0 };
                prev = b;
                while t < bit_len {
                    aph += 2.0 * PI * f / fs;
                    cph += 2.0 * PI * air.offset_hz / fs;
                    let a = 1.0 + 0.8 * aph.sin();
                    x.push(Complex32::new((a * cph.cos()) as f32, (a * cph.sin()) as f32));
                    t += 1.0;
                }
                t -= bit_len;
            }
            x.extend(std::iter::repeat_n(Complex32::new(0.0, 0.0), gap));
        }
        if let Some(e) = air.ebn0_db {
            // Mean power of the AM signal: 1 + 0.8^2 / 2.
            let n0 = 1.32 / BAUD / 10f64.powf(e / 10.0);
            let sigma = (n0 * fs / 2.0).sqrt();
            for v in x.iter_mut() {
                *v += Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32);
            }
        }
        x
    }

    fn run(fs: f64, x: &[Complex32]) -> (Vec<DataEvent>, DataStats) {
        let mut d = AcarsDecoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(3001) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        (ev, d.stats())
    }

    fn valid(ev: &[DataEvent]) -> Vec<&AcarsMessage> {
        ev.iter()
            .filter_map(|e| match (&e.check, &e.message) {
                (Check::Valid { .. }, Message::Acars(m)) => Some(m),
                _ => None,
            })
            .collect()
    }

    fn sample() -> Vec<Vec<u8>> {
        vec![message("OE-IXB", "5V", b'1', "S23A3V04BX", None), message("I-ABCD", "H1", b'2', "M01AAZ0123#DFB POS N45396 E009107", None)]
    }

    fn check_sample(ev: &[DataEvent]) {
        let v = valid(ev);
        assert_eq!(v.len(), 2, "{ev:#?}");
        assert_eq!((v[0].registration.as_str(), v[0].label.as_str(), v[0].block_id), (".OE-IXB", "5V", '1'));
        assert_eq!((v[0].msg_no.as_deref(), v[0].flight.as_deref()), (Some("S23A"), Some("3V04BX")));
        assert_eq!(v[1].text, "#DFB POS N45396 E009107");
        assert!(v.iter().all(|m| m.parity_errors == 0 && !m.more));
    }

    #[test]
    fn bcs_of_recorded_message() {
        // Received on 131.725 MHz: mode G, .OE-IXB, NAK, 5V, block 1.
        let body = [0xC7, 0xAE, 0x4F, 0x45, 0xAD, 0x49, 0x58, 0xC2, 0x15, 0xB5, 0xD6, 0x31, 0x02, 0xD3, 0x32, 0xB3, 0xC1, 0xB3, 0xD6, 0xB0, 0x34, 0xC2, 0x58, 0x83];
        assert_eq!(bcs(&body), 0xFA5F);
        let m = AcarsMessage::parse_fields(&body[..body.len() - 1], false).expect("fields");
        assert_eq!(m.registration, ".OE-IXB");
        assert_eq!(m.text(), "mode G registration OE-IXB label 5V block 1 message S23A flight 3V04BX");
    }

    #[test]
    fn clean_round_trip_and_rates() {
        for fs in [CHANNEL_RATE, 24_000.0, 50_000.0, 125_000.0] {
            let a = Air { fs, offset_hz: 0.0, ppm: 0.0, ebn0_db: None, seed: 1 };
            let (ev, st) = run(fs, &modulate(&a, &sample()));
            check_sample(&ev);
            assert_eq!(st.failed, 0, "{fs}");
        }
    }

    #[test]
    fn noise_offset_clock() {
        for (off, ppm) in [(2_000.0, 100.0), (-2_000.0, -100.0)] {
            let a = Air { fs: CHANNEL_RATE, offset_hz: off, ppm, ebn0_db: Some(EBN0_TEST_DB), seed: 7 };
            let (ev, _) = run(CHANNEL_RATE, &modulate(&a, &sample()));
            check_sample(&ev);
        }
    }

    /// Eb/N0 (carrier included) of the noise test: AM detection of a
    /// 0.8-deep tone needs about 12 dB C/N in the +-6 kHz channel filter,
    /// i.e. 12 + 10 log10(12000 / 2400) = 19 dB.
    const EBN0_TEST_DB: f64 = 19.0;

    #[test]
    fn corrupted_bit_fails_and_shows_nothing() {
        let msgs = vec![message("I-ABCD", "H1", b'2', "M01AAZ0123#DFB POS N45396 E009107", Some(8 * 14 + 3))];
        let a = Air { fs: CHANNEL_RATE, offset_hz: 0.0, ppm: 0.0, ebn0_db: None, seed: 1 };
        let (ev, st) = run(CHANNEL_RATE, &modulate(&a, &msgs));
        assert!(valid(&ev).is_empty(), "{ev:#?}");
        assert_eq!(st.failed, 1, "{ev:#?}");
        assert!(ev[0].text.contains("not decoded") && !ev[0].text.contains("POS"), "{}", ev[0].text);
    }

    #[test]
    fn noise_alone_gives_nothing() {
        let mut rng = Rng(3);
        let x: Vec<Complex32> = (0..(CHANNEL_RATE as usize * 20)).map(|_| Complex32::new(rng.gauss() as f32, rng.gauss() as f32)).collect();
        let (ev, _) = run(CHANNEL_RATE, &x);
        assert!(valid(&ev).is_empty());
    }
}
