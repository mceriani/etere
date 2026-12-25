//! Shared pieces of the data decoders ([`crate::ax25`], [`crate::vdl2`],
//! [`crate::acars`], [`crate::pocsag`], [`crate::flex`], [`crate::tlm300`], [`crate::ais`], [`crate::packet9600`],
//! [`crate::dsc`]): the uniform decoder interface and
//! event, the HDLC deframer (bit stuffing, flags, FCS), the energy burst gate
//! and a small real FIR.
//!
//! Every decoder takes complex baseband centred on the channel at a rate of
//! its choice (see each module's `CHANNEL_RATE`; any rate in the documented
//! range works) and appends [`DataEvent`]s. A message is reported as decoded
//! only after its checksum passed; a burst of energy that gave nothing valid
//! is reported once as [`Check::Failed`] with the reason, never with content.
//! "cifrato" is written only when a field read with a valid checksum
//! declares it; anything not interpretable is "non decodificato".

use num_complex::Complex32;

/// The data systems decoded here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataSystem {
    Aprs,
    Vdl2,
    Acars,
    Pocsag,
    /// Pagers, the system after POCSAG (see [`crate::flex`]).
    Flex,
    /// Telemetry at 300 Bd (Bell 103 tone pairs, see [`crate::tlm300`]).
    Tlm,
    /// Ship AIS (GMSK 9600 bit/s, see [`crate::ais`]).
    Ais,
    /// AX.25 packets at 9600 bit/s, G3RUH (amateur satellites, see
    /// [`crate::packet9600`]).
    Packet9600,
    /// Calls of ships and coast stations on short wave (see [`crate::dsc`]).
    Dsc,
}

impl DataSystem {
    pub fn name(self) -> &'static str {
        match self {
            DataSystem::Aprs => "APRS",
            DataSystem::Vdl2 => "VDL2",
            DataSystem::Acars => "ACARS",
            DataSystem::Pocsag => "POCSAG",
            DataSystem::Flex => "FLEX",
            DataSystem::Tlm => "Telemetry 300 Bd",
            DataSystem::Ais => "AIS",
            DataSystem::Packet9600 => "AX.25 9600",
            DataSystem::Dsc => "DSC",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "aprs" | "ax25" => Some(DataSystem::Aprs),
            "vdl2" => Some(DataSystem::Vdl2),
            "acars" => Some(DataSystem::Acars),
            "pocsag" => Some(DataSystem::Pocsag),
            "flex" => Some(DataSystem::Flex),
            "tlm" | "telemetry" | "telemisura" => Some(DataSystem::Tlm),
            "ais" => Some(DataSystem::Ais),
            "dsc" => Some(DataSystem::Dsc),
            "packet9600" | "ax25-9600" | "g3ruh" => Some(DataSystem::Packet9600),
            _ => None,
        }
    }

    /// Channel rate the decoder is designed for (Hz). Other rates are accepted
    /// within the module's documented range.
    pub fn channel_rate(self) -> f64 {
        match self {
            DataSystem::Aprs => crate::ax25::CHANNEL_RATE,
            DataSystem::Vdl2 => crate::vdl2::CHANNEL_RATE,
            DataSystem::Acars => crate::acars::CHANNEL_RATE,
            DataSystem::Pocsag => crate::pocsag::CHANNEL_RATE,
            DataSystem::Flex => crate::flex::CHANNEL_RATE,
            DataSystem::Tlm => crate::tlm300::CHANNEL_RATE,
            DataSystem::Ais => crate::ais::CHANNEL_RATE,
            DataSystem::Packet9600 => crate::packet9600::CHANNEL_RATE,
            DataSystem::Dsc => crate::dsc::CHANNEL_RATE,
        }
    }
}

/// Outcome of the integrity check of one message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// Checksum valid; `corrected` = errors corrected by the code (bits,
    /// symbols or bytes, see the module).
    Valid { corrected: u32 },
    /// Demodulated but not valid: nothing of the content is shown.
    Failed,
}

/// The decoded content.
#[derive(Clone, Debug)]
pub enum Message {
    Ax25(crate::ax25::Frame),
    Vdl2(crate::vdl2::Frame),
    Acars(crate::acars::AcarsMessage),
    Pocsag(crate::pocsag::PocsagMessage),
    Flex(crate::flex::FlexMessage),
    Tlm(crate::tlm300::TlmMessage),
    Ais(crate::ais::msg::AisMessage),
    Dsc(Box<crate::dsc::Call>),
    /// A burst that gave nothing valid; `reason` in Italian, `detail` a
    /// diagnostic (counts only, no content).
    Undecoded { reason: String, detail: String },
}

#[derive(Clone, Debug)]
pub struct DataEvent {
    /// Seconds from the start of the stream (start of the burst or frame).
    pub time: f64,
    pub system: DataSystem,
    pub check: Check,
    pub message: Message,
    /// One line in Italian for display.
    pub text: String,
}

impl DataEvent {
    pub fn is_valid(&self) -> bool {
        matches!(self.check, Check::Valid { .. })
    }
}

/// Running counts of a decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DataStats {
    /// Bursts of energy seen in the channel.
    pub bursts: u64,
    /// Messages with a valid checksum.
    pub valid: u64,
    /// Bursts / messages reported as not decoded.
    pub failed: u64,
}

/// Uniform interface of the data decoders (for the "Digitale" tab).
pub trait DataDecoder: Send {
    fn system(&self) -> DataSystem;
    /// Input rate given at construction.
    fn sample_rate(&self) -> f64;
    /// Complex baseband centred on the channel. No allocation in steady
    /// state except for the events themselves.
    fn process(&mut self, x: &[Complex32], out: &mut Vec<DataEvent>);
    /// End of stream: reports pending bursts.
    fn finish(&mut self, out: &mut Vec<DataEvent>);
    fn stats(&self) -> DataStats;
    /// `seconds` of an empty channel went by and are not fed.
    fn idle(&mut self, _seconds: f64, _out: &mut Vec<DataEvent>) {}
    /// Counts of the FLEX receiver that runs on this decoder's samples (see
    /// [`pagers`]).
    fn flex_stats(&self) -> Option<DataStats> {
        None
    }
}

/// POCSAG and FLEX together, one front end for both: the events are of
/// either system.
pub fn pagers(sample_rate: f64) -> Box<dyn DataDecoder> {
    Box::new(crate::pocsag::PocsagDecoder::with_flex(sample_rate))
}

/// Builds the decoder of a system for an input at `sample_rate` Hz.
pub fn decoder(system: DataSystem, sample_rate: f64) -> Box<dyn DataDecoder> {
    match system {
        DataSystem::Aprs => Box::new(crate::ax25::Ax25Decoder::new(sample_rate)),
        DataSystem::Vdl2 => Box::new(crate::vdl2::Vdl2Decoder::new(sample_rate)),
        DataSystem::Acars => Box::new(crate::acars::AcarsDecoder::new(sample_rate)),
        DataSystem::Pocsag => Box::new(crate::pocsag::PocsagDecoder::new(sample_rate)),
        DataSystem::Flex => Box::new(crate::flex::FlexDecoder::new(sample_rate)),
        DataSystem::Tlm => Box::new(crate::tlm300::TlmDecoder::new(sample_rate)),
        DataSystem::Ais => Box::new(crate::ais::AisDecoder::new(sample_rate)),
        DataSystem::Packet9600 => Box::new(crate::packet9600::Packet9600Decoder::new(sample_rate)),
        // The one channel 1.7 kHz above; who knows the dial builds the
        // receiver with it.
        DataSystem::Dsc => Box::new(crate::dsc::DscReceiver::new(sample_rate, 0.0, false)),
    }
}

// ------------------------------------------------------------------ CRC

/// HDLC FCS (CRC-16-CCITT, reflected polynomial 0x8408, init 0xFFFF, final
/// complement), as used by AX.25 and AVLC. Transmitted low byte first.
pub fn crc16_x25(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in data {
        crc ^= b as u16;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0x8408 } else { crc >> 1 };
        }
    }
    !crc
}

/// True when the last two bytes of `frame` are the valid FCS of the rest.
pub fn fcs_ok(frame: &[u8]) -> bool {
    if frame.len() < 3 {
        return false;
    }
    let n = frame.len() - 2;
    let fcs = frame[n] as u16 | (frame[n + 1] as u16) << 8;
    crc16_x25(&frame[..n]) == fcs
}

// ------------------------------------------------------------------ HDLC

/// What one bit did to the deframer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HdlcEvent {
    None,
    /// A flag closed a candidate of `bits` unstuffed bits (>= the minimum);
    /// the bytes are in [`Hdlc::frame`]. `whole` = a multiple of 8 bits.
    Candidate { bits: usize, whole: bool },
}

/// HDLC deframer on unstuffed-to-be bits (LSB first per byte): flags 0x7E,
/// zero deletion after five ones, abort on seven ones.
pub(crate) struct Hdlc {
    ones: u32,
    nbits: usize,
    buf: Vec<u8>,
    max_bytes: usize,
    min_bits: usize,
    synced: bool,
    /// Consecutive back-to-back flags of the current run.
    pub flag_run: u32,
    /// Bits since the last flag (with stuffing), to know if a frame is open.
    pub since_flag: u32,
}

impl Hdlc {
    pub(crate) fn new(max_bytes: usize, min_bits: usize) -> Self {
        Hdlc { ones: 0, nbits: 0, buf: vec![0; max_bytes + 1], max_bytes, min_bits, synced: false, flag_run: 0, since_flag: u32::MAX / 2 }
    }

    /// Back to "waiting for a flag".
    pub(crate) fn reset(&mut self) {
        self.ones = 0;
        self.nbits = 0;
        self.synced = false;
        self.flag_run = 0;
        self.since_flag = u32::MAX / 2;
    }

    pub(crate) fn frame(&self, bits: usize) -> &[u8] {
        &self.buf[..bits / 8]
    }

    /// True while data is being collected after a flag.
    pub(crate) fn in_frame(&self) -> bool {
        self.synced && self.nbits > 0
    }

    #[inline]
    fn push(&mut self, b: u8) {
        if !self.synced {
            return;
        }
        if self.nbits >= self.max_bytes * 8 {
            self.synced = false;
            self.nbits = 0;
            return;
        }
        let i = self.nbits / 8;
        let k = self.nbits % 8;
        if k == 0 {
            self.buf[i] = 0;
        }
        self.buf[i] |= b << k;
        self.nbits += 1;
    }

    pub(crate) fn bit(&mut self, b: u8) -> HdlcEvent {
        self.since_flag = self.since_flag.saturating_add(1);
        if b != 0 {
            self.ones += 1;
            if self.ones >= 7 {
                // Abort / idle: drop the frame.
                self.synced = false;
                self.nbits = 0;
                self.flag_run = 0;
            }
            return HdlcEvent::None;
        }
        let ones = self.ones;
        self.ones = 0;
        match ones {
            0..=4 => {
                for _ in 0..ones {
                    self.push(1);
                }
                self.push(0);
                HdlcEvent::None
            }
            5 => {
                for _ in 0..5 {
                    self.push(1);
                }
                HdlcEvent::None
            }
            6 => {
                // Flag: the leading 0 of the flag was pushed as data.
                let bits = if self.synced { self.nbits.saturating_sub(1) } else { 0 };
                let was = self.synced;
                self.synced = true;
                self.nbits = 0;
                self.since_flag = 0;
                if bits == 0 || !was {
                    self.flag_run += 1;
                    HdlcEvent::None
                } else {
                    self.flag_run = 1;
                    if bits >= self.min_bits {
                        HdlcEvent::Candidate { bits, whole: bits.is_multiple_of(8) }
                    } else {
                        HdlcEvent::None
                    }
                }
            }
            _ => {
                // 0 after an abort: still waiting for a flag.
                HdlcEvent::None
            }
        }
    }
}

// ------------------------------------------------------------------ burst gate

/// One burst of energy, closed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Burst {
    pub start: f64,
    pub end: f64,
    pub peak_db: f32,
}

/// Energy detector on the channel: mean power per block against a floor that
/// follows the quiet channel (falls fast, rises with a ~10 s time constant,
/// frozen during a burst). A burst is >= `min_s` of blocks over the floor
/// by `thr_db`, closed after `hang_s` below.
pub(crate) struct BurstGate {
    block: usize,
    block_s: f64,
    acc: f64,
    n: usize,
    blocks: u64,
    floor: f64,
    thr: f64,
    min_blocks: u64,
    hang_blocks: u64,
    active: bool,
    start: u64,
    last_over: u64,
    peak: f64,
    pub count: u64,
}

impl BurstGate {
    pub(crate) fn new(rate: f64, block_s: f64, thr_db: f64, min_s: f64, hang_s: f64) -> Self {
        let block = (rate * block_s).round().max(1.0) as usize;
        let block_s = block as f64 / rate;
        BurstGate {
            block,
            block_s,
            acc: 0.0,
            n: 0,
            blocks: 0,
            floor: f64::NAN,
            thr: thr_db,
            min_blocks: (min_s / block_s).round().max(1.0) as u64,
            hang_blocks: (hang_s / block_s).round().max(1.0) as u64,
            active: false,
            start: 0,
            last_over: 0,
            peak: 0.0,
            count: 0,
        }
    }

    /// Feeds one power sample; returns a burst when one closes.
    #[inline]
    pub(crate) fn push(&mut self, p: f32) -> Option<Burst> {
        self.acc += p as f64;
        self.n += 1;
        if self.n < self.block {
            return None;
        }
        let db = 10.0 * (self.acc / self.n as f64 + 1e-30).log10();
        self.acc = 0.0;
        self.n = 0;
        let k = self.blocks;
        self.blocks += 1;
        if self.floor.is_nan() {
            self.floor = db;
        }
        let over = db - self.floor;
        let mut closed = None;
        if over > self.thr {
            if !self.active {
                self.active = true;
                self.start = k;
                self.peak = over;
            }
            self.last_over = k;
            self.peak = self.peak.max(over);
        } else if self.active && k - self.last_over >= self.hang_blocks {
            self.active = false;
            if self.last_over + 1 - self.start >= self.min_blocks {
                self.count += 1;
                closed = Some(Burst { start: self.start as f64 * self.block_s, end: (self.last_over + 1) as f64 * self.block_s, peak_db: self.peak as f32 });
            }
        }
        // Blocks under the threshold also move the floor during a burst:
        // a floor that fell onto dips of an irregular noise would otherwise
        // hold a "burst" open for as long as the noise lasts.
        if !self.active || over <= self.thr {
            // Falls with a ~50 ms time constant (not onto single noise
            // dips of short blocks), rises with ~10 s.
            let a = if db < self.floor { (self.block_s / 0.05).min(0.1) } else { (self.block_s / 10.0).min(0.5) };
            self.floor += a * (db - self.floor);
        }
        closed
    }

    /// Closes an open burst at the end of the stream.
    pub(crate) fn finish(&mut self) -> Option<Burst> {
        if self.active {
            self.active = false;
            if self.last_over + 1 - self.start >= self.min_blocks {
                self.count += 1;
                return Some(Burst { start: self.start as f64 * self.block_s, end: (self.last_over + 1) as f64 * self.block_s, peak_db: self.peak as f32 });
            }
        }
        None
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// Start time of the open burst.
    pub(crate) fn open_start(&self) -> Option<f64> {
        self.active.then_some(self.start as f64 * self.block_s)
    }
}

/// Bookkeeping of which bursts gave a valid message, so a burst that gave
/// none is reported once as not decoded after a grace delay.
pub(crate) struct BurstBook {
    pending: Vec<(Burst, bool)>,
    grace: f64,
    margin: f64,
    valid_times: Vec<f64>,
}

impl BurstBook {
    pub(crate) fn new(grace: f64, margin: f64) -> Self {
        BurstBook { pending: Vec::with_capacity(16), grace, margin, valid_times: Vec::with_capacity(64) }
    }

    pub(crate) fn closed(&mut self, b: Burst) {
        let ok = self.valid_times.iter().any(|&t| t >= b.start - self.margin && t <= b.end + self.margin);
        self.pending.push((b, ok));
    }

    /// A valid message spanning `[t0, t1]`.
    pub(crate) fn valid(&mut self, t0: f64, t1: f64) {
        for (b, ok) in &mut self.pending {
            if t1 >= b.start - self.margin && t0 <= b.end + self.margin {
                *ok = true;
            }
        }
        if self.valid_times.len() >= 64 {
            self.valid_times.remove(0);
        }
        self.valid_times.push(t0);
        self.valid_times.push(t1);
    }

    /// Bursts whose grace delay expired at time `now` without a valid message.
    pub(crate) fn expire(&mut self, now: f64, mut f: impl FnMut(Burst)) {
        let grace = self.grace;
        self.pending.retain(|(b, ok)| {
            if now < b.end + grace {
                return true;
            }
            if !*ok {
                f(*b);
            }
            false
        });
        let keep = now - 10.0 * grace - 2.0;
        self.valid_times.retain(|&t| t >= keep);
    }
}

// ------------------------------------------------------------------ real FIR

/// Real FIR on a real stream, one sample at a time (double-written ring, so
/// the window is always one contiguous slice).
pub(crate) struct RealFir {
    taps: Vec<f32>,
    ring: Vec<f32>,
    pos: usize,
}

impl RealFir {
    /// `h[k]` applies to the sample delayed by `k`.
    pub(crate) fn new(h: &[f32]) -> Self {
        let n = h.len().max(1);
        let mut taps: Vec<f32> = h.to_vec();
        taps.reverse();
        RealFir { taps, ring: vec![0.0; 2 * n], pos: 0 }
    }

    #[inline]
    pub(crate) fn push(&mut self, x: f32) -> f32 {
        let n = self.taps.len();
        self.ring[self.pos] = x;
        self.ring[self.pos + n] = x;
        self.pos += 1;
        if self.pos == n {
            self.pos = 0;
        }
        let w = &self.ring[self.pos..self.pos + n];
        w.iter().zip(&self.taps).map(|(a, b)| a * b).sum()
    }
}

/// Band-pass `lo..hi` Hz (Kaiser window, odd length `n`), unity at the centre.
pub(crate) fn bandpass(lo: f64, hi: f64, rate: f64, n: usize, atten_db: f64) -> Vec<f32> {
    let a = crate::fir::lowpass(hi / rate, n, atten_db);
    let b = crate::fir::lowpass(lo / rate, n, atten_db);
    let mut h: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
    let fc = 0.5 * (lo + hi) / rate;
    let mid = (n as f64 - 1.0) / 2.0;
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for (k, &v) in h.iter().enumerate() {
        let p = 2.0 * std::f64::consts::PI * fc * (k as f64 - mid);
        re += v as f64 * p.cos();
        im += v as f64 * p.sin();
    }
    let g = (re * re + im * im).sqrt().max(1e-9);
    for v in &mut h {
        *v = (*v as f64 / g) as f32;
    }
    h
}

/// Printable text of bytes: control characters shown as `<XX>`.
pub fn printable(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len());
    for &b in bytes {
        match b {
            0x20..=0x7E => s.push(b as char),
            b'\r' | b'\n' => s.push('|'),
            _ => s.push_str(&format!("<{b:02X}>")),
        }
    }
    s
}

pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02X}"));
    }
    s
}

#[cfg(test)]
pub(crate) mod testutil {
    //! Deterministic noise for the synthetic tests.
    pub struct Rng(pub u64);
    impl Rng {
        pub fn next_u32(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
        pub fn uniform(&mut self) -> f64 {
            (self.next_u32() as f64 + 0.5) / 4_294_967_296.0
        }
        pub fn gauss(&mut self) -> f64 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_known_value() {
        // CRC-16/X-25 check value of "123456789".
        assert_eq!(crc16_x25(b"123456789"), 0x906E);
    }

    #[test]
    fn hdlc_round_trip_with_stuffing() {
        let payload: Vec<u8> = (0..40u8).map(|i| if i % 3 == 0 { 0xFF } else { i.wrapping_mul(37) }).collect();
        let mut frame = payload.clone();
        let fcs = crc16_x25(&payload);
        frame.push(fcs as u8);
        frame.push((fcs >> 8) as u8);
        let mut bits = Vec::new();
        for _ in 0..4 {
            for k in 0..8 {
                bits.push((0x7E >> k) & 1);
            }
        }
        let mut ones = 0;
        for &b in &frame {
            for k in 0..8 {
                let v = (b >> k) & 1;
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
        for k in 0..8 {
            bits.push((0x7E >> k) & 1);
        }
        let mut h = Hdlc::new(400, 64);
        let mut got = None;
        for b in bits {
            if let HdlcEvent::Candidate { bits, whole } = h.bit(b) {
                assert!(whole);
                got = Some(h.frame(bits).to_vec());
            }
        }
        let got = got.expect("frame");
        assert_eq!(got, frame);
        assert!(fcs_ok(&got));
    }
}
