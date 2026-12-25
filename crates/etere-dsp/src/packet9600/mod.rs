//! AX.25 packets at 9600 bit/s (G3RUH), as sent by amateur satellites:
//! FSK with a deviation of about +-3 kHz and Gaussian-like shaping; the
//! bits are AX.25 HDLC (flags 0x7E, bit stuffing, X.25 FCS, bytes least
//! significant bit first), then NRZI (a 0 is a change of level), then the
//! scrambler `sent = bit ^ sent[12 ago] ^ sent[17 ago]`. The receiver
//! undoes it in reverse: descrambler (`bit = got ^ got[12 ago] ^ got[17
//! ago]`), NRZI, HDLC ([`crate::data`]); the polarity of the line does not
//! matter (an inverted line inverts every descrambled bit, NRZI ignores it).
//!
//! # Method
//!
//! Complex baseband (any rate 48-400 kHz; [`CHANNEL_RATE`] is the digital
//! worker's channel) -> frequency shift by the tracked offset (NCO) ->
//! low-pass at [`CUT_HZ`] (decimated to >= 60 kHz when the input is faster)
//! -> FM discriminator -> moving average over [`POST_BITS`] of a bit (both
//! the filter and the average measured best on the test signals: a filter
//! at +-6 kHz and 0.6 bit gain about 3 dB over +-9 kHz and one bit) ->
//! one bit clock (DPLL on the zero crossings) and three slicers deciding
//! one sample before, at and after the bit centre, each with its own
//! descrambler, NRZI decoder and HDLC deframer; a frame found by any of
//! them counts once.
//!
//! The offset of the signal (Doppler of a pass, up to +-12 kHz, drifting up
//! to 400 Hz/s; the transmitter's and the receiver's error) is followed in
//! blocks of [`BLOCK_S`] while a signal is present in the channel:
//! * fine: the mean frequency after the shift (phase of the lag-1
//!   correlation of the filtered channel), a little of it per block;
//! * coarse: the absolute frequency of the signal in the whole channel (the
//!   lag-1 correlation of the input less that of the noise alone, measured
//!   while the channel is quiet), averaged over [`COARSE_BLOCKS`] blocks;
//!   when it is more than [`COARSE_HZ`] away from the shift, the shift jumps
//!   half of the way (the narrow filter would otherwise hide most of a
//!   signal 12 kHz away).
//!
//! Between transmissions the shift stays where it was.
//!
//! A frame counts only with a valid FCS (no bit repairs), a whole number of
//! bytes and an AX.25 address field whose call signs are upper-case
//! letters and digits ([`crate::ax25::Address::well_formed`]): a 16-bit
//! check alone passes on noise now and then. A frame with a valid FCS but
//! another address field is "not decoded" (another format). A burst of
//! energy with a preamble of flags but no valid frame is counted (and
//! listed when the decoder is chosen by hand) as not decoded.

#[cfg(test)]
pub(crate) mod synth;

use crate::ax25::Frame;
use crate::data::{crc16_x25, fcs_ok, hex, Burst, BurstBook, BurstGate, Check, DataDecoder, DataEvent, DataStats, DataSystem, Hdlc, HdlcEvent, Message};
use crate::fir::{lowpass, FirStage};
use num_complex::{Complex32, Complex64};
use std::f64::consts::PI;

/// Design channel rate (Hz): the digital worker's channel. Accepted: 48 kHz
/// to 400 kHz.
pub const CHANNEL_RATE: f64 = 72_000.0;
pub const BAUD: f64 = 9600.0;
/// Low-pass after the shift (-6 dB point), Hz.
const CUT_HZ: f64 = 6_000.0;
/// Length of the low-pass, seconds (65 taps at 72 kHz).
const FILTER_S: f64 = 0.0009;
/// Length of the post-detection moving average, bits.
const POST_BITS: f64 = 0.6;
/// Shortest frame: two addresses, control and FCS.
const MIN_BITS: usize = 17 * 8;
/// Longest frame: 512 bytes and the FCS (and a little more).
const MAX_BYTES: usize = 520;
/// Block of the offset tracker, seconds.
const BLOCK_S: f64 = 0.002;
/// Blocks averaged by the coarse estimate.
const COARSE_BLOCKS: u32 = 8;
/// The coarse estimate moves the shift only beyond this, Hz.
const COARSE_HZ: f64 = 2_500.0;
/// The shift never goes beyond this, Hz.
const MAX_SHIFT_HZ: f64 = 15_000.0;
/// Fine tracking: fraction of the measured residual taken per block.
const FINE_GAIN: f64 = 0.08;
/// A signal is present when the channel's power is this much over its
/// floor (dB), or the filtered channel's by [`PRESENT_NARROW_DB`].
const PRESENT_WIDE_DB: f64 = 1.5;
const PRESENT_NARROW_DB: f64 = 4.0;
/// Slicers: sample offsets from the bit centre.
const SLICERS: usize = 3;
/// DPLL: fraction of the phase error kept at a zero crossing, in a frame
/// and while searching.
const INERTIA_FRAME: f32 = 0.8;
const INERTIA_SEARCH: f32 = 0.6;
/// A burst with fewer consecutive flags than this is not a 9600 packet
/// transmission: not reported.
const MIN_PREAMBLE_FLAGS: u32 = 3;

/// The G3RUH scrambler (transmitter side; the tests and the generator use it).
#[derive(Clone, Copy, Default)]
pub struct Scrambler {
    /// Bits sent, newest in bit 0.
    h: u32,
}

impl Scrambler {
    pub fn bit(&mut self, b: u8) -> u8 {
        let s = (b ^ (self.h >> 11) as u8 ^ (self.h >> 16) as u8) & 1;
        self.h = ((self.h << 1) | s as u32) & 0x1_FFFF;
        s
    }
}

/// The G3RUH descrambler.
#[derive(Clone, Copy, Default)]
pub struct Descrambler {
    /// Bits received, newest in bit 0.
    h: u32,
}

impl Descrambler {
    pub fn bit(&mut self, got: u8) -> u8 {
        let b = (got ^ (self.h >> 11) as u8 ^ (self.h >> 16) as u8) & 1;
        self.h = ((self.h << 1) | (got & 1) as u32) & 0x1_FFFF;
        b
    }
}

struct Slicer {
    desc: Descrambler,
    /// Last descrambled bit (NRZI).
    last: u8,
    hdlc: Hdlc,
}

/// Accumulators of one tracker block.
#[derive(Default, Clone, Copy)]
struct Acc {
    /// Input (before the shift): power and lag-1 correlation sums, samples
    /// (one block of a few hundred samples: f32 is enough).
    pw: f32,
    rw: Complex32,
    nw: u32,
    /// Filtered channel (after the shift): the same.
    pn: f32,
    rn: Complex32,
    nn: u32,
}

#[derive(Default, Clone, Copy)]
struct BurstDiag {
    max_flags: u32,
    candidates: u32,
}

pub struct Packet9600Decoder {
    fs_in: f64,
    fs: f64,
    /// NCO: the shift (Hz), the rotator and its step per input sample.
    shift: f64,
    rot: Complex32,
    rot_step: Complex32,
    mixed: Vec<Complex32>,
    chan: FirStage,
    tmp: Vec<f32>,
    prev_in: Complex32,
    prev_n: Complex32,
    disc_k: f32,
    post: Vec<f32>,
    post_pos: usize,
    post_sum: f32,
    resum: u32,
    /// The last three soft values (newest last).
    xr: [f32; 3],
    phase: f32,
    step: f32,
    prev_x: f32,
    /// The "after the centre" decision waits for the next sample.
    late: bool,
    slicers: [Slicer; SLICERS],
    /// Tracker.
    acc: Acc,
    /// Input samples per tracker block.
    block_in: usize,
    floor_w: f64,
    floor_n: f64,
    floor_rw: Complex64,
    coarse_r: Complex64,
    coarse_p: f64,
    coarse_k: u32,
    present: bool,
    gate: BurstGate,
    book: BurstBook,
    diag: BurstDiag,
    n: u64,
    recent: Vec<(f64, u16, usize)>,
    stats: DataStats,
    closed: Vec<Burst>,
    pending_diag: Vec<(f64, BurstDiag)>,
}

impl Packet9600Decoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs_in = sample_rate.clamp(48_000.0, 400_000.0);
        let d = (fs_in / 60_000.0).floor().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let mut chan = FirStage::new(d, 4096);
        let taps = ((FILTER_S * fs_in).round() as usize) | 1;
        chan.set_real_taps(&lowpass(CUT_HZ / fs_in, taps, 50.0));
        let sps = fs / BAUD;
        let lp = (POST_BITS * sps).round().max(1.0) as usize;
        let mk = || Slicer { desc: Descrambler::default(), last: 0, hdlc: Hdlc::new(MAX_BYTES, MIN_BITS) };
        Packet9600Decoder {
            fs_in,
            fs,
            shift: 0.0,
            rot: Complex32::new(1.0, 0.0),
            rot_step: Complex32::new(1.0, 0.0),
            mixed: Vec::with_capacity(1024),
            chan,
            tmp: Vec::with_capacity(8192),
            prev_in: Complex32::new(0.0, 0.0),
            prev_n: Complex32::new(0.0, 0.0),
            disc_k: (fs / (2.0 * PI) / 3000.0) as f32,
            post: vec![0.0; lp],
            post_pos: 0,
            post_sum: 0.0,
            resum: 0,
            xr: [0.0; 3],
            phase: 0.0,
            step: (BAUD / fs) as f32,
            prev_x: 0.0,
            late: false,
            slicers: [mk(), mk(), mk()],
            acc: Acc::default(),
            block_in: ((BLOCK_S * fs_in).round() as usize).max(16),
            floor_w: f64::NAN,
            floor_n: f64::NAN,
            floor_rw: Complex64::new(0.0, 0.0),
            coarse_r: Complex64::new(0.0, 0.0),
            coarse_p: 0.0,
            coarse_k: 0,
            present: false,
            gate: BurstGate::new(fs, 0.002, 6.0, 0.012, 0.006),
            book: BurstBook::new(0.15, 0.03),
            diag: BurstDiag::default(),
            n: 0,
            recent: Vec::with_capacity(16),
            stats: DataStats::default(),
            closed: Vec::with_capacity(4),
            pending_diag: Vec::with_capacity(8),
        }
    }

    pub fn work_rate(&self) -> f64 {
        self.fs
    }

    /// The offset being followed, Hz.
    pub fn shift_hz(&self) -> f64 {
        self.shift
    }

    fn now(&self) -> f64 {
        self.n as f64 / self.fs
    }

    fn set_shift(&mut self, hz: f64) {
        self.shift = hz.clamp(-MAX_SHIFT_HZ, MAX_SHIFT_HZ);
        let w = -2.0 * PI * self.shift / self.fs_in;
        self.rot_step = Complex32::new(w.cos() as f32, w.sin() as f32);
    }

    /// One block of the tracker: presence, floors, the shift.
    fn track(&mut self) {
        let a = std::mem::take(&mut self.acc);
        if a.nw == 0 || a.nn == 0 {
            return;
        }
        let pw = a.pw as f64 / a.nw as f64;
        let rw = Complex64::new(a.rw.re as f64, a.rw.im as f64) / a.nw as f64;
        let pn = a.pn as f64 / a.nn as f64;
        let rn = Complex64::new(a.rn.re as f64, a.rn.im as f64) / a.nn as f64;
        if self.floor_w.is_nan() {
            self.floor_w = pw;
            self.floor_n = pn;
            self.floor_rw = rw;
        }
        let db = |p: f64, f: f64| 10.0 * ((p + 1e-30) / (f + 1e-30)).log10();
        self.present = db(pw, self.floor_w) > PRESENT_WIDE_DB || db(pn, self.floor_n) > PRESENT_NARROW_DB;
        if !self.present {
            // Floors: fall with ~50 ms, rise with ~10 s.
            let k = |p: f64, f: f64| if p < f { (BLOCK_S / 0.05).min(0.2) } else { BLOCK_S / 10.0 };
            let kw = k(pw, self.floor_w);
            self.floor_w += kw * (pw - self.floor_w);
            self.floor_rw += (rw - self.floor_rw) * kw;
            let kn = k(pn, self.floor_n);
            self.floor_n += kn * (pn - self.floor_n);
            self.coarse_k = 0;
            self.coarse_r = Complex64::new(0.0, 0.0);
            self.coarse_p = 0.0;
            return;
        }
        // Coarse: the signal's absolute frequency in the whole channel.
        self.coarse_r += rw - self.floor_rw;
        self.coarse_p += pw - self.floor_w;
        self.coarse_k += 1;
        let mut moved = false;
        if self.coarse_k >= COARSE_BLOCKS {
            if self.coarse_p > 0.0 && self.coarse_r.norm() > 0.0 {
                let f_abs = self.coarse_r.arg() * self.fs_in / (2.0 * PI);
                let err = f_abs - self.shift;
                if err.abs() > COARSE_HZ {
                    self.set_shift(self.shift + 0.5 * err);
                    moved = true;
                }
            }
            self.coarse_k = 0;
            self.coarse_r = Complex64::new(0.0, 0.0);
            self.coarse_p = 0.0;
        }
        if !moved && rn.norm() > 0.0 {
            let f_res = rn.arg() * self.fs / (2.0 * PI);
            self.set_shift(self.shift + FINE_GAIN * f_res);
        }
    }

    fn sample(&mut self, c: Complex32, out: &mut Vec<DataEvent>) {
        self.n += 1;
        let p = c.norm_sqr();
        if let Some(b) = self.gate.push(p) {
            self.closed.push(b);
        }
        let r = c * self.prev_n.conj();
        self.prev_n = c;
        self.acc.pn += p;
        self.acc.rn += r;
        self.acc.nn += 1;
        let f = crate::demod::fast_atan2(r.im, r.re) * self.disc_k;
        self.post_sum += f - self.post[self.post_pos];
        self.post[self.post_pos] = f;
        self.post_pos += 1;
        if self.post_pos == self.post.len() {
            self.post_pos = 0;
            self.resum += 1;
            if self.resum >= 1024 {
                self.resum = 0;
                self.post_sum = self.post.iter().sum();
            }
        }
        let x = self.post_sum / self.post.len() as f32;
        self.xr = [self.xr[1], self.xr[2], x];
        if self.late {
            self.late = false;
            self.decide(2, self.xr[2], out);
        }
        // Bit clock.
        if (x >= 0.0) != (self.prev_x >= 0.0) {
            let framing = self.slicers.iter().any(|s| s.hdlc.in_frame() || s.hdlc.flag_run > 0);
            self.phase *= if framing { INERTIA_FRAME } else { INERTIA_SEARCH };
        }
        self.prev_x = x;
        self.phase += self.step;
        if self.phase >= 0.5 {
            self.phase -= 1.0;
            // The centre is the newest sample or the one before.
            if self.phase + 0.5 < 0.5 * self.step {
                let (a, b) = (self.xr[1], self.xr[2]);
                self.decide(0, a, out);
                self.decide(1, b, out);
                self.late = true;
            } else {
                let (a, b, cc) = (self.xr[0], self.xr[1], self.xr[2]);
                self.decide(0, a, out);
                self.decide(1, b, out);
                self.decide(2, cc, out);
            }
        }
    }

    /// One decision of slicer `k`.
    fn decide(&mut self, k: usize, x: f32, out: &mut Vec<DataEvent>) {
        let sl = &mut self.slicers[k];
        let d = sl.desc.bit((x >= 0.0) as u8);
        let bit = (d == sl.last) as u8;
        sl.last = d;
        let ev = sl.hdlc.bit(bit);
        if self.gate.is_active() && sl.hdlc.flag_run > self.diag.max_flags {
            self.diag.max_flags = sl.hdlc.flag_run;
        }
        if let HdlcEvent::Candidate { bits, whole } = ev {
            self.candidate(k, bits, whole, out);
        }
    }

    fn candidate(&mut self, k: usize, bits: usize, whole: bool, out: &mut Vec<DataEvent>) {
        let now = self.now();
        let frame = self.slicers[k].hdlc.frame(bits);
        if !(whole && fcs_ok(frame)) {
            if self.gate.is_active() {
                self.diag.candidates += 1;
            }
            return;
        }
        let body = &frame[..frame.len() - 2];
        let fcs = crc16_x25(body);
        self.recent.retain(|r| now - r.0 < 0.1);
        if self.recent.iter().any(|r| r.1 == fcs && r.2 == body.len()) {
            return;
        }
        if self.recent.len() < 16 {
            self.recent.push((now, fcs, body.len()));
        }
        let t0 = (now - (bits + 16) as f64 / BAUD).max(0.0);
        self.book.valid(t0, now);
        let time = self.gate.open_start().filter(|&s| s <= t0 && t0 - s < 1.0).unwrap_or(t0);
        match parse(body) {
            Some(fr) => {
                self.stats.valid += 1;
                let text = format!("{} {}", DataSystem::Packet9600.name(), frame_text(&fr));
                out.push(DataEvent { time, system: DataSystem::Packet9600, check: Check::Valid { corrected: 0 }, message: Message::Ax25(fr), text });
            }
            None => {
                self.stats.failed += 1;
                out.push(DataEvent {
                    time,
                    system: DataSystem::Packet9600,
                    check: Check::Failed,
                    message: Message::Undecoded { reason: "invalid address field".into(), detail: format!("{} bytes", body.len()) },
                    text: format!("{}: frame of {} bytes with valid FCS but addresses not AX.25: not decoded", DataSystem::Packet9600.name(), body.len()),
                });
            }
        }
    }

    fn settle(&mut self, out: &mut Vec<DataEvent>, end: bool) {
        for b in self.closed.drain(..) {
            self.book.closed(b);
            self.pending_diag.push((b.start, self.diag));
            self.diag = BurstDiag::default();
        }
        let now = if end { f64::INFINITY } else { self.now() };
        let mut failed = Vec::new();
        self.book.expire(now, |b| failed.push(b));
        for b in failed {
            let d = self.pending_diag.iter().find(|p| p.0 == b.start).map(|p| p.1).unwrap_or_default();
            // No preamble of flags: some other signal, not reported.
            if d.max_flags < MIN_PREAMBLE_FLAGS {
                continue;
            }
            self.stats.failed += 1;
            let reason = if d.candidates > 0 { "bad checksum" } else { "no complete frame" };
            out.push(DataEvent {
                time: b.start,
                system: DataSystem::Packet9600,
                check: Check::Failed,
                message: Message::Undecoded { reason: reason.into(), detail: format!("{} consecutive flags; candidate frames {}", d.max_flags, d.candidates) },
                text: format!("{}: burst of {:.0} ms at +{:.0} dB not decoded ({reason})", DataSystem::Packet9600.name(), 1000.0 * (b.end - b.start), b.peak_db),
            });
        }
        let keep = self.now() - 3.0;
        self.pending_diag.retain(|p| p.0 >= keep || end);
    }
}

/// An AX.25 frame (bytes without the FCS) with well-formed addresses.
pub fn parse(body: &[u8]) -> Option<Frame> {
    let fr = Frame::parse(body)?;
    let n = 2 + fr.path.len();
    // Every call sign byte is a shifted character (low bit clear).
    let shifted = body[..n * 7].chunks(7).all(|a| a[..6].iter().all(|&c| c & 1 == 0));
    (shifted && fr.dest.well_formed() && fr.source.well_formed() && fr.path.iter().all(|a| a.well_formed())).then_some(fr)
}

/// The row of a frame: as APRS; an information field that is not printable
/// text is shown whole in hexadecimal.
pub fn frame_text(fr: &Frame) -> String {
    let printable = fr.info.iter().all(|&b| (0x20..=0x7E).contains(&b) || b == b'\r' || b == b'\n');
    if printable {
        fr.text()
    } else {
        fr.text_with(&format!("hex {}", hex(&fr.info)))
    }
}

impl DataDecoder for Packet9600Decoder {
    fn system(&self) -> DataSystem {
        DataSystem::Packet9600
    }

    fn sample_rate(&self) -> f64 {
        self.fs_in
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<DataEvent>) {
        let mut tmp = std::mem::take(&mut self.tmp);
        let mut mixed = std::mem::take(&mut self.mixed);
        let mut at = 0;
        while at < x.len() {
            let len = (self.block_in - (self.acc.nw as usize).min(self.block_in - 1)).min(x.len() - at);
            let blk = &x[at..at + len];
            at += len;
            mixed.clear();
            for &c in blk {
                let r = c * self.prev_in.conj();
                self.prev_in = c;
                self.acc.pw += c.norm_sqr();
                self.acc.rw += r;
                self.acc.nw += 1;
                mixed.push(c * self.rot);
                self.rot *= self.rot_step;
            }
            // Keep the rotator on the unit circle.
            let m = self.rot.norm();
            if m > 0.0 {
                self.rot /= m;
            }
            tmp.clear();
            self.chan.process_complex(&mixed, &mut tmp);
            for p in tmp.as_chunks::<2>().0 {
                self.sample(Complex32::new(p[0], p[1]), out);
            }
            if self.acc.nw as usize >= self.block_in {
                self.track();
            }
        }
        self.tmp = tmp;
        self.mixed = mixed;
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
    use super::synth::{frame, Air};
    use super::*;

    fn run(fs: f64, x: &[Complex32]) -> (Vec<DataEvent>, DataStats) {
        let mut d = Packet9600Decoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(3001) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        (ev, d.stats())
    }

    fn decoded(ev: &[DataEvent], sent: &[Vec<u8>]) -> usize {
        sent.iter().filter(|m| ev.iter().any(|e| matches!(&e.message, Message::Ax25(f) if &f.raw == *m))).count()
    }

    #[test]
    fn scrambler_and_its_inverse() {
        let mut s = Scrambler::default();
        let mut d = Descrambler::default();
        let mut x = 0x1234_5678u32;
        let mut ones = 0;
        for i in 0..5000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let b = (x & 1) as u8;
            let got = s.bit(b);
            ones += got as u32;
            assert_eq!(d.bit(got), b, "bit {i}");
        }
        assert!((2000..3000).contains(&ones), "{ones}");
        // A single 1 then zeros: the scrambler keeps sending ones and zeros.
        let mut s = Scrambler::default();
        let n: u32 = std::iter::once(1).chain(std::iter::repeat_n(0, 400)).map(|b| s.bit(b) as u32).sum();
        assert!((100..300).contains(&n), "{n}");
        // An inverted line descrambles to the inverted bits.
        let mut s = Scrambler::default();
        let (mut a, mut b) = (Descrambler::default(), Descrambler::default());
        for i in 0..200u32 {
            let got = s.bit((i * 7 % 3 == 0) as u8);
            let (p, q) = (a.bit(got), b.bit(got ^ 1));
            if i >= 17 {
                assert_eq!(p, q ^ 1);
            }
        }
    }

    #[test]
    fn frame_round_trip_clean_and_offsets() {
        for (fs, off, drift) in [(CHANNEL_RATE, 0.0, 0.0), (83_333.3, 9_000.0, 0.0), (72_670.0, -11_000.0, 0.0), (CHANNEL_RATE, 4_000.0, -400.0), (125_000.0, 0.0, 0.0), (48_000.0, 2_000.0, 0.0)] {
            let mut air = Air::new(fs, off, drift, Some(20.0), 1);
            let sent: Vec<Vec<u8>> = (0..12).map(|i| frame(i, 30 + 7 * i as usize, i % 3 == 0)).collect();
            air.silence(0.3);
            for f in &sent {
                air.burst(f, 40);
                air.silence(0.2);
            }
            let (ev, st) = run(fs, &air.take());
            let n = decoded(&ev, &sent);
            assert!(n >= 11, "fs {fs} offset {off} drift {drift}: {n}/12 {:#?}", ev.iter().map(|e| &e.text).collect::<Vec<_>>());
            assert_eq!(st.valid as usize, n, "fs {fs}");
            assert!(ev.iter().filter(|e| e.is_valid()).all(|e| matches!(&e.message, Message::Ax25(f) if sent.contains(&f.raw))));
        }
    }

    #[test]
    fn long_binary_frame_and_row() {
        let mut air = Air::new(CHANNEL_RATE, 1_000.0, 0.0, Some(25.0), 3);
        let f = frame(7, 490, true);
        assert!(f.len() >= 500 && f.len() <= 512);
        air.silence(0.2);
        air.burst(&f, 20);
        air.silence(0.2);
        let (ev, _) = run(CHANNEL_RATE, &air.take());
        let e = ev.iter().find(|e| e.is_valid()).expect("the frame");
        assert!(e.text.starts_with("AX.25 9600 SAT001-7 > TLM"), "{}", e.text);
        assert!(e.text.contains(": hex 07"), "{}", e.text);
    }

    #[test]
    fn noise_and_carrier_give_nothing_valid() {
        let mut air = Air::new(CHANNEL_RATE, 0.0, 0.0, Some(12.0), 9);
        air.silence(10.0);
        air.carrier(3_000.0, 5.0, 4.0);
        let (ev, _) = run(CHANNEL_RATE, &air.take());
        assert!(ev.iter().all(|e| !e.is_valid()), "{:#?}", ev.iter().map(|e| &e.text).collect::<Vec<_>>());
    }

    #[test]
    fn addresses_must_be_well_formed() {
        let f = frame(1, 20, false);
        assert!(parse(&f).is_some());
        let mut g = f.clone();
        g[8] = b'a' << 1;
        assert!(parse(&g).is_none());
        let mut g = f.clone();
        g[2] |= 1;
        assert!(parse(&g).is_none());
    }
}
