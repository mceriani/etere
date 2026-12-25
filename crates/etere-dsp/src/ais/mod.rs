//! AIS (ship Automatic Identification System) on 161.975 and 162.025 MHz:
//! GMSK 9600 bit/s (BT 0.4, modulation index 0.5, deviation +-2400 Hz),
//! NRZI (a level change is a 0), HDLC framing (24-bit 0101 training, flag
//! 0x7E, bit stuffing, X.25 FCS, flag), bytes sent least significant bit
//! first; message fields most significant bit first on the de-stuffed
//! bytes ([`msg`]).
//!
//! # Method
//!
//! Complex baseband (any rate 48-400 kHz; [`CHANNEL_RATE`] is the digital
//! worker's channel) -> channel filter +-8 kHz (decimated to >= 60 kHz when
//! the input is faster; wide enough for +-2 kHz of frequency offset) ->
//! FM discriminator normalised to the deviation -> moving average over
//! [`POST_BITS`] of a bit -> slicers with their own DPLL bit clock, NRZI
//! decoder and HDLC deframer ([`crate::data`]):
//! * threshold = mean of the last 16 bits: the frequency offset of the
//!   transmitter (and of the receiver) is the discriminator's DC, and the
//!   0101 training (NRZI: two bits up, two down) averages to exactly it.
//!   This slicer also finds the starts of the transmissions: 14 training
//!   bits (at most one wrong), and the end of the training with the start
//!   flag ("01010101" + 0x7E, then the mean of the 16 bits before the
//!   flag is the offset);
//! * threshold = midpoint of a peak / valley tracker.
//!
//! Each start runs a burst demodulator ([`coherent`], three at most at the
//! same time) on the channel samples from 20 bits before: shift by the
//! measured offset, narrow filter, bit timing / residual frequency /
//! phase from the first 32 bits, coherent MSK detection with a phase loop.
//! On the synthetic signal this gains about 6 dB over the slicers alone
//! (decoded fraction at Eb/N0 14 dB: 98 % against 44 %).
//!
//! A frame counts only with a valid FCS, a whole number of bytes and a
//! length that fits its type. Copies of the same frame (several slicers and
//! demodulators) are reported once. A burst of energy that gave no valid
//! frame is counted (and listed, when AIS is chosen by hand) as not
//! decoded, without content.

mod coherent;
pub mod msg;
pub mod synth;

use coherent::Coherent;

use crate::data::{crc16_x25, fcs_ok, Burst, BurstBook, BurstGate, Check, DataDecoder, DataEvent, DataStats, DataSystem, Hdlc, HdlcEvent, Message};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use msg::AisMessage;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Design channel rate (Hz): the digital worker's channel. Accepted: 48 kHz
/// to 400 kHz.
pub const CHANNEL_RATE: f64 = 72_000.0;
pub const BAUD: f64 = 9600.0;
/// The two AIS channels, Hz.
pub const CHANNELS_HZ: [f64; 2] = [161_975_000.0, 162_025_000.0];
/// Half a channel: a tuned frequency this close to an AIS channel is on it.
pub const CHANNEL_HALF_HZ: f64 = 12_500.0;
/// Length of the post-detection moving average, in bits.
const POST_BITS: f64 = 1.0;
/// Window of the running mean (DC) of the first slicer, bits.
const DC_BITS: f64 = 16.0;
/// Shortest frame: a 72-bit message (type 10) and the FCS.
const MIN_BITS: usize = 72 + 16;
/// Longest frame: five slots of data and the FCS.
const MAX_BYTES: usize = 160;
/// Burst demodulators.
const UNITS: usize = 3;

/// True when `hz` is within half a channel of an AIS channel.
pub fn on_channel(hz: f64) -> bool {
    CHANNELS_HZ.iter().any(|c| (hz - c).abs() <= CHANNEL_HALF_HZ)
}

/// Demodulator settings (the defaults are the measured best; the tests
/// sweep them).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    pub post_bits: f64,
    pub pre_cut_hz: f64,
    pub pre_trans_hz: f64,
    pub inertia_frame: f32,
    pub inertia_search: f32,
    /// Burst demodulator: narrow filter, phase loop gains.
    pub coh_cut_hz: f64,
    pub coh_trans_hz: f64,
    pub coh_alpha: f32,
    pub coh_beta: f32,
    /// Run the envelope slicer too.
    pub env_slicer: bool,
    /// Also start a burst demodulator on the training alone.
    pub train_trigger: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params { post_bits: POST_BITS, pre_cut_hz: 8_000.0, pre_trans_hz: 5_000.0, inertia_frame: 0.75, inertia_search: 0.5, coh_cut_hz: 6_000.0, coh_trans_hz: 4_000.0, coh_alpha: 0.2, coh_beta: 0.01, env_slicer: true, train_trigger: true }
    }
}

struct Slicer {
    phase: f32,
    prev_d: f32,
    last_raw: u8,
    /// The last decoded bits, newest in bit 0.
    hist: u32,
    hdlc: Hdlc,
}

#[derive(Default, Clone, Copy)]
struct BurstDiag {
    starts: u32,
    candidates: u32,
}

pub struct AisDecoder {
    fs_in: f64,
    fs: f64,
    chan: FirStage,
    tmp: Vec<f32>,
    prev: Complex32,
    disc_k: f32,
    post: Vec<f32>,
    post_pos: usize,
    post_sum: f32,
    dc: Vec<f32>,
    dc_pos: usize,
    dc_sum: f32,
    /// Running mean history, one value per sample (8 bits and a little more).
    mean_hist: Vec<f32>,
    mh_pos: usize,
    back8: usize,
    env: (f32, f32),
    env_attack: f32,
    env_decay: f32,
    step: f32,
    slicers: [Slicer; 2],
    gate: BurstGate,
    book: BurstBook,
    diag: BurstDiag,
    n: u64,
    recent: Vec<(f64, u16, usize)>,
    stats: DataStats,
    closed: Vec<Burst>,
    pending_diag: Vec<(f64, BurstDiag)>,
    /// Recomputes the running sums now and then (float drift).
    resum: u32,
    p: Params,
    /// History of channel samples for the burst demodulators.
    whist: Vec<Complex32>,
    wpos: usize,
    coh: [Coherent; UNITS],
    /// Start order of the demodulators (newest last).
    coh_age: [u64; UNITS],
    coh_starts: u64,
    /// Bit count of slicer 0 at the last start on the training.
    train_at: u64,
    slicer_bits: u64,
    /// A start asked by slicer 0: the frequency offset (deviation units).
    start_req: Option<f32>,
}

impl AisDecoder {
    pub fn new(sample_rate: f64) -> Self {
        Self::with_params(sample_rate, Params::default())
    }

    pub(crate) fn with_params(sample_rate: f64, p: Params) -> Self {
        let fs_in = sample_rate.clamp(48_000.0, 400_000.0);
        let d = (fs_in / 60_000.0).floor().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let mut chan = FirStage::new(d, 4096);
        chan.set_real_taps(&lowpass(p.pre_cut_hz / fs_in, kaiser_taps(50.0, p.pre_trans_hz / fs_in), 50.0));
        let spb = fs / BAUD;
        let lp = (p.post_bits * spb).round().max(1.0) as usize;
        let ldc = (DC_BITS * spb).round() as usize;
        let back8 = (8.0 * spb).round() as usize;
        let mkc = || Coherent::new(fs, p.coh_cut_hz, p.coh_trans_hz, MAX_BYTES, MIN_BITS, p.coh_alpha, p.coh_beta);
        let coh_len = (kaiser_taps(50.0, p.coh_trans_hz / fs) | 1) + 2;
        let mk = || Slicer { phase: 0.0, prev_d: 0.0, last_raw: 0, hist: 0, hdlc: Hdlc::new(MAX_BYTES, MIN_BITS) };
        AisDecoder {
            fs_in,
            fs,
            chan,
            tmp: Vec::with_capacity(8192),
            prev: Complex32::new(1.0, 0.0),
            disc_k: (fs / (2.0 * PI) / (BAUD / 4.0)) as f32,
            post: vec![0.0; lp],
            post_pos: 0,
            post_sum: 0.0,
            dc: vec![0.0; ldc],
            dc_pos: 0,
            dc_sum: 0.0,
            mean_hist: vec![0.0; back8 + 1],
            mh_pos: 0,
            back8,
            env: (0.0, 0.0),
            env_attack: 0.5,
            env_decay: (BAUD / 32.0 / fs) as f32,
            step: (BAUD / fs) as f32,
            slicers: [mk(), mk()],
            gate: BurstGate::new(fs, 0.002, 6.0, 0.012, 0.004),
            book: BurstBook::new(0.1, 0.03),
            diag: BurstDiag::default(),
            n: 0,
            recent: Vec::with_capacity(16),
            stats: DataStats::default(),
            closed: Vec::with_capacity(4),
            pending_diag: Vec::with_capacity(8),
            resum: 0,
            p,
            whist: vec![Complex32::new(0.0, 0.0); (22.0 * spb) as usize + coh_len],
            wpos: 0,
            coh: [mkc(), mkc(), mkc()],
            coh_age: [0; UNITS],
            coh_starts: 0,
            train_at: 0,
            slicer_bits: 0,
            start_req: None,
        }
    }

    pub fn work_rate(&self) -> f64 {
        self.fs
    }

    /// Heap held by the decoder, bytes (approximate).
    pub fn heap_bytes(&self) -> usize {
        4 * (self.tmp.capacity() + self.post.len() + self.dc.len() + self.mean_hist.len()) + 4 * (MAX_BYTES + 1) + self.chan.taps() * 16 + 8 * self.whist.len() + self.coh.iter().map(|c| c.heap_bytes() + MAX_BYTES + 1).sum::<usize>()
    }

    fn now(&self) -> f64 {
        self.n as f64 / self.fs
    }

    fn sample(&mut self, c: Complex32, out: &mut Vec<DataEvent>) {
        self.n += 1;
        self.whist[self.wpos] = c;
        self.wpos += 1;
        if self.wpos == self.whist.len() {
            self.wpos = 0;
        }
        for i in 0..UNITS {
            if self.coh[i].active {
                if let Some((bits, whole)) = self.coh[i].push(c) {
                    self.candidate(2 + i, bits, whole, out);
                }
            }
        }
        if let Some(b) = self.gate.push(c.norm_sqr()) {
            self.closed.push(b);
        }
        let f = (c * self.prev.conj()).arg() * self.disc_k;
        self.prev = c;
        // Post-detection moving average.
        self.post_sum += f - self.post[self.post_pos];
        self.post[self.post_pos] = f;
        self.post_pos += 1;
        if self.post_pos == self.post.len() {
            self.post_pos = 0;
        }
        let x = self.post_sum / self.post.len() as f32;
        // Running mean (DC) and its history.
        self.dc_sum += x - self.dc[self.dc_pos];
        self.dc[self.dc_pos] = x;
        self.dc_pos += 1;
        if self.dc_pos == self.dc.len() {
            self.dc_pos = 0;
            self.resum += 1;
            if self.resum >= 64 {
                self.resum = 0;
                self.dc_sum = self.dc.iter().sum();
                self.post_sum = self.post.iter().sum();
            }
        }
        let mean = self.dc_sum / self.dc.len() as f32;
        self.mean_hist[self.mh_pos] = mean;
        self.mh_pos += 1;
        if self.mh_pos == self.mean_hist.len() {
            self.mh_pos = 0;
        }
        // Peak / valley tracker.
        let (mut pk, mut va) = self.env;
        pk += (x - pk) * if x >= pk { self.env_attack } else { self.env_decay };
        va += (x - va) * if x <= va { self.env_attack } else { self.env_decay };
        self.env = (pk, va);
        let ns = if self.p.env_slicer { 2 } else { 1 };
        for k in 0..ns {
            let thr = if k == 0 { mean } else { 0.5 * (pk + va) };
            if let Some((bits, whole)) = self.slicer_step(k, x - thr) {
                self.candidate(k, bits, whole, out);
            }
        }
        if let Some(off) = self.start_req.take() {
            self.start_burst(off, out);
        }
    }

    /// Starts a burst demodulator on the history: an idle one, else the
    /// oldest with no frame open, else the oldest.
    fn start_burst(&mut self, off: f32, out: &mut Vec<DataEvent>) {
        let oldest = |f: &dyn Fn(&Coherent) -> bool| (0..UNITS).filter(|&i| f(&self.coh[i])).min_by_key(|&i| self.coh_age[i]);
        let i = oldest(&|c| !c.active).or_else(|| oldest(&|c| !c.hdlc.in_frame())).or_else(|| oldest(&|_| true)).unwrap_or(0);
        self.coh_starts += 1;
        self.coh_age[i] = self.coh_starts;
        let offset = off as f64 * BAUD / 4.0;
        let len = self.whist.len();
        self.coh[i].start(self.fs, offset, self.n - len as u64);
        for q in 0..len {
            let c = self.whist[(self.wpos + q) % len];
            if let Some((bits, whole)) = self.coh[i].push(c) {
                self.candidate(2 + i, bits, whole, out);
            }
        }
    }

    /// Burst demodulators started so far.
    pub fn bursts_started(&self) -> u64 {
        self.coh_starts
    }

    /// One sample into slicer `k`; returns a frame candidate.
    #[inline]
    fn slicer_step(&mut self, k: usize, d: f32) -> Option<(usize, bool)> {
        let step = self.step;
        let (inf, ins) = (self.p.inertia_frame, self.p.inertia_search);
        let sl = &mut self.slicers[k];
        if (d >= 0.0) != (sl.prev_d >= 0.0) {
            let inertia = if sl.hdlc.in_frame() { inf } else { ins };
            sl.phase *= inertia;
        }
        sl.prev_d = d;
        sl.phase += step;
        if sl.phase < 0.5 {
            return None;
        }
        sl.phase -= 1.0;
        let raw = (d >= 0.0) as u8;
        let bit = (raw == sl.last_raw) as u8;
        sl.last_raw = raw;
        sl.hist = (sl.hist << 1) | bit as u32;
        let ev = sl.hdlc.bit(bit);
        if k == 0 {
            self.slicer_bits += 1;
            // Most of the training (14 bits alternating, at most one
            // wrong), once per 24 bits: a start with the running mean.
            let t = sl.hist & 0x3FFF;
            if self.p.train_trigger
                && self.slicer_bits - self.train_at >= 24
                && ((t ^ 0x1555).count_ones() <= 1 || (t ^ 0x2AAA).count_ones() <= 1)
                && self.n > self.whist.len() as u64
            {
                self.train_at = self.slicer_bits;
                let last = (self.mh_pos + self.mean_hist.len() - 1) % self.mean_hist.len();
                self.start_req = Some(self.mean_hist[last]);
            }
            // End of the training and the start flag: "01010101" then
            // 0x7E in arrival order (at most one training bit wrong).
            let train = ((sl.hist >> 8) & 0xFF) as u8;
            if sl.hist & 0xFF == 0x7E && ((train ^ 0x55).count_ones() <= 1 || (train ^ 0xAA).count_ones() <= 1) {
                // The mean over the training only (8 bits back).
                let i = (self.mh_pos + self.mean_hist.len() - 1 - self.back8) % self.mean_hist.len();
                if self.n > self.whist.len() as u64 {
                    self.start_req = Some(self.mean_hist[i]);
                }
                if self.gate.is_active() {
                    self.diag.starts += 1;
                }
            }
        }
        match ev {
            HdlcEvent::Candidate { bits, whole } => Some((bits, whole)),
            HdlcEvent::None => None,
        }
    }

    /// A frame candidate of slicer `k` (0, 1) or burst demodulator `k - 2`.
    fn candidate(&mut self, k: usize, bits: usize, whole: bool, out: &mut Vec<DataEvent>) {
        let now = self.now();
        let frame = if k < 2 { self.slicers[k].hdlc.frame(bits) } else { self.coh[k - 2].hdlc.frame(bits) };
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
        // Start of the transmission: training, flag, frame, flag.
        let t0 = (now - (bits + 48) as f64 / BAUD).max(0.0);
        self.book.valid(t0, now);
        match AisMessage::parse(body) {
            Some(m) => {
                self.stats.valid += 1;
                let text = format!("AIS: {}", m.text());
                out.push(DataEvent { time: t0, system: DataSystem::Ais, check: Check::Valid { corrected: 0 }, message: Message::Ais(m), text });
            }
            None => {
                self.stats.failed += 1;
                let t = body.first().map_or(0, |b| b >> 2);
                out.push(DataEvent {
                    time: t0,
                    system: DataSystem::Ais,
                    check: Check::Failed,
                    message: Message::Undecoded { reason: "type or length not AIS".into(), detail: format!("{} bytes, type {t}", body.len()) },
                    text: format!("AIS: frame of {} bytes with valid FCS but type {t} or length not AIS: not decoded", body.len()),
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
            // A burst with no AIS training or flag in it is some other
            // signal: not reported (on ACARS voice and data it gave
            // hundreds of lines a minute with AIS forced).
            if d.starts == 0 {
                continue;
            }
            self.stats.failed += 1;
            let reason = if d.candidates > 0 { "bad checksum" } else { "no complete frame" };
            out.push(DataEvent {
                time: b.start,
                system: DataSystem::Ais,
                check: Check::Failed,
                message: Message::Undecoded { reason: reason.into(), detail: format!("starts {}, candidate frames {}", d.starts, d.candidates) },
                text: format!("AIS: burst of {:.0} ms at +{:.0} dB not decoded ({reason})", 1000.0 * (b.end - b.start), b.peak_db),
            });
        }
        let keep = self.now() - 2.0;
        self.pending_diag.retain(|p| p.0 >= keep || end);
    }
}

impl DataDecoder for AisDecoder {
    fn system(&self) -> DataSystem {
        DataSystem::Ais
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
    use super::synth::{amplitude_for, burst_bits, mixed, with_fcs, Gmsk};
    use super::*;
    use crate::nx::synth::Rng;

    /// `n` mixed messages at `ebn0` (None: clean) and offset, 80 ms apart.
    fn air(fs: f64, n: u32, first: u32, ebn0: Option<f64>, offset: f64, seed: u64) -> (Vec<Complex32>, Vec<Vec<u8>>) {
        let sigma = 0.1;
        let a = ebn0.map_or(1.0, |e| amplitude_for(fs, sigma, e));
        let mut g = Gmsk::new(fs, offset, a);
        let mut x = Vec::new();
        let mut msgs = Vec::new();
        g.silence(0.05, &mut x);
        for k in first..first + n {
            let m = mixed(k);
            g.burst(&burst_bits(&with_fcs(&m)), &mut x);
            g.silence(0.08, &mut x);
            msgs.push(m);
        }
        if ebn0.is_some() {
            let mut rng = Rng(seed | 1);
            for v in &mut x {
                let (p, q) = rng.gauss();
                *v += Complex32::new((sigma * p) as f32, (sigma * q) as f32);
            }
        }
        (x, msgs)
    }

    fn run(fs: f64, x: &[Complex32]) -> (Vec<DataEvent>, DataStats) {
        let mut d = AisDecoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(3001) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        (ev, d.stats())
    }

    fn decoded(ev: &[DataEvent], msgs: &[Vec<u8>]) -> usize {
        msgs.iter().filter(|m| ev.iter().any(|e| matches!(&e.message, Message::Ais(a) if &a.raw == *m))).count()
    }

    #[test]
    fn clean_round_trip_all_types_and_rates() {
        for fs in [CHANNEL_RATE, 77_000.0, 83_333.0, 48_000.0, 125_000.0] {
            let (x, msgs) = air(fs, 16, 0, None, 0.0, 1);
            let (ev, st) = run(fs, &x);
            assert_eq!(decoded(&ev, &msgs), 16, "fs {fs}: {:#?}", ev.iter().map(|e| &e.text).collect::<Vec<_>>());
            assert_eq!(st.valid, 16, "fs {fs}");
            assert_eq!(st.failed, 0, "fs {fs}");
        }
    }

    #[test]
    fn offsets_and_noise() {
        for off in [-2_000.0, 0.0, 2_000.0] {
            let (x, msgs) = air(CHANNEL_RATE, 40, 100, Some(14.0), off, 7);
            let (ev, _) = run(CHANNEL_RATE, &x);
            let n = decoded(&ev, &msgs);
            assert!(n >= 36, "offset {off}: {n}/40");
            assert!(ev.iter().filter(|e| e.is_valid()).all(|e| matches!(&e.message, Message::Ais(a) if msgs.contains(&a.raw))));
        }
    }

    #[test]
    #[ignore]
    fn table() {
        for (name, p) in [("with envelope slicer", Params::default()), ("without", Params { env_slicer: false, ..Params::default() })] {
            println!("{name}");
            for ebn0 in [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0] {
                let mut row = Vec::new();
                for off in [-2_000.0, 0.0, 2_000.0] {
                    let (x, msgs) = air(CHANNEL_RATE, 200, 1000, Some(ebn0), off, 11);
                    let mut d = AisDecoder::with_params(CHANNEL_RATE, p);
                    let mut ev = Vec::new();
                    for c in x.chunks(3001) {
                        d.process(c, &mut ev);
                    }
                    d.finish(&mut ev);
                    row.push(format!("{:5.1}", 100.0 * decoded(&ev, &msgs) as f64 / 200.0));
                }
                println!("{ebn0:4.0} dB: {}", row.join(" "));
            }
        }
    }

    #[test]
    fn noise_alone_gives_nothing_valid() {
        let mut rng = Rng(99);
        let x: Vec<Complex32> = (0..(CHANNEL_RATE as usize * 20))
            .map(|_| {
                let (a, b) = rng.gauss();
                Complex32::new(a as f32, b as f32)
            })
            .collect();
        let (ev, _) = run(CHANNEL_RATE, &x);
        assert!(ev.iter().all(|e| !e.is_valid()));
    }

    #[test]
    fn corrupted_frame_shows_nothing() {
        let m = mixed(3);
        let mut f = with_fcs(&m);
        f[5] ^= 0x10;
        let mut g = Gmsk::new(CHANNEL_RATE, 500.0, 1.0);
        let mut x = Vec::new();
        g.silence(0.05, &mut x);
        g.burst(&burst_bits(&f), &mut x);
        g.silence(0.2, &mut x);
        let mut rng = Rng(5);
        for v in &mut x {
            let (p, q) = rng.gauss();
            *v += Complex32::new((0.001 * p) as f32, (0.001 * q) as f32);
        }
        let (ev, st) = run(CHANNEL_RATE, &x);
        assert_eq!(st.valid, 0);
        assert_eq!(st.failed, 1, "{ev:#?}");
        assert!(ev[0].text.contains("bad checksum"), "{}", ev[0].text);
    }

    #[test]
    fn channels() {
        assert!(on_channel(161.975e6) && on_channel(162.0374e6) && on_channel(161.9625e6));
        assert!(!on_channel(162.0e6 + 50_000.0) && !on_channel(161.95e6));
    }
}
