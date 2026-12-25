//! Meteor-M weather satellites: the LRPT picture transmission at 137 MHz.
//!
//! Raw I/Q in (any rate the program uses, the nominal frequency at a given
//! offset from the centre), events out: a pass starts with the first
//! picture packet out of a frame that passed Reed-Solomon (never before),
//! pieces of strips (channel, row, column, points), state changes, the end
//! of a pass after 120 s without a good frame. The variant (QPSK / OQPSK,
//! differential coding, the interleaved mode at 80,000 symbols/s) is found
//! by the receiver; once frames decode it is kept until they stop for a
//! while. The result does not depend on how the input is cut: after the
//! first stage everything runs in fixed blocks at absolute positions.
//!
//! `consts` holds every number of the format; `front` the first stage,
//! `demod` carrier search and tracking, `sync` markers, de-interleaver,
//! frame sync and the Viterbi decoder, `packet` Reed-Solomon, packets and
//! strips, `jpeg` the picture data, `image` the picture of a pass, `synth`
//! a test transmitter.

pub mod consts;
pub mod demod;
pub mod front;
pub mod image;
pub mod jpeg;
pub mod packet;
pub mod rs;
pub mod sync;
pub mod synth;
pub mod viterbi;

#[cfg(test)]
mod tests;

use num_complex::Complex32;

use consts::*;
use demod::{Demod, Hypothesis, Modulation, Search};
use image::PIECE_POINTS;
use jpeg::Jpeg;
use packet::{FrameDecoder, FrameResult, Packets, Placer};
use sync::{Deinterleaver, FrameBits, FrameSync};

/// Samples of the first stage's output per processing block.
const BLOCK: usize = 2048;
/// A variant tried this long without frames (s), then the next one.
const TRY_S: f64 = 3.0;
/// The variant found is kept this long without good frames (s); the
/// interleaved mode's frames come about 18 s after the signal.
const KEEP_S: f64 = 10.0;
const KEEP_INTERLEAVED_S: f64 = 40.0;
/// Search results in a row without a line before the carrier is dropped.
const CARRIER_MISSES: u32 = 3;
/// A carrier found this far from the loop's frequency moves the loop (Hz).
const RETUNE_HZ: f64 = 30.0;

/// The variant being received, as the reports name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModeInfo {
    pub modulation: Modulation,
    pub interleaved: bool,
    /// Known once frames decode.
    pub differential: Option<bool>,
}

impl ModeInfo {
    pub fn symbol_rate(&self) -> u32 {
        if self.interleaved {
            SYMBOL_RATE_INTERLEAVED as u32
        } else {
            SYMBOL_RATE as u32
        }
    }
}

/// State of the receiver.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Status {
    /// A carrier is held (the search found one recently).
    pub carrier: bool,
    /// Frame sync held (interleaved mode: markers held).
    pub locked: bool,
    pub mode: Option<ModeInfo>,
    /// Carrier minus nominal frequency (Hz), while a carrier is held.
    pub offset_hz: Option<f64>,
    /// Signal quality of the recent good frames (%).
    pub quality_pct: Option<f64>,
    pub frames_good: u64,
    pub frames_bad: u64,
    /// Frames missing between good ones (from the frame counter).
    pub frames_lost: u64,
    /// Stream time of the last good frame (s).
    pub last_good_s: Option<f64>,
    /// Stream time (s).
    pub now_s: f64,
}

/// What happens, in stream order.
#[derive(Clone, Debug)]
pub enum MeteorEvent {
    PassStarted { time_s: f64 },
    /// A piece of a strip: channel 0..5 (picture channels 1..6), first row
    /// (a multiple of 8), first column (a multiple of 112), 8 x 112 points.
    Piece { channel: u8, row: usize, col: usize, points: Box<[u8; PIECE_POINTS]> },
    /// No good frame for 120 s (or `end_pass`).
    PassEnded { time_s: f64 },
    State(Status),
}

/// Figures of the pass in progress (or the last one).
#[derive(Clone, Debug, Default)]
pub struct PassStats {
    pub mode: Option<ModeInfo>,
    pub apids: Vec<u16>,
    pub frames_good: u64,
    pub frames_bad: u64,
    pub frames_lost: u64,
    pub offset_first_hz: Option<f64>,
    pub offset_last_hz: Option<f64>,
    pub quality_sum: f64,
    pub quality_n: u64,
    pub first_s: f64,
    pub last_s: f64,
    pub strip_period_ms: Option<i64>,
}

impl PassStats {
    pub fn quality_pct(&self) -> Option<f64> {
        (self.quality_n > 0).then(|| self.quality_sum / self.quality_n as f64)
    }
}

struct Chain {
    deint: Option<Deinterleaver>,
    fs: FrameSync,
}

impl Chain {
    fn new(interleaved: bool) -> Chain {
        Chain { deint: interleaved.then(Deinterleaver::new), fs: FrameSync::new() }
    }

    fn locked(&self) -> bool {
        match &self.deint {
            Some(d) => d.locked(),
            None => self.fs.locked(),
        }
    }

    fn unlock(&mut self) {
        if let Some(d) = self.deint.as_mut() {
            d.unlock();
        }
        self.fs.unlock();
    }

    fn push(&mut self, a: i8, b: i8, out: &mut Vec<FrameBits>) {
        match self.deint.as_mut() {
            Some(d) => d.push_pair(a, b, &mut self.fs, out),
            None => self.fs.push_pair(a, b, out),
        }
    }

    fn heap_bytes(&self) -> usize {
        self.fs.heap_bytes() + self.deint.as_ref().map_or(0, |d| d.heap_bytes())
    }
}

/// Configuration: input rate and where the nominal frequency lies from the
/// centre of the input.
#[derive(Clone, Copy, Debug)]
pub struct MeteorConfig {
    pub rate: f64,
    pub offset_hz: f64,
}

pub struct MeteorDecoder {
    cfg: MeteorConfig,
    front: front::Front,
    demod: Demod,
    chain: Chain,
    fbuf: Vec<Complex32>,
    soft: Vec<[i8; 2]>,
    searches: Vec<Search>,
    frames: Vec<FrameBits>,
    fdec: FrameDecoder,
    jpeg: Jpeg,
    packets: Packets,
    placer: Placer,
    /// Front samples processed, and the stream time they stand for.
    n2: u64,
    t0: f64,
    now: f64,
    confirmed: bool,
    trial_t: f64,
    carrier_misses: u32,
    last_frame: Option<(u64, u64)>,
    last_counter: Option<u32>,
    differential: Option<bool>,
    quality: Option<f64>,
    status: Status,
    pass: Option<PassStats>,
    last_pass: Option<PassStats>,
    apids: u64,
    peak_heap: usize,
    pending: Vec<MeteorEvent>,
}

impl MeteorDecoder {
    pub fn new(cfg: MeteorConfig) -> MeteorDecoder {
        let front = front::Front::new(cfg.rate, cfg.offset_hz);
        let fs2 = front.out_rate();
        let search = SEARCH_HZ + (front.mix_hz() - cfg.offset_hz).abs() + 500.0;
        let demod = Demod::new(fs2, search);
        let chain = Chain::new(demod.hypothesis().interleaved);
        MeteorDecoder {
            cfg,
            front,
            demod,
            chain,
            fbuf: Vec::with_capacity(2 * BLOCK + 65536),
            soft: Vec::with_capacity(BLOCK),
            searches: Vec::new(),
            frames: Vec::new(),
            fdec: FrameDecoder::new(),
            jpeg: Jpeg::new(),
            packets: Packets::new(),
            placer: Placer::default(),
            n2: 0,
            t0: 0.0,
            now: 0.0,
            confirmed: false,
            trial_t: 0.0,
            carrier_misses: 0,
            last_frame: None,
            last_counter: None,
            differential: None,
            quality: None,
            status: Status::default(),
            pass: None,
            last_pass: None,
            apids: 0,
            peak_heap: 0,
            pending: Vec::new(),
        }
    }

    pub fn config(&self) -> MeteorConfig {
        self.cfg
    }

    pub fn status(&self) -> Status {
        self.status
    }

    /// Figures of the pass in progress.
    pub fn pass(&self) -> Option<&PassStats> {
        self.pass.as_ref()
    }

    /// Figures of the pass that ended last.
    pub fn last_pass(&self) -> Option<&PassStats> {
        self.last_pass.as_ref()
    }

    /// Stream time (s).
    pub fn now_s(&self) -> f64 {
        self.now
    }

    /// Largest memory held so far (bytes, decoder only).
    pub fn peak_heap_bytes(&self) -> usize {
        self.peak_heap.max(self.heap_bytes())
    }

    fn heap_bytes(&self) -> usize {
        self.front.heap_bytes() + self.demod.heap_bytes() + self.chain.heap_bytes() + self.fbuf.capacity() * 8 + 64 * 1024
    }

    /// A hole in the stream: the sync is looked for again; the picture goes on.
    pub fn resync(&mut self) {
        self.chain.unlock();
        self.packets.break_stream();
        self.fbuf.clear();
    }

    /// New rate or centre: the receiver starts again, the picture goes on.
    pub fn retune(&mut self, cfg: MeteorConfig) {
        let now = self.now;
        self.cfg = cfg;
        self.front = front::Front::new(cfg.rate, cfg.offset_hz);
        let search = SEARCH_HZ + (self.front.mix_hz() - cfg.offset_hz).abs() + 500.0;
        let h = self.demod.hypothesis();
        self.demod = Demod::new(self.front.out_rate(), search);
        self.demod.set_hypothesis(h);
        self.chain = Chain::new(h.interleaved);
        self.packets.break_stream();
        self.fbuf.clear();
        self.n2 = 0;
        self.t0 = now;
    }

    /// Ends the pass in progress (the dial left, the recording started again).
    pub fn end_pass(&mut self, out: &mut Vec<MeteorEvent>) {
        if let Some(p) = self.pass.take() {
            self.last_pass = Some(p);
            out.push(MeteorEvent::PassEnded { time_s: self.now });
        }
        self.placer = Placer::default();
        self.packets.break_stream();
        self.apids = 0;
    }

    /// Interleaved i8 I/Q in.
    pub fn process_iq(&mut self, iq: &[i8], out: &mut Vec<MeteorEvent>) {
        self.front.process(iq, &mut self.fbuf);
        let fbuf = std::mem::take(&mut self.fbuf);
        let mut at = 0;
        while fbuf.len() - at >= BLOCK {
            self.block(&fbuf[at..at + BLOCK], out);
            at += BLOCK;
        }
        self.fbuf = fbuf;
        self.fbuf.drain(..at);
        let h = self.heap_bytes();
        if h > self.peak_heap {
            self.peak_heap = h;
        }
    }

    fn block(&mut self, block: &[Complex32], out: &mut Vec<MeteorEvent>) {
        let fs2 = self.front.out_rate();
        self.now = self.t0 + self.n2 as f64 / fs2;
        self.soft.clear();
        self.searches.clear();
        self.demod.process(block, &mut self.soft, &mut self.searches);
        let searches = std::mem::take(&mut self.searches);
        for s in &searches {
            self.on_search(s);
        }
        self.searches = searches;
        self.frames.clear();
        for &[a, b] in self.soft.iter() {
            self.chain.push(a, b, &mut self.frames);
        }
        let frames = std::mem::take(&mut self.frames);
        for f in &frames {
            self.on_frame(f, out);
        }
        self.frames = frames;
        out.append(&mut self.pending);
        self.n2 += block.len() as u64;
        self.now = self.t0 + self.n2 as f64 / fs2;
        let locked = self.chain.locked();
        self.demod.set_searching(!locked);
        let keep = if self.demod.hypothesis().interleaved { KEEP_INTERLEAVED_S } else { KEEP_S };
        let last_good = self.status.last_good_s.unwrap_or(f64::NEG_INFINITY);
        if self.confirmed && self.now - last_good > keep {
            self.confirmed = false;
            self.trial_t = self.now;
        }
        if !self.confirmed && !locked && self.demod.carrier_on() && self.now - self.trial_t > TRY_S {
            // No frames with this variant: the next one.
            let cur = Hypothesis::ALL.iter().position(|&h| h == self.demod.hypothesis()).unwrap_or(0);
            self.set_hypothesis(Hypothesis::ALL[(cur + 1) % Hypothesis::ALL.len()]);
            self.trial_t = self.now;
        }
        if self.pass.is_some() && self.now - last_good > PASS_END_S {
            self.end_pass(out);
        }
        self.update_status(out);
    }

    fn set_hypothesis(&mut self, h: Hypothesis) {
        if h != self.demod.hypothesis() {
            self.demod.set_hypothesis(h);
            self.chain = Chain::new(h.interleaved);
            self.differential = None;
        }
    }

    fn on_search(&mut self, s: &Search) {
        match s.offset_hz {
            Some(off) => {
                self.carrier_misses = 0;
                let was_on = self.demod.carrier_on();
                if !was_on || off.abs() > RETUNE_HZ {
                    let f = self.demod.freq_hz() + off;
                    self.demod.set_freq_hz(f);
                }
                if !self.confirmed {
                    if let Some(b) = s.best() {
                        if b != self.demod.hypothesis() {
                            self.set_hypothesis(b);
                            self.trial_t = self.now;
                        }
                    }
                    if !was_on {
                        self.trial_t = self.now;
                    }
                }
            }
            None => {
                self.carrier_misses += 1;
                if self.carrier_misses >= CARRIER_MISSES && !self.chain.locked() && self.demod.carrier_on() {
                    self.demod.drop_carrier();
                }
            }
        }
    }

    fn offset_now(&self) -> f64 {
        self.front.mix_hz() - self.cfg.offset_hz + self.demod.freq_hz()
    }

    fn on_frame(&mut self, f: &FrameBits, out: &mut Vec<MeteorEvent>) {
        let slot = match self.last_frame {
            Some((s0, slot0)) => slot0 + ((f.start as f64 - s0 as f64) / CADU_CODED_BITS as f64).round().max(1.0) as u64,
            None => 0,
        };
        self.last_frame = Some((f.start, slot));
        let mut body = [0u8; FRAME_BODY];
        body.copy_from_slice(&f.bytes[4..]);
        match self.fdec.decode(&mut body) {
            FrameResult::Good { counter, .. } => {
                self.confirmed = true;
                self.differential = Some(f.variant.diff);
                let ber = if f.compared > 0 { f.corrected as f64 / f.compared as f64 } else { 0.0 };
                let q = (100.0 * (1.0 - ber / QUALITY_ZERO_BER)).clamp(0.0, 100.0);
                self.quality = Some(match self.quality {
                    Some(old) => old + (q - old) * 0.2,
                    None => q,
                });
                self.status.frames_good += 1;
                self.status.last_good_s = Some(self.now);
                if let Some(c) = self.last_counter {
                    let d = (counter.wrapping_sub(c)) & 0xFF_FFFF;
                    if d > 1 && d < 100_000 {
                        self.status.frames_lost += (d - 1) as u64;
                        if let Some(p) = self.pass.as_mut() {
                            p.frames_lost += (d - 1) as u64;
                        }
                    }
                }
                self.last_counter = Some(counter);
                let offset = self.offset_now();
                let mode = self.mode_info();
                if let Some(p) = self.pass.as_mut() {
                    p.frames_good += 1;
                    p.offset_last_hz = Some(offset);
                    p.quality_sum += q;
                    p.quality_n += 1;
                    p.last_s = self.now;
                    p.mode = mode;
                }
                let mut pieces: Vec<(u16, u16, i64, Vec<u8>)> = Vec::new();
                self.packets.frame(&body[..VCDU_BYTES], slot, &mut |p| {
                    if p.apid == APID_TELEMETRY || (APID_FIRST_CHANNEL..APID_FIRST_CHANNEL + CHANNELS as u16).contains(&p.apid) {
                        pieces.push((p.apid, p.counter, p.time_ms, p.body.to_vec()));
                    }
                });
                for (apid, counter, time_ms, body) in pieces {
                    self.on_packet(apid, counter, time_ms, &body, q, offset, out);
                }
            }
            FrameResult::Bad => {
                // Counted only when its sync word was there (a frame found
                // and dropped, not a place read after the signal went).
                if f.sync_seen {
                    self.status.frames_bad += 1;
                    if let Some(p) = self.pass.as_mut() {
                        p.frames_bad += 1;
                    }
                }
                self.packets.break_stream();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_packet(&mut self, apid: u16, counter: u16, time_ms: i64, body: &[u8], q: f64, offset: f64, out: &mut Vec<MeteorEvent>) {
        let picture = apid != APID_TELEMETRY;
        if self.pass.is_none() {
            if !picture {
                return;
            }
            self.placer = Placer::default();
            self.apids = 0;
            self.pass = Some(PassStats {
                mode: self.mode_info(),
                frames_good: 1,
                offset_first_hz: Some(offset),
                offset_last_hz: Some(offset),
                quality_sum: q,
                quality_n: 1,
                first_s: self.now,
                last_s: self.now,
                ..Default::default()
            });
            out.push(MeteorEvent::PassStarted { time_s: self.now });
        }
        let strip = self.placer.place(apid, counter, time_ms);
        if let Some(p) = self.pass.as_mut() {
            p.strip_period_ms = self.placer.period_ms();
        }
        if !picture || body.len() < PICTURE_HEADER || strip < 0 {
            return;
        }
        let mcu = body[0] as usize;
        let qf = body[5];
        if !mcu.is_multiple_of(MCUS_PER_PACKET) || mcu / MCUS_PER_PACKET >= PACKETS_PER_STRIP {
            return;
        }
        let mut points = Box::new([0u8; PIECE_POINTS]);
        if !self.jpeg.decode(&body[PICTURE_HEADER..], qf, &mut points) {
            return;
        }
        let ch = (apid - APID_FIRST_CHANNEL) as usize;
        if self.apids & (1 << ch) == 0 {
            self.apids |= 1 << ch;
            if let Some(p) = self.pass.as_mut() {
                p.apids = (0..CHANNELS).filter(|&c| self.apids & (1 << c) != 0).map(|c| APID_FIRST_CHANNEL + c as u16).collect();
            }
        }
        out.push(MeteorEvent::Piece { channel: ch as u8, row: strip as usize * STRIP_ROWS, col: mcu * 8, points });
    }

    fn mode_info(&self) -> Option<ModeInfo> {
        let h = self.demod.hypothesis();
        (self.demod.carrier_on() || self.confirmed).then_some(ModeInfo { modulation: h.modulation, interleaved: h.interleaved, differential: self.differential })
    }

    fn update_status(&mut self, out: &mut Vec<MeteorEvent>) {
        let carrier = self.demod.carrier_on();
        let s = Status {
            carrier,
            locked: self.chain.locked(),
            mode: self.mode_info(),
            offset_hz: carrier.then(|| self.offset_now()),
            quality_pct: self.quality,
            now_s: self.now,
            ..self.status
        };
        let changed = s.carrier != self.status.carrier || s.locked != self.status.locked || s.mode != self.status.mode;
        self.status = s;
        if changed {
            out.push(MeteorEvent::State(s));
        }
    }
}
