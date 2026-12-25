//! FLEX pager decoder, the system that followed POCSAG: 1600, 3200 or 6400
//! bit/s on narrow FM, two or four levels, frames of 1.875 s numbered along
//! the hour (128 in a cycle of 4 minutes, 15 cycles).
//!
//! Sources: Recommendation ITU-R M.584-2 annex 2, and the manual of a
//! decoder chip (Texas Instruments TLV5593, chapter 2 and section 3.4).
//! Checked on one real recording at 6400 bit/s (by others); the other three
//! speeds, the numbers of the two-word addresses and the time zone come
//! from paper only.
//!
//! # Method
//!
//! Channel filter and FM discriminator -> [`rx`]: search of Sync 1, exact
//! measure of it, bits of the frame -> [`word`]: code words -> [`page`]:
//! addresses, messages, fragments -> events. In automatic mode the filter and
//! the discriminator are those of the POCSAG decoder ([`crate::pocsag`]),
//! which holds a [`Flex`]; [`FlexDecoder`] is the same receiver with a front
//! end of its own.
//!
//! A page is reported only when its vector, all its words and its check
//! character are good. Messages of the type "secure" are only announced.
//! Frames with the repeat bit (sub-frames sent again later) are announced
//! and not read: their layout is not in the documents at hand.

mod page;
mod rx;
#[cfg(test)]
pub(crate) mod synth;
mod word;

use crate::data::{Burst, BurstBook, BurstGate, Check, DataDecoder, DataEvent, DataStats, DataSystem, Message};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
pub use page::Body;
use page::{Fragments, Info, Page};
use rx::{RawFrame, Rx, FRAME_S};

/// Design channel rate (Hz). Accepted: 24 kHz to 400 kHz.
pub const CHANNEL_RATE: f64 = 48_000.0;

/// Frames in an hour.
const FRAMES: u32 = 15 * 128;
/// The announcement of frames not read is repeated after this long, s.
const REPEATS_S: f64 = 240.0;

/// What a FLEX event says.
#[derive(Clone, Debug, PartialEq)]
pub enum FlexMessage {
    Page {
        /// Pager number (capcode).
        number: u64,
        body: Body,
        /// A piece is missing, or the signature of the whole is wrong.
        incomplete: bool,
        /// Bits per second of the frame.
        rate: u32,
    },
    /// Date, time and zone of the network.
    Network,
    /// Frames with repeated sub-frames, not read.
    Repeats,
}

impl FlexMessage {
    /// One line for a page: `pager 1234567 (text, 6400 bit/s): "HELLO"`.
    fn line(&self) -> String {
        let FlexMessage::Page { number, body, incomplete, rate } = self else { return String::new() };
        let (kind, content) = match body {
            Body::Text(s) => ("text".to_string(), Some(format!("\"{s}\""))),
            Body::Numeric(s) => ("numeric".into(), Some(format!("\"{s}\""))),
            Body::Binary { bits, hex } => (format!("binary, {bits} bits"), Some(hex.clone())),
            Body::Secure { words } => (format!("encrypted message, {words} word{}", if *words == 1 { "" } else { "s" }), None),
            Body::Tone { source, number: None } => (format!("tone only, source {source}"), None),
            Body::Tone { source, number: Some(n) } => (format!("tone only, source {source}, message number {n}"), None),
            Body::Instruction { kind: 0, value } => (format!("instruction: temporary group address {}, frame {}", value >> 7 & 15, value & 127), None),
            Body::Instruction { kind, value } => (format!("instruction of type {kind}, value {value}"), None),
            Body::Roaming => return format!("network address {number} (roaming identifier, {rate} bit/s)"),
        };
        let mark = if *incomplete { ", incomplete" } else { "" };
        let mut s = format!("pager {number} ({kind}, {rate} bit/s{mark})");
        if let Some(c) = content {
            s.push_str(": ");
            s.push_str(&c);
        }
        s
    }
}

/// What the network says of itself, as last received.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Network {
    /// Local identifier, coverage zone.
    id: Option<(u16, u8)>,
    /// Year (0-31, modulo 32), month, day.
    date: Option<(u8, u8, u8)>,
    /// Hour, minute, eighths of a minute.
    time: Option<(u8, u8, u8)>,
    /// Zone code, standard time (not daylight saving), 1/64 minutes to add.
    zone: Option<(u8, bool, u8)>,
}

/// Minutes from GMT of the zone codes (None: reserved).
fn zone_minutes(code: u8) -> Option<i32> {
    Some(match code {
        0..=12 => code as i32 * 60,
        13 => 3 * 60 + 30,
        14 => 4 * 60 + 30,
        15 => 5 * 60 + 30,
        17 => 5 * 60 + 45,
        18 => 6 * 60 + 30,
        19 => 9 * 60 + 30,
        20 => -(3 * 60 + 30),
        21..=31 => (code as i32 - 32) * 60,
        _ => return None,
    })
}

impl Network {
    fn take(&mut self, i: &Info) {
        let v = i.value;
        let bits = |at: u32, n: u32| (v >> at & ((1 << n) - 1)) as u8;
        match i.kind {
            0 => self.id = Some((v >> 5, bits(0, 5))),
            1 if (1..=12).contains(&bits(10, 4)) && bits(5, 5) > 0 => self.date = Some((bits(0, 5), bits(10, 4), bits(5, 5))),
            2 if bits(0, 5) < 24 && bits(5, 6) < 60 => self.time = Some((bits(0, 5), bits(5, 6), bits(11, 3))),
            5 if v >> 1 & 7 == 2 && zone_minutes(bits(4, 5)).is_some() => self.zone = Some((bits(4, 5), bits(9, 1) != 0, bits(11, 3))),
            _ => {}
        }
    }

    /// "local identifier 300, zone 7 · 24 December 2026, 15:30:22 · GMT+01:00";
    /// `year`: the present one (the year is sent modulo 32).
    fn line(&self, year: i32) -> String {
        const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
        let mut p = Vec::new();
        if let Some((id, zone)) = self.id {
            p.push(format!("local identifier {id}, coverage zone {zone}"));
        }
        let mut when = Vec::new();
        if let Some((y, m, d)) = self.date {
            // The latest year that is not in the future.
            let y = 1994 + y as i32 + (year + 1 - 1994 - y as i32).max(0) / 32 * 32;
            when.push(format!("{d} {} {y}", MONTHS[(m as usize).clamp(1, 12) - 1]));
        }
        if let Some((h, m, s)) = self.time {
            let s = s as f64 * 7.5 + self.zone.map_or(0.0, |z| z.2 as f64 * 60.0 / 64.0);
            when.push(format!("{h:02}:{m:02}:{:02}", s as u32));
        }
        if !when.is_empty() {
            p.push(when.join(", "));
        }
        if let Some((z, standard, _)) = self.zone {
            let m = zone_minutes(z).unwrap_or(0);
            let z = if m == 0 { "GMT".to_string() } else { format!("GMT{}{:02}:{:02}", if m < 0 { '-' } else { '+' }, m.abs() / 60, m.abs() % 60) };
            p.push(format!("{z}{}", if standard { "" } else { ", daylight saving time" }));
        }
        p.join(" · ")
    }
}

/// The present year (GMT).
fn this_year() -> i32 {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    1970 + (s as f64 / 31_556_952.0) as i32
}

/// The FLEX receiver on the samples of a channel filter and discriminator.
pub struct Flex {
    rx: Rx,
    fs: f64,
    /// Seconds without a signal, not fed (see [`Flex::idle`]).
    idle_s: f64,
    /// Frames found, start and end in seconds of signal (the last ones).
    spans: Vec<(f64, f64)>,
    /// The last frame read: number in the hour, time (idle included).
    last: Option<(u32, f64)>,
    /// Time by the frame numbers, for the fragments.
    clock: f64,
    /// Bits per second of the last frame.
    rate: u32,
    fragments: Fragments,
    network: Network,
    shown: Network,
    repeats: Option<f64>,
    year: i32,
    stats: DataStats,
    /// Lines for the test scripts, if wanted.
    lines: Option<Vec<String>>,
}

impl Flex {
    /// `fs`: rate of the frequency samples (24 to 48 kHz).
    pub fn new(fs: f64) -> Self {
        Flex {
            rx: Rx::new(fs),
            fs,
            idle_s: 0.0,
            spans: Vec::with_capacity(4),
            last: None,
            clock: 0.0,
            rate: 0,
            fragments: Fragments::default(),
            network: Network::default(),
            shown: Network::default(),
            repeats: None,
            year: this_year(),
            stats: DataStats::default(),
            lines: None,
        }
    }

    pub fn stats(&self) -> DataStats {
        self.stats
    }

    /// A frame with its information word good covers the time `t` (s).
    pub fn covers(&self, t: f64) -> bool {
        self.spans.iter().any(|s| t >= s.0 && t <= s.1)
    }

    /// The last frame found: start and end, s.
    pub fn last_span(&self) -> Option<(f64, f64)> {
        self.spans.last().copied()
    }

    /// Channel samples and their frequency (Hz), without gaps.
    pub fn process(&mut self, z: &[Complex32], f: &[f32], out: &mut Vec<DataEvent>) {
        self.step(Some((z, f)), out);
    }

    fn step(&mut self, x: Option<(&[Complex32], &[f32])>, out: &mut Vec<DataEvent>) {
        let (fs, spans) = (self.fs, &mut self.spans);
        let mut frames = Vec::new();
        let mut begun = |start: f64, _: rx::Mode| {
            if spans.len() >= 4 {
                spans.remove(0);
            }
            spans.push((start / fs, start / fs + FRAME_S));
        };
        match x {
            Some((z, f)) => self.rx.process(z, f, &mut begun, &mut |f| frames.push(f)),
            None => self.rx.flush(&mut begun, &mut |f| frames.push(f)),
        }
        for f in frames {
            self.frame(&f, out);
        }
    }

    /// `seconds` without a signal went by and are not fed: what is begun is
    /// finished, messages waiting for a piece too long are given as they are.
    pub fn idle(&mut self, seconds: f64, out: &mut Vec<DataEvent>) {
        self.idle_s += seconds;
        self.step(None, out);
        if !self.fragments.is_empty() {
            let now = self.clock_now();
            let mut pages = Vec::new();
            self.fragments.expire(now, &mut pages);
            self.pages(pages, self.rx.received() as f64 / self.fs, out);
        }
    }

    /// End of the stream.
    pub fn finish(&mut self, out: &mut Vec<DataEvent>) {
        self.step(None, out);
        let mut pages = Vec::new();
        self.fragments.expire(f64::INFINITY, &mut pages);
        self.pages(pages, self.rx.received() as f64 / self.fs, out);
    }

    /// The clock of the fragments, now.
    fn clock_now(&self) -> f64 {
        let t = self.rx.received() as f64 / self.fs + self.idle_s;
        self.last.map_or(t, |l| self.clock + (t - l.1).max(0.0))
    }

    fn frame(&mut self, f: &RawFrame, out: &mut Vec<DataEvent>) {
        let t = f.start / self.fs;
        let (cycle, number, repeat) = (f.info >> 4 & 15, f.info >> 8 & 127, f.info >> 16 & 1 != 0);
        let rate = f.mode.bit_rate();
        if let Some(l) = &mut self.lines {
            l.push(format!("#flexf;{t:.3};{rate}/{};{cycle};{number}", f.mode.levels));
        }
        // The hour's numbering tells the time even over what was not fed.
        let (at, real) = ((cycle * 128 + number) % FRAMES, t + self.idle_s);
        self.clock = self.last.map_or(real, |(n, l)| self.clock + Fragments::elapsed((real - l).max(0.0), n, at));
        self.last = Some((at, real));
        let mut pages = Vec::new();
        self.fragments.expire(self.clock, &mut pages);
        self.pages(std::mem::take(&mut pages), t, out);
        self.rate = rate;
        if repeat {
            if self.repeats.is_none_or(|r| self.clock - r > REPEATS_S) {
                out.push(event(t, FlexMessage::Repeats, format!("FLEX: frames with repeated parts, not read ({rate} bit/s)")));
            }
            self.repeats = Some(self.clock);
            return;
        }
        self.repeats = None;
        let (mut failed, mut lost) = (0, 0);
        for &p in f.mode.phases() {
            let c = page::phase(&f.words[p]);
            let name = char::from(b'A' + p as u8);
            if let Some(l) = &mut self.lines {
                l.extend(c.info.iter().map(|i| format!("#flexb;{t:.3};{name};{};{:04x}", i.kind, i.value)));
                l.extend(c.found.iter().map(|m| format!("#flexm;{t:.3};{name};{}", m.machine())));
            }
            for i in c.info.iter().filter(|i| i.trusted()) {
                self.network.take(i);
            }
            for m in c.found {
                match m {
                    page::Found::Page(p, _) => pages.push(p),
                    page::Found::Fragment(m) => self.fragments.push(m, self.clock, &mut pages),
                }
            }
            failed += c.failed;
            lost += c.lost as usize;
        }
        self.pages(pages, t, out);
        if self.network != self.shown {
            self.shown = self.network;
            out.push(event(t, FlexMessage::Network, format!("FLEX network: {}", self.network.line(self.year))));
        }
        for (n, what) in [(failed, "message"), (lost, "phase")] {
            if n > 0 {
                self.stats.failed += n as u64;
                let s = if n == 1 { "" } else { "s" };
                out.push(DataEvent {
                    time: t,
                    system: DataSystem::Flex,
                    check: Check::Failed,
                    message: Message::Undecoded { reason: "bad checksum".into(), detail: format!("{n} {what}{s}") },
                    text: format!("FLEX: {n} {what}{s} of frame {number} not decoded (bad checksum, {rate} bit/s)"),
                });
            }
        }
    }

    /// Pages as events.
    fn pages(&mut self, pages: Vec<Page>, t: f64, out: &mut Vec<DataEvent>) {
        for p in pages {
            self.stats.valid += 1;
            let m = FlexMessage::Page { number: p.number, body: p.body, incomplete: p.incomplete, rate: self.rate };
            let line = format!("FLEX {}", m.line());
            out.push(event(t, m, line));
        }
    }
}

fn event(time: f64, m: FlexMessage, text: String) -> DataEvent {
    DataEvent { time, system: DataSystem::Flex, check: Check::Valid { corrected: 0 }, message: Message::Flex(m), text }
}

/// The FLEX receiver with a front end of its own.
pub struct FlexDecoder {
    fs_in: f64,
    fs: f64,
    chan: FirStage,
    tmp: Vec<f32>,
    samples: Vec<Complex32>,
    freq: Vec<f32>,
    prev: Complex32,
    /// Delay of the channel filter, s (taken off the times).
    delay: f64,
    n: u64,
    flex: Flex,
    gate: BurstGate,
    book: BurstBook,
    failed: u64,
}

impl FlexDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs_in = sample_rate.clamp(24_000.0, 400_000.0);
        let d = (fs_in / 24_000.0).floor().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let taps = channel_taps(fs_in);
        // The mean over one sample step before each output, and the filter.
        let delay = ((taps.len() - 1) as f64 / 2.0 + d as f64) / fs_in;
        let mut chan = FirStage::new(d, 4096);
        chan.set_real_taps(&taps);
        FlexDecoder {
            fs_in,
            fs,
            chan,
            tmp: Vec::with_capacity(8192),
            samples: Vec::with_capacity(4096),
            freq: Vec::with_capacity(4096),
            prev: Complex32::new(1.0, 0.0),
            delay,
            n: 0,
            flex: Flex::new(fs),
            gate: BurstGate::new(fs, 0.01, 6.0, 0.1, 0.1),
            book: BurstBook::new(0.5, 0.3),
            failed: 0,
        }
    }

    /// Lines for the test scripts (`#flexf`, `#flexb`, `#flexm`), kept from
    /// here on.
    pub fn set_lines(&mut self) {
        self.flex.lines = Some(Vec::new());
    }

    /// The lines since the last call.
    pub fn take_lines(&mut self) -> Vec<String> {
        self.flex.lines.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Runs `f` on the receiver and settles times and bursts.
    fn with(&mut self, out: &mut Vec<DataEvent>, f: impl FnOnce(&mut Flex, &mut Vec<DataEvent>)) {
        let first = out.len();
        let before = self.flex.last_span();
        f(&mut self.flex, out);
        for e in &mut out[first..] {
            e.time = (e.time - self.delay).max(0.0);
        }
        if let Some((a, b)) = self.flex.last_span().filter(|_| self.flex.last_span() != before) {
            self.book.valid(a, b);
        }
    }

    fn settle(&mut self, now: f64, out: &mut Vec<DataEvent>) {
        let failed = &mut self.failed;
        self.book.expire(now, |b| {
            *failed += 1;
            out.push(DataEvent {
                time: b.start,
                system: DataSystem::Flex,
                check: Check::Failed,
                message: Message::Undecoded { reason: "sync word not found".into(), detail: String::new() },
                text: format!("FLEX: burst of {:.2} s at +{:.0} dB not decoded (sync word not found)", b.end - b.start, b.peak_db),
            });
        });
    }
}

/// The channel filter, the one of [`crate::pocsag`].
fn channel_taps(fs: f64) -> Vec<f32> {
    lowpass(9_500.0 / fs, kaiser_taps(50.0, 4_000.0 / fs), 50.0)
}

impl DataDecoder for FlexDecoder {
    fn system(&self) -> DataSystem {
        DataSystem::Flex
    }

    fn sample_rate(&self) -> f64 {
        self.fs_in
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<DataEvent>) {
        let mut tmp = std::mem::take(&mut self.tmp);
        let k = (self.fs / (2.0 * std::f64::consts::PI)) as f32;
        for blk in x.chunks(4096) {
            tmp.clear();
            self.freq.clear();
            self.samples.clear();
            self.chan.process_complex(blk, &mut tmp);
            for p in tmp.as_chunks::<2>().0 {
                let c = Complex32::new(p[0], p[1]);
                self.n += 1;
                let burst: Option<Burst> = self.gate.push(c.norm_sqr());
                if let Some(b) = burst {
                    self.book.closed(b);
                }
                self.freq.push((c * self.prev.conj()).arg() * k);
                self.samples.push(c);
                self.prev = c;
            }
            let (z, f) = (std::mem::take(&mut self.samples), std::mem::take(&mut self.freq));
            self.with(out, |r, out| r.process(&z, &f, out));
            (self.samples, self.freq) = (z, f);
        }
        self.tmp = tmp;
        self.settle(self.n as f64 / self.fs, out);
    }

    fn idle(&mut self, seconds: f64, out: &mut Vec<DataEvent>) {
        self.with(out, |r, out| r.idle(seconds, out));
    }

    fn finish(&mut self, out: &mut Vec<DataEvent>) {
        self.with(out, |r, out| r.finish(out));
        if let Some(b) = self.gate.finish() {
            self.book.closed(b);
        }
        self.settle(f64::INFINITY, out);
    }

    fn stats(&self) -> DataStats {
        let s = self.flex.stats();
        DataStats { bursts: self.gate.count, valid: s.valid, failed: s.failed + self.failed }
    }
}

#[cfg(test)]
mod tests;
