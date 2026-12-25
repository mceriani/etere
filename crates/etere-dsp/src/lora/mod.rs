//! LoRa (receive only): every channel of a slice of the band, every
//! spreading factor, at the same time.
//!
//! Format: explicit header, SF 7-12, 125 and 250 kHz, rates 4/5 to 4/8.
//!
//! [`LoraReceiver`] takes the slice and the list of channels; [`front`]
//! splits it, [`detect`] finds the preambles, [`packet`] aligns to them
//! and reads the symbols, [`code`] corrects and checks, [`content`] says
//! what the octets are. Only packets whose header checksum and payload CRC
//! are valid come out. Downlinks of a gateway have their chirps inverted
//! and no CRC, and are not looked for.

mod chirp;
mod code;
pub mod content;
mod detect;
mod front;
mod packet;
pub mod synth;

#[cfg(test)]
mod tests;

use chirp::{Tables, SF_MAX, SF_MIN};
use detect::{Detector, Lead, Next, KEEP, KEEP_LEAD};
use front::{Bank, Spike, Tap};
use num_complex::Complex32;
use packet::{Outcome, Reading, Stream};

/// A channel to listen to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    pub hz: f64,
    /// Bandwidth: 125 or 250 kHz.
    pub bw: f64,
}

/// Half the width a channel needs in the slice: half the bandwidth, and a
/// quarter for the offset.
pub const HALF: f64 = 0.75;

/// A packet with valid checks.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    pub channel: Channel,
    /// Start of the preamble and end of the packet, s of the slice.
    pub time_s: f64,
    pub end_s: f64,
    pub sf: u8,
    /// 1-4: rate 4/5-4/8.
    pub cr: u8,
    pub sync: u8,
    /// S/N in the bandwidth, dB.
    pub snr_db: f64,
    pub offset_hz: f64,
    pub octets: Vec<u8>,
}

/// A header with a valid checksum (whatever comes of its packet).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heard {
    pub channel: Channel,
    /// Start of the preamble, and when the header was complete, s.
    pub time_s: f64,
    pub read_s: f64,
    pub sf: u8,
    pub snr_db: f64,
}

/// Counts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Runs of up-chirps; of these with down-chirps after them; headers
    /// read; packets with a valid CRC, a wrong one, none.
    pub leads: u64,
    pub aligned: u64,
    pub headers: u64,
    pub packets: u64,
    pub bad_crc: u64,
    pub no_crc: u64,
}

/// Preambles followed at once on one channel and spreading factor, and
/// packets read on one channel.
const MAX_LEADS: usize = 3;
const MAX_READING: usize = 8;
/// The noise is the quiet quarter of the last this many blocks of this
/// long, s: a packet of another spreading factor is not noise.
const FLOOR_BLOCKS: usize = 128;
const FLOOR_S: f64 = 0.05;
/// A packet waits this long for a copy of itself from another channel, s.
const HOLD_S: f64 = 0.15;
/// Samples moved down in one go.
const SPENT: usize = 32_768;

/// Lowest quarter of the channel's power, over a few seconds.
#[derive(Default)]
struct Floor {
    done: Vec<f32>,
    at: usize,
    sum: f64,
    n: usize,
}

impl Floor {
    fn add(&mut self, x: &[Complex32], block: usize) {
        for x in x.chunks(256) {
            self.sum += x.iter().map(|z| z.norm_sqr()).sum::<f32>() as f64;
            self.n += x.len();
            if self.n >= block {
                let v = (self.sum / self.n as f64) as f32;
                if self.done.len() < FLOOR_BLOCKS {
                    self.done.push(v);
                } else {
                    self.done[self.at] = v;
                    self.at = (self.at + 1) % FLOOR_BLOCKS;
                }
                (self.sum, self.n) = (0.0, 0);
            }
        }
    }

    fn power(&self) -> Option<f64> {
        let mut v = self.done.clone();
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 4).map(|&p| p as f64)
    }
}

struct Line {
    channel: Channel,
    /// Which bank it hangs from.
    wide: bool,
    tap: Tap,
    /// Two samples per chip; `x[0]` is sample `base`.
    x: Vec<Complex32>,
    base: u64,
    /// Samples already in `floor`.
    measured: u64,
    floor: Floor,
    detectors: Vec<Detector>,
    leads: Vec<Lead>,
    reading: Vec<Reading>,
    /// Slice time of sample 0, s.
    t0: f64,
}

/// Work space of all channels.
#[derive(Default)]
struct Work {
    y: Vec<Complex32>,
    p: Vec<f32>,
    found: Vec<Lead>,
}

pub struct LoraReceiver {
    rate: f64,
    centre_hz: f64,
    tables: Tables,
    /// For 125 and for 250 kHz.
    banks: [Option<Bank>; 2],
    lines: Vec<Line>,
    spike: Option<Spike>,
    clean: Vec<Complex32>,
    work: Work,
    /// Packets and headers waiting for a stronger copy.
    held: Vec<Packet>,
    headers: Vec<Heard>,
    /// Slice samples taken.
    fed: u64,
    /// Headers read, for who asks (emptied by them).
    pub heard: Vec<Heard>,
    pub stats: Stats,
}

/// The stronger ones first; of those that are the `same`, only the first.
fn strongest<T: Clone>(v: &mut Vec<T>, snr: impl Fn(&T) -> f64, same: impl Fn(&T, &T) -> bool) {
    v.sort_by(|a, b| snr(b).total_cmp(&snr(a)));
    let mut i = 0;
    while i < v.len() {
        let a = v[i].clone();
        let mut k = 0;
        v.retain(|b| {
            k += 1;
            k - 1 <= i || !same(&a, b)
        });
        i += 1;
    }
}

impl LoraReceiver {
    /// `rate` of the slice, the frequency at its 0 Hz; `dc_hz`: where the
    /// receiver's own spike is, if inside the slice.
    pub fn new(rate: f64, centre_hz: f64, channels: &[Channel], dc_hz: Option<f64>) -> LoraReceiver {
        let mut r = LoraReceiver { rate, centre_hz, tables: Tables::default(), banks: [None, None], lines: Vec::new(), spike: dc_hz.filter(|f| f.abs() < rate / 2.0).map(|f| Spike::new(f, rate)), clean: Vec::new(), work: Work::default(), held: Vec::new(), headers: Vec::new(), fed: 0, heard: Vec::new(), stats: Stats::default() };
        r.set_channels(channels);
        r
    }

    /// Another list of channels: those already there go on undisturbed.
    pub fn set_channels(&mut self, channels: &[Channel]) {
        let is = |a: &Channel, b: &Channel| (a.hz - b.hz).abs() < 0.5 && a.bw == b.bw;
        self.lines.retain(|l| channels.iter().any(|c| is(c, &l.channel)));
        for &c in channels {
            if self.lines.iter().any(|l| is(&c, &l.channel)) {
                continue;
            }
            let wide = c.bw > 200e3;
            let bank = self.banks[wide as usize].get_or_insert_with(|| Bank::new(self.rate, c.bw));
            self.lines.push(Line {
                channel: c,
                wide,
                tap: bank.tap(c.hz - self.centre_hz),
                x: Vec::new(),
                base: 0,
                measured: 0,
                floor: Floor::default(),
                detectors: (SF_MIN..=SF_MAX).map(|sf| Detector::new(sf, 0)).collect(),
                leads: Vec::new(),
                reading: Vec::new(),
                t0: self.fed as f64 / self.rate - bank.delay_s(),
            });
        }
        for (i, b) in self.banks.iter_mut().enumerate() {
            if self.lines.iter().all(|l| l.wide != (i == 1)) {
                *b = None;
            }
        }
        self.lines.sort_by(|a, b| a.channel.hz.total_cmp(&b.channel.hz));
    }

    /// Slice samples in, packets out.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Packet>) {
        let mut clean = std::mem::take(&mut self.clean);
        let x = match &mut self.spike {
            Some(s) => {
                clean.clear();
                s.process(x, &mut clean);
                &clean[..]
            }
            None => x,
        };
        self.fed += x.len() as u64;
        for (i, bank) in self.banks.iter_mut().enumerate() {
            let Some(bank) = bank else { continue };
            let lines = &mut self.lines;
            bank.process(x, |b| {
                for l in lines.iter_mut().filter(|l| l.wide == (i == 1)) {
                    b.pull(&mut l.tap, &mut l.x);
                }
            });
            let noise = bank.noise_hz();
            for l in self.lines.iter_mut().filter(|l| l.wide == (i == 1)) {
                l.run(&mut self.tables, &mut self.work, noise, &mut self.held, &mut self.headers, &mut self.stats);
            }
        }
        self.release(self.fed as f64 / self.rate - HOLD_S, out);
        self.clean = clean;
    }

    /// The end of the signal: what still waits comes out.
    pub fn flush(&mut self, out: &mut Vec<Packet>) {
        let x = vec![Complex32::default(); (0.1 * self.rate) as usize];
        self.process(&x, out);
        self.release(f64::INFINITY, out);
    }

    /// Packets that ended before `until`, without the copies: the same one
    /// at the same time on a neighbouring channel (its edge falls into the
    /// filter), the strongest counts.
    fn release(&mut self, until: f64, out: &mut Vec<Packet>) {
        let near = |sf: u8, c: Channel| 3.0 * (1u32 << sf) as f64 / c.bw;
        if !self.headers.is_empty() {
            strongest(&mut self.headers, |h| h.snr_db, |a, b| a.sf == b.sf && (a.time_s - b.time_s).abs() < near(a.sf, a.channel));
            let heard = &mut self.heard;
            self.headers.retain(|h| {
                let go = h.read_s < until;
                if go {
                    heard.push(*h);
                }
                !go
            });
        }
        if self.held.is_empty() {
            return;
        }
        strongest(&mut self.held, |p| p.snr_db, |a, b| a.octets == b.octets && a.sf == b.sf && (a.end_s - b.end_s).abs() < near(a.sf, a.channel));
        let from = out.len();
        self.held.retain(|p| {
            let go = p.end_s < until;
            if go {
                out.push(p.clone());
            }
            !go
        });
        out[from..].sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        self.stats.packets += (out.len() - from) as u64;
    }

    /// Memory of the receiver, about.
    pub fn memory_bytes(&self) -> usize {
        let lines: usize = self.lines.iter().map(|l| 8 * l.x.capacity() + l.tap.heap_bytes() + l.detectors.iter().map(Detector::heap_bytes).sum::<usize>()).sum();
        self.tables.heap_bytes() + self.banks.iter().flatten().map(Bank::heap_bytes).sum::<usize>() + lines
    }
}

impl Line {
    fn run(&mut self, t: &mut Tables, w: &mut Work, noise_hz: f64, held: &mut Vec<Packet>, heard: &mut Vec<Heard>, st: &mut Stats) {
        let fs = 2.0 * self.channel.bw;
        self.floor.add(&self.x[(self.measured - self.base) as usize..], (FLOOR_S * fs) as usize);
        self.measured = self.base + self.x.len() as u64;
        for d in &mut self.detectors {
            d.run(t, &self.x, self.base, &mut w.y, &mut w.p, &mut w.found);
        }
        st.leads += w.found.len() as u64;
        self.leads.append(&mut w.found);
        let s = Stream { x: &self.x, base: self.base, bw: self.channel.bw, hz: self.channel.hz };
        let mut i = 0;
        while i < self.leads.len() {
            let start = match self.leads[i].follow(t, s.x, s.base, &mut w.y, &mut w.p) {
                Next::Wait => {
                    i += 1;
                    continue;
                }
                Next::Lost => None,
                Next::Start(v) => packet::align(t, s, &v),
            };
            self.leads.remove(i);
            let Some(mut start) = start else { continue };
            // The same preamble found twice.
            let near = t.n(start.sf) as f64 / 4.0;
            if self.reading.iter().any(|r| r.start.sf == start.sf && (r.start.data - start.data).abs() < near) || self.reading.len() >= MAX_READING {
                continue;
            }
            st.aligned += 1;
            if let Some(p) = self.floor.power() {
                start.noise = start.noise.min(p * self.channel.bw / noise_hz);
            }
            self.reading.push(Reading::new(start));
        }
        // Those that wait for samples: not too many, the oldest go.
        for sf in SF_MIN..=SF_MAX {
            let mut over = self.leads.iter().filter(|l| l.sf == sf).count().saturating_sub(MAX_LEADS);
            self.leads.retain(|l| l.sf != sf || over == 0 || {
                over -= 1;
                false
            });
        }
        let mut i = 0;
        while i < self.reading.len() {
            let r = &mut self.reading[i];
            let snr = |r: &Reading| 10.0 * (r.start.signal / r.start.noise.max(1e-30)).max(1e-9).log10();
            match r.read(t, s, &mut w.y, &mut w.p) {
                Outcome::Wait => {
                    i += 1;
                    continue;
                }
                Outcome::Header => {
                    st.headers += 1;
                    heard.push(Heard { channel: self.channel, time_s: self.t0 + r.start.begin / fs, read_s: self.t0 + r.end(t) / fs, sf: r.start.sf as u8, snr_db: snr(r) });
                    continue;
                }
                Outcome::Lost => {}
                Outcome::NoCrc => st.no_crc += 1,
                Outcome::BadCrc => st.bad_crc += 1,
                Outcome::Done(octets) => held.push(Packet {
                    channel: self.channel,
                    time_s: self.t0 + r.start.begin / fs,
                    end_s: self.t0 + r.end(t) / fs,
                    sf: r.start.sf as u8,
                    cr: r.header.map_or(0, |h| h.cr as u8),
                    sync: r.start.sync,
                    snr_db: snr(r),
                    offset_hz: r.start.tuning.bins * self.channel.bw / t.n(r.start.sf) as f64,
                    octets,
                }),
            }
            self.reading.swap_remove(i);
        }
        // What nobody needs any more.
        let mut keep = self.base + self.x.len() as u64;
        for d in &self.detectors {
            keep = keep.min(d.pos.saturating_sub(KEEP * 2 * t.n(d.sf) as u64));
        }
        for l in &self.leads {
            keep = keep.min(l.pos.saturating_sub(KEEP_LEAD * 2 * t.n(l.sf) as u64));
        }
        for r in &self.reading {
            keep = keep.min(r.from(t));
        }
        let spent = keep.saturating_sub(self.base) as usize;
        if spent >= SPENT {
            self.x.drain(..spent);
            self.base = keep;
        }
    }
}
