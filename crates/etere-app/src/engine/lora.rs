//! LoRa on 433 and 868 MHz: the engine's side ([`etere_dsp::lora`] does the
//! decoding).
//!
//! Packets are rare, so the usual channels near the dial are decoded at the
//! same time as the dial's own. They come from a second DDC on the raw IQ
//! ([`Slicer`], on the DSP thread); the decoding is the worker's. What the
//! window shows is in [`super::lorarows`].
//!
//! Where it runs ([`active`]): with Decoding on Automatic and the dial in
//! 433.05-434.79 or 868-870 MHz, beside everything else that runs there;
//! the setting "LoRa" runs only it, anywhere.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use etere_dsp::ism::tuned as ism_tuned;
use etere_dsp::lora::{Channel, LoraReceiver, Packet, Stats, HALF};
use etere_dsp::{Complex32, Ddc, Mode};

use super::digital::{DigitalSetting, DigitalShared};
use super::hfdl::local_offset_s;
use super::lorarows::{packet_line, row_lines, Link, Rows};

/// The channels known to carry LoRa: the amateurs' APRS, the three every
/// LoRaWAN device has, and the wide one at high power.
pub const KNOWN: [Channel; 6] = [
    Channel { hz: 433.775e6, bw: 125e3 },
    Channel { hz: 433.9e6, bw: 125e3 },
    Channel { hz: 868.1e6, bw: 125e3 },
    Channel { hz: 868.3e6, bw: 125e3 },
    Channel { hz: 868.5e6, bw: 125e3 },
    Channel { hz: 869.525e6, bw: 250e3 },
];
/// Known channels listened to: this far from the dial, Hz, and how many.
const GROUP_HZ: f64 = 350_000.0;
const GROUP_MAX: usize = 4;
/// The dial's own frequency is one more channel unless a known one is this
/// close, Hz.
const OWN_HZ: f64 = 40_000.0;
/// The dial is on a known channel within this, Hz.
const NEAR_HZ: f64 = 10_000.0;
/// Share of the received band used (its edges are filtered off).
const BAND_PASS: f64 = 0.46;
/// Share of the slice's rate kept free of aliases on either side, and how
/// free: what is left spreads over every bin like noise.
const SLICE_PASS: f64 = 0.36;
const SLICE_ATTEN_DB: f64 = 46.0;
/// The receiver works on batches of this much, s.
const BATCH_S: f64 = 0.1;
/// A jump of the sample clock larger than this, s: samples were lost.
const RESYNC_S: f64 = 0.5;

/// LoRa runs (see the module documentation).
pub fn active(setting: DigitalSetting, mode: Mode, tuned_hz: f64) -> bool {
    match setting {
        DigitalSetting::Lora => mode != Mode::Wfm,
        DigitalSetting::Auto => mode != Mode::Wfm && ism_tuned::in_band(tuned_hz),
        _ => false,
    }
}

/// The dial is on a known channel.
fn on_known(tuned_hz: f64) -> bool {
    KNOWN.iter().any(|c| (c.hz - tuned_hz).abs() <= NEAR_HZ)
}

/// The known channels inside a received band.
pub fn known_inside(centre_hz: f64, rate: f64) -> impl Iterator<Item = Channel> {
    KNOWN.into_iter().filter(move |c| (c.hz - centre_hz).abs() + 0.5 * c.bw <= BAND_PASS * rate)
}

/// The channels decoded together with the dial here: the nearest known
/// ones, and the dial's own frequency.
fn group(tuned_hz: f64, centre_hz: f64, rate: f64) -> Vec<Channel> {
    let far = |c: &Channel| (c.hz - tuned_hz).abs();
    let mut v: Vec<Channel> = known_inside(centre_hz, rate).filter(|c| far(c) <= GROUP_HZ).collect();
    v.sort_by(|a, b| far(a).total_cmp(&far(b)));
    v.truncate(GROUP_MAX);
    if v.first().is_none_or(|c| far(c) > OWN_HZ) {
        v.push(Channel { hz: tuned_hz.round(), bw: 125e3 });
    }
    v.sort_by(|a, b| a.hz.total_cmp(&b.hz));
    v
}

/// A cut of the raw IQ that holds some channels.
pub struct Cut {
    ddc: Ddc,
    rate: u32,
    centre: u64,
    /// Frequency at its 0 Hz.
    pub at: f64,
}

impl Cut {
    /// Edges of the channels, Hz.
    fn edges(channels: &[Channel]) -> (f64, f64) {
        let lo = channels.iter().map(|c| c.hz - HALF * c.bw).fold(f64::INFINITY, f64::min);
        let hi = channels.iter().map(|c| c.hz + HALF * c.bw).fold(f64::NEG_INFINITY, f64::max);
        (lo, hi)
    }

    pub fn new(channels: &[Channel], rate: u32, centre: u64) -> Cut {
        let (lo, hi) = Self::edges(channels);
        let at = 0.5 * (lo + hi);
        let target = 0.5 * (hi - lo) / SLICE_PASS;
        Cut { ddc: Ddc::cheapest(rate as f64, target, at - centre as f64, SLICE_PASS, SLICE_ATTEN_DB), rate, centre, at }
    }

    fn holds(&self, channels: &[Channel], rate: u32, centre: u64) -> bool {
        let (lo, hi) = Self::edges(channels);
        let half = SLICE_PASS * self.rate() + 1.0;
        self.rate == rate && self.centre == centre && lo >= self.at - half && hi <= self.at + half
    }

    /// Samples per second.
    pub fn rate(&self) -> f64 {
        self.ddc.output_rate()
    }

    /// Where the receiver's own spike falls, Hz.
    pub fn dc_hz(&self) -> f64 {
        self.centre as f64 - self.at
    }

    pub fn process(&mut self, iq: &[i8]) -> Vec<Complex32> {
        let mut samples = Vec::with_capacity((iq.len() as f64 / 2.0 / self.rate as f64 * self.rate()) as usize + 64);
        self.ddc.process(iq, &mut samples);
        samples
    }
}

/// What the worker needs of a block.
pub struct Slice {
    pub samples: Vec<Complex32>,
    rate: f64,
    /// Frequency at the slice's 0 Hz, and the receiver's spike in it.
    centre_hz: f64,
    dc_hz: f64,
    tuned_hz: f64,
    channels: Vec<Channel>,
    /// Another number: the samples do not follow the last ones.
    serial: u64,
    /// [`LoraShared::epoch`] when it was made.
    epoch: u64,
}

/// The slice of the band with the channels, from the raw IQ (DSP thread).
#[derive(Default)]
pub struct Slicer {
    cut: Option<Cut>,
    serial: u64,
    /// The dial and band the channels were chosen for, and the channels.
    asked: Option<(u32, u64, i64)>,
    channels: Vec<Channel>,
}

impl Slicer {
    pub fn stop(&mut self) {
        self.cut = None;
        self.asked = None;
    }

    pub fn feed(&mut self, iq: &[i8], rate: u32, centre: u64, tuned_hz: f64, shared: &LoraShared) -> Slice {
        let t0 = Instant::now();
        let ask = (rate, centre, tuned_hz.round() as i64);
        if self.asked != Some(ask) {
            self.asked = Some(ask);
            self.channels = group(tuned_hz, centre as f64, rate as f64);
        }
        if !self.cut.as_ref().is_some_and(|c| c.holds(&self.channels, rate, centre)) {
            self.cut = Some(Cut::new(&self.channels, rate, centre));
            self.serial += 1;
        }
        let c = self.cut.as_mut().expect("set above");
        let samples = c.process(iq);
        shared.stats.slice_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Slice { samples, rate: c.rate(), centre_hz: c.at, dc_hz: c.dc_hz(), tuned_hz, channels: self.channels.clone(), serial: self.serial, epoch: shared.epoch.load(Ordering::Relaxed) }
    }
}

/// The rows (shared by the worker and the window).
#[derive(Debug, Default)]
pub struct LoraLog {
    /// Bumped on every change.
    pub seq: u64,
    pub rows: Rows,
}

/// The header values (part of the digital report).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LoraView {
    pub running: bool,
    pub channels: usize,
    /// The dial is on a known channel.
    pub near: bool,
    /// Packets since it runs here.
    pub packets: u64,
}

/// Costs and memory (test output).
#[derive(Debug, Default)]
pub struct LoraStats {
    /// Signal given to it, ms (0: it never ran).
    ran_ms: AtomicU64,
    slice_ns: AtomicU64,
    ns: AtomicU64,
    /// Longest call, us.
    worst_us: AtomicU64,
    mem: AtomicU64,
    channels: AtomicUsize,
    counts: Mutex<Stats>,
}

#[derive(Default)]
pub struct LoraShared {
    pub log: Mutex<LoraLog>,
    pub stats: LoraStats,
    /// Bumped when decoding is switched off.
    pub epoch: AtomicU64,
    /// Test runs: one line per packet (`#lora;...`), kept when on; with the
    /// octets when `full`.
    packets: Mutex<Option<Vec<String>>>,
    full: AtomicBool,
}

impl LoraShared {
    /// Decoding stopped: the rows go.
    pub fn stop(&self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
        self.clear();
    }

    pub fn clear(&self) {
        let mut l = self.log.lock().unwrap_or_else(|p| p.into_inner());
        if !l.rows.is_empty() {
            l.rows.clear();
            l.seq += 1;
        }
    }

    /// Test runs: keeps every packet's line.
    pub fn keep_packets(&self, full: bool) {
        self.full.store(full, Ordering::Relaxed);
        *self.packets.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
    }

    /// The lines of a test run's end: packets, rows (only in full), cost.
    pub fn print(&self) {
        let st = &self.stats;
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64;
        let signal = get(&st.ran_ms) / 1e3;
        if signal <= 0.0 {
            return;
        }
        for l in self.packets.lock().unwrap_or_else(|p| p.into_inner()).iter().flatten() {
            println!("{l}");
        }
        if self.full.load(Ordering::Relaxed) {
            for l in row_lines(&self.log.lock().unwrap_or_else(|p| p.into_inner()).rows) {
                println!("{l}");
            }
        }
        let pc = |ns: f64| ns / 1e7 / signal;
        let (c, channels) = (*st.counts.lock().unwrap_or_else(|p| p.into_inner()), st.channels.load(Ordering::Relaxed));
        println!(
            "lora: decoder {:.2} % of a core on {channels} channels (slice of the band {:.2} %), longest call {:.1} ms, memory {:.2} MB; runs of chirps {}, preambles {}, headers {}, packets {}, with a wrong CRC {}, without one {}; {signal:.1} s of signal",
            pc(get(&st.ns)),
            pc(get(&st.slice_ns)),
            get(&st.worst_us) / 1e3,
            get(&st.mem) / 1_048_576.0,
            c.leads,
            c.aligned,
            c.headers,
            c.packets,
            c.bad_crc,
            c.no_crc
        );
        println!("#loracost;{:.2};{channels};{:.0}", pc(get(&st.ns)), get(&st.mem) / 1024.0);
    }
}

/// The receiver for the slice being cut now.
struct Run {
    rx: LoraReceiver,
    serial: u64,
    /// Sample clock of its first sample, unix s, and samples taken.
    first_unix: f64,
    fed: u64,
    /// Samples waiting for the next batch (counted in `fed`).
    pending: Vec<Complex32>,
}

/// LoRa on the worker's side.
#[derive(Default)]
pub struct LoraPart {
    run: Option<Run>,
    /// Channels of the last block, and the epoch it was made in.
    channels: Vec<Channel>,
    epoch: u64,
    /// Sample clock of the very first sample.
    begin: Option<f64>,
    ran_s: f64,
    out: Vec<Packet>,
    view: LoraView,
    /// Packets by who sent them, for the right-hand tab.
    senders: HashMap<String, u64>,
}

impl LoraPart {
    /// One block of the slice; `unix`: sample clock of its first sample.
    pub fn block(&mut self, s: &Slice, unix: f64, shared: &DigitalShared) {
        let sh = &shared.lora;
        if s.epoch != sh.epoch.load(Ordering::Relaxed) {
            return;
        }
        let t0 = Instant::now();
        if s.epoch != self.epoch || (!self.channels.is_empty() && !s.channels.iter().any(|c| self.channels.contains(c))) {
            // Another part of the band (or decoding was off): nothing of
            // the old rows belongs here.
            self.senders.clear();
            self.view.packets = 0;
            sh.clear();
        }
        self.epoch = s.epoch;
        let late = |r: &Run| (r.first_unix + r.fed as f64 / s.rate - unix).abs() > RESYNC_S;
        if self.run.as_ref().is_none_or(|r| r.serial != s.serial || late(r)) {
            self.run = Some(Run { rx: LoraReceiver::new(s.rate, s.centre_hz, &s.channels, Some(s.dc_hz)), serial: s.serial, first_unix: unix, fed: 0, pending: Vec::new() });
            self.channels.clone_from(&s.channels);
        }
        let begin = *self.begin.get_or_insert(unix);
        let run = self.run.as_mut().expect("set above");
        let (was, st) = (run.rx.stats, &sh.stats);
        if self.channels != s.channels {
            run.rx.process(&run.pending, &mut self.out);
            run.pending.clear();
            run.rx.set_channels(&s.channels);
            self.channels.clone_from(&s.channels);
        }
        run.pending.extend_from_slice(&s.samples);
        run.fed += s.samples.len() as u64;
        if run.pending.len() as f64 >= BATCH_S * s.rate {
            run.rx.process(&run.pending, &mut self.out);
            run.pending.clear();
            st.mem.fetch_max((run.rx.memory_bytes() + 8 * run.pending.capacity()) as u64, Ordering::Relaxed);
            // For the scan only.
            run.rx.heard.clear();
        }
        self.ran_s += s.samples.len() as f64 / s.rate;
        count(st, was, run.rx.stats);
        st.channels.store(s.channels.len(), Ordering::Relaxed);
        let first = run.first_unix;
        self.publish(first, begin, shared);
        self.view.running = true;
        self.view.channels = self.channels.len();
        self.view.near = on_known(s.tuned_hz);
        {
            let mut r = shared.lock();
            if r.lora != self.view {
                r.lora = self.view;
                r.seq += 1;
            }
        }
        st.ran_ms.store((self.ran_s * 1e3) as u64, Ordering::Relaxed);
        let ns = t0.elapsed().as_nanos() as u64;
        st.ns.fetch_add(ns, Ordering::Relaxed);
        st.worst_us.fetch_max(ns / 1000, Ordering::Relaxed);
    }

    /// LoRa leaves the frequency. False when it was not running.
    pub fn stop(&mut self) -> bool {
        self.channels.clear();
        self.senders.clear();
        self.view = LoraView::default();
        self.run.take().is_some()
    }

    /// End of a recording: what still waits.
    pub fn finish(&mut self, shared: &DigitalShared) {
        if let Some(r) = self.run.as_mut() {
            let was = r.rx.stats;
            r.rx.process(&r.pending, &mut self.out);
            r.pending.clear();
            r.rx.flush(&mut self.out);
            count(&shared.lora.stats, was, r.rx.stats);
            let (first, begin) = (r.first_unix, self.begin.unwrap_or(r.first_unix));
            self.publish(first, begin, shared);
        }
    }

    /// The packets just decoded into rows, events and test lines.
    fn publish(&mut self, first_unix: f64, begin: f64, shared: &DigitalShared) {
        if self.out.is_empty() {
            return;
        }
        let sh = &shared.lora;
        let mut said = Vec::new();
        {
            let mut l = sh.log.lock().unwrap_or_else(|p| p.into_inner());
            let mut lines = sh.packets.lock().unwrap_or_else(|p| p.into_inner());
            for p in self.out.drain(..) {
                let unix = first_unix + p.time_s;
                if let Some(v) = lines.as_mut() {
                    v.push(packet_line(&p, unix - begin, sh.full.load(Ordering::Relaxed)));
                }
                self.view.packets += 1;
                said.push((l.rows.add(&p, unix), unix, Link::of(&p)));
            }
            l.seq += 1;
        }
        // One line per sender in the right-hand tab, updated in place.
        let mut rep = shared.lock();
        for ((key, what), unix, link) in said {
            let n = self.senders.entry(key.clone()).or_default();
            *n += 1;
            let when = super::hfdigi::utc_clock(unix.floor() as i64 + local_offset_s());
            let what = format!("{what} on {} MHz", link.channel_text());
            let text = if *n == 1 { format!("{key}: {what}, at {when}") } else { format!("{key}: {n} packets, the last at {when}: {what}") };
            super::hfdigi::put_event(&mut rep, &key, text, *n > 1, self.ran_s);
        }
        rep.seq += 1;
    }
}

fn count(st: &LoraStats, was: Stats, now: Stats) {
    if was == now {
        return;
    }
    let mut c = st.counts.lock().unwrap_or_else(|p| p.into_inner());
    c.leads += now.leads - was.leads;
    c.aligned += now.aligned - was.aligned;
    c.headers += now.headers - was.headers;
    c.packets += now.packets - was.packets;
    c.bad_crc += now.bad_crc - was.bad_crc;
    c.no_crc += now.no_crc - was.no_crc;
}

/// A LoRa header (or a whole packet: `proven`) heard on a known channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeardOn {
    pub channel: Channel,
    pub snr_db: f64,
    pub proven: bool,
}

/// The known channels of a band during the scan's listening. Channels far
/// apart have a slice each.
pub struct LoraListen {
    parts: Vec<(Cut, LoraReceiver)>,
    pending: Vec<i8>,
    want: usize,
    out: Vec<Packet>,
}

/// Channels further apart than this are not in one slice, Hz.
const APART_HZ: f64 = 300_000.0;

impl LoraListen {
    /// The known channels between `lo_hz` and `hi_hz` inside the received
    /// band.
    pub fn new(lo_hz: f64, hi_hz: f64, rate: u32, centre: u64) -> LoraListen {
        let mut groups: Vec<Vec<Channel>> = Vec::new();
        for c in known_inside(centre as f64, rate as f64).filter(|c| c.hz >= lo_hz && c.hz <= hi_hz) {
            match groups.last_mut().filter(|g| g.last().is_some_and(|l| c.hz - l.hz <= APART_HZ)) {
                Some(g) => g.push(c),
                None => groups.push(vec![c]),
            }
        }
        let parts = groups.iter().map(|g| {
            let cut = Cut::new(g, rate, centre);
            let rx = LoraReceiver::new(cut.rate(), cut.at, g, Some(cut.dc_hz()));
            (cut, rx)
        });
        LoraListen { parts: parts.collect(), pending: Vec::new(), want: 2 * (BATCH_S * rate as f64) as usize, out: Vec::new() }
    }

    pub fn feed(&mut self, iq: &[i8]) {
        if self.parts.is_empty() {
            return;
        }
        self.pending.extend_from_slice(iq);
        if self.pending.len() >= self.want {
            self.run();
        }
    }

    fn run(&mut self) {
        for (cut, rx) in &mut self.parts {
            rx.process(&cut.process(&self.pending), &mut self.out);
        }
        self.pending.clear();
    }

    /// The end of the listening: one for every header heard.
    pub fn finish(&mut self) -> Vec<HeardOn> {
        self.run();
        let mut v = Vec::new();
        for (_, rx) in &mut self.parts {
            rx.flush(&mut self.out);
            v.append(&mut rx.heard);
        }
        v.into_iter().map(|h| HeardOn { channel: h.channel, snr_db: h.snr_db, proven: self.out.iter().any(|p| p.channel == h.channel && p.sf == h.sf && (p.time_s - h.time_s).abs() < 0.01) }).collect()
    }
}

/// LoRa no longer runs on the channel: rows and view go.
pub(super) fn clear_shared(shared: &DigitalShared) {
    shared.lora.clear();
    let mut r = shared.lock();
    r.lora = LoraView::default();
    r.seq += 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_it_runs() {
        assert!(active(DigitalSetting::Auto, Mode::Nfm, 433.775e6) && active(DigitalSetting::Auto, Mode::Am, 869.5e6));
        assert!(!active(DigitalSetting::Auto, Mode::Nfm, 432.9e6) && !active(DigitalSetting::Auto, Mode::Nfm, 867.9e6));
        assert!(!active(DigitalSetting::Dmr, Mode::Nfm, 433.775e6) && !active(DigitalSetting::Off, Mode::Nfm, 433.775e6));
        assert!(active(DigitalSetting::Lora, Mode::Usb, 915e6) && !active(DigitalSetting::Lora, Mode::Wfm, 433.775e6));
    }

    #[test]
    fn channels_of_a_group() {
        let khz = |t: f64, c: f64| group(t, c, 2e6).iter().map(|c| (c.hz / 1e3).round()).collect::<Vec<_>>();
        assert_eq!(khz(433.775e6, 433.9e6), [433_775.0, 433_900.0]);
        assert_eq!(khz(433.92e6, 434.1e6), [433_775.0, 433_900.0]);
        // Between the channels: the dial too.
        assert_eq!(khz(434.2e6, 434.1e6), [433_900.0, 434_200.0]);
        assert_eq!(khz(868.3e6, 868.45e6), [868_100.0, 868_300.0, 868_500.0]);
        // Only what the band received holds.
        assert_eq!(khz(868.3e6, 869.1e6), [868_300.0, 868_500.0]);
        let g = group(869.525e6, 869.3e6, 2e6);
        assert_eq!((g.len(), g[0].bw), (1, 250e3));
        assert_eq!(khz(915e6, 915.2e6), [915_000.0]);
        assert!(on_known(868.309e6) && !on_known(868.311e6));
    }

    #[test]
    fn a_retune_in_the_group_keeps_the_slice() {
        let (sh, iq) = (LoraShared::default(), vec![1i8; 20_000]);
        let mut s = Slicer::default();
        let a = s.feed(&iq, 2_000_000, 868_450_000, 868.3e6, &sh);
        let b = s.feed(&iq, 2_000_000, 868_450_000, 868.1e6, &sh);
        assert_eq!((a.serial, a.centre_hz, a.channels.len()), (b.serial, b.centre_hz, 3));
        assert!((a.dc_hz - (868.45e6 - a.centre_hz)).abs() < 1e-6 && a.rate >= 587_500.0 / 2.0 / SLICE_PASS);
        let c = s.feed(&iq, 2_000_000, 868_450_000, 869.1e6, &sh);
        assert_ne!(a.serial, c.serial);
    }

    /// The scan's listening: a header alone, and a packet whole.
    #[test]
    fn heard_in_the_scan() {
        use etere_dsp::lora::synth::{wave, Sent};
        let (fs, centre) = (2e6, 868.9e6);
        let s = Sent { sf: 8, ..Default::default() };
        let mut iq = vec![0f32; 2 * 1_000_000];
        for (hz, at, bw, cut) in [(868.3e6, 200_000, 125e3, 1.0), (869.525e6, 100_000, 250e3, 0.7)] {
            let w = wave(&[7; 30], &Sent { bw, ..s.clone() }, fs);
            for (i, z) in w.iter().enumerate().take((cut * w.len() as f64) as usize) {
                let r = Complex32::from_polar(30.0, (std::f64::consts::TAU * ((hz - centre) * i as f64 / fs).fract()) as f32) * z;
                iq[2 * (at + i)] += r.re;
                iq[2 * (at + i) + 1] += r.im;
            }
        }
        let iq: Vec<i8> = iq.iter().map(|v| v.round() as i8).collect();
        let mut l = LoraListen::new(868e6, 870e6, fs as u32, centre as u64);
        assert_eq!(l.parts.len(), 2);
        for b in iq.chunks(65_536) {
            l.feed(b);
        }
        let v: Vec<_> = l.finish().iter().map(|h| (h.channel.hz / 1e3, h.proven)).collect();
        assert_eq!(v, [(868_300.0, true), (869_525.0, false)]);
        // Nothing known at 169 MHz.
        assert!(LoraListen::new(169.4e6, 169.475e6, fs as u32, 169_560_000).parts.is_empty());
    }

    /// A packet through slice, worker part and rows; the rows go when the
    /// dial goes elsewhere, not to a neighbour.
    #[test]
    fn a_packet_through_the_engine() {
        use etere_dsp::lora::synth::{wave, Sent};
        let (fs, centre) = (2e6, 433.95e6);
        let mut octets = b"<\xff\x01".to_vec();
        octets.extend(b"IZ2YY-7>APLRT1,WIDE1-1:!4518.00N/00857.00E>088/036");
        let s = Sent { sf: 9, offset_hz: 900.0, ..Default::default() };
        let mut iq = vec![0i8; 2 * 200_000];
        for (i, z) in wave(&octets, &s, fs).iter().enumerate() {
            let r = Complex32::from_polar(40.0, (std::f64::consts::TAU * ((433.775e6 - centre) * i as f64 / fs).fract()) as f32) * z;
            iq.extend([r.re.round() as i8, r.im.round() as i8]);
        }
        iq.resize(iq.len() + 2 * 700_000, 0);
        // Some noise: in a silence that is exactly zero the filter's own
        // ringing before the packet would pass for one more chirp.
        let mut x = 1u32;
        for v in &mut iq {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v += (x >> 28) as i8 - 8;
        }
        let sh = DigitalShared::new();
        sh.lora.keep_packets(false);
        let (mut slicer, mut part) = (Slicer::default(), LoraPart::default());
        let mut unix = 1_797_933_600.0;
        let mut go = |part: &mut LoraPart, dial: f64, iq: &[i8]| {
            for b in iq.chunks(65_536) {
                part.block(&slicer.feed(b, fs as u32, centre as u64, dial, &sh.lora), unix, &sh);
                unix += b.len() as f64 / 2.0 / fs;
            }
        };
        go(&mut part, 433.775e6, &iq);
        assert_eq!(sh.report().lora, LoraView { running: true, channels: 2, near: true, packets: 1 });
        let line = sh.lora.packets.lock().unwrap().as_ref().unwrap()[0].clone();
        assert!(line.starts_with("#lora;0.10") && line.contains(";433.7750;9;125;1;12;") && line.ends_with(&format!(";{}", octets.len())), "{line}");
        let rows = || sh.lora.log.lock().unwrap().rows.len();
        assert_eq!(rows(), 1);
        assert!(sh.report().events.iter().any(|e| e.text.starts_with("LoRa APRS IZ2YY-7: 67 km/h on 433.775 MHz, at ")), "{:?}", sh.report().events);
        go(&mut part, 433.92e6, &iq[..200_000]);
        assert_eq!(rows(), 1);
        go(&mut part, 434.5e6, &iq[..200_000]);
        assert_eq!((rows(), sh.report().lora.packets, sh.report().lora.near), (0, 0, false));
        assert!(part.stop() && !part.stop());
    }
}
