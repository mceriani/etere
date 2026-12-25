//! HFDL, the aircraft data link on short wave: the engine's side
//! ([`etere_dsp::hfdl`] does the decoding) and what the window shows.
//!
//! Traffic is rare on any one channel, so every published channel within
//! 100 kHz of the dial is decoded at the same time. They come from a second
//! DDC on the raw IQ ([`Slicer`], on the DSP thread), as wide as the
//! published channels around there, not centred on the dial: a retune among
//! them leaves it alone, and the bursts being received go on.
//!
//! Where it runs ([`active`]): with Decoding on Automatic in USB with the
//! dial within 300 Hz of a published channel, alone; the setting "HFDL"
//! forces it on the tuned frequency, published or not.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use etere_dsp::hfdl::track::{khz_text, Row, Rows, Tracker};
use etere_dsp::hfdl::{stations, Burst, HfdlReceiver, SUBCARRIER_HZ};
use etere_dsp::{Complex32, Ddc, Mode};

use super::digital::{DigitalSetting, DigitalShared};

/// Automatic runs it this close to a published channel, Hz; so close the
/// published frequency is the one decoded.
const NEAR_HZ: f64 = 300.0;
/// Channels decoded together: this far from the dial, Hz.
const GROUP_HZ: f64 = 100_000.0;
/// Half width of a signal with its tuning error, Hz.
const HALF_HZ: f64 = 1_350.0;
/// Share of the slice's rate kept free of aliases on either side, at most.
const SLICE_PASS: f64 = 0.36;
/// Share of the received band used (its edges are filtered off).
const BAND_PASS: f64 = 0.46;
/// Widest slice, first to last channel, Hz: a dial's own group is no wider.
const SPAN_HZ: f64 = 2.0 * GROUP_HZ;
/// The receiver works on batches of this much, s: called for every block
/// (~17 ms) it would find its tables out of the cache each time.
const BATCH_S: f64 = 0.1;
/// Room kept beside the outermost channels, Hz.
const MARGIN_HZ: f64 = 1_500.0;
/// Slowest slice, samples/s.
const MIN_RATE: f64 = 25_000.0;
/// The sample clock is off the count by more than this (a recording that
/// started again, samples lost): the receiver starts again.
const RESYNC_S: f64 = 0.5;

/// The published channel at this dial, Hz.
fn published(tuned_hz: f64) -> Option<f64> {
    stations::channels().into_iter().map(|k| k as f64 * 1e3).find(|f| (f - tuned_hz).abs() <= NEAR_HZ)
}

/// The dial is on a published channel (USB).
pub fn dial(tuned_hz: f64) -> bool {
    // Called for every block: the table only where its channels are.
    (2.9e6..=22.1e6).contains(&tuned_hz) && published(tuned_hz).is_some()
}

/// HFDL runs (see the module documentation).
pub fn active(setting: DigitalSetting, mode: Mode, tuned_hz: f64) -> bool {
    match setting {
        DigitalSetting::Hfdl => mode != Mode::Wfm,
        DigitalSetting::Auto => mode == Mode::Usb && dial(tuned_hz),
        _ => false,
    }
}

/// The channel lies inside the band received.
fn in_band(f: f64, centre_hz: f64, rate: f64) -> bool {
    (f + SUBCARRIER_HZ - centre_hz).abs() + HALF_HZ <= BAND_PASS * rate
}

/// First and last channel the slice should hold: those of the group, and
/// the published ones beside them while it stays narrow enough, so that a
/// retune among neighbours finds it as it is.
fn span(group: &[f64], centre_hz: f64, rate: f64) -> (f64, f64) {
    let (mut lo, mut hi) = (group[0], group[group.len() - 1]);
    let mut near: Vec<f64> = stations::channels().into_iter().map(|k| k as f64 * 1e3).filter(|&f| (f < lo || f > hi) && in_band(f, centre_hz, rate)).collect();
    let far = |f: f64| (lo - f).max(f - hi);
    near.sort_by(|a, b| far(*a).total_cmp(&far(*b)));
    for f in near {
        if hi.max(f) - lo.min(f) > SPAN_HZ {
            break;
        }
        (lo, hi) = (lo.min(f), hi.max(f));
    }
    (lo, hi)
}

/// The channels decoded together with the dial here: the published ones
/// within [`GROUP_HZ`] inside the band received, and the tuned one.
pub fn group(tuned_hz: f64, centre_hz: f64, rate: f64) -> Vec<f64> {
    let inside = |f: f64| in_band(f, centre_hz, rate);
    let mut v: Vec<f64> = stations::channels().into_iter().map(|k| k as f64 * 1e3).filter(|f| (f - tuned_hz).abs() <= GROUP_HZ && inside(*f)).collect();
    let tuned = published(tuned_hz).unwrap_or(tuned_hz.round());
    if !v.contains(&tuned) {
        v.push(tuned);
        v.sort_by(f64::total_cmp);
    }
    v
}

/// What the worker needs of a block.
pub struct Slice {
    pub samples: Vec<Complex32>,
    pub rate: f64,
    /// Frequency at the slice's 0 Hz.
    pub centre_hz: f64,
    pub channels: Vec<f64>,
    /// Another number: the samples do not follow the last ones.
    pub serial: u64,
    /// [`HfdlShared::epoch`] when it was made.
    epoch: u64,
}

struct Cut {
    ddc: Ddc,
    rate: u32,
    centre: u64,
    /// Frequency at 0 Hz of the slice, and how far from it a channel may
    /// be, Hz.
    at: f64,
    half: f64,
}

/// The slice of the band with the channels, from the raw IQ (DSP thread).
#[derive(Default)]
pub struct Slicer {
    cut: Option<Cut>,
    serial: u64,
    /// The dial and band the channels were chosen for, and the channels.
    asked: Option<(u32, u64, i64)>,
    channels: Vec<f64>,
}

impl Slicer {
    pub fn stop(&mut self) {
        self.cut = None;
        self.asked = None;
    }

    pub fn feed(&mut self, iq: &[i8], rate: u32, centre: u64, tuned_hz: f64, shared: &HfdlShared) -> Slice {
        let t0 = Instant::now();
        let ask = (rate, centre, tuned_hz.round() as i64);
        if self.asked != Some(ask) {
            self.asked = Some(ask);
            self.channels = group(tuned_hz, centre as f64, rate as f64);
        }
        let (lo, hi) = (self.channels[0] + SUBCARRIER_HZ, self.channels[self.channels.len() - 1] + SUBCARRIER_HZ);
        let holds = |c: &Cut| c.rate == rate && c.centre == centre && lo >= c.at - c.half - 1.0 && hi <= c.at + c.half + 1.0;
        if !self.cut.as_ref().is_some_and(holds) {
            let (first, last) = span(&self.channels, centre as f64, rate as f64);
            let (at, half) = (0.5 * (first + last) + SUBCARRIER_HZ, 0.5 * (last - first));
            // As slow as the channels allow, with some room beside them for
            // a frequency that is not in the table.
            let fs = rate as f64;
            let target = ((half + HALF_HZ + MARGIN_HZ) / SLICE_PASS).max(MIN_RATE);
            let ddc = Ddc::with_spec(fs, target, at - centre as f64, SLICE_PASS, 60.0);
            let half = SLICE_PASS * ddc.output_rate() - HALF_HZ;
            self.cut = Some(Cut { ddc, rate, centre, at, half });
            self.serial += 1;
        }
        let c = self.cut.as_mut().expect("set above");
        let mut samples = Vec::with_capacity((iq.len() as f64 / 2.0 / rate as f64 * c.ddc.output_rate()) as usize + 64);
        c.ddc.process(iq, &mut samples);
        shared.stats.slice_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Slice { samples, rate: c.ddc.output_rate(), centre_hz: c.at, channels: self.channels.clone(), serial: self.serial, epoch: shared.epoch.load(Ordering::Relaxed) }
    }
}

/// The rows (shared by the worker and the window).
#[derive(Debug, Default)]
pub struct HfdlLog {
    /// Bumped on every change.
    pub seq: u64,
    pub rows: Rows,
}

/// The header values (part of the digital report).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HfdlView {
    pub running: bool,
    pub channels: usize,
    /// Bursts decoded since it runs.
    pub bursts: u64,
}

/// Costs and memory (test output).
#[derive(Debug, Default)]
pub struct HfdlStats {
    /// Signal given to it, ms (0: it never ran).
    ran_ms: AtomicU64,
    slice_ns: AtomicU64,
    ns: AtomicU64,
    found: AtomicU64,
    decoded: AtomicU64,
    damaged: AtomicU64,
    /// Time of the longest burst decoding, us, and of all.
    worst_us: AtomicU64,
    bursts_us: AtomicU64,
    mem: AtomicU64,
    channels: AtomicUsize,
}

#[derive(Default)]
pub struct HfdlShared {
    pub log: std::sync::Mutex<HfdlLog>,
    pub stats: HfdlStats,
    /// Bumped when decoding is switched off: what was on its way then is
    /// not shown.
    pub epoch: AtomicU64,
    /// Test runs: one line per burst (`#hfdl;...`), kept when on.
    pub bursts: std::sync::Mutex<Option<Vec<String>>>,
}

impl HfdlShared {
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

    /// Test runs: keeps every burst's line.
    pub fn keep_bursts(&self) {
        *self.bursts.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
    }

    /// The lines of a test run's end: bursts, rows, cost.
    pub fn print(&self) {
        let st = &self.stats;
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64;
        let signal = get(&st.ran_ms) / 1e3;
        if signal <= 0.0 {
            return;
        }
        for l in self.bursts.lock().unwrap_or_else(|p| p.into_inner()).iter().flatten() {
            println!("{l}");
        }
        for r in self.log.lock().unwrap_or_else(|p| p.into_inner()).rows.shown() {
            println!("{}", row_line(r));
        }
        let pc = |ns: f64| ns / 1e7 / signal;
        let n = get(&st.found).max(1.0);
        println!(
            "hfdl: decoder {:.2} % of a core on {} channels (slice of the band {:.2} %), memory {:.2} MB; preambles {}, bursts decoded {} ({} in part), decoding of a burst mean {:.1} ms, maximum {:.1} ms; {signal:.1} s of signal",
            pc(get(&st.ns)),
            st.channels.load(Ordering::Relaxed),
            pc(get(&st.slice_ns)),
            get(&st.mem) / 1_048_576.0,
            get(&st.found),
            get(&st.decoded),
            get(&st.damaged),
            get(&st.bursts_us) / 1e3 / n,
            get(&st.worst_us) / 1e3
        );
    }
}

/// `#hfdlrow;<channel>;<from>;<to>;<message>;<lat>;<lon>;<details>`.
fn row_line(r: &Row) -> String {
    let deg = |v: Option<f64>| v.map_or_else(String::new, |v| format!("{v:.4}"));
    let f = |s: &str| s.replace(';', ",");
    format!("#hfdlrow;{};{};{};{};{};{};{}", r.channel_hz / 1e3, f(&r.from), f(&r.to), f(&r.text()), deg(r.position.map(|p| p.0)), deg(r.position.map(|p| p.1)), f(&r.details.join(" / ")))
}

/// `#hfdl;<time, s>;<channel, kHz>;<bit/s>;<slots>;<offset, Hz>;<S/N>;<octets>`.
fn burst_line(b: &Burst, time_s: f64) -> String {
    let hex: String = b.octets.iter().map(|o| format!("{o:02x}")).collect();
    format!("#hfdl;{time_s:.2};{};{};{};{:+.1};{:.1};{hex}", b.channel_hz / 1e3, b.rate, b.slots, b.offset_hz, b.snr_db)
}

/// Seconds from UTC to the PC's local time, now.
pub fn local_offset_s() -> i64 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    let (_, _, _, h, m, s) = crate::recorder::local_time();
    let d = (h as i64 * 3600 + m as i64 * 60 + s as i64) - now.rem_euclid(86_400);
    // Zones are whole quarters of an hour, from -12 to +14 h.
    let d = (d as f64 / 900.0).round() as i64 * 900;
    (d + 12 * 3600).rem_euclid(86_400) - 12 * 3600
}

/// "Export": one line per row, in the order shown (`;`, decimal comma,
/// UTF-8 with BOM).
pub fn csv(rows: &Rows, rx: Option<(f64, f64)>) -> String {
    use super::sonde::num_csv;
    use super::hfdigi::csv_field;
    let mut out = String::from("\u{feff}time_utc;channel_kHz;from;to;message;latitude;longitude;distance_km;times_heard;details\r\n");
    for r in rows.shown() {
        let deg = |v: Option<f64>| v.map_or_else(String::new, |v| num_csv(v, 4));
        let km = rx.zip(r.position).map(|(a, b)| crate::ui::geo::distance_km(a.0, a.1, b.0, b.1));
        out.push_str(&format!(
            "{};{};{};{};{};{};{};{};{};{}\r\n",
            super::hfdigi::utc_clock(r.unix.floor() as i64),
            num_csv(r.channel_hz / 1e3, 0),
            csv_field(&r.from),
            csv_field(&r.to),
            csv_field(&r.message),
            deg(r.position.map(|p| p.0)),
            deg(r.position.map(|p| p.1)),
            km.map_or_else(String::new, |k| num_csv(k, 0)),
            r.count,
            csv_field(&r.details.join(" / "))
        ));
    }
    out
}

/// The receiver for the slice being cut now.
struct Run {
    rx: HfdlReceiver,
    serial: u64,
    /// Sample clock of its first sample, unix s, and samples taken.
    first_unix: f64,
    fed: u64,
    /// Samples waiting for the next batch (counted in `fed`).
    pending: Vec<Complex32>,
}

/// HFDL on the worker's side.
#[derive(Default)]
pub struct HfdlPart {
    run: Option<Run>,
    tracker: Tracker,
    /// Channels of the last block, and the epoch it was made in.
    channels: Vec<f64>,
    epoch: u64,
    /// Sample clock of the very first sample.
    begin: Option<f64>,
    ran_s: f64,
    out: Vec<Burst>,
    view: HfdlView,
    /// Rows by who sent them, for the right-hand tab.
    senders: HashMap<String, u64>,
}

impl HfdlPart {
    /// One block of the slice; `unix`: sample clock of its first sample.
    pub fn block(&mut self, s: &Slice, unix: f64, shared: &DigitalShared) {
        let sh = &shared.hfdl;
        if s.epoch != sh.epoch.load(Ordering::Relaxed) {
            return;
        }
        let t0 = Instant::now();
        if s.epoch != self.epoch || (!self.channels.is_empty() && !s.channels.iter().any(|c| self.channels.contains(c))) {
            // Another part of the band (or decoding was off): nothing of
            // the old rows belongs here. Who is who stays known.
            self.senders.clear();
            self.view.bursts = 0;
            sh.clear();
        }
        self.epoch = s.epoch;
        let late = |r: &Run| (r.first_unix + r.fed as f64 / s.rate - unix).abs() > RESYNC_S;
        if self.run.as_ref().is_none_or(|r| r.serial != s.serial || late(r)) {
            self.run = Some(Run { rx: HfdlReceiver::new(s.rate, s.centre_hz, &s.channels), serial: s.serial, first_unix: unix, fed: 0, pending: Vec::new() });
        }
        let begin = *self.begin.get_or_insert(unix);
        let run = self.run.as_mut().expect("set above");
        let was = run.rx.stats;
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
        }
        self.ran_s += s.samples.len() as f64 / s.rate;
        let (now, st) = (run.rx.stats, &sh.stats);
        st.found.fetch_add(now.found - was.found, Ordering::Relaxed);
        if now.passes != was.passes {
            st.decoded.fetch_add(now.decoded - was.decoded, Ordering::Relaxed);
            st.damaged.fetch_add(now.damaged - was.damaged, Ordering::Relaxed);
            st.bursts_us.fetch_add(((now.burst_s - was.burst_s) * 1e6) as u64, Ordering::Relaxed);
            st.worst_us.fetch_max((now.worst_s * 1e6) as u64, Ordering::Relaxed);
            st.mem.fetch_max(run.rx.memory_bytes() as u64, Ordering::Relaxed);
        }
        if st.mem.load(Ordering::Relaxed) == 0 {
            st.mem.store(run.rx.memory_bytes() as u64, Ordering::Relaxed);
        }
        st.channels.store(s.channels.len(), Ordering::Relaxed);
        let first = run.first_unix;
        self.publish(first, begin, shared);
        self.view.running = true;
        self.view.channels = self.channels.len();
        {
            let mut r = shared.lock();
            if r.hfdl != self.view {
                r.hfdl = self.view;
                r.seq += 1;
            }
        }
        st.ran_ms.store((self.ran_s * 1e3) as u64, Ordering::Relaxed);
        st.ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// HFDL leaves the frequency: the receiver goes, who is who stays known.
    /// False when it was not running.
    pub fn stop(&mut self) -> bool {
        self.channels.clear();
        self.senders.clear();
        self.view = HfdlView::default();
        self.run.take().is_some()
    }

    /// End of a recording: the bursts still waiting their turn.
    pub fn finish(&mut self, shared: &DigitalShared) {
        if let Some(r) = self.run.as_mut() {
            r.rx.process(&r.pending, &mut self.out);
            r.pending.clear();
            r.rx.flush(&mut self.out);
            let (first, begin) = (r.first_unix, self.begin.unwrap_or(r.first_unix));
            let n = self.out.len() as u64;
            shared.hfdl.stats.decoded.fetch_add(n, Ordering::Relaxed);
            self.publish(first, begin, shared);
        }
    }

    /// The bursts just decoded into rows, events and test lines.
    fn publish(&mut self, first_unix: f64, begin: f64, shared: &DigitalShared) {
        if self.out.is_empty() {
            return;
        }
        let sh = &shared.hfdl;
        let mut rows = Vec::new();
        for b in self.out.drain(..) {
            let unix = first_unix + b.time_s;
            if let Some(l) = sh.bursts.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                l.push(burst_line(&b, unix - begin));
            }
            self.view.bursts += 1;
            rows.extend(self.tracker.take(&b, unix));
        }
        if rows.is_empty() {
            return;
        }
        {
            // One line per sender in the right-hand tab, updated in place.
            let mut rep = shared.lock();
            for r in &rows {
                let n = self.senders.entry(r.from.clone()).or_default();
                *n += 1;
                let key = format!("HFDL {}", r.from);
                let when = super::hfdigi::utc_clock(r.unix.floor() as i64 + local_offset_s());
                let what = format!("{} on {} kHz", r.message, khz_text(r.channel_hz / 1e3));
                let text = if *n == 1 { format!("{key}: {what}, at {when}") } else { format!("{key}: {n} messages, the last at {when}: {what}") };
                super::hfdigi::put_event(&mut rep, &key, text, *n > 1, self.ran_s);
            }
            rep.seq += 1;
        }
        let mut l = sh.log.lock().unwrap_or_else(|p| p.into_inner());
        for r in rows {
            l.rows.add(r);
        }
        l.seq += 1;
    }
}

/// HFDL no longer runs on the channel: rows and view go.
pub(super) fn clear_shared(shared: &DigitalShared) {
    shared.hfdl.clear();
    let mut r = shared.lock();
    r.hfdl = HfdlView::default();
    r.seq += 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_it_runs() {
        let a = |s, m, f| active(s, m, f);
        assert!(a(DigitalSetting::Auto, Mode::Usb, 17.967e6) && a(DigitalSetting::Auto, Mode::Usb, 17.9673e6));
        assert!(!a(DigitalSetting::Auto, Mode::Usb, 17.9674e6) && !a(DigitalSetting::Auto, Mode::Lsb, 17.967e6));
        assert!(!a(DigitalSetting::Auto, Mode::Usb, 14.074e6) && !a(DigitalSetting::Ft8, Mode::Usb, 17.967e6));
        assert!(a(DigitalSetting::Hfdl, Mode::Am, 9.0e6) && !a(DigitalSetting::Hfdl, Mode::Wfm, 9.0e6));
        // Alone: the other decoders of short wave stay off there.
        assert!(!super::super::sstv::active(DigitalSetting::Auto, Mode::Usb, 17.967e6));
        assert!(!super::super::hfdigi::active(DigitalSetting::Auto, Mode::Usb, 17.967e6).any());
        // Its channels are nobody else's dial.
        for k in stations::channels() {
            let f = k as f64 * 1e3;
            assert!(!super::super::hfdigi::mode_dial(f) && !super::super::fax::dial(f), "{k}");
        }
    }

    #[test]
    fn channels_of_a_group() {
        let g = group(17.967e6, 17.5e6, 2e6);
        assert_eq!(g, [17901e3, 17912e3, 17916e3, 17919e3, 17922e3, 17928e3, 17934e3, 17958e3, 17967e3, 17985e3]);
        // Near a published channel: that one, once.
        assert_eq!(group(17.96712e6, 17.5e6, 2e6), g);
        // Outside the band received: only what is inside, and the tuned one.
        assert_eq!(group(17.928e6, 17.0e6, 2e6), [17901e3, 17912e3, 17916e3, 17928e3]);
        // Elsewhere: the tuned frequency alone.
        assert_eq!(group(14.2e6, 14e6, 2e6), [14.2e6]);
    }

    #[test]
    fn a_retune_in_the_group_keeps_the_slice() {
        let (sh, iq) = (HfdlShared::default(), vec![1i8; 20_000]);
        let mut s = Slicer::default();
        let a = s.feed(&iq, 2_000_000, 17_500_000, 17.967e6, &sh);
        let b = s.feed(&iq, 2_000_000, 17_500_000, 17.928e6, &sh);
        assert_eq!((a.serial, a.centre_hz), (b.serial, b.centre_hz));
        assert!((a.centre_hz - (17_943_000.0 + SUBCARRIER_HZ)).abs() < 1.0 && a.rate == 125_000.0, "{} {}", a.centre_hz, a.rate);
        // A frequency just outside the table's (HFDL forced) too.
        let b = s.feed(&iq, 2_000_000, 17_500_000, 17.9e6, &sh);
        assert!(a.serial == b.serial && b.channels.len() == a.channels.len() + 1);
        // 8825 to 8977 kHz: the groups of the two ends differ, the slice not.
        let a = s.feed(&iq, 2_000_000, 9_400_000, 8.825e6, &sh);
        let b = s.feed(&iq, 2_000_000, 9_400_000, 8.977e6, &sh);
        assert!(a.serial == b.serial && a.channels != b.channels && a.channels.iter().any(|c| b.channels.contains(c)));
        let c = s.feed(&iq, 2_000_000, 17_500_000, 17.2e6, &sh);
        assert_ne!(a.serial, c.serial);
    }

    /// An invented aircraft (address 4B0A11) logging off Al Muharraq.
    fn log_off() -> Burst {
        burst("078f2200010006b03a3fd25088068d14")
    }

    /// The same one asking to resume, as ABC123.
    fn named() -> Burst {
        burst("078fff000100380e614fd25088ffd5414243313233f707727a066c390f0600f00300110200f00300080000f00f00000000000000000000000000000000000000addf")
    }

    fn burst(hex: &str) -> Burst {
        let octets: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        let pdu = etere_dsp::hfdl::pdu::Pdu::parse(&octets).unwrap();
        Burst { channel_hz: 17_967e3, time_s: 1.0, rate: 300, slots: 1, offset_hz: 2.0, snr_db: 15.0, octets, pdu }
    }

    #[test]
    fn rows_live_as_long_as_their_group() {
        let sh = DigitalShared::new();
        sh.hfdl.keep_bursts();
        let mut part = HfdlPart::default();
        let mut slicer = Slicer::default();
        let iq = vec![0i8; 40_000];
        let mut unix = 1_797_933_600.0;
        let mut go = |part: &mut HfdlPart, dial: f64| {
            let s = slicer.feed(&iq, 2_000_000, 17_500_000, dial, &sh.hfdl);
            part.block(&s, unix, &sh);
            unix += 0.01;
            s
        };
        let rows = || sh.hfdl.log.lock().unwrap().rows.len();
        go(&mut part, 17.967e6);
        assert_eq!((sh.report().hfdl.channels, sh.report().hfdl.bursts), (10, 0));
        part.out.push(log_off());
        part.publish(1_797_933_600.0, 1_797_933_600.0, &sh);
        assert_eq!(rows(), 1);
        // Neighbours: the rows stay, and the receiver goes on.
        let serial = part.run.as_ref().unwrap().serial;
        let old = go(&mut part, 17.928e6);
        assert_eq!((rows(), part.run.as_ref().unwrap().serial), (1, serial));
        let l = sh.hfdl.log.lock().unwrap();
        let line = row_line(&l.rows.messages[0]);
        assert!(line.starts_with("#hfdlrow;17967;4B0A11;Al Muharraq;Log-off: other reason;;;"), "{line}");
        let c = csv(&l.rows, Some((45.0, 9.0)));
        assert!(c.lines().nth(1).unwrap().starts_with("10:00:01;17967;4B0A11;Al Muharraq;Log-off: other reason;;;;1;"), "{c}");
        drop(l);
        assert_eq!(sh.hfdl.bursts.lock().unwrap().as_ref().unwrap()[0], "#hfdl;1.00;17967;300;1;+2.0;15.0;078f2200010006b03a3fd25088068d14");
        // Elsewhere: they go. HFDL stopped and started again: the aircraft
        // is still known. Decoding switched off: what was on its way is not
        // taken.
        go(&mut part, 17.2e6);
        assert_eq!(rows(), 0);
        part.out.push(named());
        part.publish(unix_of(&part), 0.0, &sh);
        assert!(part.stop() && !part.stop());
        go(&mut part, 17.967e6);
        part.out.push(log_off());
        part.publish(unix_of(&part), 0.0, &sh);
        assert_eq!(sh.hfdl.log.lock().unwrap().rows.messages.back().unwrap().from, "ABC123");
        sh.hfdl.stop();
        let fed = part.ran_s;
        part.block(&old, unix_of(&part), &sh);
        assert_eq!(part.ran_s, fed);
    }

    fn unix_of(p: &HfdlPart) -> f64 {
        p.run.as_ref().map_or(0.0, |r| r.first_unix)
    }

    #[test]
    fn local_time_is_whole_quarters() {
        let d = local_offset_s();
        assert!(d % 900 == 0 && (-12 * 3600..=14 * 3600).contains(&d), "{d}");
    }
}
