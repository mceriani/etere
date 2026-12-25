//! VOR, the radio beacons of the airways: the engine's side
//! ([`etere_dsp::vor`] does the measuring) and what the window shows.
//!
//! Where it runs ([`active`]): with Decoding on Automatic in AM with the dial
//! within 5 kHz of a beacon's channel, alone; the setting "VOR" forces it on
//! the tuned frequency. It takes the digital channel (72 kS/s straight from
//! the raw IQ), so it costs the DSP thread nothing.
//!
//! The bearings say where the receiver is: they stay in memory, never in the
//! log nor in the settings, and go to a file only with "Export".

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use etere_dsp::vor::stations::{self, Heard, Named, Station};
use etere_dsp::vor::{self, State, Status, VorDecoder};
use etere_dsp::{Complex32, Decim, Mode};

use super::digital::{DigitalSetting, DigitalShared};

/// Automatic runs it this close to a channel, Hz.
const NEAR_HZ: f64 = 5_000.0;
/// A beacon without a bearing is "measuring" for this long, then too weak, s.
pub const MEASURING_S: usize = 45;
/// Beacons kept in the list.
pub const MAX_ROWS: usize = 40;

/// The channel measured with the dial here, Hz.
pub fn channel(tuned_hz: f64) -> f64 {
    vor::channel(tuned_hz, NEAR_HZ).unwrap_or(tuned_hz.round())
}

/// VOR runs (see the module documentation).
pub fn active(setting: DigitalSetting, mode: Mode, tuned_hz: f64) -> bool {
    match setting {
        DigitalSetting::Vor => mode != Mode::Wfm,
        DigitalSetting::Auto => mode == Mode::Am && vor::channel(tuned_hz, NEAR_HZ).is_some(),
        _ => false,
    }
}

/// A beacon of the list.
#[derive(Clone, Debug, Default)]
pub struct VorRow {
    pub khz: u32,
    /// The last thing known: its bearing is the last one measured, which may
    /// be older than the rest.
    pub last: Status,
    /// When it was last heard, unix s.
    pub heard: f64,
    /// Sampling rate then, Hz.
    pub rate: f64,
    /// The user's choice ([`Station::key`]).
    pub chosen: Option<(&'static str, i32)>,
    pub named: Named,
    /// The beacons of the frequency.
    pub table: Arc<Vec<Station>>,
    /// The visit of its channel the bearing is from.
    pub visit: u64,
}

impl VorRow {
    fn heard(&self) -> Heard {
        Heard { khz: self.khz, ident: self.last.ident.clone(), bearing: self.last.bearing, sub_hz: self.last.sub_hz, cn0: self.last.cn0.unwrap_or(0.0), rate: self.rate, chosen: self.chosen }
    }
}

/// What a beacon's name depends on: frequency, identifier, bearing, a
/// sub-carrier or not, the user's choice.
type NameKey = (u32, Option<String>, Option<i32>, bool, Option<(&'static str, i32)>);

/// The list (shared by the worker and the window).
#[derive(Clone, Debug, Default)]
pub struct VorLog {
    /// Bumped on every change.
    pub seq: u64,
    /// In the order they were first heard.
    pub rows: Vec<VorRow>,
    /// What the names were worked out from.
    named_for: Vec<NameKey>,
    named_at: Option<(f64, f64)>,
}

impl VorLog {
    /// A second of the beacon on `khz`.
    /// `visit`: another number each time a channel is tuned.
    fn take(&mut self, khz: u32, s: &Status, unix: f64, rate: f64, visit: u64) {
        if s.state < State::Weak {
            if let Some(r) = self.rows.iter_mut().find(|r| s.flash && r.khz == khz && r.visit == visit) {
                (r.last.bearing, r.last.accuracy) = (None, None);
            }
            return;
        }
        let i = match self.rows.iter().position(|r| r.khz == khz) {
            Some(i) => i,
            None => {
                if self.rows.len() >= MAX_ROWS {
                    let old = (0..self.rows.len()).min_by(|&a, &b| self.rows[a].heard.total_cmp(&self.rows[b].heard)).expect("not empty");
                    self.rows.remove(old);
                }
                self.rows.push(VorRow { khz, table: Arc::new(stations::at(khz)), ..Default::default() });
                self.rows.len() - 1
            }
        };
        let r = &mut self.rows[i];
        let was = std::mem::replace(&mut r.last, s.clone());
        // What a second does not say stays as it was.
        let l = &mut r.last;
        if l.bearing.is_some() {
            r.visit = visit;
        } else if !(s.flash && r.visit == visit) {
            // (Unless it was a passing aircraft's.)
            (l.bearing, l.accuracy) = (was.bearing, was.accuracy);
        }
        l.ident = l.ident.take().or(was.ident);
        l.sub_hz = l.sub_hz.or(was.sub_hz);
        l.depth = l.depth.or(was.depth);
        r.heard = unix;
        r.rate = rate;
    }

    /// Who is who, when something that tells them apart changed.
    fn name(&mut self, receiver: Option<(f64, f64)>) {
        let key: Vec<NameKey> = self.rows.iter().map(|r| (r.khz, r.last.ident.clone(), r.last.bearing.map(|b| b.round() as i32), r.last.sub_hz.is_some(), r.chosen)).collect();
        if key == self.named_for && receiver == self.named_at {
            return;
        }
        let heard: Vec<Heard> = self.rows.iter().map(VorRow::heard).collect();
        let tables: Vec<_> = self.rows.iter().map(|r| r.table.clone()).collect();
        let names = stations::name_from(&heard, receiver, |i| tables[i].to_vec());
        for (r, n) in self.rows.iter_mut().zip(names) {
            r.named = n;
        }
        self.named_for = key;
        self.named_at = receiver;
    }
}

/// The header values (part of the digital report): never a bearing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VorView {
    pub running: bool,
    pub khz: u32,
    pub state: State,
    /// Seconds the measurement is made of.
    pub seconds: usize,
}

/// Costs and memory (test output).
#[derive(Debug, Default)]
pub struct VorStats {
    /// Signal given to it, ms (0: it never ran).
    ran_ms: AtomicU64,
    ns: AtomicU64,
    worst_us: AtomicU64,
    mem: AtomicU64,
}

#[derive(Default)]
pub struct VorShared {
    log: Mutex<VorLog>,
    pub stats: VorStats,
    /// Test runs: one line per second (`#vor;...`), kept when on.
    lines: Mutex<Option<Vec<String>>>,
}

impl VorShared {
    pub fn log(&self) -> MutexGuard<'_, VorLog> {
        self.log.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// "Clear": every beacon goes.
    pub fn clear(&self) {
        let mut l = self.log();
        *l = VorLog { seq: l.seq + 1, ..Default::default() };
    }

    /// The user's choice of the station on a frequency (None: undone).
    pub fn choose(&self, khz: u32, station: Option<(&'static str, i32)>, receiver: Option<(f64, f64)>) {
        let mut l = self.log();
        if let Some(r) = l.rows.iter_mut().find(|r| r.khz == khz) {
            r.chosen = station;
        }
        l.name(receiver);
        l.seq += 1;
    }

    /// Reception started again: the list of before goes on.
    pub fn restore(&self, old: &VorLog) {
        let mut l = self.log();
        if l.rows.is_empty() {
            *l = VorLog { seq: l.seq + 1, ..old.clone() };
        }
    }

    /// Test runs: keeps every second's line.
    pub fn keep_lines(&self) {
        *self.lines.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
    }

    /// The lines of a test run's end: seconds, rows, cost.
    pub fn print(&self) {
        let st = &self.stats;
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64;
        let signal = get(&st.ran_ms) / 1e3;
        if signal <= 0.0 {
            return;
        }
        for l in self.lines.lock().unwrap_or_else(|p| p.into_inner()).iter().flatten() {
            println!("{l}");
        }
        for r in &self.log().rows {
            println!("{}", row_line(r));
        }
        println!(
            "vor: decoder {:.2} % of a core, longest block {:.1} ms, memory {:.2} MB; {signal:.1} s of signal",
            get(&st.ns) / 1e7 / signal,
            get(&st.worst_us) / 1e3,
            get(&st.mem) / 1_048_576.0
        );
    }
}

/// `#vor;<s>;<MHz>;<state>;<bearing>;<accuracy>;<ident>;<30 Hz depth, %>;
/// <sub-carrier, Hz>;<C/N0, dBHz>`.
fn second_line(khz: u32, s: &Status) -> String {
    let n = |v: Option<f64>, d: usize| v.map_or_else(String::new, |v| format!("{v:.d$}"));
    format!(
        "#vor;{:.0};{:.3};{};{};{};{};{};{};{}",
        s.time_s,
        f64::from(khz) / 1e3,
        s.state.word(),
        n(s.bearing, 1),
        n(s.accuracy, 1),
        s.ident.as_deref().unwrap_or(""),
        n(s.depth, 1),
        n(s.sub_hz, 2),
        n(s.cn0, 1)
    )
}

/// `#vorrow;<MHz>;<ident>;<name>;<how>;<bearing>;<candidates>`.
fn row_line(r: &VorRow) -> String {
    let s = r.named.station;
    let ident = s.map(|s| s.ident).or(r.last.ident.as_deref()).unwrap_or("");
    format!(
        "#vorrow;{:.3};{ident};{};{};{};{}",
        f64::from(r.khz) / 1e3,
        s.map_or("", |s| s.name),
        r.named.how.word(),
        r.last.bearing.map_or_else(String::new, |b| format!("{b:.1}")),
        r.named.possible.iter().map(|s| s.ident).collect::<Vec<_>>().join(",")
    )
}

/// "Export": one line per beacon (`;`, decimal comma, UTF-8 with BOM).
pub fn csv(log: &VorLog) -> String {
    use super::hfdigi::csv_field;
    use super::sonde::num_csv;
    let mut out = String::from("\u{feff}last_heard_utc;frequency_MHz;ident;name;name_from;bearing_magnetic_deg;bearing_true_deg;accuracy_deg;latitude;longitude;depth_30Hz_pct;subcarrier_Hz;carrier_dBHz;tuning_error_Hz\r\n");
    for r in &log.rows {
        let (l, s) = (&r.last, r.named.station);
        let n = |v: Option<f64>, d: usize| v.map_or_else(String::new, |v| num_csv(v, d));
        out.push_str(&format!(
            "{};{};{};{};{};{};{};{};{};{};{};{};{};{}\r\n",
            super::hfdigi::utc_clock(r.heard.floor() as i64),
            num_csv(f64::from(r.khz) / 1e3, 3),
            csv_field(s.map(|s| s.ident).or(l.ident.as_deref()).unwrap_or("")),
            csv_field(s.map_or("", |s| s.name)),
            r.named.how.word(),
            n(l.bearing, 1),
            n(l.bearing.zip(s).map(|(b, s)| s.true_bearing(b)), 1),
            n(l.accuracy, 1),
            n(s.map(|s| s.lat), 4),
            n(s.map(|s| s.lon), 4),
            n(l.depth, 0),
            n(l.sub_hz, 1),
            n(l.cn0, 1),
            n(l.offset_hz, 0)
        ));
    }
    out
}

/// What the part needs of a block of the digital channel.
pub struct VorIn<'a> {
    pub gen: u64,
    pub samples: &'a [Complex32],
    pub rate: f64,
    /// First input sample of the block, how many, and their rate.
    pub first: u64,
    pub n: u64,
    pub input_rate: f64,
    pub tuned_hz: f64,
    /// Sample clock of the first sample, unix s.
    pub unix: f64,
}

struct Run {
    gen: u64,
    khz: u32,
    /// Input sample the next block starts with.
    next: u64,
    decim: Decim,
    dec: VorDecoder,
    /// Oscillator to the channel, turns.
    phase: f64,
}

/// VOR on the worker's side.
#[derive(Default)]
pub struct VorPart {
    run: Option<Run>,
    mixed: Vec<Complex32>,
    chan: Vec<Complex32>,
    out: Vec<Status>,
    ran_s: f64,
    view: VorView,
    visits: u64,
}

impl VorPart {
    pub fn block(&mut self, b: &VorIn, shared: &DigitalShared) {
        let sh = &shared.vor;
        let t0 = Instant::now();
        let hz = channel(b.tuned_hz);
        let khz = (hz / 1e3).round() as u32;
        // Another channel, or samples that do not follow the last ones.
        if self.run.as_ref().is_none_or(|r| r.gen != b.gen || r.khz != khz || r.next != b.first) {
            let decim = Decim::new(b.rate, vor::CHANNEL_RATE);
            let dec = VorDecoder::new(decim.output_rate());
            sh.stats.mem.fetch_max(dec.memory_bytes() as u64, Ordering::Relaxed);
            self.run = Some(Run { gen: b.gen, khz, next: b.first, decim, dec, phase: 0.0 });
            self.view = VorView { running: true, khz, ..Default::default() };
            self.visits += 1;
            self.show(shared);
        }
        let r = self.run.as_mut().expect("set above");
        r.next = b.first + b.n;
        let turn = (hz - b.tuned_hz) / b.rate;
        self.mixed.clear();
        let step = Complex32::from_polar(1.0, (-std::f64::consts::TAU * turn) as f32);
        // From the exact phase every few samples: no drift in f32.
        for (i, c) in b.samples.chunks(256).enumerate() {
            let p = r.phase + turn * (i * 256) as f64;
            let mut w = Complex32::from_polar(1.0, (-std::f64::consts::TAU * p.fract()) as f32);
            self.mixed.extend(c.iter().map(|v| {
                let y = v * w;
                w *= step;
                y
            }));
        }
        r.phase = (r.phase + turn * b.samples.len() as f64).fract();
        self.chan.clear();
        r.decim.process(&self.mixed, &mut self.chan);
        r.dec.process(&self.chan, &mut self.out);
        self.ran_s += b.samples.len() as f64 / b.rate;
        if let Some(last) = self.out.last() {
            sh.stats.mem.fetch_max(r.dec.memory_bytes() as u64, Ordering::Relaxed);
            self.view.state = last.state;
            self.view.seconds = last.seconds;
            if let Some(l) = sh.lines.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                l.extend(self.out.iter().map(|s| second_line(khz, s)));
            }
            let receiver = *shared.rx_pos.lock().unwrap_or_else(|p| p.into_inner());
            let mut log = sh.log();
            for s in self.out.drain(..) {
                log.take(khz, &s, b.unix + b.n as f64 / b.input_rate, b.input_rate, self.visits);
            }
            log.name(receiver);
            log.seq += 1;
            drop(log);
            self.show(shared);
        }
        let ns = t0.elapsed().as_nanos() as u64;
        sh.stats.ran_ms.store((self.ran_s * 1e3) as u64, Ordering::Relaxed);
        sh.stats.ns.fetch_add(ns, Ordering::Relaxed);
        sh.stats.worst_us.fetch_max(ns / 1_000, Ordering::Relaxed);
    }

    fn show(&self, shared: &DigitalShared) {
        let mut r = shared.lock();
        if r.vor != self.view {
            r.vor = self.view;
            r.seq += 1;
        }
    }

    /// VOR leaves the frequency: the list stays.
    pub fn stop(&mut self, shared: &DigitalShared) {
        if self.run.take().is_some() {
            self.view = VorView::default();
            self.show(shared);
        }
    }
}

/// The state in words: "bearing measured · 24 s".
pub fn state_text(v: &VorView) -> String {
    match v.state {
        State::None => "nothing heard on this channel".into(),
        State::Carrier => format!("a carrier, listening · {} s", v.seconds),
        State::Weak if v.seconds < MEASURING_S => format!("measuring · {} s", v.seconds),
        State::Weak => format!("too weak for a bearing · {} s", v.seconds),
        State::Bearing => format!("bearing measured · {} s", v.seconds),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_it_runs() {
        let a = active;
        assert!(a(DigitalSetting::Auto, Mode::Am, 113.7e6) && a(DigitalSetting::Auto, Mode::Am, 113.7049e6) && a(DigitalSetting::Auto, Mode::Am, 108.05e6));
        // Between channels, on a landing system, among the voices, in FM.
        assert!(!a(DigitalSetting::Auto, Mode::Am, 113.72e6) && !a(DigitalSetting::Auto, Mode::Am, 110.3e6) && !a(DigitalSetting::Auto, Mode::Am, 118.0e6) && !a(DigitalSetting::Auto, Mode::Nfm, 113.7e6));
        assert!(a(DigitalSetting::Vor, Mode::Nfm, 110.3e6) && !a(DigitalSetting::Vor, Mode::Wfm, 113.7e6) && !a(DigitalSetting::Acars, Mode::Am, 113.7e6));
        assert_eq!((channel(113.7031e6), channel(110.3021e6)), (113.7e6, 110.3021e6));
    }

    fn status(state: State, bearing: Option<f64>) -> Status {
        Status { state, bearing, accuracy: bearing.map(|_| 1.0), sub_hz: Some(9_960.0), cn0: Some(30.0), seconds: 12, ..Default::default() }
    }

    #[test]
    fn the_list_keeps_what_was_measured() {
        let mut l = VorLog::default();
        l.take(113_000, &status(State::Carrier, None), 1.0, 2e6, 1);
        assert!(l.rows.is_empty());
        l.take(113_000, &status(State::Bearing, Some(10.0)), 2.0, 2e6, 1);
        l.take(113_000, &status(State::Weak, None), 3.0, 2e6, 1);
        assert_eq!((l.rows[0].last.bearing, l.rows[0].last.state, l.rows[0].heard), (Some(10.0), State::Weak, 3.0));
        // What turned out to be a reflection goes, unless it was measured on
        // another visit.
        l.take(113_000, &Status { flash: true, ..status(State::Weak, None) }, 4.0, 2e6, 2);
        assert_eq!(l.rows[0].last.bearing, Some(10.0));
        l.take(113_000, &Status { flash: true, ..status(State::Weak, None) }, 5.0, 2e6, 1);
        assert_eq!(l.rows[0].last.bearing, None);
        // Forty at most: the one not heard for longest goes.
        for k in 0..MAX_ROWS as u32 {
            l.take(114_000 + k * 50, &status(State::Weak, None), 10.0 + f64::from(k), 2e6, 1);
        }
        assert!(l.rows.len() == MAX_ROWS && l.rows[0].khz == 114_000);
        l.name(None);
        let sh = VorShared::default();
        sh.restore(&l);
        assert_eq!(sh.log().rows.len(), MAX_ROWS);
        let s = l.rows[0].named.possible[0];
        sh.choose(114_000, Some(s.key()), None);
        assert_eq!(sh.log().rows[0].named.station, Some(s));
        sh.clear();
        assert!(sh.log().rows.is_empty());
    }

    #[test]
    fn lines_and_export() {
        let mut l = VorLog::default();
        l.take(117_975, &Status { ident: Some("ABC".into()), offset_hz: Some(-700.4), ..status(State::Bearing, Some(123.44)) }, 1_797_933_601.0, 2e6, 1);
        l.name(None);
        assert_eq!(row_line(&l.rows[0]), "#vorrow;117.975;ABC;;unknown;123.4;");
        assert_eq!(second_line(117_975, &Status { time_s: 7.0, ..status(State::Bearing, Some(123.44)) }), "#vor;7;117.975;bearing;123.4;1.0;;;9960.00;30.0");
        assert_eq!(csv(&l).lines().nth(1), Some("10:00:01;117,975;ABC;;unknown;123,4;;1,0;;;;9960,0;30,0;-700"));
    }

    /// The header and the status line never say the bearing.
    #[test]
    fn no_bearing_in_the_report() {
        let v = VorView { running: true, khz: 113_000, state: State::Bearing, seconds: 24 };
        assert_eq!(state_text(&v), "bearing measured · 24 s");
        assert_eq!(state_text(&VorView { state: State::Weak, ..v }), "measuring · 24 s");
        assert_eq!(state_text(&VorView { state: State::Weak, seconds: 90, ..v }), "too weak for a bearing · 90 s");
    }
}
