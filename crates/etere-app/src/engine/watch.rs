//! Sorveglianza (channel watch) on the DSP thread: runs the pure logic of
//! `etere_dsp::watch` on every display spectrum frame and moves the
//! listening VFO (offset, mode, width; no hardware retune) when a watched
//! channel starts transmitting. Receive only: gains and amplifier are never
//! touched. Zero work while off.

use std::time::Instant;

use etere_dsp::watch::{Channel, Config, Counters, Event, State, Watch};
use etere_dsp::Mode;

use super::{Command, Shared};

/// One watched channel (a favourite, or a `--watch` entry).
#[derive(Clone, Debug, PartialEq)]
pub struct WatchTarget {
    pub name: String,
    pub freq_hz: f64,
    pub mode: Mode,
    pub bandwidth_hz: f32,
    /// "Ignorato dalla Sorveglianza": listed but never measured or jumped to.
    pub ignored: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WatchCmd {
    /// Starts watching `WatchReport::request` (those inside the band).
    On,
    Off,
    /// "Salta": excludes the listened channel until switched off.
    Skip,
    /// "Ignora" (true) or its undoing (false) for the channel at this
    /// frequency (Hz): persistent, unlike `Skip`; leaves it at once.
    Ignore(f64, bool),
    /// Threshold (dB) and hold (s).
    Config(f32, f32),
}

/// One event, for the test mode and the UI (stream time in s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WatchLog {
    pub t: f64,
    /// Position in the recording at that frame (end of the block), s, when
    /// the source is a file.
    pub t_file: Option<f64>,
    /// Output audio sample (the `ETERE_RECORD_WAV` timeline) from which the
    /// audio follows the tuning after this frame.
    pub out_sample: u64,
    pub event: Event,
}

/// Shared with the UI and the test mode.
#[derive(Clone, Debug, Default)]
pub struct WatchReport {
    /// Channels the next `WatchCmd::On` watches (written by the requester).
    pub request: Vec<WatchTarget>,
    pub on: bool,
    /// The watched channels (the requested ones inside the band).
    pub channels: Vec<WatchTarget>,
    pub counters: Vec<Counters>,
    pub skipped: Vec<bool>,
    pub ignored: Vec<bool>,
    pub listening: Option<usize>,
    /// Stream time of the latest frame and of the start of the listening, s.
    pub now_t: f64,
    pub since_t: f64,
    /// Bumped at every jump; the tuning it applied (absolute VFO, mode, width).
    pub jump_seq: u64,
    pub jump: Option<(f64, Mode, f32)>,
    /// Why the watch went off when not asked by the user (Italian).
    pub off_reason: Option<String>,
    /// Every event since the start (bounded).
    pub log: Vec<WatchLog>,
    /// Per-frame cost: frames, total and maximum nanoseconds.
    pub frames: u64,
    pub total_ns: u64,
    pub max_ns: u64,
    /// Frames over 50 us (the first frame, which builds the plan, excluded).
    pub slow_frames: u64,
    pub seq: u64,
}

const LOG_CAP: usize = 20_000;
/// Counters are published at least this often (stream seconds).
const PUBLISH_S: f64 = 0.5;

/// A jump to apply to the receiver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jump {
    pub offset: f64,
    pub mode: Mode,
    pub bandwidth: f32,
}

pub struct WatchRun {
    w: Option<Watch>,
    targets: Vec<WatchTarget>,
    cfg: Config,
    last_pub: f64,
    frames: u64,
    total_ns: u64,
    max_ns: u64,
    slow: u64,
    /// First log entry still without its place in the recording.
    unstamped: Option<usize>,
}

impl Default for WatchRun {
    fn default() -> Self {
        WatchRun::new()
    }
}

impl WatchRun {
    pub fn new() -> WatchRun {
        WatchRun { w: None, targets: Vec::new(), cfg: Config::default(), last_pub: f64::NEG_INFINITY, frames: 0, total_ns: 0, max_ns: 0, slow: 0, unstamped: None }
    }

    /// Watch is on.
    pub fn is_on(&self) -> bool {
        self.w.is_some()
    }

    fn off(&mut self, shared: &Shared, reason: Option<&str>) {
        if self.w.take().is_some() {
            if let Some(r) = reason {
                crate::applog!("sorveglianza spenta: {r}");
            } else {
                crate::applog!("sorveglianza spenta");
            }
            let mut rep = lock(shared);
            rep.on = false;
            rep.listening = None;
            rep.off_reason = reason.map(str::to_string);
            rep.seq = rep.seq.wrapping_add(1);
        }
    }

    /// Called with every command before it is applied: a retune (VFO,
    /// centre, mode, rate), Auto or a scan switches the watch off.
    pub fn before_command(&mut self, c: &Command, center: u64, offset: f64, mode: Mode, rate: u32, shared: &Shared) {
        if self.w.is_none() {
            return;
        }
        let reason = match *c {
            Command::Center(hz) if hz != center => "centre changed",
            Command::Offset(off) if (off - offset).abs() > 0.5 => "tuning changed",
            Command::Mode(m, _) if m != mode => "mode changed",
            Command::Rate(r) if r != rate => "sample rate changed",
            Command::AutoStart(_) | Command::AmpCompare(_) | Command::GainGrid(_) | Command::GainGridFrom(..) => "Auto started",
            Command::ScanStart(_) => "scan started",
            _ => return,
        };
        self.off(shared, Some(reason));
    }

    /// A `Command::Watch`. `busy`: Auto or a scan is running.
    pub fn command(&mut self, c: WatchCmd, center: u64, rate: u32, busy: bool, shared: &Shared) {
        match c {
            WatchCmd::On => {
                if busy {
                    let mut rep = lock(shared);
                    rep.on = false;
                    rep.off_reason = Some("not available during Auto or the scan".into());
                    rep.seq = rep.seq.wrapping_add(1);
                    return;
                }
                let req = lock(shared).request.clone();
                self.targets = req
                    .into_iter()
                    .filter(|t| etere_dsp::watch::in_band(t.freq_hz, center as f64, rate as f64))
                    .collect();
                let chans = self.targets.iter().map(|t| Channel { freq_hz: t.freq_hz, bandwidth_hz: t.bandwidth_hz as f64 }).collect();
                let mut w = Watch::new(chans, self.cfg);
                for (k, t) in self.targets.iter().enumerate() {
                    if t.ignored {
                        w.set_skipped(k, true);
                    }
                }
                self.w = Some(w);
                self.last_pub = f64::NEG_INFINITY;
                (self.frames, self.total_ns, self.max_ns, self.slow) = (0, 0, 0, 0);
                crate::applog!(
                    "sorveglianza accesa: {} canali, soglia {:.1} dB, tenuta {:.1} s",
                    self.targets.len(),
                    self.cfg.open_db,
                    self.cfg.hold_s
                );
                let n = self.targets.len();
                let mut rep = lock(shared);
                rep.on = true;
                rep.channels = self.targets.clone();
                rep.counters = vec![Counters::default(); n];
                rep.skipped = vec![false; n];
                rep.ignored = self.targets.iter().map(|t| t.ignored).collect();
                rep.listening = None;
                rep.off_reason = None;
                rep.log.clear();
                self.unstamped = None;
                rep.frames = 0;
                rep.total_ns = 0;
                rep.max_ns = 0;
                rep.slow_frames = 0;
                rep.seq = rep.seq.wrapping_add(1);
            }
            WatchCmd::Off => self.off(shared, None),
            WatchCmd::Skip => {
                if let Some(w) = self.w.as_mut() {
                    if let Some(ch) = w.skip() {
                        crate::applog!("sorveglianza: saltato {} «{}»", mhz(self.targets[ch].freq_hz), self.targets[ch].name);
                        let mut rep = lock(shared);
                        if let Some(s) = rep.skipped.get_mut(ch) {
                            *s = true;
                        }
                        rep.listening = None;
                        rep.seq = rep.seq.wrapping_add(1);
                    }
                }
            }
            WatchCmd::Ignore(freq_hz, ignored) => {
                let Some(w) = self.w.as_mut() else { return };
                let mut rep = lock(shared);
                for (k, t) in self.targets.iter_mut().enumerate() {
                    if (t.freq_hz - freq_hz).abs() >= 1.0 || t.ignored == ignored {
                        continue;
                    }
                    t.ignored = ignored;
                    // Undoing "Ignora" also undoes an earlier "Salta".
                    w.set_skipped(k, ignored);
                    crate::applog!("sorveglianza: {} {} «{}»", if ignored { "ignorato" } else { "di nuovo sorvegliato" }, mhz(t.freq_hz), t.name);
                    if let Some(x) = rep.ignored.get_mut(k) {
                        *x = ignored;
                    }
                    if let Some(x) = rep.skipped.get_mut(k) {
                        *x = false;
                    }
                    if let Some(c) = rep.channels.get_mut(k) {
                        c.ignored = ignored;
                    }
                }
                rep.listening = match w.state() {
                    State::Listening { ch, .. } => Some(ch),
                    State::Waiting => None,
                };
                rep.seq = rep.seq.wrapping_add(1);
            }
            WatchCmd::Config(open_db, hold_s) => {
                self.cfg = Config { open_db, hold_s: hold_s as f64 }.clamped();
                if let Some(w) = self.w.as_mut() {
                    w.set_config(self.cfg);
                }
            }
        }
    }

    /// Test runs on a recording: the events logged since the last call get
    /// their position in it (`t_file`, s; the end of the block).
    pub fn stamp_file_time(&mut self, t_file: f64, shared: &Shared) {
        if let Some(from) = self.unstamped.take() {
            for l in lock(shared).log.iter_mut().skip(from) {
                l.t_file = Some(t_file);
            }
        }
    }

    /// One display frame at stream time `t`; returns the jump to apply.
    /// `out_sample`: output audio samples so far (for the test runs' log).
    pub fn frame(&mut self, frame: &[f32], center: u64, rate: u32, t: f64, out_sample: u64, shared: &Shared) -> Option<Jump> {
        let w = self.w.as_mut()?;
        let t0 = Instant::now();
        w.frame(frame, center as f64, rate as f64, t);
        let events = w.events();
        let ns = t0.elapsed().as_nanos() as u64;
        self.frames += 1;
        if self.frames > 1 {
            self.total_ns += ns;
            self.max_ns = self.max_ns.max(ns);
            self.slow += (ns > 50_000) as u64;
        }
        let mut jump = None;
        let changed = !events.is_empty();
        for e in events {
            if let Event::Jump { ch, level_db } = *e {
                let tg = &self.targets[ch];
                crate::applog!("sorveglianza: salto a {} «{}», livello {:.1} dB", mhz(tg.freq_hz), tg.name, level_db);
                jump = Some((ch, Jump { offset: tg.freq_hz - center as f64, mode: tg.mode, bandwidth: tg.bandwidth_hz }));
            }
        }
        if changed || t - self.last_pub >= PUBLISH_S {
            self.last_pub = t;
            let mut rep = lock(shared);
            if rep.log.len() + events.len() <= LOG_CAP && !events.is_empty() {
                self.unstamped.get_or_insert(rep.log.len());
                rep.log.extend(events.iter().map(|&event| WatchLog { t, t_file: None, out_sample, event }));
            }
            rep.counters.clone_from_slice(w.counters());
            rep.now_t = t;
            match w.state() {
                State::Listening { ch, since, .. } => {
                    rep.listening = Some(ch);
                    rep.since_t = since;
                }
                State::Waiting => rep.listening = None,
            }
            if let Some((ch, j)) = jump {
                rep.jump_seq += 1;
                rep.jump = Some((self.targets[ch].freq_hz, j.mode, j.bandwidth));
            }
            rep.frames = self.frames;
            rep.total_ns = self.total_ns;
            rep.max_ns = self.max_ns;
            rep.slow_frames = self.slow;
            rep.seq = rep.seq.wrapping_add(1);
        }
        jump.map(|(_, j)| j)
    }
}

fn lock(shared: &Shared) -> std::sync::MutexGuard<'_, WatchReport> {
    shared.watch.lock().unwrap_or_else(|p| p.into_inner())
}

/// "145.5000 MHz".
pub fn mhz(hz: f64) -> String {
    format!("{:.4} MHz", hz / 1e6)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use etere_dsp::Mode;

    use super::{WatchCmd, WatchTarget};
    use crate::audio::{AudioSink, Capture};
    use crate::engine::{AutoRequest, Command, Engine, EngineParams, RunState, ScanRequest};
    use crate::source::{SourceKind, SourceParams};

    const CENTRE: u64 = 100_000_000;
    const OFFSET: f64 = 250_000.0;

    fn engine() -> Engine {
        let params = EngineParams {
            kind: SourceKind::Simulator,
            source: SourceParams { center_hz: CENTRE, rate: 8_000_000, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 },
            offset: OFFSET,
            mode: Mode::Nfm,
            bandwidth: 12_500.0,
            squelch: None,
            fft_size: 8192,
            fps: 30,
            volume: 1.0,
            digital: crate::engine::digital::DigitalSetting::Off,
            first: [None; crate::engine::FIRST_COMMANDS],
        };
        let e = Engine::start(params, AudioSink::Null(Arc::new(Mutex::new(Capture::new()))), None);
        let t = Instant::now();
        while e.shared.state() != RunState::Running {
            assert!(t.elapsed() < Duration::from_secs(15), "simulator did not start");
            std::thread::sleep(Duration::from_millis(20));
        }
        e
    }

    /// Waits until the report says `on` (or 5 s); returns it and the reason.
    fn wait(e: &Engine, on: bool) -> (bool, Option<String>) {
        let t = Instant::now();
        loop {
            let r = e.shared.watch.lock().unwrap();
            if r.on == on || t.elapsed() > Duration::from_secs(5) {
                return (r.on, r.off_reason.clone());
            }
            drop(r);
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn switch_on(e: &Engine) {
        let t = |f: f64| WatchTarget { name: format!("{f}"), freq_hz: f, mode: Mode::Nfm, bandwidth_hz: 12_500.0, ignored: false };
        e.shared.watch.lock().unwrap().request = vec![t(99_550_000.0), t(101_000_000.0)];
        e.send(Command::Watch(WatchCmd::On));
        assert_eq!(wait(e, true), (true, None));
        assert_eq!(e.shared.watch.lock().unwrap().channels.len(), 2);
    }

    /// A manual retune, Auto and a scan switch Sorveglianza off; commands
    /// that do not move the channel (the same offset sent again, the
    /// squelch) leave it on.
    #[test]
    fn retune_auto_and_scan_switch_it_off() {
        let e = engine();
        switch_on(&e);
        e.send(Command::Offset(OFFSET));
        e.send(Command::Squelch(Some(-60.0)));
        e.send(Command::SquelchAuto(true));
        std::thread::sleep(Duration::from_millis(300));
        assert!(e.shared.watch.lock().unwrap().on, "switched off by a command that does not retune");
        e.send(Command::Offset(OFFSET + 25_000.0));
        assert_eq!(wait(&e, false), (false, Some("tuning changed".into())));
        switch_on(&e);
        e.send(Command::Mode(Mode::Am, 10_000.0));
        assert_eq!(wait(&e, false), (false, Some("mode changed".into())));
        switch_on(&e);
        e.send(Command::Center(CENTRE + 1_000_000));
        assert_eq!(wait(&e, false), (false, Some("centre changed".into())));
        e.send(Command::Center(CENTRE));
        switch_on(&e);
        e.send(Command::AutoStart(AutoRequest { id: 1, hint: Some(Mode::Nfm), gains: false, try_amp: false }));
        assert_eq!(wait(&e, false), (false, Some("Auto started".into())));
        // Not while Auto runs.
        e.send(Command::Watch(WatchCmd::On));
        std::thread::sleep(Duration::from_millis(300));
        let r = e.shared.watch.lock().unwrap().clone();
        assert!(!r.on && r.off_reason.as_deref() == Some("not available during Auto or the scan"), "{r:?}");
        e.send(Command::AutoCancel);
        std::thread::sleep(Duration::from_millis(300));
        switch_on(&e);
        e.send(Command::ScanStart(ScanRequest::new(2, 118_000_000.0, 120_000_000.0, 10.0)));
        assert_eq!(wait(&e, false), (false, Some("scan started".into())));
        e.send(Command::ScanStop);
        e.join();
    }
}
