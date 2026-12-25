//! Meteor-M weather satellites (LRPT, 137 MHz) during normal listening:
//! the DSP thread's side ([`MeteorLink`]) and the worker thread
//! ("etere-meteor"), fed like "etere-gsm".
//!
//! Active ([`activation`]) when Decoding is Automatic and the dial is within
//! 30 kHz of 137.100 or 137.900 MHz (the receiver then works on that
//! nominal frequency), or when "Meteor" is forced (then on the dial); the
//! listening mode does not matter. The signal's +-80 kHz must be inside
//! the usable received band; paused during a scan. Not active: no copy and
//! no wake-up of the worker. Active: the audio and the other decoders are
//! not changed.
//!
//! The raw I/Q goes to the worker in batches of a quarter of a second
//! (recycled buffers, `try_send`; a batch that does not fit is a hole in
//! the stream: the receiver looks for the sync again, the picture goes
//! on). A new rate or centre restarts the receiver and keeps the picture;
//! another nominal frequency, the dial leaving it, or the recording
//! starting again end the pass, which is then kept as the earlier pass
//! (the one before is dropped). The picture lives only in [`MeteorShared`]
//! (one byte per point and channel); the worker writes the pieces into it
//! at most twice a second.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};

use etere_dsp::meteor::consts::{APID_FIRST_CHANNEL, CHANNELS, FREQUENCIES_HZ, HALF_BAND_HZ, WIDTH};
use etere_dsp::meteor::image::PassImage;
use etere_dsp::meteor::{MeteorConfig, MeteorDecoder, MeteorEvent, PassStats, Status};

use super::digital::DigitalSetting;

/// Buffers in the pool (and queue length).
const POOL: usize = 8;
/// Stream gathered per wake-up of the worker (s).
const BATCH_S: f64 = 0.25;
/// Pieces go into the shared picture at most this often (s of stream).
const PUBLISH_S: f64 = 0.5;
/// Automatic: the dial within this of a nominal frequency (Hz).
const NEAR_HZ: f64 = 30_000.0;
/// "Signal too weak": a carrier held and no good frame for this long (s);
/// in the interleaved mode the first frame comes 18 s after the lock.
const WEAK_S: f64 = 5.0;
const WEAK_INTERLEAVED_S: f64 = 25.0;
/// Rows per texture tile of the window (the picture's own rows).
pub const TILE_ROWS: usize = 1024;

/// Whether Meteor runs, and why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum MeteorState {
    #[default]
    NotTuned = 0,
    Active = 1,
    OutOfBand = 3,
    Scanning = 4,
}

impl MeteorState {
    fn from_u8(v: u8) -> MeteorState {
        match v {
            1 => MeteorState::Active,
            3 => MeteorState::OutOfBand,
            4 => MeteorState::Scanning,
            _ => MeteorState::NotTuned,
        }
    }

    /// Why Meteor does not run although tuned (long and short forms).
    pub fn reason(self) -> Option<(&'static str, &'static str)> {
        match self {
            MeteorState::OutOfBand => Some(("Meteor-M: the signal is not wholly inside the received band (too close to the edge)", "Meteor-M: out of band")),
            MeteorState::Scanning => Some(("Meteor-M: paused during the scan", "Meteor-M: paused")),
            MeteorState::NotTuned | MeteorState::Active => None,
        }
    }
}

/// The activation rule: the state and the nominal frequency received.
/// `centre_hz`: hardware centre; `offset_hz`: the dial's offset from it.
pub fn activation(centre_hz: f64, offset_hz: f64, rate: u32, scanning: bool, setting: DigitalSetting) -> (MeteorState, Option<f64>) {
    let dial = centre_hz + offset_hz;
    let nominal = match setting {
        DigitalSetting::Meteor => Some(dial),
        DigitalSetting::Auto => FREQUENCIES_HZ.iter().copied().find(|f| (dial - f).abs() <= NEAR_HZ),
        _ => None,
    };
    let Some(nominal) = nominal else { return (MeteorState::NotTuned, None) };
    if scanning {
        return (MeteorState::Scanning, Some(nominal));
    }
    if (nominal - centre_hz).abs() + HALF_BAND_HZ > 0.45 * rate as f64 + 1.0 {
        return (MeteorState::OutOfBand, Some(nominal));
    }
    (MeteorState::Active, Some(nominal))
}

/// One pass, as the window shows it.
#[derive(Clone, Default)]
pub struct PassRecord {
    pub img: PassImage,
    pub stats: PassStats,
    pub nominal_hz: f64,
    /// Wall clock at the start ("09:12") and its stamp for file names.
    pub started: String,
    pub stamp: String,
    pub ended: bool,
    pub saved: bool,
    /// Bumped when the picture changes; per tile of [`TILE_ROWS`] rows.
    pub rev: u64,
    pub tile_rev: Vec<u64>,
    /// The row the last piece arrived at (the blue line).
    pub arrival_row: usize,
}

impl PassRecord {
    fn touch(&mut self, row: usize) {
        self.rev += 1;
        let t = row / TILE_ROWS;
        if self.tile_rev.len() <= t {
            self.tile_rev.resize(t + 1, 0);
        }
        self.tile_rev[t] = self.rev;
    }

    /// Duration of the pass (s of stream).
    pub fn seconds(&self) -> f64 {
        (self.stats.last_s - self.stats.first_s).max(0.0)
    }
}

/// What the window shows.
#[derive(Default)]
pub struct MeteorView {
    pub seq: u64,
    pub current: Option<PassRecord>,
    pub earlier: Option<PassRecord>,
    pub status: Status,
    pub nominal_hz: f64,
    /// A carrier held without good frames for a while.
    pub weak: bool,
    /// Stream seconds and CPU seconds of the worker while active.
    pub stream_s: f64,
    pub cpu_s: f64,
    /// Passes finished since the start (test runs).
    pub finished: u64,
}

impl MeteorView {
    /// A pass exists (in progress or kept).
    pub fn has_pass(&self) -> bool {
        self.current.is_some() || self.earlier.is_some()
    }
}

pub struct MeteorShared {
    view: Mutex<MeteorView>,
    state: AtomicU8,
    pub dropped: AtomicU64,
    /// Batches handed to the worker (wake-ups).
    pub sent: AtomicU64,
    gen: AtomicU64,
    clear_gen: AtomicU64,
}

impl Default for MeteorShared {
    fn default() -> Self {
        Self::new()
    }
}

impl MeteorShared {
    pub fn new() -> MeteorShared {
        MeteorShared { view: Mutex::new(MeteorView::default()), state: AtomicU8::new(0), dropped: AtomicU64::new(0), sent: AtomicU64::new(0), gen: AtomicU64::new(0), clear_gen: AtomicU64::new(0) }
    }

    pub fn state(&self) -> MeteorState {
        MeteorState::from_u8(self.state.load(Ordering::Relaxed))
    }

    pub fn lock(&self) -> MutexGuard<'_, MeteorView> {
        self.view.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// "Clear": both passes go; a pass in progress starts again from the
    /// next strip.
    pub fn clear(&self) {
        self.clear_gen.fetch_add(1, Ordering::Relaxed);
        let mut v = self.lock();
        v.current = None;
        v.earlier = None;
        v.seq += 1;
    }

    /// Marks a pass as saved (`earlier`: the earlier one).
    pub fn mark_saved(&self, earlier: bool) {
        let mut v = self.lock();
        let r = if earlier { v.earlier.as_mut() } else { v.current.as_mut() };
        if let Some(r) = r {
            r.saved = true;
        }
        v.seq += 1;
    }
}

enum Msg {
    Block { gen: u64, rate: u32, centre: f64, nominal: f64, gap: bool, restart: bool, buf: Vec<i8> },
    Stop,
}

/// The DSP thread's side.
pub struct MeteorLink {
    shared: Arc<MeteorShared>,
    tx: Option<SyncSender<Msg>>,
    back: Receiver<Vec<i8>>,
    spare: Vec<Vec<i8>>,
    buffers: usize,
    cur: Option<(Vec<i8>, bool, bool)>,
    /// Running for (rate, centre, nominal); the generation changes only
    /// with the nominal frequency (rate and centre restart the receiver).
    running: Option<(u32, u64, u64)>,
    gen: u64,
    gap: bool,
    restart: bool,
    setting: DigitalSetting,
}

impl MeteorLink {
    pub fn new(shared: Arc<MeteorShared>) -> MeteorLink {
        let (tx, rx) = sync_channel::<Msg>(POOL);
        let (back_tx, back) = sync_channel::<Vec<i8>>(POOL + 2);
        let sh = shared.clone();
        let spawned = std::thread::Builder::new().name("etere-meteor".into()).spawn(move || worker(rx, back_tx, sh));
        MeteorLink {
            shared,
            tx: spawned.is_ok().then_some(tx),
            back,
            spare: Vec::new(),
            buffers: 0,
            cur: None,
            running: None,
            gen: 0,
            gap: false,
            restart: false,
            setting: DigitalSetting::Auto,
        }
    }

    pub fn set_setting(&mut self, s: DigitalSetting) {
        self.setting = s;
    }

    /// The source lost samples: the receiver looks for the sync again.
    pub fn mark_gap(&mut self) {
        self.gap = true;
    }

    /// The recording being played started again: the pass ends.
    pub fn mark_restart(&mut self) {
        self.restart = true;
    }

    /// One raw IQ block of the DSP thread; true while Meteor is active
    /// (nothing else changes).
    pub fn feed(&mut self, iq: &[i8], rate: u32, centre: u64, offset: f64, scanning: bool) -> bool {
        let (state, nominal) = activation(centre as f64, offset, rate, scanning, self.setting);
        self.shared.state.store(state as u8, Ordering::Relaxed);
        let (MeteorState::Active, Some(nominal)) = (state, nominal) else {
            if self.running.is_some() {
                self.stop();
            }
            if self.buffers > 0 {
                while self.back.try_recv().is_ok() {
                    self.buffers -= 1;
                }
            }
            self.gap = false;
            self.restart = false;
            return false;
        };
        if self.tx.is_none() {
            return false;
        }
        let key = (rate, centre, nominal.round() as u64);
        if self.running != Some(key) {
            let same_nominal = self.running.is_some_and(|r| r.2 == key.2);
            if !same_nominal {
                if let Some((b, ..)) = self.cur.take() {
                    self.spare.push(b);
                }
                self.gen += 1;
                self.shared.gen.store(self.gen, Ordering::Relaxed);
            } else if self.cur.as_ref().is_some_and(|c| !c.0.is_empty()) {
                // What was gathered at the old rate or centre goes on its own.
                let (r, c, _) = self.running.expect("running");
                self.send(r, c, nominal);
            }
            self.running = Some(key);
        }
        while let Ok(b) = self.back.try_recv() {
            self.spare.push(b);
        }
        if (self.gap || self.restart) && self.cur.as_ref().is_some_and(|c| !c.0.is_empty()) {
            self.send(rate, centre, nominal);
        }
        if self.cur.is_none() {
            let buf = match self.spare.pop() {
                Some(b) => b,
                None if self.buffers < POOL => {
                    self.buffers += 1;
                    Vec::new()
                }
                None => {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                    self.gap = true;
                    return true;
                }
            };
            let mut buf = buf;
            buf.clear();
            self.cur = Some((buf, std::mem::take(&mut self.gap), std::mem::take(&mut self.restart)));
        }
        let want = 2 * (BATCH_S * rate as f64) as usize;
        if let Some((buf, ..)) = self.cur.as_mut() {
            if buf.is_empty() {
                buf.reserve(want.max(iq.len()));
            }
            buf.extend_from_slice(iq);
            if buf.len() >= want {
                self.send(rate, centre, nominal);
            }
        }
        true
    }

    fn send(&mut self, rate: u32, centre: u64, nominal: f64) {
        let Some((buf, gap, restart)) = self.cur.take() else { return };
        let msg = Msg::Block { gen: self.gen, rate, centre: centre as f64, nominal, gap, restart, buf };
        if let Some(tx) = &self.tx {
            match tx.try_send(msg) {
                Ok(()) => {
                    self.shared.sent.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Full(Msg::Block { mut buf, restart, .. })) => {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                    self.gap = true;
                    self.restart |= restart;
                    buf.clear();
                    self.spare.push(buf);
                }
                Err(TrySendError::Disconnected(_)) => self.tx = None,
                Err(TrySendError::Full(Msg::Stop)) => {}
            }
        }
    }

    fn stop(&mut self) {
        self.running = None;
        self.gen += 1;
        self.shared.gen.store(self.gen, Ordering::Relaxed);
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(Msg::Stop);
        }
        if let Some((b, ..)) = self.cur.take() {
            self.spare.push(b);
        }
        self.buffers -= self.spare.len();
        self.spare = Vec::new();
    }
}

/// "137,900" (MHz, decimal comma) for the Italian log line.
fn mhz_it(hz: f64) -> String {
    format!("{:.3}", hz / 1e6).replace('.', ",")
}

/// "11 min", or "40 s" under a minute (log line).
fn dur_it(s: f64) -> String {
    if s < 60.0 {
        format!("{:.0} s", s)
    } else {
        format!("{:.0} min", s / 60.0)
    }
}

/// The decision-log line of a finished pass.
pub fn log_line(r: &PassRecord) -> String {
    format!("Meteor: passaggio ricevuto a {} MHz ({} righe, {} perse, {})", mhz_it(r.nominal_hz), r.img.rows, r.img.rows_lost(), dur_it(r.seconds()))
}

/// "2026-12-20_091200" and "09:12:00" of the local time now.
fn stamps() -> (String, String) {
    let (y, mo, d, h, mi, s) = crate::recorder::local_time();
    (format!("{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}{s:02}"), format!("{h:02}:{mi:02}:{s:02}"))
}

struct Session {
    gen: u64,
    rate: u32,
    centre: f64,
    nominal: f64,
    dec: MeteorDecoder,
    ev: Vec<MeteorEvent>,
    /// Pieces waiting for the next publication.
    pending: Vec<MeteorEvent>,
    last_pub: f64,
    clear_gen: u64,
    cpu0: f64,
    stream0: f64,
    /// Stream time since a carrier is held without a good frame after it.
    carrier_since: Option<f64>,
}

impl Session {
    fn new(gen: u64, rate: u32, centre: f64, nominal: f64, sh: &MeteorShared) -> Session {
        let dec = MeteorDecoder::new(MeteorConfig { rate: rate as f64, offset_hz: nominal - centre });
        let mut v = sh.lock();
        v.nominal_hz = nominal;
        v.status = Status::default();
        v.weak = false;
        v.seq += 1;
        drop(v);
        Session {
            gen,
            rate,
            centre,
            nominal,
            dec,
            ev: Vec::new(),
            pending: Vec::new(),
            last_pub: f64::NEG_INFINITY,
            clear_gen: sh.clear_gen.load(Ordering::Relaxed),
            cpu0: thread_cpu_s(),
            stream0: sh.lock().stream_s,
            carrier_since: None,
        }
    }

    fn process(&mut self, rate: u32, centre: f64, gap: bool, restart: bool, iq: &[i8], sh: &MeteorShared) {
        let cg = sh.clear_gen.load(Ordering::Relaxed);
        if cg != self.clear_gen {
            // "Clear": the pass in progress is dropped (not kept).
            self.clear_gen = cg;
            self.ev.clear();
            self.dec.end_pass(&mut self.ev);
            self.ev.clear();
            self.pending.clear();
        }
        if restart {
            self.finish_pass(sh);
            self.dec.resync();
        } else if gap {
            self.dec.resync();
        }
        if rate != self.rate || (centre - self.centre).abs() > 0.5 {
            self.rate = rate;
            self.centre = centre;
            self.dec.retune(MeteorConfig { rate: rate as f64, offset_hz: self.nominal - centre });
        }
        self.ev.clear();
        self.dec.process_iq(iq, &mut self.ev);
        let mut ended = false;
        for e in self.ev.drain(..) {
            match e {
                MeteorEvent::PassEnded { .. } => ended = true,
                MeteorEvent::State(_) => {}
                other => self.pending.push(other),
            }
        }
        let now = self.dec.now_s();
        if ended {
            self.publish(now, sh);
            self.close(sh);
        } else if now - self.last_pub >= PUBLISH_S {
            self.publish(now, sh);
        }
    }

    /// Ends the pass in progress (kept as the earlier pass).
    fn finish_pass(&mut self, sh: &MeteorShared) {
        let mut ev = Vec::new();
        self.dec.end_pass(&mut ev);
        let now = self.dec.now_s();
        self.publish(now, sh);
        if ev.iter().any(|e| matches!(e, MeteorEvent::PassEnded { .. })) {
            self.close(sh);
        }
    }

    /// The current pass becomes the earlier one; the decision log gets its line.
    fn close(&mut self, sh: &MeteorShared) {
        let mut v = sh.lock();
        if let Some(mut c) = v.current.take() {
            if let Some(st) = self.dec.last_pass() {
                c.stats = st.clone();
            }
            c.ended = true;
            c.rev += 1;
            crate::applog!("{}", log_line(&c));
            v.earlier = Some(c);
            v.finished += 1;
        }
        v.seq += 1;
    }

    fn publish(&mut self, now: f64, sh: &MeteorShared) {
        self.last_pub = now;
        let status = self.dec.status();
        let mut v = sh.lock();
        for e in self.pending.drain(..) {
            match e {
                MeteorEvent::PassStarted { .. } => {
                    let (stamp, clock) = stamps();
                    v.current = Some(PassRecord { nominal_hz: self.nominal, started: clock, stamp, ..Default::default() });
                }
                MeteorEvent::Piece { channel, row, col, points } => {
                    if let Some(c) = v.current.as_mut() {
                        if c.img.put(channel as usize, row / 8, col / 112, &points) {
                            c.touch(row);
                            c.arrival_row = row + 8;
                        }
                    }
                }
                _ => {}
            }
        }
        if let (Some(c), Some(st)) = (v.current.as_mut(), self.dec.pass()) {
            c.stats = st.clone();
        }
        let interleaved = status.mode.is_some_and(|m| m.interleaved);
        let weak_s = if interleaved { WEAK_INTERLEAVED_S } else { WEAK_S };
        if !status.carrier {
            self.carrier_since = None;
        } else if self.carrier_since.is_none() {
            self.carrier_since = Some(now);
        }
        let from = match (self.carrier_since, status.last_good_s) {
            (Some(c), Some(g)) => Some(c.max(g)),
            (c, _) => c,
        };
        v.weak = from.is_some_and(|f| now - f > weak_s);
        v.status = status;
        v.stream_s = self.stream0 + now;
        v.seq += 1;
        let cpu = thread_cpu_s();
        v.cpu_s += (cpu - self.cpu0).max(0.0);
        self.cpu0 = cpu;
    }
}

fn worker(rx: Receiver<Msg>, back: SyncSender<Vec<i8>>, sh: Arc<MeteorShared>) {
    let mut session: Option<Session> = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Stop => {
                if let Some(mut s) = session.take() {
                    s.finish_pass(&sh);
                }
            }
            Msg::Block { gen, rate, centre, nominal, gap, restart, buf } => {
                let current = sh.gen.load(Ordering::Relaxed);
                if gen == current {
                    if session.as_ref().is_some_and(|s| s.gen != gen) {
                        if let Some(mut s) = session.take() {
                            s.finish_pass(&sh);
                        }
                    }
                    if session.is_none() {
                        session = Some(Session::new(gen, rate, centre, nominal, &sh));
                    }
                    if let Some(s) = session.as_mut() {
                        s.process(rate, centre, gap, restart, &buf, &sh);
                    }
                } else if session.as_ref().is_some_and(|s| s.gen != current) {
                    if let Some(mut s) = session.take() {
                        s.finish_pass(&sh);
                    }
                }
                let _ = back.try_send(buf);
            }
        }
    }
}

/// CPU time (user + kernel) of the calling thread, in seconds.
#[cfg(windows)]
fn thread_cpu_s() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: four valid out pointers to FILETIME; pseudo-handle of this thread.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    if ok == 0 {
        return 0.0;
    }
    let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 * 1e-7;
    t(k) + t(u)
}

#[cfg(not(windows))]
fn thread_cpu_s() -> f64 {
    0.0
}

// ---------------------------------------------------------------- test runs

/// Test runs (command line): `--meteor-out`, `--meteor-view`,
/// `--meteor-show`, `--meteor-save`.
static TEST_OUT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
static TEST_VIEW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static TEST_SHOW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static TEST_SAVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_test_out(p: PathBuf) {
    let _ = TEST_OUT.set(p);
}
pub fn test_out() -> Option<PathBuf> {
    TEST_OUT.get().cloned()
}
/// `--meteor-view colour|1..6`: 0 = colour, n = channel n.
pub fn set_test_view(v: usize) {
    let _ = TEST_VIEW.set(v);
}
pub fn test_view() -> Option<usize> {
    TEST_VIEW.get().copied()
}
pub fn set_test_show(n: usize) {
    let _ = TEST_SHOW.set(n);
}
pub fn test_show() -> Option<usize> {
    TEST_SHOW.get().copied()
}
pub fn set_test_save() {
    TEST_SAVE.store(true, Ordering::Relaxed);
}
pub fn take_test_save() -> bool {
    TEST_SAVE.swap(false, Ordering::Relaxed)
}

/// `--listen-test`: the pass lines (a pass in progress is closed first),
/// the files with `--meteor-out`, and the thread's cost.
pub fn summary(sh: &MeteorShared, secs: f64) {
    if sh.sent.load(Ordering::Relaxed) == 0 {
        return;
    }
    // The worker publishes twice a second of signal: give it the last batches.
    std::thread::sleep(std::time::Duration::from_millis(1500));
    let v = sh.lock();
    let mut passes: Vec<&PassRecord> = Vec::new();
    // Only the last two passes are kept by the engine.
    if let Some(e) = v.earlier.as_ref() {
        passes.push(e);
    }
    if let Some(c) = v.current.as_ref() {
        passes.push(c);
    }
    let first = v.finished + 1 - passes.iter().filter(|p| p.ended).count() as u64;
    for (i, p) in passes.iter().enumerate() {
        let n = first + i as u64;
        println!("{}", pass_line(n, &p.stats, &p.img));
        if let Some(prefix) = test_out() {
            if let Err(e) = write_pass_files(&prefix, n, &p.img) {
                println!("meteor: files not written: {e}");
            }
        }
    }
    println!(
        "meteor: {} passes, thread {:.2} % of a core ({:.1} s of signal, {:.1} s of listening; lost batches {})",
        passes.len(),
        100.0 * v.cpu_s / secs.max(1e-9),
        v.stream_s,
        secs,
        sh.dropped.load(Ordering::Relaxed)
    );
}

// ---------------------------------------------------------------- files

/// Applies a piece event to a picture.
pub fn apply_event(img: &mut PassImage, e: &MeteorEvent) {
    if let MeteorEvent::Piece { channel, row, col, points } = e {
        img.put(*channel as usize, row / 8, col / 112, points);
    }
}

/// The `meteor pass <n>: ...` line of the test runs.
pub fn pass_line(n: u64, s: &PassStats, img: &PassImage) -> String {
    let mode = s.mode;
    let yn = |b: bool| if b { "yes" } else { "no" };
    let apids = s.apids.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",");
    format!(
        "meteor pass {n}: mode={} symbol_rate={} interleaved={} differential={} apids={} strips={} frames_good={} frames_bad={} offset_first_hz={:+.0} offset_last_hz={:+.0} quality_pct={:.0} seconds={:.1} lines={} lines_lost={} frames_lost={} strip_period_ms={}",
        mode.map_or("?", |m| m.modulation.name()),
        mode.map_or(0, |m| m.symbol_rate()),
        yn(mode.is_some_and(|m| m.interleaved)),
        yn(mode.and_then(|m| m.differential).unwrap_or(false)),
        if apids.is_empty() { "-".to_string() } else { apids },
        img.strips_received(),
        s.frames_good,
        s.frames_bad,
        s.offset_first_hz.unwrap_or(0.0),
        s.offset_last_hz.unwrap_or(0.0),
        s.quality_pct().unwrap_or(0.0),
        s.last_s - s.first_s,
        img.rows,
        img.rows_lost(),
        s.frames_lost,
        s.strip_period_ms.map_or("-".to_string(), |p| p.to_string()),
    )
}

/// Binary PGM (P5) of one channel.
fn write_pgm(path: &Path, w: usize, h: usize, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(f, "P5\n{w} {h}\n255\n")?;
    f.write_all(data)?;
    f.flush()
}

/// A PNG written row by row (`row(r, out)` fills row `r` as RGB): no copy
/// of the whole picture in memory.
pub fn write_png_rows(path: &Path, w: usize, h: usize, mut row: impl FnMut(usize, &mut [u8])) -> Result<(), String> {
    use std::io::Write;
    let file = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    let mut sw = wr.stream_writer().map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; w * 3];
    for r in 0..h {
        row(r, &mut buf);
        sw.write_all(&buf).map_err(|e| e.to_string())?;
    }
    sw.finish().map_err(|e| e.to_string())
}

/// One row of a view (0 = colour, n = channel n) as RGB.
pub fn view_row(img: &PassImage, view: usize, r: usize, out: &mut [u8]) {
    if view == 0 {
        img.colour_row(r, out);
        return;
    }
    match img.channels.get(view - 1).and_then(|c| c.as_ref()) {
        Some(c) => {
            for (o, &v) in out.chunks_mut(3).zip(&c[r * WIDTH..(r + 1) * WIDTH]) {
                o.copy_from_slice(&[v, v, v]);
            }
        }
        None => out.fill(0),
    }
}

/// Test runs: `<prefix>_<n>_<apid>.pgm` per channel and `<prefix>_<n>.png`.
pub fn write_pass_files(prefix: &Path, n: u64, img: &PassImage) -> Result<(), String> {
    let base = prefix.as_os_str().to_string_lossy().to_string();
    for c in 0..CHANNELS {
        if let Some(ch) = &img.channels[c] {
            let p = PathBuf::from(format!("{base}_{n}_{}.pgm", APID_FIRST_CHANNEL as usize + c));
            write_pgm(&p, WIDTH, img.rows, ch).map_err(|e| format!("{}: {e}", p.display()))?;
        }
    }
    if img.rows > 0 {
        let p = PathBuf::from(format!("{base}_{n}.png"));
        write_png_rows(&p, WIDTH, img.rows, |r, out| img.colour_row(r, out))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_rule() {
        use MeteorState::*;
        let mhz = |v: f64| v * 1e6;
        let a = DigitalSetting::Auto;
        let f = DigitalSetting::Meteor;
        // (centre MHz, dial MHz, rate, scanning, setting) -> (state, nominal MHz)
        type Case = (f64, f64, u32, bool, DigitalSetting, MeteorState, Option<f64>);
        let cases: &[Case] = &[
            (137.65, 137.9, 2_000_000, false, a, Active, Some(137.9)),
            (137.65, 137.88, 2_000_000, false, a, Active, Some(137.9)),
            (137.65, 137.93, 2_000_000, false, a, Active, Some(137.9)),
            (137.65, 137.931, 2_000_000, false, a, NotTuned, None),
            (137.65, 137.869, 2_000_000, false, a, NotTuned, None),
            (136.85, 137.1, 2_000_000, false, a, Active, Some(137.1)),
            (136.85, 137.07, 2_000_000, false, a, Active, Some(137.1)),
            (137.65, 137.5, 2_000_000, false, a, NotTuned, None),
            // Forced: on the dial, anywhere.
            (137.65, 137.5, 2_000_000, false, f, Active, Some(137.5)),
            (145.0, 144.8, 2_000_000, false, f, Active, Some(144.8)),
            // Other settings: never.
            (137.65, 137.9, 2_000_000, false, DigitalSetting::Off, NotTuned, None),
            (137.65, 137.9, 2_000_000, false, DigitalSetting::Sstv, NotTuned, None),
            // 0.45 x rate - 80 kHz: 820 kHz at 2 MS/s.
            (137.08, 137.9, 2_000_000, false, a, Active, Some(137.9)),
            (137.07, 137.9, 2_000_000, false, a, OutOfBand, Some(137.9)),
            (138.72, 137.9, 2_000_000, false, a, Active, Some(137.9)),
            (138.73, 137.9, 2_000_000, false, a, OutOfBand, Some(137.9)),
            (143.0, 137.9, 12_500_000, false, a, Active, Some(137.9)),
            (137.65, 137.9, 2_000_000, true, a, Scanning, Some(137.9)),
            (137.65, 137.5, 2_000_000, true, a, NotTuned, None),
        ];
        for &(c, d, r, s, set, want, nom) in cases {
            let (st, n) = activation(mhz(c), mhz(d) - mhz(c), r, s, set);
            assert_eq!(st, want, "centre {c} dial {d} rate {r} scan {s} {set:?}");
            assert_eq!(n.map(|v| (v / 1e3).round()), nom.map(|v| (v * 1e3).round()), "centre {c} dial {d}");
        }
        assert!(OutOfBand.reason().unwrap().0.contains("received band"));
        assert_eq!(Scanning.reason().unwrap().0, "Meteor-M: paused during the scan");
    }

    #[test]
    fn log_line_in_italian() {
        let mut r = PassRecord { nominal_hz: 137.9e6, ..Default::default() };
        let pts = [100u8; 896];
        r.img.put(0, 0, 0, &pts);
        r.img.put(0, 3, 0, &pts);
        r.stats.first_s = 10.0;
        r.stats.last_s = 670.0;
        assert_eq!(log_line(&r), "Meteor: passaggio ricevuto a 137,900 MHz (32 righe, 16 perse, 11 min)");
        r.stats.last_s = 40.0;
        assert!(log_line(&r).ends_with("perse, 30 s)"));
    }
}
