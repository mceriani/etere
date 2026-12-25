//! GSM cell information during normal listening: the DSP thread's side
//! ([`GsmLink`]) and the worker thread ("etere-gsm"), on the model of
//! `adsb`.
//!
//! The link is idle unless [`activation`] says so: "Digital" on
//! "Automatic", the raster carrier nearest to the VFO in a GSM downlink band,
//! inside the usable received band, no scan. While idle nothing is copied
//! and the worker holds no decoder. While active the DSP thread copies each
//! raw IQ block into a recycled buffer and hands it to the worker through a
//! bounded queue: when no buffer is free or the queue is full the block is
//! dropped, and the next block tells the worker that the stream has a hole
//! (the decoder searches again at once, keeping what it read). The worker
//! runs one [`GsmDecoder`] for that carrier and publishes a snapshot for the
//! window ([`GsmSnapshot`], at most twice per second, at least once).
//!
//! Decision log: one line on a change of state (locked with the network,
//! lost, no cell information), never more than one every 5 s of stream, and
//! never anything positional (area, routing area, cell identity, colour
//! code, neighbour lists). One line per public message listed (new message
//! or new update), at most one every 5 s of stream: carrier, identifier and
//! pages only, never the text (it may name places).

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};

use etere_dsp::gsm::cb::{CbChannel, CbListed};
use etere_dsp::gsm::{self, CellInfo, GsmConfig, GsmDecoder, GsmEvent, State};

/// Snapshots: not more often than this (s), and at least this often while
/// active (s; the "Heard" column counts seconds).
const PUBLISH_MIN_S: f64 = 0.5;
const PUBLISH_MAX_S: f64 = 1.0;
/// Buffers in the pool (and queue length): about 100 ms at 20 MS/s.
const POOL: usize = 16;
/// Counts of the last this many seconds of stream.
pub const WINDOW_S: usize = 60;
/// At most one log line every this many seconds of stream.
const LOG_GAP_S: f64 = 5.0;
/// After "no cell information" the search goes on for the first
/// `IDLE_LISTEN_S` of every `IDLE_CYCLE_S` of stream (a cell that appears is
/// found within a cycle; a carrier without a cell costs a fifth).
const IDLE_CYCLE_S: f64 = 3.0;
const IDLE_LISTEN_S: f64 = 0.6;

/// Whether the worker searches, `since_s` seconds of stream after "no cell
/// information".
fn idle_listen(since_s: f64) -> bool {
    since_s.rem_euclid(IDLE_CYCLE_S) < IDLE_LISTEN_S
}

/// Whether GSM runs, and why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum GsmState {
    /// Not "Automatic", or the VFO is not on a GSM downlink carrier.
    #[default]
    NotTuned = 0,
    Active = 1,
    /// The carrier is too close to the edge of the received band.
    OutOfBand = 3,
    /// On a GSM carrier while a scan runs.
    Scanning = 4,
}

impl GsmState {
    fn from_u8(v: u8) -> GsmState {
        match v {
            1 => GsmState::Active,
            3 => GsmState::OutOfBand,
            4 => GsmState::Scanning,
            _ => GsmState::NotTuned,
        }
    }

    /// Why GSM does not run although tuned on a GSM carrier (for the
    /// header): long and short forms.
    pub fn reason(self) -> Option<(&'static str, &'static str)> {
        match self {
            GsmState::OutOfBand => Some(("GSM: this carrier is outside the usable received band (too close to the edge)", "GSM: out of band")),
            GsmState::Scanning => Some(("GSM: paused during the scan", "GSM: paused")),
            GsmState::NotTuned | GsmState::Active => None,
        }
    }
}

/// The activation rule. `centre_hz`: hardware centre; `offset_hz`: VFO
/// offset from it; `rate`: sampling rate; `auto`: the "Digital" setting is
/// "Automatic" (with "Off" or a forced system GSM never runs).
pub fn activation(centre_hz: f64, offset_hz: f64, rate: u32, scanning: bool, auto: bool) -> GsmState {
    let carrier = gsm::raster(centre_hz + offset_hz);
    if !auto || gsm::arfcn_of(carrier).is_none() {
        return GsmState::NotTuned;
    }
    if scanning {
        return GsmState::Scanning;
    }
    // The rule of `--gsm-test` (1 Hz of slack for the rounding of the centre).
    if (carrier - centre_hz).abs() > 0.45 * rate as f64 - 150e3 + 1.0 {
        return GsmState::OutOfBand;
    }
    GsmState::Active
}

/// What the panel says about the cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CellState {
    #[default]
    Searching,
    /// Searching for 3 s without a lock, nothing read.
    NoCell,
    Locked,
    /// The cell was lost; searching again (what was read is kept).
    LostSearching,
}

/// What the window shows.
#[derive(Clone, Debug, Default)]
pub struct GsmSnapshot {
    /// Bumped on every publication.
    pub seq: u64,
    pub rate: u32,
    /// The carrier read and its channel number.
    pub carrier_hz: f64,
    pub arfcn: Option<u16>,
    pub state: CellState,
    /// Stream time of the snapshot (s): ages are `now - time` of each value.
    pub now: f64,
    pub info: CellInfo,
    /// Last 60 s of stream: identities paged that are calls, assignments
    /// (all three kinds), seconds locked, blocks valid and read, and how
    /// many seconds of the window have been heard (up to 60).
    pub calls: u64,
    pub assignments: u64,
    pub locked_s: f64,
    pub valid: u64,
    pub read: u64,
    pub heard_s: f64,
    pub snr_db: Option<f64>,
    pub ppm: Option<f64>,
    /// Valid blocks since the decoder started (or "Clear").
    pub blocks_valid: u64,
    /// Stream seconds decoded and CPU time of the worker thread, s.
    pub stream_s: f64,
    pub cpu_s: f64,
    /// Public message channel: where it is read (the messages are in
    /// `info.cb`), and its blocks of the last 60 s: read, valid, of another
    /// protocol.
    pub cb: CbChannel,
    pub cb_read: u64,
    pub cb_valid: u64,
    pub cb_other: u64,
}

impl GsmSnapshot {
    /// Something of the cell has been read.
    pub fn has_info(&self) -> bool {
        let i = &self.info;
        i.sync.is_some() || i.si3.is_some() || i.si4.is_some() || i.si1.is_some() || !i.kinds.is_empty()
    }
}

/// Shared by the DSP thread, the worker and the window.
pub struct GsmShared {
    snapshot: Mutex<GsmSnapshot>,
    /// Current state, set by the DSP thread per block ([`GsmState`]).
    state: AtomicU8,
    /// Blocks dropped because the worker was behind (since the start).
    pub dropped: AtomicU64,
    /// Blocks handed to the worker (since the start).
    pub sent: AtomicU64,
    /// Generation of the DSP side's configuration (blocks of an older one
    /// are stale).
    gen: AtomicU64,
    /// Bumped by "Clear".
    clear_gen: AtomicU64,
}

impl Default for GsmShared {
    fn default() -> Self {
        Self::new()
    }
}

impl GsmShared {
    pub fn new() -> GsmShared {
        GsmShared {
            snapshot: Mutex::new(GsmSnapshot::default()),
            state: AtomicU8::new(0),
            dropped: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            clear_gen: AtomicU64::new(0),
        }
    }

    pub fn state(&self) -> GsmState {
        GsmState::from_u8(self.state.load(Ordering::Relaxed))
    }

    pub fn lock(&self) -> MutexGuard<'_, GsmSnapshot> {
        self.snapshot.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// "Clear": the worker forgets everything read (the decoder goes on).
    pub fn clear(&self) {
        self.clear_gen.fetch_add(1, Ordering::Relaxed);
    }

    /// Publishes an empty snapshot (worker stopped or restarted).
    fn publish_empty(&self, rate: u32, carrier_hz: f64) {
        let mut s = self.lock();
        let seq = s.seq + 1;
        *s = GsmSnapshot { seq, rate, carrier_hz, arfcn: gsm::arfcn_of(carrier_hz), ..Default::default() };
    }
}

enum Msg {
    /// `gap`: blocks were dropped just before this one.
    Block { gen: u64, rate: u32, centre: f64, carrier: f64, gap: bool, buf: Vec<i8> },
    /// The link went idle: drop the decoder.
    Stop,
}

/// The DSP thread's side.
pub struct GsmLink {
    shared: Arc<GsmShared>,
    tx: Option<SyncSender<Msg>>,
    back: Receiver<Vec<i8>>,
    spare: Vec<Vec<i8>>,
    /// Buffers alive (spare, queued or in the worker).
    buffers: usize,
    /// Running for (rate, centre, carrier).
    running: Option<(u32, u64, u64)>,
    gen: u64,
    /// A block was dropped since the last one queued.
    gap: bool,
    /// The "Digital" setting is "Automatic".
    auto: bool,
}

impl GsmLink {
    /// Spawns the worker (it waits on its queue: no work while idle).
    pub fn new(shared: Arc<GsmShared>) -> GsmLink {
        let (tx, rx) = sync_channel::<Msg>(POOL);
        // Room for every buffer: the worker's returns never fail.
        let (back_tx, back) = sync_channel::<Vec<i8>>(POOL + 2);
        let sh = shared.clone();
        let spawned = std::thread::Builder::new().name("etere-gsm".into()).spawn(move || worker(rx, back_tx, sh));
        GsmLink { shared, tx: spawned.is_ok().then_some(tx), back, spare: Vec::new(), buffers: 0, running: None, gen: 0, gap: false, auto: true }
    }

    /// The "Digital" setting (GSM runs only with "Automatic").
    pub fn set_digital_auto(&mut self, auto: bool) {
        self.auto = auto;
    }

    /// The source lost samples before the next block (device overrun, wrap
    /// of a recording): the decoder searches again, keeping what it read.
    pub fn mark_gap(&mut self) {
        self.gap = true;
    }

    /// One raw IQ block of the DSP thread; returns true while GSM is active
    /// (the audio is silenced and the other decoders are not fed).
    pub fn feed(&mut self, iq: &[i8], rate: u32, centre: u64, offset: f64, scanning: bool) -> bool {
        let state = activation(centre as f64, offset, rate, scanning, self.auto);
        self.shared.state.store(state as u8, Ordering::Relaxed);
        if state != GsmState::Active || self.tx.is_none() {
            if self.running.is_some() {
                self.stop();
            }
            if self.buffers > 0 {
                // Buffers still coming back from the worker are let go.
                while self.back.try_recv().is_ok() {
                    self.buffers -= 1;
                }
            }
            return false;
        }
        let carrier = gsm::raster(centre as f64 + offset);
        let key = (rate, centre, carrier as u64);
        if self.running != Some(key) {
            self.running = Some(key);
            self.gap = false;
            self.new_gen();
        }
        while let Ok(b) = self.back.try_recv() {
            self.spare.push(b);
        }
        let mut buf = match self.spare.pop() {
            Some(b) => b,
            None if self.buffers < POOL => {
                self.buffers += 1;
                Vec::with_capacity(iq.len())
            }
            None => {
                self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                self.gap = true;
                return true;
            }
        };
        buf.clear();
        buf.extend_from_slice(iq);
        let msg = Msg::Block { gen: self.gen, rate, centre: centre as f64, carrier, gap: self.gap, buf };
        if let Some(tx) = &self.tx {
            match tx.try_send(msg) {
                Ok(()) => {
                    self.gap = false;
                    self.shared.sent.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Full(Msg::Block { buf, .. })) => {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                    self.gap = true;
                    self.spare.push(buf);
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.tx = None;
                }
                Err(TrySendError::Full(Msg::Stop)) => {}
            }
        }
        true
    }

    fn new_gen(&mut self) {
        self.gen += 1;
        self.shared.gen.store(self.gen, Ordering::Relaxed);
    }

    /// Goes idle: the worker drops its decoder (queued blocks are stale
    /// from now on), the spare buffers are freed.
    fn stop(&mut self) {
        self.running = None;
        self.new_gen();
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(Msg::Stop);
        }
        self.buffers -= self.spare.len();
        self.spare = Vec::new();
    }
}

/// One second of stream.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Bucket {
    calls: u64,
    assignments: u64,
    valid: u64,
    read: u64,
    locked_s: f64,
    cb_read: u64,
    cb_valid: u64,
    cb_other: u64,
}

/// Counts of the last [`WINDOW_S`] seconds of stream, by whole seconds.
#[derive(Clone, Debug)]
pub struct Window {
    b: [Bucket; WINDOW_S],
    /// Second of the newest bucket.
    sec: i64,
    /// Stream time the counting started (s).
    start: f64,
}

impl Window {
    pub fn new(start: f64) -> Window {
        Window { b: [Bucket::default(); WINDOW_S], sec: start.floor() as i64, start }
    }

    /// Moves the window to stream time `t` (older seconds leave).
    fn roll(&mut self, t: f64) {
        let s = t.floor() as i64;
        if s - self.sec >= WINDOW_S as i64 {
            self.b = [Bucket::default(); WINDOW_S];
            self.sec = s;
            return;
        }
        while self.sec < s {
            self.sec += 1;
            self.b[self.sec.rem_euclid(WINDOW_S as i64) as usize] = Bucket::default();
        }
    }

    fn at(&mut self, t: f64) -> &mut Bucket {
        self.roll(t);
        // A time a little behind the newest second (a block's first burst)
        // goes into its own second while it is still in the window.
        let s = (t.floor() as i64).clamp(self.sec - WINDOW_S as i64 + 1, self.sec);
        &mut self.b[s.rem_euclid(WINDOW_S as i64) as usize]
    }

    pub fn add_calls(&mut self, t: f64, calls: u64, assignments: u64) {
        let b = self.at(t);
        b.calls += calls;
        b.assignments += assignments;
    }

    pub fn add_blocks(&mut self, t: f64, valid: u64, read: u64, locked_s: f64) {
        let b = self.at(t);
        b.valid += valid;
        b.read += read;
        b.locked_s += locked_s;
    }

    /// Blocks of the public message channel: read, valid, other protocol.
    pub fn add_cb(&mut self, t: f64, read: u64, valid: u64, other: u64) {
        let b = self.at(t);
        b.cb_read += read;
        b.cb_valid += valid;
        b.cb_other += other;
    }

    /// (read, valid, other protocol) blocks of the public message channel
    /// of the last 60 s at stream time `now`.
    pub fn cb_sums(&mut self, now: f64) -> (u64, u64, u64) {
        self.roll(now);
        self.b.iter().fold((0, 0, 0), |a, b| (a.0 + b.cb_read, a.1 + b.cb_valid, a.2 + b.cb_other))
    }

    /// (calls, assignments, valid, read, locked seconds, seconds heard) of
    /// the last 60 s at stream time `now`.
    pub fn sums(&mut self, now: f64) -> (u64, u64, u64, u64, f64, f64) {
        self.roll(now);
        let mut t = Bucket::default();
        for b in &self.b {
            t.calls += b.calls;
            t.assignments += b.assignments;
            t.valid += b.valid;
            t.read += b.read;
            t.locked_s += b.locked_s;
        }
        let heard = (now - self.start).clamp(0.0, WINDOW_S as f64);
        (t.calls, t.assignments, t.valid, t.read, t.locked_s.min(heard), heard)
    }
}

/// The carrier as in the log lines: "949.0".
fn mhz1(hz: f64) -> String {
    format!("{:.1}", hz / 1e6)
}

/// What the decision log says about a state (None: nothing to say): the
/// state and the network (only "locked" carries one, once it is known).
fn log_key(state: CellState, info: &CellInfo) -> Option<(CellState, Option<String>)> {
    match state {
        CellState::Locked => {
            let lai = info.si3.as_ref().map(|s| s.value.lai).or(info.si4.as_ref().map(|s| s.value.lai))?;
            Some((state, Some(lai.network())))
        }
        CellState::LostSearching | CellState::NoCell => Some((state, None)),
        CellState::Searching => None,
    }
}

/// Writes the decision-log line of a state. Never anything positional: only
/// the carrier and the network code.
fn write_log(key: &(CellState, Option<String>), carrier_hz: f64) {
    let f = mhz1(carrier_hz);
    match key {
        (CellState::Locked, Some(net)) => crate::applog!("GSM: cella agganciata a {f} MHz (rete {net})"),
        (CellState::LostSearching, _) => crate::applog!("GSM: cella persa a {f} MHz"),
        (CellState::NoCell, _) => crate::applog!("GSM: nessuna informazione di cella a {f} MHz"),
        _ => {}
    }
}

/// Writes the decision-log line of a public message listed: the carrier,
/// the identifier and the number of pages; never the text.
fn write_cb_log(l: &CbListed, carrier_hz: f64) {
    let f = mhz1(carrier_hz);
    let (id, n) = (l.id, l.pages);
    let pagine = if n == 1 { "pagina" } else { "pagine" };
    crate::applog!("GSM: messaggio pubblico ricevuto a {f} MHz (identificativo {id}, {n} {pagine})");
}

/// The decoder of one activation (one rate, centre and carrier).
struct Session {
    gen: u64,
    rate: u32,
    carrier_hz: f64,
    dec: GsmDecoder,
    clear_gen: u64,
    forgotten: u64,
    state: CellState,
    window: Window,
    out: Vec<GsmEvent>,
    /// Decoder counters at the last process call.
    valid0: u64,
    read0: u64,
    locked0: f64,
    /// Public message channel counters at the last process call.
    cb0: (u64, u64, u64),
    /// Stream time of the last public message log line.
    cb_logged_t: f64,
    /// Last state logged and its stream time.
    logged: Option<(CellState, Option<String>)>,
    logged_t: f64,
    last_pub: f64,
    pub_state: CellState,
    pub_valid: u64,
    /// CPU time of this thread when the session started (the clock ticks
    /// in steps of ~16 ms: only differences over many blocks mean anything).
    cpu0: f64,
    /// Stream seconds not given to the decoder (pauses of the search after
    /// "no cell information"), the stream time that state began, and
    /// whether the block before was skipped.
    skipped_s: f64,
    no_cell_t: f64,
    skipping: bool,
}

impl Session {
    fn new(gen: u64, rate: u32, centre: f64, carrier_hz: f64, sh: &GsmShared) -> Session {
        let dec = GsmDecoder::new(GsmConfig::new(rate as f64, centre, carrier_hz - centre));
        sh.publish_empty(rate, carrier_hz);
        Session {
            gen,
            rate,
            carrier_hz,
            dec,
            clear_gen: sh.clear_gen.load(Ordering::Relaxed),
            forgotten: 0,
            state: CellState::Searching,
            window: Window::new(0.0),
            out: Vec::with_capacity(64),
            valid0: 0,
            read0: 0,
            locked0: 0.0,
            cb0: (0, 0, 0),
            cb_logged_t: f64::NEG_INFINITY,
            logged: None,
            logged_t: f64::NEG_INFINITY,
            last_pub: f64::NEG_INFINITY,
            pub_state: CellState::Searching,
            pub_valid: 0,
            cpu0: thread_cpu_s(),
            skipped_s: 0.0,
            no_cell_t: 0.0,
            skipping: false,
        }
    }

    /// Stream time heard (s): decoded or skipped.
    fn now(&self) -> f64 {
        let s = self.dec.stats();
        s.searching_s + s.locked_s + self.skipped_s
    }

    fn process(&mut self, iq: &[i8], gap: bool, sh: &GsmShared) {
        let cg = sh.clear_gen.load(Ordering::Relaxed);
        if cg != self.clear_gen {
            // "Clear": everything read goes; the decoder goes on.
            self.clear_gen = cg;
            self.dec.clear();
            self.window = Window::new(self.now());
            if self.state == CellState::LostSearching {
                self.state = CellState::Searching;
            }
            self.last_pub = f64::NEG_INFINITY;
        }
        if self.state == CellState::NoCell && !idle_listen(self.now() - self.no_cell_t) {
            // No cell here: most of the stream is not even looked at.
            self.skipped_s += iq.len() as f64 / (2.0 * self.rate as f64);
            self.skipping = true;
            let now = self.now();
            if now - self.last_pub >= PUBLISH_MAX_S {
                self.publish(now, sh);
            }
            return;
        }
        self.out.clear();
        if gap || std::mem::take(&mut self.skipping) {
            self.dec.resync(&mut self.out);
        }
        self.dec.process_iq(iq, &mut self.out);
        if self.dec.forgotten() != self.forgotten {
            // Another cell on the carrier: its counts start again.
            self.forgotten = self.dec.forgotten();
            self.window = Window::new(self.now());
        }
        for ev in &self.out {
            match ev {
                GsmEvent::State { state, .. } => {
                    self.state = match state {
                        State::Locked => CellState::Locked,
                        State::Lost => CellState::LostSearching,
                        State::Searching if self.state == CellState::LostSearching => CellState::LostSearching,
                        State::Searching => CellState::Searching,
                    }
                }
                GsmEvent::NoCell { .. } => {
                    if self.dec.info().sync.is_none() {
                        self.state = CellState::NoCell;
                        self.no_cell_t = self.now();
                    }
                }
                GsmEvent::Sync { .. } | GsmEvent::CbBlock(_) | GsmEvent::CbPage(_) => {}
                GsmEvent::Block(b) => self.window.add_calls(b.time, b.ids.calls() as u64, b.kind.is_assignment() as u64),
                GsmEvent::CbListed(l) => {
                    // At most one line every 5 s; later ones are not written.
                    let now = self.now();
                    if now - self.cb_logged_t >= LOG_GAP_S {
                        write_cb_log(l, self.carrier_hz);
                        self.cb_logged_t = now;
                    }
                }
            }
        }
        let st = self.dec.stats();
        let now = self.now();
        self.window.add_cb(now, st.cb_read - self.cb0.0, st.cb_valid - self.cb0.1, st.cb_other - self.cb0.2);
        self.cb0 = (st.cb_read, st.cb_valid, st.cb_other);
        self.window.add_blocks(now, st.blocks_valid - self.valid0, st.blocks_read - self.read0, st.locked_s - self.locked0);
        (self.valid0, self.read0, self.locked0) = (st.blocks_valid, st.blocks_read, st.locked_s);
        if let Some(key) = log_key(self.state, self.dec.info()) {
            if self.logged.as_ref() != Some(&key) && now - self.logged_t >= LOG_GAP_S {
                write_log(&key, self.carrier_hz);
                self.logged = Some(key);
                self.logged_t = now;
            }
        }
        let since = now - self.last_pub;
        if (since >= PUBLISH_MIN_S && (st.blocks_valid != self.pub_valid || self.state != self.pub_state)) || since >= PUBLISH_MAX_S {
            self.publish(now, sh);
        }
    }

    fn publish(&mut self, now: f64, sh: &GsmShared) {
        self.last_pub = now;
        self.pub_state = self.state;
        let st = self.dec.stats();
        self.pub_valid = st.blocks_valid;
        let (calls, assignments, valid, read, locked_s, heard_s) = self.window.sums(now);
        let mut s = sh.lock();
        s.seq += 1;
        s.rate = self.rate;
        s.carrier_hz = self.carrier_hz;
        s.arfcn = self.dec.arfcn();
        s.state = self.state;
        s.now = now;
        s.info.clone_from(self.dec.info());
        (s.calls, s.assignments, s.valid, s.read, s.locked_s, s.heard_s) = (calls, assignments, valid, read, locked_s, heard_s);
        s.snr_db = self.dec.snr_db();
        s.ppm = self.dec.receiver_ppm();
        s.blocks_valid = st.blocks_valid;
        s.stream_s = now;
        s.cpu_s = (thread_cpu_s() - self.cpu0).max(0.0);
        s.cb = self.dec.cb_channel();
        (s.cb_read, s.cb_valid, s.cb_other) = self.window.cb_sums(now);
    }
}

fn worker(rx: Receiver<Msg>, back: SyncSender<Vec<i8>>, sh: Arc<GsmShared>) {
    let mut session: Option<Session> = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Stop => {
                if session.take().is_some() {
                    sh.publish_empty(0, 0.0);
                }
            }
            Msg::Block { gen, rate, centre, carrier, gap, buf } => {
                let current = sh.gen.load(Ordering::Relaxed);
                if gen != current {
                    // Stale (retune, rate change, idle): the decoder of an
                    // older configuration goes.
                    if session.as_ref().is_some_and(|s| s.gen != current) {
                        session = None;
                        sh.publish_empty(0, 0.0);
                    }
                } else {
                    if session.as_ref().is_none_or(|s| s.gen != gen) {
                        session = Some(Session::new(gen, rate, centre, carrier, &sh));
                    }
                    if let Some(s) = session.as_mut() {
                        s.process(&buf, gap, &sh);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_rule() {
        use GsmState::*;
        let mhz = |v: f64| v * 1e6;
        // (centre MHz, VFO MHz, rate, scanning) -> state
        let cases: &[(f64, f64, u32, bool, GsmState)] = &[
            (949.5, 949.0, 2_000_000, false, Active),
            // Band edges: 921.2 / 959.8 / 1805.2 / 1879.8 in, the next raster carrier out.
            (921.2, 921.2, 2_000_000, false, Active),
            (959.8, 959.8, 2_000_000, false, Active),
            (1805.2, 1805.2, 2_000_000, false, Active),
            (1879.8, 1879.8, 2_000_000, false, Active),
            (921.0, 921.0, 2_000_000, false, NotTuned),
            (960.0, 960.0, 2_000_000, false, NotTuned),
            (1805.0, 1805.0, 2_000_000, false, NotTuned),
            (1880.0, 1880.0, 2_000_000, false, NotTuned),
            // The VFO anywhere in the 200 kHz raster cell.
            (949.5, 949.09, 2_000_000, false, Active),
            (955.0, 959.89, 20_000_000, false, Active),
            (955.0, 959.91, 20_000_000, false, NotTuned),
            // 0.45 * rate - 150 kHz: 750 kHz at 2 MS/s, 8.85 MHz at 20 MS/s.
            (950.0, 949.2, 2_000_000, false, OutOfBand),
            (950.0, 949.4, 2_000_000, false, Active),
            (950.0, 950.8, 2_000_000, false, OutOfBand),
            (950.0, 950.6, 2_000_000, false, Active),
            (950.0, 941.2, 20_000_000, false, Active),
            (950.0, 941.0, 20_000_000, false, OutOfBand),
            (950.0, 958.8, 20_000_000, false, Active),
            (950.0, 959.0, 20_000_000, false, OutOfBand),
            (949.5, 949.0, 2_000_000, true, Scanning),
            (145.0, 144.8, 2_000_000, false, NotTuned),
            (145.0, 144.8, 2_000_000, true, NotTuned),
            (1090.0, 1090.0, 20_000_000, false, NotTuned),
        ];
        for &(c, v, r, s, want) in cases {
            assert_eq!(activation(mhz(c), mhz(v) - mhz(c), r, s, true), want, "centre {c} VFO {v} rate {r} scan {s}");
            assert_eq!(activation(mhz(c), mhz(v) - mhz(c), r, s, false), NotTuned, "centre {c} VFO {v}, not automatic");
        }
        assert!(NotTuned.reason().is_none() && Active.reason().is_none());
        assert!(OutOfBand.reason().unwrap().0.contains("outside the usable"));
        assert_eq!(Scanning.reason().unwrap().0, "GSM: paused during the scan");
    }

    #[test]
    fn window_of_60_seconds() {
        let mut w = Window::new(0.0);
        w.add_calls(0.5, 3, 1);
        w.add_blocks(0.9, 2, 2, 0.9);
        w.add_calls(10.2, 5, 0);
        w.add_blocks(10.9, 1, 2, 1.0);
        let (calls, asg, valid, read, locked, heard) = w.sums(30.0);
        assert_eq!((calls, asg, valid, read), (8, 1, 3, 4));
        assert!((locked - 1.9).abs() < 1e-9);
        assert_eq!(heard, 30.0);
        // The first second leaves 60 s later, the second one 10 s after that.
        let (calls, asg, ..) = w.sums(60.5);
        assert_eq!((calls, asg), (5, 0));
        let (calls, _, valid, read, locked, heard) = w.sums(70.5);
        assert_eq!((calls, valid, read, locked), (0, 0, 0, 0.0));
        assert_eq!(heard, 60.0);
        // A long jump empties everything.
        w.add_calls(71.0, 4, 2);
        assert_eq!(w.sums(500.0).0, 0);
        // Locked seconds never exceed the time heard.
        let mut w = Window::new(10.0);
        w.add_blocks(11.0, 0, 0, 1.5);
        assert_eq!(w.sums(11.0).4, 1.0);
    }

    #[test]
    fn log_lines_never_positional() {
        use etere_dsp::gsm::msg::{Lai, Si3};
        use etere_dsp::gsm::Stamped;
        // Invented cell: area 12345, cell 23456, colour code 55.
        let lai = Lai { mcc: 222, mnc: 10, mnc_digits: 2, lac: 12345 };
        let info = CellInfo {
            sync: Some(Stamped { value: (55, 1000), time: 1.0 }),
            si3: Some(Stamped { value: Si3 { cell_id: 23456, lai, ..Default::default() }, time: 1.0 }),
            ..Default::default()
        };
        *crate::applog::CAPTURE.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
        for st in [CellState::Locked, CellState::LostSearching, CellState::NoCell] {
            write_log(&log_key(st, &info).unwrap(), 949.0e6);
        }
        let lines: Vec<String> = crate::applog::CAPTURE.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap().into_iter().filter(|l| l.starts_with("GSM: ")).collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("949.0 MHz") && lines[0].contains("(") && lines[0].ends_with("222-10)"), "{}", lines[0]);
        assert!(lines[1..].iter().all(|l| l.ends_with(" a 949.0 MHz")));
        for l in &lines {
            for bad in ["12345", "12 345", "2345", "23456", "23 456", "3456", "55"] {
                assert!(!l.contains(bad), "{l}: {bad}");
            }
        }
        // Locked without the network yet, or searching: nothing to say.
        assert!(log_key(CellState::Locked, &CellInfo::default()).is_none());
        assert!(log_key(CellState::Searching, &info).is_none());
        public_message_log_line_has_no_text();
    }

    /// Part of `log_lines_never_positional` (the capture of the log is
    /// shared: the two must not run at the same time).
    fn public_message_log_line_has_no_text() {
        use etere_dsp::gsm::cb::{CbChan, CbPage, CbStore};
        // A message whose text is "ZZZ" (UCS2, padded with CR).
        let mut content = vec![0x00, 0x5A, 0x00, 0x5A, 0x00, 0x5A];
        while content.len() < 82 {
            content.extend([0x00, 0x0D]);
        }
        let p = CbPage { fn_: 8, time: 1.0, chan: CbChan::Basic, id: 4370, scope: 3, code: 1, update: 0, dcs: 0x48, page: 1, total: 1, content };
        let mut store = CbStore::default();
        let l = store.add(&p).expect("listed");
        assert_eq!(store.listed()[0].text.text, "ZZZ");
        *crate::applog::CAPTURE.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
        write_cb_log(&l, 949.0e6);
        write_cb_log(&CbListed { pages: 2, ..l }, 949.0e6);
        let lines: Vec<String> = crate::applog::CAPTURE.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap().into_iter().filter(|l| l.starts_with("GSM: ")).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("GSM: ") && lines[0].ends_with(" a 949.0 MHz (identificativo 4370, 1 pagina)"), "{}", lines[0]);
        assert!(lines[1].ends_with("(identificativo 4370, 2 pagine)"), "{}", lines[1]);
        assert!(lines.iter().all(|l| !l.contains("ZZZ")));
    }

    #[test]
    fn search_pauses_after_no_cell_and_still_finds_a_cell() {
        use etere_dsp::gsm::synth::{self, Rng};
        assert!(idle_listen(0.0) && idle_listen(0.59) && !idle_listen(0.61) && !idle_listen(2.99) && idle_listen(3.0) && idle_listen(6.5) && !idle_listen(7.0));
        let (rate, centre, carrier) = (2_000_000u32, 949.5e6, 949.0e6);
        let sh = GsmShared::new();
        let mut s = Session::new(1, rate, centre, carrier, &sh);
        // Noise for 15 s: "no cell information" after 3 s, then a fifth of the stream is searched.
        let mut rng = Rng(7);
        let mut block = vec![0i8; 2 * 65536];
        let blocks = (15.0 * rate as f64 / 65536.0) as usize;
        for _ in 0..blocks {
            for v in block.iter_mut() {
                *v = (rng.gauss().0 * 10.0).round().clamp(-127.0, 127.0) as i8;
            }
            s.process(&block, false, &sh);
        }
        assert_eq!(s.state, CellState::NoCell);
        let searched = s.dec.stats().searching_s;
        assert!((s.now() - 15.0).abs() < 0.05, "{}", s.now());
        assert!(searched > 3.0 + 0.15 * 12.0 && searched < 3.0 + 0.27 * 12.0, "searched {searched} s of 15");
        assert!((sh.lock().stream_s - s.now()).abs() <= PUBLISH_MAX_S + 0.05);
        // A cell appears (invented: colour code 23, fill blocks only): locked within two cycles.
        let mut fill = [0x2Bu8; 23];
        fill[0] = 0x01;
        let mut bits = Vec::new();
        for f in 0..(2.0 * IDLE_CYCLE_S * 216.7) as u32 {
            bits.extend(synth::frame_bits(&synth::cell_frame(1000 + f, 23, &|_, _| Some(fill)), &mut rng));
        }
        let iq = synth::modulate(&bits, rate as f64, carrier - centre, 0.0, 40.0, 4.0, &mut rng);
        for c in iq.chunks(2 * 65536) {
            s.process(c, false, &sh);
        }
        assert_eq!(s.state, CellState::Locked);
        assert!(s.dec.stats().blocks_valid > 40, "{}", s.dec.stats().blocks_valid);
    }
}
