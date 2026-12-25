//! DAB+ digital radio during normal listening: the DSP thread's side
//! ([`DabLink`]) and the worker thread ("etere-dab"), on the model of `gsm`.
//!
//! The link is idle unless [`activation`] says so: "Digital" on "Automatic",
//! the VFO within +-768 kHz of a band III block centre, the whole block
//! inside the usable received band, no scan. While idle nothing is copied and
//! the worker holds no decoder. While active the DSP thread copies each raw
//! IQ block into a recycled buffer for the worker (dropped when the worker is
//! behind: the next block tells it the stream has a hole), the analogue audio
//! is muted and the other digital decoders get no samples. The worker runs
//! one [`DabDecoder`] for the block, publishes a snapshot for the window, and
//! writes the chosen station's audio (48 kHz mono) into a ring that the DSP
//! thread plays like decoded digital voice.
//!
//! Decision log (Italian): the multiplex locked (once its label and list are
//! steady for 2 s), the signal lost, the station chosen; never more than one
//! line every 5 s of stream.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};

use etere_dsp::dab::fig::Kind;
use etere_dsp::dab::mot::Received;
use etere_dsp::dab::superframe::AudioParams;
use etere_dsp::dab::{self, Block, DabDecoder, DabEvent, MuxState};
use etere_dsp::picture::Picture;
use etere_dsp::plus::OnAir;

/// Snapshots: not more often than this (s), and at least this often while
/// active (s).
const PUBLISH_MIN_S: f64 = 0.25;
const PUBLISH_MAX_S: f64 = 1.0;
/// Buffers in the pool (and queue length).
const POOL: usize = 8;
/// The DSP thread's blocks are gathered into batches of this much stream
/// before the worker wakes (fewer, longer wake-ups: with a wake-up every
/// 16 ms the thread cost half as much again).
const BATCH_S: f64 = 0.4;
/// At most one log line every this many seconds of stream.
const LOG_GAP_S: f64 = 5.0;
/// The list counts as steady after this many seconds without change.
const STEADY_S: f64 = 2.0;
/// Without a DAB signal the search runs for the first `IDLE_LISTEN_S` of
/// every `IDLE_CYCLE_S` of stream.
const IDLE_CYCLE_S: f64 = 3.0;
const IDLE_LISTEN_S: f64 = 0.6;
/// "no audio packets" after this many seconds without a valid unit.
const NO_AUDIO_S: f64 = 2.0;
/// Audio ring (48 kHz mono): room for 2.5 s.
const RING: usize = 120_000;
/// Played from when the ring holds 750 ms; too far behind: back to this.
/// The worker gets 0.4 s batches and super-frames last 120 ms, so the audio
/// comes in bursts of 0.36 or 0.48 s every 0.4 s: the level swings by a
/// batch plus 80 ms, and the worker may be a tenth of a second late. With
/// 500 ms an unlucky start left no reserve (a 0.4 s hole now and then).
const PREBUFFER: usize = 36_000;
const MAX_FILL: usize = 76_800;
/// Fades of the station's audio at a start or an underrun (5 ms).
const RAMP: f32 = 1.0 / 240.0;

/// Whether the worker searches, `since_s` seconds of stream after "no DAB
/// signal".
fn idle_listen(since_s: f64) -> bool {
    since_s.rem_euclid(IDLE_CYCLE_S) < IDLE_LISTEN_S
}

/// Whether DAB+ runs, and why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum DabState {
    /// Not "Automatic", or the VFO is not in a band III block.
    #[default]
    NotTuned = 0,
    Active = 1,
    /// The block is not wholly inside the received band.
    OutOfBand = 3,
    /// On a block while a scan runs.
    Scanning = 4,
}

impl DabState {
    fn from_u8(v: u8) -> DabState {
        match v {
            1 => DabState::Active,
            3 => DabState::OutOfBand,
            4 => DabState::Scanning,
            _ => DabState::NotTuned,
        }
    }

    /// Why DAB+ does not run although tuned in a block (for the header):
    /// long and short forms.
    pub fn reason(self, block: Option<Block>) -> Option<(String, String)> {
        match (self, block) {
            (DabState::OutOfBand, Some(b)) => Some((
                format!("DAB+: block {} is not wholly inside the received band (centre the receiver on {} MHz)", b.name, b.mhz()),
                "DAB+: out of band".into(),
            )),
            (DabState::Scanning, _) => Some(("DAB+: paused during the scan".into(), "DAB+: paused".into())),
            _ => None,
        }
    }
}

/// The activation rule. `centre_hz`: hardware centre; `offset_hz`: VFO
/// offset from it; `auto`: the "Digital" setting is "Automatic".
pub fn activation(centre_hz: f64, offset_hz: f64, rate: u32, scanning: bool, auto: bool) -> (DabState, Option<Block>) {
    let Some(block) = dab::block_at(centre_hz + offset_hz) else {
        return (DabState::NotTuned, None);
    };
    if !auto {
        return (DabState::NotTuned, None);
    }
    if scanning {
        return (DabState::Scanning, Some(block));
    }
    if !dab::block_inside(block.hz, centre_hz, rate as f64) {
        return (DabState::OutOfBand, Some(block));
    }
    (DabState::Active, Some(block))
}

/// What the Status column says of the chosen station.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Playing {
    #[default]
    Starting,
    Audible,
    NoAudio,
}

/// One row of the station list.
#[derive(Clone, Debug, PartialEq)]
pub struct RowView {
    pub sid: u32,
    pub sid_hex: String,
    pub label: Option<String>,
    pub kind: Kind,
    pub pty: Option<u8>,
    pub kbps: Option<u16>,
    /// "3A", "UEP 3".
    pub protection: Option<String>,
    pub subch: Option<u8>,
    /// From the survey or the playing (DAB+ only).
    pub sound: Option<AudioParams>,
}

impl RowView {
    /// The label, or `service E001`.
    pub fn name(&self) -> String {
        self.label.clone().unwrap_or_else(|| format!("service {}", self.sid_hex))
    }
}

/// The station chosen (by a click, or `--dab-station`): it lasts while the
/// receiver stays on the same block and the same ensemble.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub block_hz: f64,
    /// The ensemble it was chosen in (None: whichever, the test modes).
    pub eid: Option<u16>,
    pub subch: u8,
    pub sid: Option<u32>,
}

/// A picture sent by the station being played.
#[derive(Debug, PartialEq)]
pub struct DabPicture {
    pub image: Picture,
    /// The name the station gives it (may be empty).
    pub name: String,
    /// "jpg" or "png", and the file as received.
    pub kind: &'static str,
    pub file: Arc<Vec<u8>>,
    /// When it was whole, local time (hour, minute).
    pub received: (u16, u16),
}

/// What the window shows.
#[derive(Clone, Debug, Default)]
pub struct DabSnapshot {
    pub seq: u64,
    pub rate: u32,
    pub block: Option<Block>,
    pub state: MuxState,
    pub eid: Option<u16>,
    pub label: Option<String>,
    /// In the order of the decoder (sub-channel id); the panel sorts.
    pub rows: Vec<RowView>,
    pub chosen: Option<u8>,
    pub playing: Playing,
    pub text: Option<String>,
    /// Title and artist on air, other tags of the text.
    pub on_air: OnAir,
    /// The last picture of the station.
    pub picture: Option<Arc<DabPicture>>,
    /// Percentage received of the one arriving.
    pub picture_pct: Option<u8>,
    pub bad_pictures: u64,
    /// Shares of valid FIBs and valid units over the last 5 s (percent).
    pub fib_pct: Option<f64>,
    pub au_pct: Option<f64>,
    pub freq_hz: f64,
    pub stream_s: f64,
    pub cpu_s: f64,
    /// Memory held by the decoder (bytes).
    pub mem_bytes: usize,
    /// Of the chosen station since it was chosen.
    pub units_valid: u64,
    pub restarts: u64,
}

impl DabSnapshot {
    pub fn row_of(&self, subch: u8) -> Option<&RowView> {
        self.rows.iter().find(|r| r.subch == Some(subch))
    }
}

/// Shared by the DSP thread, the worker and the window.
pub struct DabShared {
    snapshot: Mutex<DabSnapshot>,
    state: AtomicU8,
    /// Index of the block in [`dab::BLOCKS`] + 1 (0: none).
    block: AtomicU8,
    pub dropped: AtomicU64,
    pub sent: AtomicU64,
    gen: AtomicU64,
    choice: Mutex<Option<Choice>>,
}

impl Default for DabShared {
    fn default() -> Self {
        Self::new()
    }
}

impl DabShared {
    pub fn new() -> DabShared {
        DabShared {
            snapshot: Mutex::new(DabSnapshot::default()),
            state: AtomicU8::new(0),
            block: AtomicU8::new(0),
            dropped: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            choice: Mutex::new(None),
        }
    }

    pub fn state(&self) -> DabState {
        DabState::from_u8(self.state.load(Ordering::Relaxed))
    }

    /// The block tuned (also when not active).
    pub fn block(&self) -> Option<Block> {
        let i = self.block.load(Ordering::Relaxed) as usize;
        (i > 0).then(|| dab::BLOCKS.get(i - 1).map(|&(name, hz)| Block { name, hz })).flatten()
    }

    pub fn lock(&self) -> MutexGuard<'_, DabSnapshot> {
        self.snapshot.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn choice(&self) -> Option<Choice> {
        *self.choice.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Chooses a station (None: stops it).
    pub fn choose(&self, c: Option<Choice>) {
        *self.choice.lock().unwrap_or_else(|p| p.into_inner()) = c;
    }

    fn publish_empty(&self, rate: u32, block: Option<Block>) {
        let mut s = self.lock();
        let seq = s.seq + 1;
        *s = DabSnapshot { seq, rate, block, ..Default::default() };
    }
}

enum Msg {
    Block { gen: u64, rate: u32, centre: f64, block: Block, gap: bool, buf: Vec<i8> },
    Stop,
}

/// The DSP thread's side.
pub struct DabLink {
    shared: Arc<DabShared>,
    tx: Option<SyncSender<Msg>>,
    back: Receiver<Vec<i8>>,
    spare: Vec<Vec<i8>>,
    buffers: usize,
    /// The batch being gathered, and whether a gap comes before it.
    cur: Option<(Vec<i8>, bool)>,
    /// Running for (rate, centre, block centre).
    running: Option<(u32, u64, u64)>,
    gen: u64,
    gap: bool,
    auto: bool,
    /// The station's audio, written by the worker.
    audio: rtrb::Consumer<f32>,
    playing: bool,
    gain: f32,
    last: f32,
    scratch: Vec<f32>,
}

impl DabLink {
    pub fn new(shared: Arc<DabShared>) -> DabLink {
        let (tx, rx) = sync_channel::<Msg>(POOL);
        let (back_tx, back) = sync_channel::<Vec<i8>>(POOL + 2);
        let (prod, audio) = rtrb::RingBuffer::new(RING);
        let sh = shared.clone();
        let spawned = std::thread::Builder::new().name("etere-dab".into()).spawn(move || worker(rx, back_tx, prod, sh));
        DabLink {
            shared,
            tx: spawned.is_ok().then_some(tx),
            back,
            spare: Vec::new(),
            buffers: 0,
            cur: None,
            running: None,
            gen: 0,
            gap: false,
            auto: true,
            audio,
            playing: false,
            gain: 0.0,
            last: 0.0,
            scratch: Vec::new(),
        }
    }

    pub fn set_digital_auto(&mut self, auto: bool) {
        self.auto = auto;
    }

    pub fn mark_gap(&mut self) {
        self.gap = true;
    }

    /// One raw IQ block of the DSP thread; true while DAB+ is active.
    pub fn feed(&mut self, iq: &[i8], rate: u32, centre: u64, offset: f64, scanning: bool) -> bool {
        let (state, block) = activation(centre as f64, offset, rate, scanning, self.auto);
        self.shared.state.store(state as u8, Ordering::Relaxed);
        let bi = block.and_then(|b| dab::BLOCKS.iter().position(|x| x.0 == b.name)).map_or(0, |i| i as u8 + 1);
        self.shared.block.store(bi, Ordering::Relaxed);
        let (DabState::Active, Some(block)) = (state, block) else {
            if self.running.is_some() {
                self.stop();
            }
            if self.buffers > 0 {
                while self.back.try_recv().is_ok() {
                    self.buffers -= 1;
                }
            }
            return false;
        };
        if self.tx.is_none() {
            return false;
        }
        let key = (rate, centre, block.hz as u64);
        if self.running != Some(key) {
            if let Some((b, _)) = self.cur.take() {
                self.spare.push(b);
            }
            self.running = Some(key);
            self.gap = false;
            self.new_gen();
        }
        while let Ok(b) = self.back.try_recv() {
            self.spare.push(b);
        }
        // A gap: what was gathered before it goes on its own.
        if self.gap && self.cur.as_ref().is_some_and(|c| !c.0.is_empty()) {
            self.send(rate, centre, block);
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
            self.cur = Some((buf, std::mem::take(&mut self.gap)));
        }
        let want = 2 * (BATCH_S * rate as f64) as usize;
        if let Some((buf, _)) = self.cur.as_mut() {
            if buf.is_empty() {
                buf.reserve(want.max(iq.len()));
            }
            buf.extend_from_slice(iq);
            if buf.len() >= want {
                self.send(rate, centre, block);
            }
        }
        true
    }

    /// Sends the batch gathered so far.
    fn send(&mut self, rate: u32, centre: u64, block: Block) {
        let Some((buf, gap)) = self.cur.take() else { return };
        let msg = Msg::Block { gen: self.gen, rate, centre: centre as f64, block, gap, buf };
        if let Some(tx) = &self.tx {
            match tx.try_send(msg) {
                Ok(()) => {
                    self.shared.sent.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Full(Msg::Block { mut buf, .. })) => {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                    self.gap = true;
                    buf.clear();
                    self.spare.push(buf);
                }
                Err(TrySendError::Disconnected(_)) => self.tx = None,
                Err(TrySendError::Full(Msg::Stop)) => {}
            }
        }
    }

    fn new_gen(&mut self) {
        self.gen += 1;
        self.shared.gen.store(self.gen, Ordering::Relaxed);
    }

    fn stop(&mut self) {
        self.running = None;
        self.new_gen();
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(Msg::Stop);
        }
        if let Some((b, _)) = self.cur.take() {
            self.spare.push(b);
        }
        self.buffers -= self.spare.len();
        self.spare = Vec::new();
        self.playing = false;
    }

    /// The chosen station's audio into `audio` (the analogue audio has been
    /// muted); returns whether station audio was played. Called while DAB+
    /// is active.
    pub fn apply_audio(&mut self, audio: &mut [f32]) -> bool {
        let avail = self.audio.slots();
        if avail > MAX_FILL {
            if let Ok(c) = self.audio.read_chunk(avail - PREBUFFER) {
                c.commit_all();
            }
        }
        if !self.playing && self.audio.slots() >= PREBUFFER {
            self.playing = true;
            self.gain = 0.0;
        }
        if !self.playing {
            audio.fill(0.0);
            return false;
        }
        let n = audio.len();
        self.scratch.clear();
        self.scratch.resize(n, 0.0);
        let (got, _) = self.audio.pop_partial_slice(&mut self.scratch);
        let got = got.len();
        for (a, v) in audio.iter_mut().zip(&self.scratch[..got]) {
            self.gain = (self.gain + RAMP).min(1.0);
            *a = v * self.gain;
        }
        if got > 0 {
            self.last = audio[got - 1];
        }
        if got < n {
            // Underrun: fade out, then wait for the ring to fill again.
            let mut g = 1.0f32;
            for a in &mut audio[got..] {
                g = (g - RAMP).max(0.0);
                *a = self.last * g;
            }
            self.last = 0.0;
            self.playing = false;
        }
        got > 0
    }

    /// Not active: what the worker still wrote is let go.
    pub fn drain(&mut self) {
        let n = self.audio.slots();
        if n > 0 {
            if let Ok(c) = self.audio.read_chunk(n) {
                c.commit_all();
            }
        }
        self.playing = false;
    }
}

/// The log line of the lock.
/// A line of the decision log, queued until its turn.
#[derive(Clone, PartialEq, Debug)]
enum LogLine {
    Locked { mhz: String, name: &'static str, label: String, stations: usize },
    Lost { mhz: String },
    Listen { label: String, kbps: String },
}

fn locked_line(block: Block, label: &str, stations: usize) -> LogLine {
    LogLine::Locked { mhz: block.mhz(), name: block.name, label: label.to_string(), stations }
}

fn lost_line(block: Block) -> LogLine {
    LogLine::Lost { mhz: block.mhz() }
}

fn listen_line(label: &str, kbps: Option<u16>) -> LogLine {
    LogLine::Listen { label: label.to_string(), kbps: kbps.map_or_else(|| "?".to_string(), |k| k.to_string()) }
}

impl LogLine {
    /// Into the decision log (Italian).
    fn write(&self) {
        match self {
            LogLine::Locked { mhz, name, label, stations } => crate::applog!("DAB+: multiplex agganciato a {mhz} MHz (blocco {name}, «{label}», {stations} stazioni)"),
            LogLine::Lost { mhz } => crate::applog!("DAB+: segnale perso a {mhz} MHz"),
            LogLine::Listen { label, kbps } => crate::applog!("DAB+: ascolto di «{label}» ({kbps} kbit/s)"),
        }
    }

    #[cfg(test)]
    fn text(&self) -> String {
        match self {
            LogLine::Locked { mhz, name, label, stations } => format!("DAB+: multiplex agganciato a {mhz} MHz (blocco {name}, «{label}», {stations} stazioni)"),
            LogLine::Lost { mhz } => format!("DAB+: segnale perso a {mhz} MHz"),
            LogLine::Listen { label, kbps } => format!("DAB+: ascolto di «{label}» ({kbps} kbit/s)"),
        }
    }
}

/// The ensemble label and the rows (service id, label) as last seen.
type ListKey = (String, Vec<(u32, Option<String>)>);

/// The decoder of one activation (one rate, centre and block).
struct Session {
    gen: u64,
    rate: u32,
    block: Block,
    dec: DabDecoder,
    out: Vec<DabEvent>,
    audio: Vec<f32>,
    /// Log lines waiting for their turn, the last one written and its time.
    pending: VecDeque<LogLine>,
    logged_t: f64,
    /// The list as last seen (label, rows) and since when (stream time).
    list_key: Option<ListKey>,
    list_t: f64,
    lock_logged: bool,
    /// The choice applied, and whether its line was written.
    applied: Option<Choice>,
    listen_logged: bool,
    last_pub: f64,
    pub_state: MuxState,
    cpu0: f64,
    /// Without a signal: since when, and whether the block before was skipped.
    idle_t: Option<f64>,
    skipping: bool,
    sounds_seen: usize,
    /// Stream time the list was last looked at (four times a second).
    list_checked: f64,
    /// The last picture of the chosen station.
    picture: Option<Arc<DabPicture>>,
    /// Pictures received that could not be decoded.
    bad_pictures: u64,
    /// A picture or tags have come since the last snapshot.
    news: bool,
}

impl Session {
    fn new(gen: u64, rate: u32, centre: f64, block: Block, sh: &DabShared) -> Session {
        sh.publish_empty(rate, Some(block));
        Session {
            gen,
            rate,
            block,
            dec: DabDecoder::new(rate as f64, centre, block),
            out: Vec::with_capacity(16),
            audio: Vec::with_capacity(48_000),
            pending: VecDeque::new(),
            logged_t: f64::NEG_INFINITY,
            list_key: None,
            list_t: 0.0,
            lock_logged: false,
            applied: None,
            listen_logged: false,
            last_pub: f64::NEG_INFINITY,
            pub_state: MuxState::Searching,
            cpu0: thread_cpu_s(),
            idle_t: None,
            skipping: false,
            sounds_seen: 0,
            list_checked: f64::NEG_INFINITY,
            picture: None,
            bad_pictures: 0,
            news: false,
        }
    }

    fn queue(&mut self, line: LogLine) {
        if !self.pending.contains(&line) {
            self.pending.push_back(line);
        }
    }

    /// The choice of the window applied to the decoder.
    fn apply_choice(&mut self, sh: &DabShared) {
        let mut c = sh.choice();
        if let Some(ch) = c {
            let other_block = (ch.block_hz - self.block.hz).abs() > 1.0;
            let other_ens = ch.eid.is_some() && self.dec.ensemble().eid.is_some() && ch.eid != self.dec.ensemble().eid;
            if other_block || other_ens {
                // Another block or ensemble: the choice is forgotten.
                sh.choose(None);
                c = None;
            }
        }
        if c != self.applied {
            self.applied = c;
            self.listen_logged = false;
            self.dec.select(c.map(|c| c.subch), c.and_then(|c| c.sid));
            self.picture = None;
            self.bad_pictures = 0;
            self.news = true;
        }
        // The station's line follows the multiplex's.
        if let (Some(c), false, true) = (self.applied, self.listen_logged, self.lock_logged) {
            let rows = self.dec.rows();
            if let Some(r) = rows.iter().find(|r| r.subch_id == Some(c.subch)) {
                if r.kind == Kind::DabPlus {
                    if let Some(label) = &r.label {
                        let line = listen_line(label, r.subch.and_then(|s| s.kbps));
                        self.queue(line);
                        self.listen_logged = true;
                    }
                }
            }
        }
    }

    /// A picture came: decoded here, in the worker. One that cannot be
    /// decoded leaves the one before.
    fn picture(&mut self, p: Received) {
        match etere_dsp::picture::decode(&p.data) {
            Ok(image) => {
                let (_, _, _, h, m, _) = crate::recorder::local_time();
                self.picture = Some(Arc::new(DabPicture { image, name: p.name, kind: p.kind, file: p.data, received: (h, m) }));
                self.news = true;
            }
            Err(_) => self.bad_pictures += 1,
        }
    }

    fn process(&mut self, iq: &[i8], gap: bool, prod: &mut rtrb::Producer<f32>, sh: &DabShared) {
        self.apply_choice(sh);
        let n = (iq.len() / 2) as u64;
        if let Some(t0) = self.idle_t {
            if !idle_listen(self.dec.now() - t0) {
                self.dec.skip(n);
                self.skipping = true;
                let now = self.dec.now();
                if now - self.last_pub >= PUBLISH_MAX_S {
                    self.publish(now, sh);
                }
                return;
            }
        }
        if gap || std::mem::take(&mut self.skipping) {
            self.dec.resync();
        }
        self.out.clear();
        self.dec.process_iq(iq, &mut self.out);
        let now = self.dec.now();
        for ev in std::mem::take(&mut self.out) {
            match ev {
                DabEvent::NoSignal { .. } => {
                    if self.dec.ensemble().eid.is_none() {
                        self.idle_t = Some(now);
                    }
                }
                DabEvent::Locked { .. } => self.idle_t = None,
                DabEvent::Lost { .. } => {
                    if self.lock_logged {
                        self.queue(lost_line(self.block));
                        self.lock_logged = false;
                    }
                    self.list_key = None;
                }
                DabEvent::Tags { .. } => self.news = true,
                DabEvent::Picture { picture, .. } => self.picture(picture),
                DabEvent::Text { .. } | DabEvent::Unit { .. } => {}
            }
        }
        if self.dec.synced() {
            self.idle_t = None;
        }
        // The lock line once the label and the list are steady (looked at
        // four times a second).
        if self.dec.state() == MuxState::Locked && now - self.list_checked >= 0.25 {
            self.list_checked = now;
            let e = self.dec.ensemble();
            let rows = self.dec.rows();
            let key = (e.label.clone().unwrap_or_default(), rows.iter().map(|r| (r.sid, r.label.clone())).collect::<Vec<_>>());
            if self.list_key.as_ref() != Some(&key) {
                self.list_key = Some(key);
                self.list_t = now;
            } else if !self.lock_logged && now - self.list_t >= STEADY_S && e.label.is_some() && !rows.is_empty() {
                let line = locked_line(self.block, e.label.as_deref().unwrap_or(""), rows.len());
                self.queue(line);
                self.lock_logged = true;
            }
        }
        if !self.pending.is_empty() && now - self.logged_t >= LOG_GAP_S {
            if let Some(l) = self.pending.pop_front() {
                l.write();
                self.logged_t = now;
            }
        }
        self.audio.clear();
        self.dec.take_audio(&mut self.audio);
        if self.applied.is_some() && !self.audio.is_empty() {
            // What does not fit is dropped (the player is far behind).
            let _ = prod.push_partial_slice(&self.audio);
        }
        let since = now - self.last_pub;
        let sounds = self.dec.sounds().len();
        if (since >= PUBLISH_MIN_S && (self.news || self.dec.state() != self.pub_state || sounds != self.sounds_seen)) || since >= PUBLISH_MAX_S {
            self.sounds_seen = sounds;
            self.publish(now, sh);
        }
    }

    fn publish(&mut self, now: f64, sh: &DabShared) {
        self.last_pub = now;
        self.news = false;
        self.pub_state = self.dec.state();
        let e = self.dec.ensemble();
        let rows: Vec<RowView> = self
            .dec
            .rows()
            .into_iter()
            .map(|r| RowView {
                sid: r.sid,
                sid_hex: r.sid_hex(),
                label: r.label.clone(),
                kind: r.kind,
                pty: r.pty,
                kbps: r.subch.and_then(|s| s.kbps),
                protection: r.subch.map(|s| match s.prot {
                    etere_dsp::dab::fig::Protection::Uep { .. } => s.prot.label(),
                    _ => s.prot.short(),
                }),
                subch: r.subch_id,
                sound: if r.kind == Kind::DabPlus { r.subch_id.and_then(|id| self.dec.sounds().get(&id).copied()) } else { None },
            })
            .collect();
        let (fok, fn_, uok, un) = self.dec.figures();
        let chosen = self.dec.chosen();
        let st = self.dec.stats();
        let playing = match chosen {
            Some((_, Some(t), _)) if now - t <= NO_AUDIO_S => Playing::Audible,
            Some((_, Some(_), _)) => Playing::NoAudio,
            Some((_, None, since)) if now - since > NO_AUDIO_S => Playing::NoAudio,
            _ => Playing::Starting,
        };
        let mut s = sh.lock();
        s.seq += 1;
        s.rate = self.rate;
        s.block = Some(self.block);
        s.state = self.dec.state();
        s.eid = e.eid;
        s.label.clone_from(&e.label);
        s.rows = rows;
        s.chosen = chosen.map(|c| c.0);
        s.playing = playing;
        s.text = self.dec.text().map(str::to_string);
        s.on_air = self.dec.on_air();
        s.picture.clone_from(&self.picture);
        s.picture_pct = self.dec.picture_progress();
        s.bad_pictures = self.bad_pictures;
        s.fib_pct = (fn_ > 0).then(|| 100.0 * fok as f64 / fn_ as f64);
        s.au_pct = (un > 0).then(|| 100.0 * uok as f64 / un as f64);
        s.freq_hz = self.dec.freq_hz();
        s.stream_s = now;
        s.cpu_s = (thread_cpu_s() - self.cpu0).max(0.0);
        s.mem_bytes = self.dec.memory_bytes();
        s.units_valid = st.audio.units_valid;
        s.restarts = st.audio.restarts;
    }
}

fn worker(rx: Receiver<Msg>, back: SyncSender<Vec<i8>>, mut prod: rtrb::Producer<f32>, sh: Arc<DabShared>) {
    let mut session: Option<Session> = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Stop => {
                if session.take().is_some() {
                    sh.publish_empty(0, None);
                }
            }
            Msg::Block { gen, rate, centre, block, gap, buf } => {
                let current = sh.gen.load(Ordering::Relaxed);
                if gen != current {
                    if session.as_ref().is_some_and(|s| s.gen != current) {
                        session = None;
                        sh.publish_empty(0, None);
                    }
                } else {
                    if session.as_ref().is_none_or(|s| s.gen != gen) {
                        session = Some(Session::new(gen, rate, centre, block, &sh));
                    }
                    if let Some(s) = session.as_mut() {
                        s.process(&buf, gap, &mut prod, &sh);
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
        use DabState::*;
        let mhz = |v: f64| v * 1e6;
        type Case = (f64, f64, u32, bool, DabState, Option<&'static str>);
        let cases: &[Case] = &[
            (227.360, 227.360, 2_000_000, false, Active, Some("12C")),
            // VFO at the block edges.
            (227.360, 227.360 + 0.768, 2_000_000, false, Active, Some("12C")),
            (227.360, 227.360 - 0.768, 2_000_000, false, Active, Some("12C")),
            // Between blocks 13C and 13D: none.
            (234.992, 234.992, 2_000_000, false, NotTuned, None),
            // Below 5A and above 13F.
            (174.0, 174.0, 2_000_000, false, NotTuned, None),
            (240.0, 240.0, 2_000_000, false, NotTuned, None),
            (100.0, 100.0, 2_000_000, false, NotTuned, None),
            // 2 MS/s: the block must be centred within 132 kHz.
            (227.492, 227.360, 2_000_000, false, Active, Some("12C")),
            (227.500, 227.360, 2_000_000, false, OutOfBand, Some("12C")),
            (227.000, 227.360, 2_000_000, false, OutOfBand, Some("12C")),
            // 20 MS/s: up to 8.232 MHz away.
            (219.128, 227.360, 20_000_000, false, Active, Some("12C")),
            (219.100, 227.360, 20_000_000, false, OutOfBand, Some("12C")),
            (218.640, 216.928, 8_000_000, false, Active, Some("11A")),
            (227.360, 227.360, 2_000_000, true, Scanning, Some("12C")),
            (100.0, 100.0, 2_000_000, true, NotTuned, None),
        ];
        for &(c, v, r, s, want, name) in cases {
            let (st, b) = activation(mhz(c), mhz(v) - mhz(c), r, s, true);
            assert_eq!(st, want, "centre {c} VFO {v} rate {r} scan {s}");
            assert_eq!(b.map(|b| b.name), name);
            assert_eq!(activation(mhz(c), mhz(v) - mhz(c), r, s, false).0, NotTuned);
        }
        let b = dab::block_named("12C");
        assert_eq!(OutOfBand.reason(b).unwrap().0, "DAB+: block 12C is not wholly inside the received band (centre the receiver on 227.360 MHz)");
        assert_eq!(Scanning.reason(b).unwrap().0, "DAB+: paused during the scan");
        assert!(Active.reason(b).is_none() && NotTuned.reason(None).is_none());
    }

    #[test]
    fn log_lines() {
        let b = dab::block_named("12C").unwrap();
        assert_eq!(locked_line(b, "EXAMPLE DAB", 23).text(), "DAB+: multiplex agganciato a 227.360 MHz (blocco 12C, «EXAMPLE DAB», 23 stazioni)");
        assert_eq!(lost_line(b).text(), "DAB+: segnale perso a 227.360 MHz");
        assert_eq!(listen_line("Radio Bravo News", Some(48)).text(), "DAB+: ascolto di «Radio Bravo News» (48 kbit/s)");
        assert!(idle_listen(0.0) && !idle_listen(0.7) && idle_listen(3.1));
    }

    /// The whole session on the synthetic scene: lock line, choice, audio
    /// into the ring, playing status; a gap.
    #[test]
    fn session_on_the_synthetic_scene() {
        let o = dab::synth::Opts { rate: 2e6, seconds: 6.0, centre_hz: 227.360e6, block_hz: 227.360e6, offset_hz: 0.0, snr_db: Some(25.0), rs_errors: 0, noise_only: false, seed: 3 };
        let mut iq = Vec::new();
        dab::synth::generate(&o, &mut |s| {
            iq.extend_from_slice(s);
            Ok(())
        })
        .unwrap();
        let sh = DabShared::new();
        let block = dab::block_named("12C").unwrap();
        sh.choose(Some(Choice { block_hz: block.hz, eid: None, subch: 2, sid: None }));
        let mut s = Session::new(1, 2_000_000, 227.360e6, block, &sh);
        let (mut prod, mut cons) = rtrb::RingBuffer::new(RING * 4);
        for (k, c) in iq.chunks(2 * 131_072).enumerate() {
            s.process(c, k == 30, &mut prod, &sh);
        }
        s.publish(s.dec.now(), &sh);
        let snap = sh.lock().clone();
        assert_eq!(snap.label.as_deref(), Some("EXAMPLE DAB"));
        assert_eq!(snap.rows.len(), 8);
        assert_eq!(snap.chosen, Some(2));
        assert_eq!(snap.playing, Playing::Audible);
        assert_eq!(snap.text.as_deref(), Some("Example Artist - Example Song"));
        assert!(snap.fib_pct.unwrap() > 99.0);
        // Its picture and what is on air.
        let p = snap.picture.expect("a picture in 6 s");
        assert_eq!((p.image.width, p.image.height, p.name.as_str(), p.kind), (320, 240, "slide1.jpg", "jpg"));
        assert!(*p.file == dab::synth::slide_file(0));
        assert_eq!((snap.on_air.title.as_str(), snap.on_air.artist.as_str(), snap.bad_pictures), ("Example Song", "Example Artist", 0));
        let got = cons.slots();
        assert!(got > 4 * 48_000, "{got}");
        // The lock line waits for a steady list; the station's line for its turn.
        assert!(s.lock_logged && s.listen_logged);
        // Stop: nothing more into the ring.
        sh.choose(Some(Choice { block_hz: block.hz, eid: None, subch: 5, sid: None }));
        s.apply_choice(&sh);
        s.publish(s.dec.now(), &sh);
        assert!(sh.lock().picture.is_none() && sh.lock().on_air == OnAir::default(), "another station");
        sh.choose(None);
        let before = cons.slots();
        s.process(&iq[..2 * 131_072], false, &mut prod, &sh);
        assert_eq!(cons.slots(), before);
        let _ = cons.read_chunk(before).map(|c| c.commit_all());
    }
}
