//! ADS-B / Mode S on 1090 MHz during normal listening: the DSP thread's side
//! ([`AdsbLink`]) and the worker thread ("etere-adsb").
//!
//! The link is idle unless [`activation`] says so: tuned on 1090 MHz, a
//! sampling rate of at least 2 MS/s, the band 1090 MHz +- 0.9 MHz inside the
//! captured band, no scan. While idle nothing is copied and the worker holds
//! no decoder. While active the DSP thread copies each raw IQ block into a
//! recycled buffer and hands it to the worker through a bounded queue: when
//! no buffer is free or the queue is full the block is dropped and counted;
//! the DSP thread never waits. The worker runs [`AdsbDecoder`] on exactly
//! 1090 MHz (offset = 1090 MHz - centre, whatever the VFO's small error) and
//! publishes a snapshot of the aircraft table for the window
//! ([`AdsbSnapshot`], at most twice per second).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use etere_dsp::adsb::frame::Category;
use etere_dsp::adsb::{AcRow, AdsbConfig, AdsbDecoder, AdsbFrame, Aircraft, Extra};

/// The ADS-B / Mode S downlink frequency, Hz.
pub const ADSB_HZ: f64 = 1_090_000_000.0;
/// The tuned frequency counts as 1090 MHz within this distance, Hz.
pub const TUNE_TOL_HZ: f64 = 100_000.0;
/// Half the band the decoder needs around 1090 MHz, Hz.
pub const HALF_BAND_HZ: f64 = 900_000.0;
/// Lowest sampling rate the decoder takes, S/s.
pub const MIN_RATE: u32 = 2_000_000;
/// An aircraft is shown after this many valid frames. The false-frame
/// estimate of `--adsb-test` (CRC-rejected candidates and overlaid
/// addresses on the captures) is well under one false frame per day; two
/// frames from the same address make a false row practically impossible.
pub const MIN_FRAMES: u32 = 2;
/// Trail: at most one point every this many seconds, at most this many.
pub const TRAIL_STEP_S: f64 = 2.0;
pub const TRAIL_MAX: usize = 150;
/// Snapshots: not more often than this (s), and at least this often while
/// active (s; the "Sentito" column counts seconds).
const PUBLISH_MIN_S: f64 = 0.5;
const PUBLISH_MAX_S: f64 = 1.0;
/// Buffers in the pool (and queue length): about 100 ms at 20 MS/s.
const POOL: usize = 16;

/// Whether ADS-B runs, and why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AdsbState {
    /// The tuned frequency is not 1090 MHz.
    #[default]
    NotTuned = 0,
    Active = 1,
    /// Tuned on 1090 MHz, but the sampling rate is below 2 MS/s.
    RateLow = 2,
    /// Tuned on 1090 MHz, but 1090 MHz +- 0.9 MHz is not all inside the
    /// captured band.
    OutOfBand = 3,
    /// Tuned on 1090 MHz while a scan runs.
    Scanning = 4,
}

impl AdsbState {
    fn from_u8(v: u8) -> AdsbState {
        match v {
            1 => AdsbState::Active,
            2 => AdsbState::RateLow,
            3 => AdsbState::OutOfBand,
            4 => AdsbState::Scanning,
            _ => AdsbState::NotTuned,
        }
    }

    /// Why ADS-B does not run although tuned on 1090 MHz (for the
    /// header): long and short forms.
    pub fn reason(self) -> Option<(&'static str, &'static str)> {
        match self {
            AdsbState::RateLow => Some(("ADS-B: needs a band of at least 2 MS/s", "ADS-B: needs 2 MS/s")),
            AdsbState::OutOfBand => Some(("ADS-B: 1090 MHz is outside the usable received band (too close to the edge)", "ADS-B: out of band")),
            AdsbState::Scanning => Some(("ADS-B: paused during the scan", "ADS-B: paused")),
            AdsbState::NotTuned | AdsbState::Active => None,
        }
    }
}

/// The activation rule. `centre_hz`: hardware centre; `offset_hz`: VFO
/// offset from it; `rate`: sampling rate; `auto`: the "Digitale" setting is
/// "Automatico" (with "Spento" or a forced system ADS-B never runs and
/// nothing changes on 1090 MHz).
pub fn activation(centre_hz: f64, offset_hz: f64, rate: u32, scanning: bool, auto: bool) -> AdsbState {
    if !auto || (centre_hz + offset_hz - ADSB_HZ).abs() > TUNE_TOL_HZ + 0.5 {
        return AdsbState::NotTuned;
    }
    if scanning {
        return AdsbState::Scanning;
    }
    if rate < MIN_RATE {
        return AdsbState::RateLow;
    }
    // 1 Hz of slack for the rounding of the centre.
    if (ADSB_HZ - centre_hz).abs() + HALF_BAND_HZ > rate as f64 / 2.0 + 1.0 {
        return AdsbState::OutOfBand;
    }
    AdsbState::Active
}

/// Rows of aircraft heard only in Mode A/C have this bit in their
/// `address` (above the 24-bit Mode S addresses), with the row's own id.
pub const MODE_AC_ID: u32 = 0x8000_0000;

/// What a Mode A/C row adds (its code is in `squawk`, its altitude in
/// `altitude_ft`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModeAc {
    pub ident: bool,
    /// The altitude replies were empty.
    pub alt_empty: bool,
    pub replies: u32,
}

/// One aircraft of the snapshot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plane {
    pub address: u32,
    /// DF18 with a non-ICAO address.
    pub non_icao: bool,
    /// Callsign without trailing blanks (None until identified).
    pub callsign: Option<String>,
    pub category: Option<Category>,
    pub altitude_ft: Option<i32>,
    pub vertical_rate_fpm: Option<i32>,
    pub ground_speed_kt: Option<f32>,
    pub track_deg: Option<f32>,
    /// Latest position (lat, lon), degrees.
    pub position: Option<(f64, f64)>,
    pub surface: bool,
    /// Squawk as four octal digits in a number (0o7700 = 7700).
    pub squawk: Option<u16>,
    /// Stream seconds of the first frame (row order) and since the last.
    pub first_seen: f64,
    pub age_s: f64,
    pub frames: u32,
    /// Past positions, oldest first (one at most every [`TRAIL_STEP_S`]).
    pub trail: Vec<(f64, f64)>,
    /// The values beyond the table's (GNSS altitude, autopilot, replies).
    pub extra: Extra,
    /// A row of an aircraft heard only in Mode A/C (`address` is then
    /// [`MODE_AC_ID`] | the row's id).
    pub modeac: Option<ModeAc>,
}

impl Plane {
    /// A row from the Mode A/C rows of the decoder.
    pub fn from_ac(r: &AcRow, now: f64) -> Plane {
        Plane {
            address: MODE_AC_ID | r.id,
            altitude_ft: r.altitude_ft,
            squawk: Some(r.code),
            first_seen: r.first,
            age_s: (now - r.last).max(0.0),
            frames: r.replies,
            modeac: Some(ModeAc { ident: r.ident, alt_empty: r.alt_empty, replies: r.replies }),
            ..Default::default()
        }
    }
}

/// What the window shows: aircraft with at least [`MIN_FRAMES`] valid
/// frames, in order of first appearance, and the counters.
#[derive(Clone, Debug, Default)]
pub struct AdsbSnapshot {
    /// Bumped on every publication.
    pub seq: u64,
    pub planes: Vec<Plane>,
    /// Valid frames since the decoder started (or "Svuota").
    pub frames_valid: u64,
    /// Stream seconds decoded, and wall-clock time spent in the decoder
    /// (an upper bound of its CPU time: includes preemption), s.
    pub stream_s: f64,
    pub busy_s: f64,
    /// Sampling rate and offset of 1090 MHz from the centre, Hz.
    pub rate: u32,
    pub offset_hz: f64,
}

/// Shared by the DSP thread, the worker and the window.
pub struct AdsbShared {
    snapshot: Mutex<AdsbSnapshot>,
    /// Current state, set by the DSP thread per block ([`AdsbState`]).
    state: AtomicU8,
    /// Blocks dropped because the worker was behind (since the start).
    pub dropped: AtomicU64,
    /// Blocks handed to the worker (since the start).
    pub sent: AtomicU64,
    /// Generation of the DSP side's configuration (blocks of an older one
    /// are stale).
    gen: AtomicU64,
    /// Receiver position for the decoder, and its generation.
    receiver: Mutex<Option<(f64, f64)>>,
    receiver_gen: AtomicU64,
    /// Bumped by "Svuota".
    clear_gen: AtomicU64,
}

impl Default for AdsbShared {
    fn default() -> Self {
        Self::new()
    }
}

impl AdsbShared {
    pub fn new() -> AdsbShared {
        AdsbShared {
            snapshot: Mutex::new(AdsbSnapshot::default()),
            state: AtomicU8::new(0),
            dropped: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            receiver: Mutex::new(None),
            receiver_gen: AtomicU64::new(0),
            clear_gen: AtomicU64::new(0),
        }
    }

    pub fn state(&self) -> AdsbState {
        AdsbState::from_u8(self.state.load(Ordering::Relaxed))
    }

    pub fn lock(&self) -> MutexGuard<'_, AdsbSnapshot> {
        self.snapshot.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Receiver position for the decoder (at start and whenever the user
    /// saves "Posizione…").
    pub fn set_receiver(&self, pos: Option<(f64, f64)>) {
        *self.receiver.lock().unwrap_or_else(|p| p.into_inner()) = pos;
        self.receiver_gen.fetch_add(1, Ordering::Relaxed);
    }

    fn receiver(&self) -> Option<(f64, f64)> {
        *self.receiver.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// "Svuota": the worker empties its aircraft table.
    pub fn clear(&self) {
        self.clear_gen.fetch_add(1, Ordering::Relaxed);
    }

    /// Publishes an empty snapshot (worker stopped or restarted).
    fn publish_empty(&self, rate: u32, offset_hz: f64) {
        let mut s = self.lock();
        let seq = s.seq + 1;
        *s = AdsbSnapshot { seq, rate, offset_hz, ..Default::default() };
    }
}

enum Msg {
    Block { gen: u64, rate: u32, offset_hz: f64, buf: Vec<i8> },
    /// The link went idle: drop the decoder.
    Stop,
}

/// The DSP thread's side.
pub struct AdsbLink {
    shared: Arc<AdsbShared>,
    tx: Option<SyncSender<Msg>>,
    back: Receiver<Vec<i8>>,
    spare: Vec<Vec<i8>>,
    /// Buffers alive (spare, queued or in the worker).
    buffers: usize,
    /// Running for (rate, centre).
    running: Option<(u32, u64)>,
    gen: u64,
    /// The "Digitale" setting is "Automatico".
    auto: bool,
}

impl AdsbLink {
    /// Spawns the worker (it waits on its queue: no work while idle).
    pub fn new(shared: Arc<AdsbShared>) -> AdsbLink {
        let (tx, rx) = sync_channel::<Msg>(POOL);
        // Room for every buffer: the worker's returns never fail.
        let (back_tx, back) = sync_channel::<Vec<i8>>(POOL + 2);
        let sh = shared.clone();
        let spawned = std::thread::Builder::new().name("etere-adsb".into()).spawn(move || worker(rx, back_tx, sh));
        AdsbLink { shared, tx: spawned.is_ok().then_some(tx), back, spare: Vec::new(), buffers: 0, running: None, gen: 0, auto: true }
    }

    /// The "Digitale" setting (ADS-B runs only with "Automatico").
    pub fn set_digital_auto(&mut self, auto: bool) {
        self.auto = auto;
    }

    /// One raw IQ block of the DSP thread; returns true while ADS-B is
    /// active (the audio is silenced and the other decoders are not fed).
    pub fn feed(&mut self, iq: &[i8], rate: u32, centre: u64, offset: f64, scanning: bool) -> bool {
        let state = activation(centre as f64, offset, rate, scanning, self.auto);
        self.shared.state.store(state as u8, Ordering::Relaxed);
        if state != AdsbState::Active || self.tx.is_none() {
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
        if self.running != Some((rate, centre)) {
            self.running = Some((rate, centre));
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
                return true;
            }
        };
        buf.clear();
        buf.extend_from_slice(iq);
        let msg = Msg::Block { gen: self.gen, rate, offset_hz: ADSB_HZ - centre as f64, buf };
        if let Some(tx) = &self.tx {
            match tx.try_send(msg) {
                Ok(()) => {
                    self.shared.sent.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Full(Msg::Block { buf, .. })) => {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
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
            // A full queue holds only stale blocks: the worker drops the
            // decoder at the first of them anyway.
            let _ = tx.try_send(Msg::Stop);
        }
        self.buffers -= self.spare.len();
        self.spare = Vec::new();
    }
}

/// The worker's per-aircraft trail.
#[derive(Default)]
struct Trail {
    points: VecDeque<(f64, f64)>,
    last_t: f64,
}

impl Trail {
    /// Adds a position at stream time `t` (one point at most every
    /// [`TRAIL_STEP_S`], at most [`TRAIL_MAX`]).
    fn add(&mut self, t: f64, p: (f64, f64)) {
        if !self.points.is_empty() && t - self.last_t < TRAIL_STEP_S {
            return;
        }
        if self.points.len() == TRAIL_MAX {
            self.points.pop_front();
        }
        self.points.push_back(p);
        self.last_t = t;
    }
}

/// Whether an aircraft of the decoder's table is shown.
pub fn shown(a: &Aircraft) -> bool {
    a.frames >= MIN_FRAMES
}

/// The decoder of one activation (one rate and centre).
struct Session {
    gen: u64,
    rate: u32,
    offset_hz: f64,
    dec: AdsbDecoder,
    receiver_gen: u64,
    clear_gen: u64,
    trails: HashMap<u32, Trail>,
    out: Vec<AdsbFrame>,
    /// Valid frames of the decoders before the last "Svuota" are not
    /// counted: the counter starts again with the table.
    frames_at_pub: u64,
    last_pub: f64,
    busy_s: f64,
    build: Vec<Plane>,
}

impl Session {
    fn new(gen: u64, rate: u32, offset_hz: f64, sh: &AdsbShared) -> Session {
        let receiver_gen = sh.receiver_gen.load(Ordering::Relaxed);
        let dec = AdsbDecoder::new(AdsbConfig { receiver: sh.receiver(), ..AdsbConfig::new(rate as f64, offset_hz) });
        sh.publish_empty(rate, offset_hz);
        Session {
            gen,
            rate,
            offset_hz,
            dec,
            receiver_gen,
            clear_gen: sh.clear_gen.load(Ordering::Relaxed),
            trails: HashMap::new(),
            out: Vec::with_capacity(64),
            frames_at_pub: 0,
            last_pub: f64::NEG_INFINITY,
            busy_s: 0.0,
            build: Vec::new(),
        }
    }

    fn frames_valid(&self) -> u64 {
        self.dec.stats().valid.iter().sum()
    }

    fn process(&mut self, iq: &[i8], sh: &AdsbShared) {
        let cg = sh.clear_gen.load(Ordering::Relaxed);
        if cg != self.clear_gen {
            // "Svuota": a fresh decoder, the same stream position.
            let busy = self.busy_s;
            *self = Session::new(self.gen, self.rate, self.offset_hz, sh);
            self.busy_s = busy;
        }
        let rg = sh.receiver_gen.load(Ordering::Relaxed);
        if rg != self.receiver_gen {
            self.receiver_gen = rg;
            self.dec.set_receiver(sh.receiver());
        }
        let t0 = Instant::now();
        self.out.clear();
        self.dec.process_iq(iq, &mut self.out);
        for f in &self.out {
            if let Some(p) = f.position {
                self.trails.entry(f.address).or_default().add(p.time, (p.lat, p.lon));
            }
        }
        self.busy_s += t0.elapsed().as_secs_f64();
        let now = self.dec.time();
        let since = now - self.last_pub;
        let frames = self.frames_valid();
        if (since >= PUBLISH_MIN_S && frames != self.frames_at_pub) || since >= PUBLISH_MAX_S {
            self.publish(now, frames, sh);
        }
    }

    fn publish(&mut self, now: f64, frames: u64, sh: &AdsbShared) {
        self.last_pub = now;
        self.frames_at_pub = frames;
        let dec = &self.dec;
        // Trails of aircraft the decoder forgot go too.
        self.trails.retain(|addr, _| dec.aircraft().any(|a| a.address == *addr));
        self.build.clear();
        for a in dec.aircraft().filter(|a| shown(a)) {
            let trail = self.trails.get(&a.address).map(|t| t.points.iter().copied().collect()).unwrap_or_default();
            let (speed, track, _) = a.speed_track(now);
            self.build.push(Plane {
                address: a.address,
                non_icao: a.non_icao,
                callsign: a.name(now).map(|n| n.0).filter(|c| !c.is_empty()),
                category: a.category.filter(|c| c.code != 0),
                altitude_ft: a.altitude_ft,
                vertical_rate_fpm: a.vertical_rate(now).0,
                ground_speed_kt: speed,
                track_deg: track,
                position: a.position.map(|p| (p.lat, p.lon)),
                surface: a.position.is_some_and(|p| p.surface),
                squawk: a.squawk,
                first_seen: a.first_seen,
                age_s: (now - a.last_seen).max(0.0),
                frames: a.frames,
                trail,
                extra: a.extra(now),
                modeac: None,
            });
        }
        for r in dec.ac_rows().iter().filter(|r| r.shown) {
            self.build.push(Plane::from_ac(r, now));
        }
        // Oldest first: rows never jump.
        self.build.sort_by(|a, b| a.first_seen.total_cmp(&b.first_seen).then(a.address.cmp(&b.address)));
        let mut s = sh.lock();
        std::mem::swap(&mut s.planes, &mut self.build);
        s.seq += 1;
        s.frames_valid = frames;
        s.stream_s = now;
        s.busy_s = self.busy_s;
        s.rate = self.rate;
        s.offset_hz = self.offset_hz;
    }
}

fn worker(rx: Receiver<Msg>, back: SyncSender<Vec<i8>>, sh: Arc<AdsbShared>) {
    let mut session: Option<Session> = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Stop => {
                if session.take().is_some() {
                    sh.publish_empty(0, 0.0);
                }
            }
            Msg::Block { gen, rate, offset_hz, buf } => {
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
                        session = Some(Session::new(gen, rate, offset_hz, &sh));
                    }
                    if let Some(s) = session.as_mut() {
                        s.process(&buf, &sh);
                    }
                }
                let _ = back.try_send(buf);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_rule() {
        use AdsbState::*;
        let mhz = |v: f64| v * 1e6;
        // (centre MHz, VFO MHz, rate, scanning) -> state
        let cases: &[(f64, f64, u32, bool, AdsbState)] = &[
            (1090.0, 1090.0, 20_000_000, false, Active),
            (1090.0, 1090.0, 12_500_000, false, Active),
            (1089.0, 1090.0, 8_000_000, false, Active),
            (1093.0, 1090.0, 8_000_000, false, Active),
            (1093.2, 1090.0, 8_000_000, false, OutOfBand),
            // 8 MS/s: 1090 +- 0.9 inside +-4 MHz when the centre is within 3.1 MHz.
            (1093.1, 1090.05, 8_000_000, false, Active),
            (1093.11, 1090.0, 8_000_000, false, OutOfBand),
            (1090.0, 1090.0, 2_000_000, false, Active),
            (1090.1, 1090.0, 2_000_000, false, Active),
            (1089.9, 1090.0, 2_000_000, false, Active),
            (1090.15, 1090.05, 2_000_000, false, OutOfBand),
            (1090.0, 1090.0, 1_000_000, false, RateLow),
            (1090.0, 1090.1, 20_000_000, false, Active),
            (1090.0, 1089.9, 20_000_000, false, Active),
            (1090.0, 1090.2, 20_000_000, false, NotTuned),
            (1090.0, 1090.2, 2_000_000, false, NotTuned),
            (1090.0, 1089.8, 20_000_000, false, NotTuned),
            (1090.0, 1090.0, 20_000_000, true, Scanning),
            (145.0, 144.8, 2_000_000, false, NotTuned),
            (145.0, 144.8, 2_000_000, true, NotTuned),
        ];
        for &(c, v, r, s, want) in cases {
            assert_eq!(activation(mhz(c), mhz(v) - mhz(c), r, s, true), want, "centre {c} VFO {v} rate {r} scan {s}");
            // "Digitale" not on "Automatico": never, and no reason shown.
            assert_eq!(activation(mhz(c), mhz(v) - mhz(c), r, s, false), NotTuned, "centre {c} VFO {v} rate {r} scan {s}, not automatic");
        }
        assert!(NotTuned.reason().is_none() && Active.reason().is_none());
        assert!(RateLow.reason().unwrap().0.contains("2 MS/s"));
        assert!(OutOfBand.reason().unwrap().0.contains("outside the usable"));
    }

    #[test]
    fn trail_limits() {
        let mut t = Trail::default();
        for k in 0..1000 {
            // A position every 0.5 s: one point every 2 s is kept.
            t.add(k as f64 * 0.5, (k as f64, 0.0));
        }
        assert_eq!(t.points.len(), TRAIL_MAX);
        let pts: Vec<f64> = t.points.iter().map(|p| p.0).collect();
        assert!(pts.windows(2).all(|w| w[1] - w[0] == 4.0), "one point every 2 s");
        assert_eq!(*pts.last().unwrap(), 996.0);
        let mut t = Trail::default();
        t.add(10.0, (1.0, 1.0));
        t.add(11.9, (2.0, 2.0));
        t.add(12.0, (3.0, 3.0));
        assert_eq!(t.points.len(), 2);
    }

    /// The published table on synthetic frames: the 2-frame rule, row
    /// order, expiry after 60 s.
    #[test]
    fn table_rules() {
        use etere_dsp::adsb::frame::RawFrame;
        let sh = Arc::new(AdsbShared::new());
        let mut s = Session::new(1, 2_000_000, 0.0, &sh);
        // Published example frames (DF17 identification of 4840D6
        // "KLM1023", and an airborne position of 40621D).
        let ident = RawFrame::from_hex("8D4840D6202CC371C32CE0576098").unwrap();
        let pos = RawFrame::from_hex("8D40621D58C382D690C8AC2863A7").unwrap();
        assert!(s.dec.feed_frame(&ident, 0.0).is_some());
        assert!(s.dec.feed_frame(&pos, 0.5).is_some());
        s.publish(1.0, 2, &sh);
        assert!(sh.lock().planes.is_empty(), "one frame each: nothing shown");
        assert!(s.dec.feed_frame(&pos, 1.5).is_some());
        assert!(s.dec.feed_frame(&ident, 2.0).is_some());
        s.publish(2.0, 4, &sh);
        let p = sh.lock().planes.clone();
        assert_eq!(p.iter().map(|p| p.address).collect::<Vec<_>>(), vec![0x4840D6, 0x40621D], "order of first appearance");
        assert_eq!(p[0].callsign.as_deref(), Some("KLM1023"));
        assert_eq!(p[1].altitude_ft, Some(38000));
        assert!(shown(s.dec.aircraft().next().unwrap()));
        // 60 s after the last frame the decoder forgets them (its clock is
        // the stream; the table is published at most 1 s later: feed 64 s
        // of silence).
        let silence = vec![0i8; 2 * 2_000_000];
        for _ in 0..64 {
            s.process(&silence, &sh);
        }
        assert!(sh.lock().planes.is_empty(), "expired after 60 s");
        assert!(s.trails.is_empty());
    }

    /// Mode A/C rows in the snapshot: after the Mode S rows that came
    /// first, with their own id, never with a position.
    #[test]
    fn modeac_rows_published() {
        use etere_dsp::adsb::frame::RawFrame;
        use etere_dsp::adsb::AcReply;
        let sh = Arc::new(AdsbShared::new());
        let mut s = Session::new(1, 20_000_000, 0.0, &sh);
        let ident = RawFrame::from_hex("8D4840D6202CC371C32CE0576098").unwrap();
        s.dec.feed_frame(&ident, 0.0).unwrap();
        s.dec.feed_frame(&ident, 0.2).unwrap();
        let dwell = |t: f64| -> Vec<AcReply> { (0..3).map(|k| AcReply { time: t + 0.004 * k as f64, code: 0o7000, ident: k < 2, level_db: 20.0 }).collect() };
        s.dec.feed_ac(&dwell(1.0), 1.5);
        s.publish(1.5, 2, &sh);
        assert_eq!(sh.lock().planes.len(), 1, "one dwell: no row yet");
        s.dec.feed_ac(&dwell(5.0), 5.5);
        s.publish(5.5, 2, &sh);
        let p = sh.lock().planes.clone();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].address, 0x4840D6);
        let ac = &p[1];
        assert_eq!(ac.address & MODE_AC_ID, MODE_AC_ID);
        assert_eq!(ac.squawk, Some(0o7000));
        assert!(ac.position.is_none());
        assert_eq!(ac.modeac, Some(ModeAc { ident: true, alt_empty: false, replies: 6 }));
        let id = ac.address;
        s.dec.feed_ac(&dwell(9.0), 9.5);
        s.publish(9.5, 2, &sh);
        assert_eq!(sh.lock().planes[1].address, id, "stable id");
    }
}
