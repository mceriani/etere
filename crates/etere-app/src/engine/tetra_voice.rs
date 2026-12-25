//! TETRA voice in clear in the listening window (feature `tetra-voice`):
//! the digital worker's part ([`Worker`]: speech frames -> speech decoder
//! -> 48 kHz voice ring, see [`super::tetra_play`]), what it shares with the
//! DSP thread and the window ([`TetraShared`], [`View`]).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

use etere_dsp::digital::{DigitalDecoder, System};
use etere_dsp::tetra_voice::SpeechFrame;

use super::tetra_play::{self, Event, Player, Stretch};
use super::tetra_sdec;
use super::voicelevel::{VoiceLevel, CEILING};
use crate::audio::AUDIO_RATE;

/// Analogue audio paused on a TETRA carrier: this long after the last valid
/// TETRA sync (or the click on a TETRA row of the scan).
pub const PAUSE_HOLD_S: f64 = 2.0;
/// A timeslot shows its traffic this long after its last traffic slot.
pub const RECENT_S: f64 = 1.5;
/// Lead margin of a stretch over the block granularity (worker and audio
/// blocks, ~16 ms each) and the burst-to-output latency, s.
pub const LEAD_MARGIN_S: f64 = 0.050;
/// More lead for the limiter's lookahead: the second frame of a burst can
/// wait for the next burst (56.67 ms later) before it is due.
pub const LOOKAHEAD_LEAD_S: f64 = 0.060;
/// A frame held for the limiter's lookahead is released without it this
/// long before it is due (the frame after it is late: frame 18, or the
/// end of the call), s.
pub const LOOKAHEAD_GUARD_S: f64 = 0.040;
/// Voice the DSP thread waits for before it plays a TETRA stretch (48 kHz
/// samples; the lead is already in the buffer): 10 ms.
pub const PREBUFFER: usize = 480;
/// How fast the limiter's gain recovers, dB per 30 ms frame: slower than
/// the DMR voice's 1 dB per 20 ms frame. The ETSI decoder's speech is loud
/// (peaks near full scale) and the AGC's gain is mostly the limiter's: with
/// a fast recovery the gain climbed back ~16 dB in each pause and fell as
/// much at the next syllable (200 ms windows down to 0.85 correlation to
/// the reference after a per-window gain).
pub const RELEASE_DB_PER_FRAME: f32 = 0.25;
/// The phrase of a missing speech decoder (with this platform's file name).
pub fn no_decoder() -> String {
    format!("TETRA voice: decoder {}", tetra_sdec::not_installed())
}
pub const ENCRYPTED: &str = "encrypted traffic (declared by the network)";
pub const CELL_CLEAR: &str = "voice, encryption not declared (the cell offers no encryption)";
pub const WAITING: &str = "waiting for the encryption declaration";
pub const PAUSED: &str = "analogue audio paused: TETRA carrier";

/// Shared by the DSP thread, the worker and the window.
pub struct TetraShared {
    /// Timeslot choice: 0 automatic, 1..=4 forced.
    pub slot_choice: AtomicU8,
    /// Input sample of the last valid TETRA sync, and its generation.
    pub valid: AtomicU64,
    pub valid_gen: AtomicU64,
    /// The analogue audio is paused for a TETRA carrier now.
    pub paused: AtomicBool,
    /// Voice prebuffer of the DSP thread while a TETRA stretch plays (0:
    /// its own default).
    pub prebuffer: std::sync::atomic::AtomicUsize,
    /// Frames given to the speech decoder by verdict of their slot, frames
    /// refused because marked encrypted, frames withheld by the channel
    /// decoder because their slot was declared encrypted.
    pub to_synth_clear: AtomicU64,
    pub to_synth_undeclared: AtomicU64,
    pub to_synth_encrypted: AtomicU64,
    pub refused_encrypted: AtomicU64,
    pub withheld: AtomicU64,
    /// Test runs: (speech period, channel time of its burst's end) of every
    /// frame played, when `Some`.
    pub log: Mutex<Option<Vec<(u64, f64)>>>,
    /// Test runs: channel time of the block in which the first traffic
    /// slot was received (f64 bits; u64::MAX: none yet).
    pub first_traffic: AtomicU64,
}

impl TetraShared {
    pub fn new() -> TetraShared {
        TetraShared {
            slot_choice: AtomicU8::new(0),
            valid: AtomicU64::new(u64::MAX),
            valid_gen: AtomicU64::new(u64::MAX),
            paused: AtomicBool::new(false),
            prebuffer: std::sync::atomic::AtomicUsize::new(0),
            to_synth_clear: AtomicU64::new(0),
            to_synth_undeclared: AtomicU64::new(0),
            to_synth_encrypted: AtomicU64::new(0),
            refused_encrypted: AtomicU64::new(0),
            withheld: AtomicU64::new(0),
            log: Mutex::new(None),
            first_traffic: AtomicU64::new(u64::MAX),
        }
    }
}

impl Default for TetraShared {
    fn default() -> Self {
        Self::new()
    }
}

/// Traffic of one timeslot in the last [`RECENT_S`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlotState {
    #[default]
    None,
    Encrypted,
    Clear,
    Undeclared,
    /// Traffic held until the network declares its encryption.
    Waiting,
}

impl SlotState {
    pub fn phrase(self) -> &'static str {
        match self {
            SlotState::None => "no traffic",
            SlotState::Encrypted => ENCRYPTED,
            SlotState::Clear => "clear voice (declared)",
            SlotState::Undeclared => "voice, encryption not declared",
            SlotState::Waiting => WAITING,
        }
    }
}

/// What the window shows of the TETRA voice.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct View {
    /// Why the speech decoder is not available (None: available, or not
    /// asked yet).
    pub missing: Option<String>,
    pub choice: u8,
    /// The timeslot played and its verdict phrase.
    pub played: Option<(u8, &'static str)>,
    pub slots: [SlotState; 4],
    /// The cell says it offers no encryption (its undeclared traffic plays
    /// at once).
    pub cell_clear: bool,
}

impl View {
    fn any_traffic(&self) -> bool {
        self.slots.iter().any(|s| *s != SlotState::None) || self.played.is_some()
    }

    fn decodable(&self) -> bool {
        self.slots.iter().any(|s| matches!(s, SlotState::Clear | SlotState::Undeclared)) || self.played.is_some()
    }

    /// The lines of the Digitale tab (empty: nothing to say).
    pub fn lines(&self) -> Vec<(String, SlotState)> {
        let mut v = Vec::new();
        for (i, s) in self.slots.iter().enumerate() {
            let tn = i as u8 + 1;
            let playing = self.played.filter(|p| p.0 == tn);
            if *s == SlotState::None && playing.is_none() && self.choice != tn {
                continue;
            }
            let (phrase, state) = match playing {
                Some((_, p)) => (p, if p.contains("clear voice") { SlotState::Clear } else { SlotState::Undeclared }),
                None if *s == SlotState::Undeclared && self.cell_clear => (CELL_CLEAR, *s),
                None => (s.phrase(), *s),
            };
            v.push((format!("timeslot {tn}: {phrase}{}", if playing.is_some() && self.missing.is_none() { " · listening" } else { "" }), state));
        }
        if self.missing.is_some() && self.decodable() {
            v.push((no_decoder(), SlotState::None));
        }
        v
    }

    /// The part of the status bar's line.
    pub fn status(&self) -> Option<String> {
        if self.missing.is_some() && self.decodable() {
            return Some(no_decoder());
        }
        if let Some((tn, p)) = self.played {
            return Some(format!("timeslot {tn} · {p}"));
        }
        if self.slots.contains(&SlotState::Encrypted) {
            return Some(ENCRYPTED.to_string());
        }
        if let Some(i) = self.slots.iter().position(|s| *s == SlotState::Waiting) {
            return Some(format!("timeslot {}: {WAITING}", i + 1));
        }
        if self.choice != 0 && !self.any_traffic() {
            return Some(format!("timeslot {}: no traffic", self.choice));
        }
        None
    }
}

/// Silence for the lead of a stretch (at most ~0.15 s at 48 kHz).
static ZEROS: [f32; 8_192] = [0.0; 8_192];

/// The worker's TETRA voice.
pub struct Worker {
    player: Player,
    frames: Vec<(f64, SpeechFrame)>,
    up: etere_dsp::Resampler,
    out48: Vec<f32>,
    level: VoiceLevel,
    /// The speech decoder, looked for when TETRA is first recognised
    /// (None: not yet), so that nothing is loaded on other channels.
    decoder: Option<Result<(), &'static str>>,
    /// Per timeslot: channel time of the last slot declared encrypted,
    /// declared clear, not declared; and the counters they come from.
    seen: [[f64; 4]; 4],
    prev: [[u64; 4]; 4],
    view: View,
    /// The limiter's lookahead: the last frame at 48 kHz (not yet scaled),
    /// its gain bound, when it is due (channel time); the gain reached at
    /// the end of the frame before.
    pend: Vec<f32>,
    pend_gain: f32,
    pend_due: f64,
    has_pend: bool,
    env: f32,
    /// Stretch schedule: channel time when its first frame was pushed,
    /// lead (s), first speech period.
    origin: f64,
    lead: f64,
    first: u64,
}

fn resampler() -> etere_dsp::Resampler {
    etere_dsp::Resampler::new(8_000.0, AUDIO_RATE as f64, 3_800.0)
}

impl Worker {
    pub fn new() -> Worker {
        Worker {
            player: Player::new(),
            frames: Vec::with_capacity(64),
            up: resampler(),
            out48: Vec::with_capacity(2_048),
            level: VoiceLevel::new(),
            decoder: None,
            seen: [[f64::NEG_INFINITY; 4]; 4],
            prev: [[0; 4]; 4],
            view: View::default(),
            pend: Vec::with_capacity(2_048),
            pend_gain: 1.0,
            pend_due: 0.0,
            has_pend: false,
            env: 1.0,
            origin: 0.0,
            lead: 0.0,
            first: 0,
        }
    }

    pub fn view(&self) -> &View {
        &self.view
    }

    /// The carrier was lost: the stretch ends.
    pub fn stop(&mut self, lines: &mut Vec<(f64, String)>, t: f64) {
        self.player.stop();
        self.events(lines, t);
    }

    fn events(&mut self, lines: &mut Vec<(f64, String)>, t: f64) {
        let found = if self.decoder.is_some_and(|d| d.is_ok()) { "found".to_string() } else { tetra_sdec::not_installed() };
        for e in self.player.events.drain(..) {
            lines.push(match e {
                Event::Start(s) => (s.start_s, format!("TETRA voice timeslot {}: start, {}", s.tn, first_phrase(&s))),
                Event::End(s) => (
                    t.max(s.last_s),
                    format!(
                        "TETRA voice timeslot {}: end, {} frames played ({} received, {} filled), {} bad; {}; voice decoder: {found}",
                        s.tn,
                        s.played,
                        s.received,
                        s.filled,
                        s.bad,
                        s.verdict_text()
                    ),
                ),
            });
        }
    }

    /// After the decoder's block: plays the new speech frames, follows the
    /// timeslots; event lines go to `lines`. Returns whether the view
    /// changed.
    pub fn block(&mut self, dec: &mut DigitalDecoder, sh: &TetraShared, ring: &mut rtrb::Producer<f32>, lines: &mut Vec<(f64, String)>) -> bool {
        let now = dec.time();
        let mut changed = false;
        if self.decoder.is_none() && dec.active() == Some(System::Tetra) {
            let d = tetra_sdec::available();
            self.decoder = Some(d);
            self.view.missing = d.err().map(str::to_string);
            changed = true;
        }
        self.player.set_choice(sh.slot_choice.load(Ordering::Relaxed));
        dec.take_speech(&mut self.frames);
        if !self.frames.is_empty() {
            let mut guard = if self.decoder.is_some_and(|d| d.is_ok()) { tetra_sdec::lock().ok() } else { None };
            let mut log = sh.log.lock().unwrap_or_else(|p| p.into_inner());
            // Taken out and put back: the vector keeps its capacity.
            let mut frames = std::mem::take(&mut self.frames);
            for (t, f) in frames.drain(..) {
                if self.player.frame(guard.as_deref_mut(), t, &f) {
                    // A new stretch: what is left of the last one, then the
                    // output chain afresh after the lead that keeps every
                    // later frame in time.
                    self.flush(ring);
                    self.up = resampler();
                    self.level.new_over();
                    self.env = f32::INFINITY;
                    self.first = self.player.current().map_or(0, |s| s.first);
                    self.lead = tetra_play::lead_s(self.first, LEAD_MARGIN_S + LOOKAHEAD_LEAD_S);
                    self.origin = now;
                    if guard.is_some() {
                        let n = ((self.lead * AUDIO_RATE as f64) as usize).min(ZEROS.len());
                        let _ = ring.push_partial_slice(&ZEROS[..n]);
                        sh.prebuffer.store(PREBUFFER, Ordering::Relaxed);
                    }
                }
                if self.player.out.is_empty() {
                    continue;
                }
                let k = f.period + f.index as u64;
                if let Some(l) = log.as_mut() {
                    l.push((k, t));
                }
                let n = self.player.out.len();
                for i in 0..n {
                    let o = self.player.out[i];
                    self.frame_out(&o, t, k + 1 + i as u64 - n as u64, ring);
                }
            }
            self.frames = frames;
        }
        // A held frame whose successor is late goes out on its own.
        if self.has_pend && now + LOOKAHEAD_GUARD_S >= self.pend_due {
            self.flush(ring);
        }
        self.player.tick(now);
        if self.player.current().is_none() {
            self.flush(ring);
            sh.prebuffer.store(0, Ordering::Relaxed);
        }
        self.events(lines, now);
        let tot = self.player.totals;
        sh.to_synth_clear.store(tot.to_synth_clear, Ordering::Relaxed);
        sh.to_synth_undeclared.store(tot.to_synth_undeclared, Ordering::Relaxed);
        sh.to_synth_encrypted.store(tot.to_synth_encrypted, Ordering::Relaxed);
        sh.refused_encrypted.store(tot.refused_encrypted, Ordering::Relaxed);
        // Traffic per timeslot, from the channel decoder's counters.
        let mut slots = [SlotState::None; 4];
        if let Some(st) = dec.tetra_slots() {
            let mut withheld = 0;
            if sh.first_traffic.load(Ordering::Relaxed) == u64::MAX && st.iter().any(|s| s.full + s.half > 0) {
                sh.first_traffic.store(now.to_bits(), Ordering::Relaxed);
            }
            for (i, s) in st.iter().enumerate() {
                withheld += s.frames_withheld;
                let c = [s.slots_encrypted, s.slots_clear, s.slots_undeclared, s.slots_waiting];
                for ((seen, &new), &old) in self.seen[i].iter_mut().zip(&c).zip(&self.prev[i]) {
                    if new > old {
                        *seen = now;
                    }
                }
                self.prev[i] = c;
                let recent = |j: usize| now - self.seen[i][j] <= RECENT_S;
                // The most recent verdict; encrypted first on a tie.
                let latest = (0..4).filter(|&j| recent(j)).max_by(|&a, &b| self.seen[i][a].total_cmp(&self.seen[i][b]).then(b.cmp(&a)));
                slots[i] = match latest {
                    Some(0) => SlotState::Encrypted,
                    Some(1) => SlotState::Clear,
                    Some(2) => SlotState::Undeclared,
                    Some(_) => SlotState::Waiting,
                    None => SlotState::None,
                };
            }
            sh.withheld.store(withheld, Ordering::Relaxed);
        }
        let played = self.player.current().map(|s| (s.tn, s.verdict_text()));
        let choice = self.player.choice();
        let cell_clear = dec.tetra_cell_encryption() == Some(false);
        if self.view.slots != slots || self.view.played != played || self.view.choice != choice || self.view.cell_clear != cell_clear {
            self.view.cell_clear = cell_clear;
            self.view.slots = slots;
            self.view.played = played;
            self.view.choice = choice;
            return true;
        }
        changed
    }
}

impl Worker {
    /// One 8 kHz frame of speech period `k` (burst at channel time `t`):
    /// resampled, its gain from the speech level estimate bounded by the
    /// limiter's ceiling; held until the next frame (or its due time) so
    /// that the gain ramps smoothly into the next frame's bound.
    fn frame_out(&mut self, o: &[f32; tetra_sdec::FRAME_SAMPLES], t: f64, k: u64, ring: &mut rtrb::Producer<f32>) {
        self.out48.clear();
        self.up.process(o, &mut self.out48);
        let peak = self.out48.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let mut g = self.level.speech_gain(o, t, 0.03);
        if peak * g > CEILING {
            g = CEILING / peak;
        }
        if self.has_pend {
            self.emit(Some(g), ring);
        }
        std::mem::swap(&mut self.pend, &mut self.out48);
        self.pend_gain = g;
        self.pend_due = self.origin + self.lead + 0.03 * k.saturating_sub(self.first) as f64;
        self.has_pend = true;
    }

    /// Releases the held frame without lookahead.
    fn flush(&mut self, ring: &mut rtrb::Producer<f32>) {
        if self.has_pend {
            self.emit(None, ring);
        }
    }

    /// The held frame with its gain ramp: from the gain reached so far to
    /// the lowest of its own bound, the next frame's and the release
    /// limit; both ends are under its bound, so the whole frame is.
    fn emit(&mut self, next: Option<f32>, ring: &mut rtrb::Producer<f32>) {
        let from = self.env.min(self.pend_gain);
        let to = self.pend_gain.min(next.unwrap_or(self.pend_gain)).min(from * 10f32.powf(RELEASE_DB_PER_FRAME / 20.0));
        let n = self.pend.len() as f32;
        for (i, x) in self.pend.iter_mut().enumerate() {
            *x *= from + (to - from) * (i + 1) as f32 / n;
        }
        let _ = ring.push_partial_slice(&self.pend);
        self.env = to;
        self.has_pend = false;
    }
}

fn first_phrase(s: &Stretch) -> &'static str {
    s.verdict_text()
}
