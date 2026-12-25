//! Channel activity tracker: is a station transmitting on the listened
//! channel now, what is the noise level the squelch detector sees, what is
//! the station's level. Pure; the DSP thread feeds it once per block (the
//! receiver's channel level, the quantity the squelch compares) and once per
//! display frame (the channel and beside-channel power of the spectrum).
//!
//! Two independent witnesses, because each fails in a known case:
//! * level: the level against its own floor (a low percentile of 100 ms
//!   slots kept for a minute). Blind to a station that never stops.
//! * spectral: the channel S/R (channel power over the median beside it),
//!   short-averaged as powers. Blind to weak stations and busy neighbours.
//!
//! "Active" when either witness holds for `ON_S`, "idle" when neither holds
//! for `OFF_S`. Slots idle by both witnesses and at least `NOISE_GUARD_S`
//! away from any active slot are "confirmed noise": only those are used as
//! the squelch's noise.

use std::collections::VecDeque;

/// Slot length, s: the unit of the history (floor, noise, station levels).
pub const SLOT_S: f64 = 0.1;
/// History kept, s (600 slots).
pub const HISTORY_S: f64 = 60.0;
/// Floor = this percentile of the slots. The test exchanges keep the channel
/// busy ~80 % of the time (overs of 1.2-3.5 s, pauses of 0.3-0.9 s): the
/// 10th percentile still lands in the pauses; a 100 ms slot of the 20 ms
/// detector level scatters ~0.3 dB on noise, so the 10th percentile sits
/// ~0.4 dB under the noise median.
pub const FLOOR_PERCENTILE: f64 = 0.10;
/// Level witness: the level this far over the floor. A station 6 dB over the
/// noise in the channel (`prova_442_snr06`) reads noise + 7 dB; noise alone
/// never comes within 2 dB of it in 100 s of the noise-only recordings.
pub const LEVEL_OVER_FLOOR_DB: f32 = 4.0;
/// The floor is computed from at least this much history; before that the
/// level witness uses the floor carried over from before a reset, if any.
pub const MIN_FLOOR_HISTORY_S: f64 = 1.0;
/// Spectral witness: channel S/R averaged as powers over this time constant ...
pub const SPECTRAL_TAU_S: f64 = 0.3;
/// ... at least this high.
pub const SPECTRAL_ACTIVE_DB: f32 = 6.0;
/// Either witness continuously this long: active (key-up transients and
/// single noise peaks are shorter).
pub const ON_S: f64 = 0.25;
/// Neither witness this long: idle (a syllable gap of an AM station or a
/// short fade does not end the over).
pub const OFF_S: f64 = 0.5;
/// Confirmed noise: at least this far (before and after) from any slot where
/// a witness held or the tracker was active.
pub const NOISE_GUARD_S: f64 = 1.0;
/// Skipped after a reset (blocks of the old setting still in flight, the
/// detector's 20 ms average settling).
pub const SETTLE_S: f64 = 0.15;
/// Width gating: the station counts as on (for the width measurement) only
/// after this much continuous witness (key-up excluded).
pub const STATION_ON_S: f64 = 0.3;
/// Noise reference: the noise density beside the channel (spectrum)
/// converted to the detector's level of that noise in the channel
/// (`noise_in_channel_dbfs`), averaged as powers over this time constant.
/// Independent of what the channel holds, so it sees a station that never
/// stops, which the level's own floor cannot.
pub const NOISE_REF_TAU_S: f64 = 1.0;
/// The same reference over a short time constant, for the floor witness: a
/// level over the floor counts only while the channel holds `OCCUPIED_DB`
/// more than the noise beside it now. Noise that rises everywhere (an
/// interference burst) lifts both and is not a station; the short constant
/// follows a step of 6..20 dB within 0.2 s, under `ON_S`. The reference
/// witness uses the higher of the two references for the same reason.
pub const NOISE_REF_FAST_TAU_S: f64 = 0.1;
/// Reference witness: the level this far over the noise reference counts
/// as a level witness (a station that never stops).
pub const REF_WITNESS_DB: f32 = 4.0;
/// The level history's noise this far over the reference: it is not noise
/// but a station that never stops (the channel is occupied).
pub const OCCUPIED_DB: f32 = 2.0;
/// Calibration of the noise reference, dB: the spectrum's window
/// (Blackman-Harris, noise bandwidth 2.00 bins: -3.0 dB) and what the
/// channel filter lets through, measured on noise alone (`realcheck`): the
/// level reads +2.0 dB over -3.0 at 442.6 MHz, -0.2 at 161.7 MHz and +1.3
/// on the airband recording; the middle of the three.
pub const NOISE_REF_OFFSET_DB: f32 = -1.8;

/// The detector's level of the noise in a channel of noise bandwidth
/// `noise_bw_hz`, from the beside-channel noise of a spectrum frame
/// (`snr::ChannelReading::noise_dbfs`, dBFS per bin of `bin_hz`).
pub fn noise_in_channel_dbfs(noise_bin_dbfs: f32, bin_hz: f64, noise_bw_hz: f64) -> f32 {
    noise_bin_dbfs + (10.0 * (noise_bw_hz.max(1.0) / bin_hz.max(1e-9)).log10()) as f32 + NOISE_REF_OFFSET_DB
}

const SLOTS: usize = (HISTORY_S / SLOT_S) as usize;
const GUARD_SLOTS: usize = (NOISE_GUARD_S / SLOT_S) as usize;

#[derive(Clone, Copy, Debug)]
struct Slot {
    level: f32,
    /// A witness held in some block of the slot / in every block of it;
    /// the level witness in every block of it.
    any_witness: bool,
    all_witness: bool,
    all_level: bool,
    /// The tracker was active during the whole slot / during some of it.
    active_all: bool,
    active_any: bool,
    /// Short-averaged spectral S/R at the end of the slot, dB.
    snr: f32,
}

/// What the tracker publishes (copied to the UI at slot rate).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Activity {
    pub active: bool,
    /// Seconds since the tracker turned active / idle (tracked time, pauses
    /// excluded).
    pub active_for_s: f32,
    pub idle_for_s: f32,
    /// Idle -> active transitions since the start.
    pub onsets: u32,
    /// Bumped by every reset.
    pub resets: u32,
    pub paused: bool,
    pub floor_dbfs: f32,
    /// Latest channel level (detector), dBFS.
    pub level_dbfs: f32,
    /// Station's level while active: median and 10th percentile, dBFS.
    pub station_median_dbfs: f32,
    pub station_p10_dbfs: f32,
    /// Confirmed-noise level: median and 90th percentile, dBFS, and how many
    /// seconds of it the history holds.
    pub noise_median_dbfs: f32,
    pub noise_p90_dbfs: f32,
    pub noise_s: f32,
    /// Typical short-averaged spectral S/R while active (median), dB.
    pub snr_active_db: f32,
    /// Short-averaged spectral S/R now, dB.
    pub snr_now_db: f32,
    /// Seconds active in the history (the last minute).
    pub active_s: f32,
    /// Seconds of history.
    pub history_s: f32,
    /// Seconds of activity accumulated since the start (never reset).
    pub active_total_s: f64,
    /// Noise reference (see `NOISE_REF_TAU_S`), dBFS; NaN until measured.
    pub noise_ref_dbfs: f32,
}

impl Default for Activity {
    fn default() -> Self {
        Activity {
            active: false,
            active_for_s: 0.0,
            idle_for_s: 0.0,
            onsets: 0,
            resets: 0,
            paused: false,
            floor_dbfs: f32::NAN,
            level_dbfs: f32::NAN,
            station_median_dbfs: f32::NAN,
            station_p10_dbfs: f32::NAN,
            noise_median_dbfs: f32::NAN,
            noise_p90_dbfs: f32::NAN,
            noise_s: 0.0,
            snr_active_db: f32::NAN,
            snr_now_db: f32::NAN,
            active_s: 0.0,
            history_s: 0.0,
            active_total_s: 0.0,
            noise_ref_dbfs: f32::NAN,
        }
    }
}

impl Activity {
    /// Active for at least `s` seconds.
    pub fn active_at_least(&self, s: f32) -> bool {
        self.active && self.active_for_s >= s
    }
}

pub struct Tracker {
    slots: VecDeque<Slot>,
    // Slot being filled.
    slot_pow: f64,
    slot_n: u32,
    slot_t: f64,
    slot_any: bool,
    slot_all: bool,
    slot_all_level: bool,
    slot_active_all: bool,
    slot_active_any: bool,
    // Spectral short average (linear powers).
    ch_avg: f64,
    noise_avg: f64,
    spec_valid: bool,
    snr_now: f32,
    // Noise reference average (linear power).
    ref_avg: f64,
    ref_fast: f64,
    ref_valid: bool,
    // State.
    active: bool,
    run_on: f64,
    run_off: f64,
    state_since: f64,
    t: f64,
    settle_left: f64,
    paused: bool,
    floor: Option<f32>,
    prior_floor: Option<f32>,
    last_level: f32,
    witness_now: bool,
    onsets: u32,
    resets: u32,
    active_total: f64,
    snap: Activity,
    scratch: Vec<f32>,
    marks: Vec<bool>,
    next: Vec<usize>,
}

impl Default for Tracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Percentile `p` (0..1) of `v` (sorted in place); NaN if empty.
fn percentile(v: &mut [f32], p: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(f32::total_cmp);
    let i = ((v.len() - 1) as f64 * p).round() as usize;
    v[i.min(v.len() - 1)]
}

impl Tracker {
    pub fn new() -> Tracker {
        Tracker {
            slots: VecDeque::with_capacity(SLOTS + 1),
            slot_pow: 0.0,
            slot_n: 0,
            slot_t: 0.0,
            slot_any: false,
            slot_all: true,
            slot_all_level: true,
            slot_active_all: true,
            slot_active_any: false,
            ch_avg: 0.0,
            noise_avg: 0.0,
            spec_valid: false,
            snr_now: f32::NAN,
            ref_avg: 0.0,
            ref_fast: 0.0,
            ref_valid: false,
            active: false,
            run_on: 0.0,
            run_off: 0.0,
            state_since: 0.0,
            t: 0.0,
            settle_left: SETTLE_S,
            paused: false,
            floor: None,
            prior_floor: None,
            last_level: f32::NAN,
            witness_now: false,
            onsets: 0,
            resets: 0,
            active_total: 0.0,
            snap: Activity::default(),
            scratch: Vec::with_capacity(SLOTS),
            marks: Vec::with_capacity(SLOTS),
            next: Vec::with_capacity(SLOTS),
        }
    }

    /// The setting changed (tuning, mode, width, gains, amplifier). With a
    /// known shift of the channel noise (`Some(db)`: a width change scales it
    /// by 10 log10(new/old), a small retune within the channel by 0) the
    /// history is kept, its levels moved by `db`; otherwise it is cleared.
    /// Either way the witnesses start again after a short settling.
    pub fn reset(&mut self, shift_db: Option<f32>) {
        match shift_db {
            Some(s) if s.is_finite() => {
                for sl in self.slots.iter_mut() {
                    sl.level += s;
                }
                self.prior_floor = self.floor.map(|f| f + s);
            }
            _ => {
                self.slots.clear();
                self.prior_floor = None;
            }
        }
        self.slot_pow = 0.0;
        self.slot_n = 0;
        self.slot_t = 0.0;
        self.slot_any = false;
        self.slot_all = true;
        self.slot_all_level = true;
        self.slot_active_all = true;
        self.slot_active_any = false;
        self.spec_valid = false;
        self.snr_now = f32::NAN;
        self.ref_valid = false;
        self.run_on = 0.0;
        self.run_off = 0.0;
        self.settle_left = SETTLE_S;
        self.witness_now = false;
        self.resets += 1;
        self.update_floor();
        self.publish();
    }

    /// Paused while Auto mutes (gain visits, amplifier check): nothing is
    /// fed, the state is kept. A settling follows the pause.
    pub fn set_paused(&mut self, p: bool) {
        if p != self.paused {
            self.paused = p;
            if !p {
                self.settle_left = SETTLE_S;
                self.spec_valid = false;
            }
            self.snap.paused = p;
        }
    }

    /// One display frame of the spectrum: mean power per bin in the channel
    /// and the noise beside it (dBFS per bin), `dt` seconds after the last.
    pub fn frame(&mut self, channel_dbfs: f32, noise_dbfs: f32, dt: f64) {
        if self.paused || self.settle_left > 0.0 || !channel_dbfs.is_finite() || !noise_dbfs.is_finite() {
            return;
        }
        let (c, n) = (10f64.powf(channel_dbfs as f64 / 10.0), 10f64.powf(noise_dbfs as f64 / 10.0));
        if self.spec_valid {
            let a = (dt / SPECTRAL_TAU_S).clamp(0.0, 1.0);
            self.ch_avg += a * (c - self.ch_avg);
            self.noise_avg += a * (n - self.noise_avg);
        } else {
            self.ch_avg = c;
            self.noise_avg = n;
            self.spec_valid = true;
        }
        self.snr_now = (10.0 * (self.ch_avg / self.noise_avg - 1.0).max(1e-3).log10()) as f32;
    }

    /// One display frame's noise reference (`noise_in_channel_dbfs`), `dt`
    /// seconds after the last.
    pub fn noise_reference(&mut self, noise_in_channel_dbfs: f32, dt: f64) {
        if self.paused || self.settle_left > 0.0 || !noise_in_channel_dbfs.is_finite() {
            return;
        }
        let n = 10f64.powf(noise_in_channel_dbfs as f64 / 10.0);
        if self.ref_valid {
            self.ref_avg += (dt / NOISE_REF_TAU_S).clamp(0.0, 1.0) * (n - self.ref_avg);
            self.ref_fast += (dt / NOISE_REF_FAST_TAU_S).clamp(0.0, 1.0) * (n - self.ref_fast);
        } else {
            self.ref_avg = n;
            self.ref_fast = n;
            self.ref_valid = true;
        }
    }

    fn noise_ref_db(&self) -> f32 {
        if self.ref_valid {
            (10.0 * self.ref_avg.max(1e-20).log10()) as f32
        } else {
            f32::NAN
        }
    }

    /// One block of `dt` seconds with the detector's channel level at its
    /// end. Returns true when a slot closed (time to publish).
    pub fn block(&mut self, level_dbfs: f32, dt: f64) -> bool {
        if self.paused || !level_dbfs.is_finite() {
            return false;
        }
        if self.settle_left > 0.0 {
            self.settle_left -= dt;
            return false;
        }
        self.last_level = level_dbfs;
        // Level witness: over the level's own floor, or over the noise
        // reference (a station that never stops has its floor on itself).
        let r = self.noise_ref_db();
        // The floor witness needs the channel over the noise beside it now.
        let rf = (10.0 * self.ref_fast.max(1e-20).log10()) as f32;
        let over_beside = !self.ref_valid || level_dbfs >= rf + OCCUPIED_DB;
        let lw = (self.floor.is_some_and(|f| level_dbfs >= f + LEVEL_OVER_FLOOR_DB) && over_beside) || (r.is_finite() && level_dbfs >= r.max(rf) + REF_WITNESS_DB);
        let sw = self.snr_now.is_finite() && self.snr_now >= SPECTRAL_ACTIVE_DB;
        let w = lw || sw;
        self.witness_now = w;
        if w {
            self.run_on += dt;
            self.run_off = 0.0;
        } else {
            self.run_off += dt;
            self.run_on = 0.0;
        }
        if !self.active && self.run_on >= ON_S {
            self.active = true;
            self.onsets += 1;
            self.state_since = self.t + dt;
        } else if self.active && self.run_off >= OFF_S {
            self.active = false;
            self.state_since = self.t + dt;
        }
        self.t += dt;
        if self.active {
            self.active_total += dt;
        }
        self.slot_pow += 10f64.powf(level_dbfs as f64 / 10.0);
        self.slot_n += 1;
        self.slot_t += dt;
        self.slot_any |= w;
        self.slot_all &= w;
        self.slot_all_level &= lw;
        self.slot_active_all &= self.active;
        self.slot_active_any |= self.active;
        if self.slot_t + 1e-9 < SLOT_S {
            self.refresh_live();
            return false;
        }
        let level = (10.0 * (self.slot_pow / self.slot_n as f64).log10()) as f32;
        if self.slots.len() == SLOTS {
            self.slots.pop_front();
        }
        self.slots.push_back(Slot {
            level,
            any_witness: self.slot_any,
            all_witness: self.slot_all,
            all_level: self.slot_all_level,
            active_all: self.slot_active_all,
            active_any: self.slot_active_any,
            snr: self.snr_now,
        });
        self.slot_pow = 0.0;
        self.slot_n = 0;
        self.slot_t = 0.0;
        self.slot_any = false;
        self.slot_all = true;
        self.slot_all_level = true;
        self.slot_active_all = true;
        self.slot_active_any = false;
        self.update_floor();
        self.publish();
        true
    }

    /// The station is on now, for long enough that its key-up is over (the
    /// width measurement is fed only then).
    pub fn station_on(&self) -> bool {
        !self.paused && self.active && self.witness_now && self.run_on >= STATION_ON_S
    }

    pub fn snapshot(&self) -> Activity {
        self.snap
    }

    fn update_floor(&mut self) {
        if self.slots.len() as f64 * SLOT_S >= MIN_FLOOR_HISTORY_S - 1e-9 {
            self.scratch.clear();
            self.scratch.extend(self.slots.iter().map(|s| s.level));
            let f = percentile(&mut self.scratch, FLOOR_PERCENTILE);
            // Short history after a reset with a known shift: the floor
            // carried over is the safer of the two (a history made only of
            // an over would put the floor on the station).
            self.floor = Some(match self.prior_floor {
                Some(p) if (self.slots.len() as f64 * SLOT_S) < 10.0 => f.min(p),
                _ => f,
            });
        } else {
            self.floor = self.prior_floor;
        }
    }

    fn refresh_live(&mut self) {
        let r = self.noise_ref_db();
        let s = &mut self.snap;
        s.noise_ref_dbfs = r;
        s.active = self.active;
        let since = (self.t - self.state_since).max(0.0) as f32;
        s.active_for_s = if self.active { since } else { 0.0 };
        s.idle_for_s = if self.active { 0.0 } else { since };
        s.level_dbfs = self.last_level;
        s.snr_now_db = self.snr_now;
        s.onsets = self.onsets;
        s.active_total_s = self.active_total;
    }

    fn publish(&mut self) {
        self.refresh_live();
        let n = self.slots.len();
        // Slots near activity (a witness or the active state).
        self.marks.clear();
        self.marks.extend(self.slots.iter().map(|s| s.any_witness || s.active_any));
        let busy = &self.marks;
        // Distance to the nearest busy slot, both directions; the last
        // GUARD_SLOTS slots have no "after" yet and are not confirmed.
        let mut noise: Vec<f32> = std::mem::take(&mut self.scratch);
        noise.clear();
        let mut last_busy: Option<usize> = None;
        let mut next_busy = std::mem::take(&mut self.next);
        next_busy.clear();
        next_busy.resize(n, usize::MAX);
        let mut nb = usize::MAX;
        for i in (0..n).rev() {
            if busy[i] {
                nb = i;
            }
            next_busy[i] = nb;
        }
        for i in 0..n {
            if busy[i] {
                last_busy = Some(i);
                continue;
            }
            let before_ok = last_busy.is_none_or(|b| i - b > GUARD_SLOTS);
            let after_ok = if next_busy[i] == usize::MAX { i + GUARD_SLOTS < n } else { next_busy[i] - i > GUARD_SLOTS };
            if before_ok && after_ok {
                noise.push(self.slots[i].level);
            }
        }
        let s = &mut self.snap;
        s.noise_s = (noise.len() as f64 * SLOT_S) as f32;
        s.noise_median_dbfs = percentile(&mut noise, 0.5);
        s.noise_p90_dbfs = percentile(&mut noise, 0.9);
        // The station's slots: active with the level witness throughout (the
        // spectral average lingers ~0.3 s after an over: its tail is noise);
        // a station that never stops has no level witness, then the spectral
        // one decides.
        let by_level = self.slots.iter().any(|x| x.active_all && x.all_level);
        let station = |x: &Slot| x.active_all && if by_level { x.all_level } else { x.all_witness };
        noise.clear();
        noise.extend(self.slots.iter().filter(|x| station(x)).map(|x| x.level));
        s.station_median_dbfs = percentile(&mut noise, 0.5);
        s.station_p10_dbfs = percentile(&mut noise, 0.1);
        noise.clear();
        noise.extend(self.slots.iter().filter(|x| station(x) && x.snr.is_finite()).map(|x| x.snr));
        s.snr_active_db = percentile(&mut noise, 0.5);
        s.active_s = (self.slots.iter().filter(|x| x.active_all).count() as f64 * SLOT_S) as f32;
        s.history_s = (n as f64 * SLOT_S) as f32;
        s.floor_dbfs = self.floor.unwrap_or(f32::NAN);
        s.resets = self.resets;
        s.paused = self.paused;
        noise.clear();
        self.scratch = noise;
        self.next = next_busy;
    }
}

/// Auto's squelch target from the tracker's figures (all dBFS): the
/// confirmed-noise median plus a margin of half the distance to the
/// station's median level, 3..6 dB (4 dB while the station is unknown),
/// never above the station's 10th-percentile level minus 3 dB (the voice
/// wins over openings on noise). Whole dB. `None` without a noise figure.
pub fn squelch_target(noise_median: f32, station_median: f32, station_p10: f32) -> Option<(f32, f32)> {
    if !noise_median.is_finite() {
        return None;
    }
    let margin = if station_median.is_finite() { ((station_median - noise_median) / 2.0).clamp(MIN_MARGIN_DB, MAX_MARGIN_DB) } else { UNKNOWN_MARGIN_DB };
    let mut t = noise_median + margin;
    if station_p10.is_finite() {
        t = t.min(station_p10 - VOICE_CLEARANCE_DB);
    }
    Some((t.clamp(-130.0, 0.0).round(), margin))
}

/// Whether the noise the squelch target would use is noise at all (see
/// `occupied_squelch`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Occupancy {
    /// The figure is noise (or there is no reference to say otherwise).
    Free,
    /// A station that never stops: the threshold goes on the reference
    /// plus a margin, under the station.
    Occupied(f32),
    /// A station that never stops, too close to the noise for any threshold
    /// between the two: the squelch is left as it is.
    Untrusted,
}

/// The least margin over the noise reference for a threshold under a
/// station that never stops, dB.
pub const OCCUPIED_MIN_MARGIN_DB: f32 = 1.5;

/// Checks the noise figure of the level history (`noise`) against the
/// independent noise reference: more than `OCCUPIED_DB` over it (half that
/// when the classifier found a station the tracker does not see,
/// `station_seen`), it is a station that never stops. The threshold is then
/// the reference plus `UNKNOWN_MARGIN_DB`, never above `level` (the
/// station's) minus `VOICE_CLEARANCE_DB`; under `OCCUPIED_MIN_MARGIN_DB`
/// over the reference it cannot be trusted. Whole dB (rounded down).
pub fn occupied_squelch(noise: f32, reference: f32, level: f32, station_seen: bool) -> Occupancy {
    if !reference.is_finite() || !noise.is_finite() {
        return Occupancy::Free;
    }
    let limit = if station_seen { OCCUPIED_DB / 2.0 } else { OCCUPIED_DB };
    if noise - reference <= limit {
        return Occupancy::Free;
    }
    let station = if level.is_finite() { level.min(noise) } else { noise };
    let t = (reference + UNKNOWN_MARGIN_DB).min(station - VOICE_CLEARANCE_DB);
    if t < reference + OCCUPIED_MIN_MARGIN_DB {
        Occupancy::Untrusted
    } else {
        Occupancy::Occupied(t.floor())
    }
}

/// Squelch margins (see `squelch_target`).
pub const MIN_MARGIN_DB: f32 = 3.0;
pub const MAX_MARGIN_DB: f32 = 6.0;
pub const UNKNOWN_MARGIN_DB: f32 = 4.0;
/// The threshold stays at least this far under the station's 10th-percentile level.
pub const VOICE_CLEARANCE_DB: f32 = 3.0;

/// A squelch Auto set is open this long with no station in the tracker:
/// the noise rose over the threshold.
pub const OPEN_ON_NOISE_S: f32 = 1.5;

/// Threshold for a squelch found open on noise: the present level (or the
/// noise beside the channel, if higher) plus the margin, under the station
/// if one is known. `None` when the channel holds more than the noise beside
/// it (`OCCUPIED_DB`: something the tracker does not see may be there, and
/// what is audible stays audible) or a figure is missing. Returns the
/// threshold (whole dB) and the noise it stands on.
pub fn open_on_noise_target(level: f32, reference: f32, station_p10: f32) -> Option<(f32, f32)> {
    if !level.is_finite() || !reference.is_finite() || level - reference > OCCUPIED_DB {
        return None;
    }
    let noise = level.max(reference);
    let mut t = (noise + UNKNOWN_MARGIN_DB).ceil();
    if station_p10.is_finite() {
        t = t.min((station_p10 - VOICE_CLEARANCE_DB).floor());
    }
    Some((t, noise))
}

/// The regular target `t` (see `squelch_target`) against what is on the
/// channel now: never under the present noise (the level while no station is
/// on, the noise beside the channel) plus the least margin, or the squelch
/// would open on a noise that rose since the history's median; with no
/// station seen yet, never under the user's own threshold `at_press` either
/// (nothing says it hides a station: the first over lowers it at once).
/// The station's low level minus the clearance still wins.
pub fn guard_target(t: f32, at_press: f32, level: f32, active: bool, reference: f32, station_p10: f32) -> f32 {
    let mut noise_now = if reference.is_finite() { reference } else { f32::MIN };
    if !active && level.is_finite() {
        noise_now = noise_now.max(level);
    }
    let mut t = t.max((noise_now + MIN_MARGIN_DB).ceil());
    if station_p10.is_finite() {
        t = t.min((station_p10 - VOICE_CLEARANCE_DB).floor());
    } else {
        t = t.max(at_press);
    }
    t
}

/// Squelch hysteresis for a threshold `threshold` over a noise median
/// `noise`: the squelch closes at least 1 dB over the noise median (it would
/// otherwise hang open on noise after every over), at most the usual 3 dB
/// under the threshold.
pub fn squelch_hysteresis(threshold: f32, noise: f32) -> f32 {
    if !noise.is_finite() {
        return 3.0;
    }
    (threshold - noise - 1.0).clamp(1.0, 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `secs` of blocks of 16 ms at `level` with spectral S/R `snr`.
    fn feed(t: &mut Tracker, secs: f64, level: f32, snr: f32, out: &mut Vec<Activity>) {
        let dt = 0.016;
        let mut k = 0.0;
        while k < secs {
            // noise per bin -100, channel such that S/R = snr
            let ch = -100.0 + 10.0 * (1.0 + 10f32.powf(snr / 10.0)).log10();
            t.frame(ch, -100.0, dt);
            if t.block(level, dt) {
                out.push(t.snapshot());
            }
            k += dt;
        }
    }

    #[test]
    fn overs_and_noise() {
        let mut t = Tracker::new();
        let mut v = Vec::new();
        // 3 s of noise at -65 (small wobble), then overs at -58 with pauses.
        for i in 0..30 {
            feed(&mut t, 0.1, -65.0 + if i % 2 == 0 { 0.3 } else { -0.3 }, -20.0, &mut v);
        }
        assert!(!t.snapshot().active);
        assert!(t.snapshot().noise_s >= 1.5, "{:?}", t.snapshot());
        for _ in 0..5 {
            feed(&mut t, 2.0, -58.0, 5.0, &mut v);
            assert!(t.snapshot().active, "{:?}", t.snapshot());
            feed(&mut t, 0.6, -65.0, -20.0, &mut v);
        }
        let s = t.snapshot();
        assert!((s.station_median_dbfs + 58.0).abs() < 0.5, "{s:?}");
        assert!((s.noise_median_dbfs + 65.0).abs() < 0.5, "{s:?}");
        assert_eq!(s.onsets, 5);
        // Pauses shorter than 2 x guard add no confirmed noise.
        assert!(s.noise_s < 3.0, "{s:?}");
        // Idle after the end.
        feed(&mut t, 3.0, -65.0, -20.0, &mut v);
        assert!(!t.snapshot().active);
        let (thr, m) = squelch_target(s.noise_median_dbfs, s.station_median_dbfs, s.station_p10_dbfs).unwrap();
        assert!((m - 3.5).abs() < 0.1, "{m}");
        assert!((thr + 61.5).abs() <= 0.5, "{thr}");
    }

    #[test]
    fn detection_delay_and_pause() {
        let mut t = Tracker::new();
        let mut v = Vec::new();
        feed(&mut t, 2.0, -70.0, -20.0, &mut v);
        // A weak station by the level only (spectral S/R 2 dB).
        let dt = 0.016;
        let mut on_at = None;
        let mut k = 0.0;
        while k < 1.0 {
            t.frame(-99.0, -100.0, dt);
            t.block(-63.0, dt);
            k += dt;
            if on_at.is_none() && t.snapshot().active {
                on_at = Some(k);
            }
            t.refresh_live();
        }
        let d = on_at.unwrap();
        assert!(d <= 0.3, "{d}");
        // Paused: nothing changes.
        t.set_paused(true);
        feed(&mut t, 5.0, -10.0, 40.0, &mut v);
        assert!(t.snapshot().paused);
        t.set_paused(false);
        assert!(t.snapshot().active);
    }

    #[test]
    fn never_ending_station_by_spectrum() {
        let mut t = Tracker::new();
        let mut v = Vec::new();
        feed(&mut t, 5.0, -50.0, 15.0, &mut v);
        let s = t.snapshot();
        assert!(s.active, "{s:?}");
        assert!(s.noise_s == 0.0);
    }

    #[test]
    fn reset_with_shift_keeps_floor() {
        let mut t = Tracker::new();
        let mut v = Vec::new();
        feed(&mut t, 5.0, -70.0, -20.0, &mut v);
        t.reset(Some(-1.0));
        // Mid-over right after the reset: the level witness still works.
        feed(&mut t, 2.0, -60.0, 2.0, &mut v);
        assert!(t.snapshot().active, "{:?}", t.snapshot());
        t.reset(None);
        assert_eq!(t.snapshot().history_s, 0.0);
    }

    #[test]
    fn target_rules() {
        // Station 7 dB over the noise: margin 3.5, under p10 - 3.
        assert_eq!(squelch_target(-65.0, -58.0, -58.5), Some((-62.0, 3.5)));
        // Unknown station: 4 dB.
        assert_eq!(squelch_target(-65.0, f32::NAN, f32::NAN), Some((-61.0, 4.0)));
        // Strong station: 6 dB.
        assert_eq!(squelch_target(-65.0, -40.0, -42.0), Some((-59.0, 6.0)));
        // Very weak: the voice wins.
        assert_eq!(squelch_target(-65.0, -60.5, -61.0), Some((-64.0, 3.0)));
        assert_eq!(squelch_target(f32::NAN, -60.0, -61.0), None);
        assert_eq!(squelch_hysteresis(-61.0, -65.0), 3.0);
        assert_eq!(squelch_hysteresis(-63.0, -65.0), 1.0);
    }

    /// Live, 466.67 MHz on 2026-12-06: the user's squelch at -58, noise at
    /// -75.7, no station yet; Auto lowered it to -72, the noise rose by
    /// itself to -72.3 and the squelch stayed open on hiss.
    #[test]
    fn squelch_never_ends_up_open_on_noise() {
        // No station seen: the user's threshold is not lowered on noise alone.
        let (t, _) = squelch_target(-75.7, f32::NAN, f32::NAN).unwrap();
        assert_eq!(t, -72.0);
        assert_eq!(guard_target(t, -58.0, -75.9, false, -75.0, f32::NAN), -58.0);
        // A threshold under the noise (open on hiss at the press) is raised.
        assert_eq!(guard_target(t, -80.0, -75.9, false, -75.0, f32::NAN), -72.0);
        // Station known, the noise rose 4 dB since the history's median: the
        // target follows the present noise, not the old median...
        let (t, _) = squelch_target(-64.8, -54.2, -54.3).unwrap();
        assert_eq!(t, -60.0);
        assert_eq!(guard_target(t, -58.0, -60.8, false, -61.5, -54.3), -58.0);
        // ... but a weak station keeps its clearance (the voice wins).
        assert_eq!(guard_target(-62.0, -58.0, -60.8, false, -61.5, -62.5), -66.0);
        // While a station is on, its level is not the noise.
        assert_eq!(guard_target(-60.0, -58.0, -54.0, true, -65.0, -54.3), -60.0);

        // Found open on noise: threshold over the present level, under the station.
        assert_eq!(open_on_noise_target(-72.3, -72.9, f32::NAN), Some((-68.0, -72.3)));
        assert_eq!(open_on_noise_target(-57.8, -58.5, -52.9), Some((-56.0, -57.8)));
        // The channel holds more than the noise beside it: left open.
        assert_eq!(open_on_noise_target(-70.0, -72.9, f32::NAN), None);
        assert_eq!(open_on_noise_target(-72.0, f32::NAN, f32::NAN), None);
        // The hysteresis then closes it: at least 1 dB over that noise.
        assert_eq!(squelch_hysteresis(-68.0, -72.3), 3.0);
        assert_eq!(squelch_hysteresis(-56.0, -57.8), 1.0);
    }

    #[test]
    fn occupied_channel_rules() {
        // The history's noise on the reference: noise.
        assert_eq!(occupied_squelch(-65.0, -65.5, -60.0, false), Occupancy::Free);
        assert_eq!(occupied_squelch(-65.0, f32::NAN, -60.0, false), Occupancy::Free);
        // 1.5 dB over: noise, unless the classifier found a station.
        assert_eq!(occupied_squelch(-63.5, -65.0, -63.5, false), Occupancy::Free);
        assert_eq!(occupied_squelch(-63.5, -65.0, -63.5, true), Occupancy::Untrusted);
        // A station 7 dB over the reference: reference + 4.
        assert_eq!(occupied_squelch(-58.0, -65.0, -58.0, false), Occupancy::Occupied(-61.0));
        // 5 dB over: under the station by the voice clearance.
        assert_eq!(occupied_squelch(-60.0, -65.0, -60.0, false), Occupancy::Occupied(-63.0));
        // 3 dB over: no room between noise and station.
        assert_eq!(occupied_squelch(-62.0, -65.0, -62.0, false), Occupancy::Untrusted);
    }

    /// The noise rises 6 dB everywhere for 20 s (an interference burst):
    /// not a station. A station of the same level, with the noise beside
    /// the channel unchanged, is one.
    #[test]
    fn noise_rising_everywhere_is_not_a_station() {
        let dt = 0.016;
        let run = |beside_rises: bool| {
            let mut t = Tracker::new();
            let mut k = 0.0;
            while k < 60.0 {
                let up = (30.0..50.0).contains(&k);
                let level = if up { -59.0 } else { -65.0 };
                let beside = if up && beside_rises { -59.8 } else { -65.8 };
                // Spectral S/R under its witness in both cases.
                t.frame(-99.0, -100.0, dt);
                t.noise_reference(beside, dt);
                t.block(level, dt);
                k += dt;
            }
            t.snapshot()
        };
        let s = run(true);
        assert_eq!(s.onsets, 0, "{s:?}");
        assert!(!s.station_median_dbfs.is_finite(), "{s:?}");
        let s = run(false);
        assert_eq!(s.onsets, 1, "{s:?}");
        assert!((s.station_median_dbfs + 59.0).abs() < 0.2, "{s:?}");
    }

    #[test]
    fn a_station_that_never_stops_is_active() {
        let mut t = Tracker::new();
        let mut v = Vec::new();
        // The level 6 dB over the noise reference from the start, the
        // spectral S/R under its witness: only the reference sees it.
        let dt = 0.016;
        let mut k = 0.0;
        while k < 20.0 {
            t.frame(-99.0, -100.0, dt);
            t.noise_reference(-66.0, dt);
            if t.block(-60.0, dt) {
                v.push(t.snapshot());
            }
            k += dt;
        }
        let s = t.snapshot();
        assert!(s.active, "{s:?}");
        assert_eq!(s.onsets, 1);
        assert!((s.noise_ref_dbfs + 66.0).abs() < 0.01);
        assert!(s.noise_s < 0.1, "{s:?}");
        assert!((s.station_p10_dbfs + 60.0).abs() < 0.1, "{s:?}");
    }
}
