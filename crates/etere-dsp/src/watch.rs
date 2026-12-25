//! Channel watch ("Sorveglianza"): watches a list of channels inside the
//! received band on the display spectrum and decides when to move the
//! listening VFO to one that starts transmitting.
//!
//! Pure logic, no I/O. Fed with every spectrum frame (dB per bin, lowest
//! frequency first, bin `n/2` at the centre) and the stream time of the frame.
//!
//! * Level of a channel: mean power over +-max(bw/2, 3 kHz) over the local
//!   noise, the median of a ring from 2.5x to 8x that half-width on both
//!   sides (at least +-40 kHz wide), corrected from median to mean. A
//!   broadband rise of the noise floor moves both and opens nothing.
//! * ACTIVE after `open_db` on `OPEN_FRAMES` consecutive frames; QUIET after
//!   the level stays below `open_db - CLOSE_HYST_DB` for `CLOSE_S`.
//! * Edge-triggered: only a channel QUIET for at least `ARM_QUIET_S` that
//!   becomes ACTIVE can trigger a jump; one active for more than `STEADY_S`
//!   is a steady carrier, released until it goes quiet again.
//! * WAITING -> trigger -> LISTENING(ch). While ch is ACTIVE nothing takes
//!   over (triggers are dropped); after it goes QUIET, `hold_s` of hold: it
//!   may come back, triggers are kept pending; when the hold expires the
//!   strongest pending channel still active is taken, as soon as it is over
//!   `open_db` on `OPEN_FRAMES` consecutive frames (a transmission fading
//!   out, still ACTIVE by the hysteresis, is not taken on its tail: seen on
//!   the airband recording, a jump 6 dB over the noise one second before
//!   the end).
//!
//! No allocation per frame once the plan (bin ranges) is built; the plan is
//! rebuilt only when the centre, the rate or the FFT size changes.
//!
//! Cost (100 channels must stay well under 50 us per frame): the noise ring
//! is sampled with a stride so that at most `RING_MAX_BINS` bins enter the
//! median (adjacent Blackman-Harris bins are correlated, so little is lost),
//! the median is a selection on integer keys (of the medians of three, see
//! `ring_noise`), and the channel power uses a
//! polynomial 10^(x/10) (relative error < 1e-4). Every bin
//! of the channel itself is kept: a carrier is only a few bins wide.

/// Minimum half-width of the measured channel, Hz.
pub const MIN_HALF_HZ: f64 = 3_000.0;
/// Noise ring, in multiples of the half-width, and its minimum outer edge.
pub const RING_INNER: f64 = 2.5;
pub const RING_OUTER: f64 = 8.0;
pub const RING_MIN_OUTER_HZ: f64 = 40_000.0;
/// Consecutive frames over the threshold to become ACTIVE.
pub const OPEN_FRAMES: u32 = 2;
/// Closing threshold below `open_db`, dB, and the time below it, s.
pub const CLOSE_HYST_DB: f32 = 3.0;
pub const CLOSE_S: f64 = 0.3;
/// Quiet time before an activation can trigger a jump, s.
pub const ARM_QUIET_S: f64 = 1.0;
/// Continuous activity after which a channel is a steady carrier, s.
pub const STEADY_S: f64 = 120.0;
/// Usable part of the band (fraction of the rate either side of the
/// centre) and the guard around the DC spike, Hz.
pub const USABLE_FRACTION: f64 = 0.4;
pub const DC_GUARD_HZ: f64 = 30_000.0;
/// Threshold and hold ranges (settings).
pub const OPEN_DB_RANGE: (f32, f32) = (4.0, 20.0);
pub const HOLD_S_RANGE: (f64, f64) = (0.0, 10.0);
/// Median of single-periodogram noise bins (exponential) to their mean:
/// 10 log10(1 / ln 2).
const MEDIAN_TO_MEAN_DB: f32 = 1.592;
/// Minimum ring bins for a usable noise reference.
const MIN_RING_BINS: usize = 8;
/// At most this many ring bins enter the median (see the header).
pub const RING_MAX_BINS: usize = 48;
/// From this many ring samples on, the median of medians of three.
const MED3_FROM: usize = 24;
const _: () = assert!(MED3_FROM > MIN_RING_BINS);

/// True if `freq_hz` can be watched with the band received at `centre_hz`,
/// `rate` samples/s.
pub fn in_band(freq_hz: f64, centre_hz: f64, rate: f64) -> bool {
    let off = (freq_hz - centre_hz).abs();
    off <= USABLE_FRACTION * rate && off >= DC_GUARD_HZ
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// Opening threshold over the local noise, dB.
    pub open_db: f32,
    /// Hold after the listened channel goes quiet, s.
    pub hold_s: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config { open_db: 8.0, hold_s: 3.0 }
    }
}

impl Config {
    pub fn clamped(self) -> Config {
        Config {
            open_db: if self.open_db.is_finite() { self.open_db.clamp(OPEN_DB_RANGE.0, OPEN_DB_RANGE.1) } else { 8.0 },
            hold_s: if self.hold_s.is_finite() { self.hold_s.clamp(HOLD_S_RANGE.0, HOLD_S_RANGE.1) } else { 3.0 },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    pub freq_hz: f64,
    pub bandwidth_hz: f64,
}

/// Per-channel counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counters {
    /// Transmissions detected (ACTIVE edges).
    pub opens: u32,
    /// Transmissions heard (jumps, and returns of the listened channel).
    pub heard: u32,
    /// Stream time of the last one heard, s.
    pub last_heard_t: Option<f64>,
    /// Seconds listened while the channel was active.
    pub heard_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// The channel became ACTIVE (level of that frame, dB over the noise).
    Open { ch: usize, level_db: f32 },
    /// The channel became QUIET after being active for `after_s`.
    Close { ch: usize, after_s: f64 },
    /// Listening moves to the channel.
    Jump { ch: usize, level_db: f32 },
    /// Back to waiting (hold expired, steady carrier released).
    Waiting,
    /// Active for more than `STEADY_S`: treated as a steady carrier.
    Released { ch: usize },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    Waiting,
    /// Listening to `ch` since `since`; `quiet_at`: hold started then.
    Listening { ch: usize, since: f64, quiet_at: Option<f64> },
}

#[derive(Clone, Copy, Debug, Default)]
struct Bins {
    ch: (usize, usize),
    lo: (usize, usize),
    hi: (usize, usize),
    /// Step between the ring bins taken into the median.
    stride: usize,
    valid: bool,
}

#[derive(Clone, Copy, Debug)]
struct ChanState {
    active: bool,
    above: u32,
    below_since: Option<f64>,
    quiet_since: f64,
    active_since: f64,
    /// Triggered during the hold of another channel.
    pending: bool,
    /// This activation may trigger (quiet long enough before it).
    eligible: bool,
    /// Released as a steady carrier: must go quiet before triggering.
    steady: bool,
    skipped: bool,
    level: f32,
    /// Triggered on the current frame.
    trig: bool,
}

impl Default for ChanState {
    fn default() -> Self {
        ChanState {
            active: false,
            above: 0,
            below_since: None,
            quiet_since: 0.0,
            active_since: 0.0,
            pending: false,
            eligible: false,
            steady: false,
            skipped: false,
            level: f32::NAN,
            trig: false,
        }
    }
}

pub struct Watch {
    cfg: Config,
    channels: Vec<Channel>,
    st: Vec<ChanState>,
    bins: Vec<Bins>,
    plan_key: Option<(f64, f64, usize)>,
    state: State,
    counters: Vec<Counters>,
    events: Vec<Event>,
    started: bool,
    last_t: f64,
}

impl Watch {
    pub fn new(channels: Vec<Channel>, cfg: Config) -> Watch {
        let n = channels.len();
        Watch {
            cfg: cfg.clamped(),
            channels,
            st: vec![ChanState::default(); n],
            bins: vec![Bins::default(); n],
            plan_key: None,
            state: State::Waiting,
            counters: vec![Counters::default(); n],
            events: Vec::with_capacity(4 * n + 8),
            started: false,
            last_t: 0.0,
        }
    }

    pub fn set_config(&mut self, cfg: Config) {
        self.cfg = cfg.clamped();
    }

    pub fn config(&self) -> Config {
        self.cfg
    }

    pub fn channels(&self) -> &[Channel] {
        &self.channels
    }

    pub fn state(&self) -> State {
        self.state
    }

    /// Events of the latest frame.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    pub fn counters(&self) -> &[Counters] {
        &self.counters
    }

    pub fn is_skipped(&self, ch: usize) -> bool {
        self.st.get(ch).is_some_and(|s| s.skipped)
    }

    pub fn is_active(&self, ch: usize) -> bool {
        self.st.get(ch).is_some_and(|s| s.active)
    }

    /// Latest level of the channel, dB over the noise (NaN when not measured).
    pub fn level(&self, ch: usize) -> f32 {
        self.st.get(ch).map_or(f32::NAN, |s| s.level)
    }

    /// Whether the channel can be measured with the current plan.
    pub fn measurable(&self, ch: usize) -> bool {
        self.bins.get(ch).is_some_and(|b| b.valid) && self.plan_key.is_some()
    }

    /// "Salta": the listened channel is excluded until the watch is switched
    /// off; back to waiting. Returns the channel skipped.
    pub fn skip(&mut self) -> Option<usize> {
        if let State::Listening { ch, .. } = self.state {
            self.st[ch].skipped = true;
            self.st[ch].pending = false;
            self.state = State::Waiting;
            Some(ch)
        } else {
            None
        }
    }

    /// "Ignora" (persistent, per favourite) or its undoing: an excluded
    /// channel is not measured and never jumped to; leaving the listened
    /// channel goes back to waiting. A channel included again starts from
    /// scratch, as if it had just gone quiet (it must stay quiet
    /// `ARM_QUIET_S` before it can trigger).
    pub fn set_skipped(&mut self, ch: usize, skipped: bool) {
        let Some(s) = self.st.get_mut(ch) else { return };
        if s.skipped == skipped {
            return;
        }
        if skipped {
            s.skipped = true;
            s.pending = false;
            if matches!(self.state, State::Listening { ch: k, .. } if k == ch) {
                self.state = State::Waiting;
            }
        } else {
            *s = ChanState { quiet_since: self.last_t, ..ChanState::default() };
        }
    }

    fn plan(&mut self, centre: f64, rate: f64, n: usize) {
        self.plan_key = Some((centre, rate, n));
        let hz_per_bin = rate / n as f64;
        let half_n = (n / 2) as f64;
        let idx = |f: f64| (f - centre) / hz_per_bin + half_n;
        let clip = |a: f64, b: f64| -> (usize, usize) {
            let lo = a.ceil().max(1.0);
            let hi = b.floor().min(n as f64 - 1.0);
            if hi < lo {
                (0, 0)
            } else {
                (lo as usize, hi as usize + 1)
            }
        };
        for (c, b) in self.channels.iter().zip(self.bins.iter_mut()) {
            let half = (c.bandwidth_hz / 2.0).max(MIN_HALF_HZ);
            let inner = RING_INNER * half;
            let outer = (RING_OUTER * half).max(RING_MIN_OUTER_HZ);
            let mid = idx(c.freq_hz);
            let w = half / hz_per_bin;
            let mut ch = clip(mid - w, mid + w);
            if ch.1 == ch.0 {
                // Narrower than a bin: the nearest one.
                let k = mid.round().clamp(1.0, n as f64 - 1.0) as usize;
                ch = (k, k + 1);
            }
            let lo = clip(idx(c.freq_hz - outer), idx(c.freq_hz - inner));
            let hi = clip(idx(c.freq_hz + inner), idx(c.freq_hz + outer));
            let ring = (lo.1 - lo.0) + (hi.1 - hi.0);
            let stride = ring.div_ceil(RING_MAX_BINS).max(1);
            *b = Bins { ch, lo, hi, stride, valid: in_band(c.freq_hz, centre, rate) && ring >= MIN_RING_BINS };
        }
    }

    /// Noise reference of the ring: its median corrected to a mean, dB.
    /// With many samples the median is taken of the medians of three
    /// (an estimator of the same median: P(med3 <= m) = 3p^2 - 2p^3 is 1/2
    /// at p = 1/2), a third of the selection work.
    fn ring_noise(spec: &[f32], b: &Bins) -> f32 {
        let mut buf = [0i32; RING_MAX_BINS + 2];
        let mut k = 0;
        for (a, e) in [b.lo, b.hi] {
            let mut j = a;
            while j < e && k < buf.len() {
                buf[k] = order_key(spec[j]);
                k += 1;
                j += b.stride;
            }
        }
        let med = if k >= MED3_FROM {
            let m = k / 3;
            for t in 0..m {
                let (x, y, z) = (buf[3 * t], buf[3 * t + 1], buf[3 * t + 2]);
                buf[t] = x.min(y).max(x.max(y).min(z));
            }
            rank_median::<{ RING_MAX_BINS.div_ceil(3) + 1 }>(&buf[..m])
        } else {
            rank_median::<MED3_FROM>(&buf[..k])
        };
        from_order_key(med) + MEDIAN_TO_MEAN_DB
    }

    /// Mean power of the channel bins over `noise`, dB.
    fn channel_level(spec: &[f32], b: &Bins, noise: f32) -> f32 {
        // 10^((x - noise) / 10) = 2^((x - noise) * log2(10) / 10).
        const K: f32 = std::f32::consts::LOG2_10 / 10.0;
        let off = noise * K;
        let ch = &spec[b.ch.0..b.ch.1];
        // Eight partial sums: the loop vectorizes.
        let mut acc = [0f32; 8];
        let (chunks, rest) = ch.as_chunks::<8>();
        for c in chunks {
            for (a, &x) in acc.iter_mut().zip(c) {
                *a += exp2_fast(x * K - off);
            }
        }
        let mut sum: f32 = rest.iter().map(|&x| exp2_fast(x * K - off)).sum();
        sum += acc.iter().sum::<f32>();
        10.0 * (sum / ch.len() as f32).log10()
    }

    /// Processes one spectrum frame at stream time `t` (s). Returns the
    /// events of this frame (valid until the next call).
    pub fn frame(&mut self, spec: &[f32], centre_hz: f64, rate: f64, t: f64) -> &[Event] {
        self.events.clear();
        let n = spec.len();
        if n < 16 {
            return &self.events;
        }
        if self.plan_key != Some((centre_hz, rate, n)) {
            self.plan(centre_hz, rate, n);
        }
        if !self.started {
            self.started = true;
            self.last_t = t;
            for s in &mut self.st {
                s.quiet_since = t;
            }
        }
        let dt = (t - self.last_t).clamp(0.0, 1.0);
        self.last_t = t;
        let open = self.cfg.open_db;
        let close = open - CLOSE_HYST_DB;
        for i in 0..self.channels.len() {
            let s = &mut self.st[i];
            s.trig = false;
            let b = &self.bins[i];
            if !b.valid || s.skipped {
                s.level = f32::NAN;
                continue;
            }
            let noise = Self::ring_noise(spec, b);
            let level = Self::channel_level(spec, b, noise);
            s.level = level;
            if level >= open {
                s.above += 1;
            } else {
                s.above = 0;
            }
            if !s.active {
                if s.above >= OPEN_FRAMES {
                    s.active = true;
                    s.active_since = t;
                    s.below_since = None;
                    s.eligible = !s.steady && t - s.quiet_since >= ARM_QUIET_S;
                    s.trig = s.eligible;
                    self.counters[i].opens += 1;
                    self.events.push(Event::Open { ch: i, level_db: level });
                }
            } else {
                if level < close {
                    let since = *s.below_since.get_or_insert(t);
                    if t - since >= CLOSE_S {
                        s.active = false;
                        s.above = 0;
                        s.below_since = None;
                        s.quiet_since = t;
                        s.pending = false;
                        s.eligible = false;
                        s.steady = false;
                        self.events.push(Event::Close { ch: i, after_s: t - s.active_since });
                        continue;
                    }
                } else {
                    s.below_since = None;
                }
                if !s.steady && t - s.active_since > STEADY_S {
                    s.steady = true;
                    s.eligible = false;
                    s.pending = false;
                    self.events.push(Event::Released { ch: i });
                }
            }
        }
        // State machine.
        if let State::Listening { ch, since, quiet_at } = self.state {
            let c = self.st[ch];
            let back = self.events.iter().any(|e| matches!(*e, Event::Open { ch: k, .. } if k == ch));
            if c.active && !c.steady {
                if back {
                    self.counters[ch].heard += 1;
                    self.counters[ch].last_heard_t = Some(t);
                }
                self.counters[ch].heard_s += dt;
                // Nothing takes over an active channel: its triggers are lost.
                for (k, s) in self.st.iter_mut().enumerate() {
                    if k != ch && s.trig {
                        s.eligible = false;
                        s.trig = false;
                    }
                }
                self.state = State::Listening { ch, since, quiet_at: None };
            } else {
                for (k, s) in self.st.iter_mut().enumerate() {
                    if k != ch && s.trig {
                        s.pending = true;
                        s.trig = false;
                    }
                }
                let q = quiet_at.unwrap_or(t);
                if c.steady || t - q >= self.cfg.hold_s {
                    self.state = State::Waiting;
                    self.events.push(Event::Waiting);
                } else {
                    self.state = State::Listening { ch, since, quiet_at: Some(q) };
                }
            }
        }
        if self.state == State::Waiting {
            let mut best: Option<(usize, f32)> = None;
            for (k, s) in self.st.iter().enumerate() {
                if (s.trig || s.pending) && s.active && s.above >= OPEN_FRAMES && !s.steady && !s.skipped && best.is_none_or(|(_, l)| s.level > l) {
                    best = Some((k, s.level));
                }
            }
            if let Some((k, level)) = best {
                for s in &mut self.st {
                    s.trig = false;
                }
                self.st[k].pending = false;
                self.state = State::Listening { ch: k, since: t, quiet_at: None };
                let c = &mut self.counters[k];
                c.heard += 1;
                c.last_heard_t = Some(t);
                self.events.push(Event::Jump { ch: k, level_db: level });
            }
        }
        &self.events
    }
}

/// Median (the element of rank `len / 2`) of at most `N` values, by
/// counting ranks: no branches on the data (a selection mispredicts on
/// every other comparison), the inner loop vectorizes.
#[inline]
fn rank_median<const N: usize>(v: &[i32]) -> i32 {
    debug_assert!(!v.is_empty() && v.len() <= N);
    let mut a = [i32::MAX; N];
    a[..v.len()].copy_from_slice(v);
    let mid = (v.len() / 2) as u32;
    for &x in v {
        let mut less = 0u32;
        let mut not_more = 0u32;
        for &y in &a {
            less += (y < x) as u32;
            not_more += (y <= x) as u32;
        }
        if less <= mid && mid < not_more {
            return x;
        }
    }
    v[0]
}

/// Integer key with the order of the f32 values (finite or not).
#[inline]
fn order_key(x: f32) -> i32 {
    let b = x.to_bits() as i32;
    b ^ (((b >> 31) as u32) >> 1) as i32
}

#[inline]
fn from_order_key(k: i32) -> f32 {
    f32::from_bits((k ^ (((k >> 31) as u32) >> 1) as i32) as u32)
}

/// 2^y, relative error under 1e-4 (degree-4 polynomial on the fraction);
/// clamped to the normal f32 range, NaN gives 2^-126.
#[inline]
fn exp2_fast(y: f32) -> f32 {
    // max/min (not clamp): NaN becomes -126. Rounding by adding 1.5 * 2^23
    // (no libm floor, no saturating cast), so the loop over the channel
    // bins vectorizes; the fraction is then in [-0.5, 0.5].
    const MAGIC: f32 = 12_582_912.0;
    #[allow(clippy::manual_clamp)]
    let y = y.max(-126.0).min(126.0);
    let r = y + MAGIC;
    let i = r.to_bits() as i32 - MAGIC.to_bits() as i32;
    let f = y - (r - MAGIC);
    let p = 1.0 + f * (std::f32::consts::LN_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * 0.009_618_1)));
    f32::from_bits(((i + 127) as u32) << 23) * p
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 4096;
    const RATE: f64 = 2_048_000.0; // 500 Hz per bin
    const CENTRE: f64 = 100e6;
    const FPS: f64 = 30.0;
    const FLOOR_DB: f32 = -90.0;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
    }

    /// A single-periodogram frame: exponential noise at `floor_db` (+ rise)
    /// plus signals (frequency, width, dB over the floor density).
    fn frame(rng: &mut Rng, rise_db: f32, sigs: &[(f64, f64, f32)]) -> Vec<f32> {
        let p0 = 10f64.powf((FLOOR_DB + rise_db) as f64 / 10.0);
        let mut v: Vec<f64> = (0..N).map(|_| -rng.unit().ln() * p0).collect();
        let hz = RATE / N as f64;
        for &(f, w, db) in sigs {
            let mid = (f - CENTRE) / hz + (N / 2) as f64;
            let half = (w / 2.0 / hz).max(0.5);
            let ps = 10f64.powf((FLOOR_DB + db) as f64 / 10.0);
            for (i, x) in v.iter_mut().enumerate() {
                if (i as f64 - mid).abs() <= half {
                    *x += ps;
                }
            }
        }
        v.iter().map(|&p| (10.0 * p.log10()) as f32).collect()
    }

    const A: f64 = CENTRE + 200_000.0;
    const B: f64 = CENTRE + 400_000.0;
    const C: f64 = CENTRE - 300_000.0;

    fn chans() -> Vec<Channel> {
        [A, B, C].iter().map(|&f| Channel { freq_hz: f, bandwidth_hz: 12_500.0 }).collect()
    }

    /// Runs `secs` of frames; `sched(t)` gives the signals on at time t.
    /// Returns (time, event) pairs.
    /// Time -> (noise offset dB, [(start, end, level dB)]) of the test signals.
    type Schedule = dyn Fn(f64) -> (f32, Vec<(f64, f64, f32)>);

    fn run(w: &mut Watch, t0: f64, secs: f64, sched: &Schedule) -> Vec<(f64, Event)> {
        let mut rng = Rng(0x1234_5678_9abc_def1 ^ (t0 * 1000.0) as u64);
        let mut out = Vec::new();
        let frames = (secs * FPS).round() as usize;
        for k in 0..frames {
            let t = t0 + k as f64 / FPS;
            let (rise, sigs) = sched(t);
            let f = frame(&mut rng, rise, &sigs);
            for e in w.frame(&f, CENTRE, RATE, t) {
                out.push((t, *e));
            }
        }
        out
    }

    fn jumps(ev: &[(f64, Event)]) -> Vec<(f64, usize)> {
        ev.iter().filter_map(|(t, e)| if let Event::Jump { ch, .. } = e { Some((*t, *ch)) } else { None }).collect()
    }

    fn sig(f: f64, db: f32) -> (f64, f64, f32) {
        (f, 10_000.0, db)
    }

    #[test]
    fn level_is_measured_against_the_ring() {
        let mut rng = Rng(7);
        let mut w = Watch::new(chans(), Config::default());
        // Empty channels read about 0 dB.
        let mut sum = [0.0f32; 3];
        for k in 0..60 {
            let f = frame(&mut rng, 0.0, &[]);
            w.frame(&f, CENTRE, RATE, k as f64 / FPS);
            for (c, s) in sum.iter_mut().enumerate() {
                *s += w.level(c);
            }
        }
        for s in sum {
            assert!((s / 60.0).abs() < 0.6, "empty level {}", s / 60.0);
        }
        // Mean level of channel A over 20 frames with the given signals.
        let mut avg = |rise: f32, sigs: &[(f64, f64, f32)], t0: f64| {
            let mut s = 0.0;
            for k in 0..20 {
                let f = frame(&mut rng, rise, sigs);
                w.frame(&f, CENTRE, RATE, t0 + k as f64 / FPS);
                s += w.level(0);
            }
            s / 20.0
        };
        // A signal 20 dB over the density across the whole channel width
        // (12.5 kHz measured, 10 kHz occupied): ~19 dB.
        let l = avg(0.0, &[sig(A, 20.0)], 2.0);
        assert!((l - 19.0).abs() < 1.0, "{l}");
        // A strong narrow neighbour in a small part of the ring (~1/6 of its
        // bins) moves the median little (~1 dB expected).
        let l2 = avg(0.0, &[sig(A, 20.0), (A + 30_000.0, 5_000.0, 40.0)], 3.0);
        assert!((l2 - l).abs() < 1.6, "{l} {l2}");
        // The noise reference is the ring: with the floor 6 dB higher and the
        // signal 6 dB stronger the level is the same.
        let l3 = avg(6.0, &[sig(A, 26.0)], 4.0);
        assert!((l3 - l).abs() < 0.5, "{l} {l3}");
    }

    #[test]
    fn noise_rise_opens_nothing() {
        let mut w = Watch::new(chans(), Config::default());
        let ev = run(&mut w, 0.0, 60.0, &|t| (if (10.0..22.0).contains(&t) || (40.0..55.0).contains(&t) { 6.0 } else { 0.0 }, vec![]));
        assert!(ev.is_empty(), "{ev:?}");
    }

    #[test]
    fn edge_trigger_and_close() {
        let mut w = Watch::new(chans(), Config::default());
        let ev = run(&mut w, 0.0, 10.0, &|t| (0.0, if (2.0..5.0).contains(&t) { vec![sig(A, 15.0)] } else { vec![] }));
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        assert_eq!(j[0].1, 0);
        assert!(j[0].0 >= 2.0 && j[0].0 < 2.1, "{j:?}");
        let close = ev.iter().find(|(_, e)| matches!(e, Event::Close { ch: 0, .. })).unwrap();
        assert!(close.0 > 5.25 && close.0 < 5.4, "{close:?}");
        let wait = ev.iter().find(|(_, e)| matches!(e, Event::Waiting)).unwrap();
        assert!((wait.0 - close.0 - 3.0).abs() < 0.05, "{wait:?}");
        assert_eq!(w.counters()[0].heard, 1);
        assert!((w.counters()[0].heard_s - 3.3).abs() < 0.1, "{:?}", w.counters()[0]);
    }

    #[test]
    fn steady_carrier_at_start_never_triggers_until_quiet() {
        let mut w = Watch::new(chans(), Config::default());
        let ev = run(&mut w, 0.0, 20.0, &|t| (0.0, if t < 10.0 || t >= 12.0 { vec![sig(C, 20.0)] } else { vec![] }));
        let j = jumps(&ev);
        // On at start: no jump; quiet 2 s, then back: a jump.
        assert_eq!(j.len(), 1, "{ev:?}");
        assert!(j[0].0 >= 12.0 && j[0].0 < 12.1 && j[0].1 == 2, "{j:?}");
    }

    #[test]
    fn short_gap_does_not_rearm() {
        let mut w = Watch::new(chans(), Config { open_db: 8.0, hold_s: 0.0 });
        // Heard at 2 s; quiet 0.5 s (< 1 s) then back while waiting: no jump.
        let ev = run(&mut w, 0.0, 8.0, &|t| (0.0, if (2.0..3.0).contains(&t) || (3.8..6.0).contains(&t) { vec![sig(A, 15.0)] } else { vec![] }));
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
    }

    #[test]
    fn steady_after_120s_is_released() {
        let mut w = Watch::new(chans(), Config::default());
        let ev = run(&mut w, 0.0, 140.0, &|t| (0.0, if t >= 2.0 { vec![sig(A, 15.0)] } else { vec![] }));
        let j = jumps(&ev);
        assert_eq!(j.len(), 1);
        let rel = ev.iter().find(|(_, e)| matches!(e, Event::Released { ch: 0 })).unwrap();
        assert!(rel.0 > 122.0 && rel.0 < 122.1, "{rel:?}");
        assert!(ev.iter().any(|(t, e)| matches!(e, Event::Waiting) && *t == rel.0));
        assert_eq!(w.state(), State::Waiting);
        // Still on: no new jump. Quiet 2 s and back: it triggers again.
        let ev = run(&mut w, 140.0, 10.0, &|t| (0.0, if (142.0..144.0).contains(&t) { vec![] } else { vec![sig(A, 15.0)] }));
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        assert!(j[0].0 >= 144.0 && j[0].0 < 144.1);
    }

    #[test]
    fn hold_keeps_listening_when_it_comes_back() {
        let mut w = Watch::new(chans(), Config::default());
        let ev = run(&mut w, 0.0, 15.0, &|t| (0.0, if (2.0..4.0).contains(&t) || (5.5..7.0).contains(&t) { vec![sig(A, 15.0)] } else { vec![] }));
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        let waits: Vec<f64> = ev.iter().filter(|(_, e)| matches!(e, Event::Waiting)).map(|(t, _)| *t).collect();
        assert_eq!(waits.len(), 1, "{ev:?}");
        assert!(waits[0] > 10.2 && waits[0] < 10.4, "{waits:?}");
        assert_eq!(w.counters()[0].heard, 2);
    }

    #[test]
    fn no_takeover_while_active() {
        let mut w = Watch::new(chans(), Config::default());
        // A 2-8 s; B 4-12 s (starts while A is on, still on after A's hold).
        let ev = run(&mut w, 0.0, 15.0, &|t| {
            let mut v = vec![];
            if (2.0..8.0).contains(&t) {
                v.push(sig(A, 12.0));
            }
            if (4.0..12.0).contains(&t) {
                v.push(sig(B, 25.0));
            }
            (0.0, v)
        });
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        assert_eq!(j[0].1, 0);
    }

    #[test]
    fn takeover_after_hold() {
        let mut w = Watch::new(chans(), Config::default());
        // A 2-5 s (quiet at ~5.3, hold to ~8.3); B from 6 s (during the hold).
        let ev = run(&mut w, 0.0, 12.0, &|t| {
            let mut v = vec![];
            if (2.0..5.0).contains(&t) {
                v.push(sig(A, 15.0));
            }
            if t >= 6.0 {
                v.push(sig(B, 15.0));
            }
            (0.0, v)
        });
        let j = jumps(&ev);
        assert_eq!(j.len(), 2, "{ev:?}");
        assert_eq!(j[1].1, 1);
        assert!(j[1].0 > 8.2 && j[1].0 < 8.45, "{j:?}");
        let wait = ev.iter().find(|(_, e)| matches!(e, Event::Waiting)).unwrap();
        assert_eq!(wait.0, j[1].0);
    }

    /// A channel that started during the hold and is fading out when the
    /// hold expires (still ACTIVE, under the opening threshold) is not
    /// taken; it is taken once it is over the threshold again.
    #[test]
    fn no_takeover_of_a_fading_tail() {
        let mut w = Watch::new(chans(), Config::default());
        // A 2-5 s (quiet at ~5.3, hold to ~8.3); B from 6 s, strong until
        // 7.5 s, then 6 dB (between closing and opening) until 10 s, then
        // strong again.
        let ev = run(&mut w, 0.0, 12.0, &|t| {
            let mut v = vec![];
            if (2.0..5.0).contains(&t) {
                v.push(sig(A, 15.0));
            }
            if t >= 6.0 {
                v.push(sig(B, if (7.5..10.0).contains(&t) { 6.0 } else { 15.0 }));
            }
            (0.0, v)
        });
        assert!(!ev.iter().any(|(_, e)| matches!(e, Event::Close { ch: 1, .. })), "{ev:?}");
        let j = jumps(&ev);
        assert_eq!(j.len(), 2, "{ev:?}");
        assert_eq!(j[1].1, 1);
        assert!(j[1].0 >= 10.0 && j[1].0 < 10.1, "{j:?}");
    }

    #[test]
    fn strongest_wins() {
        let mut w = Watch::new(chans(), Config::default());
        let ev = run(&mut w, 0.0, 4.0, &|t| (0.0, if t >= 2.0 { vec![sig(A, 12.0), sig(B, 22.0), sig(C, 16.0)] } else { vec![] }));
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        assert_eq!(j[0].1, 1);
    }

    #[test]
    fn skip_excludes_the_channel() {
        let mut w = Watch::new(chans(), Config::default());
        run(&mut w, 0.0, 3.0, &|t| (0.0, if t >= 2.0 { vec![sig(A, 15.0)] } else { vec![] }));
        assert!(matches!(w.state(), State::Listening { ch: 0, .. }));
        assert_eq!(w.skip(), Some(0));
        assert_eq!(w.state(), State::Waiting);
        assert!(w.is_skipped(0));
        // A again later: ignored; B: heard.
        let ev = run(&mut w, 3.0, 12.0, &|t| {
            let mut v = vec![];
            if (3.0..4.0).contains(&t) || (8.0..10.0).contains(&t) {
                v.push(sig(A, 15.0));
            }
            if (11.0..13.0).contains(&t) {
                v.push(sig(B, 15.0));
            }
            (0.0, v)
        });
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        assert_eq!(j[0].1, 1);
    }

    #[test]
    fn set_skipped_excludes_and_includes_again() {
        let mut w = Watch::new(chans(), Config::default());
        // Excluded from the start: A transmits, no jump; B still jumps.
        w.set_skipped(0, true);
        let ev = run(&mut w, 0.0, 6.0, &|t| {
            let mut v = vec![];
            if (2.0..3.0).contains(&t) {
                v.push(sig(A, 15.0));
            }
            if (4.5..5.5).contains(&t) {
                v.push(sig(B, 15.0));
            }
            (0.0, v)
        });
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        assert_eq!(j[0].1, 1);
        // Excluding the listened channel leaves it at once.
        let mut w2 = Watch::new(chans(), Config::default());
        run(&mut w2, 0.0, 3.0, &|t| (0.0, if t >= 2.0 { vec![sig(A, 15.0)] } else { vec![] }));
        assert!(matches!(w2.state(), State::Listening { ch: 0, .. }));
        w2.set_skipped(0, true);
        assert_eq!(w2.state(), State::Waiting);
        // Included again: A, quiet, then transmitting, jumps again.
        w.set_skipped(0, false);
        assert!(!w.is_skipped(0));
        let ev = run(&mut w, 6.0, 12.0, &|t| (0.0, if (9.0..10.0).contains(&t) { vec![sig(A, 15.0)] } else { vec![] }));
        let j = jumps(&ev);
        assert_eq!(j.len(), 1, "{ev:?}");
        assert_eq!(j[0].1, 0);
    }

    #[test]
    fn out_of_band_channels_are_not_measured() {
        let ch = vec![
            Channel { freq_hz: CENTRE + 10_000.0, bandwidth_hz: 12_500.0 },
            Channel { freq_hz: CENTRE + 0.45 * RATE, bandwidth_hz: 12_500.0 },
            Channel { freq_hz: A, bandwidth_hz: 12_500.0 },
        ];
        let mut w = Watch::new(ch, Config::default());
        let mut rng = Rng(3);
        let f = frame(&mut rng, 0.0, &[]);
        w.frame(&f, CENTRE, RATE, 0.0);
        assert!(!w.measurable(0) && !w.measurable(1) && w.measurable(2));
        assert!(w.level(0).is_nan());
    }

    #[test]
    fn rank_median_is_the_median() {
        let mut rng = Rng(11);
        for len in 1..=16usize {
            for _ in 0..200 {
                // Few distinct values: ties too.
                let v: Vec<i32> = (0..len).map(|_| (rng.unit() * 6.0) as i32 - 3).collect();
                let mut s = v.clone();
                s.sort_unstable();
                assert_eq!(rank_median::<16>(&v), s[len / 2], "{v:?}");
            }
        }
    }

    #[test]
    fn fast_helpers() {
        for &x in &[-1e30f32, -90.5, -3.0, -0.0, 0.0, 1e-3, 7.25, 120.0, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(exp2_fast(x).is_finite());
            assert_eq!(from_order_key(order_key(x)).to_bits(), x.to_bits());
        }
        let v = [-90.5f32, -3.0, 0.0, 7.25, -120.0];
        for a in v {
            for b in v {
                assert_eq!(a < b, order_key(a) < order_key(b));
            }
        }
        let mut y = -40.0f32;
        while y < 40.0 {
            let e = (exp2_fast(y) / y.exp2() - 1.0).abs();
            assert!(e < 1e-4, "{y} {e}");
            y += 0.013;
        }
        assert_eq!(exp2_fast(f32::NAN), exp2_fast(-126.0));
    }

    #[test]
    fn hundred_channels_cost() {
        // Timing figure only in release; here a sanity check that it runs.
        let rate = 12_500_000.0;
        let ch: Vec<Channel> = (0..100).map(|k| Channel { freq_hz: CENTRE - 4.5e6 + k as f64 * 90_000.0, bandwidth_hz: 12_500.0 }).collect();
        let mut w = Watch::new(ch, Config::default());
        let spec = vec![-90.0f32; 8192];
        for k in 0..10 {
            w.frame(&spec, CENTRE, rate, k as f64 / 30.0);
        }
        assert!((0..100).filter(|&k| w.measurable(k)).count() > 90);
    }
}
