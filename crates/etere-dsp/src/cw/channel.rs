//! One keyed tone, from complex samples to text.
//!
//! Chain: rotate the tone to 0 Hz -> triangular decimation to ~2 kHz ->
//! keying envelope through two cascaded boxcars of length 0.4 dot (a
//! filter close to matched to the element length, re-chosen as the speed
//! is learnt) -> mark/space decision with hysteresis -> runs, with runs
//! shorter than 0.3 dot merged into their neighbours -> dot, dash and
//! element-space lengths learnt from the runs -> signs.
//!
//! Text is shown only while the keying is Morse ([`Gate`]): level well over
//! the noise measured beside the tone, two mark lengths in a dash/dot ratio
//! of 2-5, marks that fit them, speed 7-50 words per minute, a key-down
//! share of 30-80 %, nothing left in a 100 Hz filter while the key is up
//! (FT8 and other constant-envelope tones fail this), no partner tone keyed
//! the opposite way at an RTTY shift, and mostly valid signs.

use super::filters::{cascade_h2, Boxcar, Rot, TriDecim};
use super::morse::{Alphabet, MAX_ELEMENTS, UNKNOWN};
use num_complex::Complex32;
use std::collections::VecDeque;

/// Target rate of the decision ticks (Hz).
const TICK_HZ: f64 = 2000.0;
/// Element filter length before the speed is known (ms).
const K_INIT_MS: f64 = 15.0;
const K_MIN_MS: f64 = 4.0;
const K_MAX_MS: f64 = 50.0;
/// Element filter length as a share of the dot or of the element space,
/// whichever is shorter (a weighted keyer shortens the spaces).
const K_SHARE: f64 = 0.4;
/// Noise reference: filters at these offsets from the tone (Hz). They sit on
/// the zeros of the 10 ms filter, where a steady tone at 0 Hz leaks nothing.
const NOISE_OFFSETS: [f64; 4] = [-300.0, -200.0, 200.0, 300.0];
/// RTTY partner tones looked for (Hz either side): 170, 425/450, 850.
const FSK_OFFSETS: [f64; 6] = [-850.0, -437.5, -170.0, 170.0, 437.5, 850.0];
/// Hysteresis of the decision (power ratio, 1.5 dB).
const HYST: f32 = 1.41;
/// Marks looked at by the gate.
const GATE_MARKS: usize = 24;
/// Marks needed before the gate can open.
const GATE_MIN_MARKS: usize = 16;
/// Mark level over the noise in the element filter needed by the gate.
const GATE_LEVEL: f32 = 8.0;
/// Lowest decision threshold over the noise in the element filter.
const THR_FLOOR: f32 = 3.5;
/// Shortest dot accepted (ms): 50 words per minute.
const DOT_MIN_MS: f32 = 24.0;
/// An unknown pattern is cut in two at an element space only if that space
/// is at least this many times the median of its other element spaces.
const RESPLIT_GAP: f32 = 1.4;
/// A key-down longer than this many dashes is a carrier, not an element.
const LONG_MARK: f32 = 2.5;
/// A key-down whose mean power is under this share of the mark level is
/// taken as key-up.
const WEAK_MARK: f32 = 0.3;
/// Largest key-up/key-down power ratio accepted at an FSK partner offset:
/// an FSK partner is keyed in opposition and rises towards a ratio of 1
/// and beyond within seconds; an unrelated neighbour stays near 1 or under
/// the noise floor test (3 x n10) that zeroes the ratio.
const FSK_MAX: f32 = 1.5;
/// Time over which FSK evidence fades (s).
const FSK_HOLD_S: f64 = 20.0;
/// Fastest speed accepted by the gate (words per minute): the 45 of the
/// specification with some margin. Faster "keying" is mostly data (the bits
/// of a 45.45 Bd teleprinter look like 50 wpm dots).
const WPM_MAX: f32 = 47.0;
/// Runs kept.
const HIST_CAP: usize = 600;

/// Why the gate is open or shut (for diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gate {
    pub marks: usize,
    pub level: f32,
    pub ratio: f32,
    pub fit: f32,
    pub wpm: f32,
    pub duty: f32,
    pub empty_up: f32,
    pub fsk: f32,
    pub valid: f32,
    pub open: bool,
    /// Timing behind the figures (ms).
    pub dot: f32,
    pub dash: f32,
    pub intra: f32,
}

#[derive(Clone, Copy, Debug)]
struct Run {
    on: bool,
    /// Duration (ms).
    ms: f32,
    /// Key-down: mean power in the element filter over the noise there.
    pw: f32,
}

#[derive(Clone, Copy, Debug)]
struct Timing {
    dot: f32,
    dash: f32,
    intra: f32,
    valid: bool,
}

impl Timing {
    fn split(&self) -> f32 {
        (self.dot * self.dash).sqrt()
    }
    fn u(&self) -> f32 {
        0.5 * (self.dot + self.intra)
    }
    fn letter(&self) -> f32 {
        self.intra + self.u()
    }
    fn word(&self) -> f32 {
        self.intra + 3.5 * self.u()
    }
    /// PARIS unit (ms) from the dash period (dash + following element
    /// space = 4 units), which a threshold that lengthens the marks does not
    /// change; the dot period is not used: short marks are the most
    /// distorted by the filter and the threshold.
    fn unit(&self) -> f32 {
        0.25 * (self.dash + self.intra)
    }
    fn wpm(&self) -> f32 {
        1200.0 / self.unit()
    }
}

fn median(v: &[f32]) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

/// Excludes the first `skip` and the last `tail` ticks of every run from a
/// running mean (the filter transients at the edges).
#[derive(Clone, Debug)]
struct Interior {
    fifo: VecDeque<f32>,
    run_ticks: u32,
    mean: f32,
    n: u64,
    tau: f32,
}

impl Interior {
    fn new(tau_ticks: f32) -> Self {
        Interior { fifo: VecDeque::with_capacity(256), run_ticks: 0, mean: 0.0, n: 0, tau: tau_ticks }
    }
    fn new_run(&mut self) {
        self.fifo.clear();
        self.run_ticks = 0;
    }
    fn push(&mut self, v: f32, skip: u32, tail: usize) {
        self.run_ticks += 1;
        if self.run_ticks <= skip {
            return;
        }
        self.fifo.push_back(v);
        while self.fifo.len() > tail {
            let x = self.fifo.pop_front().unwrap_or(0.0);
            self.n += 1;
            let a = (1.0 / self.n as f32).max(1.0 / self.tau);
            self.mean += a * (x - self.mean);
        }
    }
}

/// Summary of what the channel has decoded.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChannelStats {
    /// Current tone frequency (Hz, slice coordinates).
    pub freq_hz: f64,
    /// Words per minute (PARIS) of the current timing.
    pub wpm: f32,
    /// Signal-to-noise of the key-down tone in 100 Hz (dB).
    pub snr_db: f32,
    pub locked: bool,
    pub chars: usize,
    /// Seconds with the gate open.
    pub locked_s: f64,
    /// Words per minute: median over the characters shown.
    pub wpm_shown: f32,
    /// Signal-to-noise averaged over the characters shown (dB in 100 Hz).
    pub snr_shown: f32,
    /// Marks seen in total (keying evidence, gate open or not).
    pub marks: u64,
}

pub struct CwChannel {
    /// Settled runs (key-down?, ms, tick of the end), kept when set (diagnostics).
    pub trace: Option<Vec<(bool, f32, u64)>>,
    fs_in: f64,
    r1: f64,
    f0: f64,
    f_spawn: f64,
    rot_in: Rot,
    dec: TriDecim,
    ticks: u64,
    // Element filter.
    k: usize,
    kmax: usize,
    b1: Boxcar,
    b2: Boxcar,
    warm: u32,
    // Fixed 10 ms filter (100 Hz noise bandwidth at 1 kHz; r1/k10 Hz in general).
    k10: usize,
    b10: Boxcar,
    p10_delay: VecDeque<f32>,
    // Noise beside the tone.
    n_rot: [Rot; 4],
    n_b1: [Boxcar; 4],
    n_b2: [Boxcar; 4],
    n_avg: [f32; 4],
    n_corr: [f32; 4],
    sigma2: f32,
    // RTTY partner tones.
    f_rot: [Rot; 6],
    f_box: [Boxcar; 6],
    f_on: [f32; 6],
    f_off: [f32; 6],
    /// Interior samples seen in key-down / key-up.
    f_n: [u32; 2],
    fsk_hold: f32,
    fsk_ticks: u64,
    // Levels and decision.
    mark: f32,
    space: f32,
    key: bool,
    since_mark: u64,
    p10_mark: Interior,
    p10_space: Interior,
    // Runs.
    run_on: bool,
    run_ticks: u32,
    run_pow: f64,
    pend: Vec<Run>,
    hist: VecDeque<Run>,
    hist_base: u64,
    emitted: u64,
    space_flushed: bool,
    marks_total: u64,
    marks_since_cluster: u32,
    timing: Timing,
    // AFC.
    afc_acc: Complex32,
    afc_n: u32,
    prev_ym: Complex32,
    // Output state.
    abc: Alphabet,
    locked: bool,
    fails: u32,
    last_gate: Gate,
    chars: usize,
    locked_ticks: u64,
    wpm_list: Vec<f32>,
    snr_sum: f64,
    last_out_space: bool,
}

impl CwChannel {
    /// A channel on the tone at `freq_hz` (relative to the centre of a slice
    /// at `fs_in`). The slice must hold +-300 Hz around the tone (+-850 Hz
    /// for the RTTY partner check).
    pub fn new(fs_in: f64, freq_hz: f64) -> Self {
        let m = (fs_in / TICK_HZ).round().max(1.0) as usize;
        let r1 = fs_in / m as f64;
        let dec = TriDecim::new(m);
        let ms = |v: f64| ((v * 1e-3 * r1).round() as usize).max(1);
        let kmax = ms(K_MAX_MS);
        let k = ms(K_INIT_MS);
        let k10 = ms(10.0);
        let n_rot = NOISE_OFFSETS.map(|o| Rot::new(-o, r1));
        let mut n_corr = [1.0f32; 4];
        for (c, &o) in n_corr.iter_mut().zip(NOISE_OFFSETS.iter()) {
            *c = (1.0 / dec.noise_shape(o, fs_in)) as f32;
        }
        CwChannel {
            trace: None,
            fs_in,
            r1,
            f0: freq_hz,
            f_spawn: freq_hz,
            rot_in: Rot::new(-freq_hz, fs_in),
            dec,
            ticks: 0,
            k,
            kmax,
            b1: Boxcar::new(k, kmax),
            b2: Boxcar::new(k, kmax),
            warm: 0,
            k10,
            b10: Boxcar::new(k10, k10),
            p10_delay: VecDeque::with_capacity(2 * kmax + 4),
            n_rot,
            n_b1: std::array::from_fn(|_| Boxcar::new(k10, k10)),
            n_b2: std::array::from_fn(|_| Boxcar::new(k10, k10)),
            n_avg: [0.0; 4],
            n_corr,
            sigma2: 0.0,
            f_rot: FSK_OFFSETS.map(|o| Rot::new(-o, r1)),
            f_box: std::array::from_fn(|_| Boxcar::new(k10, k10)),
            f_on: [0.0; 6],
            f_off: [0.0; 6],
            f_n: [0; 2],
            fsk_hold: 0.0,
            fsk_ticks: 0,
            mark: 0.0,
            space: 0.0,
            key: false,
            since_mark: u64::MAX / 2,
            p10_mark: Interior::new((2.0 * r1) as f32),
            p10_space: Interior::new((2.0 * r1) as f32),
            run_on: false,
            run_ticks: 0,
            run_pow: 0.0,
            pend: Vec::with_capacity(8),
            hist: VecDeque::with_capacity(HIST_CAP),
            hist_base: 0,
            emitted: 0,
            space_flushed: false,
            marks_total: 0,
            marks_since_cluster: 0,
            timing: Timing { dot: 60.0, dash: 180.0, intra: 60.0, valid: false },
            afc_acc: Complex32::new(0.0, 0.0),
            afc_n: 0,
            prev_ym: Complex32::new(0.0, 0.0),
            abc: Alphabet::new(),
            locked: false,
            fails: 0,
            last_gate: Gate::default(),
            chars: 0,
            locked_ticks: 0,
            wpm_list: Vec::new(),
            snr_sum: 0.0,
            last_out_space: true,
        }
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        let boxes = self.b1.heap_bytes()
            + self.b2.heap_bytes()
            + self.b10.heap_bytes()
            + self.n_b1.iter().chain(self.n_b2.iter()).chain(self.f_box.iter()).map(|b| b.heap_bytes()).sum::<usize>();
        boxes
            + self.p10_delay.capacity() * 4
            + (self.p10_mark.fifo.capacity() + self.p10_space.fifo.capacity()) * 4
            + self.pend.capacity() * std::mem::size_of::<Run>()
            + self.hist.capacity() * std::mem::size_of::<Run>()
            + (1 << (MAX_ELEMENTS + 1)) * std::mem::size_of::<Option<&str>>()
    }

    pub fn freq_hz(&self) -> f64 {
        self.f0
    }

    pub fn spawn_freq_hz(&self) -> f64 {
        self.f_spawn
    }

    pub fn gate(&self) -> Gate {
        self.last_gate
    }

    pub fn locked(&self) -> bool {
        self.locked
    }

    fn noise_h2_side(&self) -> f32 {
        cascade_h2(self.k10) as f32
    }

    /// Noise power in the element filter.
    fn n_m(&self) -> f32 {
        self.sigma2 * cascade_h2(self.k) as f32
    }

    /// Noise power in the 10 ms filter.
    fn n10(&self) -> f32 {
        self.sigma2 / self.k10 as f32
    }

    /// Signal-to-noise of the key-down tone in 100 Hz (dB).
    pub fn snr_db(&self) -> f32 {
        let n10 = self.n10();
        if n10 <= 0.0 || self.p10_mark.n == 0 {
            return f32::NAN;
        }
        let bw = self.r1 as f32 / self.k10 as f32;
        let s = ((self.p10_mark.mean - n10) / n10).max(1e-3) * bw / 100.0;
        10.0 * s.log10()
    }

    pub fn stats(&self) -> ChannelStats {
        let n = self.chars.max(1) as f64;
        ChannelStats {
            freq_hz: self.f0,
            wpm: if self.timing.valid { self.timing.wpm() } else { f32::NAN },
            snr_db: self.snr_db(),
            locked: self.locked,
            chars: self.chars,
            locked_s: self.locked_ticks as f64 / self.r1,
            wpm_shown: median(&self.wpm_list),
            snr_shown: if self.chars > 0 { (self.snr_sum / n) as f32 } else { f32::NAN },
            marks: self.marks_total,
        }
    }

    /// Consumes slice samples; appends shown text to `out`.
    pub fn process(&mut self, x: &[Complex32], out: &mut String) {
        for &s in x {
            let z = s * self.rot_in.next();
            if let Some(y) = self.dec.push(z) {
                self.tick(y, out);
            }
        }
    }

    /// End of input: the last character is completed.
    pub fn flush(&mut self, out: &mut String) {
        let ms = self.ticks_ms(self.run_ticks);
        if self.run_on {
            let pw = self.run_pw();
            self.push_run(Run { on: true, ms, pw }, out);
        }
        if !self.space_flushed {
            self.push_run(Run { on: false, ms: 1e5, pw: 0.0 }, out);
        }
        let pend: Vec<Run> = std::mem::take(&mut self.pend);
        for r in pend {
            self.settled(r, out);
        }
        self.run_ticks = 0;
    }

    fn ticks_ms(&self, t: u32) -> f32 {
        (t as f64 * 1000.0 / self.r1) as f32
    }

    fn tick(&mut self, y: Complex32, out: &mut String) {
        self.ticks += 1;
        let ym = self.b2.push(self.b1.push(y));
        let p = ym.norm_sqr();
        let p10_now = self.b10.push(y).norm_sqr();
        // Align the 10 ms filter with the element filter (group delays).
        self.p10_delay.push_back(p10_now);
        let d = (self.k as i64 - 1 - (self.k10 as i64 - 1) / 2).max(0) as usize;
        while self.p10_delay.len() > d + 1 {
            self.p10_delay.pop_front();
        }
        let p10 = *self.p10_delay.front().unwrap_or(&p10_now);

        // Noise beside the tone: mean of the two quietest of four.
        let a_n = (1.0 / self.ticks as f32).max(1.0 / (4.0 * self.r1 as f32));
        for i in 0..4 {
            let v = self.n_b2[i].push(self.n_b1[i].push(y * self.n_rot[i].next()));
            self.n_avg[i] += a_n * (v.norm_sqr() * self.n_corr[i] - self.n_avg[i]);
        }
        let mut s = self.n_avg;
        s.sort_by(|a, b| a.total_cmp(b));
        self.sigma2 = 0.5 * (s[0] + s[1]) / self.noise_h2_side();
        let n_m = self.n_m().max(1e-30);

        if self.warm < (2 * self.k + 2 * self.k10) as u32 {
            self.warm += 1;
            // Partner tones still need their filters filled.
            for i in 0..6 {
                self.f_box[i].push(y * self.f_rot[i].next());
            }
            // The key-up in progress keeps its length.
            self.run_ticks = self.run_ticks.saturating_add(1);
            if !self.key {
                self.since_mark = self.since_mark.saturating_add(1);
            }
            if self.warm == (2 * self.k + 2 * self.k10) as u32 && self.mark == 0.0 {
                self.space = n_m;
                self.mark = 10.0 * n_m;
            }
            return;
        }

        // Decision.
        let thr = (0.125 * self.mark).max((self.mark * self.space).sqrt()).max(THR_FLOOR * n_m);
        let key = if self.key { p > thr / HYST } else { p > thr * HYST };
        let skip = (self.k + self.k10) as u32;
        let tail = self.k10;
        if key != self.key {
            self.p10_mark.new_run();
            self.p10_space.new_run();
        }
        if key {
            self.run_pow += p as f64 / n_m as f64;
            self.mark += (p - self.mark) / (0.15 * self.r1 as f32);
            self.p10_mark.push(p10, skip, tail);
            self.since_mark = 0;
        } else {
            self.space += (p - self.space) / (0.3 * self.r1 as f32);
            self.p10_space.push(p10, skip, tail);
            self.since_mark += 1;
            if self.since_mark as f64 > 1.5 * self.r1 {
                self.mark = (self.mark * (1.0 - 1.0 / (3.0 * self.r1 as f32))).max(2.0 * THR_FLOOR * n_m);
            }
        }
        let interior = self.run_ticks >= skip;
        for i in 0..6 {
            let v = self.f_box[i].push(y * self.f_rot[i].next()).norm_sqr();
            if interior {
                // Running mean until one second of samples, then an EMA.
                let n = if key { &mut self.f_n[0] } else { &mut self.f_n[1] };
                if i == 0 {
                    *n = n.saturating_add(1);
                }
                let a = 1.0 / (*n as f32).min(self.r1 as f32).max(1.0);
                if key {
                    self.f_on[i] += a * (v - self.f_on[i]);
                } else {
                    self.f_off[i] += a * (v - self.f_off[i]);
                }
            }
        }
        // AFC on the key-down tone.
        if key && interior {
            self.afc_acc += ym * self.prev_ym.conj();
            self.afc_n += 1;
            if self.afc_n as f64 >= 0.5 * self.r1 {
                let df = self.afc_acc.arg() as f64 * self.r1 / (2.0 * std::f64::consts::PI);
                if self.afc_acc.norm() > 0.0 {
                    self.f0 = (self.f0 + 0.5 * df).clamp(self.f_spawn - 40.0, self.f_spawn + 40.0);
                    self.rot_in.set(-self.f0, self.fs_in);
                }
                self.afc_acc = Complex32::new(0.0, 0.0);
                self.afc_n = 0;
            }
        }
        self.prev_ym = ym;
        if self.locked {
            self.locked_ticks += 1;
        }

        // Runs.
        if key != self.run_on {
            let ms = self.ticks_ms(self.run_ticks);
            let was_flushed = self.space_flushed;
            self.space_flushed = false;
            if !(was_flushed && !self.run_on) {
                let pw = if self.run_on { self.run_pw() } else { 0.0 };
                self.push_run(Run { on: self.run_on, ms, pw }, out);
            }
            self.run_on = key;
            self.run_ticks = 0;
            self.run_pow = 0.0;
        }
        self.key = key;
        self.run_ticks = self.run_ticks.saturating_add(1);
        // A long key-up ends the character and the word without waiting
        // for the next mark.
        if !key && !self.space_flushed {
            let ms = self.ticks_ms(self.run_ticks);
            let lim = if self.timing.valid { (2.0 * self.timing.word()).max(600.0) } else { 1500.0 };
            if ms > lim {
                self.push_run(Run { on: false, ms, pw: 0.0 }, out);
                let pend: Vec<Run> = std::mem::take(&mut self.pend);
                for r in pend {
                    self.settled(r, out);
                }
                self.space_flushed = true;
            }
        }
        if self.since_mark as f64 > 6.0 * self.r1 && self.locked {
            self.locked = false;
            self.fails = 0;
            self.emitted = self.hist_base + self.hist.len() as u64;
        }
        // Re-choose the element filter during a long key-up.
        if !key && self.timing.valid && self.run_ticks as usize > 2 * self.k + 4 {
            let want = ((K_SHARE * self.timing.dot.min(self.timing.intra) as f64 * 1e-3 * self.r1).round() as usize)
                .clamp(((K_MIN_MS * 1e-3 * self.r1).round() as usize).max(1), self.kmax);
            if (want as f64 - self.k as f64).abs() > 0.2 * self.k as f64 {
                let old = cascade_h2(self.k) as f32;
                self.k = want;
                self.b1.reset(want);
                self.b2.reset(want);
                self.space *= cascade_h2(want) as f32 / old;
                self.warm = 0;
                self.mark = self.mark.max(4.0 * self.n_m());
            }
        }
        if self.since_mark as f64 > 20.0 * self.r1 && self.timing.valid && !self.locked {
            // Long silence: forget the speed (the next station may differ).
            self.timing.valid = false;
        }
    }

    /// Mean power over the noise of the key-down in progress.
    fn run_pw(&self) -> f32 {
        (self.run_pow / self.run_ticks.max(1) as f64) as f32
    }

    fn glitch_ms(&self) -> f32 {
        if self.timing.valid {
            (0.3 * self.timing.dot).max(10.0)
        } else {
            10.0
        }
    }

    fn push_run(&mut self, r: Run, out: &mut String) {
        if r.ms <= 0.0 {
            return;
        }
        // A key-down far weaker than the marks (noise over the threshold
        // in a pause, a fragment of a fade) is taken as key-up.
        let mut r = r;
        if r.on && r.pw * self.n_m() < WEAK_MARK * self.mark {
            r = Run { on: false, ms: r.ms, pw: 0.0 };
        }
        if let Some(last) = self.pend.last_mut() {
            if last.on == r.on {
                last.ms += r.ms;
                return;
            }
        }
        self.pend.push(r);
        let g = self.glitch_ms();
        while self.pend.len() >= 3 {
            if self.pend[1].ms < g {
                let (a, c) = (self.pend[0], self.pend[2]);
                let pw = if a.on { (a.pw * a.ms + c.pw * c.ms) / (a.ms + c.ms).max(1e-3) } else { 0.0 };
                let merged = Run { on: a.on, ms: a.ms + self.pend[1].ms + c.ms, pw };
                self.pend.drain(0..3);
                self.pend.insert(0, merged);
            } else {
                let first = self.pend.remove(0);
                self.settled(first, out);
            }
        }
    }

    fn settled(&mut self, r: Run, out: &mut String) {
        if self.hist.len() == HIST_CAP {
            self.hist.pop_front();
            self.hist_base += 1;
            if self.emitted < self.hist_base {
                self.emitted = self.hist_base;
            }
        }
        self.hist.push_back(r);
        if let Some(t) = self.trace.as_mut() {
            t.push((r.on, r.ms, self.ticks));
        }
        if r.on {
            self.marks_total += 1;
            self.marks_since_cluster += 1;
            if !self.timing.valid || self.marks_since_cluster >= 12 {
                self.recluster();
            }
            // A key-down much longer than a dash (a beacon's carrier, a
            // tune-up) is no element: it does not teach the timing.
            if self.timing.valid && r.ms <= LONG_MARK * self.timing.dash {
                let t = &mut self.timing;
                if r.ms < t.split() {
                    t.dot += 0.2 * (r.ms - t.dot);
                    t.dot = t.dot.max(DOT_MIN_MS);
                } else {
                    t.dash += 0.2 * (r.ms - t.dash);
                }
            }
        } else {
            if self.timing.valid && r.ms < self.timing.letter() {
                let t = &mut self.timing;
                t.intra += 0.2 * (r.ms - t.intra);
                t.intra = t.intra.clamp(0.3 * t.dot, 2.5 * t.dot);
            }
            if self.timing.valid && r.ms >= self.timing.letter() {
                self.char_boundary(out);
            }
        }
    }

    /// Two-cluster split of the recent mark lengths (Otsu on their logs).
    fn recluster(&mut self) {
        self.marks_since_cluster = 0;
        let mut v: Vec<f32> = self.hist.iter().rev().filter(|r| r.on && r.ms >= 0.6 * DOT_MIN_MS && r.ms < 1000.0).take(30).map(|r| r.ms).collect();
        if v.len() < 10 {
            return;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let l: Vec<f32> = v.iter().map(|x| x.max(0.1).ln()).collect();
        let n = l.len();
        let total: f32 = l.iter().sum();
        let (mut best, mut at) = (-1.0f32, 0usize);
        let mut acc = 0.0f32;
        for i in 1..n {
            acc += l[i - 1];
            let (w0, w1) = (i as f32, (n - i) as f32);
            let (m0, m1) = (acc / w0, (total - acc) / w1);
            let b = w0 * w1 * (m0 - m1) * (m0 - m1);
            if b > best {
                best = b;
                at = i;
            }
        }
        if at < 2 || n - at < 2 {
            return;
        }
        let dot = v[..at].iter().sum::<f32>() / at as f32;
        let dash = v[at..].iter().sum::<f32>() / (n - at) as f32;
        let r = dash / dot;
        if !(1.9..=5.5).contains(&r) || dot < DOT_MIN_MS {
            return;
        }
        let t = &mut self.timing;
        if !t.valid {
            *t = Timing { dot, dash, intra: dot, valid: true };
        } else if (dot / t.dot).ln().abs() > 0.2 || (dash / t.dash).ln().abs() > 0.2 {
            t.dot = dot;
            t.dash = dash;
            t.intra = t.intra.clamp(0.3 * dot, 2.5 * dot);
        }
    }

    /// Decodes runs `a..b` of the history (absolute indices) with the
    /// current timing: (text, valid signs, unknown patterns).
    ///
    /// With `resplit`, an unknown pattern is read as two signs when cutting
    /// it at one element space gives two known ones and that space is
    /// clearly longer than the others (a letter space shortened by noise or
    /// fading below the threshold, see `resplit`). The counts stay those of the plain
    /// reading, so the gate never sees the repaired signs.
    fn decode(&self, a: u64, b: u64, text: &mut String, resplit: bool) -> (usize, usize) {
        let t = self.timing;
        let (split, letter, word) = (t.split(), t.letter(), t.word());
        let (mut bits, mut len) = (0u16, 0u8);
        let (mut good, mut bad) = (0, 0);
        let mut over = false;
        // Element spaces inside the current pattern (after element i).
        let mut gaps = [0.0f32; MAX_ELEMENTS as usize];
        let finish = |bits: &mut u16, len: &mut u8, over: &mut bool, gaps: &[f32], text: &mut String, good: &mut usize, bad: &mut usize| {
            if *len > 0 || *over {
                match (!*over).then(|| self.abc.lookup(*bits, *len)).flatten() {
                    Some(s) => {
                        text.push_str(s);
                        *good += 1;
                    }
                    None => {
                        *bad += 1;
                        match (resplit && !*over).then(|| self.resplit(*bits, *len, gaps)).flatten() {
                            Some((x, y)) => {
                                text.push_str(x);
                                text.push_str(y);
                            }
                            None => text.push_str(UNKNOWN),
                        }
                    }
                }
            }
            *bits = 0;
            *len = 0;
            *over = false;
        };
        let lo = a.max(self.hist_base);
        for i in lo..b {
            let r = self.hist[(i - self.hist_base) as usize];
            if r.on {
                if r.ms > LONG_MARK * t.dash {
                    // Long carrier: ends the character, shows nothing.
                    finish(&mut bits, &mut len, &mut over, &gaps, text, &mut good, &mut bad);
                    if !text.ends_with(' ') && !text.is_empty() {
                        text.push(' ');
                    }
                } else if len >= MAX_ELEMENTS {
                    over = true;
                } else {
                    bits = (bits << 1) | u16::from(r.ms >= split);
                    len += 1;
                }
            } else if r.ms >= word {
                finish(&mut bits, &mut len, &mut over, &gaps, text, &mut good, &mut bad);
                if !text.ends_with(' ') && !text.is_empty() {
                    text.push(' ');
                }
            } else if r.ms >= letter {
                finish(&mut bits, &mut len, &mut over, &gaps, text, &mut good, &mut bad);
            } else if len > 0 && len <= MAX_ELEMENTS {
                gaps[len as usize - 1] = r.ms;
            }
        }
        (good, bad)
    }

    /// Two known signs from an unknown pattern: of the cuts that give two
    /// known signs, the one at the longest element space, if that space is
    /// at least RESPLIT_GAP times the median of the other spaces.
    fn resplit(&self, bits: u16, len: u8, gaps: &[f32]) -> Option<(&'static str, &'static str)> {
        if len < 3 {
            return None;
        }
        let inner = &gaps[..len as usize - 1];
        let mut best: Option<(usize, &'static str, &'static str)> = None;
        for j in 0..inner.len() {
            let n2 = len - 1 - j as u8;
            let (Some(a), Some(b)) = (self.abc.lookup(bits >> n2, j as u8 + 1), self.abc.lookup(bits & ((1u16 << n2) - 1), n2)) else {
                continue;
            };
            if best.is_none_or(|(k, _, _)| inner[j] > inner[k]) {
                best = Some((j, a, b));
            }
        }
        let (j, a, b) = best?;
        let mut others: Vec<f32> = inner.iter().enumerate().filter(|&(i, _)| i != j).map(|(_, &v)| v).collect();
        others.sort_by(|x, y| x.total_cmp(y));
        (inner[j] >= RESPLIT_GAP * others[others.len() / 2]).then_some((a, b))
    }

    /// Index of the run after the first letter space at or after `from`.
    fn char_start_after(&self, from: u64) -> u64 {
        let letter = self.timing.letter();
        let end = self.hist_base + self.hist.len() as u64;
        let mut i = from.max(self.hist_base);
        while i < end {
            let r = self.hist[(i - self.hist_base) as usize];
            if !r.on && r.ms >= letter {
                return i + 1;
            }
            i += 1;
        }
        end
    }

    fn evaluate_gate(&mut self) -> (Gate, u64) {
        let mut g = Gate::default();
        let end = self.hist_base + self.hist.len() as u64;
        // Window start: the run holding the GATE_MARKS-th last mark.
        let mut start = end;
        let mut marks = 0;
        for (j, r) in self.hist.iter().enumerate().rev() {
            if r.on {
                marks += 1;
                start = self.hist_base + j as u64;
                if marks == GATE_MARKS {
                    break;
                }
            }
        }
        g.marks = marks;
        (g.dot, g.dash, g.intra) = (self.timing.dot, self.timing.dash, self.timing.intra);
        if !self.timing.valid || marks < GATE_MIN_MARKS {
            return (g, start);
        }
        let t = self.timing;
        let n_m = self.n_m().max(1e-30);
        let mut pws: Vec<f32> = self.hist.range((start - self.hist_base) as usize..).filter(|r| r.on).map(|r| r.pw).collect();
        pws.sort_by(|a, b| a.total_cmp(b));
        g.level = pws.get(pws.len() / 2).copied().unwrap_or(0.0);
        let _ = n_m;
        g.ratio = t.dash / t.dot;
        g.wpm = t.wpm();
        let (mut fit, mut mark_ms, mut gap_ms) = (0usize, 0.0f32, 0.0f32);
        let word = t.word();
        for i in start..end {
            let r = self.hist[(i - self.hist_base) as usize];
            if r.on && r.ms > LONG_MARK * t.dash {
                // A carrier is no element and no key-down share.
            } else if r.on {
                let d = r.ms;
                if (0.5 * t.dot..=1.7 * t.dot).contains(&d) || (0.6 * t.dash..=1.6 * t.dash).contains(&d) {
                    fit += 1;
                }
                mark_ms += d;
            } else if r.ms < word {
                gap_ms += r.ms;
            }
        }
        g.fit = fit as f32 / marks as f32;
        g.duty = mark_ms / (mark_ms + gap_ms).max(1e-3);
        let n10 = self.n10().max(1e-30);
        g.empty_up = if self.p10_space.n > 0 { self.p10_space.mean / n10 } else { 1.0 };
        let fsk_now = (0..6)
            .map(|i| if self.f_off[i] > 1.5 * n10 { self.f_off[i] / self.f_on[i].max(1e-30) } else { 0.0 })
            .fold(0.0, f32::max);
        // FSK evidence is held and fades over FSK_HOLD_S: a partner tone in
        // a fade does not reopen the gate on the other tone.
        let dt = (self.ticks.saturating_sub(self.fsk_ticks)) as f64 / self.r1.max(1.0);
        self.fsk_ticks = self.ticks;
        self.fsk_hold = fsk_now.max(self.fsk_hold * (-dt / FSK_HOLD_S).exp() as f32);
        g.fsk = self.fsk_hold;
        let mut tmp = String::new();
        let (good, bad) = self.decode(self.char_start_after(start), end, &mut tmp, false);
        g.valid = if good + bad > 0 { good as f32 / (good + bad) as f32 } else { 0.0 };
        g.open = g.level >= GATE_LEVEL
            && (2.0..=5.0).contains(&g.ratio)
            && g.fit >= 0.8
            && (7.0..=WPM_MAX).contains(&g.wpm)
            // A dot held at its lower clamp means shorter key-downs than any
            // accepted Morse speed (data bits).
            && g.dot > DOT_MIN_MS + 1.0
            && (0.3..=0.8).contains(&g.duty)
            && g.empty_up <= 2.0
            && g.fsk < FSK_MAX
            && g.valid >= 0.7
            && good + bad >= 3;
        (g, start)
    }

    fn char_boundary(&mut self, out: &mut String) {
        let (g, start) = self.evaluate_gate();
        self.last_gate = g;
        let end = self.hist_base + self.hist.len() as u64;
        if g.open {
            self.fails = 0;
            if !self.locked {
                self.locked = true;
                self.emitted = self.char_start_after(start);
                if !self.last_out_space && !out.is_empty() {
                    out.push(' ');
                }
            }
        } else if self.locked {
            self.fails += 1;
            if self.fails >= 2 {
                self.locked = false;
                self.fails = 0;
            }
        }
        if self.locked {
            let mut s = String::new();
            let (good, bad) = self.decode(self.emitted, end, &mut s, true);
            let n = good + bad;
            if n > 0 {
                self.chars += n;
                let w = self.timing.wpm();
                self.wpm_list.extend(std::iter::repeat_n(w, n));
                let snr = self.snr_db();
                if snr.is_finite() {
                    self.snr_sum += snr as f64 * n as f64;
                }
            }
            let s = if self.last_out_space { s.trim_start().to_string() } else { s };
            if !s.is_empty() {
                self.last_out_space = s.ends_with(' ');
                out.push_str(&s);
            }
        } else if !self.last_out_space {
            out.push(' ');
            self.last_out_space = true;
        }
        self.emitted = end;
    }
}
