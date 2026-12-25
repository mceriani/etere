//! DCS detector on the sub-audible branch (proven on synthetic signals only:
//! no DCS was found in the reference recordings).
//!
//! The word's own mean and the carrier offset are removed by a moving
//! average over one word (23 bits); a Gardner loop samples one value per
//! bit; every new bit the last 23 bits are compared with the words of the
//! 112 listed codes in both polarities (at most [`MAX_ERRORS`] bit errors,
//! within the Golay (23,12) correction power) to follow a code already
//! declared. A code is declared when the same code class matches twice one
//! word apart with no bit error (2 consecutive error-free words, 342 ms; with
//! up to 2 errors allowed a continuous digital emission at 463.22 MHz read
//! as D125N once in 120 s); it ends after [`LOSS_WORDS`] words without a match. The turn-off
//! code (a 134.4 Hz tone sent before the carrier drops) is reported when it
//! follows the last word within [`TURN_OFF_S`].
//!
//! Codes are reported by equivalence class: a word received with the
//! opposite polarity is, rotated, the word of another code (the published
//! inverted pairs, e.g. 023 normal = 047 inverted), and a few listed codes
//! are rotations of one another; a receiver cannot tell them apart, so the
//! class is reported with all its names, the standard normal code first.
//!
//! The caller suppresses the start of a DCS event while a CTCSS line is
//! present: a 118.8 Hz tone sliced at 134.4 bit/s reads as D074 (measured
//! on the recordings).

use super::dcs::{rotate, word, DcsCode, BIT_RATE, MASK, WORD_BITS};
use super::tables::DCS_CODES;

pub const MAX_ERRORS: u32 = 2;
pub const LOSS_WORDS: u64 = 4;
/// Window after the last word searched for the turn-off tone, s.
pub const TURN_OFF_S: f64 = 0.15;
pub const TURN_OFF_HZ: f64 = 134.4;

/// One class of indistinguishable (code, polarity) pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct DcsClass {
    /// Preferred name first: standard code, normal polarity, lowest code.
    pub names: Vec<DcsCode>,
}

impl DcsClass {
    pub fn label(&self) -> String {
        let mut s = self.names[0].label();
        if self.names.len() > 1 {
            s.push_str(" (= ");
            s.push_str(&self.names[1..].iter().map(|c| c.label()).collect::<Vec<_>>().join(", "));
            s.push(')');
        }
        s
    }
    pub fn contains(&self, c: DcsCode) -> bool {
        self.names.contains(&c)
    }
}

/// A finished DCS event (times in seconds of the sub branch).
#[derive(Clone, Debug, PartialEq)]
pub struct DcsEvent {
    pub class: DcsClass,
    pub start_s: f64,
    pub detected_s: f64,
    pub end_s: f64,
    pub words: u32,
    /// The 134.4 Hz turn-off tone followed the last word.
    pub turn_off: bool,
}

struct Active {
    class: usize,
    start_s: f64,
    detected_s: f64,
    first_bit: u64,
    last_bit: u64,
    last_s: f64,
    last_t: f64,
    words: u32,
    level_sum: f64,
    level_n: u64,
}

pub struct DcsDetector {
    rate: f64,
    spb: f64,
    /// Words of every (code, polarity) and their class index.
    words: Vec<(u32, usize)>,
    classes: Vec<DcsClass>,
    // Moving average.
    l: usize,
    hist: Vec<f32>,
    sum: f64,
    // Gardner loop over the mean-removed samples.
    y: Vec<f32>,
    y0: u64,
    t: f64,
    step: f64,
    prev: f32,
    pw: f64,
    // Bits.
    reg: u32,
    nbits: u64,
    last_match: Option<(usize, u64)>,
    active: Option<Active>,
    samples: u64,
    suppress: bool,
}

impl DcsDetector {
    pub fn new(rate: f64) -> Self {
        let mut all: Vec<(u32, DcsCode)> = Vec::new();
        for &c in &DCS_CODES {
            let w = word(c);
            all.push((w, DcsCode { code: c, inverted: false }));
            all.push((!w & MASK, DcsCode { code: c, inverted: true }));
        }
        // Classes: words that are rotations of one another.
        let mut class_of = vec![usize::MAX; all.len()];
        let mut classes: Vec<DcsClass> = Vec::new();
        for i in 0..all.len() {
            if class_of[i] != usize::MAX {
                continue;
            }
            let id = classes.len();
            let mut names = Vec::new();
            for j in i..all.len() {
                if class_of[j] == usize::MAX && (0..WORD_BITS).any(|k| rotate(all[i].0, k) == all[j].0) {
                    class_of[j] = id;
                    names.push(all[j].1);
                }
            }
            names.sort_by_key(|c| (!c.standard(), c.inverted, c.code));
            classes.push(DcsClass { names });
        }
        let words = all.iter().zip(&class_of).map(|(&(w, _), &c)| (w, c)).collect();
        let spb = rate / BIT_RATE;
        let l = (WORD_BITS as f64 * spb).round() as usize;
        DcsDetector {
            rate,
            spb,
            words,
            classes,
            l,
            hist: Vec::with_capacity(2 * l),
            sum: 0.0,
            y: Vec::new(),
            y0: 0,
            t: spb,
            step: spb,
            prev: 0.0,
            pw: 1e-6,
            reg: 0,
            nbits: 0,
            last_match: None,
            active: None,
            samples: 0,
            suppress: false,
        }
    }

    /// Class of a transmitted code (for tests and tables).
    pub fn class_of(&self, c: DcsCode) -> Option<&DcsClass> {
        self.classes.iter().find(|k| k.contains(c))
    }

    /// The code class of the event open now, if any.
    pub fn open_class(&self) -> Option<&DcsClass> {
        self.active.as_ref().map(|a| &self.classes[a.class])
    }

    /// While set, no new event starts (a CTCSS line is present).
    pub fn set_suppressed(&mut self, s: bool) {
        self.suppress = s;
    }

    pub fn process(&mut self, x: &[f32], out: &mut Vec<DcsEvent>) {
        let half = self.l / 2;
        for &v in x {
            self.samples += 1;
            // Trailing mean over l samples, applied to the sample l/2 back.
            self.hist.push(v);
            self.sum += v as f64;
            let n = self.hist.len();
            if n > self.l {
                self.sum -= self.hist[n - 1 - self.l] as f64;
            }
            if n >= self.l {
                let c = self.hist[n - 1 - half];
                let yv = c - (self.sum / self.l as f64) as f32;
                self.y.push(yv);
                self.pw += 0.002 * ((yv * yv) as f64 - self.pw);
            }
            if self.hist.len() >= 4 * self.l {
                self.hist.drain(..2 * self.l);
                // Keep the running sum exact (recompute over the window).
                let n = self.hist.len();
                self.sum = self.hist[n - self.l..].iter().map(|&v| v as f64).sum();
            }
            self.run_loop(out);
        }
    }

    fn run_loop(&mut self, out: &mut Vec<DcsEvent>) {
        // Absolute sample index of y[0] is y0.
        loop {
            let need = self.t + 1.0;
            if need >= (self.y0 + self.y.len() as u64) as f64 {
                break;
            }
            let interp = |y: &[f32], y0: u64, t: f64| -> f32 {
                let r = t - y0 as f64;
                if r < 0.0 {
                    return 0.0;
                }
                let i = r.floor() as usize;
                let f = (r - i as f64) as f32;
                if i + 1 >= y.len() {
                    return 0.0;
                }
                y[i] * (1.0 - f) + y[i + 1] * f
            };
            let cur = interp(&self.y, self.y0, self.t);
            let mid = interp(&self.y, self.y0, self.t - self.step / 2.0);
            let e = ((cur - self.prev) * mid) as f64 / self.pw.max(1e-9);
            let e = e.clamp(-1.0, 1.0);
            self.t -= 0.03 * e * self.spb;
            self.step -= 0.001 * e * self.spb;
            self.step = self.step.clamp(self.spb * 0.98, self.spb * 1.02);
            self.prev = cur;
            if let Some(a) = self.active.as_mut() {
                a.level_sum += cur.abs() as f64;
                a.level_n += 1;
            }
            self.bit(cur > 0.0, out);
            self.t += self.step;
        }
        // Drop consumed samples.
        let keep_from = (self.t - 6.0 * self.l as f64).max(0.0) as u64;
        if keep_from > self.y0 + 1024 {
            let d = (keep_from - self.y0) as usize;
            self.y.drain(..d.min(self.y.len()));
            self.y0 += d as u64;
        }
    }

    fn bit(&mut self, b: bool, out: &mut Vec<DcsEvent>) {
        self.reg = (self.reg >> 1) | ((b as u32) << (WORD_BITS - 1));
        self.nbits += 1;
        let now = self.samples as f64 / self.rate;
        if let Some(a) = &self.active {
            if self.nbits - a.last_bit > LOSS_WORDS * WORD_BITS as u64 {
                let a = self.active.take().expect("checked");
                let turn_off = self.turn_off(&a);
                out.push(DcsEvent { class: self.classes[a.class].clone(), start_s: a.start_s, detected_s: a.detected_s, end_s: a.last_s, words: a.words, turn_off });
            }
        }
        if self.nbits < WORD_BITS as u64 {
            return;
        }
        let mut best: Option<(usize, u32)> = None;
        for &(w, c) in &self.words {
            let e = (w ^ self.reg).count_ones();
            if e <= MAX_ERRORS && best.is_none_or(|(_, be)| e < be) {
                best = Some((c, e));
            }
        }
        let Some((class, errors)) = best else {
            return;
        };
        if let Some(a) = self.active.as_mut() {
            if a.class == class {
                a.last_t = self.t;
                a.words = 2 + ((self.nbits - a.first_bit) / WORD_BITS as u64) as u32;
                a.last_bit = self.nbits;
                a.last_s = now;
            }
            return;
        }
        if let Some((pc, pb)) = self.last_match {
            if pc == class && self.nbits - pb == WORD_BITS as u64 && errors == 0 && !self.suppress {
                let word_s = WORD_BITS as f64 / BIT_RATE;
                self.active = Some(Active { class, start_s: now - 2.0 * word_s, detected_s: now, first_bit: self.nbits, last_bit: self.nbits, last_s: now, last_t: self.t, words: 2, level_sum: 0.0, level_n: 0 });
                self.last_match = None;
                return;
            }
        }
        // Remember the first match of this alignment (keep the older one
        // while it can still be confirmed).
        match self.last_match {
            Some((pc, pb)) if pc == class && self.nbits - pb < WORD_BITS as u64 => {}
            _ => {
                if errors == 0 && self.last_match.is_none_or(|(_, pb)| self.nbits - pb >= WORD_BITS as u64) {
                    self.last_match = Some((class, self.nbits));
                }
            }
        }
    }

    pub fn finish(&mut self, out: &mut Vec<DcsEvent>) {
        if let Some(a) = self.active.take() {
            let turn_off = self.turn_off(&a);
            out.push(DcsEvent { class: self.classes[a.class].clone(), start_s: a.start_s, detected_s: a.detected_s, end_s: a.last_s, words: a.words, turn_off });
        }
    }

    /// 134.4 Hz tone, at least half the level of the code, in a window of
    /// [`TURN_OFF_S`] starting within one word after the last complete
    /// word (the code stops at any bit, not at a word boundary).
    fn turn_off(&self, a: &Active) -> bool {
        let from = a.last_t.ceil() as u64;
        if from < self.y0 || a.level_n == 0 {
            return false;
        }
        let i0 = (from - self.y0) as usize;
        let n = (TURN_OFF_S * self.rate) as usize;
        let step = (0.02 * self.rate) as usize;
        let level = a.level_sum / a.level_n as f64;
        let mut i = i0;
        while i <= i0 + self.l && i + n <= self.y.len() {
            if super::analysis::goertzel_amp(&self.y[i..i + n], self.rate, TURN_OFF_HZ) >= 0.5 * level {
                return true;
            }
            i += step.max(1);
        }
        false
    }
}
