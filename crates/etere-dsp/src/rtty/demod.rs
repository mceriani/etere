//! Reads characters once the tones and the speed are known: two tone
//! filters one bit long (matched), each tone normalised between its own
//! key-up and key-down levels (so a tone that fades alone does not move the
//! decision), the decision sampled on a half-bit grid kept by a slow loop
//! over all transitions (the sender's clock is stable: the grid coasts
//! through fades and noise instead of restarting on each start bit), and
//! asynchronous framing on that grid: start bit, five data bits, stop bit
//! checked.

use super::ita2::Shift;
use crate::cw::filters::{Boxcar, Rot};
use num_complex::Complex32;
use std::collections::VecDeque;

/// One received character (code with its framing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RxChar {
    pub code: u8,
    /// Start bit was space and stop bit mark.
    pub framed: bool,
    /// Smallest |decision| over the 7 samples (0..1 scale).
    pub margin: f32,
    /// Time of the start edge (s from the start of the input).
    pub t: f64,
}

/// Time constant of the tone level trackers (bits).
const LEVEL_BITS: f64 = 24.0;
/// Grid loop gain: fast for the first transitions, then slow.
const LOOP_FAST: f64 = 0.25;
const LOOP_SLOW: f64 = 0.03;
const LOOP_FAST_N: u32 = 40;
/// Decision level that confirms a transition for the grid loop.
const SWING: f32 = 0.5;
/// Grid samples kept for framing.
const GRID_KEEP: usize = 64;
/// Weight of the learned start parity against the sample fit.
const PRIOR_WEIGHT: f32 = 3.0;
/// Learning rate of the start parity.
const GAP_RATE: f32 = 0.05;
/// Start-to-start distance (half bits) still counted as continuous traffic
/// (stop bits up to 2).
const CONTINUOUS_HALVES: u64 = 16;

pub struct Demod {
    fs: f64,
    bit: f64,
    half: f64,
    rot: [Rot; 2],
    filt: [Boxcar; 2],
    /// Key-down and key-up amplitude of each tone.
    on: [f32; 2],
    off: [f32; 2],
    /// Mark is the upper tone unless reversed.
    reverse: bool,
    n: u64,
    prev_d: f32,
    /// Time of the next grid point and its index.
    next_g: f64,
    gidx: u64,
    crossings: u32,
    /// Last full side of the decision (+1, -1, 0 at the start) and the
    /// zero crossings since then (sum of times, count).
    side: i8,
    /// Characters without stop bit just before (0 or 1).
    unframed_run: u8,
    zc_sum: f64,
    zc_n: u32,
    /// Recent grid samples (index, decision).
    grid: VecDeque<(u64, f32)>,
    /// End of the previous start bit (grid index) and how often the
    /// start-to-start distance was odd in continuous traffic.
    last_s: Option<u64>,
    gap_odd: f32,
    /// Framing: first grid index where a start bit may end.
    hunt_from: u64,
    pub chars: Vec<RxChar>,
}

impl Demod {
    pub fn new(fs: f64, f_lo: f64, f_hi: f64, baud: f64, reverse: bool) -> Self {
        let k = ((fs / baud).round() as usize).max(1);
        let bit = 1.0 / baud;
        Demod {
            fs,
            bit,
            half: 0.5 * bit,
            rot: [Rot::new(-f_lo, fs), Rot::new(-f_hi, fs)],
            filt: [Boxcar::new(k, k), Boxcar::new(k, k)],
            on: [0.0; 2],
            off: [0.0; 2],
            reverse,
            n: 0,
            prev_d: 0.0,
            next_g: 0.5 * bit,
            gidx: 0,
            crossings: 0,
            side: 0,
            unframed_run: 0,
            zc_sum: 0.0,
            zc_n: 0,
            grid: VecDeque::with_capacity(GRID_KEEP + 1),
            last_s: None,
            gap_odd: 0.5,
            hunt_from: 1,
            chars: Vec::new(),
        }
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.filt.iter().map(|b| b.heap_bytes()).sum::<usize>()
            + self.chars.capacity() * std::mem::size_of::<RxChar>()
            + self.grid.capacity() * std::mem::size_of::<(u64, f32)>()
    }

    /// Decision variable: > 0 mark, < 0 space.
    fn decision(&mut self, s: Complex32) -> f32 {
        let a = [self.filt[0].push(s * self.rot[0].next()).norm(), self.filt[1].push(s * self.rot[1].next()).norm()];
        if self.n < 4 {
            self.on = [a[0].max(a[1]), a[0].max(a[1])];
            self.off = [0.0, 0.0];
        }
        let norm = |i: usize, a: f32, on: &[f32; 2], off: &[f32; 2]| (a - off[i]) / (on[i] - off[i]).max(1e-12);
        let x0 = norm(0, a[0], &self.on, &self.off);
        let x1 = norm(1, a[1], &self.on, &self.off);
        // Each tone votes around the middle of its own key range, weighted
        // by how wide that range is: with equal tones this is x1 - x0; when
        // one tone fades its range shrinks to the noise and the decision
        // falls to the other tone alone, keyed on and off around its middle.
        let span = [self.on[0] - self.off[0], self.on[1] - self.off[1]];
        let top = span[0].max(span[1]).max(1e-12);
        let d = (span[1] / top) * (x1 - 0.5) - (span[0] / top) * (x0 - 0.5);
        let up = d >= 0.0;
        let ta = 1.0 / (LEVEL_BITS * self.bit * self.fs) as f32;
        let (hi, lo) = if up { (1, 0) } else { (0, 1) };
        self.on[hi] += ta * (a[hi] - self.on[hi]);
        self.off[lo] += ta * (a[lo] - self.off[lo]);
        for i in 0..2 {
            if self.off[i] > self.on[i] {
                self.off[i] = self.on[i];
            }
        }
        if self.reverse {
            -d
        } else {
            d
        }
    }

    pub fn process(&mut self, x: &[Complex32]) {
        for &s in x {
            let d = self.decision(s);
            self.n += 1;
            let t = self.n as f64 / self.fs;
            // A transition of the one-bit matched filters crosses zero on a
            // grid point: the distance to the nearest one steers the grid.
            // Only full swings count (from below -SWING to above +SWING or
            // back), at the mean of the zero crossings in between: noise
            // chatter around zero and the half swings left while one tone
            // is faded do not move the grid, which then coasts.
            if (self.prev_d > 0.0) != (d > 0.0) && self.n > 1 {
                let frac = self.prev_d / (self.prev_d - d);
                self.zc_sum += t - (1.0 - frac as f64) / self.fs;
                self.zc_n += 1;
            }
            let side = if d > SWING {
                1
            } else if d < -SWING {
                -1
            } else {
                0
            };
            if side != 0 && side != self.side {
                if self.side != 0 && self.zc_n > 0 {
                    let tc = self.zc_sum / self.zc_n as f64;
                    let m = ((tc - self.next_g) / self.half).round();
                    let e = tc - (self.next_g + m * self.half);
                    self.crossings = self.crossings.saturating_add(1);
                    let mu = if self.crossings < LOOP_FAST_N { LOOP_FAST } else { LOOP_SLOW };
                    self.next_g += mu * e;
                }
                self.side = side;
                self.zc_sum = 0.0;
                self.zc_n = 0;
            }
            while t >= self.next_g {
                self.grid.push_back((self.gidx, d));
                if self.grid.len() > GRID_KEEP {
                    self.grid.pop_front();
                }
                self.gidx += 1;
                self.next_g += self.half;
                self.frame();
            }
            self.prev_d = d;
        }
    }

    fn at(&self, g: u64) -> Option<f32> {
        let first = self.grid.front()?.0;
        if g < first {
            return None;
        }
        self.grid.get((g - first) as usize).map(|v| v.1)
    }

    /// Framing on the grid: a start bit ends at the first space sample after
    /// the hunt point or one half bit later, whichever fits a whole
    /// character better.
    fn frame(&mut self) {
        loop {
            let last = self.gidx - 1;
            let first = self.grid.front().map_or(0, |v| v.0);
            let mut g = self.hunt_from.max(first);
            while g <= last && self.at(g).is_some_and(|v| v >= 0.0) {
                g += 1;
            }
            if g > last {
                self.hunt_from = g;
                return;
            }
            // Need both candidate characters (g and one half bit later).
            if g + 13 > last {
                self.hunt_from = g;
                return;
            }
            // The first space sample is either the end of the start bit or
            // the middle of the start edge. At the right alignment every
            // sample is a whole bit (|d| near 1); half a bit off, the samples
            // fall on the transitions (near 0). Take the better fit.
            //
            // In continuous traffic the sender's clock also predicts it: the
            // next start edge follows the previous one by a whole number of
            // half bits set by the stop length, so its parity is learned
            // (slowly, from characters that follow each other directly) and
            // weighs in as a prior.
            let prior = |c: u64| -> f32 {
                match self.last_s {
                    Some(ls) if g + 1 - ls <= CONTINUOUS_HALVES => {
                        let odd = (c - ls) % 2 == 1;
                        let p = PRIOR_WEIGHT * (2.0 * self.gap_odd - 1.0);
                        if odd {
                            p
                        } else {
                            -p
                        }
                    }
                    _ => 0.0,
                }
            };
            let fit = |s: u64| -> f32 {
                let v = |k: u64| self.at(s + k).unwrap_or(0.0);
                -v(0) + v(12) + (1..6).map(|k| v(2 * k).abs()).sum::<f32>() + prior(s)
            };
            let s = if fit(g + 1) > fit(g) { g + 1 } else { g };
            let v = |k: u64| self.at(s + k).unwrap_or(0.0);
            let bits = [v(0), v(2), v(4), v(6), v(8), v(10), v(12)];
            let mut code = 0u8;
            for b in 0..5 {
                if bits[1 + b] > 0.0 {
                    code |= 1 << b;
                }
            }
            let margin = bits.iter().fold(1.0f32, |m, b| m.min(b.abs()));
            // Start edge two half bits before the end of the start bit.
            let t_edge = (s as f64 - 2.0) * self.half + (self.next_g - (self.gidx as f64) * self.half);
            if bits[6] <= 0.0 {
                // No stop bit: reported unframed (the framing gate counts
                // it). One alone is taken as a noisy stop bit; a second in a
                // row means the reader slipped onto data bits, and the hunt
                // starts again from the next sample instead of after this
                // character, so it falls back on the real start edges.
                self.chars.push(RxChar { code, framed: false, margin: margin.min(1.0), t: t_edge });
                if self.unframed_run > 0 {
                    self.unframed_run = 0;
                    self.hunt_from = g + 1;
                } else {
                    self.unframed_run = 1;
                    self.hunt_from = s + 13;
                }
                continue;
            }
            self.unframed_run = 0;
            if let Some(ls) = self.last_s {
                if s - ls <= CONTINUOUS_HALVES {
                    let odd = if (s - ls) % 2 == 1 { 1.0 } else { 0.0 };
                    self.gap_odd += GAP_RATE * (odd - self.gap_odd);
                }
            }
            self.last_s = Some(s);
            self.chars.push(RxChar { code, framed: bits[0] < 0.0, margin: margin.min(1.0), t: t_edge });
            // The next start bit ends at s + 14 at the earliest (one stop
            // bit); the middle of its edge can be at s + 13.
            self.hunt_from = s + 13;
        }
    }
}

/// Shows characters only while the framing is good.
pub struct Framer {
    pub shift: Shift,
    window: Vec<bool>,
    pending: Vec<RxChar>,
    showing: bool,
    pub shown: usize,
    pub received: usize,
    pub framed: usize,
}

/// Characters looked at by the framing gate and how many must be framed.
const GATE_WINDOW: usize = 12;
const GATE_GOOD: usize = 10;
/// A character counts as framed only with this margin.
const MIN_MARGIN: f32 = 0.15;

impl Framer {
    pub fn new(usos: bool) -> Self {
        Framer { shift: Shift { figures: false, usos }, window: Vec::new(), pending: Vec::new(), showing: false, shown: 0, received: 0, framed: 0 }
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.window.capacity() + self.pending.capacity() * std::mem::size_of::<RxChar>()
    }

    pub fn showing(&self) -> bool {
        self.showing
    }

    /// Share of framed characters in the gate window.
    pub fn quality(&self) -> f32 {
        if self.window.is_empty() {
            0.0
        } else {
            self.window.iter().filter(|&&g| g).count() as f32 / self.window.len() as f32
        }
    }

    /// Feeds one character; the codes shown are also appended to `codes`.
    pub fn feed(&mut self, c: RxChar, out: &mut String, mut codes: Option<&mut Vec<u8>>) {
        let good = c.framed && c.margin >= MIN_MARGIN;
        self.received += 1;
        self.framed += good as usize;
        self.window.push(good);
        if self.window.len() > GATE_WINDOW {
            self.window.remove(0);
        }
        self.pending.push(c);
        if self.pending.len() > GATE_WINDOW {
            self.pending.remove(0);
        }
        let ok = self.window.len() == GATE_WINDOW && self.window.iter().filter(|&&g| g).count() >= GATE_GOOD;
        if ok {
            if !self.showing && !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            self.showing = true;
            let pend = std::mem::take(&mut self.pending);
            for p in pend {
                if let Some(v) = codes.as_mut() {
                    v.push(p.code);
                }
                if let Some(t) = self.shift.feed(p.code) {
                    out.push_str(t);
                    self.shown += 1;
                }
            }
        } else {
            if self.showing {
                out.push('\n');
            }
            self.showing = false;
        }
    }
}
