//! The phasing lines before a chart: 25 ms white, 475 ms black, 60 times.
//! Their pulses give where a line starts, the line clock and the tuning
//! error.

use super::detect::{self, bins, hz, Tape, BINS, BLACK_HZ, WHITE_HZ};
use super::grid::WIDE_PPM;
use super::{LINE_S, PHASING_LINES, PULSE_S};

/// A phasing line's white is at least this far above its black, Hz.
const STEP_HZ: f64 = 500.0;
/// A pulse's edges are searched this far from where they should be, ms, and
/// its width may be this much off.
const SEARCH_MS: f64 = 12.0;
const WIDTH_TOL_MS: f64 = 3.0;
/// Lines of the first search after a start tone, and without one.
const FIND_LINES: usize = 10;
const FIND_FEW: usize = 6;
/// Fewer phasing lines than this are not phasing.
const LEAST: usize = 8;
/// Given up after this many lines in a row that are not phasing lines (the
/// signal went before [`LEAST`] of them), or this many in all: until then
/// the tape keeps everything.
const LOST_LINES: usize = 20;
const MOST: usize = 600;

pub struct Phasing {
    /// The end of the start tone, or where the search began, samples.
    pub from: f64,
    /// After a start tone (then the lines are counted from it).
    toned: bool,
    /// Start of the first line, samples.
    first: Option<f64>,
    /// Per line: it is a phasing line, and its pulse's centre, samples.
    lines: Vec<(bool, Option<f64>)>,
    /// Line clock seen so far.
    ppm: f64,
    /// Tuning error of each line, Hz.
    tuning: Vec<f64>,
}

impl Phasing {
    pub fn new(from: f64, toned: bool) -> Phasing {
        Phasing { from, toned, first: None, lines: Vec::new(), ppm: 0.0, tuning: Vec::new() }
    }

    pub fn found(&self) -> bool {
        self.first.is_some()
    }

    /// The pulses in what the tape has up to `end`: in the first lines, or
    /// in the last (counted from `from` all the same).
    pub fn search(&mut self, tape: &Tape, end: f64, p0: f64, rate: f64) -> bool {
        let need = (FIND_LINES + 1) as f64 * p0;
        if end - self.from < need {
            return false;
        }
        if self.find(tape, FIND_LINES, p0, rate) {
            return true;
        }
        let from = std::mem::replace(&mut self.from, end - need);
        let ok = self.find(tape, FIND_LINES, p0, rate);
        self.from = from;
        if let (true, Some(f)) = (ok, self.first) {
            self.first = Some(f - ((f - from) / p0).round() * p0);
        }
        ok
    }

    /// Phasing lines at the end of the tape whose start tone was missed.
    pub fn under_way(tape: &Tape, p0: f64, rate: f64) -> Option<Phasing> {
        let mut ph = Phasing::new(tape.end() as f64 - (FIND_FEW as f64 + 0.1) * p0, false);
        ph.find(tape, FIND_FEW, p0, rate).then_some(ph)
    }

    /// The pulse in the `n` lines from `from`.
    fn find(&mut self, tape: &Tape, n: usize, p0: f64, rate: f64) -> bool {
        let x = bins(tape, self.from, rate, n * BINS);
        let mut fold: Vec<f32> = (0..BINS).map(|c| (0..n).map(|l| x[l * BINS + c]).sum::<f32>() / n as f32).collect();
        let w = (PULSE_S / LINE_S * BINS as f64) as usize;
        fold.extend_from_within(..w);
        let mean = |c: usize| fold[c..c + w].iter().sum::<f32>() / w as f32;
        let Some((at, up)) = (0..BINS).map(|c| (c, mean(c))).max_by(|a, b| a.1.total_cmp(&b.1)) else { return false };
        let rest: Vec<f32> = (w + 4..BINS - 4).map(|k| fold[(at + k) % BINS]).collect();
        let low = rest.iter().sum::<f32>() / rest.len() as f32;
        let black = rest.iter().all(|v| *v < low + 0.35 * (up - low));
        if !black || ((up - low) as f64) < STEP_HZ {
            return false;
        }
        let mut f = self.from + at as f64 * p0 / BINS as f64;
        // Right after the start tone the first line starts at `from`.
        if self.toned && f - self.from > p0 / 2.0 {
            f -= p0;
        }
        self.first = Some(f);
        true
    }

    /// Takes the lines the tape has by now; once they are over, how many
    /// phasing lines there were.
    pub fn follow(&mut self, tape: &Tape, p0: f64, rate: f64) -> Option<usize> {
        let ms = rate / 1000.0;
        loop {
            let k = self.lines.len();
            let s = self.first? + k as f64 * p0 * (1.0 + self.ppm * 1e-6);
            if s + p0 + 20.0 * ms > tape.end() as f64 {
                return None;
            }
            let line = self.look(tape, s, ms);
            self.lines.push(line);
            // The next lines are looked for with the clock seen so far.
            if k >= 15 && k % 8 == 7 {
                if let Some((i, centre, ppm)) = self.fit(p0) {
                    self.first = Some(centre - PULSE_S / 2.0 * rate - i * p0 * (1.0 + ppm * 1e-6));
                    self.ppm = ppm;
                }
            }
            // Over: two lines that are not phasing lines, after some that
            // were.
            let over = k >= 1 && !self.lines[k].0 && !self.lines[k - 1].0;
            if over && self.lines.iter().filter(|l| l.0).count() >= LEAST {
                let n = self.lines.iter().rposition(|l| l.0).map_or(0, |i| i + 1);
                // The chart's own first lines may be black like them.
                let nominal = self.toned && (PHASING_LINES - 3..=PHASING_LINES + 7).contains(&n);
                return Some(if nominal { PHASING_LINES } else { n });
            }
        }
    }

    /// Followed in vain: the chart will not come from here.
    pub fn lost(&self) -> bool {
        let n = self.lines.len();
        n >= MOST || (n >= LOST_LINES && self.lines[n - LOST_LINES..].iter().all(|l| !l.0))
    }

    /// The line expected from `s`: is it a phasing line, and its pulse's
    /// centre.
    fn look(&mut self, tape: &Tape, s: f64, ms: f64) -> (bool, Option<f64>) {
        let mean = |a: f64, b: f64| tape.mean(s + a * ms, s + b * ms).map_or(BLACK_HZ, |c| hz(c as f64));
        let (up, low) = (mean(7.0, 18.0), mean(60.0, 440.0));
        let mid = (up + low) / 2.0;
        // Black all along: few 5 ms stretches above the middle.
        let above = (0..76).filter(|j| mean(60.0 + *j as f64 * 5.0, 65.0 + *j as f64 * 5.0) > mid).count();
        if up - low < STEP_HZ || above > 3 {
            return (false, None);
        }
        self.tuning.push((up - WHITE_HZ + low - BLACK_HZ) / 2.0);
        // The pulse's edges at half height, the nearest to where they
        // should be.
        let m = (mid - detect::TAPE_LO) / detect::TAPE_STEP;
        let cross = |at: f64, rising: bool| {
            const D: f64 = 0.25;
            let v = |t: f64| tape.boxed(s + (t - 0.8) * ms, s + (t + 0.8) * ms) as f64;
            let mut best: Option<f64> = None;
            let mut t = at - SEARCH_MS;
            let mut a = v(t);
            while t < at + SEARCH_MS {
                let b = v(t + D);
                if (rising && a < m && b >= m) || (!rising && a >= m && b < m) {
                    let x = t + D * (m - a) / (b - a);
                    if best.is_none_or(|y| (x - at).abs() < (y - at).abs()) {
                        best = Some(x);
                    }
                }
                a = b;
                t += D;
            }
            best
        };
        let centre = match (cross(0.0, true), cross(PULSE_S * 1000.0, false)) {
            (Some(a), Some(b)) if (b - a - PULSE_S * 1000.0).abs() <= WIDTH_TOL_MS => Some(s + (a + b) / 2.0 * ms),
            _ => None,
        };
        (true, centre)
    }

    /// The tuning error, Hz.
    pub fn tuning_hz(&self) -> f64 {
        let mut t = self.tuning.clone();
        t.sort_by(f64::total_cmp);
        t.get(t.len() / 2).copied().unwrap_or(0.0)
    }

    /// The pulses' centres on a straight line: (mean line, the centre
    /// there, clock error in ppm).
    pub fn fit(&self, p0: f64) -> Option<(f64, f64, f64)> {
        let mut pts: Vec<(f64, f64)> = self.lines.iter().enumerate().filter_map(|(i, l)| l.1.map(|c| (i as f64, c - i as f64 * p0))).collect();
        let mut best = None;
        for _ in 0..4 {
            let n = pts.len() as f64;
            if n < 6.0 {
                break;
            }
            let (mi, mt) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
            let sii = pts.iter().map(|p| (p.0 - mi).powi(2)).sum::<f64>();
            let slope = pts.iter().map(|p| (p.0 - mi) * (p.1 - mt)).sum::<f64>() / sii.max(1e-9);
            best = Some((mi, mt + mi * p0, slope / p0 * 1e6));
            let off = |p: &(f64, f64)| (p.1 - mt - slope * (p.0 - mi)).abs();
            let mut res: Vec<f64> = pts.iter().map(off).collect();
            res.sort_by(f64::total_cmp);
            let lim = 4.0 * res[res.len() / 2].max(0.05);
            let before = pts.len();
            pts.retain(|p| off(p) <= lim);
            if pts.len() == before {
                break;
            }
        }
        best.filter(|b| b.2.abs() <= 2.0 * WIDE_PPM)
    }
}
