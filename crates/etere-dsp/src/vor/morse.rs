//! The identifier: two to four letters in Morse on a 1020 Hz tone, about
//! seven words per minute, repeated at least every 30 seconds. Read only
//! when it is strong enough, and said only when it was read the same twice.

use super::front::TONE_RATE;
use crate::cw::morse::Alphabet;
use num_complex::Complex32;
use rustfft::FftPlanner;
use std::collections::VecDeque;

/// Signal kept, s.
const KEEP_S: usize = 80;
/// The tone is within this of 1020 Hz.
const RANGE_HZ: f64 = 30.0;
/// The keying is seen through a mean over this long, s: most of a dot.
const SMOOTH_S: f64 = 0.13;
/// The tone's phase is taken from this long on either side, s.
const PHASE_S: f64 = 2.5;
/// Nothing of the keying is this short, s.
const GLITCH_S: f64 = 0.05;
/// Length of a dot, s: 6 to 13 words per minute.
const DOT: (f64, f64) = (0.09, 0.21);
/// A tone keyed on and off holds most of its power this near its frequency;
/// speech does not.
const LINE_HZ: f64 = 8.0;
const LINE_SHARE: f32 = 0.35;

pub struct Ident {
    x: VecDeque<Complex32>,
    planner: FftPlanner<f32>,
    alphabet: Alphabet,
}

impl Ident {
    pub fn new() -> Ident {
        Ident { x: VecDeque::new(), planner: FftPlanner::new(), alphabet: Alphabet::new() }
    }

    pub fn clear(&mut self) {
        self.x.clear();
    }

    pub fn push(&mut self, tone: &[Complex32]) {
        self.x.extend(tone);
        let over = self.x.len().saturating_sub(KEEP_S * TONE_RATE as usize);
        self.x.drain(..over);
    }

    pub fn memory_bytes(&self) -> usize {
        8 * self.x.capacity()
    }

    /// The identifier read at least twice the same in the seconds kept.
    pub fn read(&mut self) -> Option<String> {
        let mut seen: Vec<(String, usize)> = Vec::new();
        for g in self.groups()? {
            match seen.iter_mut().find(|s| s.0 == g) {
                Some(s) => s.1 += 1,
                None => seen.push((g, 1)),
            }
        }
        seen.sort_by_key(|s| std::cmp::Reverse(s.1));
        let best = seen.first()?;
        let next = seen.get(1).map_or(0, |s| s.1);
        (best.1 >= 2 && best.1 > next).then(|| best.0.clone())
    }

    /// The whole groups of letters heard.
    fn groups(&mut self) -> Option<Vec<String>> {
        let n = self.x.len();
        if n < 10 * TONE_RATE as usize {
            return None;
        }
        // The tone: a line that stands out of the band around 1020 Hz.
        let m = n.next_power_of_two();
        let mut b: Vec<Complex32> = self.x.iter().copied().collect();
        b.resize(m, Complex32::default());
        self.planner.plan_fft_forward(m).process(&mut b);
        let hz = TONE_RATE / m as f64;
        let bin = |f: f64| (f / hz).round() as i64;
        let p = |k: i64| b[k.rem_euclid(m as i64) as usize].norm_sqr();
        let mut floor: Vec<f32> = (bin(38.0)..bin(49.0)).flat_map(|k| [p(k), p(-k)]).collect();
        let mid = floor.len() / 2;
        let floor = *floor.select_nth_unstable_by(mid, f32::total_cmp).1 / std::f32::consts::LN_2;
        let top = (bin(-RANGE_HZ)..=bin(RANGE_HZ)).max_by(|&a, &b| p(a).total_cmp(&p(b)))?;
        let band = |c: i64, w: f64| ((c - bin(w))..=(c + bin(w))).map(|k| p(k) - floor).sum::<f32>();
        if p(top) < 40.0 * floor || band(top, LINE_HZ) < LINE_SHARE * band(0, 45.0) {
            return None;
        }
        // The keying.
        let f = top as f64 * hz;
        let w = (SMOOTH_S * TONE_RATE).round() as usize;
        let y: Vec<Complex32> = self.x.iter().enumerate().map(|(i, v)| v * Complex32::from_polar(1.0, (-std::f64::consts::TAU * (f * i as f64 / TONE_RATE).fract()) as f32)).collect();
        let y: Vec<Complex32> = y.windows(w).map(|s| s.iter().sum::<Complex32>()).collect();
        // In phase with the tone of the seconds around: what passes through
        // its frequency (speech) has any phase.
        let far = (PHASE_S * TONE_RATE) as usize;
        let mut acc: Complex32 = y.iter().take(far).map(|v| v * v.norm()).sum();
        let env: Vec<f32> = (0..y.len())
            .map(|i| {
                if let Some(v) = y.get(i + far) {
                    acc += v * v.norm();
                }
                if i > far {
                    let v = y[i - far - 1];
                    acc -= v * v.norm();
                }
                let v = y[i] * acc.conj() / acc.norm().max(1e-20);
                v.re.max(0.0)
            })
            .collect();
        let mut sorted = env.clone();
        sorted.sort_by(f32::total_cmp);
        let q = |x: f64| sorted[(x * (sorted.len() - 1) as f64) as usize];
        // Two levels: off and on (two means).
        let (mut off, mut on) = (q(0.2), q(0.97));
        for _ in 0..12 {
            let cut = 0.5 * (off + on);
            let mean = |hi: bool| {
                let (s, c) = env.iter().filter(|v| (**v > cut) == hi).fold((0.0f32, 0u32), |a, v| (a.0 + v, a.1 + 1));
                s / c.max(1) as f32
            };
            (off, on) = (mean(false), mean(true));
        }
        if on < 3.0 * off {
            return None;
        }
        // Runs of on and off, with a little hysteresis; seconds.
        let (up, down) = (off + 0.56 * (on - off), off + 0.44 * (on - off));
        let mut runs: Vec<(bool, f64)> = Vec::new();
        let mut state = env[0] > up;
        let mut len = 0;
        for &v in &env {
            if (state && v < down) || (!state && v > up) {
                runs.push((state, len as f64 / TONE_RATE));
                state = !state;
                len = 0;
            }
            len += 1;
        }
        runs.push((state, len as f64 / TONE_RATE));
        let runs = without_glitches(&runs);
        // Groups between long silences; the first and the last run may be cut.
        let mut out = Vec::new();
        for g in runs[1.min(runs.len())..runs.len().max(2) - 1].split(|r| !r.0 && r.1 > 5.0 * DOT.0.max(self.gap(&runs))) {
            if let Some(t) = self.letters(g) {
                out.push(t);
            }
        }
        Some(out)
    }

    /// The length of a dot, from all the marks and short silences together.
    fn gap(&self, runs: &[(bool, f64)]) -> f64 {
        let steps = ((DOT.1 - DOT.0) / 0.003) as usize;
        let cost = |d: f64| {
            let (mut c, mut n) = (0.0, 0);
            for r in runs.iter().filter(|r| r.1 < 4.5 * d) {
                c += [1.0, 3.0].map(|k| (r.1 / (k * d)).ln().abs()).into_iter().fold(1.0, f64::min);
                n += 1;
            }
            if n < 4 {
                f64::INFINITY
            } else {
                // Runs left out count as badly read, but for the silences.
                (c + runs.iter().filter(|r| r.0 && r.1 >= 4.5 * d).count() as f64) / n as f64
            }
        };
        (0..=steps).map(|i| DOT.0 + 0.003 * i as f64).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).unwrap_or(DOT.0)
    }

    /// The letters of a group of runs; None if anything in it does not fit.
    fn letters(&self, g: &[(bool, f64)]) -> Option<String> {
        let first = g.iter().position(|r| r.0)?;
        let last = g.iter().rposition(|r| r.0)?;
        let g = &g[first..=last];
        let d = self.gap(g);
        let (mut bits, mut n, mut out) = (0u16, 0u8, String::new());
        let letter = |bits: &mut u16, n: &mut u8, out: &mut String| -> Option<()> {
            let t = self.alphabet.lookup(*bits, *n)?;
            if t.len() != 1 || !t.as_bytes()[0].is_ascii_uppercase() {
                return None;
            }
            out.push_str(t);
            (*bits, *n) = (0, 0);
            Some(())
        };
        for &(on, len) in g {
            let long = len > 1.9 * d;
            if len < 0.5 * d || len > 4.5 * d {
                return None;
            }
            if on {
                bits = bits << 1 | u16::from(long);
                n += 1;
                if n > 4 {
                    return None;
                }
            } else if long {
                letter(&mut bits, &mut n, &mut out)?;
            }
        }
        letter(&mut bits, &mut n, &mut out)?;
        (2..=4).contains(&out.len()).then_some(out)
    }
}

/// The runs without the shortest ones, whose neighbours become one.
fn without_glitches(runs: &[(bool, f64)]) -> Vec<(bool, f64)> {
    let mut out: Vec<(bool, f64)> = Vec::with_capacity(runs.len());
    for &(on, len) in runs {
        match out.last_mut() {
            Some(l) if len < GLITCH_S || l.0 == on => l.1 += len,
            _ => out.push((on, len)),
        }
    }
    out
}

impl Default for Ident {
    fn default() -> Self {
        Self::new()
    }
}
