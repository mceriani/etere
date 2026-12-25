//! What the weather-fax decoder looks for in the tone's frequency: the tape
//! that holds it, the start and stop tones (black and white alternating at
//! 300 and 450 Hz), the 2 lines per second structure of a chart, and the
//! tuning error from the frequencies used.

/// The tape holds frequencies as one byte: `TAPE_LO + code * TAPE_STEP` Hz
/// (1500 to 2300 Hz with [`MAX_TUNING_HZ`] of tuning error either way).
pub const TAPE_LO: f64 = 1240.0;
pub const TAPE_STEP: f64 = 5.2;
/// Largest tuning error looked for, Hz.
pub const MAX_TUNING_HZ: f64 = 250.0;
/// Black and white, Hz, and how far apart they are.
pub const BLACK_HZ: f64 = 1500.0;
pub const WHITE_HZ: f64 = 2300.0;
pub const SPAN_HZ: f64 = WHITE_HZ - BLACK_HZ;
/// The tape grows by this much at a time (never doubled: a long chart is
/// several MB).
const GROW: usize = 256 * 1024;

pub fn code(hz: f64) -> u8 {
    ((hz - TAPE_LO) / TAPE_STEP).round().clamp(0.0, 255.0) as u8
}

pub fn hz(code: f64) -> f64 {
    TAPE_LO + code * TAPE_STEP
}

/// The instantaneous frequency of every sample, from sample `base` on.
#[derive(Default)]
pub struct Tape {
    codes: Vec<u8>,
    base: u64,
}

impl Tape {
    pub fn push(&mut self, c: u8) {
        if self.codes.len() == self.codes.capacity() {
            self.codes.reserve_exact(GROW);
        }
        self.codes.push(c);
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn end(&self) -> u64 {
        self.base + self.codes.len() as u64
    }

    /// Everything before sample `n` goes.
    pub fn drop_before(&mut self, n: u64) {
        let k = (n.saturating_sub(self.base) as usize).min(self.codes.len());
        self.codes.drain(..k);
        self.base += k as u64;
        if self.codes.capacity() > self.codes.len() + 3 * GROW {
            self.codes.shrink_to(self.codes.len() + GROW);
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.codes.capacity()
    }

    /// The samples from `a` to `b` (what the tape still has of them).
    pub fn slice(&self, a: u64, b: u64) -> &[u8] {
        let n = self.codes.len();
        let i = (a.saturating_sub(self.base) as usize).min(n);
        let j = (b.saturating_sub(self.base) as usize).clamp(i, n);
        &self.codes[i..j]
    }

    /// Mean code of the samples between the times `a` and `b` (rounded to
    /// samples, at least one); nothing outside the tape.
    pub fn mean(&self, a: f64, b: f64) -> Option<f32> {
        let i = a.round();
        if i < self.base as f64 {
            return None;
        }
        let i = i as u64;
        let j = (b.round() as u64).max(i + 1);
        if j > self.end() {
            return None;
        }
        let s = self.slice(i, j);
        Some(s.iter().map(|&c| c as u32).sum::<u32>() as f32 / s.len() as f32)
    }

    /// Mean code over `[a, b)` in time, the samples at its ends weighed by
    /// their share (sample `i` lasts from `i - 0.5` to `i + 0.5`); outside
    /// the tape its nearest sample.
    pub fn boxed(&self, a: f64, b: f64) -> f32 {
        let last = self.codes.len() as i64 - 1;
        if last < 0 {
            return 0.0;
        }
        let (a, b) = (a + 0.5 - self.base as f64, b + 0.5 - self.base as f64);
        let at = |i: i64| self.codes[i.clamp(0, last) as usize] as f32;
        let (i0, i1) = (a.floor() as i64, b.floor() as i64);
        if i0 == i1 {
            return at(i0);
        }
        let mut s = at(i0) * (i0 as f64 + 1.0 - a) as f32 + at(i1) * (b - i1 as f64) as f32;
        for i in i0 + 1..i1 {
            s += at(i);
        }
        s / (b - a) as f32
    }
}

/// Start and stop tone, Hz.
pub const START_HZ: f64 = 300.0;
pub const STOP_HZ: f64 = 450.0;
/// A block is one of the tones when this share of its variance is at the
/// tone's frequency (a clean square wave has 0.81 there), with this
/// amplitude (509 Hz sent).
const TONE_SHARE: f64 = 0.45;
const TONE_AMPL_HZ: f64 = 230.0;

/// Tells the two tones in blocks of a fixed length.
pub struct ToneMeter {
    /// cos and sin of the two tones over a block.
    tables: [Vec<(f32, f32)>; 2],
}

impl ToneMeter {
    pub fn new(rate: f64, block: usize) -> ToneMeter {
        let table = |f: f64| {
            (0..block)
                .map(|i| {
                    let a = 2.0 * std::f64::consts::PI * f * i as f64 / rate;
                    (a.cos() as f32, a.sin() as f32)
                })
                .collect()
        };
        ToneMeter { tables: [table(START_HZ), table(STOP_HZ)] }
    }

    pub fn heap_bytes(&self) -> usize {
        self.tables.iter().map(|t| t.capacity() * 8).sum()
    }

    /// (start tone, stop tone) in one block of codes.
    pub fn look(&self, x: &[u8]) -> (bool, bool) {
        let n = x.len() as f64;
        let mean = x.iter().map(|&c| c as u32).sum::<u32>() as f32 / n as f32;
        let var = x.iter().map(|&c| (c as f32 - mean).powi(2)).sum::<f32>() as f64;
        let is = |t: &[(f32, f32)]| {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for (&c, &(co, si)) in x.iter().zip(t) {
                let v = c as f32 - mean;
                re += v * co;
                im += v * si;
            }
            let p = (re * re + im * im) as f64;
            2.0 * p.sqrt() / n * TAPE_STEP >= TONE_AMPL_HZ && 2.0 * p >= TONE_SHARE * n * var
        };
        (is(&self.tables[0]), is(&self.tables[1]))
    }
}

/// A tone counts after this many blocks (0.1 s each) with it, seven in ten
/// at least; it is over after `TONE_GAP` blocks without it.
const TONE_BLOCKS: u64 = 15;
const TONE_GAP: u64 = 3;

/// One tone followed over the blocks.
#[derive(Default)]
pub struct ToneRun {
    start: u64,
    last: u64,
    count: u64,
    on: bool,
}

/// What a block did to a [`ToneRun`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToneStep {
    Nothing,
    /// Heard for long enough (every block from then on); its first block.
    On(u64),
    /// Over; its first block and the one after its last.
    Over(u64, u64),
}

impl ToneRun {
    pub fn step(&mut self, block: u64, heard: bool) -> ToneStep {
        if heard {
            if self.count == 0 {
                self.start = block;
            }
            self.last = block;
            self.count += 1;
            self.on |= self.count >= TONE_BLOCKS && self.count * 10 >= (block - self.start + 1) * 7;
        } else if self.count > 0 && block - self.last >= TONE_GAP {
            let r = if self.on { ToneStep::Over(self.start, self.last + 1) } else { ToneStep::Nothing };
            *self = ToneRun::default();
            return r;
        }
        if self.on {
            ToneStep::On(self.start)
        } else {
            ToneStep::Nothing
        }
    }
}

/// Bins of the structure measure per line (2 ms each).
pub const BINS: usize = 250;
/// Slow changes are taken off over this many bins either way.
const SMOOTH: usize = 12;
/// The peak at one line must be the highest within this many bins of it,
/// and be there to one bin.
const NEAR: usize = 12;
/// Shorter lags looked at (bins): anything periodic there too is not a
/// chart.
const SHORT: std::ops::RangeInclusive<usize> = 20..=225;

/// How much a stretch of signal looks like fax lines.
#[derive(Clone, Copy, Debug, Default)]
pub struct Structure {
    /// Correlation of each line with the next.
    pub line: f32,
    /// The largest at shorter lags.
    pub short: f32,
    /// The peak is at 0.5 s to one bin.
    pub sharp: bool,
    /// Spread of the frequency (slow changes taken off), Hz.
    pub rms_hz: f32,
}

impl Structure {
    /// Two lines a second, at least this similar.
    pub fn is_fax(&self, least: f32) -> bool {
        self.line >= least && self.sharp && self.short <= 0.6 * self.line && self.rms_hz >= 25.0
    }
}

/// Means of 2 ms, in Hz, from the time `from`.
pub fn bins(tape: &Tape, from: f64, rate: f64, n: usize) -> Vec<f32> {
    let w = rate * 0.5 / BINS as f64;
    (0..n).map(|k| tape.mean(from + k as f64 * w, from + (k + 1) as f64 * w).map_or(0.0, |c| hz(c as f64) as f32)).collect()
}

/// The slow part (100 ms and longer) taken off.
pub fn highpass(x: &[f32]) -> Vec<f32> {
    let mut sum = Vec::with_capacity(x.len() + 1);
    let mut a = 0.0f64;
    sum.push(0.0);
    for v in x {
        a += *v as f64;
        sum.push(a);
    }
    (0..x.len())
        .map(|i| {
            let (lo, hi) = (i.saturating_sub(SMOOTH), (i + SMOOTH + 1).min(x.len()));
            x[i] - ((sum[hi] - sum[lo]) / (hi - lo) as f64) as f32
        })
        .collect()
}

/// Correlation coefficient of two stretches of the same length.
pub fn alike(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0f32, 1e-6f32, 1e-6f32);
    for (x, y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

/// [`Structure`] of high-passed bins; the lags beside the line are looked
/// at only when the line's own correlation reaches `least`.
pub fn structure(x: &[f32], least: f32) -> Structure {
    let n = x.len();
    let mut s = Structure::default();
    if n < 3 * BINS {
        return s;
    }
    s.rms_hz = (x.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
    let r = |lag: usize| alike(&x[..n - lag], &x[lag..]);
    let near = (BINS - 1..=BINS + 1).map(r).fold(f32::MIN, f32::max);
    s.line = near;
    if near < least {
        return s;
    }
    s.sharp = (BINS - NEAR..BINS - 1).chain(BINS + 2..=BINS + NEAR).all(|l| r(l) < near);
    s.short = SHORT.map(r).fold(0.0, f32::max);
    s
}

/// The tuning error from how often each code was seen: the offset at which
/// black and white are the frequencies most used.
pub fn tuning_from(hist: &[u32; 256]) -> Option<f64> {
    let total: u32 = hist.iter().sum();
    if total < 1000 {
        return None;
    }
    let near = |f: f64, half: f64| {
        let (a, b) = (code(f - half) as usize, code(f + half) as usize);
        hist[a..=b].iter().sum::<u32>() as f64
    };
    let score = |o: f64| (near(BLACK_HZ + o, 40.0).sqrt() + near(WHITE_HZ + o, 40.0).sqrt()).powi(2);
    let n = (MAX_TUNING_HZ / 5.0) as i32;
    let best = (-n..=n).map(|k| k as f64 * 5.0).max_by(|a, b| score(*a).total_cmp(&score(*b)))?;
    // The centres of mass around the two, by the root of their weights:
    // noise pulls both towards the middle of the band, so with both there
    // its effect goes, however white the chart.
    let mass = |f: f64| {
        let (a, b) = (code(f - 60.0) as usize, code(f + 60.0) as usize);
        let (mut w, mut m) = (0.0, 0.0);
        for (i, &h) in hist.iter().enumerate().take(b + 1).skip(a) {
            w += h as f64;
            m += h as f64 * (hz(i as f64) - f);
        }
        (w, m)
    };
    let (wb, mb) = mass(BLACK_HZ + best);
    let (ww, mw) = mass(WHITE_HZ + best);
    if wb + ww < 0.2 * total as f64 {
        return None;
    }
    let (b, w) = (wb.sqrt(), ww.sqrt());
    Some(best + (b * mb / wb.max(1.0) + w * mw / ww.max(1.0)) / (b + w))
}
