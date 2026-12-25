//! From the samples of the channel and of its discriminator to the words of a
//! FLEX frame.
//!
//! **Search** (all that runs while there is no FLEX): the average over 0.8
//! bit at 1600 bit/s, five times per bit, sliced on its mean over the last
//! 32 bits, goes into five shift registers of 112 bits compared with the
//! known part of Sync 1, in both polarities. **Sync 1**: where at most
//! [`MAX_WRONG`] of the 80 bits differ, start, centre and height are
//! measured on all its 112 bits (as many above the centre as below: the
//! centre needs no other knowledge) and the speed is chosen; the frame
//! information word follows. **Frame**: read when its 1.875 s are there, in
//! one go, through a filter as narrow as the signal allows, centred on it:
//! sampling instant, height and centre are those with the smallest distance
//! of the symbols from their levels.

use super::word::{self, BITS};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use crate::pocsag::BchTable;
use num_complex::Complex32;

/// Words of one phase in a frame.
pub const WORDS: usize = 88;
/// Blocks of a frame.
pub const BLOCKS: usize = 11;
/// Seconds: start of the blocks, length of a block, of a frame.
const DATA_S: f64 = 0.115;
const BLOCK_S: f64 = 0.160;
pub const FRAME_S: f64 = 1.875;

const SYNC_BITS: usize = 112;
const RATE: f64 = 1600.0;
/// Instants examined per bit in the search.
const PHASES: usize = 5;
/// Ticks of the slicer's mean.
const MEAN: usize = 32 * PHASES;
/// Wrong bits accepted of the 80 known ones, before the exact measure.
const MAX_WRONG: u32 = 16;
/// Correlation coefficient wanted on the 112 bits.
const MIN_RHO: f64 = 0.55;
/// Nominal deviation, Hz, and the limits a sync is accepted in.
const DEV: f64 = 4800.0;
const DEV_RANGE: std::ops::Range<f64> = 2400.0..8000.0;
/// Frames read at the same time at most (two transmitters out of step).
const MAX_OPEN: usize = 3;

/// Speed and levels of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode {
    /// Symbols per second.
    pub rate: u32,
    pub levels: u32,
}

impl Mode {
    pub fn bit_rate(self) -> u32 {
        self.rate * (self.levels / 2)
    }

    /// Phases carried, as an index into "ABCD".
    pub fn phases(self) -> &'static [usize] {
        match (self.rate, self.levels) {
            (1600, 2) => &[0],
            (3200, 2) => &[0, 2],
            (1600, _) => &[0, 1],
            _ => &[0, 1, 2, 3],
        }
    }
}

/// The code of the speed in Sync 1. The last one was checked on a real
/// signal; the others are at the same distance from it and from each other.
pub const MODES: [(u16, Mode); 4] = [
    (0x870C, Mode { rate: 1600, levels: 2 }),
    (0xB068, Mode { rate: 1600, levels: 4 }),
    (0x7B18, Mode { rate: 3200, levels: 2 }),
    (0xDEA0, Mode { rate: 3200, levels: 4 }),
];

/// Sync 1, the first bit sent in bit 111: 32 alternating bits, the code
/// complemented, two fixed words, the code, a fixed word.
pub fn sync_word(code: u16) -> u128 {
    0xAAAA_AAAAu128 << 80 | (!code as u128) << 64 | 0x5939_5555u128 << 32 | (code as u128) << 16 | 0xA6C6
}

const KNOWN: u128 = 0xFFFF_FFFFu128 << 80 | 0xFFFF_FFFFu128 << 32 | 0xFFFF;

fn sign(pattern: u128, k: usize) -> f64 {
    if pattern >> (SYNC_BITS - 1 - k) & 1 != 0 { 1.0 } else { -1.0 }
}

/// A frame read. The words are `None` where the code could not correct them
/// (or the transmission ended before).
pub struct RawFrame {
    /// Start, in samples from the beginning of the stream.
    pub start: f64,
    pub mode: Mode,
    /// The frame information word, its check good.
    pub info: u32,
    /// Phases A to D; empty where the phase does not exist.
    pub words: [Vec<Option<word::Word>>; 4],
}

/// A frame begun: Sync 1 and frame information good.
struct Open {
    start: f64,
    mode: Mode,
    info: u32,
    /// +1, or -1 with the spectrum the other way round.
    sign: f64,
    centre: f64,
    dev: f64,
}

pub struct Rx {
    /// Samples per second, per bit at 1600 bit/s.
    fs: f64,
    spb: f64,
    /// The channel and its frequency (Hz) from sample `base` of the stream
    /// on; the frequency of a sample is that since the one before.
    chan: Vec<Complex32>,
    hist: Vec<f32>,
    base: u64,
    /// Next instant of the search (samples from the start) and its count.
    tick: f64,
    ticks: usize,
    regs: [u128; PHASES],
    /// The last averages, for the slicer's mean.
    recent: Vec<f32>,
    sum: f64,
    /// End of the most likely Sync 1 seen by the search, still to be
    /// measured, and its wrong bits.
    found: Option<(f64, u32)>,
    open: Vec<Open>,
    /// The narrow filter, its delay in samples, its input and output.
    narrow: FirStage,
    half: usize,
    moved: Vec<Complex32>,
    out: Vec<f32>,
    /// Running integral of the frequency of the part being measured.
    area: Vec<f64>,
    /// The same of the frequency as received, through the channel filter only.
    wide: Vec<f64>,
    bch: BchTable,
}

/// The integral of `area` (one entry per sample edge) at position `x`.
fn at(area: &[f64], x: f64) -> f64 {
    let x = x.clamp(0.0, (area.len() - 1) as f64);
    let i = (x as usize).min(area.len() - 2);
    area[i] + (area[i + 1] - area[i]) * (x - i as f64)
}

fn mean(area: &[f64], a: f64, b: f64) -> f64 {
    (at(area, b) - at(area, a)) / (b - a)
}

impl Rx {
    pub fn new(fs: f64) -> Self {
        let spb = fs / RATE;
        let n = kaiser_taps(40.0, 4_000.0 / fs) | 1;
        let mut narrow = FirStage::new(1, 4096);
        narrow.set_real_taps(&lowpass(NARROW / fs, n, 40.0));
        Rx {
            fs,
            spb,
            chan: Vec::with_capacity((0.4 * fs) as usize),
            hist: Vec::with_capacity((0.4 * fs) as usize),
            narrow,
            half: n / 2,
            moved: Vec::new(),
            out: Vec::new(),
            base: 0,
            tick: spb,
            ticks: 0,
            regs: [0; PHASES],
            recent: vec![0.0; MEAN],
            sum: 0.0,
            found: None,
            open: Vec::with_capacity(MAX_OPEN),
            area: Vec::new(),
            wide: Vec::new(),
            bch: BchTable::new(),
        }
    }

    /// Samples received.
    pub fn received(&self) -> u64 {
        self.base + self.hist.len() as u64
    }

    /// Channel samples and their frequency (Hz). `begun(start, mode)` is
    /// called at the frame information word, `done` with the whole frame.
    pub fn process(&mut self, z: &[Complex32], f: &[f32], begun: &mut dyn FnMut(f64, Mode), done: &mut dyn FnMut(RawFrame)) {
        self.chan.extend_from_slice(z);
        self.hist.extend_from_slice(f);
        let end = self.received() as f64;
        let step = self.spb / PHASES as f64;
        let len = (0.8 * self.spb).round().max(1.0) as usize;
        while self.tick <= end {
            let e = (self.tick.round() as u64 - self.base) as usize;
            let v = self.hist[e.saturating_sub(len)..e].iter().sum::<f32>() / len as f32;
            let slot = self.ticks % MEAN;
            self.sum += (v - self.recent[slot]) as f64;
            self.recent[slot] = v;
            if slot == 0 {
                // Float drift.
                self.sum = self.recent.iter().map(|&v| v as f64).sum();
            }
            let bit = v as f64 * MEAN as f64 > self.sum;
            let r = &mut self.regs[self.ticks % PHASES];
            *r = *r << 1 | bit as u128;
            let wrong = ((*r ^ sync_word(0)) & KNOWN).count_ones();
            let wrong = wrong.min(80 - wrong);
            if wrong <= MAX_WRONG && self.found.is_none_or(|f| wrong < f.1) {
                self.found = Some((self.tick + 0.1 * self.spb, wrong));
            }
            self.ticks += 1;
            self.tick += step;
            // Measured when the frame information word is there too.
            if let Some((f, _)) = self.found {
                if self.tick > f + 35.0 * self.spb {
                    self.found = None;
                    self.measure(f, begun);
                }
            }
        }
        while let Some(i) = self.open.iter().position(|o| o.start + (FRAME_S + 0.001) * self.fs <= end) {
            let o = self.open.remove(i);
            done(self.frame(&o));
        }
        self.forget();
    }

    /// The transmission is over: the frames begun are read as far as they go.
    pub fn flush(&mut self, begun: &mut dyn FnMut(f64, Mode), done: &mut dyn FnMut(RawFrame)) {
        if let Some((f, _)) = self.found.take() {
            self.measure(f, begun);
        }
        for o in std::mem::take(&mut self.open) {
            done(self.frame(&o));
        }
    }

    /// Drops the samples no longer needed.
    fn forget(&mut self) {
        let end = self.received() as f64;
        let mut from = end - (SYNC_BITS as f64 + 4.0) * self.spb;
        if let Some((f, _)) = self.found {
            from = from.min(f - (SYNC_BITS as f64 + 4.0) * self.spb);
        }
        for o in &self.open {
            from = from.min(o.start);
        }
        // The narrow filter reads some samples before.
        from -= 1.0 + self.half as f64;
        let drop = (from - self.base as f64).max(0.0) as usize;
        if drop > 0 {
            self.hist.drain(..drop);
            self.chan.drain(..drop);
            self.base += drop as u64;
        }
    }

    /// The signal between two positions of the stream through a filter as
    /// narrow as FLEX allows, `centre` Hz off, and its frequency from there
    /// limited to +-`limit` and integrated into `area` (that of the channel
    /// filter alone into `wide`); returns the position of the first edge.
    fn listen(&mut self, from: f64, to: f64, centre: f64, limit: f64) -> f64 {
        let last = self.chan.len();
        let a = ((from - self.base as f64).max(1.0) as usize).min(last);
        let b = ((to - self.base as f64).max(0.0).ceil() as usize).clamp(a, last);
        // Moved onto the centre, with the margins of the filter: what it
        // held before, and the signal it still needs.
        let (n, m) = (self.narrow.taps(), self.half);
        let first = (a - 1).saturating_sub(m);
        let turn = Complex32::from_polar(1.0, (-2.0 * std::f64::consts::PI * centre / self.fs) as f32);
        let mut w = Complex32::new(1.0, 0.0);
        self.moved.clear();
        self.moved.resize(n, Complex32::new(0.0, 0.0));
        self.moved.extend(self.chan[first..(b + m).min(last)].iter().enumerate().map(|(i, &c)| {
            let y = c * w;
            w *= turn;
            if i % 256 == 255 {
                w /= w.norm();
            }
            y
        }));
        self.moved.resize(n + b + m - first, Complex32::new(0.0, 0.0));
        self.out.clear();
        self.narrow.process_complex(&self.moved, &mut self.out);
        let filter = |i: usize| Complex32::new(self.out[2 * (n + m + i)], self.out[2 * (n + m + i) + 1]);
        let hz = self.fs / (2.0 * std::f64::consts::PI);
        self.area.clear();
        self.area.push(0.0);
        self.wide.clear();
        self.wide.push(0.0);
        let mut r = 0.0f64;
        let mut s = 0.0f64;
        let mut before = filter(a - 1 - first);
        for i in a..b {
            let y = filter(i - first);
            s += ((y * before.conj()).arg() as f64 * hz).clamp(-limit, limit);
            before = y;
            self.area.push(s);
            r += (self.hist[i] as f64 - centre).clamp(-limit, limit);
            self.wide.push(r);
        }
        if self.area.len() < 2 {
            self.area.push(0.0);
            self.wide.push(0.0);
        }
        self.base as f64 + a as f64
    }

    /// The exact measure of a Sync 1 that ends about at `end`, and the frame
    /// information word after it.
    fn measure(&mut self, end: f64, begun: &mut dyn FnMut(f64, Mode)) {
        let spb = self.spb;
        let start = end - SYNC_BITS as f64 * spb;
        if start < self.base as f64 || self.open.len() >= MAX_OPEN || self.open.iter().any(|o| (o.start - start).abs() < 20.0 * spb) {
            return;
        }
        let (from, to) = (start - 2.0 * spb, end + 34.0 * spb);
        let at = |x: f64| ((x - self.base as f64).max(0.0) as usize).min(self.hist.len());
        let sync = &self.hist[at(start)..at(end)];
        let rough = sync.iter().map(|&v| v as f64).sum::<f64>() / sync.len().max(1) as f64;
        let first = self.listen(from, to, rough, 1.6 * DEV);
        let area = &self.area;
        let start = start - first;
        // Correlation of whole-bit means with the known bits: a peak, not a
        // plateau, so the start is well defined.
        let known: Vec<(f64, f64)> = (0..SYNC_BITS).filter(|k| KNOWN >> (SYNC_BITS - 1 - k) & 1 != 0).map(|k| (k as f64 * spb, sign(sync_word(0), k))).collect();
        let corr = |t: f64| known.iter().map(|&(o, s)| s * mean(area, t + o, t + o + spb)).sum::<f64>();
        let mut best = (start, 0.0f64);
        for i in -12..=12 {
            let t = start + i as f64 * spb / 8.0;
            let c = corr(t);
            if c.abs() > best.1.abs() {
                best = (t, c);
            }
        }
        let sg = best.1.signum();
        // The two sides of the peak balanced.
        let side = 0.35 * spb;
        let (mut a, mut b) = (best.0 - 0.3 * spb, best.0 + 0.3 * spb);
        for _ in 0..14 {
            let m = 0.5 * (a + b);
            if sg * (corr(m + side) - corr(m - side)) > 0.0 {
                a = m;
            } else {
                b = m;
            }
        }
        let t = 0.5 * (a + b);
        let v: Vec<f64> = (0..SYNC_BITS).map(|k| sg * mean(area, t + k as f64 * spb, t + (k + 1) as f64 * spb)).collect();
        let Some((code, mode)) = MODES.into_iter().max_by(|x, y| {
            let c = |code: u16| v.iter().enumerate().map(|(k, v)| v * sign(sync_word(code), k)).sum::<f64>();
            c(x.0).total_cmp(&c(y.0))
        }) else {
            return;
        };
        let pattern = sync_word(code);
        let m = v.iter().sum::<f64>() / SYNC_BITS as f64;
        let c: f64 = v.iter().enumerate().map(|(k, v)| v * sign(pattern, k)).sum();
        let e: f64 = v.iter().map(|v| (v - m) * (v - m)).sum();
        if c < MIN_RHO * (SYNC_BITS as f64 * e).sqrt() {
            return;
        }
        // Centre and height in the middle of the bits.
        let (mut hi, mut lo) = (0.0, 0.0);
        let mid = |k: usize| sg * mean(area, t + (k as f64 + 0.15) * spb, t + (k as f64 + 0.85) * spb);
        for k in 0..SYNC_BITS {
            if sign(pattern, k) > 0.0 { hi += mid(k) } else { lo += mid(k) }
        }
        let half = SYNC_BITS as f64 / 2.0;
        let (centre, dev) = (0.5 * (hi + lo) / half, 0.5 * (hi - lo) / half);
        if !DEV_RANGE.contains(&dev) {
            return;
        }
        let noise = ((0..SYNC_BITS).map(|k| ((mid(k) - centre) / dev - sign(pattern, k)).powi(2)).sum::<f64>() / SYNC_BITS as f64).max(0.003);
        let llr: [f32; BITS] = std::array::from_fn(|k| (2.0 * (mid(SYNC_BITS + k) - centre) / dev / noise) as f32);
        let Some(info) = word::read(&self.bch, &llr).filter(|w| word::check4(w.data)) else { return };
        let start = first + t;
        begun(start, mode);
        self.open.push(Open { start, mode, info: info.data, sign: sg, centre: rough + sg * centre, dev });
    }

    /// The words of a frame whose samples are there (as far as they go).
    fn frame(&mut self, o: &Open) -> RawFrame {
        let mut out = RawFrame { start: o.start, mode: o.mode, info: o.info, words: Default::default() };
        let sps = self.fs / o.mode.rate as f64;
        let per_block = (o.mode.rate as f64 * BLOCK_S).round() as usize;
        let blocks = (((self.received() as f64 - o.start) / self.fs - DATA_S + 0.002) / BLOCK_S).floor().clamp(0.0, BLOCKS as f64) as usize;
        for &p in o.mode.phases() {
            out.words[p].reserve_exact(WORDS);
        }
        if blocks > 0 {
            let first = self.listen(o.start, o.start + (FRAME_S + 0.001) * self.fs, o.centre, LIMIT * o.dev);
            let t0 = o.start - first + DATA_S * self.fs;
            // Symbols of a range, read `d0` samples late at its start and
            // `d1` at its end.
            let symbols = |s: &mut Vec<f32>, area: &[f64], range: std::ops::Range<usize>, d0: f64, d1: f64| {
                s.clear();
                let (from, n) = (range.start, range.len() as f64);
                for i in range {
                    let c = t0 + (i as f64 + 0.5) * sps + d0 + (d1 - d0) * (i - from) as f64 / n;
                    s.push((o.sign * mean(area, c - 0.5 * WIDTH * sps, c + 0.5 * WIDTH * sps) / o.dev) as f32);
                }
            };
            // The sampling instant along the frame: a line through those of
            // the blocks, each worth what it stands out, held by the start
            // measured on Sync 1 and by the drift a clock can have.
            let mut s = Vec::with_capacity(per_block);
            let mut again = Vec::with_capacity(per_block);
            let (mut w0, mut w1, mut w2, mut y0, mut y1) = (1.0 / START_SD.powi(2), 0.0, 1.0 / DRIFT_SD.powi(2), 0.0, 0.0);
            for b in 0..blocks {
                let range = b * per_block..(b + 1) * per_block;
                let r: [f64; STEPS] = std::array::from_fn(|k| {
                    let d = (k as f64 - (STEPS / 2) as f64) * STEP * sps;
                    symbols(&mut s, &self.area, range.clone(), d, d);
                    fit(&mut s, o.mode.levels)
                });
                let k = (0..STEPS).min_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap_or(STEPS / 2);
                if k == 0 || k == STEPS - 1 {
                    continue;
                }
                // The bottom of the parabola through the three points.
                let q = (r[k - 1] - 2.0 * r[k] + r[k + 1]).max(1e-12);
                let y = (k as f64 - (STEPS / 2) as f64 + (0.5 * (r[k - 1] - r[k + 1]) / q).clamp(-0.5, 0.5)) * STEP;
                let depth = (0.5 * (r[0] + r[STEPS - 1]) / r[k].max(1e-4) - 1.0).clamp(0.0, 10.0);
                let w = (depth / 0.06).powi(2);
                let x = (b as f64 + 0.5) / BLOCKS as f64;
                w0 += w;
                w1 += w * x;
                w2 += w * x * x;
                y0 += w * y;
                y1 += w * x * y;
            }
            let det = w0 * w2 - w1 * w1;
            let (a, slope) = ((w2 * y0 - w1 * y1) / det, (w0 * y1 - w1 * y0) / det);
            for b in 0..blocks {
                let at = |b: usize| (a + slope * b as f64 / BLOCKS as f64) * sps;
                let range = b * per_block..(b + 1) * per_block;
                symbols(&mut s, &self.area, range.clone(), at(b), at(b + 1));
                fit(&mut s, o.mode.levels);
                symbols(&mut again, &self.wide, range, at(b), at(b + 1));
                fit(&mut again, o.mode.levels);
                self.block(&s, &again, o.mode, &mut out.words);
            }
        }
        for &p in o.mode.phases() {
            out.words[p].resize(WORDS, None);
        }
        out
    }

    /// One block: eight words per phase, sent by columns. `s`: its symbols;
    /// `again`: the same through the wider filter, a second look at the words
    /// the first one is not sure of (short gaps and clicks last longer in a
    /// narrow filter).
    fn block(&self, s: &[f32], again: &[f32], mode: Mode, words: &mut [Vec<Option<word::Word>>; 4]) {
        let four = mode.levels == 4;
        let noise = |s: &[f32]| (s.iter().map(|&x| (x - level(x, four)).powi(2)).sum::<f32>() / s.len() as f32).max(0.002);
        let looks = [(s, noise(s)), (again, noise(again))];
        let split = mode.rate as usize / 1600;
        for &p in mode.phases() {
            // Phases A and B on the even symbols at 3200, C and D on the odd.
            let (offset, inner) = (p / 2, p % 2 == 1);
            let read = |k: usize, r: usize, lost: u32| {
                let (s, noise) = looks[k];
                let llr: [f32; BITS] = std::array::from_fn(|c| {
                    let l = bit(s[(c * 8 + r) * split + offset], four, inner, noise);
                    if lost >> (31 - c) & 1 != 0 { 0.1 * l } else { l }
                });
                word::read(&self.bch, &llr)
            };
            // The narrow filter first, then the other for the words it does
            // not prove.
            let both = |r: usize, lost: u32| {
                let first = read(0, r, lost);
                match first {
                    Some(w) if w.sure => first,
                    _ => read(1, r, lost).filter(|w| w.sure || first.is_none()).or(first),
                }
            };
            let mut block: [Option<word::Word>; 8] = std::array::from_fn(|r| both(r, 0));
            if block.iter().any(|w| w.is_none_or(|w| !w.sure)) {
                // A gap hits the same bit of many words: there the others
                // know nothing of it.
                let hits = |c: usize| block.iter().flatten().filter(|w| w.sure && w.changed >> c & 1 != 0).count();
                let lost = (0..BITS).filter(|&c| hits(c) >= 3).fold(0u32, |a, c| a | 1 << c);
                if lost != 0 {
                    for (r, w) in block.iter_mut().enumerate().filter(|(_, w)| w.is_none_or(|w| !w.sure)) {
                        *w = both(r, lost).filter(|w| w.sure).or(*w);
                    }
                }
            }
            words[p].extend(block);
        }
    }
}

/// Width of the mean around the middle of a symbol, in symbols, and the
/// limit of the samples, in heights: beyond it only noise clicks go.
const WIDTH: f64 = 0.7;
const LIMIT: f64 = 1.8;
/// Edge (Hz) of the filter a frame is read through: the highest level and
/// half the symbol rate, less what the levels in between can spare.
const NARROW: f64 = 7_000.0;
/// Sampling instants tried, one every `STEP` symbols.
const STEPS: usize = 13;
const STEP: f64 = 0.06;
/// Expected errors, in symbols: of the start measured on Sync 1, of the
/// clock along a frame.
const START_SD: f64 = 0.08;
const DRIFT_SD: f64 = 0.25;

/// The nearest level: +-1, and with four levels +-1/3.
fn level(x: f32, four: bool) -> f32 {
    (if four && x.abs() < 2.0 / 3.0 { 1.0f32 / 3.0 } else { 1.0 }).copysign(x)
}

/// Log-likelihood ratio of a bit, positive for 1: the sign of the symbol, or
/// (`inner`) the inner pair of levels. `noise`: variance of the symbols
/// around their levels. A symbol far from every level was hit by something
/// else and says little either way, see [`GLITCH`].
fn bit(x: f32, four: bool, inner: bool, noise: f32) -> f32 {
    let x = x.clamp(-1.0, 1.0);
    let d = |l: f32| (x - l) * (x - l) / (2.0 * noise);
    let near = |a: f32, b: f32| d(a).min(d(b));
    const T: f32 = 1.0 / 3.0;
    let (one, zero) = match (four, inner) {
        (false, _) => (d(1.0), d(-1.0)),
        (true, false) => (near(1.0, T), near(-1.0, -T)),
        (true, true) => (near(-T, T), near(-1.0, 1.0)),
    };
    ((GLITCH + (-one).exp()) / (GLITCH + (-zero).exp())).ln()
}

/// Density of the symbols hit by a click or a gap, against that at the level
/// itself. No bit is worth more than its logarithm, 9.2: a word may be read
/// with one clean bit changed, never with two (see [`word`]).
const GLITCH: f32 = 1e-4;

/// Brings the symbols to the nominal levels (height and centre fitted on
/// the decisions, as the distances shrink); returns the mean squared
/// distance left.
fn fit(s: &mut [f32], levels: u32) -> f64 {
    let four = levels == 4;
    let n = s.len().max(1) as f64;
    for _ in 0..4 {
        let (mut sx, mut sq, mut sxq, mut sqq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &x in s.iter() {
            let q = level(x, four) as f64;
            let x = x as f64;
            sx += x;
            sq += q;
            sxq += x * q;
            sqq += q * q;
        }
        let den = n * sqq - sq * sq;
        if den <= 0.0 {
            break;
        }
        let g = ((n * sxq - sx * sq) / den).clamp(0.5, 2.0);
        let o = (sx - g * sq) / n;
        for x in s.iter_mut() {
            *x = ((*x as f64 - o) / g) as f32;
        }
    }
    s.iter().map(|&x| ((x - level(x, four)) as f64).powi(2)).sum::<f64>() / n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_word_is_balanced_and_the_codes_are_eight_apart() {
        for (c, _) in MODES {
            assert_eq!(sync_word(c).count_ones(), 56, "{c:04X}");
            for (d, _) in MODES {
                assert!(c == d || (c ^ d).count_ones() == 8, "{c:04X} {d:04X}");
            }
        }
        assert_eq!((sync_word(0xDEA0) >> 32) as u32, 0x5939_5555);
    }

    #[test]
    fn soft_bits_have_the_sign_of_the_levels() {
        for (x, high, inner) in [(1.0, true, false), (0.33, true, true), (-0.33, false, true), (-1.0, false, false)] {
            assert_eq!(bit(x, true, false, 0.02) > 0.0, high, "{x}");
            assert_eq!(bit(x, true, true, 0.02) > 0.0, inner, "{x}");
            assert_eq!(bit(x, false, false, 0.02) > 0.0, high, "{x}");
        }
    }
}
