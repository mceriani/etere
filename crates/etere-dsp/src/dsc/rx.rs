//! From the samples to the characters of a call, one channel at a time:
//! narrow filter, search of the phasing sequence, soft reading.
//!
//! A character is ten bits, 100 ms. Its 128 possible waveforms are compared
//! with the samples as a whole ([`Slot::whole`]: the phase runs on from bit to
//! bit, so only one unknown phase per character), or bit by bit where a
//! transmitter's or the path's phase does not hold that long
//! ([`Slot::bits`]). The two copies of a character are summed.

use num_complex::Complex32;
use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::fir::{kaiser_taps, lowpass, FirStage};
use crate::resample::Resampler;

/// Rate of a channel, 10 samples per bit.
pub const RATE: f64 = 1000.0;
const SPB: usize = 10;
/// Samples of a character.
pub const CHAR: usize = 10 * SPB;
/// The two tones, Hz from the centre: the lower one is a 1.
pub const SHIFT_HZ: f64 = 85.0;
/// Carriers this far from the channel are looked for, Hz (the next channel is
/// 500 Hz away).
pub const REACH_HZ: f64 = 80.0;
/// Steps of the search in frequency.
const OFF_STEP: f64 = 20.0;
const OFFS: usize = 9;
/// The channel filter: flat to `PASS_HZ`, `ATTEN_DB` from `STOP_HZ`. The next
/// channel's nearest tone, with its own error of 80 Hz, is at 335 Hz.
const PASS_HZ: f64 = REACH_HZ + SHIFT_HZ + 60.0;
const STOP_HZ: f64 = 330.0;
const ATTEN_DB: f64 = 70.0;
/// The filter around a call, once its frequency is known: a carrier beside
/// it is no longer counted as noise.
const NEAR_PASS_HZ: f64 = 150.0;
const NEAR_STOP_HZ: f64 = 215.0;
const NEAR_ATTEN_DB: f64 = 60.0;
/// Noise that passes the filter, as a share of the rate.
const NOISE_SHARE: f32 = ((NEAR_PASS_HZ + NEAR_STOP_HZ) / RATE) as f32;

/// Samples between two steps of the search, and steps per bit.
const HOP: usize = 2;
const PHASES: usize = SPB / HOP;
/// Characters of the phasing sequence in the first and in the second copies.
const DX_LEAD: usize = 6;
const RX_LEAD: usize = 8;
/// Bits from its start to its end, and how many of them are its own: places
/// 12 and 14 are already the message's.
const PHASING_BITS: usize = 2 * RX_LEAD * 10;
const PHASING_OWN: usize = (DX_LEAD + RX_LEAD) * 10;
/// Score of the phasing sequence (1: no noise) that makes a candidate. Noise
/// alone has a spread of 0.04, a call at -3 dB in 500 Hz about 0.4.
const FIND: f32 = 0.27;
/// A candidate stands when nothing better came for this long, samples.
const SETTLE: u64 = 500;
/// Characters of a message at most (format twice ... error check).
pub const MAX_CHARS: usize = 42;

/// The ten bits of a character, first sent first; 1 is the lower tone.
pub fn code(v: u8) -> [bool; 10] {
    let zeros = 7 - (v & 127).count_ones();
    std::array::from_fn(|k| if k < 7 { v >> k & 1 == 1 } else { zeros >> (9 - k) & 1 == 1 })
}

fn codes() -> &'static [[bool; 10]; 128] {
    static C: OnceLock<[[bool; 10]; 128]> = OnceLock::new();
    C.get_or_init(|| std::array::from_fn(|v| code(v as u8)))
}

/// The phasing sequence: (place in characters, character).
pub fn phasing() -> impl Iterator<Item = (usize, u8)> {
    (0..DX_LEAD).map(|k| (2 * k, 125)).chain((0..RX_LEAD).map(|k| (2 * k + 1, 111 - k as u8)))
}

fn phasing_pattern() -> &'static [f32; PHASING_BITS] {
    static P: OnceLock<[f32; PHASING_BITS]> = OnceLock::new();
    P.get_or_init(|| {
        let mut p = [0.0; PHASING_BITS];
        for (at, v) in phasing() {
            for (k, b) in code(v).into_iter().enumerate() {
                p[10 * at + k] = if b { 1.0 } else { -1.0 };
            }
        }
        p
    })
}

/// One character's place compared with the 128 characters.
pub struct Slot {
    /// |correlation|^2 with each waveform, over its length: the energy that
    /// the character explains.
    whole: [f32; 128],
    bits: [f32; 128],
    /// All the energy there.
    energy: f32,
}

/// Rotators of one frequency for [`Slot`].
struct Tones {
    /// Of the two tones (0: the higher, 1: the lower) in a bit.
    tone: [[Complex32; SPB]; 2],
    /// Phase at the start of bit `b` after `h` bits of the higher tone.
    start: [[Complex32; 11]; 10],
}

fn turn(cycles: f64) -> Complex32 {
    let (s, c) = (2.0 * PI * cycles).sin_cos();
    Complex32::new(c as f32, s as f32)
}

impl Tones {
    fn new(off_hz: f64) -> Tones {
        let t = |sign: f64| std::array::from_fn(|n| turn(-(off_hz + sign * SHIFT_HZ) * n as f64 / RATE));
        let bit_s = SPB as f64 / RATE;
        Tones {
            tone: [t(1.0), t(-1.0)],
            start: std::array::from_fn(|b| std::array::from_fn(|h| turn(-bit_s * (off_hz * b as f64 + SHIFT_HZ * (2.0 * h as f64 - b as f64))))),
        }
    }

    /// The bits of the character at `x` against the two tones.
    fn bits(&self, x: &[Complex32]) -> [[Complex32; 2]; 10] {
        std::array::from_fn(|b| std::array::from_fn(|t| x[b * SPB..(b + 1) * SPB].iter().zip(&self.tone[t]).map(|(a, w)| a * w).sum()))
    }

    /// Energy explained by the character with bits `c`, the phase running on.
    fn whole(&self, x: &[[Complex32; 2]; 10], c: &[bool; 10]) -> f32 {
        let (mut s, mut high) = (Complex32::new(0.0, 0.0), 0);
        for b in 0..10 {
            s += x[b][c[b] as usize] * self.start[b][high];
            high += !c[b] as usize;
        }
        s.norm_sqr() / CHAR as f32
    }

    fn slot(&self, x: &[Complex32]) -> Slot {
        let b = self.bits(x);
        let p: [[f32; 2]; 10] = std::array::from_fn(|k| b[k].map(|v| v.norm_sqr() / SPB as f32));
        Slot {
            whole: std::array::from_fn(|v| self.whole(&b, &codes()[v])),
            bits: std::array::from_fn(|v| codes()[v].iter().zip(&p).map(|(&c, p)| p[c as usize]).sum()),
            energy: x.iter().map(|v| v.norm_sqr()).sum(),
        }
    }
}

/// How characters are compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    Whole,
    Bits,
}

impl Slot {
    fn of(&self, r: Read) -> &[f32; 128] {
        match r {
            Read::Whole => &self.whole,
            Read::Bits => &self.bits,
        }
    }

    pub fn best(&self, r: Read) -> u8 {
        best(self.of(r)).0
    }

    /// Noise power per sample (white, before the filter) with the best
    /// character taken away.
    fn noise(&self, r: Read) -> f32 {
        let free = CHAR as f32 * NOISE_SHARE - if r == Read::Whole { 1.0 } else { 10.0 };
        ((self.energy - best(self.of(r)).1) / free).max(self.energy * 1e-5).max(1e-20)
    }
}

fn best(v: &[f32; 128]) -> (u8, f32) {
    v.iter().enumerate().fold((0, f32::MIN), |a, (k, &x)| if x > a.1 { (k as u8, x) } else { a })
}

/// A character read.
#[derive(Clone, Copy, Debug)]
pub struct Char {
    pub value: u8,
    /// Chance that it is another one, 0 to 1.
    pub doubt: f32,
    /// How much better another character explains the single bits (log of
    /// the likelihoods; 0 in [`Read::Bits`]).
    pub against: f32,
}

/// The sum of the copies in `slots`.
fn read_sum(slots: &[&Slot], r: Read, noise: f32) -> Char {
    let sum = |r: Read| {
        let mut l = [0.0f32; 128];
        for s in slots {
            let n = 0.5 * (s.noise(r) + noise);
            for (a, e) in l.iter_mut().zip(s.of(r)) {
                *a += e / n;
            }
        }
        l
    };
    let l = sum(r);
    let (value, top) = best(&l);
    let doubt = l.iter().enumerate().filter(|x| x.0 != value as usize).map(|x| (x.1 - top).exp()).sum::<f32>().min(1.0);
    let against = if r == Read::Whole {
        let b = sum(Read::Bits);
        best(&b).1 - b[value as usize]
    } else {
        0.0
    };
    Char { value, doubt, against }
}

/// The taps of the filter around a call at `off_hz` (an odd number, the
/// middle one at phase 0).
fn near_taps(off_hz: f64) -> Vec<Complex32> {
    let n = kaiser_taps(NEAR_ATTEN_DB, (NEAR_STOP_HZ - NEAR_PASS_HZ) / RATE) | 1;
    let h = lowpass((NEAR_PASS_HZ + NEAR_STOP_HZ) / 2.0 / RATE, n, NEAR_ATTEN_DB);
    // The taps run along the samples: the phase of the convolution, reversed.
    h.iter().enumerate().map(|(k, &a)| turn(-off_hz * (k as f64 - (n / 2) as f64) / RATE) * a).collect()
}

/// `n` samples from `at` on through the filter; `base`: number of the first
/// one in `buf`. What is not in `buf` counts as nothing.
fn near(buf: &[Complex32], base: u64, at: u64, n: usize, taps: &[Complex32]) -> Vec<Complex32> {
    let (first, half) = ((at - base) as usize, taps.len() / 2);
    (first..first + n)
        .map(|i| {
            let skip = half.saturating_sub(i);
            buf[(i + skip - half).min(buf.len())..].iter().zip(&taps[skip..]).map(|(a, w)| a * w).sum()
        })
        .collect()
}

/// A phasing sequence found, and the characters after it.
pub struct Candidate {
    /// First sample of the phasing sequence.
    pub start: u64,
    pub score: f32,
    /// Hz from the channel.
    pub off_hz: f64,
    tones: Tones,
    near: Vec<Complex32>,
    /// The places from the start of the phasing on.
    slots: Vec<Slot>,
    /// Message characters there when the call was last looked at.
    seen: usize,
}

impl Candidate {
    /// Characters arrived since the last [`Candidate::seen`].
    pub fn fresh(&self) -> bool {
        self.chars() > self.seen
    }

    pub fn seen(&mut self) {
        self.seen = self.chars();
    }

    /// Phasing characters that read right by themselves.
    pub fn phasing_right(&self, r: Read) -> usize {
        phasing().filter(|&(at, v)| self.slots.get(at).is_some_and(|s| s.best(r) == v)).count()
    }

    /// Message characters whose two copies have arrived.
    pub fn chars(&self) -> usize {
        self.slots.len().saturating_sub(2 * RX_LEAD) / 2
    }

    fn pair(&self, k: usize) -> [&Slot; 2] {
        [&self.slots[2 * (DX_LEAD + k)], &self.slots[2 * (RX_LEAD + k) + 1]]
    }

    /// The first `n` message characters.
    pub fn read(&self, n: usize, r: Read) -> Vec<Char> {
        let noise = self.noise(r);
        (0..n).map(|k| read_sum(&self.pair(k), r, noise)).collect()
    }

    /// Either copy of message character `k` says `v` by itself.
    pub fn copy_says(&self, k: usize, v: u8, r: Read) -> bool {
        self.pair(k).iter().any(|s| s.best(r) == v)
    }

    /// The end character is sent twice more after the error check (message
    /// character `check`), in the first copies only.
    pub fn end_again(&self, check: usize, r: Read) -> Option<Char> {
        let s = [self.slots.get(2 * (DX_LEAD + check + 1))?, self.slots.get(2 * (DX_LEAD + check + 2))?];
        Some(read_sum(&s, r, self.noise(r)))
    }

    /// Mean noise per sample over the phasing and the message so far.
    fn noise(&self, r: Read) -> f32 {
        self.slots.iter().map(|s| s.noise(r)).sum::<f32>() / self.slots.len().max(1) as f32
    }

    /// Mean power of the signal, and its ratio to the noise in 500 Hz, dB.
    pub fn level(&self) -> (f32, f32) {
        let noise = self.noise(Read::Bits);
        let e = self.slots.iter().map(|s| s.energy).sum::<f32>() / (self.slots.len().max(1) * CHAR) as f32;
        let signal = (e - noise * NOISE_SHARE).max(noise * 1e-3);
        (signal, 10.0 * (signal / (noise * 500.0 / RATE as f32)).log10())
    }
}

/// One channel: its filter, its samples, the calls being received.
pub struct Channel {
    res: Resampler,
    fir: FirStage,
    /// Samples of delay of the filter.
    delay: f64,
    thin: Vec<Complex32>,
    flat: Vec<f32>,
    /// The filtered samples from sample `base` on.
    buf: Vec<Complex32>,
    base: u64,
    /// Next search step (its window starts there).
    next: u64,
    /// The tones of every offset of the search.
    grid: [Tones; OFFS],
    /// |lower|-|higher| and the power of both, per offset, not yet
    /// normalised (the last `NORM` steps).
    raw: Vec<[(f32, f32); OFFS]>,
    power: [f64; OFFS],
    /// Bits per offset and step phase, the oldest first, and the first one's
    /// number.
    soft: Vec<Vec<f32>>,
    steps: u64,
    top: Option<(f32, u64, usize)>,
    pub calls: Vec<Candidate>,
}

/// Steps over which the level is measured (8 bits), centred on the bit.
const NORM: usize = 8 * PHASES;

impl Channel {
    /// `rate`: of the samples given, centred on the channel.
    pub fn new(rate: f64) -> Channel {
        let n = kaiser_taps(ATTEN_DB, (STOP_HZ - PASS_HZ) / RATE) | 1;
        let mut fir = FirStage::new(1, 256);
        fir.set_real_taps(&lowpass((PASS_HZ + STOP_HZ) / 2.0 / RATE, n, ATTEN_DB));
        Channel {
            res: Resampler::new(rate, RATE, PASS_HZ),
            fir,
            delay: (n - 1) as f64 / 2.0,
            thin: Vec::new(),
            flat: Vec::new(),
            buf: Vec::new(),
            base: 0,
            next: 0,
            grid: std::array::from_fn(|k| Tones::new(-REACH_HZ + OFF_STEP * k as f64)),
            raw: Vec::with_capacity(2 * NORM),
            power: [0.0; OFFS],
            soft: vec![Vec::new(); OFFS * PHASES],
            steps: 0,
            top: None,
            calls: Vec::new(),
        }
    }

    /// Time of a sample, s from the first one given.
    pub fn time(&self, sample: u64) -> f64 {
        (sample as f64 - self.delay) / RATE
    }

    pub fn process(&mut self, x: &[Complex32]) {
        self.thin.clear();
        self.res.process_iq(x, &mut self.thin);
        self.flat.clear();
        for c in self.thin.chunks(256) {
            self.fir.process_complex(c, &mut self.flat);
        }
        self.buf.extend(self.flat.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
        self.search();
        self.follow();
        self.forget();
    }

    fn end(&self) -> u64 {
        self.base + self.buf.len() as u64
    }

    /// The bits at every offset, then the phasing sequence in them.
    fn search(&mut self) {
        while self.next + SPB as u64 <= self.end() {
            let at = (self.next - self.base) as usize;
            let x = &self.buf[at..at + SPB];
            let mut now = [(0.0, 0.0); OFFS];
            for (v, t) in now.iter_mut().zip(&self.grid) {
                let [h, l] = std::array::from_fn(|k| x.iter().zip(&t.tone[k]).map(|(a, w)| a * w).sum::<Complex32>().norm_sqr());
                *v = (l.sqrt() - h.sqrt(), l + h);
            }
            self.next += HOP as u64;
            self.raw.push(now);
            for (p, v) in self.power.iter_mut().zip(&now) {
                *p += v.1 as f64;
            }
            if self.raw.len() < NORM {
                continue;
            }
            // The step in the middle of the window.
            let mid = self.raw[NORM / 2];
            let old = self.raw[0];
            let step = self.steps;
            self.steps += 1;
            let phase = (step % PHASES as u64) as usize;
            for k in 0..OFFS {
                let q = mid[k].0 / ((self.power[k].max(0.0) / NORM as f64) as f32 + 1e-20).sqrt();
                self.power[k] -= old[k].1 as f64;
                let s = &mut self.soft[k * PHASES + phase];
                s.push(q);
                if s.len() >= 4 * PHASING_BITS {
                    s.drain(..s.len() - PHASING_BITS);
                }
                if s.len() < PHASING_BITS {
                    continue;
                }
                let score = dot(&s[s.len() - PHASING_BITS..], phasing_pattern()) / PHASING_OWN as f32;
                if score > FIND && self.top.is_none_or(|t| score > t.0) {
                    // The first bit's own window.
                    let start = (step + NORM as u64 / 2) * HOP as u64 - (PHASING_BITS - 1) as u64 * SPB as u64;
                    self.top = Some((score, start, k));
                }
            }
            self.raw.remove(0);
            if self.steps.is_multiple_of(4096) {
                // The running sums start again from what they sum.
                self.power = std::array::from_fn(|k| self.raw.iter().map(|r| r[k].1 as f64).sum());
            }
            if let Some((score, start, k)) = self.top {
                if self.next >= start + (PHASING_BITS * SPB) as u64 + SETTLE {
                    self.top = None;
                    self.found(score, start, k);
                }
            }
        }
    }

    /// A phasing sequence: its exact place and frequency.
    fn found(&mut self, score: f32, start: u64, k: usize) {
        let coarse = -REACH_HZ + OFF_STEP * k as f64;
        // Without what is beside the call: a carrier there would mislead.
        let from = start.saturating_sub(5).max(self.base);
        let len = (start + 5 - from) as usize + PHASING_BITS * SPB;
        let near = near(&self.buf, self.base, from, len, &near_taps(coarse));
        let fit = |s: u64, t: &Tones| -> f32 {
            phasing()
                .map(|(at, v)| {
                    let i = (s - from) as usize + at * CHAR;
                    t.whole(&t.bits(&near[i..i + CHAR]), &codes()[v as usize])
                })
                .sum()
        };
        let mut top = (f32::MIN, start, coarse);
        // The search's own offset may be two steps wrong beside a carrier.
        for df in -20..=20 {
            let off = coarse + 2.0 * df as f64;
            let t = Tones::new(off);
            for s in from..=start + 5 {
                let v = fit(s, &t);
                if v > top.0 {
                    top = (v, s, off);
                }
            }
        }
        for df in [-1.0, 1.0] {
            let off = top.2 + df;
            let v = fit(top.1, &Tones::new(off));
            if v > top.0 {
                top = (v, top.1, off);
                break;
            }
        }
        self.calls.push(Candidate { start: top.1, score, off_hz: top.2, tones: Tones::new(top.2), near: near_taps(top.2), slots: Vec::new(), seen: 0 });
    }

    /// The characters that arrived since.
    fn follow(&mut self) {
        let end = self.end();
        for c in &mut self.calls {
            loop {
                let at = c.start + (c.slots.len() * CHAR) as u64;
                // The filter reaches this far on both sides.
                let half = (c.near.len() / 2) as u64;
                if at + CHAR as u64 + half > end || c.slots.len() >= 2 * (RX_LEAD + MAX_CHARS) {
                    break;
                }
                let x = near(&self.buf, self.base, at, CHAR, &c.near);
                c.slots.push(c.tones.slot(&x));
            }
        }
    }

    /// Drops the samples no longer needed (the search looks back over the
    /// phasing sequence and the time it waits for a better one).
    fn forget(&mut self) {
        let back = (PHASING_BITS * SPB) as u64 + 2 * SETTLE + (NORM * HOP) as u64;
        let keep = self.calls.iter().map(|c| (c.start + (c.slots.len() * CHAR) as u64).saturating_sub((c.near.len() / 2) as u64)).fold(self.next.saturating_sub(back), u64::min);
        let n = keep.saturating_sub(self.base) as usize;
        if n >= 1000 {
            self.buf.drain(..n);
            self.base += n as u64;
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.buf.capacity() * 8
            + self.soft.iter().map(|s| s.capacity() * 4).sum::<usize>()
            + self.res.taps() * 257 * 4
            + self.calls.iter().map(|c| c.slots.capacity() * std::mem::size_of::<Slot>()).sum::<usize>()
    }
}

fn dot(a: &[f32], b: &[f32; PHASING_BITS]) -> f32 {
    let mut s = [0.0f32; 4];
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for k in 0..4 {
            s[k] += x[k] * y[k];
        }
    }
    s.iter().sum()
}
