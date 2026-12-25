//! One packet: from its rough start to instant and offset within a few
//! hundredths of a bin, then symbol after symbol as the samples come.
//!
//! Every symbol is taken by its own filter at the packet's offset, instant
//! and clock, so that the two parts of a shifted chirp add up in phase:
//! the evidence for each bit is the best amplitude among the values that
//! have it set, less the best among the others, and the code words are
//! chosen on the sums (see [`super::code::block`]).

use super::chirp::{between, Tables, Tuning, HEAD, TAIL};
use super::code::{self, Header};
use super::detect::Rough;
use num_complex::Complex32;

/// Preamble symbols measured, before the sync word.
const UPS: usize = 5;
/// Power of an aligned chirp over the noise in its bin: mean of the
/// preamble, and of the two down-chirps.
const MIN_UP: f64 = 7.0;
const MIN_DOWN: f64 = 6.0;
/// The same on plain windows, a chip or so off.
const COARSE: f64 = 5.0;
/// Bins left out of the noise beside the tone.
const SKIRT: usize = 8;
/// Share of a symbol's error that moves the instant.
const FOLLOW: f64 = 0.12;
/// Largest offset, bandwidths.
const MAX_OFFSET: f64 = 0.27;

/// Preamble measured.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    pub sf: usize,
    /// Stream samples: start of the preamble, of the header.
    pub begin: f64,
    pub data: f64,
    pub tuning: Tuning,
    pub sync: u8,
    /// Power per sample of the signal and of the noise in the bandwidth.
    pub signal: f64,
    pub noise: f64,
}

/// The stream `x` whose first sample is number `base`.
#[derive(Clone, Copy)]
pub struct Stream<'a> {
    pub x: &'a [Complex32],
    pub base: u64,
    /// Bandwidth and centre of the channel, Hz.
    pub bw: f64,
    pub hz: f64,
}

impl Stream<'_> {
    fn has(&self, at: f64, n: usize) -> bool {
        let a = at.floor() - self.base as f64;
        a >= HEAD as f64 && a + (2 * n + TAIL + 1) as f64 <= self.x.len() as f64
    }

    /// The sender's clock error, from its offset: both come from the same
    /// crystal (and from this receiver's own).
    fn tuning(&self, bins: f64, n: usize) -> Tuning {
        Tuning { bins, drift: bins * self.bw / n as f64 / self.hz }
    }
}

/// Power in the bins around 0, and the noise per bin outside them.
fn around_zero(y: &[Complex32]) -> ([f64; 7], f64) {
    let n = y.len();
    let mut e = [0.0; 7];
    for (i, e) in e.iter_mut().enumerate() {
        *e = y[(n + i - 3) % n].norm_sqr() as f64;
    }
    let noise = y[SKIRT..n - SKIRT].iter().map(|z| z.norm_sqr() as f64).sum::<f64>() / (n - 2 * SKIRT) as f64;
    (e, noise)
}

/// A start to within a chip: the down-chirps' evidence, the first sample of
/// the first of them, the offset in bins.
type Coarse = (f64, f64, f64);

/// Looks for the up- and down-chirps where a rough start says they are, on
/// windows of the stream as it is (no filter, whole samples): most leads
/// end here, and cost little.
fn coarse(t: &mut Tables, s: Stream, r: &Rough, y: &mut Vec<Complex32>, out: &mut Vec<Coarse>) {
    let sf = r.sf;
    let n = t.n(sf);
    let nf = n as f64;
    // Windows start tau chips into a chirp: its tone is at tau + c against
    // the up-chirp, at -tau + c against the down-chirp.
    let gone = (r.down_at - r.up_at) / 2.0 * s.bw / (nf * s.hz);
    let half = (r.up + r.down).rem_euclid(nf) / 2.0;
    for c in [half, half - nf / 2.0, half - nf] {
        if c.abs() > MAX_OFFSET * nf {
            continue;
        }
        // The sender's clock moved tau between the two.
        let c = c * (1.0 + gone / 2.0);
        let sym = 2.0 * nf * (1.0 - s.tuning(c, n).drift);
        let tau = (c - r.down).rem_euclid(nf);
        let first = r.down_at - 2.0 * tau;
        let k0 = c.round() as i64;
        let mut tone = |at: f64, down: bool| -> f64 {
            let from = at.round() - s.base as f64;
            if from < 0.0 || from as usize + 2 * n > s.x.len() {
                return 0.0;
            }
            t.window(sf, &s.x[from as usize..], down, y);
            let mean = y.iter().map(|z| z.norm_sqr()).sum::<f32>() / n as f32;
            let e = (-3..=3).map(|k| y[(k0 + k).rem_euclid(n as i64) as usize].norm_sqr()).fold(0.0, f32::max);
            (e / mean.max(1e-30)) as f64
        };
        let mut e = [0.0; 6];
        for (k, e) in e.iter_mut().enumerate() {
            *e = tone(first + (k as f64 - 2.0) * sym, true);
        }
        let Some(k) = (0..5).max_by(|&a, &b| (e[a] + e[a + 1]).total_cmp(&(e[b] + e[b + 1]))) else { continue };
        let (down, at) = (e[k] + e[k + 1], first + (k as f64 - 2.0) * sym);
        if down < 2.0 * COARSE {
            continue;
        }
        let up: f64 = (0..UPS).map(|k| tone(at - (k + 3) as f64 * sym, false)).sum();
        if up >= UPS as f64 * COARSE {
            // One symbol early the preamble is there all the same: only the
            // down-chirps tell the starts apart.
            out.push((down, at, c));
        }
    }
}

/// Aligns to a preamble, given its likely starts. None: it was none (or
/// its samples are gone).
pub fn align(t: &mut Tables, s: Stream, rough: &[Rough]) -> Option<Start> {
    let mut y = Vec::new();
    let mut starts = Vec::new();
    for r in rough {
        coarse(t, s, r, &mut y, &mut starts);
    }
    starts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let sf = rough.first()?.sf;
    starts.iter().find_map(|&c| fine(t, s, sf, c))
}

/// Instant and offset to a few hundredths of a bin, sync word, level.
fn fine(t: &mut Tables, s: Stream, sf: usize, (_, mut at, mut c): Coarse) -> Option<Start> {
    let n = t.n(sf);
    let nf = n as f64;
    let mut y = Vec::new();
    let (mut up_e, mut down_e, mut noise) = (0.0, 0.0, 0.0);
    let mut level = 0.0;
    let mut ups: Vec<Vec<Complex32>> = vec![Vec::new(); UPS];
    let mut downs: Vec<Vec<Complex32>> = vec![Vec::new(); 2];
    for pass in 0..3 {
        let tu = s.tuning(c, n);
        let sym = 2.0 * nf * (1.0 - tu.drift);
        if !s.has(at - (UPS + 2) as f64 * sym, n) || !s.has(at + sym, n) {
            return None;
        }
        let measure = |t: &mut Tables, v: &mut [Vec<Complex32>], from: f64, down: bool| -> (f64, f64, f64) {
            let (mut e, mut no) = ([0.0; 7], 0.0);
            for (k, y) in v.iter_mut().enumerate() {
                t.symbol(sf, s.x, from + k as f64 * sym - s.base as f64, tu, down, y);
                let (p, q) = around_zero(y);
                for (a, b) in e.iter_mut().zip(p) {
                    *a += b / v_len(down);
                }
                no += q / v_len(down);
            }
            let k = (0..7).max_by(|&a, &b| e[a].total_cmp(&e[b])).unwrap_or(3);
            let refs: Vec<&[Complex32]> = v.iter().map(|y| y.as_slice()).collect();
            (k as f64 - 3.0 + between(&refs, k as i64 - 3), e[k], no)
        };
        let (fu, eu, nu) = measure(t, &mut ups, at - (UPS + 2) as f64 * sym, false);
        let (fd, ed, nd) = measure(t, &mut downs, at, true);
        (up_e, down_e, noise, level) = (eu / nu.max(1e-30), ed / nd.max(1e-30), nu, eu);
        if pass < 2 {
            c += (fu + fd) / 2.0;
            at -= fu - fd;
        }
    }
    if up_e < MIN_UP || down_e < MIN_DOWN || c.abs() > MAX_OFFSET * nf {
        return None;
    }
    let tuning = s.tuning(c, n);
    let sym = 2.0 * nf * (1.0 - tuning.drift);
    // The sync word: two chirps shifted by 8 times its nibbles. The chips
    // take a nibble from 8 up as a negative number (seen on the air: B is
    // -5, 40 bins below the unshifted chirp; the same at SF 7).
    let mut sync = 0u8;
    for k in 0..2 {
        t.symbol(sf, s.x, at + (k as f64 - 2.0) * sym - s.base as f64, tuning, false, &mut y);
        let e = |v: usize| {
            let a = y[v * 8 % n].norm_sqr();
            if v < 8 {
                a
            } else {
                a.max(y[n + v * 8 - 128].norm_sqr())
            }
        };
        let v = (0..16usize).max_by(|&a, &b| e(a).total_cmp(&e(b))).unwrap_or(0);
        sync = sync << 4 | v as u8;
    }
    // Back to the first up-chirp still held.
    let mut count = UPS;
    while count < 64 {
        let p = at - (count + 3) as f64 * sym;
        if !s.has(p, n) {
            break;
        }
        t.symbol(sf, s.x, p - s.base as f64, tuning, false, &mut y);
        let (p, q) = around_zero(&y);
        if p[2] + p[3] + p[4] <= MIN_UP * q {
            break;
        }
        count += 1;
    }
    let signal = (level - noise).max(0.0) / (nf * nf);
    Some(Start { sf, begin: at - (count + 2) as f64 * sym, data: at + 2.25 * sym, tuning, sync, signal, noise: noise / nf / t.noise })
}

fn v_len(down: bool) -> f64 {
    if down {
        2.0
    } else {
        UPS as f64
    }
}

/// What became of a packet.
pub enum Outcome {
    Wait,
    /// Its header has just been read (more to come).
    Header,
    /// Not a packet, or its header damaged, or the signal went away.
    Lost,
    /// Whole, but it has no CRC, or a wrong one.
    NoCrc,
    BadCrc,
    Done(Vec<u8>),
}

/// A packet being received.
pub struct Reading {
    pub start: Start,
    pub header: Option<Header>,
    /// Symbols read, and the instant's correction so far, chips.
    count: usize,
    shift: f64,
    soft: Vec<[f32; 12]>,
    nibbles: Vec<u8>,
    /// Peak over mean of the last symbols.
    quality: f64,
}

impl Reading {
    pub fn new(start: Start) -> Reading {
        Reading { start, header: None, count: 0, shift: 0.0, soft: Vec::new(), nibbles: Vec::new(), quality: 30.0 }
    }

    fn at(&self, n: usize) -> f64 {
        self.start.data + self.count as f64 * 2.0 * n as f64 * (1.0 - self.start.tuning.drift) - 2.0 * self.shift
    }

    /// First sample still needed.
    pub fn from(&self, t: &Tables) -> u64 {
        (self.at(t.n(self.start.sf)) as u64).saturating_sub(HEAD as u64 + 2)
    }

    /// End of what was read, stream samples.
    pub fn end(&self, t: &Tables) -> f64 {
        self.at(t.n(self.start.sf))
    }

    /// One symbol's evidence, and the instant after it.
    fn symbol(&mut self, t: &Tables, y: &[Complex32], a: &mut Vec<f32>, rows: usize, low: bool) {
        let n = y.len();
        a.clear();
        a.extend(y.iter().map(|z| z.norm_sqr()));
        let (mut k, mut peak, mut sum) = (0, 0.0f32, 0.0f32);
        for (i, &p) in a.iter().enumerate() {
            sum += p;
            if p > peak {
                (k, peak) = (i, p);
            }
        }
        let ratio = (peak * n as f32 / sum.max(1e-30)) as f64;
        self.quality += (ratio - self.quality) / 12.0;
        for v in a.iter_mut() {
            *v = v.sqrt();
        }
        let (mut one, mut zero) = ([0f32; 12], [0f32; 12]);
        for v in 0..1usize << rows {
            let e = if low { a[4 * v].max(a[4 * v + 1]).max(a[4 * v + 2]) } else { a[(v + 1) % n] };
            let g = v ^ (v >> 1);
            for j in 0..rows {
                let m = if (g >> (rows - 1 - j)) & 1 == 1 { &mut one[j] } else { &mut zero[j] };
                *m = m.max(e);
            }
        }
        let mut soft = [0f32; 12];
        for j in 0..rows {
            soft[j] = one[j] - zero[j];
        }
        self.soft.push(soft);
        if ratio > 12.0 {
            let v = if low { (((k + n - 1 + 2) % n) / 4 * 4 + 1) % n } else { k };
            let (e, weight) = t.late(v);
            self.shift += FOLLOW * weight * e.clamp(-1.0, 1.0);
        }
        self.count += 1;
    }

    /// Reads the symbols whose samples are there.
    pub fn read(&mut self, t: &mut Tables, s: Stream, y: &mut Vec<Complex32>, a: &mut Vec<f32>) -> Outcome {
        let sf = self.start.sf;
        let n = t.n(sf);
        while s.has(self.at(n), n) {
            t.symbol(sf, s.x, self.at(n) - s.base as f64, self.start.tuning, false, y);
            let slow = code::reduced(sf, s.bw);
            let (low, cr) = self.header.map_or((true, 4), |h| (slow, h.cr));
            let rows = if low { sf - 2 } else { sf };
            self.symbol(t, y, a, rows, low);
            if self.soft.len() < 4 + cr {
                continue;
            }
            code::block(&self.soft, rows, cr, &mut self.nibbles);
            self.soft.clear();
            // Noise alone: its highest bin is at about ln n + 0.6.
            if self.quality < (n as f64).ln() + 3.0 {
                return Outcome::Lost;
            }
            let Some(h) = self.header else {
                let Some(h) = code::header(&self.nibbles) else { return Outcome::Lost };
                self.nibbles.drain(..5);
                self.header = Some(h);
                return Outcome::Header;
            };
            if !h.crc {
                return Outcome::NoCrc;
            }
            if self.nibbles.len() >= 2 * (h.len + code::CRC_LEN) {
                return code::payload(&self.nibbles, h.len).map_or(Outcome::BadCrc, Outcome::Done);
            }
        }
        // A packet that ends with its header's block.
        if let Some(h) = self.header {
            if h.crc && self.soft.is_empty() && self.nibbles.len() >= 2 * (h.len + code::CRC_LEN) {
                return code::payload(&self.nibbles, h.len).map_or(Outcome::BadCrc, Outcome::Done);
            }
        }
        Outcome::Wait
    }
}
