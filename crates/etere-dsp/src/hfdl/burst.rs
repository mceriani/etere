//! One burst, from the samples of its channel to octets.
//!
//! The whole burst is at hand, so nothing is decided on the way. The
//! channel (taps half a symbol apart, changing along the burst) is measured
//! by least squares on the known symbols, 531 at the start and 15 in every
//! 45; the data symbols are estimated all together by the linear estimator
//! of least error for that channel, with the known symbols and what is
//! already believed of the others taken into account; the decoder's soft
//! output then gives a better channel and better symbols, and so on until
//! the frame checks are right (iterative equalisation). A clean burst ends
//! at the first pass.

use super::codec::{interleave_map, octets, point, preamble, scramble, Fec, Format, FRAME, FRAME_DATA, PREAMBLE, SEQ_T, SYMBOL_RATE};
use super::pdu;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Half span of the matched filter, symbols, and roll-off.
const SPAN: usize = 8;
const ROLL_OFF: f64 = 0.31;
/// Delays searched around the peak of the preamble, half symbols (+-2.8 ms),
/// and at most (+-5.6 ms), when the preamble shows a path further away or
/// the first pass was not enough.
const REACH: i32 = 10;
const REACH_MAX: i32 = 20;
/// Half width of the window that follows the channel, frames of 25 ms.
const FOLLOW: usize = 7;
/// The channel is worked out every so many of them, straight in between.
const NODE: usize = 3;
/// Passes at most.
const PASSES: usize = 10;
/// Taps kept: this share of the power, and at most so many.
const TAP_SHARE: f32 = 0.015;
const TAPS_MAX: usize = 16;

/// Samples a burst needs before its first symbol and after its last.
pub const BEFORE: usize = 2 * SPAN + REACH_MAX as usize + 8;
pub const AFTER: usize = BEFORE;

/// What came out of a burst.
#[derive(Clone, Debug, Default)]
pub struct Decoded {
    /// Octets of the frame (header, link units and checks; no flush field).
    /// Empty: no valid check.
    pub octets: Vec<u8>,
    /// Tuning error, Hz.
    pub offset: f64,
    /// S/N in 3 kHz, dB.
    pub snr_db: f64,
    /// Passes made.
    pub passes: usize,
    /// Every check of the frame was right.
    pub complete: bool,
}

pub(super) fn rrc(t: f64) -> f64 {
    let b = ROLL_OFF;
    if t.abs() < 1e-9 {
        1.0 - b + 4.0 * b / PI
    } else if ((4.0 * b * t).abs() - 1.0).abs() < 1e-9 {
        b / 2f64.sqrt() * ((1.0 + 2.0 / PI) * (PI / 4.0 / b).sin() + (1.0 - 2.0 / PI) * (PI / 4.0 / b).cos())
    } else {
        ((PI * t * (1.0 - b)).sin() + 4.0 * b * t * (PI * t * (1.0 + b)).cos()) / (PI * t * (1.0 - (4.0 * b * t).powi(2)))
    }
}

/// The transmitted pulse at two samples per symbol, unit energy.
pub(super) fn pulse() -> Vec<f32> {
    let h: Vec<f64> = (-(2 * SPAN as i32)..=2 * SPAN as i32).map(|i| rrc(i as f64 / 2.0)).collect();
    let g = h.iter().map(|v| v * v).sum::<f64>().sqrt();
    h.iter().map(|v| (v / g) as f32).collect()
}

/// Raised cosine (the pulse through its matched filter), half symbols.
fn rc_table() -> Vec<f32> {
    let h = pulse();
    (0..h.len()).map(|l| h[l..].iter().zip(&h).map(|(a, b)| a * b).sum()).collect()
}

/// Reusable parts of the decoder.
pub struct BurstDecoder {
    h: Vec<f32>,
    /// Raised cosine from 0 on.
    rc: Vec<f32>,
    fec: Fec,
    /// Passes at most.
    pub passes: usize,
}

impl Default for BurstDecoder {
    fn default() -> Self {
        BurstDecoder { h: pulse(), rc: rc_table(), fec: Fec::default(), passes: PASSES }
    }
}

/// Hermitian solve of `a x = b` (n x n, row major, lower half used) by
/// Cholesky; false when not positive.
fn solve(a: &mut [Complex32], b: &mut [Complex32], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j].re;
        for k in 0..j {
            d -= a[j * n + k].norm_sqr();
        }
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = Complex32::new(d, 0.0);
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k].conj();
            }
            a[i * n + j] = s / d;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i].re;
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i].conj() * b[k];
        }
        b[i] = s / a[i * n + i].re;
    }
    true
}

/// The burst being worked on.
struct Work {
    f: Format,
    /// Matched-filter output; sample `BEFORE` is symbol 0.
    r: Vec<Complex32>,
    /// Belief about every symbol: mean and variance.
    xm: Vec<Complex32>,
    xv: Vec<f32>,
    /// The mean symbols through the raised cosine, on `r`'s samples, and
    /// the variance likewise.
    u: Vec<Complex32>,
    q: Vec<f32>,
    /// Delays of the taps, half symbols.
    taps: Vec<i32>,
    /// Mean power of each.
    power: Vec<f32>,
    /// Channel at the middle of every third block of 45 symbols (blocks
    /// count back from the first data symbol).
    chan: Vec<Vec<Complex32>>,
    /// Noise per sample.
    n0: f32,
    /// Nothing is believed yet of the data symbols.
    blank: bool,
}

/// Whole blocks of 45 symbols before the data (the first is cut).
const PRE_BLOCKS: usize = PREAMBLE.div_ceil(FRAME);
/// Symbols the first block lacks.
const SHORT: usize = PRE_BLOCKS * FRAME - PREAMBLE;

impl Work {
    fn blocks(&self) -> usize {
        PRE_BLOCKS + self.f.frames()
    }

    /// Symbols of a block.
    fn span(&self, b: usize) -> std::ops::Range<usize> {
        (b * FRAME).saturating_sub(SHORT)..(b + 1) * FRAME - SHORT
    }

    fn shape(&mut self, rc: &[f32]) {
        let n = self.r.len();
        self.u.clear();
        self.u.resize(n, Complex32::default());
        self.q.clear();
        self.q.resize(n, 0.0);
        // The pulse is zero at the other symbols' instants: only the odd
        // half symbols add up neighbours.
        let odd: Vec<f32> = rc.iter().skip(1).step_by(2).take(6).copied().collect();
        let odd2: Vec<f32> = odd.iter().map(|v| v * v).collect();
        for (k, (&m, &v)) in self.xm.iter().zip(&self.xv).enumerate() {
            let c = BEFORE + 2 * k;
            self.u[c] = m;
            self.q[c] = v;
            for (i, (&w, &w2)) in odd.iter().zip(&odd2).enumerate() {
                self.u[c + 2 * i + 1] += m * w;
                self.u[c - 2 * i - 1] += m * w;
                self.q[c + 2 * i + 1] += v * w2;
                self.q[c - 2 * i - 1] += v * w2;
            }
        }
        // Before the preamble a tone nobody knows the phase of.
        for i in 1..=10 {
            self.q[BEFORE - i] += 1.0;
        }
    }

    /// Weight of every sample for the channel measure: noise, plus the
    /// unknown part of the symbols reaching it through the taps.
    fn weights(&self, taps: &[i32], power: &[f32]) -> Vec<f32> {
        let n = self.r.len();
        let mut w = vec![self.n0; n];
        for (&d, &p) in taps.iter().zip(power) {
            for (i, w) in w.iter_mut().enumerate() {
                let j = i as i32 - d;
                if j >= 0 && (j as usize) < n {
                    *w += p * self.q[j as usize];
                }
            }
        }
        for w in &mut w {
            *w = 1.0 / *w;
        }
        w
    }

    /// Normal equations of the blocks for these taps, one after the other:
    /// the matrix (lower half) and the right side of each. While nothing is
    /// believed of the data symbols every frame has the same matrix, its
    /// known symbols being the same.
    fn normals(&self, taps: &[i32], w: &[f32], mut each: impl FnMut(usize, &[Complex32], &[Complex32])) {
        let p = taps.len();
        let zero = Complex32::default();
        let (mut a, mut y) = (vec![zero; p * p], vec![zero; p]);
        let mut wu = [zero; 2 * FRAME];
        let nb = self.blocks();
        for b in 0..nb {
            let s = self.span(b);
            let (i0, i1) = (BEFORE + 2 * s.start, BEFORE + 2 * s.end);
            let u = |d: i32| &self.u[(i0 as i32 - d) as usize..(i1 as i32 - d) as usize];
            let fresh = !self.blank || b <= PRE_BLOCKS || b + 1 == nb;
            for i in 0..p {
                for ((t, u), w) in wu.iter_mut().zip(u(taps[i])).zip(&w[i0..i1]) {
                    *t = u.conj() * w;
                }
                let wu = &wu[..i1 - i0];
                y[i] = dot(wu, &self.r[i0..i1]);
                if fresh {
                    for j in 0..=i {
                        a[i * p + j] = dot(wu, u(taps[j]));
                    }
                }
            }
            each(b, &a, &y);
        }
    }

    /// Finds where the paths are: the power of every delay within reach,
    /// from the preamble and from the rest of the burst (a path may be
    /// faded in the one and strong in the other).
    fn find_taps(&mut self, all: std::ops::RangeInclusive<i32>) {
        let all: Vec<i32> = all.collect();
        let p = all.len();
        let flat = vec![1.0 / p as f32; p];
        let w = self.weights(&all, &flat);
        let nb = self.blocks();
        let mut pw = vec![0.0f32; p];
        let zero = Complex32::default();
        let (mut sa, mut sy) = (vec![zero; p * p], vec![zero; p]);
        // Groups of blocks short enough for the channel to stand still.
        let ends = |b: usize| b + 1 == nb || b + 1 == PRE_BLOCKS / 2 || (b + 1 >= PRE_BLOCKS && (b + 1 - PRE_BLOCKS).is_multiple_of(6));
        let mut ng = 0.0f32;
        self.normals(&all, &w, |b, a, y| {
            for (s, v) in sa.iter_mut().zip(a) {
                *s += v;
            }
            for (s, v) in sy.iter_mut().zip(y) {
                *s += v;
            }
            if ends(b) {
                for i in 0..p {
                    sa[i * p + i] += p as f32;
                }
                if solve(&mut sa, &mut sy, p) {
                    ng += 1.0;
                    for (q, v) in pw.iter_mut().zip(&sy) {
                        *q += v.norm_sqr();
                    }
                }
                sa.fill(zero);
                sy.fill(zero);
            }
        });
        for q in &mut pw {
            *q /= ng.max(1.0);
        }
        // Only the delays that carry power are kept.
        let sum: f32 = pw.iter().sum::<f32>().max(1e-12);
        let mut order: Vec<usize> = (0..pw.len()).collect();
        order.sort_by(|&a, &b| pw[b].total_cmp(&pw[a]));
        let mut keep: Vec<usize> = order.into_iter().take(TAPS_MAX).filter(|&i| pw[i] > TAP_SHARE * sum).collect();
        keep.sort_unstable();
        self.taps = keep.iter().map(|&i| all[i]).collect();
        self.power = keep.iter().map(|&i| pw[i]).collect();
    }

    /// The channel along the burst: at every block a straight line through
    /// the blocks around it, kept small where a tap has little power.
    fn follow(&mut self) {
        let zero = Complex32::default();
        let p = self.taps.len();
        let nb = self.blocks();
        let w = self.weights(&self.taps, &self.power);
        let mut na = vec![vec![zero; p * p]; nb];
        let mut ny = vec![vec![zero; p]; nb];
        self.normals(&self.taps, &w, |b, a, y| {
            na[b].copy_from_slice(a);
            ny[b].copy_from_slice(y);
        });
        let m = 2 * p;
        let (mut a, mut y) = (vec![zero; m * m], vec![zero; m]);
        self.chan.clear();
        // A slope of the size of the tap itself in so many blocks is
        // taken as normal (Doppler spread of 1 Hz).
        let slope = 1.0 / (2.0 * PI * 0.5 * FOLLOW as f64 * FRAME as f64 / SYMBOL_RATE).powi(2) as f32;
        for c in (0..nb + NODE - 1).step_by(NODE) {
            a.fill(zero);
            y.fill(zero);
            for b in c.saturating_sub(FOLLOW).min(nb - 1)..(c + FOLLOW + 1).min(nb) {
                let t = (b as f32 - c as f32) / FOLLOW as f32;
                let k = 1.0 - 0.95 * t.abs();
                for i in 0..p {
                    y[i] += ny[b][i] * k;
                    y[p + i] += ny[b][i] * (k * t);
                    for j in 0..=i {
                        let v = na[b][i * p + j] * k;
                        a[i * m + j] += v;
                        a[(p + i) * m + p + j] += v * (t * t);
                        a[(p + i) * m + j] += v * t;
                        if j != i {
                            a[(p + j) * m + i] += v.conj() * t;
                        }
                    }
                }
            }
            for i in 0..p {
                a[i * m + i] += 1.0 / self.power[i];
                a[(p + i) * m + p + i] += slope / self.power[i];
            }
            self.chan.push(if solve(&mut a, &mut y, m) { y[..p].to_vec() } else { vec![zero; p] });
        }
    }

    /// The channel at a symbol (straight between the blocks' middles).
    fn chan_at(&self, k: f32, c: &mut [Complex32]) {
        let b = (((k + SHORT as f32) / FRAME as f32 - 0.5) / NODE as f32).clamp(0.0, (self.chan.len() - 1) as f32);
        let i = (b as usize).min(self.chan.len() - 2);
        let t = b - i as f32;
        for ((c, a), b) in c.iter_mut().zip(&self.chan[i]).zip(&self.chan[i + 1]) {
            *c = a * (1.0 - t) + b * t;
        }
    }

    /// Residual (samples less what the beliefs explain).
    fn residual(&self) -> Vec<Complex32> {
        let mut e = self.r.clone();
        let mut c = vec![Complex32::default(); self.taps.len()];
        let part = 15;
        for s in 0..self.xm.len() / part + 1 {
            self.chan_at((s * part) as f32 + 7.0, &mut c);
            let i0 = if s == 0 { 0 } else { BEFORE + 2 * part * s };
            let i1 = if (s + 1) * part >= self.xm.len() { self.r.len() } else { BEFORE + 2 * part * (s + 1) };
            if i0 >= i1 {
                break;
            }
            for (&d, &c) in self.taps.iter().zip(&c) {
                let from = (i0 as i32 - d).max(0);
                let skip = (from + d) as usize - i0;
                for (e, u) in e[i0 + skip..i1].iter_mut().zip(&self.u[from as usize..]) {
                    *e -= u * c;
                }
            }
        }
        e
    }

    /// Noise from the samples whose symbols are (nearly) all known.
    fn measure_noise(&mut self, e: &[Complex32], from: usize) {
        let mut lim = vec![0.0f32; self.r.len()];
        for (&d, &p) in self.taps.iter().zip(&self.power) {
            for (i, l) in lim.iter_mut().enumerate() {
                let j = i as i32 - d;
                if j >= 0 && (j as usize) < self.q.len() {
                    *l += p * self.q[j as usize];
                }
            }
        }
        let (mut s, mut n) = (0.0f64, 0.0f64);
        for i in BEFORE + 2 * from..BEFORE + 2 * self.xm.len() {
            // What is unknown is taken off in the mean.
            if lim[i] < 2.0 * self.n0 {
                s += (e[i].norm_sqr() - lim[i]) as f64;
                n += 1.0;
            }
        }
        if n > 200.0 {
            self.n0 = ((s / n) as f32).max(1e-4);
        }
    }

    /// Estimates the data symbols from the residual: value and noise
    /// variance of what the samples say alone (the belief taken out again),
    /// 30 per frame. The known symbols between two frames' data are longer
    /// than the channel: each frame is a small system of its own.
    fn equalise(&self, rc: &[f32], e: &[Complex32], out: &mut [Complex32], var: &mut [f32]) {
        const N: usize = FRAME_DATA;
        let p = self.taps.len();
        let spread = (self.taps[p - 1] - self.taps[0]) as usize;
        let l = (spread.div_ceil(2) + 3).min(N / 2 - 1);
        let zero = Complex32::default();
        let mut c = [zero; TAPS_MAX];
        let c = &mut c[..p];
        // Raised cosine between every two taps, for every lag in symbols.
        let table: Vec<f32> = (0..=l)
            .flat_map(|t| self.taps.iter().flat_map(move |&a| self.taps.iter().map(move |&b| (2 * t as i32 + a - b).unsigned_abs() as usize)))
            .map(|at| rc.get(at).copied().unwrap_or(0.0))
            .collect();
        // Rows of the lower half of G + n0 / v, then of L (unit diagonal
        // left out) and of the inverse.
        let mut a = [[zero; N]; N];
        let mut inv = [[zero; N]; N];
        for f in 0..self.f.frames() {
            let first = PREAMBLE + f * FRAME;
            let mut y = [zero; N];
            for half in 0..2 {
                self.chan_at((first + half * N / 2) as f32 + 7.0, c);
                let mut g = [0.0f32; 2 * N];
                for (t, m) in table.chunks_exact(p * p).enumerate() {
                    let mut s = zero;
                    for (ci, m) in c.iter().zip(m.chunks_exact(p)) {
                        s += ci.conj() * c.iter().zip(m).map(|(c, r)| c * r).sum::<Complex32>();
                    }
                    (g[2 * t], g[2 * t + 1]) = (s.re, s.im);
                }
                for k in half * N / 2..(half + 1) * N / 2 {
                    for t in 0..=l.min(k) {
                        a[k][k - t] = Complex32::new(g[2 * t], g[2 * t + 1]);
                    }
                    a[k][k] = Complex32::new(g[0] + self.n0 / self.xv[first + k].max(1e-4), 0.0);
                    let at = (BEFORE + 2 * (first + k)) as i32;
                    y[k] = self.taps.iter().zip(c.iter()).map(|(&d, c)| c.conj() * e[(at + d) as usize]).sum();
                }
            }
            // L D L^H within the band.
            let mut dinv = [0.0f32; N];
            for k in 0..N {
                let j0 = k.saturating_sub(l);
                let (done, rest) = a.split_at_mut(k);
                let row = &mut rest[0];
                let mut d = row[k].re;
                for j in j0..k {
                    let mut v = row[j];
                    for (x, y) in row[j0..j].iter().zip(&done[j][j0..j]) {
                        v -= x * y.conj();
                    }
                    row[j] = v;
                }
                for j in j0..k {
                    let z = row[j] * dinv[j];
                    d -= (row[j] * z.conj()).re;
                    row[j] = z;
                }
                dinv[k] = 1.0 / d.max(1e-6);
            }
            for k in 0..N {
                let mut v = y[k];
                for j in k.saturating_sub(l)..k {
                    v -= a[k][j] * y[j];
                }
                y[k] = v;
            }
            for (y, d) in y.iter_mut().zip(&dinv) {
                *y *= d;
            }
            for k in (0..N).rev() {
                let v = y[k];
                for j in k.saturating_sub(l)..k {
                    y[j] -= a[k][j].conj() * v;
                }
            }
            // The inverse within the band, from the last row back; its
            // diagonal is what is wanted.
            for k in (0..N).rev() {
                let last = (k + l).min(N - 1);
                let mut col = [zero; N];
                for (i, c) in col.iter_mut().enumerate().take(last + 1).skip(k + 1) {
                    *c = a[i][k];
                }
                let mut d = dinv[k];
                for j in k + 1..=last {
                    // Row j of the inverse, both halves filled.
                    let v = -inv[j][k + 1..=last].iter().zip(&col[k + 1..=last]).map(|(z, l)| z * l).sum::<Complex32>();
                    inv[j][k] = v;
                    inv[k][j] = v.conj();
                    d -= (v.conj() * col[j]).re;
                }
                inv[k][k] = Complex32::new(d, 0.0);
            }
            for k in 0..N {
                let v = self.xv[first + k].max(1e-4);
                let vp = (self.n0 * inv[k][k].re).clamp(1e-7, 0.99999 * v);
                // Belief + samples = posterior: the samples alone.
                let pe = 1.0 / vp - 1.0 / v;
                let m = self.xm[first + k];
                var[f * N + k] = 1.0 / pe;
                out[f * N + k] = ((m + y[k]) / vp - m / v) / pe;
            }
        }
    }
}

/// Real taps on complex samples.
fn fir(z: &[Complex32], h: &[f32]) -> Complex32 {
    let (mut re, mut im) = ([0.0f32; 8], [0.0f32; 8]);
    let (cz, ch) = (z.as_chunks::<8>(), h.as_chunks::<8>());
    for (z, h) in cz.0.iter().zip(ch.0) {
        for i in 0..8 {
            re[i] += z[i].re * h[i];
            im[i] += z[i].im * h[i];
        }
    }
    cz.1.iter().zip(ch.1).fold(Complex32::new(re.iter().sum(), im.iter().sum()), |s, (z, h)| s + z * h)
}

fn dot(a: &[Complex32], b: &[Complex32]) -> Complex32 {
    let (mut re, mut im) = ([0.0f32; 8], [0.0f32; 8]);
    let (ca, cb) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in ca.0.iter().zip(cb.0) {
        for i in 0..8 {
            re[i] += x[i].re * y[i].re - x[i].im * y[i].im;
            im[i] += x[i].re * y[i].im + x[i].im * y[i].re;
        }
    }
    let mut s = Complex32::new(re.iter().sum(), im.iter().sum());
    for (x, y) in ca.1.iter().zip(cb.1) {
        s += x * y;
    }
    s
}

impl BurstDecoder {
    pub fn heap_bytes(&self) -> usize {
        4 * (self.h.capacity() + self.rc.capacity()) + self.fec.heap_bytes()
    }

    /// Memory at work on a burst of this format (estimate, bytes).
    pub fn work_bytes(f: Format) -> usize {
        let n = f.symbols();
        // Samples, beliefs, shapes; bands of the equaliser; decoder.
        n * (2 * (8 + 8 + 4 + 8 + 4) + 12) + n * (2 * 9 * 8 + 16) + f.bits() * 64 * 4 + f.chips() * 16
    }

    /// Decodes a burst. `z`: the channel's samples (two per symbol), the
    /// first symbol of A at sample [`BEFORE`], up to [`AFTER`] samples past
    /// the last symbol; `offset`, `share`: tuning error and share of the
    /// energy as the search found them.
    pub fn decode(&mut self, z: &[Complex32], f: Format, offset: f64, share: f32) -> Decoded {
        let n = f.symbols();
        let known = preamble(f);
        let len = BEFORE + 2 * n + AFTER;
        if z.len() < len {
            return Decoded::default();
        }
        let offset = fine_offset(z, &known, offset);
        // Offset off, matched filter.
        let step = -PI * offset / SYMBOL_RATE;
        let (sin, cos) = step.sin_cos();
        let (mut im, mut re) = (-step * BEFORE as f64).sin_cos();
        let mut rot = Vec::with_capacity(len);
        for z in &z[..len] {
            rot.push(z * Complex32::new(re as f32, im as f32));
            (re, im) = (re * cos - im * sin, re * sin + im * cos);
        }
        let mut r = vec![Complex32::default(); len];
        let half = self.h.len() / 2;
        for i in half..len - half {
            r[i] = fir(&rot[i - half..=i + half], &self.h);
        }
        let pw = r[BEFORE..BEFORE + 2 * n].iter().map(|z| z.norm_sqr()).sum::<f32>() / (2 * n) as f32;
        if pw.is_nan() || pw <= 0.0 {
            return Decoded::default();
        }
        let g = pw.sqrt().recip();
        for v in &mut r {
            *v *= g;
        }
        let noise = (1.0 - share).clamp(0.02, 0.9);
        let mut xm: Vec<Complex32> = known.iter().map(|&v| Complex32::new(v, 0.0)).collect();
        let mut xv = vec![0.0f32; PREAMBLE];
        for _ in 0..f.frames() {
            xm.extend([Complex32::default(); FRAME_DATA]);
            xv.extend([1.0; FRAME_DATA]);
            xm.extend(SEQ_T.map(|b| Complex32::new(1.0 - 2.0 * b as f32, 0.0)));
            xv.extend([0.0; FRAME - FRAME_DATA]);
        }
        let mut w = Work { f, r, xm, xv, u: Vec::new(), q: Vec::new(), taps: Vec::new(), power: Vec::new(), chan: Vec::new(), n0: noise, blank: true };
        let data = |i: usize| PREAMBLE + i / FRAME_DATA * FRAME + i % FRAME_DATA;
        let nd = f.frames() * FRAME_DATA;
        let k = f.k();
        let map = interleave_map(f);
        let points: Vec<Complex32> = (0..1 << k).map(|c| point(k, c)).collect();
        // Soft values of the chips in the order of sending: what the
        // samples say, and what the decoder says beside them.
        let (mut zs, mut ve) = (vec![Complex32::default(); nd], vec![0.0f32; nd]);
        let mut said = vec![0.0f32; f.chips()];
        let mut prior = vec![0.0f32; f.chips()];
        let mut full = vec![0.0f32; f.chips()];
        let reps = if f.rate == 300 { 2 } else { 1 };
        let mut coded = vec![0.0f32; f.chips() / reps];
        let mut app = Vec::new();
        let mut best: (usize, Vec<u8>) = (0, Vec::new());
        let mut last_bits = Vec::new();
        let mut zero_from = usize::MAX;
        let mut out = Decoded { offset, ..Default::default() };
        w.shape(&self.rc);
        for pass in 0..self.passes {
            out.passes = pass + 1;
            if pass == 0 {
                w.start();
            } else {
                // The channel from everything the decoder believes.
                w.blank = false;
                set_belief(&mut w, &full, &points, k, nd, data);
                w.shape(&self.rc);
                if pass == 1 || pass == 3 {
                    w.find_taps(-REACH_MAX..=REACH_MAX);
                }
                w.follow();
                let e = w.residual();
                w.measure_noise(&e, 0);
                // The symbols from what it says beside the samples.
                set_belief(&mut w, &prior, &points, k, nd, data);
                w.shape(&self.rc);
            }
            let e = w.residual();
            w.equalise(&self.rc, &e, &mut zs, &mut ve);
            for i in 0..nd {
                chips(&points, k, zs[i] * scramble(i), ve[i], &prior[i * k..(i + 1) * k], &mut said[i * k..(i + 1) * k], pass > 0);
            }
            for (j, c) in coded.iter_mut().enumerate() {
                *c = (0..reps).map(|r| said[map[j * reps + r] as usize]).sum();
            }
            let bits = if pass == 0 { self.fec.viterbi(&coded) } else { self.fec.soft(&coded, zero_from, &mut app) };
            let o = octets(&bits);
            let c = pdu::check(&o);
            if c.score > best.0 {
                best = (c.score, o[..c.len].to_vec());
            }
            if c.header {
                // Flush and fill bits are zeros.
                zero_from = 8 * c.len;
            }
            if c.complete {
                out.complete = true;
                break;
            }
            if bits == last_bits && pass > 2 {
                break;
            }
            if pass == 0 {
                self.fec.soft(&coded, zero_from, &mut app);
            }
            last_bits = bits;
            for (j, a) in app.iter().enumerate() {
                for r in 0..reps {
                    let at = map[j * reps + r] as usize;
                    full[at] = *a;
                    prior[at] = a - said[at];
                }
            }
        }
        out.octets = best.1;
        let es = (0..w.chan.len()).map(|b| w.gain(&w.chan[b], &self.rc)).sum::<f32>() / w.chan.len() as f32;
        out.snr_db = 10.0 * ((es / w.n0) as f64 * SYMBOL_RATE / 3000.0).max(1e-3).log10();
        out
    }

    /// Gives back what a long burst took.
    pub fn release(&mut self) {
        self.fec.release();
    }
}

impl Work {
    /// Energy per symbol through a channel.
    fn gain(&self, c: &[Complex32], rc: &[f32]) -> f32 {
        let mut s = 0.0;
        for (i, a) in c.iter().enumerate() {
            for (j, b) in c.iter().enumerate() {
                let at = (self.taps[i] - self.taps[j]).unsigned_abs() as usize;
                s += (a.conj() * b).re * rc.get(at).copied().unwrap_or(0.0);
            }
        }
        s
    }

    /// Channel and noise before anything is decoded.
    fn start(&mut self) {
        // The preamble's own look at the delays: how far to search.
        let look: Vec<f32> = (-REACH_MAX..=REACH_MAX)
            .map(|d| {
                let from = (BEFORE as i32 + d) as usize;
                self.xm[..PREAMBLE].iter().zip(self.r[from..].iter().step_by(2)).map(|(x, r)| r * x.re).sum::<Complex32>().norm_sqr()
            })
            .collect();
        // What noise alone gives there, and a path 15 dB down.
        let top = look.iter().fold(0.0f32, |a, &v| a.max(v));
        let floor = (0.03 * top).max(12.0 * PREAMBLE as f32 * self.n0);
        let seen = |i: usize| look[i] > floor;
        let lo = (0..look.len()).find(|&i| seen(i)).map_or(0, |i| i as i32 - REACH_MAX - 3);
        let hi = (0..look.len()).rev().find(|&i| seen(i)).map_or(0, |i| i as i32 - REACH_MAX + 3);
        self.find_taps(lo.clamp(-REACH_MAX, -REACH)..=hi.clamp(REACH, REACH_MAX));
        self.follow();
        let e = self.residual();
        let known = BEFORE + 20..BEFORE + 2 * PREAMBLE - 40;
        self.n0 = (e[known.clone()].iter().map(|v| v.norm_sqr()).sum::<f32>() / known.len() as f32).max(1e-4);
    }
}

/// Mean and variance of the data symbols from the chips' soft values.
fn set_belief(w: &mut Work, l: &[f32], points: &[Complex32], k: usize, nd: usize, data: impl Fn(usize) -> usize) {
    for i in 0..nd {
        let l = &l[i * k..(i + 1) * k];
        let at = data(i);
        let (m, v) = if k == 1 {
            let t = (0.5 * l[0]).tanh();
            (Complex32::new(t, 0.0), 1.0 - t * t)
        } else {
            let mut m = Complex32::default();
            let mut p1 = [0.0f32; 3];
            for (p, l) in p1.iter_mut().zip(l) {
                *p = 1.0 / (1.0 + l.exp());
            }
            for (c, z) in points.iter().enumerate() {
                let p: f32 = (0..k).map(|b| if c >> b & 1 == 1 { p1[b] } else { 1.0 - p1[b] }).product();
                m += z * p;
            }
            (m, (1.0 - m.norm_sqr()).max(0.0))
        };
        w.xm[at] = m * scramble(i);
        w.xv[at] = v;
    }
}

/// What a received symbol says of each of its chips, the others' priors
/// counted; `exact`: all the points, not only the nearest.
fn chips(points: &[Complex32], k: usize, y: Complex32, ve: f32, prior: &[f32], out: &mut [f32], exact: bool) {
    if k == 1 {
        out[0] = (4.0 * y.re / ve).clamp(-60.0, 60.0);
        return;
    }
    let mut m = [0.0f32; 8];
    for (c, (m, z)) in m.iter_mut().zip(points).enumerate() {
        *m = -(y - z).norm_sqr() / ve;
        for (b, p) in prior.iter().enumerate() {
            if c >> b & 1 == 1 {
                *m -= p;
            }
        }
    }
    for b in 0..k {
        let (mut p, mut q) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let sum = |a: f32, b: f32| if !exact { a.max(b) } else if a > b { a + (b - a).exp().ln_1p() } else if b > f32::NEG_INFINITY { b + (a - b).exp().ln_1p() } else { b };
        for (c, &m) in m[..1 << k].iter().enumerate() {
            if c >> b & 1 == 0 {
                p = sum(p, m);
            } else {
                q = sum(q, m);
            }
        }
        out[b] = (p - q - prior[b]).clamp(-60.0, 60.0);
    }
}

/// The tuning error on all the known symbols (the search's look is on
/// steps of some Hz: too coarse for 8-PSK), over every path.
fn fine_offset(z: &[Complex32], known: &[f32], offset: f64) -> f64 {
    const PART: usize = 9;
    let parts = known.len() / PART;
    let w = -2.0 * PI * offset / SYMBOL_RATE;
    let rot: Vec<Complex32> = (0..known.len()).map(|i| Complex32::from_polar(known[i], (w * i as f64).rem_euclid(2.0 * PI) as f32)).collect();
    let mut sums = Vec::with_capacity(21 * parts);
    for d in -REACH..=REACH {
        let from = (BEFORE as i32 + d) as usize;
        for p in 0..parts {
            let i = p * PART;
            sums.push((i..i + PART).map(|i| z[from + 2 * i] * rot[i]).sum::<Complex32>());
        }
    }
    let power = |f: f64| {
        let r: Vec<Complex32> = (0..parts).map(|p| Complex32::from_polar(1.0, (-2.0 * PI * f * (p * PART) as f64 / SYMBOL_RATE) as f32)).collect();
        sums.chunks(parts).map(|s| s.iter().zip(&r).map(|(s, r)| s * r).sum::<Complex32>().norm_sqr()).sum::<f32>() as f64
    };
    const STEP: f64 = 0.4;
    let v: Vec<f64> = (-14..=14).map(|i| power(i as f64 * STEP)).collect();
    let i = (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap_or(0);
    let mut f = (i as f64 - 14.0) * STEP;
    if i > 0 && i + 1 < v.len() {
        f += STEP * 0.5 * (v[i + 1] - v[i - 1]) / (2.0 * v[i] - v[i - 1] - v[i + 1]).max(1e-20);
    }
    offset + f
}
