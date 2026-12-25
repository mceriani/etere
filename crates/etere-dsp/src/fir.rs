//! FIR design helpers (Kaiser-windowed sinc) and the shared, vectorizable
//! filtering kernels used by every stage of the chain.
//!
//! All sample streams inside the crate are stored as interleaved `f32`
//! (`re, im, re, im, ...`). The kernels below work on slices whose length is a
//! multiple of [`LANES`] and keep `LANES` independent accumulators, which is
//! the shape LLVM turns into packed FMA instructions without bounds checks.

use num_complex::Complex32;
use std::f64::consts::PI;

/// Number of independent f32 accumulators in the dot-product kernels.
/// 32 lanes = four AVX registers, enough independent FMA chains to hide the
/// FMA latency on Zen/Zen+.
pub(crate) const LANES: usize = 32;

/// Tap counts (in complex samples) are padded to a multiple of this, so that an
/// interleaved window of `n` complex samples is a multiple of [`LANES`] floats.
pub(crate) const TAP_ALIGN: usize = LANES / 2;

#[inline(always)]
pub(crate) fn pad_len(n: usize, align: usize) -> usize {
    n.max(1).div_ceil(align) * align
}

#[inline(always)]
fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

#[inline(always)]
fn hsum(a: &[f32; LANES]) -> f32 {
    let mut v = *a;
    let mut w = LANES;
    while w > 1 {
        w /= 2;
        for i in 0..w {
            v[i] += v[i + w];
        }
    }
    v[0]
}

/// Reduces the accumulator keeping even and odd lanes apart (re / im parts).
#[inline(always)]
fn hsum_even_odd(a: &[f32; LANES]) -> (f32, f32) {
    let mut v = *a;
    let mut w = LANES;
    while w > 2 {
        w /= 2;
        for i in 0..w {
            v[i] += v[i + w];
        }
    }
    (v[0], v[1])
}

/// Two dot products of `x` against `a` and `b` in a single pass over `x`.
/// Lengths must be equal multiples of [`LANES`] (trailing remainder is ignored).
#[inline(always)]
pub(crate) fn dot2(x: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut acc_a = [0.0f32; LANES];
    let mut acc_b = [0.0f32; LANES];
    let (xs, _) = x.as_chunks::<LANES>();
    let (as_, _) = a.as_chunks::<LANES>();
    let (bs, _) = b.as_chunks::<LANES>();
    for ((xc, ac), bc) in xs.iter().zip(as_).zip(bs) {
        for j in 0..LANES {
            acc_a[j] = fmadd(xc[j], ac[j], acc_a[j]);
            acc_b[j] = fmadd(xc[j], bc[j], acc_b[j]);
        }
    }
    (hsum(&acc_a), hsum(&acc_b))
}

/// Dot product of an interleaved complex window with duplicated real taps;
/// returns `(re, im)`.
#[inline(always)]
pub(crate) fn dot_iq(x: &[f32], t: &[f32]) -> (f32, f32) {
    let mut acc = [0.0f32; LANES];
    let (xs, _) = x.as_chunks::<LANES>();
    let (ts, _) = t.as_chunks::<LANES>();
    for (xc, tc) in xs.iter().zip(ts) {
        for j in 0..LANES {
            acc[j] = fmadd(xc[j], tc[j], acc[j]);
        }
    }
    hsum_even_odd(&acc)
}

/// Dot product of a real window with real taps of the same length.
#[inline(always)]
pub(crate) fn dot(x: &[f32], t: &[f32]) -> f32 {
    let mut acc = [0.0f32; LANES];
    let (xs, xr) = x.as_chunks::<LANES>();
    let (ts, tr) = t.as_chunks::<LANES>();
    for (xc, tc) in xs.iter().zip(ts) {
        for j in 0..LANES {
            acc[j] = fmadd(xc[j], tc[j], acc[j]);
        }
    }
    hsum(&acc) + xr.iter().zip(tr).map(|(a, b)| a * b).sum::<f32>()
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Kaiser window shape parameter for a stopband attenuation in dB.
pub fn kaiser_beta(atten_db: f64) -> f64 {
    if atten_db > 50.0 {
        0.1102 * (atten_db - 8.7)
    } else if atten_db >= 21.0 {
        0.5842 * (atten_db - 21.0).powf(0.4) + 0.07886 * (atten_db - 21.0)
    } else {
        0.0
    }
}

/// Kaiser estimate of the tap count for a given attenuation and transition
/// width (normalized to the sample rate, cycles/sample).
pub fn kaiser_taps(atten_db: f64, transition: f64) -> usize {
    let t = transition.max(1e-6);
    (((atten_db - 8.0) / (2.285 * 2.0 * PI * t)).ceil() as usize + 1).max(3)
}

/// Value of a Kaiser window of half-width `half` at position `x` (|x| <= half).
pub(crate) fn kaiser(x: f64, half: f64, beta: f64) -> f64 {
    let r = x / half;
    if r.abs() > 1.0 {
        return 0.0;
    }
    bessel_i0(beta * (1.0 - r * r).sqrt()) / bessel_i0(beta)
}

#[inline]
pub(crate) fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// Linear-phase low-pass prototype, cutoff (-6 dB point) normalized to the
/// sample rate, unity DC gain.
pub fn lowpass(cutoff: f64, ntaps: usize, atten_db: f64) -> Vec<f32> {
    let beta = kaiser_beta(atten_db);
    let mid = (ntaps as f64 - 1.0) / 2.0;
    let half = mid + 0.5;
    let mut h: Vec<f64> = (0..ntaps)
        .map(|i| {
            let x = i as f64 - mid;
            2.0 * cutoff * sinc(2.0 * cutoff * x) * kaiser(x, half, beta)
        })
        .collect();
    let s: f64 = h.iter().sum();
    for v in &mut h {
        *v /= s;
    }
    h.into_iter().map(|v| v as f32).collect()
}

/// A FIR filter on an interleaved complex stream, with real or complex taps,
/// optional integer decimation, computing outputs only at decimated instants.
///
/// Input is appended to an internal buffer that keeps `n - 1` samples of
/// history; the dot product for each output reads one contiguous window.
/// Block boundaries do not influence the result (bit-exact for any chunking).
#[derive(Clone)]
pub(crate) struct FirStage {
    /// Real taps: duplicated (`h,h`) per complex sample. Complex taps: `(cr, -ci)`.
    taps_a: Vec<f32>,
    /// Complex taps only: `(ci, cr)`.
    taps_b: Vec<f32>,
    complex: bool,
    /// Padded tap count (complex samples).
    n: usize,
    decim: usize,
    /// Max new complex samples appended per inner iteration.
    chunk: usize,
    buf: Vec<f32>,
    /// Complex samples currently in `buf`.
    filled: usize,
    /// Buffer index of the newest sample of the next output.
    next: usize,
    /// Each output reads the window ending this many samples before `next`
    /// (an integer delay inside the filter: a changing tap count can keep the
    /// total delay constant, see `Demodulator::set_bandwidth`).
    lag: usize,
    /// History kept at least this long (complex samples), so a longer filter
    /// set later starts on real samples, not zeros.
    min_hist: usize,
}

impl FirStage {
    pub(crate) fn new(decim: usize, chunk: usize) -> Self {
        let n = TAP_ALIGN;
        let mut s = FirStage {
            taps_a: vec![0.0; 2 * n],
            taps_b: Vec::new(),
            complex: false,
            n,
            decim: decim.max(1),
            chunk: chunk.max(1),
            buf: vec![0.0; (n - 1 + chunk.max(1)) * 2],
            filled: n - 1,
            next: n - 1,
            lag: 0,
            min_hist: 0,
        };
        s.taps_a[2 * (n - 1)] = 1.0;
        s.taps_a[2 * (n - 1) + 1] = 1.0;
        s
    }

    pub(crate) fn taps(&self) -> usize {
        self.n
    }

    /// Grows the history (zero-padded on the old side) when the tap count grows.
    fn set_len(&mut self, n: usize) {
        let need = (n - 1 + self.lag).max(self.min_hist);
        let need_buf = (need + self.chunk) * 2;
        if self.buf.len() < need_buf {
            self.buf.resize(need_buf, 0.0);
        }
        if need > self.filled {
            let shift = need - self.filled;
            self.buf.copy_within(0..self.filled * 2, shift * 2);
            self.buf[..shift * 2].fill(0.0);
            self.filled = need;
            self.next += shift;
        }
        self.n = n;
    }

    /// Sets the window lag (see the field) and the minimum history; call
    /// before setting taps. History already held is kept.
    pub(crate) fn set_lag(&mut self, lag: usize, min_hist: usize) {
        self.lag = lag;
        self.min_hist = min_hist;
        let n = self.n;
        self.set_len(n);
    }

    /// Real taps, `h[k]` applied to the sample delayed by `k`.
    pub(crate) fn set_real_taps(&mut self, h: &[f32]) {
        let n = pad_len(h.len(), TAP_ALIGN);
        self.set_len(n);
        self.complex = false;
        self.taps_a.clear();
        self.taps_a.resize(2 * n, 0.0);
        self.taps_b.clear();
        for (k, &v) in h.iter().enumerate() {
            let i = n - 1 - k;
            self.taps_a[2 * i] = v;
            self.taps_a[2 * i + 1] = v;
        }
    }

    /// Complex taps `c[k] = h[k] * exp(j*omega*(k - m))`, `m = (len-1)/2`: a
    /// band-pass centred on `omega` (rad/sample) built from the low-pass
    /// prototype `h`. Referencing the modulation to the filter centre makes the
    /// phase of an in-band tone independent of `omega`, so retuning does not
    /// produce a phase step.
    pub(crate) fn set_shifted_taps(&mut self, h: &[f32], omega: f64) {
        let n = pad_len(h.len(), TAP_ALIGN);
        self.set_len(n);
        self.complex = true;
        self.taps_a.clear();
        self.taps_a.resize(2 * n, 0.0);
        self.taps_b.clear();
        self.taps_b.resize(2 * n, 0.0);
        let centre = (h.len() as f64 - 1.0) / 2.0;
        for (k, &v) in h.iter().enumerate() {
            let (s, c) = (omega * (k as f64 - centre)).sin_cos();
            let cr = (v as f64 * c) as f32;
            let ci = (v as f64 * s) as f32;
            let i = n - 1 - k;
            self.taps_a[2 * i] = cr;
            self.taps_a[2 * i + 1] = -ci;
            self.taps_b[2 * i] = ci;
            self.taps_b[2 * i + 1] = cr;
        }
    }

    /// Computes every output whose window is complete, then drops consumed history.
    #[inline]
    fn run(&mut self, out: &mut Vec<f32>) {
        let n = self.n;
        let n2 = 2 * n;
        let buf = &self.buf[..self.filled * 2];
        let a = &self.taps_a[..n2];
        if self.complex {
            let b = &self.taps_b[..n2];
            while self.next < self.filled {
                let s = (self.next + 1 - n - self.lag) * 2;
                let (re, im) = dot2(&buf[s..s + n2], a, b);
                out.push(re);
                out.push(im);
                self.next += self.decim;
            }
        } else {
            while self.next < self.filled {
                let s = (self.next + 1 - n - self.lag) * 2;
                let (re, im) = dot_iq(&buf[s..s + n2], a);
                out.push(re);
                out.push(im);
                self.next += self.decim;
            }
        }
        let keep = (n - 1 + self.lag).max(self.min_hist);
        if self.filled > keep {
            let drop = self.filled - keep;
            self.buf.copy_within(drop * 2..self.filled * 2, 0);
            self.filled = keep;
            self.next -= drop;
        }
    }

    /// Interleaved i8 input (even length). Values are not scaled: fold the
    /// scale into the taps.
    pub(crate) fn process_i8(&mut self, iq: &[i8], out: &mut Vec<f32>) {
        debug_assert!(iq.len().is_multiple_of(2));
        for c in iq.chunks(self.chunk * 2) {
            let s = self.filled * 2;
            let dst = &mut self.buf[s..s + c.len()];
            for (d, &v) in dst.iter_mut().zip(c) {
                *d = v as f32;
            }
            self.filled += c.len() / 2;
            self.run(out);
        }
    }

    /// Interleaved f32 input (even length).
    pub(crate) fn process_f32(&mut self, x: &[f32], out: &mut Vec<f32>) {
        debug_assert!(x.len().is_multiple_of(2));
        for c in x.chunks(self.chunk * 2) {
            let s = self.filled * 2;
            self.buf[s..s + c.len()].copy_from_slice(c);
            self.filled += c.len() / 2;
            self.run(out);
        }
    }

    pub(crate) fn process_complex(&mut self, x: &[Complex32], out: &mut Vec<f32>) {
        for c in x.chunks(self.chunk) {
            let s = self.filled * 2;
            let dst = &mut self.buf[s..s + c.len() * 2];
            for (d, v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(c) {
                d[0] = v.re;
                d[1] = v.im;
            }
            self.filled += c.len();
            self.run(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowpass_has_unity_dc_gain_and_rejects_stopband() {
        let n = kaiser_taps(60.0, 0.05);
        let h = lowpass(0.1, n, 60.0);
        let dc: f32 = h.iter().sum();
        assert!((dc - 1.0).abs() < 1e-5);
        // Response at 0.1 + 0.05 (stopband edge) must be below about -58 dB.
        let f = 0.1 + 0.025 + 0.005;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (k, &v) in h.iter().enumerate() {
            let p = -2.0 * PI * f * k as f64;
            re += v as f64 * p.cos();
            im += v as f64 * p.sin();
        }
        let db = 10.0 * (re * re + im * im).log10();
        assert!(db < -55.0, "stopband {db} dB");
    }

    #[test]
    fn stage_decimates_and_is_chunk_independent() {
        let h = lowpass(0.05, 101, 60.0);
        let x: Vec<f32> = (0..20_000).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut a = FirStage::new(5, 256);
        a.set_shifted_taps(&h, 0.3);
        let mut out_a = Vec::new();
        a.process_f32(&x, &mut out_a);
        let mut b = FirStage::new(5, 64);
        b.set_shifted_taps(&h, 0.3);
        let mut out_b = Vec::new();
        let mut pos = 0;
        for (i, len) in [2usize, 18, 400, 6, 3000, 14].iter().cycle().enumerate() {
            if pos >= x.len() || i > 10_000 {
                break;
            }
            let end = (pos + len).min(x.len());
            b.process_f32(&x[pos..end], &mut out_b);
            pos = end;
        }
        assert_eq!(out_a.len(), out_b.len());
        assert_eq!(out_a, out_b);
        assert_eq!(out_a.len(), 2 * x.len() / 2 / 5);
    }
}
