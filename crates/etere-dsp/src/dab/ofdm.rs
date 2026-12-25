//! Transmission mode I (EN 300 401 clause 14): the front end (receiver DC,
//! the block to the centre, 2.048 MS/s), the search of the null symbol,
//! timing and frequency from the phase reference symbol and the guard
//! intervals, and the D-QPSK demodulation of the symbols that are needed.

use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Elementary rate of the norm (1/T).
pub const FS: f64 = 2_048_000.0;
pub const TU: usize = 2048;
pub const GUARD: usize = 504;
pub const TS: usize = 2552;
pub const TNULL: usize = 2656;
pub const TF: usize = 196_608;
/// OFDM symbols after the null symbol, carriers.
pub const SYMBOLS: usize = 76;
pub const K: usize = 1536;
/// Bits of one symbol.
pub const SYMBOL_BITS: usize = 2 * K;
/// Samples of a power chunk (null search).
const CHUNK: usize = 64;
/// Chunks of a null symbol (2656 / 64, rounded down).
const NULL_CHUNKS: usize = 41;
/// Chunks of a frame.
const FRAME_CHUNKS: usize = TF / CHUNK;
/// The FFT window starts this many samples before the end of the guard
/// interval (room for echoes before the main path).
const BACKOFF: usize = 40;
/// Search range of the whole-carrier frequency error (carriers each side).
const MAX_CARRIERS: i32 = 40;
/// Null depth (frame mean power over the null's) that counts as a null.
const NULL_DEPTH: f32 = 3.0;

/// Index of a carrier (-768..=768) in the FFT output.
fn bin(k: i32) -> usize {
    k.rem_euclid(TU as i32) as usize
}

/// The phase reference symbol (clause 14.3.2), by FFT bin.
pub fn prs() -> Vec<Complex32> {
    // Table 23 (k' , i, n by ranges of 32 carriers) and table 24 (h).
    const NEG: [(u8, u8); 24] = [
        (0, 1), (1, 2), (2, 0), (3, 1), (0, 3), (1, 2), (2, 2), (3, 3), (0, 2), (1, 1), (2, 2), (3, 3),
        (0, 1), (1, 2), (2, 3), (3, 3), (0, 2), (1, 2), (2, 2), (3, 1), (0, 1), (1, 3), (2, 1), (3, 2),
    ];
    const POS: [(u8, u8); 24] = [
        (0, 3), (3, 1), (2, 1), (1, 1), (0, 2), (3, 2), (2, 1), (1, 0), (0, 2), (3, 2), (2, 3), (1, 3),
        (0, 0), (3, 2), (2, 1), (1, 3), (0, 3), (3, 3), (2, 3), (1, 0), (0, 3), (3, 0), (2, 1), (1, 1),
    ];
    const H: [[u8; 16]; 4] = [
        [0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1],
        [0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0],
        [0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3],
        [0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2],
    ];
    let mut z = vec![Complex32::new(0.0, 0.0); TU];
    for k in -768i32..=768 {
        if k == 0 {
            continue;
        }
        let (r, kp) = if k < 0 {
            let r = ((k + 768) / 32) as usize;
            (NEG[r], -768 + 32 * r as i32)
        } else {
            let r = ((k - 1) / 32) as usize;
            (POS[r], 1 + 32 * r as i32)
        };
        let (i, n) = r;
        let h = H[i as usize][((k - kp) % 16) as usize];
        let phi = PI / 2.0 * (h as f64 + n as f64);
        z[bin(k)] = Complex32::new(phi.cos() as f32, phi.sin() as f32);
    }
    z
}

/// Frequency interleaving (clause 14.6.1): carrier of QPSK symbol n.
pub fn freq_map() -> Vec<i32> {
    let mut out = Vec::with_capacity(K);
    let mut p = 0usize;
    for i in 0..TU {
        if i > 0 {
            p = (13 * p + 511) % TU;
        }
        if (256..=1792).contains(&p) && p != 1024 {
            out.push(p as i32 - 1024);
        }
    }
    out
}

/// Half of the band that must stay clean (the block is +-768 kHz).
const PASS: f64 = 780e3;
/// Lowest stage rate of the decimating path.
const STAGE_MIN: f64 = 1.9e6;

/// Halvings of the decimating path for an input rate above 8 MS/s: as many
/// as keep the stage rate at 1.9 MS/s or more (10 and 20 MS/s to 2.5,
/// 12.5 to 3.125, 16 to 2 MS/s).
fn halvings(rate: f64) -> usize {
    let mut k = 1;
    while rate / f64::from(1u32 << (k + 1)) >= STAGE_MIN {
        k += 1;
    }
    k
}

/// Worst gain (dB) of a low-pass at the input rate `rate` over what folds
/// onto +-780 kHz after a decimation by `d`, and its pass-band ripple (dB)
/// over +-770 kHz.
fn alias_and_ripple(h: &[f32], rate: f64, d: usize) -> (f64, f64) {
    let fs1 = rate / d as f64;
    let gain = |f: f64| {
        let mut acc = Complex64::new(0.0, 0.0);
        for (k, &v) in h.iter().enumerate() {
            let p = -2.0 * PI * f * k as f64 / rate;
            acc += Complex64::new(p.cos(), p.sin()) * v as f64;
        }
        20.0 * acc.norm().max(1e-30).log10()
    };
    let mut worst = f64::MIN;
    let mut f = -rate / 2.0;
    while f < rate / 2.0 {
        let k = (f / fs1).round();
        if k != 0.0 && (f - k * fs1).abs() <= PASS {
            worst = worst.max(gain(f));
        }
        f += 2.5e3;
    }
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for i in -154..=154 {
        let g = gain(i as f64 * 5e3);
        lo = lo.min(g);
        hi = hi.max(g);
    }
    (worst, hi - lo)
}

/// The shortest half-band low-pass (4p + 3 Kaiser taps, cutoff a quarter
/// of `rate`: every other tap is zero but the centre) whose aliases after a
/// decimation by two are at least 55.5 dB down and whose pass band is flat
/// within 0.05 dB.
fn halfband(rate: f64) -> Vec<f32> {
    for p in 0..40 {
        for atten in [55.0, 57.0, 60.0, 65.0] {
            let mut h = crate::fir::lowpass(0.25, 4 * p + 3, atten);
            // The odd taps but the centre are zero (up to rounding).
            for (k, v) in h.iter_mut().enumerate() {
                if k % 2 == 1 && k != 2 * p + 1 {
                    *v = 0.0;
                }
            }
            let (alias, ripple) = alias_and_ripple(&h, rate, 2);
            if alias <= -55.5 && ripple <= 0.05 {
                return h;
            }
        }
    }
    crate::fir::lowpass(0.25, 163, 60.0)
}

/// One decimation by two with a half-band filter, on the even and odd
/// samples of its input kept apart (interleaved re, im each), eight outputs
/// at a time: y[i] = c x[2i - 2p - 1] + sum over l of g[l] (x[2i - 2l] +
/// x[2i - 4p - 2 + 2l]).
struct Half {
    /// The pair taps g[0..=p] and the centre tap.
    g: Vec<f32>,
    c: f32,
    /// Even and odd input samples (fixed size), `len` of each held, the
    /// first `2p + 1` of them history.
    e: Vec<f32>,
    o: Vec<f32>,
    len: usize,
}

/// Outputs computed together by a half-band stage.
const HB_BLOCK: usize = 8;

impl Half {
    fn new(rate: f64, scale: f32) -> Half {
        let h = halfband(rate);
        let p = (h.len() - 3) / 4;
        let hist = 2 * p + 1;
        // Room for the history and a run's worth of new samples.
        let cap = hist + ROT_RUN + HB_BLOCK;
        Half { g: (0..=p).map(|l| h[2 * l] * scale).collect(), c: h[2 * p + 1] * scale, e: vec![0.0; 2 * cap], o: vec![0.0; 2 * cap], len: hist }
    }

    fn hist(&self) -> usize {
        2 * self.g.len() - 1
    }

    /// Outputs ready (a multiple of HB_BLOCK).
    fn ready(&self) -> usize {
        (self.len - self.hist()) / HB_BLOCK * HB_BLOCK
    }

    /// Computes `count` outputs (from `ready`) into `dst` (interleaved),
    /// then drops what was used.
    fn run(&mut self, count: usize, dst: &mut [f32]) {
        let p = self.g.len() - 1;
        let hist = self.hist();
        for b in 0..count / HB_BLOCK {
            let i = hist + b * HB_BLOCK;
            let mut acc = [0.0f32; 2 * HB_BLOCK];
            let Ok(oc) = <&[f32; 2 * HB_BLOCK]>::try_from(&self.o[2 * (i - p - 1)..2 * (i - p - 1 + HB_BLOCK)]) else { return };
            for t in 0..2 * HB_BLOCK {
                acc[t] = oc[t] * self.c;
            }
            for (l, &g) in self.g.iter().enumerate() {
                let (Ok(a), Ok(z)) = (
                    <&[f32; 2 * HB_BLOCK]>::try_from(&self.e[2 * (i - l)..2 * (i - l + HB_BLOCK)]),
                    <&[f32; 2 * HB_BLOCK]>::try_from(&self.e[2 * (i + l - 2 * p - 1)..2 * (i + l - 2 * p - 1 + HB_BLOCK)]),
                ) else {
                    return;
                };
                for t in 0..2 * HB_BLOCK {
                    acc[t] = fma(a[t] + z[t], g, acc[t]);
                }
            }
            if let Ok(d) = <&mut [f32; 2 * HB_BLOCK]>::try_from(&mut dst[2 * b * HB_BLOCK..2 * (b + 1) * HB_BLOCK]) {
                *d = acc;
            }
        }
        self.e.copy_within(2 * count..2 * self.len, 0);
        self.o.copy_within(2 * count..2 * self.len, 0);
        self.len -= count;
    }

    /// Appends interleaved samples (an even count), the even and odd ones
    /// apart.
    fn push(&mut self, src: &[f32]) {
        let (at, n) = (2 * self.len, src.len() / 4);
        let (e, o) = (&mut self.e[at..at + 2 * n], &mut self.o[at..at + 2 * n]);
        for ((c, e), o) in src.as_chunks::<4>().0.iter().zip(e.as_chunks_mut::<2>().0).zip(o.as_chunks_mut::<2>().0) {
            *e = [c[0], c[1]];
            *o = [c[2], c[3]];
        }
        self.len += n;
    }
}

/// Decimating path (input above 8 MS/s): raw i8 in, the receiver's DC
/// taken off and the block mixed to the centre as the samples are converted
/// (phasors from a table, no trigonometry per sample), then half-band
/// decimations by two down to a stage rate of 1.9-3.8 MS/s. Pass +-780 kHz;
/// everything that folds onto it is at least 55 dB down; what each stage
/// lets through between 780 kHz and its output rate - 780 kHz folds outside
/// the band (and is taken off by the next stage or the polyphase stage).
struct Dec {
    stages: Vec<Half>,
    /// Scratch: a run's mixed samples, then each stage's outputs.
    lin: Vec<f32>,
    /// Samples (i8 pairs) held back to make whole groups of eight.
    pend: Vec<i8>,
    /// Mixing phasors as (re, re) and (-im, im): a whole period of the
    /// offset plus a run when that is short (`period > 0`, position `pos`),
    /// else the current run's, made from `tab` and the run phasor `rot`.
    ra: Vec<f32>,
    rb: Vec<f32>,
    period: usize,
    pos: usize,
    rot: Complex64,
    step: Complex64,
    tab: Vec<Complex32>,
    step_run: Complex64,
    /// Receiver's DC (as on the direct path: the mean of each run, where it
    /// is, when it falls inside the stage's band), full scale 1.
    dc_on: bool,
    est: Complex32,
    alpha: f32,
}

/// Longest exact period of the mixing phasors kept as a table.
const MAX_PERIOD: usize = 8192;

impl Dec {
    fn new(rate: f64, offset_hz: f64) -> Dec {
        let k = halvings(rate);
        // The 1/128 scale of the raw samples goes into the first stage.
        let stages: Vec<Half> = (0..k).map(|i| Half::new(rate / f64::from(1u32 << i), if i == 0 { 1.0 / 128.0 } else { 1.0 })).collect();
        let fs1 = rate / f64::from(1u32 << k);
        let w = -2.0 * PI * offset_hz / rate;
        // Exact period: offset and rate whole numbers of Hz.
        let period = if rate.fract() == 0.0 && offset_hz.fract() == 0.0 {
            fn gcd(a: u64, b: u64) -> u64 {
                if b == 0 { a } else { gcd(b, a % b) }
            }
            let (r, o) = (rate as u64, offset_hz.abs() as u64);
            let p = (r / gcd(r, o)) as usize;
            if p <= MAX_PERIOD { p } else { 0 }
        } else {
            0
        };
        let len = if period > 0 { period + ROT_RUN } else { ROT_RUN };
        let mut ra = vec![0.0f32; 2 * len];
        let mut rb = vec![0.0f32; 2 * len];
        if period > 0 {
            for i in 0..len {
                // The phase reduced modulo the period, in whole samples.
                let ph = w * (i % period) as f64;
                let (s, c) = ph.sin_cos();
                ra[2 * i] = c as f32;
                ra[2 * i + 1] = c as f32;
                rb[2 * i] = -s as f32;
                rb[2 * i + 1] = s as f32;
            }
        }
        Dec {
            stages,
            lin: vec![0.0; 2 * (ROT_RUN + 64)],
            pend: Vec::with_capacity(16),
            ra,
            rb,
            period,
            pos: 0,
            rot: Complex64::new(1.0, 0.0),
            step: Complex64::new(w.cos(), w.sin()),
            tab: if period > 0 { Vec::new() } else { (0..ROT_RUN).map(|i| Complex32::new((w * i as f64).cos() as f32, (w * i as f64).sin() as f32)).collect() },
            step_run: Complex64::new((w * ROT_RUN as f64).cos(), (w * ROT_RUN as f64).sin()),
            dc_on: offset_hz.abs() < 0.45 * fs1,
            est: Complex32::new(0.0, 0.0),
            // Time constant of the DC estimate: about 0.2 s.
            alpha: (1.0 / (0.2 * rate)) as f32,
        }
    }

    /// Interleaved raw i8 IQ (any length).
    fn process(&mut self, iq: &[i8], out: &mut Vec<Complex32>) {
        let mut iq = iq;
        if !self.pend.is_empty() {
            let take = (16 - self.pend.len()).min(iq.len());
            self.pend.extend_from_slice(&iq[..take]);
            iq = &iq[take..];
            if self.pend.len() < 16 {
                return;
            }
            let p = std::mem::take(&mut self.pend);
            self.run(&p, out);
            self.pend = p;
            self.pend.clear();
        }
        let whole = iq.len() / 16 * 16;
        for blk in iq[..whole].chunks(2 * ROT_RUN) {
            self.run(blk, out);
        }
        self.pend.extend_from_slice(&iq[whole..]);
    }

    /// A run of at most ROT_RUN samples, a multiple of eight.
    fn run(&mut self, blk: &[i8], out: &mut Vec<Complex32>) {
        let m = blk.len() / 2;
        // DC: the mean of the run.
        let dc = if self.dc_on {
            let (mut si, mut sq) = (0i32, 0i32);
            for p in blk.as_chunks::<2>().0 {
                si += p[0] as i32;
                sq += p[1] as i32;
            }
            let mean = Complex32::new(si as f32, sq as f32) * (1.0 / (128.0 * m as f32));
            self.est += (mean - self.est) * (self.alpha * m as f32).min(1.0);
            [self.est.re * 128.0, self.est.im * 128.0]
        } else {
            [0.0, 0.0]
        };
        // The run's phasors.
        let at = if self.period > 0 {
            let at = self.pos;
            self.pos = (self.pos + m) % self.period;
            at
        } else {
            let rf = Complex32::new(self.rot.re as f32, self.rot.im as f32);
            for ((a, b), t) in self.ra.as_chunks_mut::<2>().0.iter_mut().zip(self.rb.as_chunks_mut::<2>().0.iter_mut()).zip(&self.tab[..m]) {
                let r = rf * t;
                *a = [r.re, r.re];
                *b = [-r.im, r.im];
            }
            self.rot *= if m == ROT_RUN { self.step_run } else { self.step.powi(m as i32) };
            self.rot /= self.rot.norm();
            0
        };
        let (ra, rb) = (&self.ra[2 * at..2 * (at + m)], &self.rb[2 * at..2 * (at + m)]);
        // DC off and the block to the centre while converting:
        // u * (re, re) + swap(u) * (-im, im); then the even and odd samples
        // to the first stage apart (two simple passes are cheaper than one).
        let lin = &mut self.lin[..2 * m];
        for (((o, x), a), b) in lin.as_chunks_mut::<16>().0.iter_mut().zip(blk.as_chunks::<16>().0).zip(ra.as_chunks::<16>().0).zip(rb.as_chunks::<16>().0) {
            let mut u = [0.0f32; 16];
            for k in 0..16 {
                u[k] = x[k] as f32 - dc[k & 1];
            }
            for k in 0..16 {
                o[k] = u[k] * a[k] + u[k ^ 1] * b[k];
            }
        }
        self.stages[0].push(lin);
        // Down the stages.
        let last = self.stages.len() - 1;
        for i in 0..=last {
            let (head, tail) = self.stages.split_at_mut(i + 1);
            let st = &mut head[i];
            let count = st.ready();
            if count == 0 {
                break;
            }
            let lin = &mut self.lin[..2 * count];
            st.run(count, lin);
            if i == last {
                out.extend(lin.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
            } else {
                tail[0].push(lin);
            }
        }
    }
}

/// Interleaved complex window by duplicated real taps (lengths a multiple
/// of 8 floats): (re, im).
#[inline(always)]
fn dot_iq8(x: &[f32], h: &[f32]) -> (f32, f32) {
    let mut s = [0.0f32; 16];
    let (xs, xr) = x.as_chunks::<16>();
    let (hs, hr) = h.as_chunks::<16>();
    for (xc, hc) in xs.iter().zip(hs) {
        for j in 0..16 {
            s[j] = fma(xc[j], hc[j], s[j]);
        }
    }
    if let (Ok(xc), Ok(hc)) = (<&[f32; 8]>::try_from(xr), <&[f32; 8]>::try_from(hr)) {
        for j in 0..8 {
            s[j] = fma(xc[j], hc[j], s[j]);
        }
    }
    let mut v = [0.0f32; 8];
    for j in 0..8 {
        v[j] = s[j] + s[8 + j];
    }
    ((v[0] + v[4]) + (v[2] + v[6]), (v[1] + v[5]) + (v[3] + v[7]))
}

/// Fixed-ratio polyphase resampler of complex samples (stage rate, a whole
/// number of kHz, to 2.048 MS/s): L/M from the greatest common divisor, one
/// filter per phase, no interpolation between phases.
struct Poly {
    l: usize,
    m: usize,
    t: usize,
    /// Per phase, `t` taps in the order of the samples they multiply, each
    /// twice (for the interleaved samples).
    taps: Vec<f32>,
    /// Interleaved re, im.
    buf: Vec<f32>,
    /// Index (complex) in `buf` of the newest sample of the next output's window,
    /// and its phase.
    next: usize,
    phase: usize,
}

impl Poly {
    /// `align`: the tap count per phase is padded to a multiple of this
    /// (16 on the direct path; 4 after the decimating stage).
    fn new(fs_in: f64, align: usize) -> Poly {
        fn gcd(a: usize, b: usize) -> usize {
            if b == 0 {
                a
            } else {
                gcd(b, a % b)
            }
        }
        let n_in = (fs_in / 1000.0).round() as usize;
        let g = gcd(TU, n_in);
        let (l, m) = (TU / g, n_in / g);
        // Pass +-780 kHz; images of the edge of the band must fall outside it.
        let pass = 780e3;
        let stop = fs_in.min(FS) - pass;
        // 55 dB: at 2 MS/s 16 taps per phase (one pass of the dot product).
        let t = crate::fir::pad_len(crate::fir::kaiser_taps(55.0, (stop - pass) / fs_in).max(8), align);
        let proto = crate::fir::lowpass((pass + stop) / 2.0 / (l as f64 * fs_in), l * t, 55.0);
        let mut taps = vec![0.0f32; 2 * l * t];
        for ph in 0..l {
            for i in 0..t {
                let v = proto[ph + (t - 1 - i) * l] * l as f32;
                taps[2 * (ph * t + i)] = v;
                taps[2 * (ph * t + i) + 1] = v;
            }
        }
        Poly { l, m, t, taps, buf: vec![0.0; 2 * (t - 1)], next: t - 1, phase: 0 }
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<Complex32>) {
        self.buf.reserve(2 * x.len());
        for z in x {
            self.buf.push(z.re);
            self.buf.push(z.im);
        }
        self.run(out, Complex32::new(0.0, 0.0));
    }

    /// Raw samples (full scale 128) straight in; `dc` is taken off every
    /// output (the filter passes a constant unchanged).
    fn process_i8(&mut self, iq: &[i8], dc: Complex32, out: &mut Vec<Complex32>) {
        self.buf.extend(iq.iter().map(|&v| v as f32 * (1.0 / 128.0)));
        self.run(out, dc);
    }

    fn run(&mut self, out: &mut Vec<Complex32>, dc: Complex32) {
        let t = self.t;
        let n = self.buf.len() / 2;
        while self.next < n {
            let s = self.next + 1 - t;
            let h = &self.taps[2 * self.phase * t..2 * (self.phase + 1) * t];
            let x = &self.buf[2 * s..2 * (s + t)];
            let (a, b) = if t == 16 {
                dot16(x, h)
            } else if t.is_multiple_of(16) {
                crate::fir::dot_iq(x, h)
            } else {
                dot_iq8(x, h)
            };
            out.push(Complex32::new(a, b) - dc);
            // (No division: M/L is at most a few units.)
            self.phase += self.m;
            while self.phase >= self.l {
                self.phase -= self.l;
                self.next += 1;
            }
        }
        let drop = (self.next + 1).saturating_sub(t).min(n);
        self.buf.drain(..2 * drop);
        self.next -= drop;
    }
}

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

/// 16 interleaved complex samples by 16 duplicated real taps: (re, im).
#[inline(always)]
fn dot16(x: &[f32], h: &[f32]) -> (f32, f32) {
    let (Ok(x), Ok(h)) = (<&[f32; 32]>::try_from(x), <&[f32; 32]>::try_from(h)) else {
        return crate::fir::dot_iq(x, h);
    };
    let mut a = [0.0f32; 8];
    let mut b = [0.0f32; 8];
    for j in 0..8 {
        a[j] = x[j] * h[j];
        b[j] = x[8 + j] * h[8 + j];
    }
    for j in 0..8 {
        a[j] = fma(x[16 + j], h[16 + j], a[j]);
        b[j] = fma(x[24 + j], h[24 + j], b[j]);
    }
    for j in 0..8 {
        a[j] += b[j];
    }
    ((a[0] + a[4]) + (a[2] + a[6]), (a[1] + a[5]) + (a[3] + a[7]))
}

/// Input rate -> the block at the centre, at 2.048 MS/s, without the
/// receiver's DC. Up to 8 MS/s the samples go straight to the resampler
/// (DC removed, the block mixed to the centre; the resampler's filter is the
/// only one); above, half-band stages ([`Dec`]) first take the block to the
/// centre at a stage rate of 1.9-3.8 MS/s.
pub struct Front {
    dec: Option<Dec>,
    fs1: f64,
    /// Direct path: rotation per sample bringing the block to the centre,
    /// its phasor, the DC estimate (the decimating path keeps its own).
    rot: Complex64,
    step: Complex64,
    dc_est: Complex32,
    dc_alpha: f32,
    /// Direct path off the centre: `step^i` for a run, and `step^ROT_RUN`.
    tab: Vec<Complex32>,
    step_run: Complex64,
    rs: Poly,
    mid: Vec<Complex32>,
}

/// Samples per run (DC estimate and rotation tables).
const ROT_RUN: usize = 1024;

impl Front {
    /// `offset_hz`: block centre minus receiver centre.
    pub fn new(rate: f64, offset_hz: f64) -> Front {
        let direct = rate <= 8e6 + 1.0;
        let (dec, fs1) = if direct {
            (None, rate)
        } else {
            (Some(Dec::new(rate, offset_hz)), rate / f64::from(1u32 << halvings(rate)))
        };
        // Direct: the block goes to the centre here (-offset).
        let w = -2.0 * PI * offset_hz / fs1;
        let tab = if direct && offset_hz != 0.0 {
            (0..ROT_RUN).map(|i| Complex32::new((w * i as f64).cos() as f32, (w * i as f64).sin() as f32)).collect()
        } else {
            Vec::new()
        };
        let step_run = Complex64::new((w * ROT_RUN as f64).cos(), (w * ROT_RUN as f64).sin());
        Front {
            tab,
            step_run,
            dec,
            fs1,
            rot: Complex64::new(1.0, 0.0),
            step: Complex64::new(w.cos(), w.sin()),
            dc_est: Complex32::new(0.0, 0.0),
            // Time constant of the DC estimate: about 0.2 s.
            dc_alpha: (1.0 / (0.2 * fs1)) as f32,
            rs: Poly::new(fs1, if direct { crate::fir::TAP_ALIGN } else { 4 }),
            mid: Vec::with_capacity(1 << 16),
        }
    }

    pub fn stage_rate(&self) -> f64 {
        self.fs1
    }

    /// The receiver's DC (full scale = 1).
    pub fn dc(&self) -> Complex32 {
        self.dec.as_ref().map_or(self.dc_est, |d| d.est)
    }

    pub fn process(&mut self, iq: &[i8], out: &mut Vec<Complex32>) {
        self.mid.clear();
        let a = self.dc_alpha;
        let mut est = self.dc_est;
        let (mut r, s) = (self.rot, self.step);
        match self.dec.as_mut() {
            None => {
                // DC removed where it is (0 Hz; the estimate follows the mean
                // of each run of ROT_RUN samples), then the block to the
                // centre (phasors of the run from a table, no rotation when
                // the block is already centred).
                const SCALE: f32 = 1.0 / 128.0;
                let centred = self.tab.is_empty();
                for blk in iq.chunks(2 * ROT_RUN) {
                    let n = blk.len() / 2;
                    if n == 0 {
                        continue;
                    }
                    let (mut si, mut sq) = (0i32, 0i32);
                    for p in blk.as_chunks::<2>().0 {
                        si += p[0] as i32;
                        sq += p[1] as i32;
                    }
                    let mean = Complex32::new(si as f32, sq as f32) * (SCALE / n as f32);
                    est += (mean - est) * (a * n as f32).min(1.0);
                    let (dr, di) = (est.re, est.im);
                    if centred {
                        // Straight into the resampler, the DC taken off its output.
                        self.rs.process_i8(blk, est, out);
                    } else {
                        let rf = Complex32::new(r.re as f32, r.im as f32);
                        self.mid.extend(blk.as_chunks::<2>().0.iter().zip(&self.tab).map(|(p, t)| Complex32::new(p[0] as f32 * SCALE - dr, p[1] as f32 * SCALE - di) * (rf * t)));
                        r *= if n == ROT_RUN { self.step_run } else { s.powi(n as i32) };
                        r /= r.norm();
                    }
                }
            }
            Some(dec) => {
                dec.process(iq, &mut self.mid);
            }
        }
        self.rot = r;
        self.dc_est = est;
        self.rs.process(&self.mid, out);
    }
}

/// Soft bits of one frame: the FIC (symbols 2-4) and the MSC symbols asked
/// for.
pub struct FrameBits {
    pub fic: Vec<i8>,
    /// 72 symbols x 3072 bits (only the symbols asked for are filled).
    pub msc: Vec<i8>,
    pub msc_ok: [bool; 72],
    /// Absolute sample (2.048 MS/s) of the frame's phase reference symbol.
    pub start: u64,
}

impl Default for FrameBits {
    fn default() -> Self {
        FrameBits { fic: vec![0; 3 * SYMBOL_BITS], msc: vec![0; 72 * SYMBOL_BITS], msc_ok: [false; 72], start: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Search,
    /// Phase reference symbol of the next frame at this absolute sample.
    Track(i64),
}

/// What the synchroniser did with the stream.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SyncStats {
    pub frames: u64,
    /// Frequency error of the receiver (signal seen at block + this), Hz.
    pub freq_hz: f64,
    pub null_depth_db: f32,
}

pub struct Ofdm {
    buf: Vec<Complex32>,
    /// Absolute index of `buf[0]`.
    base: u64,
    /// Chunk powers from absolute chunk `pow_base`.
    pow: Vec<f32>,
    pow_base: u64,
    state: State,
    freq_hz: f64,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
    prs: Vec<Complex32>,
    map: Vec<i32>,
    /// FFT of the symbols of the current frame (index 1..=76).
    sym: Vec<Vec<Complex32>>,
    have: Vec<bool>,
    pub stats: SyncStats,
    /// Weak phase reference symbols in a row (tracking).
    weak: u32,
    /// Absolute sample where the correction's phase is zero (the frame
    /// being read: a change of frequency between frames costs nothing).
    phase_ref: i64,
}

impl Default for Ofdm {
    fn default() -> Self {
        Self::new()
    }
}

impl Ofdm {
    pub fn new() -> Ofdm {
        let mut pl = FftPlanner::<f32>::new();
        let fft = pl.plan_fft_forward(TU);
        let ifft = pl.plan_fft_inverse(TU);
        let n = fft.get_inplace_scratch_len().max(ifft.get_inplace_scratch_len());
        Ofdm {
            buf: Vec::with_capacity(3 * TF),
            base: 0,
            pow: Vec::with_capacity(4 * FRAME_CHUNKS),
            pow_base: 0,
            state: State::Search,
            freq_hz: 0.0,
            fft,
            ifft,
            scratch: vec![Complex32::new(0.0, 0.0); n],
            prs: prs(),
            map: freq_map(),
            sym: vec![vec![Complex32::new(0.0, 0.0); TU]; SYMBOLS + 1],
            have: vec![false; SYMBOLS + 1],
            stats: SyncStats::default(),
            weak: 0,
            phase_ref: 0,
        }
    }

    pub fn locked(&self) -> bool {
        matches!(self.state, State::Track(_))
    }

    /// Absolute index of the next sample pushed.
    pub fn end(&self) -> u64 {
        self.base + self.buf.len() as u64
    }

    /// A hole in the stream: the samples go, the search starts again (the
    /// frequency error is kept as the starting point).
    pub fn resync(&mut self, next_index: u64) {
        self.buf.clear();
        self.pow.clear();
        self.base = next_index;
        self.pow_base = next_index.div_ceil(CHUNK as u64);
        self.state = State::Search;
        self.weak = 0;
    }

    /// Bytes held by the buffers (an estimate for the reports).
    pub fn memory_bytes(&self) -> usize {
        let c = std::mem::size_of::<Complex32>();
        self.buf.capacity() * c + self.pow.capacity() * 4 + self.scratch.capacity() * c + self.prs.capacity() * c + self.map.capacity() * 4 + self.sym.iter().map(|v| v.capacity() * c).sum::<usize>()
    }

    /// Back to the search (signal lost) without losing samples.
    pub fn lose(&mut self) {
        self.state = State::Search;
        self.weak = 0;
    }

    pub fn push(&mut self, x: &[Complex32]) {
        if self.buf.is_empty() {
            // Chunks are aligned to absolute multiples of CHUNK.
            self.pow_base = self.base.div_ceil(CHUNK as u64);
            self.pow.clear();
        }
        self.buf.extend_from_slice(x);
        let end = self.end();
        let mut c = self.pow_base + self.pow.len() as u64;
        while (c + 1) * CHUNK as u64 <= end {
            let s = (c * CHUNK as u64 - self.base) as usize;
            let e: f32 = self.buf[s..s + CHUNK].iter().map(|z| z.norm_sqr()).sum();
            self.pow.push(e);
            c += 1;
        }
    }

    /// Drops samples before absolute index `keep`.
    fn drop_before(&mut self, keep: u64) {
        if keep <= self.base {
            return;
        }
        let n = ((keep - self.base) as usize).min(self.buf.len());
        self.buf.drain(..n);
        self.base += n as u64;
        let first_chunk = self.base.div_ceil(CHUNK as u64);
        if first_chunk > self.pow_base {
            let d = ((first_chunk - self.pow_base) as usize).min(self.pow.len());
            self.pow.drain(..d);
            self.pow_base += d as u64;
        }
    }

    /// Samples from absolute `start`, with the frequency correction, into `dst`.
    fn take(&self, start: i64, dst: &mut [Complex32]) -> bool {
        if start < self.base as i64 || start as u64 + dst.len() as u64 > self.end() {
            return false;
        }
        let s = (start as u64 - self.base) as usize;
        let cyc = (self.freq_hz * (start - self.phase_ref) as f64 / FS).rem_euclid(1.0);
        let ph = -2.0 * PI * cyc;
        let w = -2.0 * PI * self.freq_hz / FS;
        let mut r = Complex64::new(ph.cos(), ph.sin());
        let st = Complex64::new(w.cos(), w.sin());
        let n = dst.len();
        for (i, (d, x)) in dst.iter_mut().zip(&self.buf[s..s + n]).enumerate() {
            *d = *x * Complex32::new(r.re as f32, r.im as f32);
            r *= st;
            if i % 1024 == 1023 {
                r /= r.norm();
            }
        }
        true
    }

    /// FFT of symbol `l` (1..=76) of the frame whose reference symbol
    /// starts at `p`.
    fn symbol(&mut self, p: i64, l: usize) -> bool {
        let start = p + ((l - 1) * TS + GUARD - BACKOFF) as i64;
        let mut v = std::mem::take(&mut self.sym[l]);
        let ok = self.take(start, &mut v);
        if ok {
            self.fft.process_with_scratch(&mut v, &mut self.scratch);
        }
        self.sym[l] = v;
        self.have[l] = ok;
        ok
    }

    /// Phase of the guard-interval correlation over the symbols of the
    /// frame at `p` (with the current correction): the residual frequency
    /// error in Hz, or None.
    fn cp_error(&self, p: i64, symbols: usize) -> Option<f64> {
        let mut acc = Complex64::new(0.0, 0.0);
        let mut a = vec![Complex32::new(0.0, 0.0); GUARD - 64];
        let mut b = vec![Complex32::new(0.0, 0.0); GUARD - 64];
        for l in 1..=symbols {
            let s = p + ((l - 1) * TS + 64) as i64;
            if !self.take(s, &mut a) || !self.take(s + TU as i64, &mut b) {
                return None;
            }
            for (x, y) in a.iter().zip(&b) {
                let c = x * y.conj();
                acc += Complex64::new(c.re as f64, c.im as f64);
            }
        }
        (acc.norm() > 0.0).then(|| -acc.arg() / (2.0 * PI) * 1000.0)
    }

    /// Channel impulse response from the reference symbol in `sym[1]`:
    /// timing error (samples; positive = the signal is late) of the first
    /// strong path, and the peak's power over the mean.
    fn timing(&mut self) -> (i64, f32) {
        let mut h = vec![Complex32::new(0.0, 0.0); TU];
        for k in -768i32..=768 {
            let b = bin(k);
            h[b] = self.sym[1][b] * self.prs[b].conj();
        }
        self.ifft.process_with_scratch(&mut h, &mut self.scratch);
        let p: Vec<f32> = h.iter().map(|z| z.norm_sqr()).collect();
        let mean = p.iter().sum::<f32>() / TU as f32;
        let (imax, &pmax) = p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap_or((0, &0.0));
        // Signed index of the peak; the earliest path within 300 samples
        // before it that has a quarter of its power.
        let signed = |i: usize| if i >= TU / 2 { i as i64 - TU as i64 } else { i as i64 };
        let mut first = signed(imax);
        for d in (1..=300i64).rev() {
            let i = (imax as i64 - d).rem_euclid(TU as i64) as usize;
            if p[i] >= 0.25 * pmax {
                first = signed(i);
                break;
            }
        }
        // The window starts BACKOFF samples into the guard: a path there
        // shows at index BACKOFF.
        (first - BACKOFF as i64, if mean > 0.0 { pmax / mean } else { 0.0 })
    }

    /// Whole-carrier frequency error from the reference symbol in `sym[1]`
    /// (differential correlation: indifferent to the timing).
    fn whole_carriers(&self) -> (i32, f32) {
        let x = &self.sym[1];
        let mut best = (0i32, 0.0f32, 0.0f32);
        let mut sum = 0.0f32;
        for m in -MAX_CARRIERS..=MAX_CARRIERS {
            let mut acc = Complex32::new(0.0, 0.0);
            for k in -768i32..768 {
                if k == 0 || k == -1 {
                    continue;
                }
                let r = x[bin(k + m)] * x[bin(k + 1 + m)].conj();
                let z = self.prs[bin(k)] * self.prs[bin(k + 1)].conj();
                acc += r * z.conj();
            }
            let v = acc.norm();
            sum += v;
            if v > best.1 {
                best = (m, v, 0.0);
            }
        }
        let mean = sum / (2 * MAX_CARRIERS + 1) as f32;
        (best.0, if mean > 0.0 { best.1 / mean } else { 0.0 })
    }

    /// Searches the null symbol rhythm in the buffer; returns the guessed
    /// start of a reference symbol.
    fn search_null(&mut self) -> Option<i64> {
        let need = 2 * FRAME_CHUNKS + NULL_CHUNKS + 4;
        if self.pow.len() < need {
            return None;
        }
        let win = |pow: &[f32], i: usize| pow[i..i + NULL_CHUNKS].iter().sum::<f32>();
        let mut best = (0usize, f32::MAX);
        let mut s = win(&self.pow, 0);
        for i in 0..FRAME_CHUNKS {
            if i > 0 {
                s += self.pow[i + NULL_CHUNKS - 1] - self.pow[i - 1];
            }
            if s < best.1 {
                best = (i, s);
            }
        }
        let mean = self.pow[..FRAME_CHUNKS].iter().sum::<f32>() / FRAME_CHUNKS as f32;
        let null = best.1.max(0.0) / NULL_CHUNKS as f32;
        let depth = if null > 0.0 { mean / null } else { 1e6 };
        let found = depth >= NULL_DEPTH && {
            // The next frame's null at the same place (+-3 chunks).
            let j = best.0 + FRAME_CHUNKS;
            (j.saturating_sub(3)..=j + 3).any(|k| k + NULL_CHUNKS <= self.pow.len() && win(&self.pow, k) / NULL_CHUNKS as f32 * NULL_DEPTH <= mean)
        };
        if !found {
            // Nothing here: keep the last frame's worth for the next try.
            let keep = (self.pow_base + FRAME_CHUNKS as u64) * CHUNK as u64;
            self.drop_before(keep);
            return None;
        }
        self.stats.null_depth_db = 10.0 * depth.log10();
        let null_start = (self.pow_base + best.0 as u64) * CHUNK as u64;
        Some(null_start as i64 + TNULL as i64)
    }

    /// Fine acquisition at a guessed reference symbol `p`: frequency
    /// (fraction and whole carriers) and timing. Some(start) when good.
    fn acquire(&mut self, p: i64) -> Option<i64> {
        let need = p + (SYMBOLS * TS + TS) as i64;
        if (need as u64) > self.end() {
            return None;
        }
        // Fractional part from the guard intervals (+-500 Hz).
        self.phase_ref = p;
        let base_f = self.freq_hz;
        let frac = self.cp_error(p, 40)?;
        self.freq_hz = base_f + frac;
        let mut p = p;
        for _ in 0..3 {
            if !self.symbol(p, 1) {
                return None;
            }
            let (m, ratio) = self.whole_carriers();
            if ratio < 3.0 {
                self.freq_hz = base_f;
                return None;
            }
            self.freq_hz += m as f64 * 1000.0;
            if !self.symbol(p, 1) {
                return None;
            }
            let (dt, strength) = self.timing();
            if strength < 8.0 {
                self.freq_hz = base_f;
                return None;
            }
            p += dt;
            if dt.abs() <= 2 && m == 0 {
                break;
            }
        }
        Some(p)
    }

    /// Processes the next frame if the buffer holds it. `want(l)`: whether
    /// MSC symbol `l` (5..=76) is needed. Returns false when there is
    /// nothing more to do with the samples in hand.
    pub fn next_frame(&mut self, want: &dyn Fn(usize) -> bool, out: &mut FrameBits) -> Option<bool> {
        match self.state {
            State::Search => {
                let p = self.search_null()?;
                match self.acquire(p) {
                    Some(start) => {
                        self.state = State::Track(start);
                        self.weak = 0;
                        Some(false)
                    }
                    None => {
                        if (p as u64 + (SYMBOLS * TS + TS) as u64) > self.end() {
                            // Wait for the rest of the frame.
                            return None;
                        }
                        // Not a frame after all: look further on.
                        self.drop_before((p as u64).saturating_add(TS as u64));
                        Some(false)
                    }
                }
            }
            State::Track(p) => {
                let need = p + (SYMBOLS * TS + TS) as i64 + 64;
                if (need as u64) > self.end() {
                    return None;
                }
                if (p as u64) < self.base + 400 {
                    self.lose();
                    return Some(false);
                }
                self.have.iter_mut().for_each(|h| *h = false);
                self.phase_ref = p;
                // Frequency first (guard intervals), then the symbols.
                if let Some(df) = self.cp_error(p, 24) {
                    if df.abs() < 400.0 {
                        self.freq_hz += 0.5 * df;
                    }
                }
                if !self.symbol(p, 1) {
                    self.lose();
                    return Some(false);
                }
                let (dt, strength) = self.timing();
                let mut p = p;
                if strength < 4.0 || dt.abs() > 400 {
                    self.weak += 1;
                    if self.weak >= 10 {
                        self.lose();
                        return Some(false);
                    }
                } else {
                    self.weak = 0;
                    if dt != 0 {
                        p += dt;
                        if !self.symbol(p, 1) {
                            self.lose();
                            return Some(false);
                        }
                    }
                }
                out.start = p as u64;
                // FIC: symbols 2..4.
                for l in 2..=4 {
                    self.symbol(p, l);
                }
                for l in 2..=4 {
                    self.demod_into(l, &mut out.fic[(l - 2) * SYMBOL_BITS..(l - 1) * SYMBOL_BITS]);
                }
                for l in 5..=SYMBOLS {
                    out.msc_ok[l - 5] = false;
                    if want(l) {
                        if !self.have[l - 1] {
                            self.symbol(p, l - 1);
                        }
                        self.symbol(p, l);
                        let dst = &mut out.msc[(l - 5) * SYMBOL_BITS..(l - 4) * SYMBOL_BITS];
                        out.msc_ok[l - 5] = self.demod_into(l, dst);
                    }
                }
                self.stats.frames += 1;
                self.stats.freq_hz = self.freq_hz;
                self.state = State::Track(p + TF as i64);
                // Keep from a little before the next frame's null.
                self.drop_before((p + TF as i64 - TNULL as i64 - 4096).max(0) as u64);
                Some(true)
            }
        }
    }

    /// Soft bits of symbol `l` from the FFTs of `l` and `l - 1`.
    fn demod_into(&self, l: usize, dst: &mut [i8]) -> bool {
        if !self.have[l] || !self.have[l - 1] {
            dst.fill(0);
            return false;
        }
        let (a, b) = (&self.sym[l], &self.sym[l - 1]);
        let mut sum = 0.0f32;
        for &k in &self.map {
            let d = a[bin(k)] * b[bin(k)].conj();
            sum += d.re.abs() + d.im.abs();
        }
        let mean = sum / (2 * K) as f32;
        let g = if mean > 0.0 { 40.0 / mean } else { 0.0 };
        for (n, &k) in self.map.iter().enumerate() {
            let d = a[bin(k)] * b[bin(k)].conj();
            dst[n] = (d.re * g).round().clamp(-127.0, 127.0) as i8;
            dst[n + K] = (d.im * g).round().clamp(-127.0, 127.0) as i8;
        }
        true
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Gain (dB) of the half-band stages for a tone `f` Hz from the block
    /// (complex response of each stage where the tone sits at its rate), and
    /// where the tone ends at the stage rate.
    fn cascade(d: &Dec, rate: f64, f: f64) -> (f64, f64) {
        let mut r = rate;
        let mut f = f;
        let mut db = 0.0;
        for (i, st) in d.stages.iter().enumerate() {
            let p = st.g.len() - 1;
            let mut h = vec![0.0f64; 4 * p + 3];
            let sc = if i == 0 { 128.0 } else { 1.0 };
            for (l, &g) in st.g.iter().enumerate() {
                h[2 * l] = g as f64 * sc;
                h[4 * p + 2 - 2 * l] = g as f64 * sc;
            }
            h[2 * p + 1] = st.c as f64 * sc;
            let mut acc = Complex64::new(0.0, 0.0);
            for (k, &v) in h.iter().enumerate() {
                let a = -2.0 * PI * f * k as f64 / r;
                acc += Complex64::new(a.cos(), a.sin()) * v;
            }
            db += 20.0 * acc.norm().max(1e-30).log10();
            r /= 2.0;
            f = (f + r / 2.0).rem_euclid(r) - r / 2.0;
        }
        (db, f)
    }

    #[test]
    fn decimating_path_rejects_what_folds_onto_the_block() {
        for (rate, stage) in [(10e6, 2.5e6), (12.5e6, 3.125e6), (16e6, 2e6), (20e6, 2.5e6)] {
            let d = Dec::new(rate, -1.712e6);
            assert_eq!(rate / f64::from(1u32 << halvings(rate)), stage);
            // Pass band: flat within 0.5 dB over +-770 kHz.
            let (mut lo, mut hi) = (f64::MAX, f64::MIN);
            for i in -154..=154 {
                let g = cascade(&d, rate, i as f64 * 5e3).0;
                lo = lo.min(g);
                hi = hi.max(g);
            }
            assert!(hi - lo <= 0.5 && hi.abs() < 0.5, "rate {rate}: pass {lo:.3}..{hi:.3} dB");
            // Every tone (from the block, over the whole input band) that
            // ends on +-780 kHz at the stage rate.
            let mut worst = f64::MIN;
            let mut f = -rate / 2.0;
            while f < rate / 2.0 {
                let (g, end) = cascade(&d, rate, f);
                if f.abs() > PASS && end.abs() <= PASS {
                    worst = worst.max(g);
                }
                f += 2.5e3;
            }
            assert!(worst <= -55.0, "rate {rate}: alias at {worst:.1} dB");
        }
    }

    #[test]
    fn decimating_path_centres_the_block() {
        for (rate, offset, period) in [(12.5e6, -1.712e6, true), (20e6, 1.712e6 + 0.37, false)] {
            let tone = 300e3;
            let fs1 = rate / f64::from(1u32 << halvings(rate));
            let n = (0.05 * rate) as usize;
            let iq: Vec<i8> = (0..n)
                .flat_map(|i| {
                    let p = 2.0 * PI * (offset + tone) * i as f64 / rate;
                    [(100.0 * p.cos()).round() as i8, (100.0 * p.sin()).round() as i8]
                })
                .collect();
            let mut s = Dec::new(rate, offset);
            assert_eq!(s.period > 0, period);
            let mut out = Vec::new();
            for c in iq.chunks(7777) {
                s.process(c, &mut out);
            }
            assert!(out.len() + 64 >= (n as f64 * fs1 / rate) as usize, "{} outputs", out.len());
            let z = &out[2000..];
            let mut acc = Complex64::new(0.0, 0.0);
            let mut pow = 0.0;
            for (m, v) in z.iter().enumerate() {
                let p = -2.0 * PI * tone * m as f64 / fs1;
                acc += Complex64::new(v.re as f64, v.im as f64) * Complex64::new(p.cos(), p.sin());
                pow += v.norm_sqr() as f64;
            }
            let amp = acc.norm() / z.len() as f64;
            assert!((amp - 100.0 / 128.0).abs() < 0.01, "rate {rate}: amplitude {amp}");
            assert!(amp * amp > 0.999 * pow / z.len() as f64, "rate {rate}");
        }
    }

    #[test]
    fn decimating_path_takes_off_the_receivers_dc() {
        // DC inside the stage's band (block 850 kHz off) and outside it.
        for (rate, offset) in [(16e6, -0.85e6), (12.5e6, -1.712e6)] {
            // 1.5 s: the estimate's time constant is 0.2 s.
            let iq: Vec<i8> = (0..(3.0 * rate) as usize).map(|i| if i % 2 == 0 { 20 } else { -12 }).collect();
            let mut f = Front::new(rate, offset);
            let mut out = Vec::new();
            for c in iq.chunks(2 * 65_536) {
                out.clear();
                f.process(c, &mut out);
            }
            let tail = &out[out.len() / 2..];
            let p = tail.iter().map(|z| z.norm_sqr() as f64).sum::<f64>() / tail.len() as f64;
            // Input DC power: (20^2 + 12^2) / 128^2, about -15 dB.
            assert!(10.0 * p.max(1e-30).log10() < -50.0, "rate {rate} offset {offset}: {p}");
        }
    }

    /// Front end alone, best of seven runs on 2 s of samples (run by hand:
    /// `cargo test --release dab::ofdm::tests::cost -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn cost_front_rates() {
        let rates = [8e6, 10e6, 12.5e6, 16e6, 20e6];
        let data: Vec<Vec<i8>> = rates.iter().map(|&r| (0..4 * r as usize).map(|i| ((i * 7919 + i / 3) % 200) as i8 - 100).collect()).collect();
        let mut best = [f64::MAX; 5];
        for _ in 0..7 {
            for (k, &rate) in rates.iter().enumerate() {
                let mut f = Front::new(rate, -1.712e6);
                let mut out = Vec::new();
                let t = std::time::Instant::now();
                for c in data[k].chunks(65_536) {
                    out.clear();
                    f.process(c, &mut out);
                }
                best[k] = best[k].min(t.elapsed().as_secs_f64() * 50.0);
            }
        }
        for (k, &rate) in rates.iter().enumerate() {
            let taps: Vec<usize> = if rate > 8e6 { Dec::new(rate, -1.712e6).stages.iter().map(|s| 4 * s.g.len() - 1).collect() } else { Vec::new() };
            eprintln!("FRONT {rate}: {:.2} % of a core (half-band taps {taps:?})", best[k]);
        }
    }

    /// Measured through the running front end (not from the taps): a tone
    /// with dither at every frequency of the input band, the strongest line
    /// left inside +-770 kHz at 2.048 MS/s against a tone inside the block
    /// (run by hand: `cargo test --release -p etere-dsp front_rejection --
    /// --ignored --nocapture`).
    #[test]
    #[ignore]
    fn front_rejection_measured() {
        const N: usize = 32_768;
        let fft = FftPlanner::<f32>::new().plan_fft_forward(N);
        let win: Vec<f32> = (0..N).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / N as f64).cos() as f32).collect();
        // Strongest line (power) inside +-770 kHz for a tone `f_rel` Hz from the block.
        let measure = |rate: f64, offset: f64, f_rel: f64| -> f64 {
            let n = (0.021 * rate) as usize;
            let w = 2.0 * PI * (f_rel + offset) / rate;
            let mut seed = 0x2545_F491_4F6C_DD1Du64;
            let mut dither = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
            };
            let mut iq = Vec::with_capacity(2 * n);
            for i in 0..n {
                let (s, c) = (w * i as f64).sin_cos();
                iq.push((100.0 * c + dither()).round() as i8);
                iq.push((100.0 * s + dither()).round() as i8);
            }
            let mut f = Front::new(rate, offset);
            let mut out = Vec::new();
            for c in iq.chunks(2 * 50_000) {
                f.process(c, &mut out);
            }
            assert!(out.len() >= N + 4096, "{} outputs", out.len());
            let mut z: Vec<Complex32> = out[out.len() - N..].iter().zip(&win).map(|(v, w)| v * w).collect();
            fft.process(&mut z);
            let edge = (770e3 / FS * N as f64) as usize;
            let mut peak = 0.0f64;
            for k in (0..=edge).chain(N - edge..N) {
                peak = peak.max(z[k].norm_sqr() as f64);
            }
            peak
        };
        for rate in [8e6, 10e6, 12.5e6, 16e6, 20e6] {
            for offset in [-1.712e6, 250e3] {
                let reference = measure(rate, offset, 300e3);
                let (mut lo, mut hi) = (f64::MAX, f64::MIN);
                let mut fr = -760e3;
                while fr <= 760e3 {
                    let g = 10.0 * (measure(rate, offset, fr + 137.0) / reference).log10();
                    lo = lo.min(g);
                    hi = hi.max(g);
                    fr += 95e3;
                }
                let (mut worst, mut at) = (f64::MIN, 0.0);
                let mut fr = -rate / 2.0 + 3_300.0;
                while fr < rate / 2.0 {
                    if fr.abs() > 800e3 {
                        let g = 10.0 * (measure(rate, offset, fr) / reference).log10();
                        if g > worst {
                            (worst, at) = (g, fr);
                        }
                    }
                    fr += 20e3;
                }
                eprintln!("REJ rate {rate} offset {offset}: pass band {lo:.2}..{hi:.2} dB, worst line {worst:.1} dB at {at:.0} Hz from the block");
                assert!(worst <= -50.0 && hi - lo <= 1.0);
            }
        }
    }
}
