//! Streaming RS41 receiver on a narrow complex slice around the signal
//! (any rate from 20 to 200 kHz; the test mode uses 50 kHz).
//!
//! Chain: spectral AFC (averaged FFT, centroid of the bins above twice the
//! median) -> NCO -> channel low-pass with decimation to ~25 kHz -> FM
//! discriminator -> slow DC removal -> boxcar (part of a symbol) -> header
//! correlation (64 bits) -> per frame, a small grid of timing hypotheses,
//! bits, de-whitening, Reed-Solomon, blocks with CRC.
//!
//! All processing runs in fixed blocks at fixed positions of the stream, so
//! the result does not depend on how the input is cut (unit test
//! `chunking_does_not_matter`).

use super::calib::{Calibration, Ptu};
use super::frame::{self, Decoded, FRAME_LEN, FRAME_LEN_EXT, HEADER, MASK};
use crate::demod::fast_atan2;
use crate::fir::lowpass;
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::Arc;

pub const SYMBOL_RATE: f64 = 4800.0;
/// Tunable values of the receiver (defaults: see [`Params::default`]; the
/// test mode can change them with `--param` to measure alternatives).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Rate of the discriminator and of the timing (input rate / integer).
    pub work_rate: f64,
    /// Channel low-pass cut-off (Hz) after the AFC.
    pub cutoff_hz: f64,
    /// Boxcar length as a fraction of a symbol.
    pub box_symbols: f64,
    /// Normalised header correlation needed to try a frame.
    pub threshold: f32,
    /// DC removal time constant of the discriminator (s).
    pub dc_tau_s: f64,
    /// Largest number of erasures tried.
    pub max_erasures: usize,
    /// AFC on (off: the carrier is assumed at the slice centre).
    pub afc: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params { work_rate: 25_000.0, cutoff_hz: 3_000.0, box_symbols: 0.8, threshold: 0.55, dc_tau_s: 0.2, max_erasures: 16, afc: true }
    }
}

impl Params {
    /// Sets one value by name (test mode `--param name=value`).
    pub fn set(&mut self, name: &str, v: f64) -> Result<(), String> {
        match name {
            "work_rate" => self.work_rate = v,
            "cutoff" => self.cutoff_hz = v,
            "box" => self.box_symbols = v,
            "threshold" => self.threshold = v as f32,
            "dc_tau" => self.dc_tau_s = v,
            "erasures" => self.max_erasures = v as usize,
            "afc" => self.afc = v != 0.0,
            _ => return Err(format!("unknown parameter: {name}")),
        }
        Ok(())
    }
}
const CHANNEL_TAPS_PER_KHZ_RATE: f64 = 1.2;
/// AFC: bin width target (Hz), search half-width (Hz), averaging weight
/// per FFT block, update period (blocks).
const AFC_BIN_HZ: f64 = 100.0;
const AFC_SPAN_HZ: f64 = 8_000.0;
const AFC_ALPHA: f32 = 1.0 / 32.0;
const AFC_UPDATE_BLOCKS: u64 = 16;
/// Timing hypotheses around the tracked line: start offsets (symbols) and
/// clock errors.
const OFFSETS: [f64; 3] = [0.0, -0.1, 0.1];
const SLOPES: [f64; 3] = [0.0, -5e-5, 5e-5];
/// Timing tracker: segment length (symbols), search half-span and step
/// (symbols), largest clock error accepted.
const TRACK_SEG: usize = 256;
const TRACK_SPAN: f64 = 0.5;
const TRACK_STEP: f64 = 0.05;
const MAX_SLOPE: f64 = 5e-4;
/// Erasures tried (least reliable bytes) when plain decoding fails.
const ERASURES: [usize; 4] = [4, 8, 12, 16];
const RING: usize = 1 << 15;
const HEADER_BITS: usize = 64;
/// Symbols after which a correlation peak is committed.
const PEAK_HOLD_SYMBOLS: f64 = 32.0;
/// Coarse step of the header search (work samples).
const CORR_STEP: u64 = 2;

/// Two dot products with the same taps, in 8 lanes (vectorises).
fn dot2(t: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut sa = [0.0f32; 8];
    let mut sb = [0.0f32; 8];
    let n = t.len() / 8 * 8;
    let (tc8, ac8, bc8) = (t[..n].as_chunks::<8>().0, a[..n].as_chunks::<8>().0, b[..n].as_chunks::<8>().0);
    for ((tc, ac), bc) in tc8.iter().zip(ac8).zip(bc8) {
        for k in 0..8 {
            sa[k] += tc[k] * ac[k];
            sb[k] += tc[k] * bc[k];
        }
    }
    let (mut ra, mut rb): (f32, f32) = (sa.iter().sum(), sb.iter().sum());
    for i in n..t.len() {
        ra += t[i] * a[i];
        rb += t[i] * b[i];
    }
    (ra, rb)
}

/// One decoded frame.
#[derive(Clone, Debug, PartialEq)]
pub struct SondeFrame {
    /// Start of the header (s from the start of the stream).
    pub time_s: f64,
    pub corr: f32,
    /// Carrier estimate relative to the slice centre (Hz).
    pub carrier_hz: f64,
    pub decoded: Decoded,
    /// Temperature and humidity (each only when the calibration pieces it
    /// reads are verified; None if the complete table fails its CRC).
    pub ptu: Option<Ptu>,
    /// Calibration pieces collected so far.
    pub calib_count: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SondeStats {
    pub headers: u64,
    pub frames: u64,
}

struct Pending {
    peak: f64,
    corr: f32,
    extended: Option<bool>,
}

pub struct Rs41Receiver {
    in_rate: f64,
    decim: usize,
    work_rate: f64,
    sps: f64,
    nblk: usize,
    stage: Vec<Complex32>,
    stage_pos: usize,
    // AFC
    fft: Arc<dyn Fft<f32>>,
    fft_buf: Vec<Complex32>,
    win: Vec<f32>,
    avg: Vec<f32>,
    blocks: u64,
    centre_hz: f64,
    rot: (f32, f32),
    rot_step: (f64, f64),
    // channel filter
    taps: Vec<f32>,
    hist_re: Vec<f32>,
    hist_im: Vec<f32>,
    phase: usize,
    prev: Complex32,
    // discriminator
    dc: f32,
    dc_alpha: f32,
    disc_scale: f32,
    boxbuf: Vec<f32>,
    box_pos: usize,
    box_sum: f64,
    // ring of the boxcar output
    ring: Vec<f32>,
    n: u64,
    en_win: usize,
    en_sum: f64,
    corr_off: [usize; HEADER_BITS],
    corr_sign: [f32; HEADER_BITS],
    threshold: f32,
    cand: Option<(u64, f32, f32)>,
    pending: VecDeque<Pending>,
    last_frame_peak: f64,
    prm: Params,
    /// Per-header trace lines (only when enabled).
    pub trace: Option<Vec<String>>,
    // content
    calib: Calibration,
    serial: Option<String>,
    stats: SondeStats,
    soft: Vec<f32>,
    bytes: Vec<u8>,
    rel: Vec<f32>,
}

impl Rs41Receiver {
    pub fn new(in_rate: f64) -> Self {
        Self::with_params(in_rate, Params::default())
    }

    pub fn with_params(in_rate: f64, prm: Params) -> Self {
        let threshold = prm.threshold;
        let decim = ((in_rate / prm.work_rate).round() as usize).max(1);
        let work_rate = in_rate / decim as f64;
        let sps = work_rate / SYMBOL_RATE;
        let nblk = (in_rate / AFC_BIN_HZ).log2().round().exp2() as usize;
        let fft = FftPlanner::new().plan_fft_forward(nblk);
        let win: Vec<f32> = (0..nblk).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / nblk as f64).cos()) as f32).collect();
        let ntaps = ((in_rate / 1000.0 * CHANNEL_TAPS_PER_KHZ_RATE).round() as usize) | 1;
        let taps = lowpass(prm.cutoff_hz / in_rate, ntaps, 50.0);
        let box_len = ((prm.box_symbols * sps).round() as usize).max(1);
        let mut corr_off = [0usize; HEADER_BITS];
        let mut corr_sign = [0f32; HEADER_BITS];
        for k in 0..HEADER_BITS {
            corr_off[k] = ((HEADER_BITS - 1 - k) as f64 * sps).round() as usize;
            let byte = HEADER[k / 8] ^ MASK[k / 8];
            corr_sign[k] = if (byte >> (k % 8)) & 1 == 1 { 1.0 } else { -1.0 };
        }
        Rs41Receiver {
            in_rate,
            decim,
            work_rate,
            sps,
            nblk,
            stage: Vec::with_capacity(2 * nblk),
            stage_pos: 0,
            fft,
            fft_buf: vec![Complex32::new(0.0, 0.0); nblk],
            win,
            avg: vec![0.0; nblk],
            blocks: 0,
            centre_hz: 0.0,
            rot: (1.0, 0.0),
            rot_step: (1.0, 0.0),
            hist_re: Vec::with_capacity(4096 + ntaps),
            hist_im: Vec::with_capacity(4096 + ntaps),
            taps,
            phase: 0,
            prev: Complex32::new(0.0, 0.0),
            dc: 0.0,
            dc_alpha: (1.0 / (prm.dc_tau_s * work_rate)) as f32,
            disc_scale: (work_rate / (2.0 * PI)) as f32,
            boxbuf: vec![0.0; box_len],
            box_pos: 0,
            box_sum: 0.0,
            ring: vec![0.0; RING],
            n: 0,
            en_win: (HEADER_BITS as f64 * sps).round() as usize,
            en_sum: 0.0,
            corr_off,
            corr_sign,
            threshold,
            cand: None,
            pending: VecDeque::new(),
            last_frame_peak: f64::NEG_INFINITY,
            calib: Calibration::new(),
            prm,
            trace: None,
            serial: None,
            stats: SondeStats::default(),
            soft: Vec::with_capacity(FRAME_LEN_EXT * 8),
            bytes: Vec::with_capacity(FRAME_LEN_EXT),
            rel: Vec::with_capacity(FRAME_LEN_EXT),
        }
    }

    pub fn input_rate(&self) -> f64 {
        self.in_rate
    }
    pub fn stats(&self) -> SondeStats {
        self.stats
    }
    pub fn calibration(&self) -> &Calibration {
        &self.calib
    }
    /// Current carrier estimate relative to the slice centre (Hz).
    pub fn carrier_hz(&self) -> f64 {
        self.centre_hz
    }

    /// Feeds samples of the slice; decoded frames are appended to `out`.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<SondeFrame>) {
        self.stage.extend_from_slice(x);
        while self.stage.len() - self.stage_pos >= self.nblk {
            let s = self.stage_pos;
            self.block(s);
            self.stage_pos += self.nblk;
            self.decode_ready(out, false);
        }
        if self.stage_pos > 0 {
            self.stage.drain(..self.stage_pos);
            self.stage_pos = 0;
        }
    }

    /// End of the input: decodes the frames still waiting (padding the
    /// missing samples with zeros).
    pub fn flush(&mut self, out: &mut Vec<SondeFrame>) {
        if let Some((pos, r, norm)) = self.cand.take() {
            self.commit(pos, r, norm);
        }
        self.decode_ready(out, true);
    }

    fn block(&mut self, s: usize) {
        // AFC spectrum.
        for i in 0..self.nblk {
            self.fft_buf[i] = self.stage[s + i] * self.win[i];
        }
        self.fft.process(&mut self.fft_buf);
        let a = if self.blocks == 0 { 1.0 } else { AFC_ALPHA };
        for (v, c) in self.avg.iter_mut().zip(&self.fft_buf) {
            *v += a * (c.norm_sqr() - *v);
        }
        self.blocks += 1;
        if self.prm.afc && self.blocks.is_multiple_of(AFC_UPDATE_BLOCKS) {
            self.update_afc();
        }
        // Mix, filter, decimate, discriminate.
        let (sr, si) = self.rot_step;
        let (sr, si) = (sr as f32, si as f32);
        let nt = self.taps.len();
        for i in 0..self.nblk {
            let x = self.stage[s + i];
            let (cr, ci) = self.rot;
            self.hist_re.push(x.re * cr - x.im * ci);
            self.hist_im.push(x.re * ci + x.im * cr);
            self.rot = (cr * sr - ci * si, cr * si + ci * sr);
            self.phase += 1;
            if self.phase == self.decim {
                self.phase = 0;
                let l = self.hist_re.len();
                if l >= nt {
                    let (hr, hi) = (&self.hist_re[l - nt..], &self.hist_im[l - nt..]);
                    let (re, im) = dot2(&self.taps, hr, hi);
                    self.work_sample(Complex32::new(re, im));
                }
            }
        }
        let m = (self.rot.0 * self.rot.0 + self.rot.1 * self.rot.1).sqrt();
        self.rot = (self.rot.0 / m, self.rot.1 / m);
        let l = self.hist_re.len();
        if l >= 4096 + nt {
            self.hist_re.drain(..l - nt);
            self.hist_im.drain(..l - nt);
        }
    }

    fn update_afc(&mut self) {
        let n = self.nblk;
        let bin = self.in_rate / n as f64;
        let span = (AFC_SPAN_HZ / bin) as usize;
        let mut sorted: Vec<f32> = self.avg.clone();
        let mid = n / 2;
        sorted.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let floor = sorted[mid];
        let (mut sw, mut swf) = (0.0f64, 0.0f64);
        for k in 0..=2 * span {
            let off = k as isize - span as isize;
            let idx = off.rem_euclid(n as isize) as usize;
            let p = self.avg[idx];
            if p > 2.0 * floor {
                let w = (p - floor) as f64;
                sw += w;
                swf += w * off as f64 * bin;
            }
        }
        if sw > 0.0 {
            self.centre_hz = swf / sw;
            let w = -2.0 * PI * self.centre_hz / self.in_rate;
            self.rot_step = (w.cos(), w.sin());
        }
    }

    fn work_sample(&mut self, z: Complex32) {
        let p = z * self.prev.conj();
        self.prev = z;
        let d = fast_atan2(p.im, p.re) * self.disc_scale;
        self.dc += self.dc_alpha * (d - self.dc);
        let x = d - self.dc;
        let bl = self.boxbuf.len();
        self.box_sum += (x - self.boxbuf[self.box_pos]) as f64;
        self.boxbuf[self.box_pos] = x;
        self.box_pos = (self.box_pos + 1) % bl;
        let s = (self.box_sum / bl as f64) as f32;
        self.push(s);
    }

    fn push(&mut self, s: f32) {
        let n = self.n;
        let old = if n as usize >= self.en_win { self.ring[(n as usize - self.en_win) % RING] } else { 0.0 };
        self.ring[n as usize % RING] = s;
        self.en_sum += (s as f64) * (s as f64) - (old as f64) * (old as f64);
        self.n += 1;
        if (n as usize) < self.corr_off[0] + 1 {
            return;
        }
        // Coarse search every CORR_STEP samples, refined at the commit.
        if !n.is_multiple_of(CORR_STEP) {
            return;
        }
        let rms = (self.en_sum.max(0.0) / self.en_win as f64).sqrt() as f32;
        let norm = if rms > 0.0 { 1.0 / (HEADER_BITS as f32 * rms) } else { 0.0 };
        let r = self.corr_raw(n) * norm;
        // Peak search: highest correlation within PEAK_HOLD symbols.
        let hold = (PEAK_HOLD_SYMBOLS * self.sps) as u64;
        if let Some((pos, cr, cn)) = self.cand {
            if n > pos + hold {
                self.cand = None;
                self.commit(pos, cr, cn);
            }
        }
        if r >= self.threshold && self.cand.is_none_or(|c| r > c.1) {
            self.cand = Some((n, r, norm));
        }
    }

    /// Unnormalised header correlation for the header ending at `m`.
    fn corr_raw(&self, m: u64) -> f32 {
        let m = m as usize;
        let mut c = 0.0f32;
        for k in 0..HEADER_BITS {
            c += self.corr_sign[k] * self.ring[(m - self.corr_off[k]) % RING];
        }
        c
    }

    fn commit(&mut self, pos: u64, r: f32, norm: f32) {
        // Best sample around the coarse peak, then a parabola.
        let lo = pos.saturating_sub(CORR_STEP).max(self.corr_off[0] as u64 + 1);
        let hi = (pos + CORR_STEP).min(self.n - 1);
        let mut best = (pos, r);
        for m in lo..=hi {
            let v = self.corr_raw(m) * norm;
            if v > best.1 {
                best = (m, v);
            }
        }
        let (pos, r) = best;
        let rp = if pos > lo { self.corr_raw(pos - 1) * norm } else { r };
        let rn = if pos < self.n - 1 { self.corr_raw(pos + 1) * norm } else { r };
        let den = rp - 2.0 * r + rn;
        let frac = if den < 0.0 { (0.5 * (rp - rn) / den).clamp(-0.5, 0.5) } else { 0.0 };
        let peak = pos as f64 + frac as f64;
        self.stats.headers += 1;
        self.pending.push_back(Pending { peak, corr: r, extended: None });
    }

    fn end_index(&self, peak: f64, bits: usize) -> f64 {
        let smax = MAX_SLOPE + SLOPES.iter().fold(0.0f64, |a, &b| a.max(b));
        let omax = TRACK_SPAN + OFFSETS.iter().fold(0.0f64, |a, &b| a.max(b));
        peak + ((bits - (HEADER_BITS - 1)) as f64 * (1.0 + smax) + omax) * self.sps + 2.0
    }

    fn decode_ready(&mut self, out: &mut Vec<SondeFrame>, flush: bool) {
        while let Some(p) = self.pending.front() {
            let bits = if p.extended == Some(true) { FRAME_LEN_EXT * 8 } else { FRAME_LEN * 8 };
            let need = self.end_index(p.peak, bits);
            if need >= self.n as f64 && !flush {
                return;
            }
            let p = self.pending.pop_front().expect("front");
            // Samples too old for the ring: give up.
            if (self.n as f64 - p.peak) + HEADER_BITS as f64 * self.sps + 4.0 >= RING as f64 {
                continue;
            }
            if let Some(f) = self.decode_frame(&p) {
                out.push(f);
            }
        }
    }

    /// Soft symbols for one timing hypothesis; returns the sum of |v|.
    fn soft_bits(&mut self, peak: f64, offset: f64, slope: f64, nbits: usize) -> f32 {
        self.soft.clear();
        let mut q = 0.0f32;
        let step = self.sps * (1.0 + slope);
        for k in 0..nbits {
            let t = peak + (k as f64 - (HEADER_BITS - 1) as f64) * step + offset * self.sps;
            let v = self.at(t);
            q += v.abs();
            self.soft.push(v);
        }
        q
    }

    /// Interpolated boxcar output at fractional work index `t`.
    fn at(&self, t: f64) -> f32 {
        let i = t.floor();
        let fr = (t - i) as f32;
        let i = i as i64;
        let get = |j: i64| -> f32 {
            if j < 0 || j as u64 >= self.n || self.n - j as u64 >= RING as u64 {
                0.0
            } else {
                self.ring[j as usize % RING]
            }
        };
        get(i) * (1.0 - fr) + get(i + 1) * fr
    }

    /// Timing of the frame as a line `offset + slope * (k - 63)` (symbols):
    /// for each segment of TRACK_SEG symbols the start offset that maximises
    /// the sum of |soft value|, then a least-squares line through them.
    fn track(&self, peak: f64, nbits: usize) -> (f64, f64) {
        let nseg = nbits / TRACK_SEG;
        let steps = (2.0 * TRACK_SPAN / TRACK_STEP).round() as usize + 1;
        let (mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut q = vec![0.0f32; steps];
        for seg in 0..nseg {
            for (j, qj) in q.iter_mut().enumerate() {
                let d = -TRACK_SPAN + j as f64 * TRACK_STEP;
                let mut acc = 0.0f32;
                for k in seg * TRACK_SEG..(seg + 1) * TRACK_SEG {
                    acc += self.at(peak + (k as f64 - (HEADER_BITS - 1) as f64 + d) * self.sps).abs();
                }
                *qj = acc;
            }
            let jb = (0..steps).max_by(|&a, &b| q[a].total_cmp(&q[b])).unwrap_or(0);
            let mut d = -TRACK_SPAN + jb as f64 * TRACK_STEP;
            if jb > 0 && jb + 1 < steps {
                let (a, b, c) = (q[jb - 1], q[jb], q[jb + 1]);
                let den = a - 2.0 * b + c;
                if den < 0.0 {
                    d += TRACK_STEP * (0.5 * (a - c) / den).clamp(-0.5, 0.5) as f64;
                }
            }
            let x = (seg * TRACK_SEG + TRACK_SEG / 2) as f64 - (HEADER_BITS - 1) as f64;
            sx += x;
            sy += d;
            sxx += x * x;
            sxy += x * d;
        }
        let n = nseg as f64;
        let den = n * sxx - sx * sx;
        if nseg < 2 || den <= 0.0 {
            return (0.0, 0.0);
        }
        let b = ((n * sxy - sx * sy) / den).clamp(-MAX_SLOPE, MAX_SLOPE);
        let a = ((sy - b * sx) / n).clamp(-TRACK_SPAN, TRACK_SPAN);
        (a, b)
    }

    fn bytes_from_soft(&mut self) {
        self.bytes.clear();
        self.rel.clear();
        for (i, c) in self.soft.chunks(8).enumerate() {
            let mut b = 0u8;
            let mut rel = f32::INFINITY;
            for (k, &v) in c.iter().enumerate() {
                if v > 0.0 {
                    b |= 1 << k;
                }
                rel = rel.min(v.abs());
            }
            self.bytes.push(b ^ MASK[i % 64]);
            self.rel.push(rel);
        }
    }

    fn decode_frame(&mut self, p: &Pending) -> Option<SondeFrame> {
        // Duplicate of a frame already decoded (two peaks on one header).
        if (p.peak - self.last_frame_peak).abs() < 100.0 * self.sps {
            return None;
        }
        let len = if p.extended == Some(true) { FRAME_LEN_EXT } else { FRAME_LEN };
        let mut hyps: Vec<(f32, f64, f64)> = Vec::with_capacity(OFFSETS.len() * SLOPES.len());
        let (o0, s0) = self.track(p.peak, len * 8);
        for &o in &OFFSETS {
            for &s in &SLOPES {
                let q = self.soft_bits(p.peak, o0 + o, s0 + s, FRAME_LEN * 8);
                hyps.push((q, o0 + o, s0 + s));
            }
        }
        // Stable: equal sums keep the order of the grid (nominal first).
        hyps.sort_by(|a, b| b.0.total_cmp(&a.0));
        let rs_ok = |d: &Decoded| d.rs.iter().all(|r| !matches!(r, frame::RsOutcome::Failed));
        // Best hypothesis by soft sum: plain decoding, then erasures.
        let (_, o, s) = hyps[0];
        self.soft_bits(p.peak, o, s, len * 8);
        self.bytes_from_soft();
        let er: Vec<usize> = ERASURES.iter().copied().filter(|&e| e <= self.prm.max_erasures).collect();
        let mut d = frame::decode_with_erasures(&self.bytes, len, &self.rel, &er);
        let mut used = 0;
        if !rs_ok(&d) {
            // Other timings: accepted only if Reed-Solomon corrects both
            // codewords (never on CRC alone, which would multiply the
            // chances of a false CRC by the number of hypotheses).
            for (hi, &(_, o, s)) in hyps.iter().enumerate().skip(1) {
                self.soft_bits(p.peak, o, s, len * 8);
                self.bytes_from_soft();
                let e = frame::decode_with_erasures(&self.bytes, len, &self.rel, &er);
                if rs_ok(&e) {
                    d = e;
                    used = hi;
                    break;
                }
            }
        }
        // Extended frame announced: decode again with the longer span.
        if p.extended.is_none() && frame::looks_extended(d.bytes[frame::TYPE_POS]) {
            self.pending.push_front(Pending { peak: p.peak, corr: p.corr, extended: Some(true) });
            return None;
        }
        if let Some(t) = self.trace.as_mut() {
            t.push(format!(
                "{:8.3} s corr {:.2} carrier {:+.0} Hz header errors {} RS {:?} valid blocks {} (raw {}) hypothesis {} ({:+.2}, {:+.1e}) sum {:.3e}",
                (p.peak - (HEADER_BITS - 1) as f64 * self.sps) / self.work_rate,
                p.corr,
                self.centre_hz,
                d.header_bit_errors,
                d.rs,
                d.valid_blocks(),
                d.valid_raw,
                used,
                hyps[used].1,
                hyps[used].2,
                hyps[used].0
            ));
        }
        if d.valid_blocks() == 0 {
            return None;
        }
        self.last_frame_peak = p.peak;
        self.stats.frames += 1;
        if let Some(st) = &d.status {
            if self.serial.as_deref() != Some(st.serial.as_str()) {
                self.serial = Some(st.serial.clone());
                self.calib = Calibration::new();
            }
            self.calib.add(st.calib_index, &st.calib_bytes);
        }
        let ptu = d.meas.as_ref().and_then(|m| self.calib.ptu(m));
        let time_s = (p.peak - (HEADER_BITS - 1) as f64 * self.sps) / self.work_rate;
        Some(SondeFrame { time_s, corr: p.corr, carrier_hz: self.centre_hz, decoded: d, ptu, calib_count: self.calib.count() })
    }
}
