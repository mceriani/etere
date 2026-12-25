//! Cheap search of narrow emissions over the whole recorded band: an FFT of
//! ~1 kHz bins computed on a small share of the samples (about 50 per
//! second), averaged; candidates are local maxima of the spectrum smoothed
//! over ~5 kHz that stand above the local floor by `MIN_EXCESS_DB` and whose
//! width fits an RS41 (`MIN_WIDTH_HZ`..`MAX_WIDTH_HZ`). Every candidate must
//! then be confirmed by the receiver (header and verified blocks): the
//! search itself announces nothing.

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

const BIN_HZ: f64 = 1_000.0;
const FFTS_PER_S: f64 = 50.0;
const SMOOTH_HZ: f64 = 5_000.0;
/// Floor: median of segments of this width, interpolated.
const FLOOR_SEG_HZ: f64 = 100_000.0;
pub const MIN_EXCESS_DB: f64 = 3.0;
pub const MIN_WIDTH_HZ: f64 = 3_000.0;
pub const MAX_WIDTH_HZ: f64 = 25_000.0;
/// Share of the band kept at each edge (anti-alias roll-off).
const EDGE_FRACTION: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Offset from the centre of the recording (Hz).
    pub offset_hz: f64,
    pub excess_db: f64,
    pub width_hz: f64,
}

pub struct BandSearch {
    rate: f64,
    n: usize,
    fft: Arc<dyn Fft<f32>>,
    win: Vec<f32>,
    buf: Vec<Complex32>,
    acc: Vec<f64>,
    count: u32,
    hop: usize,
    /// Position in the current hop (complex samples).
    pos: usize,
    pending: Option<i8>,
}

impl BandSearch {
    pub fn new(rate: f64) -> Self {
        let n = (rate / BIN_HZ).log2().round().exp2() as usize;
        let n = n.clamp(256, 1 << 16);
        BandSearch {
            rate,
            n,
            fft: FftPlanner::new().plan_fft_forward(n),
            win: (0..n).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()) as f32).collect(),
            buf: Vec::with_capacity(n),
            acc: vec![0.0; n],
            count: 0,
            hop: ((rate / FFTS_PER_S) as usize).max(n),
            pos: 0,
            pending: None,
        }
    }

    pub fn reset(&mut self) {
        self.acc.fill(0.0);
        self.count = 0;
    }

    pub fn ffts(&self) -> u32 {
        self.count
    }

    pub fn bin_hz(&self) -> f64 {
        self.rate / self.n as f64
    }

    /// Interleaved i8 IQ at the recording rate.
    pub fn process(&mut self, iq: &[i8]) {
        let mut iq = iq;
        if let Some(b) = self.pending.take() {
            if let Some(&q) = iq.first() {
                self.sample(b, q);
                iq = &iq[1..];
            } else {
                self.pending = Some(b);
                return;
            }
        }
        let mut i = 0;
        while i + 1 < iq.len() {
            // Skip quickly to the next FFT window.
            if self.pos >= self.n {
                let skip = (self.hop - self.pos).min((iq.len() - i) / 2);
                self.pos += skip;
                i += 2 * skip;
                if self.pos == self.hop {
                    self.pos = 0;
                }
                continue;
            }
            self.sample(iq[i], iq[i + 1]);
            i += 2;
        }
        if i < iq.len() {
            self.pending = Some(iq[i]);
        }
    }

    fn sample(&mut self, a: i8, b: i8) {
        if self.pos < self.n {
            self.buf.push(Complex32::new(a as f32, b as f32) * self.win[self.pos]);
            if self.buf.len() == self.n {
                self.fft.process(&mut self.buf);
                for (s, c) in self.acc.iter_mut().zip(&self.buf) {
                    *s += c.norm_sqr() as f64;
                }
                self.count += 1;
                self.buf.clear();
            }
        }
        self.pos += 1;
        if self.pos == self.hop {
            self.pos = 0;
        }
    }

    /// Averaged spectrum in order of increasing frequency (index 0 = -rate/2).
    fn spectrum(&self) -> Vec<f64> {
        let n = self.n;
        (0..n).map(|i| self.acc[(i + n / 2) % n] / self.count.max(1) as f64).collect()
    }

    pub fn candidates(&self) -> Vec<Candidate> {
        if self.count == 0 {
            return Vec::new();
        }
        let n = self.n;
        let bin = self.bin_hz();
        let p = self.spectrum();
        // Smoothed spectrum.
        let half = ((SMOOTH_HZ / bin / 2.0).round() as usize).max(1);
        let mut sm = vec![0.0f64; n];
        for (i, v) in sm.iter_mut().enumerate() {
            let (a, b) = (i.saturating_sub(half), (i + half).min(n - 1));
            *v = p[a..=b].iter().sum::<f64>() / (b - a + 1) as f64;
        }
        // Floor: medians of segments, linear between their centres.
        let seg = ((FLOOR_SEG_HZ / bin) as usize).clamp(16, n);
        let nseg = n.div_ceil(seg);
        let meds: Vec<f64> = (0..nseg)
            .map(|s| {
                let mut v: Vec<f64> = sm[s * seg..((s + 1) * seg).min(n)].to_vec();
                let m = v.len() / 2;
                v.select_nth_unstable_by(m, |a, b| a.total_cmp(b));
                v[m]
            })
            .collect();
        let floor = |i: usize| -> f64 {
            let x = (i as f64 + 0.5) / seg as f64 - 0.5;
            let k = x.floor().clamp(0.0, (nseg - 1) as f64) as usize;
            let k2 = (k + 1).min(nseg - 1);
            let t = (x - k as f64).clamp(0.0, 1.0);
            meds[k] * (1.0 - t) + meds[k2] * t
        };
        let ex: Vec<f64> = (0..n).map(|i| 10.0 * (sm[i] / floor(i).max(1e-30)).log10()).collect();
        let edge = ((EDGE_FRACTION * n as f64) as usize).max(half + 1);
        let mut out = Vec::new();
        let mut i = edge;
        while i < n - edge {
            if ex[i] < MIN_EXCESS_DB {
                i += 1;
                continue;
            }
            // Region above half the threshold around this point.
            let mut j = i;
            while j + 1 < n - edge && ex[j + 1] >= MIN_EXCESS_DB / 2.0 {
                j += 1;
            }
            let mut a = i;
            while a > edge && ex[a - 1] >= MIN_EXCESS_DB / 2.0 {
                a -= 1;
            }
            // Width measured on the raw spectrum (3 dB over the floor).
            let width = (a..=j).filter(|&k| p[k] >= 2.0 * floor(k)).count() as f64 * bin;
            let k = (a..=j).max_by(|&x, &y| ex[x].total_cmp(&ex[y])).unwrap_or(i);
            if (MIN_WIDTH_HZ..=MAX_WIDTH_HZ).contains(&width) {
                let (mut sw, mut swf) = (0.0, 0.0);
                for (q, &pq) in p.iter().enumerate().take(j + 1).skip(a) {
                    let w = (pq - floor(q)).max(0.0);
                    sw += w;
                    swf += w * (q as f64 - n as f64 / 2.0) * bin;
                }
                if sw > 0.0 {
                    out.push(Candidate { offset_hz: swf / sw, excess_db: ex[k], width_hz: width });
                }
            }
            i = j + 1;
        }
        out
    }
}
