//! D-STAR GMSK demodulator: complex channel -> soft bits (positive = the
//! upper frequency = 1) with their times.
//!
//! 1. Channel filter +-7 kHz, decimated to ~24 kHz (5 samples per bit).
//! 2. Frequency correction: a "wide" FM discriminator (clipped to +-4
//!    deviations, so noise clicks weigh little) averaged over 64 bits
//!    centred on the sample being corrected (the samples wait half the
//!    window in a delay line): over the bit sync and the scrambled header
//!    this is the carrier offset, measured before the bits that need it.
//!    The board's +-3 kHz are inside the channel filter.
//! 3. The corrected samples through a narrow filter (+-3.6 kHz at -6 dB),
//!    FM discriminator in units of the deviation (1200 Hz), moving average
//!    of one bit, the residual offset removed by a second centred mean (32
//!    bits).
//! 4. Bit clock: a phase accumulator pulled towards the zero crossings
//!    (interpolated), the decision interpolated at mid-bit.

use super::BAUD;
use crate::demod::fast_atan2;
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;

/// Deviation of GMSK at 4800 bit/s with index 0.5, Hz.
const DEV_HZ: f64 = BAUD / 4.0;
/// Working rate (aimed at; the input is decimated by an integer).
const WORK_HZ: f64 = 24_000.0;
const FRONT_CUT_HZ: f64 = 7_000.0;
const FRONT_TRANS_HZ: f64 = 4_000.0;
const NARROW_CUT_HZ: f64 = 3_600.0;
const NARROW_TRANS_HZ: f64 = 2_400.0;
/// Windows of the two centred means, bits.
const AFC_BITS: f64 = 64.0;
const DC_BITS: f64 = 32.0;
/// Clip of the wide discriminator, deviations.
const AFC_CLIP: f32 = 4.0;
/// The correcting phasor's step is renewed this often (samples).
const NCO_EVERY: u32 = 8;
/// Bit clock gain at a zero crossing.
const CLOCK_GAIN: f32 = 0.08;

/// Running mean over `w` values with the value `w/2` back.
struct CentredMean {
    buf: Vec<f32>,
    pos: usize,
    sum: f32,
    back: usize,
    resum: u32,
}

impl CentredMean {
    fn new(w: usize) -> CentredMean {
        let w = w.max(2);
        CentredMean { buf: vec![0.0; w], pos: 0, sum: 0.0, back: w / 2, resum: 0 }
    }

    /// Pushes `x`; returns (the value `back` samples ago, the mean).
    #[inline]
    fn push(&mut self, x: f32) -> (f32, f32) {
        let w = self.buf.len();
        self.sum += x - self.buf[self.pos];
        self.buf[self.pos] = x;
        let newest = self.pos;
        self.pos += 1;
        if self.pos == w {
            self.pos = 0;
            self.resum += 1;
            if self.resum >= 32 {
                self.resum = 0;
                self.sum = self.buf.iter().sum();
            }
        }
        (self.buf[(newest + w - self.back) % w], self.sum / w as f32)
    }
}

pub struct Demod {
    fs_in: f64,
    fs: f64,
    front: FirStage,
    tmp: Vec<f32>,
    prev_w: Complex32,
    disc_k: f32,
    afc: CentredMean,
    /// Complex delay line matching the AFC mean's delay.
    cdelay: Vec<Complex32>,
    cpos: usize,
    /// The correcting phasor, its step per sample (from the offset, renewed
    /// every [`NCO_EVERY`] samples) and the sample count since.
    nco: Complex32,
    nco_step: Complex32,
    nco_n: u32,
    nco_k: f32,
    narrow: Vec<f32>,
    nring: Vec<Complex32>,
    npos: usize,
    prev_n: Complex32,
    post: Vec<f32>,
    post_pos: usize,
    post_sum: f32,
    dc: CentredMean,
    step: f32,
    phase: f32,
    prev_d: f32,
    /// Work samples processed, and the pipeline's delay in them.
    n: u64,
    delay: f64,
}

impl Demod {
    pub fn new(sample_rate: f64) -> Demod {
        let fs_in = sample_rate.clamp(20_000.0, 400_000.0);
        let d = (fs_in / WORK_HZ).round().max(1.0) as usize;
        let fs = fs_in / d as f64;
        let mut front = FirStage::new(d, 4096);
        let ntaps = kaiser_taps(50.0, FRONT_TRANS_HZ / fs_in) | 1;
        front.set_real_taps(&lowpass(FRONT_CUT_HZ / fs_in, ntaps, 50.0));
        let spb = fs / BAUD;
        let nn = kaiser_taps(50.0, NARROW_TRANS_HZ / fs) | 1;
        let narrow = lowpass(NARROW_CUT_HZ / fs, nn, 50.0);
        let afc_w = (AFC_BITS * spb).round() as usize;
        let dc_w = (DC_BITS * spb).round() as usize;
        let lp = spb.round().max(1.0) as usize;
        let afc = CentredMean::new(afc_w);
        let back = afc.back;
        let dcm = CentredMean::new(dc_w);
        let delay = (ntaps as f64 / 2.0) / d as f64 + back as f64 + nn as f64 / 2.0 + lp as f64 / 2.0 + dcm.back as f64;
        Demod {
            fs_in,
            fs,
            front,
            tmp: Vec::with_capacity(8192),
            prev_w: Complex32::new(1.0, 0.0),
            disc_k: (fs / (2.0 * std::f64::consts::PI) / DEV_HZ) as f32,
            afc,
            cdelay: vec![Complex32::new(0.0, 0.0); back],
            cpos: 0,
            nco: Complex32::new(1.0, 0.0),
            nco_step: Complex32::new(1.0, 0.0),
            nco_n: 0,
            nco_k: (2.0 * std::f64::consts::PI * DEV_HZ / fs) as f32,
            nring: vec![Complex32::new(0.0, 0.0); 2 * narrow.len()],
            narrow: narrow.into_iter().rev().collect(),
            npos: 0,
            prev_n: Complex32::new(1.0, 0.0),
            post: vec![0.0; lp],
            post_pos: 0,
            post_sum: 0.0,
            dc: dcm,
            step: (BAUD / fs) as f32,
            phase: 0.0,
            prev_d: 0.0,
            n: 0,
            delay,
        }
    }

    /// Input rate accepted (clamped).
    pub fn input_rate(&self) -> f64 {
        self.fs_in
    }

    /// Channel time processed, s.
    pub fn time(&self) -> f64 {
        self.n as f64 / self.fs
    }

    pub fn heap_bytes(&self) -> usize {
        4 * (self.tmp.capacity() + self.afc.buf.len() + self.dc.buf.len() + self.post.len() + self.narrow.len()) + 8 * (self.cdelay.len() + self.nring.len()) + self.front.taps() * 16
    }

    /// Appends (soft bit, time in s) for the bits decided in `x`.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<(f32, f64)>) {
        let mut tmp = std::mem::take(&mut self.tmp);
        for blk in x.chunks(4096) {
            tmp.clear();
            self.front.process_complex(blk, &mut tmp);
            for p in tmp.as_chunks::<2>().0 {
                self.sample(Complex32::new(p[0], p[1]), out);
            }
        }
        self.tmp = tmp;
    }

    #[inline]
    fn sample(&mut self, c: Complex32, out: &mut Vec<(f32, f64)>) {
        self.n += 1;
        // Wide discriminator -> centred mean = carrier offset (deviations).
        let z = c * self.prev_w.conj();
        let fw = (fast_atan2(z.im, z.re) * self.disc_k).clamp(-AFC_CLIP, AFC_CLIP);
        self.prev_w = c;
        let (_, off) = self.afc.push(fw);
        let cd = std::mem::replace(&mut self.cdelay[self.cpos], c);
        self.cpos += 1;
        if self.cpos == self.cdelay.len() {
            self.cpos = 0;
        }
        // Shift by the offset, narrow filter.
        if self.nco_n == 0 {
            let (s, co) = (-off * self.nco_k).sin_cos();
            self.nco_step = Complex32::new(co, s);
            self.nco /= self.nco.norm().max(1e-6);
        }
        self.nco_n = (self.nco_n + 1) % NCO_EVERY;
        self.nco *= self.nco_step;
        let v = cd * self.nco;
        let n = self.narrow.len();
        self.nring[self.npos] = v;
        self.nring[self.npos + n] = v;
        self.npos += 1;
        if self.npos == n {
            self.npos = 0;
        }
        let w = &self.nring[self.npos..self.npos + n];
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (z, &h) in w.iter().zip(self.narrow.iter()) {
            re += z.re * h;
            im += z.im * h;
        }
        let y = Complex32::new(re, im);
        let z = y * self.prev_n.conj();
        let f = fast_atan2(z.im, z.re) * self.disc_k;
        self.prev_n = y;
        // One bit of moving average, the residual offset removed.
        self.post_sum += f - self.post[self.post_pos];
        self.post[self.post_pos] = f;
        self.post_pos += 1;
        if self.post_pos == self.post.len() {
            self.post_pos = 0;
            self.post_sum = self.post.iter().sum();
        }
        let (xc, dc) = self.dc.push(self.post_sum / self.post.len() as f32);
        let d = xc - dc;
        // Bit clock.
        let p0 = self.phase;
        let mut p = p0 + self.step;
        if (d >= 0.0) != (self.prev_d >= 0.0) && d != self.prev_d {
            let after = d / (d - self.prev_d);
            let mut pc = p - after * self.step;
            if pc >= 0.5 {
                pc -= 1.0;
            } else if pc < -0.5 {
                pc += 1.0;
            }
            p -= (CLOCK_GAIN * pc).clamp(-0.05, 0.05);
        }
        if p0 < 0.5 && p >= 0.5 {
            let u = ((0.5 - p0) / (p - p0)).clamp(0.0, 1.0);
            let v = self.prev_d + u * (d - self.prev_d);
            let t = (self.n as f64 - 1.0 + u as f64 - self.delay) / self.fs;
            out.push((v, t.max(0.0)));
        }
        if p >= 1.0 {
            p -= 1.0;
        }
        self.phase = p;
        self.prev_d = d;
    }
}
