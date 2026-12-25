//! Digital down-converter: NCO frequency shift + integer decimation.
//!
//! This is the only code in the crate that runs at the full input rate, so its
//! structure is chosen for throughput:
//!
//! * **Stage 1** is a *frequency-translating* decimating FIR. Instead of
//!   multiplying every input sample by the NCO (a complex multiply per sample
//!   at up to 20 MS/s), the NCO is folded into the filter: the taps are the
//!   low-pass prototype modulated to the channel offset,
//!   `c[k] = h[k] * exp(j*w*k)`, and only the decimated outputs are
//!   multiplied by `exp(-j*w*n)`. The full-rate work is then just the i8 -> f32
//!   conversion (a plain widening loop) and, per output, two contiguous dot
//!   products over the interleaved window, computed only at the output
//!   instants. Both loops auto-vectorize to AVX2/FMA.
//! * **Stage 2** is a real-tap decimate-by-4 FIR at the stage-1 rate
//!   (<= ~1 MS/s) that sets the final anti-alias response.
//!
//! The output rotator is a phase accumulator advanced once per stage-1 output,
//! so the phase is continuous across blocks of any length and across offset
//! changes (new taps take effect immediately; the rotator phase never jumps).

use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Stopband attenuation of both decimation stages.
const ATTEN_DB: f64 = 60.0;
/// Fraction of the output rate that is kept alias-free (passband = +-0.4*rate).
const PASS_FRACTION: f64 = 0.4;
/// Complex input samples converted per inner iteration (keeps the working set in L1/L2).
const CHUNK: usize = 2048;
/// Decimation of the second stage.
const D2: usize = 4;

/// Decimation plan actually in use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DdcInfo {
    pub input_rate: f64,
    pub decim1: usize,
    pub taps1: usize,
    pub decim2: usize,
    pub taps2: usize,
    pub output_rate: f64,
}

#[derive(Clone)]
pub struct Ddc {
    input_rate: f64,
    offset: f64,
    d1: usize,
    d2: usize,
    output_rate: f64,
    /// Stage-1 low-pass prototype, with the 1/128 i8 scale folded in.
    proto1: Vec<f32>,
    s1: FirStage,
    s2: FirStage,
    mid: Vec<f32>,
    tmp: Vec<f32>,
    rot: (f64, f64),
    rot_step: (f64, f64),
    renorm: u32,
    pending: Option<i8>,
}

impl Ddc {
    /// Builds a DDC whose output rate is the smallest `input_rate / (d1*d2)`
    /// that is still >= `target_rate` (when the input rate allows it).
    pub fn new(input_rate: f64, target_rate: f64, offset_hz: f64) -> Self {
        Self::with_spec(input_rate, target_rate, offset_hz, PASS_FRACTION, ATTEN_DB)
    }

    /// As [`Ddc::new`], with the alias-free passband (`pass_fraction` of the
    /// output rate, either side) and the stopband attenuation of both stages
    /// chosen by the caller.
    pub fn with_spec(input_rate: f64, target_rate: f64, offset_hz: f64, pass_fraction: f64, atten_db: f64) -> Self {
        let fs = input_rate.max(1.0);
        let target = target_rate.clamp(1.0, fs);
        let (d1, d2) = if fs / (D2 as f64 * target) >= 1.0 {
            ((fs / (D2 as f64 * target)).floor() as usize, D2)
        } else {
            (1, ((fs / target).floor() as usize).max(1))
        };
        Self::with_plan(fs, d1, d2, offset_hz, pass_fraction, atten_db)
    }

    /// As [`Ddc::with_spec`], with the split between the two stages that
    /// costs least: for a slice some 1/4 to 1/8 of the input the second
    /// stage of 4 leaves the first with nothing to do, and the work at the
    /// full rate.
    pub fn cheapest(input_rate: f64, target_rate: f64, offset_hz: f64, pass_fraction: f64, atten_db: f64) -> Self {
        let fs = input_rate.max(1.0);
        let target = target_rate.clamp(1.0, fs);
        let cost = |d1: usize, d2: usize| {
            let (fs1, out) = (fs / d1 as f64, fs / (d1 * d2) as f64);
            let fp = pass_fraction * out;
            let n1 = if d1 == 1 { 16 } else { kaiser_taps(atten_db, (fs1 - 2.0 * fp) / fs) };
            let n2 = kaiser_taps(atten_db, (out - 2.0 * fp) / fs1);
            // Taps in vector code (complex ones count twice), the rotation
            // of each middle sample about as much as 60 of them.
            fs1 * (2 * n1 + 60) as f64 + out * n2 as f64
        };
        let mut plans: Vec<(usize, usize)> = (1..=4).map(|d2| ((fs / (d2 as f64 * target)).floor() as usize, d2)).filter(|p| p.0 >= 1).collect();
        // The slowest output comes first: the caller works at that rate.
        plans.sort_by(|a, b| (b.0 * b.1).cmp(&(a.0 * a.1)).then(cost(a.0, a.1).total_cmp(&cost(b.0, b.1))));
        let best = plans.first().map(|p| p.0 * p.1);
        plans.retain(|p| best.is_some_and(|b| p.0 * p.1 * 10 >= b * 9));
        match plans.into_iter().min_by(|a, b| cost(a.0, a.1).total_cmp(&cost(b.0, b.1))) {
            Some((d1, d2)) => Self::with_plan(fs, d1, d2, offset_hz, pass_fraction, atten_db),
            None => Self::with_spec(input_rate, target_rate, offset_hz, pass_fraction, atten_db),
        }
    }

    fn with_plan(fs: f64, d1: usize, d2: usize, offset_hz: f64, pass_fraction: f64, atten_db: f64) -> Self {
        let fs1 = fs / d1 as f64;
        let out = fs1 / d2 as f64;
        let fp = pass_fraction.clamp(0.05, 0.49) * out;

        // Stage 1: cutoff at fs1/2, stopband begins at fs1 - fp (first alias
        // band that folds into the kept +-fp).
        let tw1 = (fs1 - 2.0 * fp) / fs;
        let n1 = if d1 == 1 { 1 } else { kaiser_taps(atten_db, tw1) };
        let mut proto1 = if d1 == 1 {
            vec![1.0]
        } else {
            lowpass(0.5 / d1 as f64, n1, atten_db)
        };
        for v in &mut proto1 {
            *v /= 128.0;
        }
        // Stage 2: passband fp, stopband out - fp.
        let mut s2 = FirStage::new(d2, CHUNK);
        if d2 > 1 {
            let tw2 = (out - 2.0 * fp) / fs1;
            let n2 = kaiser_taps(atten_db, tw2);
            s2.set_real_taps(&lowpass(0.5 / d2 as f64, n2, atten_db));
        } else {
            s2.set_real_taps(&[1.0]);
        }
        let mut ddc = Ddc {
            input_rate: fs,
            offset: 0.0,
            d1,
            d2,
            output_rate: out,
            proto1,
            s1: FirStage::new(d1, CHUNK),
            s2,
            mid: Vec::with_capacity(2 * (CHUNK / d1 + 2)),
            tmp: Vec::with_capacity(2 * (CHUNK / d1 / d2.max(1) + 2)),
            rot: (1.0, 0.0),
            rot_step: (1.0, 0.0),
            renorm: 0,
            pending: None,
        };
        ddc.set_offset(offset_hz);
        ddc
    }

    /// Changes the channel offset (Hz, relative to the centre). Phase-continuous.
    pub fn set_offset(&mut self, hz: f64) {
        let lim = self.input_rate / 2.0;
        self.offset = hz.clamp(-lim, lim);
        let w = 2.0 * PI * self.offset / self.input_rate;
        self.s1.set_shifted_taps(&self.proto1, w);
        let p = -w * self.d1 as f64;
        self.rot_step = (p.cos(), p.sin());
    }

    pub fn offset(&self) -> f64 {
        self.offset
    }

    pub fn output_rate(&self) -> f64 {
        self.output_rate
    }

    pub fn info(&self) -> DdcInfo {
        DdcInfo {
            input_rate: self.input_rate,
            decim1: self.d1,
            taps1: self.s1.taps(),
            decim2: self.d2,
            taps2: self.s2.taps(),
            output_rate: self.output_rate,
        }
    }

    /// Consumes interleaved i8 IQ (any length, an odd trailing byte is kept
    /// for the next call) and appends baseband samples to `out`.
    /// Full scale (|i8| = 128) maps to magnitude 1.0.
    pub fn process(&mut self, iq: &[i8], out: &mut Vec<Complex32>) {
        let mut iq = iq;
        if let Some(b) = self.pending.take() {
            match iq.first() {
                None => {
                    self.pending = Some(b);
                    return;
                }
                Some(&q) => {
                    self.process_even(&[b, q], out);
                    iq = &iq[1..];
                }
            }
        }
        let even = iq.len() & !1;
        self.process_even(&iq[..even], out);
        if even < iq.len() {
            self.pending = Some(iq[even]);
        }
    }

    fn process_even(&mut self, iq: &[i8], out: &mut Vec<Complex32>) {
        for blk in iq.chunks(CHUNK * 2) {
            self.mid.clear();
            self.s1.process_i8(blk, &mut self.mid);
            self.rotate_mid();
            self.tmp.clear();
            self.s2.process_f32(&self.mid, &mut self.tmp);
            out.extend(self.tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
        }
    }

    /// NCO at the stage-1 output rate: multiplies each output by exp(-j*w*n).
    fn rotate_mid(&mut self) {
        let (sr, si) = self.rot_step;
        let (mut cr, mut ci) = self.rot;
        for p in self.mid.as_chunks_mut::<2>().0 {
            let (r, i) = (p[0] as f64, p[1] as f64);
            p[0] = (r * cr - i * ci) as f32;
            p[1] = (r * ci + i * cr) as f32;
            let nr = cr * sr - ci * si;
            ci = cr * si + ci * sr;
            cr = nr;
            self.renorm += 1;
            if self.renorm == 1024 {
                self.renorm = 0;
                let m = (cr * cr + ci * ci).sqrt();
                cr /= m;
                ci /= m;
            }
        }
        self.rot = (cr, ci);
    }
}

/// Integer decimation of a complex baseband stream (real low-pass taps,
/// computed only at the output instants): the second stage of a shared
/// front end (a wide slice, then a narrower channel from it).
pub struct Decim {
    st: FirStage,
    output_rate: f64,
    tmp: Vec<f32>,
}

impl Decim {
    /// Decimation `floor(input_rate / target_rate)` (at least 1); the
    /// passband is `PASS_FRACTION` of the output rate, `ATTEN_DB` beyond.
    pub fn new(input_rate: f64, target_rate: f64) -> Decim {
        let d = Self::factor(input_rate, target_rate);
        let out = input_rate / d as f64;
        let mut st = FirStage::new(d, CHUNK);
        if d > 1 {
            let fp = PASS_FRACTION * out;
            let tw = (out - 2.0 * fp) / input_rate;
            st.set_real_taps(&lowpass(0.5 / d as f64, kaiser_taps(ATTEN_DB, tw), ATTEN_DB));
        } else {
            st.set_real_taps(&[1.0]);
        }
        Decim { st, output_rate: out, tmp: Vec::with_capacity(2 * CHUNK) }
    }

    fn factor(input_rate: f64, target_rate: f64) -> usize {
        ((input_rate / target_rate.max(1.0)).floor() as usize).max(1)
    }

    /// The output rate a decimator built with these rates has.
    pub fn output_rate_for(input_rate: f64, target_rate: f64) -> f64 {
        input_rate / Self::factor(input_rate, target_rate) as f64
    }

    pub fn output_rate(&self) -> f64 {
        self.output_rate
    }

    /// Appends the decimated samples of `x` to `out` (any block length).
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Complex32>) {
        for c in x.chunks(CHUNK) {
            self.tmp.clear();
            self.st.process_complex(c, &mut self.tmp);
            out.extend(self.tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(fs: f64, f: f64, amp: f64, n: usize) -> Vec<i8> {
        let mut v = Vec::with_capacity(2 * n);
        for i in 0..n {
            let p = 2.0 * PI * f * i as f64 / fs;
            v.push((amp * 128.0 * p.cos()).round().clamp(-128.0, 127.0) as i8);
            v.push((amp * 128.0 * p.sin()).round().clamp(-128.0, 127.0) as i8);
        }
        v
    }

    #[test]
    fn the_cheapest_split_filters_the_same() {
        for (fs, target) in [(2e6, 434e3), (12.5e6, 434e3), (2e6, 815e3), (20e6, 600e3), (2e6, 1.9e6)] {
            let mut d = Ddc::cheapest(fs, target, 300e3, 0.36, 60.0);
            let out = d.output_rate();
            assert!(out >= target && (out < 1.35 * target || fs < 3.0 * target), "{fs} {target}: {:?}", d.info());
            // A tone in the passband stays, one that would fold into it goes.
            for (f, want) in [(300e3 + 0.35 * out, 0.5), (300e3 - 0.65 * out, 0.0)] {
                if f.abs() > fs / 2.0 || out > 0.9 * fs {
                    continue;
                }
                let mut y = Vec::new();
                d.process(&tone(fs, f, 0.5, 60_000), &mut y);
                let n = y.len() / 2;
                let mag = (y[n..].iter().map(|c| c.norm_sqr()).sum::<f32>() / n as f32).sqrt();
                assert!((mag - want).abs() < 0.01, "{fs} {target} {f}: {mag}");
            }
        }
    }

    #[test]
    fn decim_keeps_passband_tone_and_rejects_far_tone() {
        let fs = 260_416.0;
        let mut d = Decim::new(fs, 72_000.0);
        assert!((d.output_rate() - Decim::output_rate_for(fs, 72_000.0)).abs() < 1e-9);
        let tone = |f: f64, n: usize| -> Vec<Complex32> { (0..n).map(|i| Complex32::from_polar(0.5, (2.0 * PI * f * i as f64 / fs) as f32)).collect() };
        let mut y = Vec::new();
        d.process(&tone(10_000.0, 100_000), &mut y);
        let mag: f32 = y[200..].iter().map(|c| c.norm()).sum::<f32>() / (y.len() - 200) as f32;
        assert!((mag - 0.5).abs() < 0.01, "mag = {mag}");
        let mut y = Vec::new();
        // Split in odd pieces: the same output as in one piece.
        let x = tone(80_000.0, 100_000);
        let mut z = Vec::new();
        Decim::new(fs, 72_000.0).process(&x, &mut z);
        for c in x.chunks(777) {
            d.process(c, &mut y);
        }
        let p: f32 = y[200..].iter().map(|c| c.norm_sqr()).sum::<f32>() / (y.len() - 200) as f32;
        assert!(10.0 * (p / 0.25).log10() < -50.0, "leak {} dB", 10.0 * (p / 0.25).log10());
        let p2: f32 = z[200..].iter().map(|c| c.norm_sqr()).sum::<f32>() / (z.len() - 200) as f32;
        assert!((p - p2).abs() < 1e-6);
    }

    #[test]
    fn shifts_tone_to_expected_baseband_frequency() {
        let fs = 2_000_000.0;
        let mut ddc = Ddc::new(fs, 48_000.0, 300_000.0);
        let x = tone(fs, 301_000.0, 0.5, 400_000);
        let mut y = Vec::new();
        ddc.process(&x, &mut y);
        let rate = ddc.output_rate();
        // Skip the filter transient, then measure the average phase step.
        let y = &y[200..];
        let mut acc = Complex32::new(0.0, 0.0);
        for w in y.windows(2) {
            acc += w[1] * w[0].conj();
        }
        let f = acc.arg() as f64 * rate / (2.0 * PI);
        assert!((f - 1000.0).abs() < 1.0, "f = {f}");
        let mag: f32 = y.iter().map(|c| c.norm()).sum::<f32>() / y.len() as f32;
        assert!((mag - 0.5).abs() < 0.01, "mag = {mag}");
    }

    #[test]
    fn rejects_out_of_channel_tone() {
        let fs = 10_000_000.0;
        let mut ddc = Ddc::new(fs, 48_000.0, 0.0);
        // 2 MHz away: must be attenuated by the decimation chain.
        let x = tone(fs, 2_000_000.0 + 1_000.0, 0.9, 1_000_000);
        let mut y = Vec::new();
        ddc.process(&x, &mut y);
        let p: f32 = y[100..].iter().map(|c| c.norm_sqr()).sum::<f32>() / (y.len() - 100) as f32;
        assert!(10.0 * p.log10() < -55.0, "leak {} dB", 10.0 * p.log10());
    }

    #[test]
    fn offset_change_is_phase_continuous() {
        let fs = 2_000_000.0;
        let f0 = 250_000.0;
        let mut ddc = Ddc::new(fs, 48_000.0, f0);
        let x = tone(fs, f0, 0.5, 600_000);
        let mut y = Vec::new();
        ddc.process(&x[..600_000], &mut y);
        let switch = y.len();
        ddc.set_offset(f0 + 1_000.0);
        ddc.process(&x[600_000..], &mut y);
        // Steady-state step after the change: tone now at -1 kHz.
        let steady = y[switch + 200..]
            .windows(2)
            .map(|w| (w[1] - w[0]).norm())
            .fold(0.0f32, f32::max);
        let around = y[switch - 50..switch + 200]
            .windows(2)
            .map(|w| (w[1] - w[0]).norm())
            .fold(0.0f32, f32::max);
        assert!(around <= steady * 1.5 + 1e-3, "around {around} steady {steady}");
        let mag_min = y[switch - 50..].iter().map(|c| c.norm()).fold(f32::MAX, f32::min);
        assert!(mag_min > 0.45, "magnitude dip {mag_min}");
    }
}
