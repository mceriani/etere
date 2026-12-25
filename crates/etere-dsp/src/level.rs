//! ADC level meter on raw interleaved i8 IQ: peak, RMS and fraction of
//! components at the rails, accumulated between resets.
//!
//! References (same as the rest of the crate, 128 counts = 1.0):
//! * `peak_dbfs`: largest single component |I| or |Q| relative to the rail
//!   (128 counts = 0 dBFS). This is the number that predicts clipping.
//! * `rms_dbfs`: mean complex power `I^2 + Q^2`, so a full-scale complex tone
//!   reads ~0 dBFS, consistent with `Spectrum` and `Receiver::signal_level_dbfs`.
//! * `clip_fraction`: fraction of *components* (I and Q counted separately)
//!   that sit at the rails, i.e. >= +127 or <= -127.
//! * `dc_dbfs`: the larger of |mean(I)| and |mean(Q)| relative to the rail.
//!   At low gain the HackRF's DC offset dominates the converter, so `peak_dbfs`
//!   and `rms_dbfs` there describe DC, not signal.
//! * `ac_peak_dbfs` / `ac_rms_dbfs`: the same as `peak_dbfs` / `rms_dbfs`
//!   with the mean of each component removed (the signal part). The DC offset
//!   sits after the mixer, so it scales with the VGA but not with the LNA.
//!
//! Cost control: with a stride of `s` the meter looks at one 1024-byte segment
//! (512 complex samples) out of every `s` segments. The selection follows the
//! absolute byte position, so it does not depend on how the stream is split
//! into blocks. Stride 1 (the default) processes every sample; the inner loop
//! is a plain widening loop that auto-vectorizes.

/// Bytes per examined segment.
pub const SEGMENT_BYTES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdcReading {
    /// Largest |I| or |Q| including DC (predicts clipping).
    pub peak_dbfs: f32,
    /// Mean complex power including DC.
    pub rms_dbfs: f32,
    pub clip_fraction: f32,
    /// Complex samples actually examined since the last reset.
    pub samples: u64,
    /// DC offset: max(|mean I|, |mean Q|), dBFS.
    pub dc_dbfs: f32,
    /// Largest deviation of I or Q from its own mean, dBFS.
    pub ac_peak_dbfs: f32,
    /// Mean complex power with the DC removed, dBFS.
    pub ac_rms_dbfs: f32,
}

#[derive(Clone, Debug)]
pub struct AdcMeter {
    stride: usize,
    /// Byte position inside the current period of `SEGMENT_BYTES * stride`.
    phase: usize,
    peak: u8,
    sum_sq: u64,
    components: u64,
    clipped: u64,
    sum_i: i64,
    sum_q: i64,
    n_i: u64,
    n_q: u64,
    /// min / max of I and Q.
    min_i: i8,
    max_i: i8,
    min_q: i8,
    max_q: i8,
}

impl Default for AdcMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl AdcMeter {
    /// Meter that examines every sample.
    pub fn new() -> Self {
        Self::with_stride(1)
    }

    /// Meter that examines one 1024-byte segment out of every `stride`.
    pub fn with_stride(stride: usize) -> Self {
        AdcMeter {
            stride: stride.max(1),
            phase: 0,
            peak: 0,
            sum_sq: 0,
            components: 0,
            clipped: 0,
            sum_i: 0,
            sum_q: 0,
            n_i: 0,
            n_q: 0,
            min_i: i8::MAX,
            max_i: i8::MIN,
            min_q: i8::MAX,
            max_q: i8::MIN,
        }
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Clears the accumulated statistics (the segment phase is kept).
    pub fn reset(&mut self) {
        *self = AdcMeter { stride: self.stride, phase: self.phase, ..Self::with_stride(self.stride) };
    }

    /// Accumulates a block of interleaved i8 IQ.
    pub fn process(&mut self, iq: &[i8]) {
        let period = SEGMENT_BYTES * self.stride;
        let mut rest = iq;
        while !rest.is_empty() {
            if self.phase < SEGMENT_BYTES {
                let take = (SEGMENT_BYTES - self.phase).min(rest.len());
                // Byte parity of the absolute position tells I from Q.
                self.accumulate(&rest[..take], self.phase % 2 == 1);
                rest = &rest[take..];
                self.phase += take;
            } else {
                let skip = (period - self.phase).min(rest.len());
                rest = &rest[skip..];
                self.phase += skip;
            }
            if self.phase >= period {
                self.phase = 0;
            }
        }
    }

    #[inline]
    fn accumulate(&mut self, x: &[i8], starts_with_q: bool) {
        let mut x = x;
        if starts_with_q {
            if let Some((&q, rest)) = x.split_first() {
                self.scalar(q, false);
                x = rest;
            }
        }
        // 32 lanes: even = I, odd = Q. Two single-width passes vectorize
        // (min/max in i8 written as selects; sums in i32). A segment holds at
        // most 32 blocks, so no lane counter or sum can overflow.
        let (blocks, tail) = x.as_chunks::<32>();
        let mut mn = [i8::MAX; 32];
        let mut mx = [i8::MIN; 32];
        let mut rails = [0u8; 32];
        for b in blocks {
            for l in 0..32 {
                let v = b[l];
                mn[l] = if v < mn[l] { v } else { mn[l] };
                mx[l] = if v > mx[l] { v } else { mx[l] };
                rails[l] += ((v == i8::MAX) | (v <= -127)) as u8;
            }
        }
        let mut sum = [0i32; 32];
        let mut sq = [0i32; 32];
        for b in blocks {
            for l in 0..32 {
                let v = b[l] as i32;
                sum[l] += v;
                sq[l] += v * v;
            }
        }
        if !blocks.is_empty() {
            let nb = blocks.len() as u64;
            self.components += 32 * nb;
            for l in 0..32 {
                let pk = (mn[l] as i16).unsigned_abs().max((mx[l] as i16).unsigned_abs()) as u8;
                self.peak = self.peak.max(pk);
                self.sum_sq += sq[l] as u64;
                self.clipped += rails[l] as u64;
                if l % 2 == 0 {
                    self.sum_i += sum[l] as i64;
                    self.n_i += nb;
                    self.min_i = self.min_i.min(mn[l]);
                    self.max_i = self.max_i.max(mx[l]);
                } else {
                    self.sum_q += sum[l] as i64;
                    self.n_q += nb;
                    self.min_q = self.min_q.min(mn[l]);
                    self.max_q = self.max_q.max(mx[l]);
                }
            }
        }
        for (k, &v) in tail.iter().enumerate() {
            self.scalar(v, k % 2 == 0);
        }
    }

    fn scalar(&mut self, v: i8, is_i: bool) {
        let a = v.unsigned_abs();
        self.peak = self.peak.max(a);
        self.sum_sq += (v as i32 * v as i32) as u64;
        self.clipped += (a >= 127) as u64;
        self.components += 1;
        if is_i {
            self.sum_i += v as i64;
            self.n_i += 1;
            self.min_i = self.min_i.min(v);
            self.max_i = self.max_i.max(v);
        } else {
            self.add_q(v);
        }
    }

    fn add_q(&mut self, q: i8) {
        self.sum_q += q as i64;
        self.n_q += 1;
        self.min_q = self.min_q.min(q);
        self.max_q = self.max_q.max(q);
    }

    /// Statistics since the last reset. With no data, levels read -200 dBFS.
    pub fn reading(&self) -> AdcReading {
        let db = |p: f64| if p > 0.0 { (10.0 * p.log10()) as f32 } else { -200.0 };
        let samples = self.components / 2;
        let (rms, clip) = if self.components > 0 {
            (
                self.sum_sq as f64 / (samples.max(1) as f64 * 128.0 * 128.0),
                self.clipped as f32 / self.components as f32,
            )
        } else {
            (0.0, 0.0)
        };
        let pk = self.peak as f64 / 128.0;
        let mi = if self.n_i > 0 { self.sum_i as f64 / self.n_i as f64 } else { 0.0 };
        let mq = if self.n_q > 0 { self.sum_q as f64 / self.n_q as f64 } else { 0.0 };
        let dc = mi.abs().max(mq.abs()) / 128.0;
        let dev = |mn: i8, mx: i8, m: f64| if mx >= mn { (mx as f64 - m).max(m - mn as f64) } else { 0.0 };
        let ac_pk = dev(self.min_i, self.max_i, mi).max(dev(self.min_q, self.max_q, mq)) / 128.0;
        let ac_rms = (rms - (mi * mi + mq * mq) / (128.0 * 128.0)).max(0.0);
        AdcReading {
            peak_dbfs: db(pk * pk),
            rms_dbfs: db(rms),
            clip_fraction: clip,
            samples,
            dc_dbfs: db(dc * dc),
            ac_peak_dbfs: db(ac_pk * ac_pk),
            ac_rms_dbfs: db(ac_rms),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{generate, SignalSpec};

    #[test]
    fn full_scale_tone_and_half_scale() {
        let iq = generate(&SignalSpec { amplitude: 127.0 / 128.0, offset_hz: 12_345.0, ..SignalSpec::default() }, 100_000);
        let mut m = AdcMeter::new();
        m.process(&iq);
        let r = m.reading();
        assert!(r.peak_dbfs > -0.1 && r.peak_dbfs <= 0.0, "{r:?}");
        assert!((r.rms_dbfs - 20.0 * (127.0f32 / 128.0).log10()).abs() < 0.05, "{r:?}");
        assert!(r.clip_fraction > 0.0);
        m.reset();
        let iq = generate(&SignalSpec { amplitude: 0.5, offset_hz: 12_345.0, ..SignalSpec::default() }, 100_000);
        m.process(&iq);
        let r = m.reading();
        assert!((r.rms_dbfs + 6.02).abs() < 0.05, "{r:?}");
        assert!((r.peak_dbfs + 6.02).abs() < 0.1, "{r:?}");
        assert_eq!(r.clip_fraction, 0.0);
    }

    #[test]
    fn clip_fraction_counts_rails() {
        let mut iq = vec![10i8; 10_000];
        for v in iq.iter_mut().step_by(10) {
            *v = -128;
        }
        let mut m = AdcMeter::new();
        m.process(&iq);
        let r = m.reading();
        assert!((r.clip_fraction - 0.1).abs() < 1e-6);
        assert_eq!(r.peak_dbfs, 0.0);
    }

    #[test]
    fn stride_is_block_independent_and_close_to_full() {
        let iq = generate(&SignalSpec { amplitude: 0.3, noise_rms: 0.05, offset_hz: 1e3, ..SignalSpec::default() }, 400_000);
        let mut a = AdcMeter::with_stride(8);
        a.process(&iq);
        let mut b = AdcMeter::with_stride(8);
        for c in iq.chunks(777) {
            b.process(c);
        }
        assert_eq!(a.reading(), b.reading());
        let mut full = AdcMeter::new();
        full.process(&iq);
        let (ra, rf) = (a.reading(), full.reading());
        assert!((ra.rms_dbfs - rf.rms_dbfs).abs() < 0.2);
        assert!(ra.samples.abs_diff(rf.samples / 8) <= 512, "{} {}", ra.samples, rf.samples);
    }

    #[test]
    fn dc_is_reported_separately() {
        // DC of +4 / -3 counts plus a 10-count tone.
        let mut iq = generate(&SignalSpec { amplitude: 10.0 / 128.0, offset_hz: 3_000.0, ..SignalSpec::default() }, 50_000);
        for p in iq.as_chunks_mut::<2>().0 {
            p[0] += 4;
            p[1] -= 3;
        }
        let mut m = AdcMeter::new();
        m.process(&iq[..1001]);
        m.process(&iq[1001..]);
        let r = m.reading();
        assert!((r.dc_dbfs - 20.0 * (4.0f32 / 128.0).log10()).abs() < 0.3, "{r:?}");
        assert!((r.ac_peak_dbfs - 20.0 * (10.0f32 / 128.0).log10()).abs() < 0.5, "{r:?}");
        assert!((r.ac_rms_dbfs - 20.0 * (10.0f32 / 128.0).log10()).abs() < 0.3, "{r:?}");
        assert!(r.peak_dbfs > r.ac_peak_dbfs + 2.0);
    }

    #[test]
    fn empty_reading() {
        let r = AdcMeter::new().reading();
        assert_eq!(r.samples, 0);
        assert_eq!(r.rms_dbfs, -200.0);
    }
}
