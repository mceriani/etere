//! First stage: frequency shift of the wanted carrier to zero and integer
//! decimation to about 1 MS/s, in integers, computed only at the output
//! instants that are asked for (once locked, about one output in eight).

use num_complex::Complex32;

/// Size of the ring of outputs (power of two).
pub const RING: usize = 1 << 14;
/// Input samples per block of the offset estimate (the receiver's DC spike).
const DC_BLOCK: i64 = 1 << 16;
/// One input sample in this many enters the estimate.
const DC_STEP: i64 = 8;
/// Block means kept (by block number modulo this).
const DC_KEEP: usize = 256;

pub struct FrontEnd {
    rate: f64,
    decim: usize,
    ntaps: usize,
    /// Interleaved taps giving the real and the imaginary part.
    ta: Vec<i16>,
    tb: Vec<i16>,
    /// Output scale (full scale of the input = 1).
    scale: f32,
    /// Rotation per output, cycles (the shift applied to the output phase).
    rot_cycles: f64,
    rot: Complex32,
    rot_step: Complex32,
    /// Raw input, interleaved, from sample `raw_base`.
    raw: Vec<i16>,
    raw_base: i64,
    ring: Vec<Complex32>,
    /// Next output index to compute.
    next: u64,
    /// Sums of the taps by input component: (real from I, real from Q, imaginary from I, imaginary from Q).
    tap_sums: [f32; 4],
    /// Running sum of the current block of the offset estimate.
    dc_acc: (i64, i64),
    /// Mean of each finished block (block number, I, Q), in input counts.
    dc_means: Vec<(i64, f32, f32)>,
}

impl FrontEnd {
    /// `offset_hz`: carrier offset from the centre of the input.
    pub fn new(rate: f64, offset_hz: f64) -> Self {
        let decim = ((rate / 1.0e6).floor() as usize).max(1);
        let fi = rate / decim as f64;
        // Pass +-175 kHz, reject what aliases into +-175 kHz (from fi - 175 kHz).
        let trans = (fi - 2.0 * 175e3).max(200e3);
        let mut ntaps = ((3.3 * rate / trans).ceil() as usize) | 1;
        ntaps = ntaps.max(7);
        let fc = fi / 2.0;
        let m = (ntaps - 1) as f64 / 2.0;
        let mut g: Vec<(f64, f64)> = Vec::with_capacity(ntaps);
        let w0 = 2.0 * std::f64::consts::PI * offset_hz / rate;
        let mut sum = 0.0;
        for k in 0..ntaps {
            let x = k as f64 - m;
            let s = if x == 0.0 { 2.0 * fc / rate } else { (2.0 * std::f64::consts::PI * fc / rate * x).sin() / (std::f64::consts::PI * x) };
            let w = 0.54 + 0.46 * (std::f64::consts::PI * x / (m + 1.0)).cos();
            let h = s * w;
            sum += h;
            g.push((h * (w0 * k as f64).cos(), h * (w0 * k as f64).sin()));
        }
        for v in &mut g {
            v.0 /= sum;
            v.1 /= sum;
        }
        let maxg = g.iter().fold(0.0f64, |a, v| a.max(v.0.abs()).max(v.1.abs()));
        let l1: f64 = g.iter().map(|v| v.0.abs() + v.1.abs()).sum();
        // Input at most 1023 counts per component (i8 input: 128).
        let q = (16384.0 / maxg).min(2.0e9 / (1024.0 * l1));
        let mut ta = vec![0i16; 2 * ntaps];
        let mut tb = vec![0i16; 2 * ntaps];
        for i in 0..ntaps {
            let (gr, gi) = g[ntaps - 1 - i];
            let (gr, gi) = ((gr * q).round() as i16, (gi * q).round() as i16);
            ta[2 * i] = gr;
            ta[2 * i + 1] = -gi;
            tb[2 * i] = gi;
            tb[2 * i + 1] = gr;
        }
        let sum_of = |t: &[i16], k: usize| -> f32 { t.iter().skip(k).step_by(2).map(|&v| v as f32).sum() };
        let tap_sums = [sum_of(&ta, 0), sum_of(&ta, 1), sum_of(&tb, 0), sum_of(&tb, 1)];
        let rot_cycles = (offset_hz * decim as f64 / rate).rem_euclid(1.0);
        let a = -2.0 * std::f64::consts::PI * rot_cycles;
        FrontEnd {
            rate,
            decim,
            ntaps,
            ta,
            tb,
            scale: (1.0 / (q * 128.0)) as f32,
            rot_cycles,
            rot: Complex32::new(1.0, 0.0),
            rot_step: Complex32::new(a.cos() as f32, a.sin() as f32),
            raw: vec![0; 2 * ntaps],
            raw_base: -(ntaps as i64),
            ring: vec![Complex32::new(0.0, 0.0); RING],
            next: 0,
            tap_sums,
            dc_acc: (0, 0),
            dc_means: vec![(-1, 0.0, 0.0); DC_KEEP],
        }
    }

    pub fn decim(&self) -> usize {
        self.decim
    }

    /// Output rate (Hz).
    pub fn fi(&self) -> f64 {
        self.rate / self.decim as f64
    }

    /// Input sample of the centre of output `m` (fractional).
    pub fn input_position(&self, m: f64) -> f64 {
        m * self.decim as f64 - (self.ntaps - 1) as f64 / 2.0
    }

    pub fn push_iq(&mut self, iq: &[i8]) {
        let from = self.raw.len();
        self.raw.extend(iq[..iq.len() & !1].iter().map(|&v| v as i16));
        self.estimate_offset(from);
    }

    pub fn push_c32(&mut self, x: &[Complex32]) {
        let from = self.raw.len();
        for v in x {
            self.raw.push((v.re * 128.0).round().clamp(-1023.0, 1023.0) as i16);
            self.raw.push((v.im * 128.0).round().clamp(-1023.0, 1023.0) as i16);
        }
        self.estimate_offset(from);
    }

    /// Adds the new input (from `raw[from..]`) to the estimate of the receiver's
    /// constant offset, by blocks at fixed absolute positions, so that the result
    /// does not depend on how the input is cut.
    fn estimate_offset(&mut self, from: usize) {
        let end = self.input_end();
        let mut k = self.raw_base + (from / 2) as i64;
        // First sample of the estimate at or after k.
        k += (DC_STEP - k.rem_euclid(DC_STEP)) % DC_STEP;
        while k < end {
            if k >= 0 {
                let j = ((k - self.raw_base) * 2) as usize;
                self.dc_acc.0 += self.raw[j] as i64;
                self.dc_acc.1 += self.raw[j + 1] as i64;
                if (k + DC_STEP) % DC_BLOCK == 0 {
                    let b = k / DC_BLOCK;
                    let n = (DC_BLOCK / DC_STEP) as f32;
                    self.dc_means[(b as usize) % DC_KEEP] = (b, self.dc_acc.0 as f32 / n, self.dc_acc.1 as f32 / n);
                    self.dc_acc = (0, 0);
                }
            }
            k += DC_STEP;
        }
    }

    /// Offset estimate for an output whose newest input sample is `idx`: the mean
    /// of the last block finished at or before it (zero before the first).
    fn offset_for(&self, idx: i64) -> (f32, f32) {
        let b = (idx + 1) / DC_BLOCK - 1;
        if b < 0 {
            return (0.0, 0.0);
        }
        let e = self.dc_means[(b as usize) % DC_KEEP];
        if e.0 == b {
            (e.1, e.2)
        } else {
            (0.0, 0.0)
        }
    }

    /// Input samples available (absolute index of the next one).
    pub fn input_end(&self) -> i64 {
        self.raw_base + (self.raw.len() / 2) as i64
    }

    /// Next output index not yet computed.
    pub fn next(&self) -> u64 {
        self.next
    }

    /// Output `m` (must have been computed and be within the ring).
    #[inline]
    pub fn y(&self, m: u64) -> Complex32 {
        self.ring[(m as usize) & (RING - 1)]
    }

    /// Computes outputs up to `hi` (exclusive), skipping to `lo` first.
    /// Returns false when the input ends before.
    pub fn produce(&mut self, lo: u64, hi: u64) -> bool {
        if self.next < lo {
            self.next = lo;
            self.reseed();
        }
        let d = self.decim as i64;
        let n = self.ntaps;
        while self.next < hi {
            let idx = self.next as i64 * d;
            if idx >= self.input_end() {
                return false;
            }
            let start = ((idx - n as i64 + 1 - self.raw_base) * 2) as usize;
            let s = &self.raw[start..start + 2 * n];
            let re: i32 = s.iter().zip(&self.ta).map(|(&a, &b)| a as i32 * b as i32).sum();
            let im: i32 = s.iter().zip(&self.tb).map(|(&a, &b)| a as i32 * b as i32).sum();
            if self.next.is_multiple_of(64) {
                self.reseed();
            }
            let (ci, cq) = self.offset_for(idx);
            let t = &self.tap_sums;
            let re = re as f32 - (ci * t[0] + cq * t[1]);
            let im = im as f32 - (ci * t[2] + cq * t[3]);
            let v = Complex32::new(re * self.scale, im * self.scale) * self.rot;
            self.ring[(self.next as usize) & (RING - 1)] = v;
            self.rot *= self.rot_step;
            self.next += 1;
        }
        true
    }

    fn reseed(&mut self) {
        let ph = -2.0 * std::f64::consts::PI * (self.rot_cycles * self.next as f64).fract();
        self.rot = Complex32::new(ph.cos() as f32, ph.sin() as f32);
    }

    /// Drops the input that no output from `m` on needs.
    pub fn discard_before(&mut self, m: u64) {
        let keep_from = m as i64 * self.decim as i64 - self.ntaps as i64;
        let drop = keep_from - self.raw_base;
        if drop > 0 && (drop as usize) * 2 > 1 << 16 && (drop as usize) * 2 <= self.raw.len() {
            self.raw.drain(..drop as usize * 2);
            self.raw_base += drop;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_at_offset_comes_out_at_zero() {
        for &(rate, off) in &[(2e6, -507e3), (20e6, 3.2e6), (12.5e6, -5.0e6), (8e6, 1.1e6)] {
            let mut fe = FrontEnd::new(rate, off);
            let n = (rate * 0.002) as usize;
            let iq: Vec<i8> = (0..n)
                .flat_map(|k| {
                    let p = 2.0 * std::f64::consts::PI * (off + 1000.0) * k as f64 / rate;
                    [(60.0 * p.cos()).round() as i8, (60.0 * p.sin()).round() as i8]
                })
                .collect();
            fe.push_iq(&iq);
            let hi = (n / fe.decim()) as u64 - 1;
            assert!(fe.produce(0, hi));
            // Constant amplitude 60/128 and a phase advancing 1 kHz.
            let m = hi - 10;
            let v = fe.y(m);
            assert!((v.norm() - 60.0 / 128.0).abs() < 0.01, "{rate} {off}: {}", v.norm());
            let dphi = (fe.y(m) * fe.y(m - 100).conj()).arg() as f64;
            let expect = 2.0 * std::f64::consts::PI * 1000.0 * 100.0 / fe.fi();
            assert!((dphi - expect).abs() < 0.01, "{rate}: {dphi} {expect}");
        }
    }

    #[test]
    fn receiver_offset_removed() {
        // A constant offset (the receiver's DC spike) 100 kHz from the carrier is removed
        // after the first block, whatever the cut of the input.
        let rate = 2e6;
        let n = 300_000usize;
        let iq: Vec<i8> = (0..n)
            .flat_map(|k| {
                let p = 2.0 * std::f64::consts::PI * -100e3 * k as f64 / rate;
                [(20.0 * p.cos() + 30.0).round() as i8, (20.0 * p.sin() - 25.0).round() as i8]
            })
            .collect();
        let mut outs = Vec::new();
        for chunk in [iq.len(), 4096, 100_000] {
            let mut fe = FrontEnd::new(rate, -100e3);
            let mut got = Vec::new();
            for c in iq.chunks(chunk) {
                fe.push_iq(c);
                let hi = ((fe.input_end() as u64) / fe.decim() as u64).saturating_sub(1);
                // In pieces smaller than the ring of outputs.
                while fe.next() < hi {
                    let lo = fe.next();
                    let to = hi.min(lo + 4096);
                    assert!(fe.produce(lo, to));
                    got.extend((lo..to).map(|m| fe.y(m)));
                }
            }
            // After the first block: constant amplitude 20/128, no tone at +100 kHz.
            for v in &got[70_000..140_000] {
                assert!((v.norm() - 20.0 / 128.0).abs() < 0.01, "{}", v.norm());
            }
            outs.push(got[..140_000].to_vec());
        }
        for o in &outs[1..] {
            let first = (0..140_000).find(|&i| o[i] != outs[0][i]);
            assert!(first.is_none(), "differs from output {first:?}: {:?} {:?}", first.map(|i| o[i]), first.map(|i| outs[0][i]));
        }
    }

    #[test]
    fn neighbour_alias_rejected() {
        // A tone that would alias onto the carrier after decimation is attenuated.
        let rate = 20e6;
        let mut fe = FrontEnd::new(rate, 0.0);
        let f = fe.fi() + 20e3;
        let n = 100_000;
        let iq: Vec<i8> = (0..n)
            .flat_map(|k| {
                let p = 2.0 * std::f64::consts::PI * f * k as f64 / rate;
                [(100.0 * p.cos()).round() as i8, (100.0 * p.sin()).round() as i8]
            })
            .collect();
        fe.push_iq(&iq);
        assert!(fe.produce(0, 4000));
        let p: f32 = (1000..4000).map(|m| fe.y(m).norm_sqr()).sum::<f32>() / 3000.0;
        assert!(10.0 * (p / (100.0f32 / 128.0).powi(2)).log10() < -45.0);
    }
}
