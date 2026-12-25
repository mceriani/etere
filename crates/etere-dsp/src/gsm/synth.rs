//! Test signal: a GSM cell's timeslot 0 (frequency-correction and
//! synchronisation bursts, blocks) with GMSK BT 0.3 (TS 45.004), random
//! bits on the other timeslots, carrier offset, clock error and noise.

// Trellis and filter loops index several arrays with the same state number.
#![allow(clippy::needless_range_loop)]

use super::coding;

/// Small deterministic generator (xorshift).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn gauss(&mut self) -> (f64, f64) {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        let r = (-2.0 * u.ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * v;
        (r * a.cos(), r * a.sin())
    }
}

fn erf(x: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26.
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    s * y
}

/// Phase response G(tau) (0..1) of one symbol, tau in symbols, tabulated.
struct PhaseTable {
    step: f64,
    v: Vec<f64>,
}

const SPAN: f64 = 3.0;

impl PhaseTable {
    fn new() -> Self {
        let sigma = (2f64.ln()).sqrt() / (2.0 * std::f64::consts::PI * 0.3);
        let step = 1.0 / 512.0;
        let n = (2.0 * SPAN / step) as usize + 1;
        let g = |t: f64| 0.5 * (erf((t + 0.5) / (sigma * 2f64.sqrt())) - erf((t - 0.5) / (sigma * 2f64.sqrt())));
        let mut v = Vec::with_capacity(n);
        let mut acc = 0.0;
        for k in 0..n {
            let t = -SPAN + k as f64 * step;
            acc += g(t) * step;
            v.push(acc);
        }
        let last = *v.last().unwrap_or(&1.0);
        for x in &mut v {
            *x /= last;
        }
        PhaseTable { step, v }
    }

    fn at(&self, tau: f64) -> f64 {
        if tau <= -SPAN {
            return 0.0;
        }
        if tau >= SPAN {
            return 1.0;
        }
        let x = (tau + SPAN) / self.step;
        let i = x.floor() as usize;
        let f = x - i as f64;
        let a = self.v[i.min(self.v.len() - 1)];
        let b = self.v[(i + 1).min(self.v.len() - 1)];
        a + (b - a) * f
    }
}

/// What timeslot 0 carries in a frame.
pub enum Ts0 {
    Fcch,
    Sch { bsic: u8, fn_: u32 },
    /// One burst (0..4) of a block.
    Block { octets: [u8; 23], burst: usize, tsc: u8 },
    /// Random bits (another channel), or a dummy.
    Random,
}

/// The bits of one frame (1250): timeslot 0 then random bits.
pub fn frame_bits(ts0: &Ts0, rng: &mut Rng) -> Vec<u8> {
    let mut v: Vec<u8> = (0..1250).map(|_| (rng.next_u64() & 1) as u8).collect();
    let burst: [u8; coding::BURST_BITS] = match ts0 {
        Ts0::Fcch => [0; coding::BURST_BITS],
        Ts0::Sch { bsic, fn_ } => coding::sync_burst(&coding::sch_encode(*bsic, *fn_)),
        Ts0::Block { octets, burst, tsc } => {
            let u = coding::block_bits(octets);
            let c = coding::conv_encode(&u);
            let i = coding::interleave(&c);
            coding::normal_burst(&i[*burst & 3], *tsc as usize)
        }
        Ts0::Random => return v,
    };
    v[..coding::BURST_BITS].copy_from_slice(&burst);
    // A few tail-like zeros of the guard period.
    for b in v.iter_mut().skip(coding::BURST_BITS).take(8) {
        *b = 0;
    }
    v
}

/// Puts a normal burst of a block (`burst` 0..4 of `octets`, training
/// sequence `tsc`) on timeslot `ts` of the bits of one frame.
pub fn put_block_burst(frame: &mut [u8], ts: usize, octets: &[u8; 23], burst: usize, tsc: u8) {
    let u = coding::block_bits(octets);
    let c = coding::conv_encode(&u);
    let i = coding::interleave(&c);
    let b = coding::normal_burst(&i[burst & 3], tsc as usize);
    let start = (ts as f64 * 156.25).round() as usize;
    frame[start..start + coding::BURST_BITS].copy_from_slice(&b);
}

/// Timeslot 0 of frame `fn_` of a simple cell: FCCH/SCH where the
/// multiframe has them, blocks from `block_of(fn of the block start, t3)`.
pub fn cell_frame(fn_: u32, bsic: u8, block_of: &dyn Fn(u32, u32) -> Option<[u8; 23]>) -> Ts0 {
    let t3 = fn_ % 51;
    if t3 != 50 && t3.is_multiple_of(10) {
        return Ts0::Fcch;
    }
    if t3 % 10 == 1 && t3 != 51 {
        return Ts0::Sch { bsic, fn_ };
    }
    for &b in &[2u32, 6, 12, 16, 22, 26, 32, 36, 42, 46] {
        if (b..b + 4).contains(&t3) {
            let start = fn_ - (t3 - b);
            return match block_of(start, b) {
                Some(octets) => Ts0::Block { octets, burst: (t3 - b) as usize, tsc: bsic & 7 },
                None => Ts0::Random,
            };
        }
    }
    Ts0::Random
}

/// GMSK modulation of `bits` (one per symbol, differential encoding as in
/// TS 45.004) sampled at `rate`, with the carrier at `offset_hz` and the
/// receiver clock `ppm` fast; amplitude `amp` counts, Gaussian noise
/// `noise_rms` counts per component. Interleaved i8.
pub fn modulate(bits: &[u8], rate: f64, offset_hz: f64, ppm: f64, amp: f64, noise_rms: f64, rng: &mut Rng) -> Vec<i8> {
    let table = PhaseTable::new();
    let n = bits.len();
    // alpha_i = 1 - 2 (d_i xor d_{i-1}).
    let alpha: Vec<f64> = (0..n).map(|i| 1.0 - 2.0 * ((bits[i] ^ if i > 0 { bits[i - 1] } else { 0 }) as f64)).collect();
    let mut prefix = vec![0.0; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + alpha[i];
    }
    let rs = 1625e3 / 6.0;
    let scale = 1.0 + ppm * 1e-6;
    let samples = ((n as f64 - 4.0) / rs * rate * scale).max(0.0) as usize;
    let mut out = Vec::with_capacity(2 * samples);
    for k in 0..samples {
        let t = k as f64 / (rate * scale);
        let s = t * rs;
        let fl = s.floor() as i64;
        let lo = (fl - 3).max(0) as usize;
        let hi = ((fl + 4).max(0) as usize).min(n);
        let mut ph = prefix[lo];
        for i in lo..hi {
            ph += alpha[i] * table.at(s - i as f64 - 0.5);
        }
        let phase = std::f64::consts::FRAC_PI_2 * ph + 2.0 * std::f64::consts::PI * (offset_hz * k as f64 / rate).fract();
        let (nr, ni) = if noise_rms > 0.0 { rng.gauss() } else { (0.0, 0.0) };
        out.push((amp * phase.cos() + noise_rms * nr).round().clamp(-128.0, 127.0) as i8);
        out.push((amp * phase.sin() + noise_rms * ni).round().clamp(-128.0, 127.0) as i8);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fcch_is_a_tone_at_67_7_khz() {
        let bits = vec![0u8; 400];
        let rate = 2e6;
        let iq = modulate(&bits, rate, 0.0, 0.0, 100.0, 0.0, &mut Rng(1));
        let c: Vec<(f64, f64)> = iq.chunks(2).map(|v| (v[0] as f64, v[1] as f64)).collect();
        let (mut re, mut im) = (0.0, 0.0);
        for k in 200..c.len() - 200 {
            let (a, b) = (c[k], c[k - 10]);
            re += a.0 * b.0 + a.1 * b.1;
            im += a.1 * b.0 - a.0 * b.1;
        }
        let f = im.atan2(re) * rate / (2.0 * std::f64::consts::PI * 10.0);
        assert!((f - 1625e3 / 24.0).abs() < 100.0, "{f}");
    }
}
