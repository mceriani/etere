//! First stage: the nominal frequency brought to 0 Hz and the stream thinned
//! to about 250 kS/s. Mixing with a table of phasors over a fixed period
//! (the mixing frequency rounded to it: the carrier search covers the
//! remainder), a fourth-order integer CIC filter to about 500 kS/s, then a
//! half-band filter.

use num_complex::Complex32;

/// Rate after the CIC filter (S/s), before the final halving.
const CIC_RATE: f64 = 500_000.0;
/// Phasors in the mixing table.
const TABLE: usize = 8192;
/// Fixed-point scale of the phasors.
const ONE: f64 = 16384.0;
/// Half-band filter taps (odd count).
const HB_TAPS: usize = 23;

pub struct Front {
    rate: f64,
    m: usize,
    table: Box<[[i32; 2]; TABLE]>,
    tpos: usize,
    /// Mixing frequency actually used (Hz): the wanted one rounded.
    mix_hz: f64,
    integ: [[i64; 4]; 2],
    comb: [[i64; 4]; 2],
    count: usize,
    scale: f32,
    hb: [f32; HB_TAPS],
    ring: Vec<Complex32>,
    rpos: usize,
    odd: bool,
}

impl Front {
    /// `rate`: input rate; `offset_hz`: where the nominal frequency lies
    /// from the centre of the input.
    pub fn new(rate: f64, offset_hz: f64) -> Front {
        let m = ((rate / CIC_RATE).round() as usize).max(1);
        let k = (offset_hz / rate * TABLE as f64).round() as i64;
        let mix_hz = k as f64 * rate / TABLE as f64;
        let mut table = Box::new([[0i32; 2]; TABLE]);
        for (n, t) in table.iter_mut().enumerate() {
            let th = -2.0 * std::f64::consts::PI * ((k * n as i64).rem_euclid(TABLE as i64)) as f64 / TABLE as f64;
            *t = [(th.cos() * ONE).round() as i32, (th.sin() * ONE).round() as i32];
        }
        // Half-band low-pass, cut at a quarter of its input rate, Kaiser window.
        let mut hb = [0f32; HB_TAPS];
        let c = (HB_TAPS / 2) as f64;
        let beta = 6.0;
        let i0 = |x: f64| {
            let (mut s, mut t) = (1.0, 1.0);
            for k in 1..30 {
                t *= (x / 2.0 / k as f64).powi(2);
                s += t;
            }
            s
        };
        let mut sum = 0.0;
        for (i, h) in hb.iter_mut().enumerate() {
            let x = i as f64 - c;
            let sinc = if x == 0.0 { 0.5 } else { (std::f64::consts::PI * x * 0.5).sin() / (std::f64::consts::PI * x) };
            let w = i0(beta * (1.0 - (x / c).powi(2)).max(0.0).sqrt()) / i0(beta);
            *h = (sinc * w) as f32;
            sum += sinc * w;
        }
        for h in hb.iter_mut() {
            *h /= sum as f32;
        }
        let scale = (1.0 / (ONE * (m as f64).powi(4) * 128.0)) as f32;
        Front {
            rate,
            m,
            table,
            tpos: 0,
            mix_hz,
            integ: [[0; 4]; 2],
            comb: [[0; 4]; 2],
            count: 0,
            scale,
            hb,
            ring: vec![Complex32::new(0.0, 0.0); 2 * HB_TAPS],
            rpos: 0,
            odd: false,
        }
    }

    /// Output rate (S/s).
    pub fn out_rate(&self) -> f64 {
        self.rate / self.m as f64 / 2.0
    }

    /// The mixing frequency used (Hz from the input centre).
    pub fn mix_hz(&self) -> f64 {
        self.mix_hz
    }

    /// Bytes of memory held.
    pub fn heap_bytes(&self) -> usize {
        self.table.len() * 8 + self.ring.len() * 8
    }

    /// Interleaved i8 I/Q in, samples at [`Front::out_rate`] out.
    pub fn process(&mut self, iq: &[i8], out: &mut Vec<Complex32>) {
        let m = self.m;
        let mut tpos = self.tpos;
        let [mut a1, mut a2, mut a3, mut a4] = self.integ[0];
        let [mut b1, mut b2, mut b3, mut b4] = self.integ[1];
        let mut count = self.count;
        let n = iq.len() / 2;
        let mut i = 0;
        while i < n {
            // Up to the next output without a test per sample.
            let take = (m - count).min(n - i);
            for s in iq[2 * i..2 * (i + take)].as_chunks::<2>().0 {
                let (xr, xi) = (s[0] as i32, s[1] as i32);
                let [c, sn] = self.table[tpos & (TABLE - 1)];
                tpos = tpos.wrapping_add(1);
                // (xr + j xi)(c + j sn), the phasor already holds the minus sign.
                let yr = (xr * c - xi * sn) as i64;
                let yi = (xr * sn + xi * c) as i64;
                a1 = a1.wrapping_add(yr);
                a2 = a2.wrapping_add(a1);
                a3 = a3.wrapping_add(a2);
                a4 = a4.wrapping_add(a3);
                b1 = b1.wrapping_add(yi);
                b2 = b2.wrapping_add(b1);
                b3 = b3.wrapping_add(b2);
                b4 = b4.wrapping_add(b3);
            }
            i += take;
            count += take;
            if count == m {
                count = 0;
                let re = Self::comb(&mut self.comb[0], a4) as f32 * self.scale;
                let im = Self::comb(&mut self.comb[1], b4) as f32 * self.scale;
                self.halfband(Complex32::new(re, im), out);
            }
        }
        self.tpos = tpos & (TABLE - 1);
        self.integ = [[a1, a2, a3, a4], [b1, b2, b3, b4]];
        self.count = count;
    }

    #[inline]
    fn comb(d: &mut [i64; 4], x: i64) -> i64 {
        let mut v = x;
        for z in d.iter_mut() {
            let nv = v.wrapping_sub(*z);
            *z = v;
            v = nv;
        }
        v
    }

    #[inline]
    fn halfband(&mut self, x: Complex32, out: &mut Vec<Complex32>) {
        let n = HB_TAPS;
        self.ring[self.rpos] = x;
        self.ring[self.rpos + n] = x;
        self.rpos = (self.rpos + 1) % n;
        self.odd = !self.odd;
        if !self.odd {
            return;
        }
        // Oldest sample at rpos .. newest at rpos + n - 1.
        let w = &self.ring[self.rpos..self.rpos + n];
        let mut acc = w[n / 2] * self.hb[n / 2];
        for k in (1..=n / 2).step_by(2) {
            let h = self.hb[n / 2 + k];
            acc += (w[n / 2 + k] + w[n / 2 - k]) * h;
        }
        out.push(acc);
    }
}
