//! Synthetic PSK31 for the tests: idle reversals, the text in varicode,
//! a short steady tail; cosine-shaped amplitude through each reversal.

use super::{encode, BAUD};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Unit-amplitude complex PSK31 at `freq_hz` (with a linear drift in Hz per
/// minute), `idle_s` of reversals before the text.
pub fn baseband(text: &str, rate: f64, freq_hz: f64, idle_s: f64, drift_hz_min: f64) -> Vec<Complex32> {
    let mut bits = vec![0u8; (idle_s * BAUD).round() as usize];
    bits.extend(encode(text));
    bits.extend([1u8; 16]);
    // Symbol amplitudes: a 0 reverses.
    let mut a = Vec::with_capacity(bits.len() + 1);
    a.push(1.0f64);
    for &b in &bits {
        let l = *a.last().unwrap_or(&1.0);
        a.push(if b == 1 { l } else { -l });
    }
    let sps = rate / BAUD;
    let n = (a.len() as f64 * sps) as usize;
    let mut out = Vec::with_capacity(n);
    let mut ph = 0.0f64;
    for i in 0..n {
        let t = i as f64 / sps;
        let k = t.floor() as usize;
        let f = t - k as f64;
        // Within a symbol: from the previous amplitude to this one over the
        // first half, cosine-shaped (the pulse two symbols long).
        let cur = a[k];
        let prev = if k == 0 { cur } else { a[k - 1] };
        let next = a.get(k + 1).copied().unwrap_or(cur);
        let v = if f < 0.5 {
            let w = 0.5 * (1.0 - (PI * (f + 0.5)).cos());
            prev + (cur - prev) * w
        } else {
            let w = 0.5 * (1.0 - (PI * (f - 0.5)).cos());
            cur + (next - cur) * w
        };
        let tt = i as f64 / rate;
        out.push(Complex32::new((v * ph.cos()) as f32, (v * ph.sin()) as f32));
        ph += 2.0 * PI * (freq_hz + drift_hz_min / 60.0 * tt) / rate;
        if ph > PI {
            ph -= 2.0 * PI;
        }
    }
    out
}
