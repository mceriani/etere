//! HFDL transmitter for the tests (invented flights and texts only): frames
//! with their checks, the waveform, and the two-path fading channel of the
//! standard.

use super::codec::{crc, encode, interleave_map, point, preamble, scramble, Format, FRAME_DATA, PREKEY, SEQ_T, SYMBOL_RATE};
use crate::sonde::synth::Rng;
use num_complex::{Complex32, Complex64};
use std::f64::consts::PI;

/// The frame check added.
pub fn fcs(b: &[u8]) -> Vec<u8> {
    let c = !crc(b);
    [b, &c.to_le_bytes()].concat()
}

/// First octet with bit 2 making the number of ones odd.
fn parity(o: u8) -> u8 {
    if (o & !2).count_ones() % 2 == 1 {
        o & !2
    } else {
        o | 2
    }
}

/// An address as sent, each octet most significant bit first.
pub fn address(a: u32) -> [u8; 3] {
    [16, 8, 0].map(|s| ((a >> s) as u8).reverse_bits())
}

/// Position and time of day.
pub fn fix(lat: f64, lon: f64, utc_s: u32) -> Vec<u8> {
    let f = |v: f64| (v * 0x7_FFFF as f64 / 180.0).round() as i64 as u64 & 0xF_FFFF;
    let v = f(lat) | f(lon) << 20;
    [&v.to_le_bytes()[..5], &((utc_s / 2) as u16).to_le_bytes()].concat()
}

/// A frame from an aircraft; `links` with their checks.
pub fn down(station: u8, aircraft: u8, links: &[Vec<u8>]) -> Vec<u8> {
    let mut h = vec![parity(1 | (links.len() as u8) << 2), 0x80 | station, aircraft, 0, 1, 0];
    h.extend(links.iter().map(|l| (l.len() - 1) as u8));
    [fcs(&h), links.concat()].concat()
}

/// A frame from the ground: units for each aircraft.
pub fn up(station: u8, groups: &[(u8, Vec<Vec<u8>>)]) -> Vec<u8> {
    let mut h = vec![parity((groups.len() as u8 - 1) << 4), 0x80 | station];
    for (id, links) in groups {
        h.extend([*id, (links.len() as u8) << 4 | 2]);
        h.extend(links.iter().map(|l| (l.len() - 1) as u8));
    }
    [fcs(&h), groups.iter().flat_map(|g| g.1.concat()).collect()].concat()
}

/// The symbols of a burst, tone and preamble included.
pub fn symbols(octets: &[u8], f: Format) -> Vec<Complex32> {
    let mut bits: Vec<u8> = octets.iter().flat_map(|o| (0..8).map(move |i| o >> i & 1)).collect();
    assert!(bits.len() + 8 <= f.bits(), "{} octets at {f:?}", octets.len());
    bits.resize(f.bits(), 0);
    let mut coded = encode(&bits);
    if f.rate == 300 {
        coded = coded.iter().flat_map(|&c| [c, c]).collect();
    }
    let mut sent = vec![0u8; coded.len()];
    for (c, &at) in coded.iter().zip(&interleave_map(f)) {
        sent[at as usize] = *c;
    }
    let mut s = vec![Complex32::new(-1.0, 0.0); PREKEY];
    s.extend(preamble(f).iter().map(|&v| Complex32::new(v, 0.0)));
    let k = f.k();
    for (i, c) in sent.chunks(k).enumerate() {
        s.push(point(k, c.iter().rev().fold(0, |a, &b| a << 1 | b as usize)) * scramble(i));
        if (i + 1) % FRAME_DATA == 0 {
            s.extend(SEQ_T.map(|b| Complex32::new(1.0 - 2.0 * b as f32, 0.0)));
        }
    }
    s
}

/// One path: delay (s), gain, Doppler spread (Hz, two-sided; 0: steady).
pub type Path = (f64, f64, f64);

/// Gains of a Rayleigh path (Gaussian Doppler spectrum) at any time, from a
/// sum of tones.
struct Fade(Vec<(f64, Complex64)>);

impl Fade {
    fn new(spread: f64, r: &mut Rng) -> Fade {
        const N: usize = 40;
        Fade(
            (0..N)
                .map(|_| {
                    let (a, b) = r.gauss();
                    (2.0 * PI * r.gauss().0 * spread / 2.0, Complex64::new(a, b) / (2.0 * N as f64).sqrt())
                })
                .collect(),
        )
    }
    fn at(&self, t: f64) -> Complex64 {
        self.0.iter().map(|(w, a)| a * Complex64::from_polar(1.0, w * t)).sum()
    }
}

/// Adds a burst to `out` (rate `fs`): start of its tone at `t0` (s),
/// frequency `hz`, amplitude, paths.
#[allow(clippy::too_many_arguments)]
pub fn add(out: &mut [Complex32], fs: f64, sy: &[Complex32], t0: f64, hz: f64, amp: f64, paths: &[Path], r: &mut Rng) {
    // The pulse on a fine grid.
    const RES: usize = 64;
    let g = super::burst::rrc(0.0);
    let table: Vec<f64> = (0..=8 * RES + 1).map(|i| super::burst::rrc(i as f64 / RES as f64) / g * g).collect();
    for &(delay, gain, spread) in paths {
        let fade = (spread > 0.0).then(|| Fade::new(spread, r));
        let mut a = Complex64::new(1.0, 0.0);
        let i0 = ((t0 + delay - 8.0 / SYMBOL_RATE) * fs).max(0.0) as usize;
        let i1 = (((t0 + delay + (sy.len() + 8) as f64 / SYMBOL_RATE) * fs) as usize).min(out.len());
        for (i, o) in out.iter_mut().enumerate().take(i1).skip(i0) {
            let t = i as f64 / fs;
            if let Some(f) = fade.as_ref().filter(|_| i % 16 == i0 % 16) {
                a = f.at(t);
            }
            let u = (t - t0 - delay) * SYMBOL_RATE;
            let k0 = (u - 8.0).ceil().max(0.0) as usize;
            let k1 = (u + 8.0).floor().min(sy.len() as f64 - 1.0);
            let mut s = Complex64::default();
            for (k, y) in sy.iter().enumerate().take(k1.max(0.0) as usize + 1).skip(k0) {
                let x = (u - k as f64).abs() * RES as f64;
                let j = (x as usize).min(8 * RES);
                let p = table[j] + (table[j + 1] - table[j]) * (x - j as f64);
                s += Complex64::new(y.re as f64, y.im as f64) * p;
            }
            let v = s * a * Complex64::from_polar(gain * amp, (2.0 * PI * hz * t) % (2.0 * PI));
            *o += Complex32::new(v.re as f32, v.im as f32);
        }
    }
}

/// White noise of unit power, a sample.
pub fn noise(r: &mut Rng) -> Complex32 {
    let (a, b) = r.gauss();
    Complex32::new((a * 0.5f64.sqrt()) as f32, (b * 0.5f64.sqrt()) as f32)
}

/// Amplitude for an S/N in 3 kHz over unit-power noise at rate `fs`.
pub fn amplitude(snr_db: f64, fs: f64) -> f64 {
    (10f64.powf(snr_db / 10.0) * 3000.0 / fs).sqrt()
}
