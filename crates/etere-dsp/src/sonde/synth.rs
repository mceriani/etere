//! Synthetic RS41 frames for the tests: invented serial numbers and
//! coordinates only. Frame content (blocks with valid CRC, Reed-Solomon
//! parity, whitening) and a GFSK modulator at any sample rate.

use super::frame::{self, FRAME_LEN, MASK};
use super::calib::{CAL_LEN, PIECES, PIECE_LEN};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Frequency deviation (Hz) and Gaussian filter BT of the modulator.
/// Deviation measured on the recording of 2026-12-13;
/// BT from the public descriptions of the RS41.
pub const DEVIATION_HZ: f64 = 1_900.0;
pub const BT: f64 = 0.5;
/// Alternating bits sent before the header.
pub const PREAMBLE_BITS: usize = 320;

/// Small deterministic generator (xorshift64*).
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn gauss(&mut self) -> (f64, f64) {
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let (s, c) = (2.0 * PI * self.uniform()).sin_cos();
        (r * c, r * s)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Invented flight used by the synthetic frames.
#[derive(Clone, Debug)]
pub struct Flight {
    pub serial: String,
    pub first_frame: u16,
    pub lat: f64,
    pub lon: f64,
    pub alt: f64,
    pub climb: f64,
    pub east: f64,
    pub north: f64,
    /// 816 bytes of invented calibration (its own CRC valid).
    pub calibration: Vec<u8>,
}

impl Flight {
    /// An invented sonde ("T0000001" style serial, a point in the sea).
    pub fn invented(seed: u64) -> Self {
        let mut r = Rng(seed | 1);
        let mut cal = vec![0u8; CAL_LEN];
        for b in cal.iter_mut() {
            *b = r.next_u64() as u8;
        }
        let c = frame::crc16(&cal[2..800]);
        cal[0..2].copy_from_slice(&c.to_le_bytes());
        Flight {
            serial: format!("T{:07}", seed % 10_000_000),
            first_frame: 1000 + (seed % 1000) as u16,
            lat: 38.0 + (seed % 7) as f64 * 0.1,
            lon: 15.0 + (seed % 5) as f64 * 0.1,
            alt: 12_000.0,
            climb: 5.0,
            east: 10.0,
            north: -4.0,
            calibration: cal,
        }
    }

    /// De-whitened bytes of frame `i` of the flight (regular frame).
    pub fn frame(&self, i: u32) -> Vec<u8> {
        let t = i as f64;
        let frame_no = self.first_frame.wrapping_add(i as u16);
        let piece = (frame_no as usize) % PIECES;
        // Status.
        let mut st = vec![0u8; 0x28];
        st[0..2].copy_from_slice(&frame_no.to_le_bytes());
        st[2..10].copy_from_slice(&self.serial.as_bytes()[..8]);
        st[10] = 29;
        st[0x16] = (PIECES - 1) as u8;
        st[0x17] = piece as u8;
        st[0x18..0x28].copy_from_slice(&self.calibration[piece * PIECE_LEN..(piece + 1) * PIECE_LEN]);
        // Measurements: plausible counts.
        let mut me = vec![0u8; 0x2A];
        let vals: [u32; 12] = [140_000, 120_000, 160_000, 500_000, 480_000, 520_000, 140_000, 120_000, 160_000, 0, 0, 0];
        for (k, v) in vals.iter().enumerate() {
            me[3 * k..3 * k + 3].copy_from_slice(&v.to_le_bytes()[..3]);
        }
        // GPS info and raw: arbitrary but fixed.
        let mut gi = vec![0u8; 0x1E];
        gi[0..2].copy_from_slice(&2400u16.to_le_bytes());
        gi[2..6].copy_from_slice(&(100_000_000u32 + 1000 * i).to_le_bytes());
        let gr = vec![0x11u8; 0x59];
        // Position.
        let (x, y, z) = frame::geodetic_to_ecef(
            self.lat + self.north * t / 111_000.0,
            self.lon + self.east * t / (111_000.0 * self.lat.to_radians().cos()),
            self.alt + self.climb * t,
        );
        let (la, lo) = (self.lat.to_radians(), self.lon.to_radians());
        let vx = -lo.sin() * self.east - la.sin() * lo.cos() * self.north + la.cos() * lo.cos() * self.climb;
        let vy = lo.cos() * self.east - la.sin() * lo.sin() * self.north + la.cos() * lo.sin() * self.climb;
        let vz = la.cos() * self.north + la.sin() * self.climb;
        let mut gp = vec![0u8; 0x15];
        for (k, v) in [x, y, z].iter().enumerate() {
            gp[4 * k..4 * k + 4].copy_from_slice(&((v * 100.0).round() as i32).to_le_bytes());
        }
        for (k, v) in [vx, vy, vz].iter().enumerate() {
            gp[12 + 2 * k..14 + 2 * k].copy_from_slice(&((v * 100.0).round() as i16).to_le_bytes());
        }
        gp[18] = 9;
        gp[19] = 5;
        gp[20] = 15;
        frame::build(
            FRAME_LEN,
            &[(frame::ID_STATUS, st), (frame::ID_MEAS, me), (frame::ID_GPSINFO, gi), (frame::ID_GPSRAW, gr), (frame::ID_GPSPOS, gp)],
        )
    }
}

/// Bits on the air (time order) of one frame given de-whitened bytes:
/// preamble, then the whitened frame, least significant bit first.
pub fn air_bits(dewhitened: &[u8], out: &mut Vec<u8>) {
    out.clear();
    for k in 0..PREAMBLE_BITS {
        out.push((PREAMBLE_BITS - 1 - k).is_multiple_of(2) as u8);
    }
    for (i, &b) in dewhitened.iter().enumerate() {
        let w = b ^ MASK[i % 64];
        for k in 0..8 {
            out.push((w >> k) & 1);
        }
    }
}

/// GFSK modulator: unit-amplitude complex baseband at `rate`, carrier at
/// `offset_hz`, phase continuous across calls.
pub struct Modulator {
    rate: f64,
    offset_hz: f64,
    phase: f64,
    taps: Vec<f64>,
    sps: f64,
}

impl Modulator {
    pub fn new(rate: f64, offset_hz: f64) -> Self {
        let sps = rate / super::SYMBOL_RATE;
        // Gaussian pulse shaping of the frequency, spanning 3 symbols.
        let sigma = (2.0f64.ln()).sqrt() / (2.0 * PI * BT) * sps;
        let half = (1.5 * sps).ceil() as isize;
        let mut taps: Vec<f64> = (-half..=half).map(|k| (-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
        let s: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= s);
        Modulator { rate, offset_hz, phase: 0.0, taps, sps }
    }

    /// Modulates `bits` followed by `idle_s` seconds of unmodulated carrier.
    pub fn modulate(&mut self, bits: &[u8], idle_s: f64, out: &mut Vec<Complex32>) {
        let nsym = bits.len();
        let n = (nsym as f64 * self.sps).round() as usize;
        let idle = (idle_s * self.rate).round() as usize;
        // NRZ at the sample rate, then Gaussian filter.
        let nrz: Vec<f64> = (0..n).map(|i| if bits[((i as f64 / self.sps) as usize).min(nsym - 1)] == 1 { 1.0 } else { -1.0 }).collect();
        let half = self.taps.len() / 2;
        for i in 0..n + idle {
            let mut f = 0.0;
            if i < n + half {
                for (k, t) in self.taps.iter().enumerate() {
                    let j = i as isize + k as isize - half as isize;
                    if j >= 0 && (j as usize) < n {
                        f += t * nrz[j as usize];
                    }
                }
            }
            self.phase += 2.0 * PI * (self.offset_hz + DEVIATION_HZ * f) / self.rate;
            if self.phase.abs() > 1e6 {
                self.phase = self.phase.rem_euclid(2.0 * PI);
            }
            let (s, c) = self.phase.sin_cos();
            out.push(Complex32::new(c as f32, s as f32));
        }
    }
}
