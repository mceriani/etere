//! Synthetic AIS for the tests and `--data-test --system ais --make-iq`:
//! message builders with invented contents, the HDLC burst of one slot
//! (ramp, 24-bit 0101 training, flag, bit-stuffed data and FCS sent least
//! significant bit first, flag, buffer), NRZI, and a GMSK modulator
//! (BT 0.4, modulation index 0.5, 9600 bit/s) with carrier offset.
//! Also the NMEA six-bit "armouring" reversed, to turn the documentation's
//! example sentences into message bytes.

use super::BAUD;
use crate::data::crc16_x25;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Message bits written most significant bit first.
#[derive(Clone, Debug, Default)]
pub struct BitWriter {
    bits: Vec<u8>,
}

impl BitWriter {
    pub fn put(&mut self, v: u64, len: usize) -> &mut Self {
        for k in (0..len).rev() {
            self.bits.push(((v >> k) & 1) as u8);
        }
        self
    }

    pub fn put_i(&mut self, v: i64, len: usize) -> &mut Self {
        self.put(v as u64 & ((1u64 << len) - 1), len)
    }

    /// Six-bit text, padded with `@` to `chars`.
    pub fn put_text(&mut self, s: &str, chars: usize) -> &mut Self {
        let mut it = s.bytes();
        for _ in 0..chars {
            let c = it.next().unwrap_or(b'@').to_ascii_uppercase();
            let v = if (64..96).contains(&c) { c - 64 } else if (32..64).contains(&c) { c } else { 0 };
            self.put(v as u64, 6);
        }
        self
    }

    pub fn len(&self) -> usize {
        self.bits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bits.is_empty()
    }

    /// The bytes, the last one padded with zeros.
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.bits.len().div_ceil(8)];
        for (i, &b) in self.bits.iter().enumerate() {
            out[i / 8] |= b << (7 - i % 8);
        }
        out
    }
}

/// Message bytes of an NMEA AIVDM payload (six-bit armouring), `fill`
/// bits dropped at the end, padded with zeros to a whole byte.
pub fn dearmor(payload: &str, fill: usize) -> Vec<u8> {
    let mut w = BitWriter::default();
    for c in payload.bytes() {
        let mut v = c.wrapping_sub(48);
        if v > 40 {
            v -= 8;
        }
        w.put((v & 0x3F) as u64, 6);
    }
    w.bits.truncate(w.bits.len().saturating_sub(fill));
    w.bytes()
}

/// The message with its FCS appended (low byte first).
pub fn with_fcs(msg: &[u8]) -> Vec<u8> {
    let mut f = msg.to_vec();
    let c = crc16_x25(msg);
    f.push(c as u8);
    f.push((c >> 8) as u8);
    f
}

fn header(w: &mut BitWriter, t: u64, mmsi: u32) {
    w.put(t, 6).put(0, 2).put(mmsi as u64, 30);
}

fn lonlat(w: &mut BitWriter, lat: f64, lon: f64) {
    w.put_i((lon * 600_000.0).round() as i64, 28).put_i((lat * 600_000.0).round() as i64, 27);
}

/// Type 1 (class A position).
pub fn type1(mmsi: u32, lat: f64, lon: f64, sog_kn: f64, cog: f64, heading: u16, status: u8) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 1, mmsi);
    w.put(status as u64, 4).put(0x80, 8).put((sog_kn * 10.0).round() as u64, 10).put(1, 1);
    lonlat(&mut w, lat, lon);
    w.put((cog * 10.0).round() as u64, 12).put(heading as u64, 9).put(30, 6).put(0, 2).put(0, 3).put(0, 1).put(0, 19);
    w.bytes()
}

/// Type 4 (base station).
pub fn type4(mmsi: u32, lat: f64, lon: f64, utc: (u16, u8, u8, u8, u8, u8)) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 4, mmsi);
    w.put(utc.0 as u64, 14).put(utc.1 as u64, 4).put(utc.2 as u64, 5).put(utc.3 as u64, 5).put(utc.4 as u64, 6).put(utc.5 as u64, 6).put(1, 1);
    lonlat(&mut w, lat, lon);
    w.put(1, 4).put(0, 10).put(0, 1).put(0, 19);
    w.bytes()
}

/// Type 5 (static and voyage data, 424 bits: two slots).
pub fn type5(mmsi: u32, imo: u32, callsign: &str, name: &str, ship_type: u8, dims: [u16; 4], destination: &str) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 5, mmsi);
    w.put(0, 2).put(imo as u64, 30).put_text(callsign, 7).put_text(name, 20).put(ship_type as u64, 8);
    w.put(dims[0] as u64, 9).put(dims[1] as u64, 9).put(dims[2] as u64, 6).put(dims[3] as u64, 6).put(1, 4);
    w.put(6, 4).put(1, 5).put(12, 5).put(30, 6).put(54, 8).put_text(destination, 20).put(0, 1).put(0, 1);
    w.bytes()
}

/// Type 9 (SAR aircraft).
pub fn type9(mmsi: u32, lat: f64, lon: f64, alt_m: u16, sog_kn: u16, cog: f64) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 9, mmsi);
    w.put(alt_m as u64, 12).put(sog_kn as u64, 10).put(0, 1);
    lonlat(&mut w, lat, lon);
    w.put((cog * 10.0).round() as u64, 12).put(10, 6).put(0, 8).put(1, 1).put(0, 3).put(0, 1).put(0, 1).put(0, 20);
    w.bytes()
}

/// Type 18 (class B position).
pub fn type18(mmsi: u32, lat: f64, lon: f64, sog_kn: f64, cog: f64, heading: u16) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 18, mmsi);
    w.put(0, 8).put((sog_kn * 10.0).round() as u64, 10).put(0, 1);
    lonlat(&mut w, lat, lon);
    w.put((cog * 10.0).round() as u64, 12).put(heading as u64, 9).put(20, 6).put(0, 2).put(1, 1).put(0, 5).put(0, 1).put(0, 20);
    w.bytes()
}

/// Type 21 (aid to navigation), name up to 20 characters.
pub fn type21(mmsi: u32, aid_type: u8, name: &str, lat: f64, lon: f64) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 21, mmsi);
    w.put(aid_type as u64, 5).put_text(name, 20).put(0, 1);
    lonlat(&mut w, lat, lon);
    w.put(2, 9).put(2, 9).put(1, 6).put(1, 6).put(1, 4).put(40, 6).put(0, 1).put(0, 8).put(0, 1).put(0, 1).put(0, 1).put(0, 1);
    w.bytes()
}

/// Type 24 part A (name; 160 bits).
pub fn type24a(mmsi: u32, name: &str) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 24, mmsi);
    w.put(0, 2).put_text(name, 20);
    w.bytes()
}

/// Type 24 part B (168 bits).
pub fn type24b(mmsi: u32, ship_type: u8, vendor: &str, callsign: &str, dims: [u16; 4]) -> Vec<u8> {
    let mut w = BitWriter::default();
    header(&mut w, 24, mmsi);
    w.put(1, 2).put(ship_type as u64, 8).put_text(vendor, 3).put(1, 4).put(1234, 20).put_text(callsign, 7);
    w.put(dims[0] as u64, 9).put(dims[1] as u64, 9).put(dims[2] as u64, 6).put(dims[3] as u64, 6).put(0, 6);
    w.bytes()
}

/// Invented message number `k` of a mix of the types read (1, 18, 5, 4,
/// 24 A, 24 B, 21, 9, cycled). MMSIs 999xxxxxx, positions near 44° N 9° E.
pub fn mixed(k: u32) -> Vec<u8> {
    let mmsi = 999_000_000 + k % 1_000_000;
    let f = (k % 97) as f64;
    let (lat, lon) = (44.0 + f * 0.001, 9.0 + f * 0.002);
    match k % 8 {
        0 => type1(mmsi, lat, lon, (k % 200) as f64 / 10.0, (k % 3600) as f64 / 10.0, (k % 360) as u16, (k % 9) as u8),
        1 => type18(mmsi, lat, lon, 4.5, 123.4, 511),
        2 => type5(mmsi, 1_000_000 + k, "TEST", &format!("TEST SHIP {}", k % 1000), 70, [100, 20, 10, 12], "GENOVA"),
        3 => type4(mmsi, lat, lon, (2026, 12, 15, 10, (k % 60) as u8, 30)),
        4 => type24a(mmsi, &format!("BARCA {}", k % 1000)),
        5 => type24b(mmsi, 37, "ETR", "TEST2", [8, 4, 2, 2]),
        6 => type21(mmsi, 20 + (k % 4) as u8, &format!("BUOY {}", k % 1000), lat, lon),
        _ => type9(mmsi, lat, lon, 300, 120, 45.0),
    }
}

/// Raw bits (before NRZI) of one transmission: 8 ramp bits (ones), the
/// 24-bit 0101 training, flag, the frame (message + FCS) bit-stuffed and
/// least significant bit first, flag, 24 buffer bits (ones).
pub fn burst_bits(frame: &[u8]) -> Vec<u8> {
    let mut bits = vec![1u8; 8];
    for k in 0..24 {
        bits.push((k % 2) as u8);
    }
    let flag = |bits: &mut Vec<u8>| {
        for k in 0..8 {
            bits.push((0x7Eu8 >> k) & 1);
        }
    };
    flag(&mut bits);
    let mut ones = 0;
    for &b in frame {
        for k in 0..8 {
            let v = (b >> k) & 1;
            bits.push(v);
            if v == 1 {
                ones += 1;
                if ones == 5 {
                    bits.push(0);
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
    }
    flag(&mut bits);
    bits.extend(std::iter::repeat_n(1u8, 24));
    bits
}

/// Error function (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7).
fn erf(x: f64) -> f64 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0 - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t * (-x * x).exp();
    s * y
}

/// GMSK transmitter: continuous phase across bursts, silence between.
pub struct Gmsk {
    pub fs: f64,
    pub offset_hz: f64,
    pub amplitude: f64,
    /// Bit rate error of the transmitter, ppm.
    pub ppm: f64,
    /// Bit rate, and whether the bits are NRZI coded (AIS) or sent as they
    /// are (a 1 is the upper frequency; D-STAR).
    baud: f64,
    nrzi: bool,
    phase: f64,
    /// Frequency pulse (rect convolved with the Gaussian), sampled every
    /// 1/16 of a bit over +-2 bits.
    pulse: Vec<f64>,
}

const PULSE_RES: usize = 16;

impl Gmsk {
    /// The AIS transmitter: 9600 bit/s, BT 0.4, NRZI.
    pub fn new(fs: f64, offset_hz: f64, amplitude: f64) -> Self {
        Self::with(fs, BAUD, 0.4, true, offset_hz, amplitude)
    }

    /// Any GMSK with modulation index 0.5: `baud` bit/s, Gaussian `bt`,
    /// NRZI or not.
    pub fn with(fs: f64, baud: f64, bt: f64, nrzi: bool, offset_hz: f64, amplitude: f64) -> Self {
        let sigma = (2f64.ln()).sqrt() / (2.0 * PI * bt); // in bits
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let pulse = (0..=4 * PULSE_RES).map(|i| {
            let tau = i as f64 / PULSE_RES as f64 - 2.0;
            phi((tau + 0.5) / sigma) - phi((tau - 0.5) / sigma)
        });
        Gmsk { fs, offset_hz, amplitude, ppm: 0.0, baud, nrzi, phase: 0.0, pulse: pulse.collect() }
    }

    fn p(&self, tau: f64) -> f64 {
        let x = (tau + 2.0) * PULSE_RES as f64;
        if !(0.0..(4 * PULSE_RES) as f64).contains(&x) {
            return 0.0;
        }
        let i = x as usize;
        let f = x - i as f64;
        self.pulse[i] * (1.0 - f) + self.pulse[i + 1] * f
    }

    /// Silence (zero carrier) of `s` seconds.
    pub fn silence(&mut self, s: f64, out: &mut Vec<Complex32>) {
        let n = (s * self.fs).round() as usize;
        out.extend(std::iter::repeat_n(Complex32::new(0.0, 0.0), n));
    }

    /// One transmission of raw bits (NRZI applied here when set: 0 = level
    /// change), with an amplitude ramp over the first and last 8 bits.
    pub fn burst(&mut self, bits: &[u8], out: &mut Vec<Complex32>) {
        let mut level = 1.0f64;
        let nrzi = self.nrzi;
        let levels: Vec<f64> = bits
            .iter()
            .map(|&b| {
                if !nrzi {
                    level = if b == 0 { -1.0 } else { 1.0 };
                } else if b == 0 {
                    level = -level;
                }
                level
            })
            .collect();
        let spb = self.fs / (self.baud * (1.0 + self.ppm * 1e-6));
        let n = (levels.len() as f64 * spb).ceil() as usize;
        let dev = self.baud / 4.0;
        for i in 0..n {
            let t = i as f64 / spb; // bits
            let k0 = (t - 2.5).floor().max(0.0) as usize;
            let k1 = ((t + 2.5).ceil() as usize).min(levels.len() - 1);
            let mut f = 0.0;
            for (k, &l) in levels.iter().enumerate().take(k1 + 1).skip(k0) {
                f += l * self.p(t - k as f64 - 0.5);
            }
            self.phase += 2.0 * PI * (dev * f + self.offset_hz) / self.fs;
            if self.phase > PI {
                self.phase -= 2.0 * PI;
            } else if self.phase < -PI {
                self.phase += 2.0 * PI;
            }
            let tb = levels.len() as f64 - t;
            let ramp = |x: f64| if x >= 8.0 { 1.0 } else { 0.5 - 0.5 * (PI * x / 8.0).cos() };
            let a = self.amplitude * ramp(t) * ramp(tb);
            out.push(Complex32::new((a * self.phase.cos()) as f32, (a * self.phase.sin()) as f32));
        }
    }
}

/// Noise standard deviation per real component for `ebn0_db` with carrier
/// amplitude `amplitude` at `fs` (complex noise density N0 = 2 sigma^2 / fs).
pub fn noise_sigma(fs: f64, amplitude: f64, ebn0_db: f64) -> f64 {
    let ebn0 = 10f64.powf(ebn0_db / 10.0);
    (amplitude * amplitude * fs / (2.0 * BAUD * ebn0)).sqrt()
}

/// Carrier amplitude for `ebn0_db` with noise `sigma` per component.
pub fn amplitude_for(fs: f64, sigma: f64, ebn0_db: f64) -> f64 {
    let ebn0 = 10f64.powf(ebn0_db / 10.0);
    (ebn0 * 2.0 * sigma * sigma * BAUD / fs).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builders_round_trip_through_the_parser() {
        use crate::ais::msg::{AisMessage, Body};
        for k in 0..16 {
            let b = mixed(k);
            let m = AisMessage::parse(&b).unwrap_or_else(|| panic!("type of {k}"));
            assert_ne!(m.body, Body::Unread, "{k}");
            assert_eq!(m.mmsi, 999_000_000 + k);
        }
        let m = AisMessage::parse(&type5(999_000_123, 1234567, "ABC1", "MADE-UP SHIP", 70, [100, 20, 10, 12], "PORT")).unwrap();
        assert!(m.text().contains("\"MADE-UP SHIP\" · call sign ABC1 · IMO 1234567 · type 70 (cargo) · 120 × 22 m"), "{}", m.text());
        assert_eq!(m.bits, 424);
    }

    #[test]
    fn erf_is_accurate() {
        assert!((erf(0.5) - 0.520_499_877_8).abs() < 2e-7);
        assert!((erf(-1.0) + 0.842_700_792_9).abs() < 2e-7);
    }
}
