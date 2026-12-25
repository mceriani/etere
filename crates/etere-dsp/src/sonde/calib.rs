//! RS41 calibration ("taratura"): 51 pieces of 16 bytes carried one per
//! frame in the status block, and the temperature / humidity computed from
//! the raw measurements of block 0x7A once the calibration is complete.
//!
//! Facts used (offsets in the 816-byte calibration, little-endian float32;
//! formulas) come from public descriptions of the RS41.
//!
//! Rule for the values: a value (temperature, humidity) is computed when
//! every piece holding a coefficient it reads was received in a status block
//! with a valid CRC (possibly after Reed-Solomon). The list of pieces is not
//! written by hand: the formulas read the coefficients through a [`Reader`]
//! that records which pieces the offsets fall in. When all 51 pieces are
//! present the calibration's own CRC-16 (bytes 0-1, over bytes 2..800) must
//! match too, otherwise no value at all. Never from missing or guessed pieces.

use std::cell::Cell;

use super::frame::{crc16, Meas};

pub const PIECES: usize = 51;
pub const PIECE_LEN: usize = 16;
pub const CAL_LEN: usize = PIECES * PIECE_LEN;

const RF1: usize = 0x3D;
const RF2: usize = 0x41;
const CF1: usize = 0x45;
const CF2: usize = 0x49;
const CO1: usize = 0x4D;
const CAL_T1: usize = 0x59;
const CAL_H: usize = 0x75;
const MTX_H: usize = 0x7D;
const CO2: usize = 0x125;
const CAL_T2: usize = 0x131;
const SONDE_TYPE: usize = 0x218;
/// End (exclusive) of the bytes covered by the calibration CRC.
const CRC_END: usize = 800;

/// Which calibration the values come from.
#[derive(Clone, Debug, PartialEq)]
pub enum CalStatus {
    /// All 51 pieces and the calibration CRC matches.
    Verified,
    /// Not all pieces yet: the values shown use only pieces received with a
    /// valid block CRC. `missing` lists every piece not received.
    Partial { missing: Vec<usize> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ptu {
    pub status: CalStatus,
    /// Air temperature (°C); None while a piece it needs is missing.
    pub temp_c: Option<f64>,
    /// Missing pieces needed by the temperature.
    pub temp_missing: Vec<usize>,
    /// Temperature of the humidity sensor (°C), with the humidity.
    pub humidity_sensor_c: Option<f64>,
    /// Relative humidity (%), 0-100; None while a piece it needs is missing.
    pub humidity_pct: Option<f64>,
    /// Missing pieces needed by the humidity (it also uses the temperature).
    pub humidity_missing: Vec<usize>,
}

/// Reads coefficients and records the pieces their bytes fall in.
struct Reader<'a> {
    cal: &'a Calibration,
    used: Cell<u64>,
}

impl Reader<'_> {
    fn new(cal: &Calibration) -> Reader<'_> {
        Reader { cal, used: Cell::new(0) }
    }

    fn f(&self, off: usize) -> f64 {
        for p in off / PIECE_LEN..=(off + 3) / PIECE_LEN {
            self.used.set(self.used.get() | 1 << p);
        }
        self.cal.f(off)
    }

    fn fs<const N: usize>(&self, off: usize) -> [f64; N] {
        std::array::from_fn(|i| self.f(off + 4 * i))
    }

    /// Pieces read so far that were not received.
    fn missing(&self) -> Vec<usize> {
        (0..PIECES).filter(|&p| self.used.get() >> p & 1 == 1 && !self.cal.have[p]).collect()
    }
}

/// Coefficients of one temperature sensor.
struct TempCoeffs {
    rf: [f64; 2],
    co: [f64; 3],
    cal: [f64; 3],
}

impl TempCoeffs {
    fn read(r: &Reader, co: usize, cal: usize) -> TempCoeffs {
        TempCoeffs { rf: [r.f(RF1), r.f(RF2)], co: r.fs::<3>(co), cal: r.fs::<3>(cal) }
    }

    /// Temperature from three counts (main, reference 1, reference 2).
    fn temperature(&self, m: &[u32]) -> Option<f64> {
        let (f, f1, f2) = (m[0] as f64, m[1] as f64, m[2] as f64);
        let [r1, r2] = self.rf;
        if f2 == f1 || r2 == r1 {
            return None;
        }
        let g = (f2 - f1) / (r2 - r1);
        let rb = (f1 * r2 - f2 * r1) / (f2 - f1);
        let r = (f / g - rb) * self.cal[0];
        let t = (self.co[0] + self.co[1] * r + self.co[2] * r * r + self.cal[1]) * (1.0 + self.cal[2]);
        t.is_finite().then_some(t)
    }
}

/// Coefficients of the humidity: both temperature sensors and the
/// capacitive sensor.
struct HumCoeffs {
    air: TempCoeffs,
    sensor: TempCoeffs,
    cf: [f64; 2],
    cal_h: [f64; 2],
    mtx: [f64; 42],
}

impl HumCoeffs {
    fn read(r: &Reader) -> HumCoeffs {
        HumCoeffs {
            air: TempCoeffs::read(r, CO1, CAL_T1),
            sensor: TempCoeffs::read(r, CO2, CAL_T2),
            cf: [r.f(CF1), r.f(CF2)],
            cal_h: r.fs::<2>(CAL_H),
            mtx: r.fs::<42>(MTX_H),
        }
    }

    /// (humidity %, humidity sensor temperature °C).
    fn humidity(&self, v: &[u32; 12]) -> Option<(f64, f64)> {
        let t = self.air.temperature(&v[0..3])?;
        let th = self.sensor.temperature(&v[6..9])?;
        let (f, f1, f2) = (v[3] as f64, v[4] as f64, v[5] as f64);
        if f2 == f1 {
            return None;
        }
        let cfh = (f - f1) / (f2 - f1);
        let [c1, c2] = self.cf;
        let cap = c1 + (c2 - c1) * cfh;
        let cp = (cap / self.cal_h[0] - 1.0) * self.cal_h[1];
        let trh = (th - 20.0) / 180.0;
        let mut rh = 0.0;
        let mut cpj = 1.0;
        for j in 0..7 {
            let mut bk = 1.0;
            for k in 0..6 {
                rh += cpj * bk * self.mtx[6 * j + k];
                bk *= trh;
            }
            cpj *= cp;
        }
        // No pressure correction (sonde without pressure sensor): empirical
        // term below -40 °C from the source description.
        if t < -40.0 {
            rh += (t + 40.0) / 12.0;
        }
        rh *= saturation_pa(th) / saturation_pa(t);
        rh.is_finite().then_some((rh.clamp(0.0, 100.0), th))
    }
}

#[derive(Clone)]
pub struct Calibration {
    bytes: [u8; CAL_LEN],
    have: [bool; PIECES],
    /// Pieces received again with a different content (kept: the latest).
    pub conflicts: u32,
}

impl Default for Calibration {
    fn default() -> Self {
        Self::new()
    }
}

impl Calibration {
    pub fn new() -> Self {
        Calibration { bytes: [0; CAL_LEN], have: [false; PIECES], conflicts: 0 }
    }

    /// Stores piece `index` (from a status block with a valid CRC).
    pub fn add(&mut self, index: u8, data: &[u8; 16]) {
        let i = index as usize;
        if i >= PIECES {
            return;
        }
        let dst = &mut self.bytes[i * PIECE_LEN..(i + 1) * PIECE_LEN];
        // The last piece carries run-time values that change in flight.
        if self.have[i] && dst != data && i < PIECES - 1 {
            self.conflicts += 1;
        }
        dst.copy_from_slice(data);
        self.have[i] = true;
    }

    pub fn count(&self) -> usize {
        self.have.iter().filter(|&&h| h).count()
    }

    pub fn missing(&self) -> Vec<usize> {
        (0..PIECES).filter(|&i| !self.have[i]).collect()
    }

    /// All pieces present.
    pub fn complete(&self) -> bool {
        self.count() == PIECES
    }

    /// Complete and its own CRC matches.
    pub fn verified(&self) -> bool {
        self.complete() && crc16(&self.bytes[2..CRC_END]) == u16::from_le_bytes([self.bytes[0], self.bytes[1]])
    }

    fn f(&self, off: usize) -> f64 {
        f32::from_le_bytes([self.bytes[off], self.bytes[off + 1], self.bytes[off + 2], self.bytes[off + 3]]) as f64
    }

    /// Sonde type text (e.g. "RS41-SG"), once verified.
    pub fn sonde_type(&self) -> Option<String> {
        if !self.verified() {
            return None;
        }
        let t: String = self.bytes[SONDE_TYPE..SONDE_TYPE + 10].iter().take_while(|&&c| c != 0).map(|&c| if c.is_ascii_graphic() { c as char } else { '?' }).collect();
        Some(t)
    }

    /// Whether the calibration declares a pressure sensor (type "RS41-SGP").
    pub fn has_pressure_sensor(&self) -> bool {
        self.verified() && self.bytes[SONDE_TYPE + 7] == b'P'
    }

    /// Temperature and humidity of one measurement block. None when all 51
    /// pieces are present but the calibration CRC does not match. Otherwise
    /// each value is present only if every piece it reads was received (and
    /// the measurements are not degenerate); the missing pieces it needs are
    /// listed.
    pub fn ptu(&self, meas: &Meas) -> Option<Ptu> {
        let status = if self.complete() {
            if !self.verified() {
                return None;
            }
            CalStatus::Verified
        } else {
            CalStatus::Partial { missing: self.missing() }
        };
        let v = &meas.values;
        let rt = Reader::new(self);
        let tc = TempCoeffs::read(&rt, CO1, CAL_T1);
        let temp_missing = rt.missing();
        let temp_c = if temp_missing.is_empty() { tc.temperature(&v[0..3]) } else { None };
        let rh = Reader::new(self);
        let hc = HumCoeffs::read(&rh);
        let humidity_missing = rh.missing();
        let hum = if humidity_missing.is_empty() { hc.humidity(v) } else { None };
        Some(Ptu {
            status,
            temp_c,
            temp_missing,
            humidity_sensor_c: hum.map(|h| h.1),
            humidity_pct: hum.map(|h| h.0),
            humidity_missing,
        })
    }

    /// Pieces read by the temperature and by the humidity formulas (derived
    /// from the offsets the formulas read).
    pub fn pieces_used(&self) -> (Vec<usize>, Vec<usize>) {
        let list = |r: &Reader| (0..PIECES).filter(|&p| r.used.get() >> p & 1 == 1).collect();
        let rt = Reader::new(self);
        TempCoeffs::read(&rt, CO1, CAL_T1);
        let rh = Reader::new(self);
        HumCoeffs::read(&rh);
        (list(&rt), list(&rh))
    }
}

/// Saturation vapour pressure over water (Pa), Hyland-Wexler form.
pub fn saturation_pa(t_c: f64) -> f64 {
    let t = t_c + 273.15;
    (-5800.2206 / t + 1.3914993 + 6.5459673 * t.ln() - 4.8640239e-2 * t + 4.1764768e-5 * t * t - 1.4452093e-8 * t * t * t).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturation_pressure_reference_points() {
        // Hyland-Wexler over water: about 611 Pa at 0 °C, 2339 Pa at 20 °C.
        assert!((saturation_pa(0.0) - 611.2).abs() < 1.0);
        assert!((saturation_pa(20.0) - 2339.0).abs() < 3.0);
    }

    #[test]
    fn used_pieces_follow_the_offsets() {
        let (t, h) = Calibration::new().pieces_used();
        // RF1 0x3D .. CAL_T1 0x59+12: pieces 3 to 6.
        assert_eq!(t, vec![3, 4, 5, 6]);
        // Up to CAL_T2 0x131+12 = 0x13D: pieces 3 to 19.
        assert_eq!(h, (3..=19).collect::<Vec<_>>());
    }

    #[test]
    fn nothing_without_pieces_and_nothing_with_a_wrong_table_crc() {
        let mut c = Calibration::new();
        let meas = Meas { values: [1; 12], pressure_temp_c: 0.0 };
        let p = c.ptu(&meas).expect("partial");
        assert!(p.temp_c.is_none() && p.humidity_pct.is_none());
        assert_eq!(p.temp_missing, vec![3, 4, 5, 6]);
        for i in 0..51u8 {
            c.add(i, &[i; 16]);
        }
        assert!(c.complete());
        // Invented bytes: the calibration CRC does not match.
        assert!(!c.verified());
        assert!(c.ptu(&meas).is_none());
    }
}
