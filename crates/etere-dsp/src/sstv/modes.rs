//! The SSTV signal format: every tone and every timing of the decoder and
//! of the test transmitter lives in this one module (published mode
//! specifications).

/// Line sync, Hz.
pub const SYNC_HZ: f64 = 1200.0;
/// Pixel value 0, Hz.
pub const BLACK_HZ: f64 = 1500.0;
/// Pixel value 255, Hz.
pub const WHITE_HZ: f64 = 2300.0;
/// Header: leader tone, Hz, and its length, ms (twice, with a break).
pub const LEADER_HZ: f64 = 1900.0;
pub const LEADER_MS: f64 = 300.0;
/// Header: the break between the two leaders (at [`SYNC_HZ`]), ms.
pub const BREAK_MS: f64 = 10.0;
/// Header: start bit, 7 data bits (least significant first), even parity
/// bit, stop bit; each this long, ms. Start and stop bits at [`SYNC_HZ`].
pub const VIS_BIT_MS: f64 = 30.0;
pub const VIS_ONE_HZ: f64 = 1100.0;
pub const VIS_ZERO_HZ: f64 = 1300.0;
/// Robot 36 separator: even lines (counting from 0) at [`BLACK_HZ`], odd
/// lines at [`WHITE_HZ`].
pub const R36_SEP_EVEN_HZ: f64 = BLACK_HZ;
pub const R36_SEP_ODD_HZ: f64 = WHITE_HZ;

/// Pixel value (0..255) of a tone, Hz.
pub fn value_of(hz: f64) -> f64 {
    (hz - BLACK_HZ) * 255.0 / (WHITE_HZ - BLACK_HZ)
}

/// Tone of a pixel value (0..255), Hz.
pub fn tone_of(v: f64) -> f64 {
    BLACK_HZ + v * (WHITE_HZ - BLACK_HZ) / 255.0
}

/// One part of a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Line sync at [`SYNC_HZ`].
    Sync,
    /// Porch or separator at the given tone (the decoder does not rely on
    /// it: sources differ).
    Gap(u16),
    /// Robot 36 separator: [`R36_SEP_EVEN_HZ`] / [`R36_SEP_ODD_HZ`].
    Sep,
    R,
    G,
    B,
    /// Luminance (PD: of the first line of the pair).
    Y,
    /// PD: luminance of the second line of the pair.
    Y2,
    Ry,
    By,
    /// Robot 36: R-Y on even lines, B-Y on odd lines.
    Chroma,
}

/// Colour encoding of a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Martin,
    Scottie,
    Robot36,
    Robot72,
    Pd,
}

/// One mode. A unit is one line, or a pair of lines for PD.
#[derive(Debug)]
pub struct Mode {
    pub code: &'static str,
    pub name: &'static str,
    pub vis: u8,
    pub width: usize,
    pub height: usize,
    pub family: Family,
    /// Sent once before the first line (Scottie: one more sync).
    pub pre: &'static [(Part, f64)],
    /// One unit, in order: (part, ms).
    pub unit: &'static [(Part, f64)],
}

macro_rules! martin {
    ($s:expr) => {
        &[(Part::Sync, 4.862), (Part::Gap(1500), 0.572), (Part::G, $s), (Part::Gap(1500), 0.572), (Part::B, $s), (Part::Gap(1500), 0.572), (Part::R, $s), (Part::Gap(1500), 0.572)]
    };
}
macro_rules! scottie {
    ($s:expr) => {
        &[(Part::Gap(1500), 1.5), (Part::G, $s), (Part::Gap(1500), 1.5), (Part::B, $s), (Part::Sync, 9.0), (Part::Gap(1500), 1.5), (Part::R, $s)]
    };
}
macro_rules! pd {
    ($s:expr) => {
        &[(Part::Sync, 20.0), (Part::Gap(1500), 2.08), (Part::Y, $s), (Part::Ry, $s), (Part::By, $s), (Part::Y2, $s)]
    };
}
const SCOTTIE_PRE: &[(Part, f64)] = &[(Part::Sync, 9.0)];

/// The modes received (colour only).
pub static MODES: [Mode; 14] = [
    Mode { code: "M1", name: "Martin M1", vis: 44, width: 320, height: 256, family: Family::Martin, pre: &[], unit: martin!(146.432) },
    Mode { code: "M2", name: "Martin M2", vis: 40, width: 320, height: 256, family: Family::Martin, pre: &[], unit: martin!(73.216) },
    Mode { code: "S1", name: "Scottie S1", vis: 60, width: 320, height: 256, family: Family::Scottie, pre: SCOTTIE_PRE, unit: scottie!(138.240) },
    Mode { code: "S2", name: "Scottie S2", vis: 56, width: 320, height: 256, family: Family::Scottie, pre: SCOTTIE_PRE, unit: scottie!(88.064) },
    Mode { code: "SDX", name: "Scottie DX", vis: 76, width: 320, height: 256, family: Family::Scottie, pre: SCOTTIE_PRE, unit: scottie!(345.600) },
    Mode {
        code: "R36",
        name: "Robot 36",
        vis: 8,
        width: 320,
        height: 240,
        family: Family::Robot36,
        pre: &[],
        // A second published description divides the 150 ms otherwise:
        // sync 10.5, Y 90.0, separator 4.5, chroma 45.0 (no porches). The
        // brief's numbers are kept (its test files use them); switch to
        // these if a real signal says so.
        unit: &[(Part::Sync, 9.0), (Part::Gap(1500), 3.0), (Part::Y, 88.0), (Part::Sep, 4.5), (Part::Gap(1900), 1.5), (Part::Chroma, 44.0)],
    },
    Mode {
        code: "R72",
        name: "Robot 72",
        vis: 12,
        width: 320,
        height: 240,
        family: Family::Robot72,
        pre: &[],
        unit: &[
            (Part::Sync, 9.0),
            (Part::Gap(1500), 3.0),
            (Part::Y, 138.0),
            (Part::Gap(1500), 4.5),
            (Part::Gap(1900), 1.5),
            (Part::Ry, 69.0),
            (Part::Gap(2300), 4.5),
            (Part::Gap(1500), 1.5),
            (Part::By, 69.0),
        ],
    },
    Mode { code: "PD50", name: "PD50", vis: 93, width: 320, height: 256, family: Family::Pd, pre: &[], unit: pd!(91.520) },
    Mode { code: "PD90", name: "PD90", vis: 99, width: 320, height: 256, family: Family::Pd, pre: &[], unit: pd!(170.240) },
    Mode { code: "PD120", name: "PD120", vis: 95, width: 640, height: 496, family: Family::Pd, pre: &[], unit: pd!(121.600) },
    Mode { code: "PD160", name: "PD160", vis: 98, width: 512, height: 400, family: Family::Pd, pre: &[], unit: pd!(195.584) },
    Mode { code: "PD180", name: "PD180", vis: 96, width: 640, height: 496, family: Family::Pd, pre: &[], unit: pd!(183.040) },
    Mode { code: "PD240", name: "PD240", vis: 97, width: 640, height: 496, family: Family::Pd, pre: &[], unit: pd!(244.480) },
    Mode { code: "PD290", name: "PD290", vis: 94, width: 800, height: 616, family: Family::Pd, pre: &[], unit: pd!(228.800) },
];

/// Robot and PD colour: Y, R-Y, B-Y (0..255) from R, G, B (0..255).
pub fn to_ycc(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let y = 16.0 + (65.738 * r + 129.057 * g + 25.064 * b) / 256.0;
    let ry = 128.0 + (112.439 * r - 94.154 * g - 18.285 * b) / 256.0;
    let by = 128.0 + (-37.945 * r - 74.494 * g + 112.439 * b) / 256.0;
    (y, ry, by)
}

/// The inverse of [`to_ycc`]: (R, G, B) from (Y, R-Y, B-Y), not clamped.
/// The matrix is inverted from the forward one (no second set of numbers).
pub fn from_ycc(y: f64, ry: f64, by: f64) -> (f64, f64, f64) {
    let m = ycc_inverse();
    let (a, b, c) = (y - 16.0, ry - 128.0, by - 128.0);
    (m[0][0] * a + m[0][1] * b + m[0][2] * c, m[1][0] * a + m[1][1] * b + m[1][2] * c, m[2][0] * a + m[2][1] * b + m[2][2] * c)
}

/// Inverse of the forward colour matrix (computed once).
pub fn ycc_inverse() -> &'static [[f64; 3]; 3] {
    static INV: std::sync::OnceLock<[[f64; 3]; 3]> = std::sync::OnceLock::new();
    INV.get_or_init(|| {
        // Forward matrix: columns R, G, B; rows Y, R-Y, B-Y (offsets aside).
        let f = |r, g, b| {
            let (y, ry, by) = to_ycc(r, g, b);
            [y - 16.0, ry - 128.0, by - 128.0]
        };
        let (cr, cg, cb) = (f(1.0, 0.0, 0.0), f(0.0, 1.0, 0.0), f(0.0, 0.0, 1.0));
        let m = [[cr[0], cg[0], cb[0]], [cr[1], cg[1], cb[1]], [cr[2], cg[2], cb[2]]];
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let c = |i: usize, j: usize| {
            let (r0, r1) = ((j + 1) % 3, (j + 2) % 3);
            let (c0, c1) = ((i + 1) % 3, (i + 2) % 3);
            (m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]) / det
        };
        [[c(0, 0), c(0, 1), c(0, 2)], [c(1, 0), c(1, 1), c(1, 2)], [c(2, 0), c(2, 1), c(2, 2)]]
    })
}

impl Mode {
    pub fn by_code(code: &str) -> Option<&'static Mode> {
        MODES.iter().find(|m| m.code.eq_ignore_ascii_case(code))
    }

    pub fn by_vis(vis: u8) -> Option<&'static Mode> {
        MODES.iter().find(|m| m.vis == vis)
    }

    /// Lines per unit (PD: 2).
    pub fn lines_per_unit(&self) -> usize {
        if self.unit.iter().any(|p| p.0 == Part::Y2) {
            2
        } else {
            1
        }
    }

    /// Units in a picture.
    pub fn units(&self) -> usize {
        self.height / self.lines_per_unit()
    }

    /// Length of a unit, ms.
    pub fn unit_ms(&self) -> f64 {
        self.unit.iter().map(|p| p.1).sum()
    }

    pub fn pre_ms(&self) -> f64 {
        self.pre.iter().map(|p| p.1).sum()
    }

    /// The unit's sync: (start within the unit, length), ms.
    pub fn sync(&self) -> (f64, f64) {
        let mut t = 0.0;
        for &(p, ms) in self.unit {
            if p == Part::Sync {
                return (t, ms);
            }
            t += ms;
        }
        unreachable!("every unit has a sync")
    }

    /// The whole picture with its header, ms.
    pub fn picture_ms(&self) -> f64 {
        self.pre_ms() + self.units() as f64 * self.unit_ms()
    }
}

/// Length of the header from the first leader's start to the end of the
/// stop bit, ms.
pub fn header_ms() -> f64 {
    2.0 * LEADER_MS + BREAK_MS + 10.0 * VIS_BIT_MS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_consistent() {
        for m in &MODES {
            assert_eq!(m.height % m.lines_per_unit(), 0, "{}", m.code);
            assert_eq!(m.unit.iter().filter(|p| p.0 == Part::Sync).count(), 1, "{}", m.code);
            assert!(MODES.iter().filter(|o| o.vis == m.vis).count() == 1);
        }
        // Unit lengths: M1 446.446 ms, S1 428.22 ms, R36 150 ms, PD290 937.28 ms.
        assert!((Mode::by_code("M1").unwrap().unit_ms() - 446.446).abs() < 1e-9);
        assert!((Mode::by_code("S1").unwrap().unit_ms() - 428.22).abs() < 1e-9);
        assert!((Mode::by_code("R36").unwrap().unit_ms() - 150.0).abs() < 1e-9);
        assert!((Mode::by_code("PD290").unwrap().unit_ms() - 937.28).abs() < 1e-9);
        assert_eq!(Mode::by_code("S1").unwrap().sync(), (1.5 + 138.24 + 1.5 + 138.24, 9.0));
    }

    #[test]
    fn colours_round_trip() {
        for &(r, g, b) in &[(0.0, 0.0, 0.0), (255.0, 255.0, 255.0), (200.0, 40.0, 40.0), (10.0, 128.0, 250.0)] {
            let (y, ry, by) = to_ycc(r, g, b);
            let (r2, g2, b2) = from_ycc(y, ry, by);
            assert!((r - r2).abs() < 1e-6 && (g - g2).abs() < 1e-6 && (b - b2).abs() < 1e-6, "{r} {g} {b} -> {r2} {g2} {b2}");
        }
    }
}
