//! Tone and code tables of the selective-signalling systems.
//!
//! Sources (read on screen):
//! - CTCSS: the tone list of EIA RS-220-A / TIA-603-E as tabulated in the
//!   Wikipedia article "Continuous Tone-Coded Squelch System" (table of
//!   tones, with the non-TIA-603-E tones marked).
//! - DCS: the 83 codes of TIA-603-E as listed in the Wikipedia article
//!   "Digital-Coded Squelch", and the 112-code chart with the inverted pairs
//!   of the RadioReference wiki page "CDCSS".

/// One CTCSS tone of the list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtcssTone {
    pub hz: f32,
    /// In TIA-603-E (false: non-standard tones found in many radios).
    pub standard: bool,
}

const fn t(hz: f32, standard: bool) -> CtcssTone {
    CtcssTone { hz, standard }
}

/// The CTCSS tones, ascending.
pub const CTCSS: [CtcssTone; 51] = [
    t(67.0, true),
    t(69.3, true),
    t(71.9, true),
    t(74.4, true),
    t(77.0, true),
    t(79.7, true),
    t(82.5, true),
    t(85.4, true),
    t(88.5, true),
    t(91.5, true),
    t(94.8, true),
    t(97.4, true),
    t(100.0, true),
    t(103.5, true),
    t(107.2, true),
    t(110.9, true),
    t(114.8, true),
    t(118.8, true),
    t(123.0, true),
    t(127.3, true),
    t(131.8, true),
    t(136.5, true),
    t(141.3, true),
    t(146.2, true),
    t(150.0, false),
    t(151.4, true),
    t(156.7, true),
    t(159.8, false),
    t(162.2, true),
    t(165.5, false),
    t(167.9, true),
    t(171.3, false),
    t(173.8, true),
    t(177.3, false),
    t(179.9, true),
    t(183.5, false),
    t(186.2, true),
    t(189.9, false),
    t(192.8, true),
    t(196.6, false),
    t(199.5, false),
    t(203.5, true),
    t(206.5, false),
    t(210.7, true),
    t(218.1, true),
    t(225.7, true),
    t(229.1, false),
    t(233.6, true),
    t(241.8, true),
    t(250.3, true),
    t(254.1, false),
];

/// Nearest CTCSS tone to `hz` and the distance in Hz.
pub fn nearest_ctcss(hz: f32) -> (CtcssTone, f32) {
    let mut best = CTCSS[0];
    for c in CTCSS {
        if (c.hz - hz).abs() < (best.hz - hz).abs() {
            best = c;
        }
    }
    (best, hz - best.hz)
}

/// The 112 DCS codes of the RadioReference chart (octal digits written as
/// a number, e.g. 0o023 is code "023").
pub const DCS_CODES: [u16; 112] = [
    0o006, 0o007, 0o015, 0o017, 0o021, 0o023, 0o025, 0o026, 0o031, 0o032, 0o036, 0o043, 0o047, 0o050, 0o051, 0o053, 0o054, 0o065, 0o071, 0o072, 0o073, 0o074, 0o114, 0o115, 0o116, 0o122, 0o125, 0o131,
    0o132, 0o134, 0o141, 0o143, 0o145, 0o152, 0o155, 0o156, 0o162, 0o165, 0o172, 0o174, 0o205, 0o212, 0o214, 0o223, 0o225, 0o226, 0o243, 0o244, 0o245, 0o246, 0o251, 0o252, 0o255, 0o261, 0o263, 0o265,
    0o266, 0o271, 0o274, 0o306, 0o311, 0o315, 0o325, 0o331, 0o332, 0o343, 0o346, 0o351, 0o356, 0o364, 0o365, 0o371, 0o411, 0o412, 0o413, 0o423, 0o431, 0o432, 0o445, 0o446, 0o452, 0o454, 0o455, 0o462,
    0o464, 0o465, 0o466, 0o503, 0o506, 0o516, 0o523, 0o526, 0o532, 0o546, 0o565, 0o606, 0o612, 0o624, 0o627, 0o631, 0o632, 0o654, 0o662, 0o664, 0o703, 0o712, 0o723, 0o731, 0o732, 0o734, 0o743, 0o754,
];

/// The 83 DCS codes of TIA-603-E.
pub const DCS_STANDARD: [u16; 83] = [
    0o023, 0o025, 0o026, 0o031, 0o032, 0o043, 0o047, 0o051, 0o054, 0o065, 0o071, 0o072, 0o073, 0o074, 0o114, 0o115, 0o116, 0o125, 0o131, 0o132, 0o134, 0o143, 0o152, 0o155, 0o156, 0o162, 0o165, 0o172,
    0o174, 0o205, 0o223, 0o226, 0o243, 0o244, 0o245, 0o251, 0o261, 0o263, 0o265, 0o271, 0o306, 0o311, 0o315, 0o331, 0o343, 0o346, 0o351, 0o364, 0o365, 0o371, 0o411, 0o412, 0o413, 0o423, 0o431, 0o432,
    0o445, 0o464, 0o465, 0o466, 0o503, 0o506, 0o516, 0o532, 0o546, 0o565, 0o606, 0o612, 0o624, 0o627, 0o631, 0o632, 0o654, 0o662, 0o664, 0o703, 0o712, 0o723, 0o731, 0o732, 0o734, 0o743, 0o754,
];

pub fn dcs_is_standard(code: u16) -> bool {
    DCS_STANDARD.contains(&code)
}

/// DTMF row and column frequencies (ITU-T Q.23), Hz.
pub const DTMF_ROWS: [f32; 4] = [697.0, 770.0, 852.0, 941.0];
pub const DTMF_COLS: [f32; 4] = [1209.0, 1336.0, 1477.0, 1633.0];
/// Key at (row, column).
pub const DTMF_KEYS: [[char; 4]; 4] = [['1', '2', '3', 'A'], ['4', '5', '6', 'B'], ['7', '8', '9', 'C'], ['*', '0', '#', 'D']];

/// Repeater access tone, Hz.
pub const TONE_BURST_HZ: f32 = 1750.0;

/// A sequential selective-calling standard (5-tone and similar).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelcallStandard {
    Eea,
    Ccir1,
    Zvei1,
    Zvei2,
}

impl SelcallStandard {
    pub const ALL: [SelcallStandard; 4] = [SelcallStandard::Eea, SelcallStandard::Ccir1, SelcallStandard::Zvei1, SelcallStandard::Zvei2];

    pub fn name(self) -> &'static str {
        match self {
            SelcallStandard::Eea => "EEA",
            SelcallStandard::Ccir1 => "CCIR-1",
            SelcallStandard::Zvei1 => "ZVEI-1",
            SelcallStandard::Zvei2 => "ZVEI-2",
        }
    }

    /// Tone frequencies of the symbols 0-9, A, B, C, D, E, F (Hz).
    /// Source: Wikipedia "Selcall" (tone table); ZVEI-1/2 cross-checked with
    /// the Signal Identification Wiki "ZVEI Selcall" (digits and A, E, F
    /// agree; ZVEI-2 B differs between the two: 825 / 810 Hz).
    pub fn tones(self) -> &'static [f32; 16] {
        match self {
            SelcallStandard::Eea => &[1981.0, 1124.0, 1197.0, 1275.0, 1358.0, 1446.0, 1540.0, 1640.0, 1747.0, 1860.0, 1055.0, 930.0, 2400.0, 991.0, 2110.0, 2247.0],
            SelcallStandard::Ccir1 => &[1981.0, 1124.0, 1197.0, 1275.0, 1358.0, 1446.0, 1540.0, 1640.0, 1747.0, 1860.0, 2400.0, 930.0, 2247.0, 991.0, 2110.0, 1055.0],
            SelcallStandard::Zvei1 => &[2400.0, 1060.0, 1160.0, 1270.0, 1400.0, 1530.0, 1670.0, 1830.0, 2000.0, 2200.0, 2800.0, 810.0, 970.0, 885.0, 2600.0, 680.0],
            SelcallStandard::Zvei2 => &[2400.0, 1060.0, 1160.0, 1270.0, 1400.0, 1530.0, 1670.0, 1830.0, 2000.0, 2200.0, 885.0, 825.0, 740.0, 680.0, 970.0, 2600.0],
        }
    }

    /// Nominal tone period, ms: EEA 40 (Signal Identification Wiki "EEA"),
    /// CCIR-1 100 (Signal Identification Wiki "CCIR Selcall"), ZVEI 70 +-15
    /// (Signal Identification Wiki "ZVEI Selcall").
    pub fn period_ms(self) -> f32 {
        match self {
            SelcallStandard::Eea => 40.0,
            SelcallStandard::Ccir1 => 100.0,
            SelcallStandard::Zvei1 | SelcallStandard::Zvei2 => 70.0,
        }
    }

    /// Range of measured periods accepted for the standard, ms.
    pub fn period_range_ms(self) -> (f32, f32) {
        match self {
            SelcallStandard::Eea => (32.0, 52.0),
            SelcallStandard::Ccir1 => (88.0, 115.0),
            SelcallStandard::Zvei1 | SelcallStandard::Zvei2 => (55.0, 86.0),
        }
    }
}

/// Symbol characters in table order (E is the repeat tone).
pub const SELCALL_SYMBOLS: [char; 16] = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F'];
/// Index of the repeat symbol.
pub const SELCALL_REPEAT: usize = 14;
/// Frequency tolerance of a selcall tone (ZVEI must-decode bandwidth,
/// +-1.5 %, Signal Identification Wiki "ZVEI Selcall").
pub const SELCALL_TOL: f32 = 0.015;

/// True when `hz` is within [`SELCALL_TOL`] of a tone of any standard.
pub fn is_selcall_tone(hz: f32) -> bool {
    SelcallStandard::ALL.iter().any(|s| s.tones().iter().any(|&t| (hz - t).abs() <= SELCALL_TOL * t))
}

/// CTCSS acceptance tolerance around nominal tone `i`: 0.5 % of the tone,
/// at most 40 % of the distance to the nearest other tone of the table.
pub fn ctcss_tolerance(i: usize) -> f32 {
    let f = CTCSS[i].hz;
    let mut d = f32::MAX;
    if i > 0 {
        d = d.min(f - CTCSS[i - 1].hz);
    }
    if i + 1 < CTCSS.len() {
        d = d.min(CTCSS[i + 1].hz - f);
    }
    (0.005 * f).min(0.4 * d)
}
