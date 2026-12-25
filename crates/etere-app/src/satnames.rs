//! Amateur satellites' downlinks: a small built-in table, shown in place of
//! the band's service name on the second line under the frequency.
//!
//! Source: the AMSAT pages as of 17 December 2026 (downlink frequencies of
//! the satellites in service); not verified on the air. No Internet: the
//! table is only this file.

/// One downlink: a frequency (`lo == hi`) or a range, Hz, and its label.
struct Entry {
    lo: f64,
    hi: f64,
    label: &'static str,
}

const fn at(mhz: f64, label: &'static str) -> Entry {
    Entry { lo: mhz * 1e6, hi: mhz * 1e6, label }
}

const fn range(lo_mhz: f64, hi_mhz: f64, label: &'static str) -> Entry {
    Entry { lo: lo_mhz * 1e6, hi: hi_mhz * 1e6, label }
}

const TABLE: &[Entry] = &[
    at(145.800, "ISS · voice / SSTV"),
    at(145.825, "ISS · packet (APRS)"),
    at(437.800, "ISS · voice repeater"),
    at(436.795, "SO-50 · FM voice"),
    at(145.960, "AO-91 · FM voice"),
    at(435.400, "AO-123 · FM voice"),
    at(437.200, "CAS-3H · FM voice"),
    at(435.880, "IO-86 · FM voice"),
    at(145.900, "PO-101 · FM voice"),
    at(436.950, "RS95S · FM voice"),
    at(436.888, "SO-131 · FM voice"),
    at(436.665, "SO-132 · FM voice"),
    at(436.775, "CroCube · packet 9600"),
    at(436.785, "GRBBeta · packet 9600"),
    at(436.870, "KOSTKA · packet 9600"),
    at(436.925, "LASARsat · packet 9600"),
    at(436.680, "Marina · packet 9600"),
    at(435.900, "AO-129 · data"),
    at(436.830, "ARICA-2 · data"),
    at(437.125, "Foresail-1p · data"),
    at(436.400, "TEVEL2 · data"),
    at(437.625, "RS40S"),
    at(145.935, "AO-73 · telemetry"),
    range(145.925, 145.975, "AO-7 · SSB/CW transponder"),
    range(145.950, 145.970, "AO-73 · SSB/CW transponder"),
    range(145.855, 145.875, "JO-97 · SSB/CW transponder"),
    range(145.915, 145.935, "TO-108 · SSB/CW transponder"),
    range(435.800, 435.900, "FO-29 · SSB/CW transponder"),
    range(435.610, 435.670, "RS-44 · SSB/CW transponder"),
    at(435.795, "FO-29 · beacon (Morse)"),
    at(435.605, "RS-44 · beacon (Morse)"),
    at(145.910, "TO-108 · beacon (Morse)"),
];

/// How far from a single frequency the dial may be, Hz: the frequency shift
/// of a pass (about 4 kHz at 145 MHz, 12 kHz at 435 MHz).
fn tolerance(hz: f64) -> f64 {
    if hz < 300e6 { 4_000.0 } else { 12_000.0 }
}

/// The label of the satellite downlink at `hz`: an entry within its
/// tolerance or a range containing `hz`; where several fit, the nearest
/// centre (a range's centre) wins.
pub fn lookup(hz: f64) -> Option<&'static str> {
    TABLE
        .iter()
        .filter(|e| if e.lo == e.hi { (hz - e.lo).abs() <= tolerance(e.lo) } else { (e.lo..=e.hi).contains(&hz) })
        .min_by(|a, b| (hz - 0.5 * (a.lo + a.hi)).abs().total_cmp(&(hz - 0.5 * (b.lo + b.hi)).abs()))
        .map(|e| e.label)
}

#[cfg(test)]
mod tests {
    use super::lookup;

    #[test]
    fn nearest_entry_wins() {
        assert_eq!(lookup(436.795e6), Some("SO-50 · FM voice"));
        assert_eq!(lookup(436.795e6 + 9_000.0), Some("SO-50 · FM voice"));
        // Between CroCube (436.775) and GRBBeta (436.785): the nearer.
        assert_eq!(lookup(436.779e6), Some("CroCube · packet 9600"));
        assert_eq!(lookup(436.781e6), Some("GRBBeta · packet 9600"));
        assert_eq!(lookup(145.800e6 + 3_000.0), Some("ISS · voice / SSTV"));
        assert_eq!(lookup(145.825e6), Some("ISS · packet (APRS)"));
        // 145 MHz: 4 kHz at most from a single frequency.
        assert_eq!(lookup(145.907e6), Some("TO-108 · beacon (Morse)"));
        assert_eq!(lookup(145.905e6), None);
        assert_eq!(lookup(145.890e6), None);
        // Ranges: the centre counts; at 145.958 AO-91 (145.960) and AO-73's
        // range (centre 145.960) tie, the first in the table wins.
        assert_eq!(lookup(145.958e6), Some("AO-91 · FM voice"));
        assert_eq!(lookup(145.865e6), Some("JO-97 · SSB/CW transponder"));
        assert_eq!(lookup(435.640e6), Some("RS-44 · SSB/CW transponder"));
        assert_eq!(lookup(435.850e6), Some("FO-29 · SSB/CW transponder"));
        assert_eq!(lookup(433.5e6), None);
        assert_eq!(lookup(144.8e6), None);
    }
}
