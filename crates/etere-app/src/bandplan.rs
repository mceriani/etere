//! Band plan for a listener in Italy: frequency range -> service name,
//! default mode, channel step and bandwidth. Used for the classifier hint,
//! the "suggested" type in scan results, scan presets and the service label
//! next to the VFO.
//!
//! Lookups return the *narrowest* entry containing the frequency, so specific
//! allocations (PMR446, LPD, marine channel 16 ...) win over the wide bands
//! that contain them. Entries marked `// CHECK` have edges I am not certain
//! of; they are kept conservative (slightly narrower than the allocation).

use etere_dsp::Mode;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub lo_hz: f64,
    pub hi_hz: f64,
    /// Service name shown to the user.
    pub name: &'static str,
    /// Mode to use by default; `None` when there is nothing analog to listen
    /// to (digital/encrypted services, radar, satellites' data downlinks).
    pub mode: Option<Mode>,
    /// Channel raster, Hz (tuning step suggestion).
    pub step_hz: f64,
    /// Channel bandwidth for `mode`, Hz.
    pub bw_hz: f32,
    /// Offered as a scan preset.
    pub preset: bool,
    /// Typical content when nothing was measured ("suggested" label).
    pub content: &'static str,
}

const K: f64 = 1e3;
const M: f64 = 1e6;
const STEP_8_33: f64 = 25_000.0 / 3.0;

macro_rules! band {
    ($lo:expr, $hi:expr, $name:expr, $mode:expr, $step:expr, $bw:expr, $preset:expr, $content:expr) => {
        Band { lo_hz: $lo, hi_hz: $hi, name: $name, mode: $mode, step_hz: $step, bw_hz: $bw, preset: $preset, content: $content }
    };
}

use Mode::{Am, Lsb, Nfm, Usb, Wfm};

/// The table. Order does not matter (narrowest match wins).
pub const BANDS: &[Band] = &[
    // --- LF / MF / HF broadcast and utilities -------------------------------
    band!(148.5 * K, 283.5 * K, "Broadcast long wave", Some(Am), 9.0 * K, 9_000.0, false, "AM radio"),
    band!(526.5 * K, 1606.5 * K, "Broadcast medium wave", Some(Am), 9.0 * K, 9_000.0, true, "AM radio"),
    band!(1.810 * M, 2.000 * M, "Amateur radio 160 m", Some(Lsb), 100.0, 2_800.0, false, "amateur radio SSB/CW"),
    band!(2.300 * M, 2.495 * M, "Broadcast 120 m (tropical)", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(3.200 * M, 3.400 * M, "Broadcast 90 m (tropical)", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(3.500 * M, 3.800 * M, "Amateur radio 80 m", Some(Lsb), 100.0, 2_800.0, true, "amateur radio SSB/CW"),
    band!(3.900 * M, 4.000 * M, "Broadcast 75 m", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(4.750 * M, 5.060 * M, "Broadcast 60 m (tropical)", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    // CHECK: 60 m amateur segment in Italy (5351.5-5366.5 kHz, secondary).
    band!(5.3515 * M, 5.3665 * M, "Amateur radio 60 m", Some(Usb), 100.0, 2_800.0, false, "amateur radio SSB/CW"),
    band!(5.900 * M, 6.200 * M, "Broadcast 49 m", Some(Am), 5.0 * K, 9_000.0, true, "AM radio"),
    band!(7.000 * M, 7.200 * M, "Amateur radio 40 m", Some(Lsb), 100.0, 2_800.0, true, "amateur radio SSB/CW"),
    band!(7.200 * M, 7.450 * M, "Broadcast 41 m", Some(Am), 5.0 * K, 9_000.0, true, "AM radio"),
    band!(9.400 * M, 9.900 * M, "Broadcast 31 m", Some(Am), 5.0 * K, 9_000.0, true, "AM radio"),
    band!(10.100 * M, 10.150 * M, "Amateur radio 30 m", Some(Usb), 100.0, 2_800.0, false, "amateur radio CW/digital"),
    band!(11.600 * M, 12.100 * M, "Broadcast 25 m", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(13.570 * M, 13.870 * M, "Broadcast 22 m", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(14.000 * M, 14.350 * M, "Amateur radio 20 m", Some(Usb), 100.0, 2_800.0, true, "amateur radio SSB/CW"),
    band!(15.100 * M, 15.800 * M, "Broadcast 19 m", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(17.480 * M, 17.900 * M, "Broadcast 16 m", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(18.068 * M, 18.168 * M, "Amateur radio 17 m", Some(Usb), 100.0, 2_800.0, false, "amateur radio SSB/CW"),
    band!(21.000 * M, 21.450 * M, "Amateur radio 15 m", Some(Usb), 100.0, 2_800.0, false, "amateur radio SSB/CW"),
    band!(21.450 * M, 21.850 * M, "Broadcast 13 m", Some(Am), 5.0 * K, 9_000.0, false, "AM radio"),
    band!(24.890 * M, 24.990 * M, "Amateur radio 12 m", Some(Usb), 100.0, 2_800.0, false, "amateur radio SSB/CW"),
    // CB: 40 channels 26.965-27.405 MHz, AM/FM (FM more common today).
    band!(26.960 * M, 27.410 * M, "CB 27 MHz", Some(Am), 10.0 * K, 8_000.0, true, "CB (AM/FM)"),
    band!(28.000 * M, 29.700 * M, "Amateur radio 10 m", Some(Usb), 100.0, 2_800.0, false, "amateur radio SSB/FM"),
    // --- VHF ------------------------------------------------------------------
    band!(50.000 * M, 52.000 * M, "Amateur radio 6 m", Some(Usb), 100.0, 2_800.0, false, "amateur radio SSB/FM"),
    // Generic fillers for the gaps (no presets): the label and the hint are
    // right, the names claim no more than that. CHECK: Italian allocations
    // in detail (fixed/mobile services, military, private mobile radio).
    band!(52.000 * M, 68.000 * M, "Fixed and mobile services (low VHF)", Some(Nfm), 12.5 * K, 12_500.0, false, "professional radio FM"),
    band!(68.000 * M, 87.500 * M, "Fixed and mobile services (low VHF)", Some(Nfm), 12.5 * K, 12_500.0, false, "professional radio FM"),
    band!(87.500 * M, 108.000 * M, "Broadcast FM", Some(Wfm), 100.0 * K, 180_000.0, true, "FM radio"),
    band!(108.000 * M, 117.975 * M, "Aeronautical radionavigation (VOR/ILS)", Some(Am), 50.0 * K, 10_000.0, false, "VOR/ILS beacon"),
    band!(118.000 * M, 137.000 * M, "Airband", Some(Am), STEP_8_33, 8_000.0, true, "aeronautical voice AM"),
    band!(121.490 * M, 121.510 * M, "Aeronautical emergency 121.5", Some(Am), STEP_8_33, 8_000.0, false, "emergency"),
    band!(137.000 * M, 138.000 * M, "Weather/LEO satellites", Some(Wfm), 1.0 * K, 40_000.0, true, "satellites (APT/LRPT)"),
    // CHECK: 138-144 MHz aeronautical / military use in Italy.
    band!(138.000 * M, 144.000 * M, "Aeronautical and military services (VHF)", Some(Am), 25.0 * K, 8_000.0, false, "aeronautical/military (AM or FM)"),
    // CHECK: VHF private mobile radio segments.
    band!(146.000 * M, 156.000 * M, "Professional mobile radio (VHF)", Some(Nfm), 12.5 * K, 12_500.0, false, "professional radio FM/digital"),
    band!(162.025 * M, 174.000 * M, "Professional mobile radio (VHF)", Some(Nfm), 12.5 * K, 12_500.0, false, "professional radio FM/digital"),
    // CHECK: military aeronautical UHF (225-400 MHz in NATO countries; here
    // up to the TETRA band, and DAB, narrower, wins up to 240 MHz).
    band!(225.000 * M, 380.000 * M, "Military aeronautical (UHF)", Some(Am), 25.0 * K, 8_000.0, false, "aeronautical/military (AM or FM)"),
    band!(144.000 * M, 146.000 * M, "Amateur radio 2 m", Some(Nfm), 12.5 * K, 12_500.0, true, "amateur radio FM/SSB"),
    band!(144.000 * M, 144.400 * M, "Amateur radio 2 m (SSB/CW)", Some(Usb), 100.0, 2_800.0, false, "amateur radio SSB/CW"),
    band!(144.790 * M, 144.810 * M, "APRS 144.800", Some(Nfm), 12.5 * K, 12_500.0, false, "APRS (data)"),
    // CHECK: marine VHF edges (ship 156.000-157.425, coast 160.600-162.025).
    band!(156.000 * M, 162.025 * M, "Marine VHF", Some(Nfm), 25.0 * K, 12_500.0, true, "marine voice FM"),
    band!(156.790 * M, 156.810 * M, "Marine channel 16 (distress)", Some(Nfm), 25.0 * K, 12_500.0, false, "distress"),
    band!(161.965 * M, 161.985 * M, "AIS 1", None, 25.0 * K, 12_500.0, false, "AIS (data)"),
    band!(162.015 * M, 162.035 * M, "AIS 2", None, 25.0 * K, 12_500.0, false, "AIS (data)"),
    // DAB band III blocks 5A-13F.
    band!(174.000 * M, 240.000 * M, "DAB+ (band III)", None, 16.0 * K, 1_536_000.0, true, "DAB+ digital radio"),
    // --- UHF ------------------------------------------------------------------
    // CHECK: radiosonde band (400.15-406 MHz), sondes mostly 400-406.
    band!(400.150 * M, 406.000 * M, "Radiosonde", Some(Nfm), 10.0 * K, 12_500.0, true, "radiosondes (data)"),
    // TETRA in Italy: 380-400 (emergency/public safety) and 410-430 (civil). CHECK exact sub-bands.
    band!(380.000 * M, 400.000 * M, "TETRA (emergency services)", None, 25.0 * K, 25_000.0, true, "TETRA (digital voice)"),
    band!(410.000 * M, 430.000 * M, "TETRA / civil PMR", None, 25.0 * K, 25_000.0, true, "TETRA or professional radio"),
    // CHECK: UHF private mobile radio segments (PMR446, narrower, wins inside).
    band!(406.000 * M, 410.000 * M, "Professional mobile radio (UHF)", Some(Nfm), 12.5 * K, 12_500.0, false, "professional radio FM/digital"),
    band!(440.000 * M, 470.000 * M, "Professional mobile radio (UHF)", Some(Nfm), 12.5 * K, 12_500.0, false, "professional radio FM/digital"),
    band!(430.000 * M, 440.000 * M, "Amateur radio 70 cm", Some(Nfm), 12.5 * K, 12_500.0, true, "amateur radio FM/digital"),
    band!(433.050 * M, 434.790 * M, "LPD / ISM 433", Some(Nfm), 25.0 * K, 12_500.0, true, "LPD and remote controls/sensors"),
    band!(446.000 * M, 446.200 * M, "PMR446", Some(Nfm), 12.5 * K, 12_500.0, true, "PMR446 (FM and DMR)"),
    // CHECK: UHF TV in Italy after 2022: channels 21-48 (470-694 MHz).
    band!(470.000 * M, 694.000 * M, "Digital terrestrial TV (DVB-T2)", None, 8.0 * M, 8_000_000.0, false, "digital TV"),
    band!(791.000 * M, 821.000 * M, "Mobile telephony 800 (downlink)", None, 100.0 * K, 1_000_000.0, false, "LTE"),
    band!(863.000 * M, 870.000 * M, "SRD 868", Some(Nfm), 25.0 * K, 12_500.0, true, "sensors, LoRa, alarms"),
    band!(925.000 * M, 960.000 * M, "Mobile telephony 900 (downlink)", None, 200.0 * K, 200_000.0, false, "GSM/UMTS/LTE"),
    band!(1089.000 * M, 1091.000 * M, "ADS-B 1090", None, 1.0 * M, 2_000_000.0, true, "aircraft transponders (data)"),
    band!(1240.000 * M, 1300.000 * M, "Amateur radio 23 cm", Some(Nfm), 25.0 * K, 12_500.0, false, "amateur radio"),
    band!(1559.000 * M, 1610.000 * M, "Satellite navigation (GNSS)", None, 1.0 * M, 2_000_000.0, false, "GPS/Galileo (below the noise)"),
    // CHECK: L-band weather satellites (HRPT 1698-1710).
    band!(1690.000 * M, 1710.000 * M, "Weather satellites L band", None, 1.0 * M, 2_000_000.0, false, "weather satellites (data)"),
    band!(1805.000 * M, 1880.000 * M, "Mobile telephony 1800 (downlink)", None, 200.0 * K, 200_000.0, false, "GSM/LTE"),
    band!(1880.000 * M, 1900.000 * M, "DECT", None, 1728.0 * K, 1_728_000.0, false, "DECT cordless phones"),
    band!(2110.000 * M, 2170.000 * M, "Mobile telephony 2100 (downlink)", None, 5.0 * M, 5_000_000.0, false, "UMTS/LTE"),
    band!(2400.000 * M, 2483.500 * M, "ISM 2.4 GHz", None, 1.0 * M, 2_000_000.0, true, "Wi-Fi, Bluetooth"),
    band!(2620.000 * M, 2690.000 * M, "Mobile telephony 2600 (downlink)", None, 5.0 * M, 5_000_000.0, false, "LTE"),
    // CHECK: 5G n78 in Italy 3600-3800 MHz.
    band!(3600.000 * M, 3800.000 * M, "Mobile telephony 5G (3.6 GHz)", None, 10.0 * M, 20_000_000.0, false, "5G"),
    band!(5150.000 * M, 5850.000 * M, "Wi-Fi 5 GHz", None, 10.0 * M, 20_000_000.0, false, "Wi-Fi"),
];

/// Narrowest band containing `hz`.
pub fn lookup(hz: f64) -> Option<&'static Band> {
    BANDS
        .iter()
        .filter(|b| hz >= b.lo_hz && hz < b.hi_hz)
        .min_by(|a, b| (a.hi_hz - a.lo_hz).total_cmp(&(b.hi_hz - b.lo_hz)))
}

/// Mode hint for the classifier. Outside the table: below 10 MHz LSB, HF
/// above USB (the usual amateur convention), elsewhere NFM.
pub fn mode_hint(hz: f64) -> Option<Mode> {
    match lookup(hz) {
        Some(b) => b.mode,
        None if hz < 10.0 * M => Some(Lsb),
        None if hz < 30.0 * M => Some(Usb),
        None => Some(Nfm),
    }
}

/// Service name for the VFO label, if known.
pub fn service_name(hz: f64) -> Option<&'static str> {
    lookup(hz).map(|b| b.name)
}

/// Wide digital allocation at `hz` (no analogue mode, channels of 1 MHz or
/// more: TV, DAB, telephony...): the short type shown for what is seen
/// there, e.g. "digital TV". `None` elsewhere.
pub fn wide_digital(hz: f64) -> Option<&'static str> {
    let b = lookup(hz)?;
    if b.mode.is_some() || b.bw_hz < 1_000_000.0 {
        return None;
    }
    let n = b.name;
    Some(if n.contains("TV") {
        "digital TV"
    } else if n.starts_with("DAB") {
        "DAB radio"
    } else if n.starts_with("Mobile telephony") || n.starts_with("DECT") {
        "telephony"
    } else {
        "digital"
    })
}

/// Widest emission plausible at `hz` (for the scanner's grouping and its
/// noise-structure test). Broadcast FM: a whole station with its sidebands;
/// elsewhere the band's channel width, at least one 25 kHz channel (airband
/// data, TETRA, PMR). `None` outside the table: nothing is then called noise
/// structure.
pub fn max_emission_hz(hz: f64) -> Option<f64> {
    let b = lookup(hz)?;
    Some(match b.mode {
        Some(Mode::Wfm) => 250_000.0,
        _ => (b.bw_hz as f64).max(25_000.0),
    })
}

/// Points sampled across `lo..hi` (every 100 kHz, the stop frequency itself
/// excluded: bands are half-open, 380-400 MHz ends where the next begins).
fn samples(lo: f64, hi: f64) -> impl Iterator<Item = f64> {
    let last = (hi - 1.0).max(lo);
    (0..).map(move |k| lo + k as f64 * 100_000.0).take_while(move |&f| f < last).chain(std::iter::once(last))
}

/// Widest emission plausible anywhere in `lo..hi` (the scanner takes one
/// value per scan): the maximum over the bands met, or `None` if some part
/// is outside the table.
pub fn max_emission_in(lo: f64, hi: f64) -> Option<f64> {
    let mut w: f64 = 0.0;
    for f in samples(lo, hi) {
        w = w.max(max_emission_hz(f)?);
    }
    Some(w)
}

/// Channel raster shared by every band met in `lo..hi` (the scanner splits
/// unresolvable blocks of channels on it), or `None` if they differ, some
/// part is outside the table, or the raster is finer than 5 kHz (SSB/CW
/// segments: no meaningful channels).
pub fn raster_in(lo: f64, hi: f64) -> Option<f64> {
    let mut r: Option<f64> = None;
    for f in samples(lo, hi) {
        let s = lookup(f)?.step_hz;
        match r {
            Some(x) if (x - s).abs() > 1.0 => return None,
            _ => r = Some(s),
        }
    }
    r.filter(|&s| s >= 5_000.0)
}

use etere_dsp::SignalKind as K_;

/// Plausible kinds outside the table above 30 MHz.
const OUTSIDE_VHF: &[K_] = &[K_::Nfm, K_::Wfm, K_::Digital, K_::Tetra, K_::Carrier];

/// Signal kinds plausible at `hz`, for the classifier (empty = all).
pub fn plausible_kinds(hz: f64) -> &'static [K_] {
    let Some(b) = lookup(hz) else {
        // Outside the table: above 30 MHz analogue voice is FM almost
        // everywhere, so AM and SSB need the classifier's strong evidence
        // (an implausible verdict below 0.9 becomes "unknown" and the NFM
        // hint decides). Below 30 MHz everything stays possible.
        return if hz >= 30.0 * M { OUTSIDE_VHF } else { &[] };
    };
    let ham = b.name.starts_with("Amateur radio");
    match b.mode {
        Some(Mode::Am) if b.content.contains("military") => &[K_::Am, K_::Nfm, K_::Digital, K_::Carrier],
        Some(Mode::Wfm) if b.name == "Broadcast FM" => &[K_::Wfm, K_::Carrier],
        Some(Mode::Wfm) => &[K_::Wfm, K_::Nfm, K_::Digital, K_::Carrier],
        Some(Mode::Am) if b.content.starts_with("AM radio") => &[K_::Am, K_::Carrier],
        Some(Mode::Am) if b.name.starts_with("CB") => &[K_::Am, K_::Nfm, K_::Usb, K_::Lsb, K_::Carrier],
        Some(Mode::Am) => &[K_::Am, K_::Digital, K_::Carrier],
        Some(Mode::Nfm) if ham => &[K_::Nfm, K_::Am, K_::Usb, K_::Lsb, K_::Digital, K_::Carrier],
        Some(Mode::Nfm) => &[K_::Nfm, K_::Digital, K_::Carrier],
        None if b.name.starts_with("TETRA") => &[K_::Tetra, K_::Digital, K_::Nfm, K_::Carrier],
        _ => &[],
    }
}

/// Channel width for the classifier's activity window at `hz`.
pub fn channel_width_hz(hz: f64) -> f64 {
    match lookup(hz) {
        Some(b) => (b.bw_hz as f64).clamp(3_000.0, 25_000.0),
        None => 24_000.0,
    }
}

/// Scan presets, in frequency order.
pub fn presets() -> impl Iterator<Item = &'static Band> {
    let mut v: Vec<&'static Band> = BANDS.iter().filter(|b| b.preset).collect();
    v.sort_by(|a, b| a.lo_hz.total_cmp(&b.lo_hz));
    v.into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_presets_get_width_and_raster() {
        // The stop frequency is the end of the band, not part of the next.
        assert_eq!(max_emission_in(380e6, 400e6), Some(25_000.0));
        assert_eq!(raster_in(380e6, 400e6), Some(25_000.0));
        assert_eq!(max_emission_in(118e6, 137e6), Some(25_000.0));
        assert!((raster_in(118e6, 137e6).unwrap() - 25_000.0 / 3.0).abs() < 1e-6);
        // Mixed rasters, or a gap in the table: none.
        assert_eq!(raster_in(400e6, 440e6), None);
        assert_eq!(raster_in(140e6, 175e6), None);
    }

    #[test]
    fn lookups_and_edges() {
        assert_eq!(lookup(100.0 * M).unwrap().mode, Some(Wfm));
        assert_eq!(lookup(87.5 * M).unwrap().name, "Broadcast FM");
        assert_eq!(lookup(108.0 * M).unwrap().name, "Aeronautical radionavigation (VOR/ILS)");
        assert_eq!(lookup(87.499 * M).unwrap().name, "Fixed and mobile services (low VHF)");
        let air = lookup(127.5 * M).unwrap();
        assert_eq!(air.mode, Some(Am));
        assert!((air.step_hz - 25_000.0 / 3.0).abs() < 1e-9);
        assert_eq!(lookup(121.5 * M).unwrap().name, "Aeronautical emergency 121.5");
        assert_eq!(lookup(137.0 * M).unwrap().name, "Weather/LEO satellites");
        // Narrowest wins: PMR446 inside nothing else, LPD inside 70 cm.
        assert_eq!(lookup(446.00625 * M).unwrap().name, "PMR446");
        assert_eq!(lookup(433.5 * M).unwrap().name, "LPD / ISM 433");
        assert_eq!(lookup(432.0 * M).unwrap().name, "Amateur radio 70 cm");
        assert_eq!(lookup(144.8 * M).unwrap().name, "APRS 144.800");
        assert_eq!(lookup(144.2 * M).unwrap().mode, Some(Usb));
        assert_eq!(lookup(145.5 * M).unwrap().mode, Some(Nfm));
        assert_eq!(lookup(156.8 * M).unwrap().name, "Marine channel 16 (distress)");
        assert_eq!(lookup(390.0 * M).unwrap().mode, None);
        assert_eq!(lookup(1090.0 * M).unwrap().name, "ADS-B 1090");
        assert_eq!(lookup(27.205 * M).unwrap().name, "CB 27 MHz");
    }

    /// The gaps the user hit (54 and 76.4 MHz) and the other new fillers:
    /// NFM by hint, and AM / SSB not plausible where voice is FM.
    #[test]
    fn gap_fillers_and_plausible_kinds() {
        use etere_dsp::SignalKind as S;
        let not_ssb_am = |f: f64| {
            let k = plausible_kinds(f);
            !k.is_empty() && !k.contains(&S::Usb) && !k.contains(&S::Lsb) && !k.contains(&S::Am) && k.contains(&S::Nfm)
        };
        for f in [54.0, 76.4, 150.0, 165.0, 408.0, 450.0] {
            let b = lookup(f * M).unwrap_or_else(|| panic!("{f} MHz in the table"));
            assert_eq!(b.mode, Some(Nfm), "{f}");
            assert!(!b.preset, "{f}: no presets for fillers");
            assert!(not_ssb_am(f * M), "{f}: {:?}", plausible_kinds(f * M));
        }
        assert!(plausible_kinds(450.0 * M).contains(&S::Digital));
        // Military / aeronautical: AM hint, NFM plausible, no SSB.
        for f in [140.0, 300.0] {
            assert_eq!(mode_hint(f * M), Some(Am), "{f}");
            let k = plausible_kinds(f * M);
            assert!(k.contains(&S::Am) && k.contains(&S::Nfm) && !k.contains(&S::Usb), "{f}: {k:?}");
        }
        // Narrower entries still win inside the fillers.
        assert_eq!(lookup(446.1 * M).unwrap().name, "PMR446");
        assert_eq!(lookup(51.0 * M).unwrap().name, "Amateur radio 6 m");
        assert_eq!(lookup(230.0 * M).unwrap().name, "DAB+ (band III)");
        assert_eq!(lookup(162.03 * M).unwrap().name, "AIS 2");
        // Still outside the table above 30 MHz: FM-like kinds only.
        assert!(lookup(40.0 * M).is_none());
        assert!(not_ssb_am(40.0 * M));
        assert!(plausible_kinds(40.0 * M).contains(&S::Wfm));
        // Below 30 MHz outside the table: everything.
        assert!(plausible_kinds(8.5 * M).is_empty());
    }

    #[test]
    fn hints_follow_the_hf_convention() {
        assert_eq!(mode_hint(7.1 * M), Some(Lsb));
        assert_eq!(mode_hint(14.2 * M), Some(Usb));
        assert_eq!(mode_hint(8.5 * M), Some(Lsb), "unlisted HF below 10 MHz");
        assert_eq!(mode_hint(20.0 * M), Some(Usb), "unlisted HF above 10 MHz");
        assert_eq!(mode_hint(40.0 * M), Some(Nfm), "unlisted VHF");
        assert_eq!(mode_hint(300.0 * M), Some(Am), "military aeronautical UHF");
        assert_eq!(mode_hint(395.0 * M), None, "TETRA: nothing to listen to");
        assert_eq!(mode_hint(1000.0 * K), Some(Am));
    }

    #[test]
    fn table_is_sane() {
        for b in BANDS {
            assert!(b.lo_hz < b.hi_hz, "{}", b.name);
            assert!(b.step_hz > 0.0 && b.bw_hz > 0.0, "{}", b.name);
            assert!(b.hi_hz <= 6.0e9, "{}", b.name);
        }
        assert!(presets().count() >= 10);
        assert!(presets().any(|b| b.name == "Airband"));
    }
}
