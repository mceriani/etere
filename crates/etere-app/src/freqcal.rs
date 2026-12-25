//! The board's frequency error, measured from a scan.
//!
//! Channelized services sit on their band plan's raster (12.5 / 25 kHz...),
//! so the residuals of the confirmed scan rows from the nearest raster
//! point, in ppm of their frequency, pile up at minus the board's error.
//! [`estimate`] finds that pile (the densest window of `WINDOW_PPM`) and
//! gives the correction still missing, in the convention of
//! `crate::freqcorr` (positive: the board reads low). It is never saved by
//! the program: the scan tab offers it, the user applies it.
//!
//! Once the receiver is calibrated (a valid estimate and at most
//! `CALIBRATED_MAX_PPM` still missing), [`channel`] puts a confirmed row
//! that is close to a raster point on its channel. Broadcast FM rows go on
//! the 50 kHz grid without calibration (the tolerance is far larger than
//! the board's error).

use etere_dsp::ident::Ident;
use etere_dsp::LogEntry;

use crate::autologic::band_raster;
use crate::scanfmt::{self, Group};

/// Widest row used for the estimate (a channel, not a fragment of a wide
/// transmission).
pub const MAX_ROW_WIDTH_HZ: f64 = 25_000.0;
/// Half the raster must be at least this many ppm of the frequency, or an
/// error near half the raster could not be told from its opposite.
pub const AMBIGUITY_PPM: f64 = 12.0;
/// Width of the window of agreeing residuals.
pub const WINDOW_PPM: f64 = 3.0;
/// A valid estimate needs at least this many rows in the window...
pub const MIN_AGREEING: usize = 8;
/// ... and at least this fraction of the useful rows.
pub const MIN_AGREEING_FRACTION: f64 = 0.6;
/// The scan tab offers the correction from this size up.
pub const OFFER_MIN_PPM: f64 = 1.0;
/// Calibrated: a valid estimate with at most this much still missing.
pub const CALIBRATED_MAX_PPM: f64 = 1.0;
/// Broadcast FM grid and how far a "radio FM" row may be from it.
pub const FM_RASTER_HZ: f64 = 50_000.0;
pub const FM_TOLERANCE_HZ: f64 = 10_000.0;

/// A confirmed scan row as the estimate sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub hz: f64,
    pub width_hz: f64,
    pub radio_fm: bool,
    /// Identified as TETRA: on the band's raster or half a step off it
    /// (see [`TETRA_RASTER_HZ`]).
    pub tetra: bool,
}

/// TETRA carriers sit on the 25 kHz raster or 12.5 kHz off it (ETSI EN
/// 300 392-2 allows carrier offsets; network 222-55's SYSINFO declares
/// 12500 Hz: carriers 394.7875 and 394.8375 MHz). Their raster is this.
pub const TETRA_RASTER_HZ: f64 = 12_500.0;

/// The raster of a row: the band's, or [`TETRA_RASTER_HZ`] for a TETRA
/// row when finer.
pub fn row_raster(r: &Row) -> Option<f64> {
    let step = band_raster(r.hz)?;
    Some(if r.tetra { step.min(TETRA_RASTER_HZ) } else { step })
}

/// A valid estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    /// Correction still missing, ppm (positive: the board reads low).
    pub missing_ppm: f64,
    /// Rows in the densest window.
    pub agreeing: usize,
    /// Rows usable for the estimate.
    pub useful: usize,
    /// Median frequency of the agreeing rows (for the offer's text).
    pub ref_hz: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Measure {
    Valid(Estimate),
    NotMeasurable { useful: usize },
}

impl Measure {
    pub fn valid(&self) -> Option<Estimate> {
        match self {
            Measure::Valid(e) => Some(*e),
            Measure::NotMeasurable { .. } => None,
        }
    }
}

/// The raster point nearest to `hz`.
pub fn nearest(hz: f64, step: f64) -> f64 {
    (hz / step).round() * step
}

/// The raster a row can be measured against, if it is useful.
pub fn useful_raster(r: &Row) -> Option<f64> {
    if r.width_hz > MAX_ROW_WIDTH_HZ {
        return None;
    }
    let step = row_raster(r)?;
    (step / 2.0 >= AMBIGUITY_PPM * 1e-6 * r.hz).then_some(step)
}

/// The board's error from the confirmed rows (see the module documentation).
pub fn estimate(rows: &[Row]) -> Measure {
    // Each useful row's residual, ppm, and its copies one raster period
    // either side that fall within a window of the wrap: the residual is
    // circular, and a window may straddle the wrap (copies further out are
    // not candidates: the period differs a little between rows, so shifted
    // clusters would not keep their shape). The period is at least
    // 2 * AMBIGUITY_PPM > WINDOW_PPM, so a window holds each row once.
    let mut cand: Vec<(f64, usize)> = Vec::new();
    let mut hz: Vec<f64> = Vec::new();
    for r in rows {
        let Some(step) = useful_raster(r) else { continue };
        let period = step / r.hz * 1e6;
        let x = (r.hz - nearest(r.hz, step)) / r.hz * 1e6;
        for k in -1..=1 {
            let v = x + k as f64 * period;
            if v.abs() <= period / 2.0 + WINDOW_PPM {
                cand.push((v, hz.len()));
            }
        }
        hz.push(r.hz);
    }
    let useful = hz.len();
    cand.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Densest window; on a tie the smaller error (the wrap's copies of a
    // cluster are a whole period further from zero).
    let mut best: Option<(usize, usize, f64)> = None; // (start, count, mean)
    let mut j = 0;
    for i in 0..cand.len() {
        j = j.max(i);
        while j < cand.len() && cand[j].0 <= cand[i].0 + WINDOW_PPM {
            j += 1;
        }
        let n = j - i;
        let mean = cand[i..j].iter().map(|c| c.0).sum::<f64>() / n as f64;
        let better = match best {
            None => true,
            Some((_, bn, bm)) => n > bn || (n == bn && mean.abs() < bm.abs()),
        };
        if better {
            best = Some((i, n, mean));
        }
    }
    let Some((start, n, _)) = best else { return Measure::NotMeasurable { useful } };
    if n < MIN_AGREEING || (n as f64) < MIN_AGREEING_FRACTION * useful as f64 {
        return Measure::NotMeasurable { useful };
    }
    let mut f: Vec<f64> = cand[start..start + n].iter().map(|c| hz[c.1]).collect();
    f.sort_by(f64::total_cmp);
    // The window's median, not its mean: the rows at the window's edge
    // (weak or oddly placed signals) must not pull the estimate. `cand` is
    // sorted by residual.
    let w = &cand[start..start + n];
    let median = if n % 2 == 1 { w[n / 2].0 } else { (w[n / 2 - 1].0 + w[n / 2].0) / 2.0 };
    Measure::Valid(Estimate { missing_ppm: -median, agreeing: n, useful, ref_hz: f[f.len() / 2] })
}

/// How far a calibrated row may be from its channel.
pub fn channel_tolerance_hz(hz: f64, step: f64) -> f64 {
    (0.15 * step).min(600f64.max(1.5e-6 * hz))
}

/// The channel a confirmed row is on, if any: `hz` in the current frame;
/// `calibrated` as [`calibrated`] says.
pub fn channel(r: &Row, calibrated: bool) -> Option<f64> {
    if r.radio_fm {
        let n = nearest(r.hz, FM_RASTER_HZ);
        return ((r.hz - n).abs() <= FM_TOLERANCE_HZ).then_some(n);
    }
    if !calibrated {
        return None;
    }
    let step = row_raster(r)?;
    let n = nearest(r.hz, step);
    ((r.hz - n).abs() <= channel_tolerance_hz(r.hz, step)).then_some(n)
}

/// Calibrated: the board's absolute error is known (`error_ppm`, the
/// correction in force plus the missing one) and the correction in force
/// (`current_ppm`) is within `CALIBRATED_MAX_PPM` of it.
pub fn calibrated(error_ppm: Option<f64>, current_ppm: f64) -> bool {
    error_ppm.is_some_and(|e| (e - current_ppm).abs() <= CALIBRATED_MAX_PPM)
}

/// A frequency measured with correction `from_ppm`, as it reads with
/// `to_ppm`.
pub fn convert(hz: f64, from_ppm: f64, to_ppm: f64) -> f64 {
    hz * (1.0 + to_ppm * 1e-6) / (1.0 + from_ppm * 1e-6)
}

/// What to ask the source for, with correction `now_ppm` in use, so that
/// the hardware centre is `hz` in the frame of `scan_ppm` (the correction
/// in use when the scan started): the scan's tunings and rows all stay in
/// that frame when the user changes the correction during the scan.
pub fn scan_frame_request(hz: f64, scan_ppm: f64, now_ppm: f64) -> f64 {
    convert(hz, scan_ppm, now_ppm)
}

/// The correction to set: `current + missing`, in steps of 0.1 ppm, clamped
/// (as the manual control does).
pub fn applied_value(current_ppm: f64, missing_ppm: f64) -> f32 {
    crate::freqcorr::clamp((((current_ppm + missing_ppm) * 10.0).round() / 10.0) as f32)
}

/// The row of a scan entry at frequency `hz` (current frame), if the entry
/// is a confirmed row.
pub fn row_of(e: &LogEntry, hz: f64) -> Option<Row> {
    (scanfmt::group(e) == Group::Confirmed).then(|| Row {
        hz,
        width_hz: e.width_hz,
        radio_fm: e.tally.settled().is_some_and(|s| s.ident == Ident::BroadcastFm),
        tetra: e.tally.settled().is_some_and(|s| s.ident == Ident::Tetra),
    })
}

fn num(v: f64, d: usize) -> String {
    format!("{v:.d$}")
}

/// Signed ppm with one decimal ("+6.8").
pub fn ppm_text(p: f64) -> String {
    let s = num(p, 1);
    if s == "-0.0" {
        "+0.0".into()
    } else if s.starts_with('-') {
        s
    } else {
        format!("+{s}")
    }
}

/// The scan tab's offer: "The board reads 3.1 kHz low at 460 MHz
/// (correction +6.8 ppm, 23 signals agreeing)"; `missing_ppm` in the
/// current frame, `new_ppm` the value the button sets.
pub fn offer_text(e: &Estimate, missing_ppm: f64, new_ppm: f32) -> String {
    let khz = missing_ppm.abs() * e.ref_hz * 1e-9;
    format!(
        "The board reads {} kHz {} at {} MHz (correction {} ppm, {} signals agreeing)",
        num(khz, 1),
        if missing_ppm > 0.0 { "low" } else { "high" },
        num(e.ref_hz / 1e6, 0),
        ppm_text(new_ppm as f64),
        e.agreeing
    )
}

/// The `--scan-test` line.
pub fn report_line(m: &Measure) -> String {
    match m {
        Measure::Valid(e) => format!(
            "board frequency error: missing correction {} ppm ({} rows agreeing out of {})",
            ppm_text(e.missing_ppm),
            e.agreeing,
            e.useful
        ),
        Measure::NotMeasurable { useful } => format!("board frequency error: not measurable ({useful} useful rows)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Confirmed rows of `rif_uhf_1.csv`: (MHz, kHz wide, radio FM).
    const RIF_UHF_1: &[(f64, f64, bool)] = &[
        (460.772095, 22.6, false), (460.822144, 22.6, false), (462.021790, 19.5, false), (462.146912, 23.2, false),
        (462.196960, 23.2, false), (462.321777, 21.4, false), (462.522278, 23.2, false), (462.747192, 21.4, false),
        (462.896729, 22.6, false), (462.922058, 22.0, false), (463.046875, 21.4, false), (463.171997, 22.6, false),
        (463.222046, 22.6, false), (465.309143, 8.5, false), (465.570679, 3.1, false), (465.884399, 7.9, false),
        (466.259155, 7.9, false), (466.396790, 2.4, false), (466.984558, 8.5, false), (467.259216, 8.5, false),
        (467.534485, 8.5, false), (467.784119, 8.5, false), (467.945862, 6.1, false), (468.559570, 6.7, false),
        (468.584290, 7.3, false),
    ];
    /// Confirmed rows of `rif_uhf_2.csv`: (MHz, kHz wide, radio FM).
    const RIF_UHF_2: &[(f64, f64, bool)] = &[
        (455.577698, 19.5, false), (460.771179, 22.0, false), (460.821533, 22.6, false), (462.020874, 18.9, false),
        (462.146912, 23.2, false), (462.196350, 22.0, false), (462.320557, 22.6, false), (462.522278, 23.2, false),
        (462.746277, 19.5, false), (462.896729, 22.6, false), (462.922058, 22.0, false), (463.171692, 22.0, false),
        (463.221741, 22.0, false), (465.196838, 7.3, false), (465.309143, 7.3, false), (465.511475, 4.3, false),
        (465.570679, 3.1, false), (465.633850, 8.5, false), (465.733948, 8.5, false), (465.884094, 8.5, false),
        (467.109070, 3.7, false), (467.534485, 8.5, false), (467.784424, 9.2, false), (468.559265, 7.3, false),
    ];
    /// Confirmed rows of `rif_uhf_3.csv`: (MHz, kHz wide, radio FM).
    const RIF_UHF_3: &[(f64, f64, bool)] = &[
        (460.534058, 6.7, false), (460.772095, 22.6, false), (460.821838, 23.2, false), (462.021484, 18.9, false),
        (462.146912, 23.2, false), (462.320557, 22.6, false), (462.522583, 22.6, false), (462.747192, 21.4, false),
        (462.846680, 20.1, false), (462.896729, 22.6, false), (462.922058, 22.0, false), (463.171997, 22.6, false),
        (463.221741, 23.2, false), (465.309448, 7.9, false), (465.570679, 6.7, false), (465.884094, 8.5, false),
        (466.250610, 1.8, false), (466.259460, 7.3, false), (466.596069, 3.1, false), (466.984253, 9.2, false),
        (467.109375, 3.1, false), (467.258911, 7.9, false), (467.784424, 7.9, false), (468.559570, 6.7, false),
        (468.583984, 6.7, false), (469.786682, 3.7, false),
    ];
    /// Confirmed rows of `rif_fm.csv`: (MHz, kHz wide, radio FM).
    const RIF_FM: &[(f64, f64, bool)] = &[
        (88.299255, 45.2, true), (88.722229, 74.5, true), (92.001648, 141.6, true), (92.594299, 170.9, true),
        (92.792664, 106.2, true), (93.103638, 108.0, true), (93.989868, 121.5, true), (94.197388, 116.6, true),
        (94.800110, 147.7, true), (95.495911, 36.6, true), (95.698853, 125.1, true), (96.494446, 117.2, true),
        (97.098999, 170.3, true), (97.797546, 145.3, true), (98.900452, 157.5, true), (101.898804, 153.2, true),
        (102.500305, 142.8, true), (102.798462, 143.4, true), (102.999573, 15.9, true), (103.400574, 170.9, true),
        (103.703918, 137.9, true), (104.495544, 128.2, true), (104.798584, 153.2, true), (105.097961, 117.2, true),
        (105.695801, 60.4, true), (105.899658, 139.8, true), (106.699829, 144.7, true), (106.999817, 119.6, true),
        (107.295837, 134.3, true), (107.594604, 166.6, true),
    ];

    fn rows(t: &[(f64, f64, bool)]) -> Vec<Row> {
        t.iter().map(|&(mhz, khz, fm)| Row { hz: mhz * 1e6, width_hz: khz * 1e3, radio_fm: fm, tetra: false }).collect()
    }

    #[test]
    fn real_uhf_scans_measure_the_board() {
        for (name, t) in [("rif_uhf_1", RIF_UHF_1), ("rif_uhf_2", RIF_UHF_2), ("rif_uhf_3", RIF_UHF_3)] {
            let m = estimate(&rows(t));
            eprintln!("{name}: {m:?} -> {}", report_line(&m));
            let e = m.valid().unwrap_or_else(|| panic!("{name}: not measurable"));
            assert!((6.3..=7.5).contains(&e.missing_ppm), "{name}: {e:?}");
        }
    }

    #[test]
    fn fm_scan_is_not_measurable() {
        let m = estimate(&rows(RIF_FM));
        eprintln!("rif_fm: {m:?}");
        assert!(m.valid().is_none(), "{m:?}");
    }

    /// Rows on 12.5 kHz channels around 460 MHz, received by a board
    /// `err` ppm fast (measured = true / (1 + err)), with a small spread.
    fn synthetic(err: f64, n: usize) -> Vec<Row> {
        (0..n)
            .map(|k| {
                let ch = 460_000_000.0 + 112_500.0 * k as f64;
                let spread = [-150.0, 80.0, 0.0, 120.0, -60.0][k % 5];
                Row { hz: ch / (1.0 + err * 1e-6) + spread, width_hz: 12_000.0, radio_fm: false, tetra: false }
            })
            .collect()
    }

    #[test]
    fn wrap_near_half_raster() {
        // 13 ppm at 460 MHz is 5.98 kHz, half the raster is 6.25 kHz: some
        // residuals wrap to the other side.
        let m = estimate(&synthetic(13.0, 12));
        let e = m.valid().expect("valid");
        assert!((e.missing_ppm - 13.0).abs() <= 0.3, "{e:?}");
        let m = estimate(&synthetic(-13.0, 12));
        assert!((m.valid().expect("valid").missing_ppm + 13.0).abs() <= 0.3, "{m:?}");
        let m = estimate(&synthetic(7.0, 10));
        assert!((m.valid().expect("valid").missing_ppm - 7.0).abs() <= 0.3, "{m:?}");
    }

    #[test]
    fn too_few_rows_are_not_measurable() {
        assert_eq!(estimate(&synthetic(7.0, 7)), Measure::NotMeasurable { useful: 7 });
        assert_eq!(estimate(&[]), Measure::NotMeasurable { useful: 0 });
        // 8 agreeing out of 16 useful: under 60 %.
        let mut r = synthetic(7.0, 8);
        let off = [0.0, 1.5, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0];
        r.extend((0..8).map(|k| Row { hz: (461_000_000.0 + 112_500.0 * k as f64) * (1.0 + off[k] * 1e-6), width_hz: 12_000.0, radio_fm: false, tetra: false }));
        assert!(matches!(estimate(&r), Measure::NotMeasurable { useful: 16 }), "{:?}", estimate(&r));
        // Wide rows and coarse rasters are not useful.
        let wide = Row { hz: 460_000_000.0, width_hz: 30_000.0, radio_fm: false, tetra: false };
        let fm = Row { hz: 100_000_000.0, width_hz: 12_000.0, radio_fm: true, tetra: false };
        assert!(useful_raster(&wide).is_none() && useful_raster(&fm).is_none());
    }

    #[test]
    fn uhf_rows_land_on_channels_when_calibrated() {
        let r = rows(RIF_UHF_2);
        let e = estimate(&r).valid().unwrap();
        // Applied as the button does, then converted to the new frame.
        let new = applied_value(0.0, e.missing_ppm) as f64;
        let conv: Vec<Row> = r.iter().map(|x| Row { hz: convert(x.hz, 0.0, new), ..*x }).collect();
        let again = estimate(&conv).valid().unwrap();
        assert!(again.missing_ppm.abs() <= CALIBRATED_MAX_PPM, "{again:?}");
        let cal = calibrated(Some(new + again.missing_ppm), new);
        assert!(cal);
        let mut on = 0;
        for x in &conv {
            if let Some(ch) = channel(x, cal) {
                on += 1;
                let step = band_raster(x.hz).unwrap();
                assert!((ch - x.hz).abs() <= channel_tolerance_hz(x.hz, step), "{x:?} -> {ch}");
                assert_eq!(ch, nearest(ch, step));
            }
        }
        eprintln!("rif_uhf_2: correction {new:+.1} ppm, {on} of {} confirmed rows on a channel", conv.len());
        assert!(on >= 17, "{on}");
        // Not calibrated: nobody moves.
        assert!(conv.iter().all(|x| channel(x, false).is_none()));
        assert!(r.iter().filter(|x| channel(x, true).is_some()).count() < on, "uncorrected rows mostly miss");
    }

    #[test]
    fn fm_rows_on_the_50_khz_grid() {
        let r = rows(RIF_FM);
        let fm: Vec<&Row> = r.iter().filter(|x| x.radio_fm).collect();
        let mut on = 0;
        for x in &fm {
            if let Some(ch) = channel(x, false) {
                on += 1;
                assert!((ch - x.hz).abs() <= FM_TOLERANCE_HZ && ch == nearest(ch, FM_RASTER_HZ), "{x:?}");
            }
        }
        eprintln!("rif_fm: {on} of {} radio FM rows on a 50 kHz multiple", fm.len());
        assert!(on >= 22, "{on}");
        let odd = Row { hz: 88_722_200.0, width_hz: 150_000.0, radio_fm: true, tetra: false };
        assert_eq!(channel(&odd, true), None);
    }

    /// The correction changed by hand during a scan: rows measured before
    /// and after the change read the same (the scan's frame), so the list
    /// converts them all with one value. Model: a board whose oscillator is
    /// `err` ppm fast; with correction `p` in use the source asks the
    /// hardware for `request / (1 + p)` (`freqcorr::hw_hz_for`), which lands
    /// on that times `1 + err`; the scan records a station at true RF `s`
    /// at its tuning's centre plus the station's offset from where the
    /// hardware landed.
    #[test]
    fn correction_changed_mid_scan_keeps_one_frame() {
        let err = 6.8;
        let station = 460_537_500.0;
        let tune = 461_000_000.0;
        let recorded = |request: f64, p: f64| {
            let landed = request / (1.0 + p * 1e-6) * (1.0 + err * 1e-6);
            tune + (station - landed)
        };
        let scan_ppm = 0.0;
        let before = recorded(scan_frame_request(tune, scan_ppm, scan_ppm), scan_ppm);
        // The user sets 6.8 ppm during the scan.
        let now = 6.8;
        let after = recorded(scan_frame_request(tune, scan_ppm, now), now);
        assert!((before - after).abs() < 0.01, "{before} vs {after}");
        // Without the conversion (the old defect) the later row is off by
        // 6.8 ppm of 461 MHz (3.1 kHz) from the earlier ones.
        let old = recorded(tune, now);
        assert!((old - before).abs() > 3_000.0, "{old} vs {before}");
        // Shown with the correction now in use, the station is where it is.
        assert!((convert(after, scan_ppm, now) - station).abs() < 5.0, "{}", convert(after, scan_ppm, now));
    }

    /// TETRA carriers 12.5 kHz off the 25 kHz raster (network 222-55:
    /// 394.7875 and 394.8375 MHz, read 6.4 ppm low by the board): with the
    /// board corrected they land on their own frequency, not on 394.775 or
    /// 394.800 MHz, and they agree with the estimate made from the other
    /// rows instead of disturbing it.
    #[test]
    fn tetra_carriers_off_the_raster() {
        let err = 6.4;
        let tetra = [394_787_500.0, 394_837_500.0];
        let read = |f: f64| f / (1.0 + err * 1e-6);
        let mut rows = synthetic(err, 10);
        let t: Vec<Row> = tetra.iter().map(|&f| Row { hz: read(f), width_hz: 22_000.0, radio_fm: false, tetra: true }).collect();
        rows.extend(&t);
        let v = estimate(&rows).valid().expect("valid with the TETRA rows");
        assert!((v.missing_ppm - err).abs() < 0.5, "{v:?}");
        assert_eq!(v.useful, rows.len(), "the TETRA rows are used");
        assert_eq!(v.agreeing, rows.len(), "and they agree");
        // The same rows as plain 25 kHz rows would sit half a step off:
        // outside the agreeing window.
        let plain: Vec<Row> = t.iter().map(|r| Row { tetra: false, ..*r }).collect();
        let mut rows2 = synthetic(err, 10);
        rows2.extend(&plain);
        assert_eq!(estimate(&rows2).valid().unwrap().agreeing, 10);
        // Corrected: on their own carrier.
        for (r, &f) in t.iter().zip(&tetra) {
            let fixed = Row { hz: convert(r.hz, 0.0, err), ..*r };
            assert_eq!(channel(&fixed, true), Some(f));
            let plain = Row { tetra: false, ..fixed };
            assert_eq!(channel(&plain, true), None, "a non-TETRA row there stays unsnapped");
        }
    }

    #[test]
    fn conversions_and_texts() {
        let f = convert(460_534_000.0, 0.0, 6.8);
        assert!((f - 460_537_131.6).abs() < 1.0, "{f}");
        assert!((convert(f, 6.8, 0.0) - 460_534_000.0).abs() < 1e-3);
        assert_eq!(applied_value(0.0, 6.84), 6.8);
        assert_eq!(applied_value(2.0, 250.0), 100.0);
        assert!(!calibrated(None, 0.0));
        assert!(calibrated(Some(6.8), 6.5) && !calibrated(Some(6.8), 0.0));
        let e = Estimate { missing_ppm: 6.8, agreeing: 23, useful: 28, ref_hz: 460_400_000.0 };
        assert_eq!(offer_text(&e, 6.8, 6.8), "The board reads 3.1 kHz low at 460 MHz (correction +6.8 ppm, 23 signals agreeing)");
        assert_eq!(
            report_line(&Measure::Valid(e)),
            "board frequency error: missing correction +6.8 ppm (23 rows agreeing out of 28)"
        );
        assert_eq!(report_line(&Measure::NotMeasurable { useful: 3 }), "board frequency error: not measurable (3 useful rows)");
        assert_eq!(ppm_text(-0.04), "+0.0");
    }
}
