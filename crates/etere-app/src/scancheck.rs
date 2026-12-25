//! Pure helpers of the scan loop: the re-observation test for internal
//! receiver lines and the plan for it.
//!
//! A persistent narrow line proposed by `SignalLog::internal_check_candidates`
//! is looked at again with a different sample rate and a different hardware
//! centre. A real transmitter stays at the same absolute frequency; the
//! receiver's own lines (sample-rate related, or tied to the LO) move by tens
//! of kHz or vanish (board: the 121.169 / 124.770 ... MHz family at 8 MS/s
//! sits ~30 kHz away at 20 MS/s).

/// Sample rates offered for re-observations. 8 MS/s is left out on purpose:
/// on the board its own internal family (121.169, 124.770 ... MHz) sits at
/// the very frequencies a 20 MS/s scan finds, and a check at 8 MS/s once
/// "verified" 121.169 MHz as real.
pub const REOBSERVATION_RATES: [u32; 3] = [10_000_000, 12_500_000, 15_000_000];

/// Sample rate for re-observing a line at `freq`: of the offered rates other
/// than the scan's, the one whose multiples of rate/2 lie farthest from it
/// (`etere_dsp::scan::pick_reobservation_rate`).
pub fn reobservation_rate(freq: f64, scan_rate: u32) -> u32 {
    let mut c = [0.0f64; REOBSERVATION_RATES.len()];
    let mut n = 0;
    for r in REOBSERVATION_RATES {
        if r != scan_rate {
            c[n] = r as f64;
            n += 1;
        }
    }
    etere_dsp::scan::pick_reobservation_rate(freq, &c[..n]).map_or(REOBSERVATION_RATES[0], |r| r as u32)
}

/// Hardware centre for the re-observation of `f` with the automatic filter:
/// off the line by 1.3 MHz (well inside the band, far from DC, different
/// from every scan centre by construction of the different rate's usable
/// span).
pub fn check_centre(f: f64) -> f64 {
    (f - 1_300_000.0).round()
}

/// Narrowest baseband filter of the board: with it a row is re-observed
/// [`NARROW_OFFSET_HZ`] from the centre, so nothing far away can fold onto
/// it at any rate (a strong signal folded at the other rate once "verified"
/// an alias as real: 107.0 MHz onto 119.5 MHz at 12.5 MS/s). Not yet
/// Board (FM station 107.9 MHz, LNA 16): with this filter the station 0.5 MHz
/// from the centre reads the same as with the automatic filter (+29.8 vs
/// +29.3 dB); 2.0 MHz away it drops from +25.6 to +7.8 dB, 6.0 MHz away from
/// +23.2 dB to the floor.
pub const NARROW_FILTER_HZ: u32 = 1_750_000;
/// With that filter the noise reference is taken within this distance of
/// the centre: beyond it the noise itself drops (board), which would inflate
/// the reading.
pub const NARROW_FLOOR_HALF_HZ: f64 = 600_000.0;
/// Offset of the row from the re-observation centre with that filter.
pub const NARROW_OFFSET_HZ: f64 = 500_000.0;
/// Rows wider than this are re-observed with the automatic filter.
pub const NARROW_MAX_WIDTH_HZ: f64 = 500_000.0;

/// How a row is re-observed: sample rate, hardware centre, baseband filter
/// (`0` = automatic). The one place that decides the other tuning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reobservation {
    pub rate: u32,
    pub centre: f64,
    pub filter_hz: u32,
}

pub fn reobservation(f: f64, width_hz: f64, scan_rate: u32) -> Reobservation {
    let rate = reobservation_rate(f, scan_rate);
    if width_hz <= NARROW_MAX_WIDTH_HZ {
        Reobservation { rate, centre: (f - NARROW_OFFSET_HZ).round(), filter_hz: NARROW_FILTER_HZ }
    } else {
        Reobservation { rate, centre: check_centre(f), filter_hz: 0 }
    }
}

/// Half-width around the centre where a look takes its noise reference:
/// [`NARROW_FLOOR_HALF_HZ`] with the narrow filter, otherwise half the
/// effective filter (`0` = automatic for `rate`).
pub fn floor_half_hz(filter_hz: u32, rate: u32) -> f64 {
    if filter_hz == NARROW_FILTER_HZ {
        return NARROW_FLOOR_HALF_HZ;
    }
    let w = if filter_hz == 0 {
        etere_hackrf::protocol::baseband_filter_for_sample_rate(rate)
    } else {
        etere_hackrf::protocol::baseband_filter_for(filter_hz)
    };
    w as f64 / 2.0
}

/// Noise reference of a look: median of the bins inside the filter's
/// passband (`half_pass_hz` either side of the centre), outside the DC bins
/// and outside the row's window (`lo_off..hi_off`, offsets from the centre).
/// Outside the passband the board shows the filter's skirt, not the floor.
pub fn passband_floor(db: &[f32], rate: f64, half_pass_hz: f64, lo_off: f64, hi_off: f64) -> f32 {
    let n = db.len();
    if n == 0 {
        return f32::NAN;
    }
    let bin = rate / n as f64;
    let half = half_pass_hz.min(rate / 2.0);
    let mut v: Vec<f32> = db
        .iter()
        .enumerate()
        .filter(|&(k, _)| {
            let off = (k as f64 - n as f64 / 2.0) * bin;
            off.abs() <= half && off.abs() > 2.0 * bin && (off < lo_off || off > hi_off)
        })
        .map(|(_, &x)| x)
        .collect();
    if v.is_empty() {
        return f32::NAN;
    }
    let m = v.len() / 2;
    *v.select_nth_unstable_by(m, f32::total_cmp).1
}

/// Matching tolerance: a real line must reappear within this distance.
/// Internal lines move by tens of kHz, so a few kHz separates the cases.
pub fn check_tolerance_hz(bin_hz: f64) -> f64 {
    (1.5 * bin_hz).max(2_000.0)
}

/// A line counts as present when it is this far over the local floor.
pub const PRESENT_OVER_FLOOR_DB: f32 = 8.0;

/// Highest level over `floor_dbfs` within `tol_hz` of `offset_hz` in an
/// averaged spectrum (dBFS per bin, ascending, centre at N/2) of `rate`.
pub fn level_near(db: &[f32], rate: f64, offset_hz: f64, tol_hz: f64, floor_dbfs: f32) -> f32 {
    let n = db.len();
    if n == 0 {
        return f32::NAN;
    }
    let bin = rate / n as f64;
    let c = n as f64 / 2.0 + offset_hz / bin;
    let a = (c - tol_hz / bin).floor().max(0.0) as usize;
    let b = ((c + tol_hz / bin).ceil().max(0.0) as usize).min(n - 1);
    if a > b {
        return f32::NAN;
    }
    db[a..=b].iter().copied().fold(f32::MIN, f32::max) - floor_dbfs
}

/// Verdict of one re-observation of a narrow line: (present, dB over floor).
#[cfg(test)]
pub fn line_is_real(db: &[f32], rate: f64, offset_hz: f64, floor_dbfs: f32) -> (bool, f32) {
    row_is_present(db, rate, offset_hz, 0.0, floor_dbfs)
}

/// Half-width of the window a row is measured over: its own half-width
/// (the scan logs the row over its whole extent), at least the matching
/// tolerance (narrow lines: as before).
pub fn row_half_window_hz(width_hz: f64, bin_hz: f64) -> f64 {
    (width_hz / 2.0).max(check_tolerance_hz(bin_hz))
}

/// Presence of a row `width_hz` wide whose centre is `offset_hz` from the
/// look's centre (highest bin within the window, as before the level rule).
#[cfg(test)]
pub fn row_is_present(db: &[f32], rate: f64, offset_hz: f64, width_hz: f64, floor_dbfs: f32) -> (bool, f32) {
    let bin = rate / db.len().max(1) as f64;
    let over = level_near(db, rate, offset_hz, row_half_window_hz(width_hz, bin), floor_dbfs);
    (over >= PRESENT_OVER_FLOOR_DB, over)
}

/// A row as a look measured it, dB over the look's floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowLook {
    /// Narrow line: the highest bin within the matching tolerance. Wider
    /// row: the mean power (linear mean of the bins) over its width, so a
    /// narrow line inside the window does not make a wide emission present.
    pub level_db: f32,
    /// Highest bin within the window: compared with the scan's level for
    /// the row, which is a peak too (`LogEntry::snr_db`, highest bin of the
    /// detection over the floor).
    pub peak_db: f32,
}

/// Measures a row `width_hz` wide whose centre is `offset_hz` from the
/// look's centre (see [`RowLook`]).
pub fn measure_row(db: &[f32], rate: f64, offset_hz: f64, width_hz: f64, floor_dbfs: f32) -> RowLook {
    let n = db.len();
    let bin = rate / n.max(1) as f64;
    let tol = check_tolerance_hz(bin);
    if width_hz / 2.0 <= tol {
        let p = level_near(db, rate, offset_hz, tol, floor_dbfs);
        return RowLook { level_db: p, peak_db: p };
    }
    let peak = level_near(db, rate, offset_hz, width_hz / 2.0, floor_dbfs);
    let c = n as f64 / 2.0 + offset_hz / bin;
    let half = width_hz / 2.0 / bin;
    let a = (c - half).round().max(0.0) as usize;
    let b = ((c + half).round().max(0.0) as usize).min(n.saturating_sub(1));
    if n == 0 || a > b {
        return RowLook { level_db: f32::NAN, peak_db: peak };
    }
    let mean = db[a..=b].iter().map(|&x| 10f64.powf(x as f64 / 10.0)).sum::<f64>() / (b - a + 1) as f64;
    RowLook { level_db: (10.0 * mean.log10()) as f32 - floor_dbfs, peak_db: peak }
}

/// The re-observation must find the same emission, not just something: its
/// peak at most this much under the level the scan logged for the row.
/// Board (coordinator, 2026-12-07): a real station re-observed with the
/// narrow filter changed by under 1 dB (+29.3 -> +29.8 dB); a copy dropped
/// by 18 dB or more (+25.6 -> +7.8, +23.2 -> 0.0 dB).
pub const LEVEL_MATCH_DB: f32 = 12.0;

/// Test switch: the rule before the level match (highest bin over the
/// window against the presence threshold), to show what it got wrong.
#[cfg(test)]
pub static OLD_PRESENCE_RULE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What a look shows at a row the scan logged at `scan_snr_db`: present if
/// its level reaches [`PRESENT_OVER_FLOOR_DB`] and its peak is within
/// [`LEVEL_MATCH_DB`] of the scan's; empty if the level is at most
/// [`EMPTY_OVER_FLOOR_DB`]; otherwise marginal (no conclusion).
pub fn look_verdict(m: RowLook, scan_snr_db: f32) -> OtherLook {
    #[cfg(test)]
    if OLD_PRESENCE_RULE.load(std::sync::atomic::Ordering::Relaxed) {
        return other_look(m.peak_db);
    }
    if m.level_db >= PRESENT_OVER_FLOOR_DB && m.peak_db >= scan_snr_db - LEVEL_MATCH_DB {
        OtherLook::Present
    } else if m.level_db <= EMPTY_OVER_FLOOR_DB {
        OtherLook::Empty
    } else {
        OtherLook::Marginal
    }
}

/// A level over the floor at most this high in the other tuning shows that
/// tuning clearly empty (dB). Board data: the airband's internal lines read
/// -0.6 to +5.1 dB there; noise alone (lines absent in both tunings) read up
/// to +5.9 dB; a real station caught on the way down (163.5864 MHz) read
/// +7.3 dB. Between this and [`PRESENT_OVER_FLOOR_DB`] the reading is
/// marginal: neither presence nor absence.
pub const EMPTY_OVER_FLOOR_DB: f32 = 6.0;

/// What the other tuning showed at the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OtherLook {
    /// At least [`PRESENT_OVER_FLOOR_DB`] over the floor.
    Present,
    /// At most [`EMPTY_OVER_FLOOR_DB`]: clearly nothing there.
    Empty,
    /// In between (or unmeasurable): no conclusion.
    Marginal,
}

/// Reading of a level alone (the rule before the level match).
#[cfg(test)]
pub fn other_look(over_floor_db: f32) -> OtherLook {
    if over_floor_db >= PRESENT_OVER_FLOOR_DB {
        OtherLook::Present
    } else if over_floor_db <= EMPTY_OVER_FLOOR_DB {
        OtherLook::Empty
    } else {
        OtherLook::Marginal
    }
}

/// Confirmed absences, in different passes, that make a line internal. A
/// bursty real station is off during the other tuning's look now and then
/// (164.5862 MHz: about one confirmed absence in six checks); three in a
/// row of its checks have a chance of about (1/6)^3, while an internal line
/// is absent there every time.
pub const ABSENCES_FOR_INTERNAL: u32 = 3;

/// What the check concluded for one line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckStep {
    /// Present in the other tuning: a real transmitter, for good.
    VerifiedReal,
    /// Clearly empty in the other tuning: look at once under the scan's
    /// conditions (its sample rate, a tuning that covers the line, that
    /// tuning's gains).
    LookInScanTuning,
    /// The [`ABSENCES_FOR_INTERNAL`]th confirmed absence: internal.
    Internal,
    /// A confirmed absence (see [`absence_proven`]), the n-th of
    /// [`ABSENCES_FOR_INTERNAL`]; no verdict yet.
    Absence(u32),
    /// Marginal reading in the other tuning: no verdict, not an absence.
    Marginal,
    /// Absent in the scan tuning too, or not proven on while the other
    /// tuning looked (a bursty station between bursts): no verdict, not an
    /// absence.
    Inconclusive,
}

/// The decision, separate from the hardware phases, the same for always-on
/// and intermittent lines. `other`: the other tuning's reading; `scan`:
/// `None` until looked in the scan tuning, then whether an absence was
/// proven there (see [`absence_proven`]); `absences`: confirmed absences of
/// this line in earlier passes (the caller clears them when the line is
/// verified real).
pub fn check_step(other: OtherLook, scan: Option<bool>, absences: u32) -> CheckStep {
    match (other, scan) {
        (OtherLook::Present, _) => CheckStep::VerifiedReal,
        (OtherLook::Marginal, _) => CheckStep::Marginal,
        (OtherLook::Empty, None) => CheckStep::LookInScanTuning,
        (OtherLook::Empty, Some(false)) => CheckStep::Inconclusive,
        (OtherLook::Empty, Some(true)) if absences + 1 >= ABSENCES_FOR_INTERNAL => CheckStep::Internal,
        (OtherLook::Empty, Some(true)) => CheckStep::Absence(absences + 1),
    }
}

/// Longest time between the end of the first scan-tuning look and the end
/// of the second one of an absence (seconds): the other tuning's empty look
/// lies between them, so a station on at both ends was on while it looked.
/// Board: scan look ~52 ms, other look ~42 ms, two switches of ~60-80 ms.
/// Measured in stream time (samples received and discarded), not wall
/// time, so a slow source (the simulator re-rendering after a retune) does
/// not stretch it.
pub const SANDWICH_MAX_S: f64 = 0.3;

/// An absence counts only when the other tuning is proven to have looked
/// while the signal was on: present in the scan tuning (`first`), empty in
/// the other tuning (`other`), present in the scan tuning again
/// (`second`), the second look ending at most [`SANDWICH_MAX_S`] after the
/// first (`gap_s`). Anything else is inconclusive: a bursty station seen
/// once in the scan tuning may have been off while the other tuning looked
/// (DMR at 460.5375 MHz: 0.18-0.24 s bursts every 1.44 s).
pub fn absence_proven(first: bool, other: OtherLook, second: bool, gap_s: f64) -> bool {
    first && other == OtherLook::Empty && second && gap_s <= SANDWICH_MAX_S
}

/// Re-observation of a strong intermittent row ("dwell"): the other
/// tuning's look is repeated back to back until one finds it present or
/// this much stream time has passed (s): one period of the bursts seen on
/// the board (1.44 s) plus a look.
pub const DWELL_MAX_S: f64 = 1.5;
/// A dwell's looks start every `DWELL_SPAN_S` minus one look (s): a burst
/// of 0.18 s then holds a whole look wherever it falls. Back-to-back looks
/// cost more than a core at 10-15 MS/s (every frame's FFT, dB and back; the
/// sweep strides its frames for that reason): the board dropped ~400
/// blocks per dwell. Spaced, the looks take 26-44 % of the stream.
pub const DWELL_SPAN_S: f64 = 0.17;

/// Samples to skip between two looks of a dwell (`look` samples each, at
/// `rate`): see [`DWELL_SPAN_S`].
pub fn dwell_gap(rate: f64, look: u64) -> u64 {
    ((DWELL_SPAN_S * rate) as u64).saturating_sub(2 * look)
}

/// Stream-time budgets of the extra looks, so a scan's passes grow by a
/// bounded share: dwells may take one free dwell plus `DWELL_SHARE` of the
/// scan's stream time, the snapshots taken in a re-observation's look
/// `LOOK_SNAP_FREE_S` plus `LOOK_SNAP_SHARE` (board, 455-470 MHz: without
/// them passes took 1.3-2 times as long).
pub const DWELL_FREE_S: f64 = DWELL_MAX_S;
pub const DWELL_SHARE: f64 = 0.05;
pub const LOOK_SNAP_FREE_S: f64 = 0.5;
pub const LOOK_SNAP_SHARE: f64 = 0.03;

/// Whether `cost` more seconds fit a budget of `free + share * elapsed`
/// of which `spent` are used.
pub fn within_budget(spent: f64, cost: f64, free: f64, share: f64, elapsed: f64) -> bool {
    spent + cost <= free + share * elapsed
}
/// Rows that get a dwell: seen in the pass just closed, at least this
/// strong over the floor (dB) ...
pub const DWELL_MIN_SNR_DB: f32 = 20.0;
/// ... and at most this wide (Hz).
pub const DWELL_MAX_WIDTH_HZ: f64 = 16_000.0;

/// Passes in which the row was sighted that it waits before its next dwell
/// after `failures` unsuccessful ones: 1, 2, 4, 8 ... (a station may keep
/// silent for a while and come back; MAX_INCONCLUSIVE ends it anyway).
pub fn dwell_backoff(failures: u32) -> u32 {
    if failures == 0 {
        0
    } else {
        1u32 << (failures - 1).min(16)
    }
}

/// Inconclusive (or marginal) checks allowed per line before it is no longer
/// proposed: a bursty station must not cost two retunes every pass. A
/// confirmed absence starts the count again, so the cap cannot stop a line
/// that keeps moving with the tuning. One check with its scan-tuning look
/// costs about 0.15 s (two sample-rate switches and settlings, board at
/// 20 MS/s): five tries cost under a second per line over a whole scan.
pub const MAX_INCONCLUSIVE: u32 = 5;

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule: three confirmed absences, one presence is final, a
    /// marginal reading is no absence.
    #[test]
    fn absence_needs_the_sandwich() {
        use OtherLook::*;
        assert!(absence_proven(true, Empty, true, 0.25));
        // Present once only, or the other look not empty, or too slow.
        assert!(!absence_proven(true, Empty, false, 0.25));
        assert!(!absence_proven(false, Empty, true, 0.25));
        assert!(!absence_proven(true, Marginal, true, 0.25));
        assert!(!absence_proven(true, Present, true, 0.25));
        assert!(!absence_proven(true, Empty, true, SANDWICH_MAX_S + 0.01));
        assert_eq!(check_step(Empty, Some(absence_proven(true, Empty, false, 0.2)), 0), CheckStep::Inconclusive);
        assert_eq!(check_step(Empty, Some(absence_proven(true, Empty, true, 0.2)), 0), CheckStep::Absence(1));
    }

    #[test]
    fn dwell_spacing_and_budget() {
        // 32768 x 16 samples per look: 52 ms at 10 MS/s, 35 ms at 15 MS/s.
        let look = 32_768 * 16;
        for rate in [10e6, 12.5e6, 15e6] {
            let period = (dwell_gap(rate, look) + look) as f64 / rate;
            // A 0.18 s burst holds a whole look; at most half the stream is looked at.
            assert!(period + look as f64 / rate <= 0.18, "{rate}: {period}");
            assert!(look as f64 / rate / period <= 0.5, "{rate}: {period}");
        }
        // The first dwell is free; then 5 % of the stream.
        assert!(within_budget(0.0, DWELL_MAX_S, DWELL_FREE_S, DWELL_SHARE, 0.0));
        assert!(!within_budget(1.5, DWELL_MAX_S, DWELL_FREE_S, DWELL_SHARE, 10.0));
        assert!(within_budget(1.5, DWELL_MAX_S, DWELL_FREE_S, DWELL_SHARE, 30.0));
    }

    #[test]
    fn dwell_backoff_doubles() {
        assert_eq!((0..6).map(dwell_backoff).collect::<Vec<_>>(), vec![0, 1, 2, 4, 8, 16]);
    }

    #[test]
    fn internal_only_after_three_confirmed_absences() {
        use OtherLook::*;
        assert_eq!(check_step(Present, None, 0), CheckStep::VerifiedReal);
        // Present after two absences: real, for good (the caller clears them).
        assert_eq!(check_step(Present, None, 2), CheckStep::VerifiedReal);
        assert_eq!(check_step(Empty, None, 0), CheckStep::LookInScanTuning);
        // A station that stopped keying: absent in both, no verdict.
        assert_eq!(check_step(Empty, Some(false), 0), CheckStep::Inconclusive);
        assert_eq!(check_step(Empty, Some(false), 2), CheckStep::Inconclusive);
        // A line that moves with the tuning: counted, internal at the third.
        assert_eq!(check_step(Empty, Some(true), 0), CheckStep::Absence(1));
        assert_eq!(check_step(Empty, Some(true), 1), CheckStep::Absence(2));
        assert_eq!(check_step(Empty, Some(true), 2), CheckStep::Internal);
        // Just under the presence threshold is not an absence.
        assert_eq!(check_step(Marginal, None, 2), CheckStep::Marginal);
        assert_eq!(check_step(Marginal, Some(true), 2), CheckStep::Marginal);
    }

    #[test]
    fn other_tuning_reading() {
        // Board readings: internal lines -0.6 ... +5.1 dB, 163.5864 MHz +7.3 dB.
        for x in [-0.6, 0.2, 2.6, 5.1, 5.9] {
            assert_eq!(other_look(x), OtherLook::Empty, "{x}");
        }
        assert_eq!(other_look(7.3), OtherLook::Marginal);
        assert_eq!(other_look(f32::NAN), OtherLook::Marginal);
        assert_eq!(other_look(8.0), OtherLook::Present);
        assert_eq!(other_look(14.7), OtherLook::Present);
    }

    fn spectrum_with_line(n: usize, rate: f64, offset: f64) -> Vec<f32> {
        let mut v = vec![-90.0f32; n];
        let k = (n as f64 / 2.0 + offset / (rate / n as f64)).round() as usize;
        v[k] = -60.0;
        v
    }

    #[test]
    fn real_line_stays_internal_line_moves() {
        let rate = 8e6;
        let n = 16384;
        // A real line at the expected place.
        let db = spectrum_with_line(n, rate, 1_300_000.0);
        let (real, over) = line_is_real(&db, rate, 1_300_000.0, -90.0);
        assert!(real && (over - 30.0).abs() < 1e-3);
        // The internal family moves ~30 kHz with the sample rate.
        let db = spectrum_with_line(n, rate, 1_330_000.0);
        assert!(!line_is_real(&db, rate, 1_300_000.0, -90.0).0);
        // Vanished.
        let db = vec![-90.0f32; n];
        assert!(!line_is_real(&db, rate, 1_300_000.0, -90.0).0);
        // One bin off (frequency estimate) is still the same line.
        let db = spectrum_with_line(n, rate, 1_300_000.0 + 500.0);
        assert!(line_is_real(&db, rate, 1_300_000.0, -90.0).0);
    }

    #[test]
    fn plan() {
        // 121.169 MHz: 1.169 MHz from a multiple of 5 MHz, 2.419 from one of
        // 6.25 MHz, 1.169 from one of 7.5 MHz: 12.5 MS/s.
        assert_eq!(reobservation_rate(121_169_000.0, 20_000_000), 12_500_000);
        // A line 20 kHz from 130 MHz (a multiple of 5 and of 6.5 ... ): not 10 MS/s.
        assert_ne!(reobservation_rate(130_020_000.0, 20_000_000), 10_000_000);
        // Never the scan's own rate.
        assert_ne!(reobservation_rate(121_169_000.0, 12_500_000), 12_500_000);
        assert_eq!(check_centre(121_169_000.0), 119_869_000.0);
        assert_eq!(check_tolerance_hz(488.0), 2_000.0);
        // Narrow rows: narrowest filter, 0.5 MHz from the centre; wide rows:
        // automatic filter, 1.3 MHz.
        let r = reobservation(121_169_000.0, 8_000.0, 20_000_000);
        assert_eq!((r.rate, r.centre, r.filter_hz), (12_500_000, 120_669_000.0, NARROW_FILTER_HZ));
        let r = reobservation(98_000_000.0, 600_000.0, 20_000_000);
        assert_eq!((r.centre, r.filter_hz), (96_700_000.0, 0));
        assert_eq!(floor_half_hz(NARROW_FILTER_HZ, 12_500_000), 600_000.0);
        assert_eq!(floor_half_hz(0, 20_000_000), 7_500_000.0);
    }

    /// A wide row is measured over its width; the noise reference comes
    /// from the passband only (outside it the board's noise drops).
    #[test]
    fn wide_rows_and_passband_floor() {
        let rate = 12.5e6;
        let n = 16384;
        let bin = rate / n as f64;
        // Floor -90 inside +-0.6 MHz, -110 outside (filter skirt).
        let mut db: Vec<f32> = (0..n).map(|k| if ((k as f64 - n as f64 / 2.0) * bin).abs() <= 600_000.0 { -90.0 } else { -110.0 }).collect();
        // A 100 kHz-wide row centred 0.5 MHz away, its peak 40 kHz off centre.
        let k = (n as f64 / 2.0 + 540_000.0 / bin).round() as usize;
        db[k] = -70.0;
        let f = passband_floor(&db, rate, 600_000.0, 450_000.0, 550_000.0);
        assert_eq!(f, -90.0);
        // The old rule took any line inside a wide window for the row.
        assert!(row_is_present(&db, rate, 500_000.0, 100_000.0, f).0);
        // As a narrow line at the row's centre it would be missed.
        assert!(!row_is_present(&db, rate, 500_000.0, 0.0, f).0);
    }

    /// Spectrum of `n` bins at `rate`: flat floor at -90 dBFS, plus `add`
    /// (offset from centre Hz, width Hz, dB over the floor).
    fn scene(rate: f64, n: usize, add: &[(f64, f64, f32)]) -> Vec<f32> {
        let bin = rate / n as f64;
        let mut db = vec![-90.0f32; n];
        for &(off, w, over) in add {
            let c = n as f64 / 2.0 + off / bin;
            let h = (w / 2.0 / bin).max(0.5);
            for (k, x) in db.iter_mut().enumerate() {
                if (k as f64 - c).abs() <= h {
                    *x = -90.0 + over;
                }
            }
        }
        db
    }

    /// The level rule (coordinator's acceptance cases a-e): a wide row is
    /// present only if its mean power over its width is, and only at about
    /// the level the scan saw; a narrow line keeps the highest-bin rule.
    #[test]
    fn same_emission_not_just_something() {
        let rate = 8e6;
        let n = 16384;
        let off = 500_000.0;
        // (a) Flat noise and one narrow +8 dB line inside a 123 kHz window,
        // scan level +26.7 dB: not present (the board's 126.7076 MHz row).
        let db = scene(rate, n, &[(off + 20_000.0, 500.0, 8.0)]);
        let m = measure_row(&db, rate, off, 123_000.0, -90.0);
        assert!(m.peak_db >= 8.0 && m.level_db < 1.0, "{m:?}");
        assert_eq!(look_verdict(m, 26.7), OtherLook::Empty);
        OLD_PRESENCE_RULE.store(true, std::sync::atomic::Ordering::Relaxed);
        let old = look_verdict(m, 26.7);
        OLD_PRESENCE_RULE.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(old, OtherLook::Present, "the old rule's mistake");
        // (b) A 123 kHz wide flat emission at +25 dB, scan level +26.7.
        let db = scene(rate, n, &[(off, 123_000.0, 25.0)]);
        let m = measure_row(&db, rate, off, 123_000.0, -90.0);
        assert!((m.level_db - 25.0).abs() < 0.5, "{m:?}");
        assert_eq!(look_verdict(m, 26.7), OtherLook::Present);
        // (c) The same emission at +10 dB: far under the scan's level.
        let db = scene(rate, n, &[(off, 123_000.0, 10.0)]);
        assert_eq!(look_verdict(measure_row(&db, rate, off, 123_000.0, -90.0), 26.7), OtherLook::Marginal);
        // (d) A narrow +15 dB line, 3 kHz row, scan level +17.
        let db = scene(rate, n, &[(off, 500.0, 15.0)]);
        let m = measure_row(&db, rate, off, 3_000.0, -90.0);
        assert_eq!(m.level_db, 15.0);
        assert_eq!(look_verdict(m, 17.0), OtherLook::Present);
        // (e) A narrow row absent.
        let db = scene(rate, n, &[]);
        assert_eq!(look_verdict(measure_row(&db, rate, off, 3_000.0, -90.0), 17.0), OtherLook::Empty);
    }
}
