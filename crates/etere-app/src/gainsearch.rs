//! Auto's search for the receiver setting (amplifier, LNA, VGA) that gives
//! the best listening quality, as pure logic: the order of the visits, the
//! bookkeeping of the measurements and the decision. The engine (`engine::
//! auto`) sets the hardware, measures the figure while a transmission is
//! present and feeds it here.
//!
//! Every point is measured against a reference visited between the points
//! (the user's setting at the start): what counts is the paired difference
//! point minus the mean of the two reference visits around it, so a talker
//! getting louder or the station drifting does not decide. Each point gets
//! `MIN_PAIRS` differences; then the points that could replace the user's
//! (clear of it and near the leader) get `MIN_WIN_PAIRS`. Pairs whose two
//! references disagree are repeated. The user's setting is one of the points: the
//! result is never worse than it beyond the scatter, and when nothing beats
//! it by a clear margin it is kept.

use etere_dsp::Gains;

/// A receiver setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub gains: Gains,
    pub amp: bool,
}

/// Paired differences every point gets before any decision.
/// (Two: they only rank the points; replacing the user's setting takes
/// `MIN_WIN_PAIRS`.)
pub const MIN_PAIRS: usize = 2;
/// Smallest advantage over the user's setting that counts as clear, dB; the
/// null spread measured in the same search (`CLEAR_SCATTER_K` times the
/// median step between the two references of a pair) counts if larger.
pub const CLEAR_MARGIN_DB: f32 = 1.5;
pub const CLEAR_SCATTER_K: f32 = 2.0;
/// Paired differences a point needs to replace the user's setting.
pub const MIN_WIN_PAIRS: usize = 5;
/// The two references around a trial must agree within this (or
/// `AGREE_SCATTER_K` times the null spread, if larger), dB: otherwise the
/// station changed during the pair (an over starting or ending, a fade) and
/// the trial is repeated, not averaged.
pub const AGREE_MIN_DB: f32 = 2.0;
pub const AGREE_SCATTER_K: f32 = 3.0;

/// What to measure next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visit {
    /// The reference (index 0).
    Reference,
    /// Point `i` (never 0).
    Point(usize),
}

#[derive(Clone, Debug)]
pub struct Search {
    pub points: Vec<Point>,
    /// Paired differences per point (index 0 unused).
    diffs: Vec<Vec<f32>>,
    /// Reference readings in order.
    refs: Vec<f32>,
    /// Second minus first reference of every accepted pair: the null
    /// distribution (same setting both times), whose spread is the scatter.
    null_diffs: Vec<f32>,
    /// Pairs discarded because their references disagreed.
    pub rejected: usize,
    /// The point measured since the last reference visit, and its value.
    pending: Option<(usize, f32)>,
    /// Points to visit in this round, in order.
    queue: Vec<usize>,
    last_ref: Option<f32>,
    next_is_ref: bool,
    /// Measurements fed in total (for the progress line).
    pub measured: usize,
}

/// The outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub best: usize,
    /// Median difference of each point against the user's setting, dB.
    pub vs_user: Vec<f32>,
    /// Advantage of the chosen point over the user's and over the worst.
    pub over_user_db: f32,
    pub over_worst_db: f32,
    /// Scatter of the measurement (median absolute step between
    /// consecutive reference visits), dB.
    pub scatter_db: f32,
    /// The best point did not beat the user's by a clear margin: kept.
    pub kept_user: bool,
    pub tried: usize,
    /// Points equal to the best within the tie margin, and why the chosen
    /// one was taken among them (Italian, for the result text).
    pub equal: usize,
    pub why: &'static str,
}

/// Converter readings of a point (measured at its visits).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointInfo {
    pub clip_fraction: f32,
    pub peak_dbfs: f32,
    pub noise_lsb: f32,
}

/// Points within this of the best (or twice the scatter, if larger) are
/// equal: the ranking among them is noise.
pub const TIE_MIN_DB: f32 = 0.5;
/// Headroom the converter peak must leave: another station in the band can
/// come up this much stronger at any moment without clipping.
pub const HEADROOM_DB: f32 = 20.0;
/// The user's own setting lacks the headroom only beyond this margin.
pub const HEADROOM_USER_MARGIN_DB: f32 = 3.0;
/// Converter noise at which the converter counts as fed (the channel S/N
/// plateau starts at 1.5-2 LSB on the board).
pub const FED_LSB: f32 = 1.5;

fn median(v: &[f32]) -> f32 {
    let mut w: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if w.is_empty() {
        return f32::NAN;
    }
    w.sort_by(|a, b| a.total_cmp(b));
    let n = w.len();
    if n % 2 == 1 {
        w[n / 2]
    } else {
        (w[n / 2 - 1] + w[n / 2]) / 2.0
    }
}

impl Search {
    /// `points[0]` is the user's setting (the reference).
    pub fn new(points: Vec<Point>) -> Search {
        let n = points.len();
        Search {
            points,
            diffs: vec![Vec::new(); n],
            refs: Vec::new(),
            null_diffs: Vec::new(),
            rejected: 0,
            pending: None,
            queue: (1..n).rev().collect(),
            last_ref: None,
            next_is_ref: true,
            measured: 0,
        }
    }

    /// The next visit, or `None` when the search is over.
    pub fn next(&mut self) -> Option<Visit> {
        if self.points.len() < 2 {
            return None;
        }
        if self.next_is_ref {
            if self.queue.is_empty() && self.pending.is_none() {
                if !self.plan_round() {
                    return None;
                }
                // The round's closing reference opens the next one.
                if self.last_ref.is_some() {
                    self.next_is_ref = false;
                    return self.queue.last().map(|&i| Visit::Point(i));
                }
            }
            return Some(Visit::Reference);
        }
        self.queue.last().map(|&i| Visit::Point(i))
    }

    /// Feeds the figure measured at the visit `next` returned.
    pub fn feed(&mut self, v: Visit, value: f32) {
        self.measured += 1;
        match v {
            Visit::Reference => {
                if let Some((i, x)) = self.pending.take() {
                    if let Some(r0) = self.last_ref {
                        let d0 = value - r0;
                        let s = self.scatter_db();
                        let limit = if s.is_finite() { AGREE_MIN_DB.max(AGREE_SCATTER_K * s) } else { AGREE_MIN_DB };
                        if d0.is_finite() && x.is_finite() && d0.abs() <= limit {
                            self.diffs[i].push(x - (r0 + value) / 2.0);
                            self.null_diffs.push(d0);
                        } else {
                            // The station changed during the pair: the
                            // trial is repeated after this reference.
                            self.rejected += 1;
                            self.queue.push(i);
                        }
                    }
                }
                self.refs.push(value);
                self.last_ref = Some(value);
                self.next_is_ref = false;
                if self.queue.is_empty() {
                    // The closing reference of a round: plan the next.
                    self.next_is_ref = true;
                }
            }
            Visit::Point(i) => {
                self.queue.pop();
                self.pending = Some((i, value));
                self.next_is_ref = true;
            }
        }
    }

    /// The measurement of the current visit was lost (the transmission
    /// stopped): the point is visited again, after a fresh reference.
    pub fn lost(&mut self) {
        if let Some((i, _)) = self.pending.take() {
            self.queue.push(i);
        }
        self.last_ref = None;
        self.next_is_ref = true;
    }

    /// Null spread: median absolute step between the two references of the
    /// accepted pairs (NaN before two of them).
    pub fn scatter_db(&self) -> f32 {
        if self.null_diffs.len() < 2 {
            return f32::NAN;
        }
        let steps: Vec<f32> = self.null_diffs.iter().map(|d| d.abs()).collect();
        median(&steps)
    }

    /// The advantage a point needs over the user's setting to replace it.
    pub fn clear_db(&self) -> f32 {
        let s = self.scatter_db();
        if s.is_finite() {
            CLEAR_MARGIN_DB.max(CLEAR_SCATTER_K * s)
        } else {
            CLEAR_MARGIN_DB
        }
    }

    /// Paired differences of point `i` (diagnostics).
    pub fn diffs(&self, i: usize) -> &[f32] {
        &self.diffs[i]
    }

    /// Reference-vs-reference steps of the accepted pairs (diagnostics).
    pub fn null_diffs(&self) -> &[f32] {
        &self.null_diffs
    }

    fn medians(&self) -> Vec<f32> {
        (0..self.points.len()).map(|i| if i == 0 { 0.0 } else { median(&self.diffs[i]) }).collect()
    }

    /// Next round: every point below `MIN_PAIRS`, else the leaders while
    /// they are not separated. False when done.
    fn plan_round(&mut self) -> bool {
        let n = self.points.len();
        let short: Vec<usize> = (1..n).filter(|&i| self.diffs[i].len() < MIN_PAIRS).collect();
        if !short.is_empty() {
            self.queue = short.into_iter().rev().collect();
            return true;
        }
        let m = self.medians();
        // A point ahead of the user's by the clear margin, and in the
        // decision's tie group (within the tie margin of the leader: one
        // further behind cannot be chosen), needs `MIN_WIN_PAIRS` before it
        // can replace the user's. Inside the group the decision's own
        // criteria (headroom, amplifier off, lowest fed gain) pick, so no
        // more pairs are spent to rank them.
        let clear = self.clear_db();
        let sc = self.scatter_db();
        let tie = TIE_MIN_DB.max(2.0 * if sc.is_finite() { sc } else { 0.0 });
        let top = m.iter().copied().filter(|x| x.is_finite()).fold(f32::MIN, f32::max);
        let contenders: Vec<usize> =
            (1..n).filter(|&i| m[i] >= clear && m[i] >= top - tie && self.diffs[i].len() < MIN_WIN_PAIRS).collect();
        if !contenders.is_empty() {
            self.queue = contenders.into_iter().rev().collect();
            return true;
        }
        false
    }

    /// The decision without converter readings (every point clean).
    #[cfg(test)]
    pub fn decide(&self) -> Decision {
        let clean = PointInfo { clip_fraction: 0.0, peak_dbfs: -40.0, noise_lsb: 3.0 };
        self.decide_with(&vec![clean; self.points.len()])
    }

    /// The decision. Settings equal within the tie margin form a group;
    /// inside it, in this order: no clipping and `HEADROOM_DB` of headroom;
    /// the amplifier off unless it is better by a clear margin; the user's
    /// own setting if it is in the group; then the lowest total gain that
    /// keeps the converter fed.
    pub fn decide_with(&self, info: &[PointInfo]) -> Decision {
        let m = self.medians();
        let n = m.len();
        let worst = m.iter().copied().filter(|x| x.is_finite()).fold(f32::MAX, f32::min);
        let scatter = self.scatter_db();
        let sc = if scatter.is_finite() { scatter } else { 0.0 };
        let clear = self.clear_db();
        let top = m.iter().copied().filter(|x| x.is_finite()).fold(f32::MIN, f32::max);
        let tie = TIE_MIN_DB.max(2.0 * sc);
        let mut group: Vec<usize> = (0..n).filter(|&i| m[i] >= top - tie).collect();
        let mut why = "the best";
        // Headroom: no clipping, peak low enough for a stronger station.
        // The user's setting keeps its place unless it lacks the headroom
        // by a margin (a peak reading scattering around the limit must not
        // move it).
        let ok = |i: usize| info[i].clip_fraction == 0.0 && info[i].peak_dbfs <= -HEADROOM_DB + if i == 0 { HEADROOM_USER_MARGIN_DB } else { 0.0 };
        if group.iter().any(|&i| ok(i)) {
            if group.iter().any(|&i| !ok(i)) {
                why = "margin from saturation";
            }
            group.retain(|&i| ok(i));
        } else if group.iter().any(|&i| info[i].clip_fraction == 0.0) {
            // None in the group has the full headroom (a strong signal
            // elsewhere in the band): at least no clipping; the lowest
            // fed gain below then leaves the most headroom.
            if group.iter().any(|&i| info[i].clip_fraction > 0.0) {
                why = "no saturation";
            }
            group.retain(|&i| info[i].clip_fraction == 0.0);
        }
        // The amplifier only for a clear gain.
        let best_of = |amp: bool| (0..n).filter(|&i| self.points[i].amp == amp).map(|i| m[i]).fold(f32::MIN, f32::max);
        if group.iter().any(|&i| !self.points[i].amp) && best_of(true) - best_of(false) < clear {
            if group.iter().any(|&i| self.points[i].amp) {
                why = "amplifier off at equal S/N";
            }
            group.retain(|&i| !self.points[i].amp);
        }
        let chosen = if group.contains(&0) {
            if group.len() > 1 {
                why = "they are yours";
            }
            0
        } else {
            let gain = |i: usize| self.points[i].gains.lna as u32 + self.points[i].gains.vga as u32;
            let fed: Vec<usize> = group.iter().copied().filter(|&i| info[i].noise_lsb >= FED_LSB).collect();
            let pick = if fed.is_empty() {
                group.iter().copied().max_by(|&a, &b| info[a].noise_lsb.total_cmp(&info[b].noise_lsb))
            } else {
                fed.iter().copied().min_by_key(|&i| gain(i))
            };
            if group.len() > 1 && why == "the best" {
                why = "the lowest gain that feeds the converter (more margin)";
            }
            pick.unwrap_or(0)
        };
        // The user's setting stays unless the choice beats it clearly
        // (and the user's itself has the headroom).
        let kept_user = chosen != 0 && (m[chosen] < clear || self.diffs[chosen].len() < MIN_WIN_PAIRS) && ok(0);
        let best = if kept_user { 0 } else { chosen };
        if kept_user {
            why = "none beats yours by a clear margin";
        }
        let equal = (0..n).filter(|&i| m[i] >= top - tie).count();
        Decision {
            best,
            over_user_db: m[best],
            over_worst_db: m[best] - worst,
            vs_user: m,
            scatter_db: scatter,
            kept_user: best == 0,
            tried: n,
            equal,
            why,
        }
    }

    /// Progress: points with their minimum pairs, and the total.
    /// Progress in paired measurements: made so far, and planned (every
    /// point's `MIN_PAIRS`, more once the leaders get extra pairs).
    pub fn progress(&self) -> (usize, usize) {
        let n = self.points.len().saturating_sub(1);
        let done: usize = (1..self.points.len()).map(|i| self.diffs[i].len()).sum();
        (done, (n * MIN_PAIRS).max(done + usize::from(!self.queue.is_empty())))
    }
}

/// LNA settings of the front end (the HackRF's 8 dB steps).
pub const LNA_STEPS: [u8; 6] = [0, 8, 16, 24, 32, 40];
/// Converter noise the VGA is placed for at each front-end setting, LSB RMS:
/// board grid, 2026-12-05: the channel S/N reaches its plateau from about
/// 1.5-2 LSB and does not change up to the onset of clipping; 3 LSB sits in
/// the middle of that range.
pub const TARGET_LSB: f32 = 3.0;
/// The converter's own noise, LSB RMS (all gains at zero: 0.11-0.13).
pub const CONVERTER_LSB: f32 = 0.12;
/// Amplifier gain used to place the VGA (external carriers, 167-175 MHz:
/// +10 to +15 dB; the measurement then decides, this only places the VGA).
pub const AMP_GAIN_DB: f32 = 11.0;

/// VGA (even, 0-62) that brings the converter noise to `TARGET_LSB` at
/// `lna`/`amp`, from the noise `lsb_at` measured at setting `at`.
pub fn vga_for(lna: u8, amp: bool, at: Point, lsb_at: f32) -> u8 {
    let front = (lsb_at * lsb_at - CONVERTER_LSB * CONVERTER_LSB).max(1e-6).sqrt();
    let gain_at = at.gains.lna as f32 + at.gains.vga as f32 + if at.amp { AMP_GAIN_DB } else { 0.0 };
    let need = gain_at + 20.0 * (TARGET_LSB / front).log10();
    let v = need - lna as f32 - if amp { AMP_GAIN_DB } else { 0.0 };
    ((v / 2.0).round() * 2.0).clamp(0.0, 62.0) as u8
}

/// The front-end points of the search: the user's setting first, then
/// every amplifier (both states if `amp_choices` has both) x LNA setting
/// with its VGA placed (`vga_for`), duplicates of the user's left out.
pub fn frontend_points(user: Point, lsb_user: f32, amp_choices: &[bool]) -> Vec<Point> {
    let mut v = vec![user];
    for &amp in amp_choices {
        for lna in LNA_STEPS {
            let p = Point { gains: Gains { lna, vga: vga_for(lna, amp, user, lsb_user) }, amp };
            if !v.contains(&p) {
                v.push(p);
            }
        }
    }
    v
}

/// The VGA check around the winner `w`: `w` first, then its VGA 6 dB
/// lower and higher (within 0-62).
pub fn vga_points(w: Point) -> Vec<Point> {
    let mut v = vec![w];
    for d in [-6i32, 6] {
        let g = (w.gains.vga as i32 + d).clamp(0, 62) as u8;
        let p = Point { gains: Gains { lna: w.gains.lna, vga: g }, amp: w.amp };
        if !v.contains(&p) {
            v.push(p);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts(n: usize) -> Vec<Point> {
        (0..n).map(|i| Point { gains: Gains { lna: (i * 8) as u8, vga: 10 }, amp: false }).collect()
    }

    /// Drives a search where point `i` reads `truth[i]` plus a slow drift
    /// of the station (the reference pairs take it out).
    fn drive(truth: &[f32], drift_per_visit: f32) -> (Decision, usize) {
        let mut s = Search::new(pts(truth.len()));
        let mut t = 0.0f32;
        let mut visits = 0;
        while let Some(v) = s.next() {
            t += drift_per_visit;
            let x = match v {
                Visit::Reference => truth[0],
                Visit::Point(i) => truth[i],
            } + t;
            s.feed(v, x);
            visits += 1;
            assert!(visits < 500, "runaway");
        }
        (s.decide(), visits)
    }

    #[test]
    fn vga_is_placed_for_the_converter_noise() {
        let u = Point { gains: Gains { lna: 16, vga: 20 }, amp: false };
        // 1.5 LSB at 36 dB: 3 LSB needs 6 dB more: LNA 40 -> VGA 2.
        assert_eq!(vga_for(40, false, u, 1.5), 2);
        assert_eq!(vga_for(16, false, u, 1.5), 26);
        // The amplifier's gain comes off the VGA.
        assert_eq!(vga_for(16, true, u, 1.5), 16);
        // Never outside 0-62.
        assert_eq!(vga_for(0, false, u, 0.13), 62);
        let pts = frontend_points(u, 1.5, &[false, true]);
        assert_eq!(pts[0], u);
        assert_eq!(pts.len(), 13);
        assert!(pts.iter().filter(|p| p.amp).count() == 6);
        let v = vga_points(Point { gains: Gains { lna: 40, vga: 2 }, amp: false });
        assert_eq!(v.iter().map(|p| p.gains.vga).collect::<Vec<_>>(), vec![2, 0, 8]);
    }

    #[test]
    fn ties_go_to_headroom_then_amplifier_off_then_user_then_lowest_gain() {
        // Five points equal within the scatter.
        let p = vec![
            Point { gains: Gains { lna: 16, vga: 20 }, amp: false },
            Point { gains: Gains { lna: 40, vga: 8 }, amp: false },
            Point { gains: Gains { lna: 32, vga: 4 }, amp: true },
            Point { gains: Gains { lna: 24, vga: 16 }, amp: false },
            Point { gains: Gains { lna: 40, vga: 30 }, amp: false },
        ];
        let mut s = Search::new(p.clone());
        while let Some(v) = s.next() {
            let x = match v {
                Visit::Reference => 0.0,
                Visit::Point(i) => [0.0, 0.3, 0.4, 0.2, 0.4][i],
            };
            s.feed(v, x);
        }
        let clean = PointInfo { clip_fraction: 0.0, peak_dbfs: -30.0, noise_lsb: 3.0 };
        let clipped = PointInfo { clip_fraction: 1e-3, peak_dbfs: 0.0, noise_lsb: 40.0 };
        // All clean: the user's own setting is in the group.
        let d = s.decide_with(&[clean, clean, clean, clean, clipped]);
        assert_eq!(d.best, 0, "{d:?}");
        assert_eq!(d.equal, 5);
        // The user's clips: the lowest total gain that feeds the converter,
        // the amplifier left off.
        let d = s.decide_with(&[clipped, clean, clean, clean, clipped]);
        assert_eq!(d.best, 3, "24/16 (40 dB) before 40/8 (48 dB): {d:?}");
        assert!(!s.points[d.best].amp);
        let starved = PointInfo { noise_lsb: 1.0, ..clean };
        let d = s.decide_with(&[clipped, clean, clean, starved, clipped]);
        assert_eq!(d.best, 1, "a starved converter is not chosen: {d:?}");
    }

    #[test]
    fn finds_the_best_point_despite_drift() {
        let (d, _) = drive(&[0.0, 3.0, 6.0, 4.0, -2.0], 0.5);
        assert_eq!(d.best, 2);
        assert!((d.over_user_db - 6.0).abs() < 0.01, "{d:?}");
        assert!((d.over_worst_db - 8.0).abs() < 0.01, "{d:?}");
        assert!(!d.kept_user);
        assert_eq!(d.tried, 5);
    }

    #[test]
    fn keeps_the_users_setting_without_a_clear_gain() {
        let (d, _) = drive(&[0.0, 0.5, -1.0, -3.0], 0.0);
        assert_eq!(d.best, 0);
        assert!(d.kept_user);
        assert!((d.over_worst_db - 3.0).abs() < 0.01);
    }

    #[test]
    fn every_point_gets_its_pairs_and_contenders_more() {
        // Two leaders 0.5 dB apart, both clear of the user's: 2 points x
        // MIN_WIN_PAIRS pairs, no more to rank them.
        let (_, v) = drive(&[0.0, 2.0, 2.5], 0.0);
        assert_eq!(v, 1 + 2 * 2 * MIN_WIN_PAIRS);
        let (_, v) = drive(&[0.0, 2.0, 2.05], 0.0);
        assert_eq!(v, 1 + 2 * 2 * MIN_WIN_PAIRS);
        // Not clear of the user's: 2 points x MIN_PAIRS pairs.
        let (_, v) = drive(&[0.0, 0.5, 1.0], 0.0);
        assert_eq!(v, 1 + 2 * 2 * MIN_PAIRS);
        // Clear of the user's but far behind the leader: MIN_PAIRS only.
        let (_, v) = drive(&[0.0, 3.0, 8.0], 0.0);
        assert_eq!(v, 1 + 2 * (MIN_PAIRS + MIN_WIN_PAIRS));
    }

    /// Identical data at every point (a recording): noise alone, however
    /// it falls, must not move the user's setting.
    #[test]
    fn noise_alone_keeps_the_users_setting() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        let mut moved = 0;
        for _ in 0..200 {
            let mut s = Search::new(pts(7));
            let mut n = 0;
            while let Some(v) = s.next() {
                // 0.7 dB rms reading noise, one wild reading in ten.
                let g: f32 = (0..12).map(|_| rnd()).sum::<f32>() - 6.0;
                let wild = if rnd() < 0.1 { -6.0 * rnd() } else { 0.0 };
                s.feed(v, 12.0 + 0.7 * g + wild);
                n += 1;
                assert!(n < 2000);
            }
            if s.decide().best != 0 {
                moved += 1;
            }
        }
        assert!(moved <= 2, "{moved} of 200 searches moved on noise");
    }

    #[test]
    fn disagreeing_references_repeat_the_trial() {
        let mut s = Search::new(pts(2));
        let v0 = s.next().unwrap();
        s.feed(v0, 6.0);
        let v = s.next().unwrap();
        s.feed(v, 12.0);
        // The closing reference disagrees by 6 dB: the pair is discarded.
        s.feed(Visit::Reference, 12.0);
        assert_eq!(s.rejected, 1);
        assert!(s.diffs(1).is_empty());
        assert_eq!(s.next(), Some(v), "the same point again");
    }

    #[test]
    fn a_lost_measurement_is_repeated_after_a_fresh_reference() {
        let mut s = Search::new(pts(3));
        assert_eq!(s.next(), Some(Visit::Reference));
        s.feed(Visit::Reference, 0.0);
        let v = s.next().unwrap();
        assert!(matches!(v, Visit::Point(_)));
        s.lost();
        assert_eq!(s.next(), Some(Visit::Reference));
        s.feed(Visit::Reference, 0.0);
        assert_eq!(s.next(), Some(v), "the same point again");
    }
}
