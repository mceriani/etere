//! Mode A/C replies: the pulse detector (run by the demodulator on its
//! magnitude, from 8 MS/s up) and the aircraft that answer only that way.
//!
//! A reply is a train of 0.45 µs pulses on a 1.45 µs grid: F1, then the 13
//! positions C1 A1 C2 A2 C4 A4 X B1 D1 B2 D2 B4 D4, F2 at 20.3 µs and the
//! ident pulse (SPI) at 24.65 µs. Only clean replies are taken: F1 and F2
//! of similar level, every position clearly on or clearly off, X off,
//! nothing between the positions, quiet before F1 and after F2 (apart from
//! the ident pulse), not inside or touching a Mode S frame. Overlapping
//! replies are discarded, not repaired.
//!
//! Nothing says whether a reply carries the code or the altitude: the
//! replies of one radar dwell (within 100 ms, same level within 3 dB) are
//! grouped; a value counts when it appears at least 3 times. The value that
//! is not a plausible altitude is the code, the other the altitude (0000:
//! altitude reply without altitude). Dwells that match an aircraft of the
//! Mode S table are dropped; a row is shown from its second dwell.

use super::frame::id13_squawk;

/// Pulse grid, µs.
pub const STEP_US: f64 = 1.45;
/// Position of F2 and of the ident pulse on the grid.
const F2_K: usize = 14;
const SPI_K: usize = 17;
/// Pulse width, µs.
pub const PULSE_US: f64 = 0.45;
/// A dwell: replies within this time of its first one (s), at the same
/// level within this (dB).
pub const DWELL_S: f64 = 0.1;
pub const DWELL_DB: f32 = 3.0;
/// A value counts in a dwell when it appears at least this many times.
pub const MIN_COUNT: u32 = 3;
/// Plausible altitudes (ft).
pub const ALT_MIN: i32 = -1000;
pub const ALT_MAX: i32 = 45000;
/// Rows leave this long after their last reply (s); candidates not
/// confirmed by a second dwell within this time are dropped (s).
pub const ROW_EXPIRY_S: f64 = 60.0;
pub const CONFIRM_MAX_S: f64 = 30.0;
pub const CONFIRM_MIN_S: f64 = 1.0;

/// Altitude in feet of a Mode C reply given as the four octal digits of
/// its pulses (0oABCD), Gillham code; None when the pulses are not an
/// altitude (D1 set, or an invalid 100-ft part).
pub fn gillham(code: u16) -> Option<i32> {
    let (a, b, c, d) = ((code >> 9) & 7, (code >> 6) & 7, (code >> 3) & 7, code & 7);
    let bit = |digit: u16, w: u16| (digit & w != 0) as u32;
    if bit(d, 1) == 1 {
        return None;
    }
    // D2 D4 A1 A2 A4 B1 B2 B4, D2 the top bit.
    let gray500 = [bit(d, 2), bit(d, 4), bit(a, 1), bit(a, 2), bit(a, 4), bit(b, 1), bit(b, 2), bit(b, 4)].iter().fold(0u32, |v, &x| (v << 1) | x);
    let gray100 = [bit(c, 1), bit(c, 2), bit(c, 4)].iter().fold(0u32, |v, &x| (v << 1) | x);
    let from_gray = |g: u32| {
        let mut v = g;
        let mut s = g >> 1;
        while s != 0 {
            v ^= s;
            s >>= 1;
        }
        v
    };
    let n = from_gray(gray500) as i32;
    let mut h = from_gray(gray100) as i32;
    if h == 0 || h == 5 || h == 6 {
        return None;
    }
    if h == 7 {
        h = 5;
    }
    if n % 2 == 1 {
        h = 6 - h;
    }
    Some(500 * n + 100 * h - 1300)
}

/// The pulses of a reply (0oABCD) for an altitude in feet (multiple of
/// 100, -1200 or more): the inverse of [`gillham`] (tests and synthesis).
pub fn gillham_code(alt_ft: i32) -> u16 {
    let v = alt_ft + 1300;
    let mut n = v.div_euclid(500);
    let mut h = v.rem_euclid(500) / 100;
    if h == 0 {
        n -= 1;
        h = 5;
    }
    let raw_h = if n % 2 == 1 { 6 - h } else { h };
    let raw_h = if raw_h == 5 { 7 } else { raw_h } as u32;
    let to_gray = |x: u32| x ^ (x >> 1);
    let g5 = to_gray(n as u32);
    let g1 = to_gray(raw_h);
    let gb = |g: u32, k: u32, top: u32| (g >> (top - k)) & 1;
    // g5 bits from the top: D2 D4 A1 A2 A4 B1 B2 B4.
    let (d2, d4, a1, a2, a4, b1, b2, b4) = (gb(g5, 0, 7), gb(g5, 1, 7), gb(g5, 2, 7), gb(g5, 3, 7), gb(g5, 4, 7), gb(g5, 5, 7), gb(g5, 6, 7), gb(g5, 7, 7));
    let (c1, c2, c4) = (gb(g1, 0, 2), gb(g1, 1, 2), gb(g1, 2, 2));
    let a = a4 * 4 + a2 * 2 + a1;
    let b = b4 * 4 + b2 * 2 + b1;
    let c = c4 * 4 + c2 * 2 + c1;
    let d = d4 * 4 + d2 * 2;
    ((a << 9) | (b << 6) | (c << 3) | d) as u16
}

/// A plausible altitude for a dwell (-1000 to 45000 ft).
pub fn plausible_altitude(code: u16) -> Option<i32> {
    gillham(code).filter(|a| (ALT_MIN..=ALT_MAX).contains(a))
}

/// One clean reply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcReply {
    /// Stream seconds of F1.
    pub time: f64,
    /// The four octal digits of the pulses (0oABCD).
    pub code: u16,
    pub ident: bool,
    /// Pulse power over the noise power in the processing band (dB), as
    /// the Mode S frames' level.
    pub level_db: f32,
}

/// A reply found on the magnitude, positions in samples.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    /// Start of F1 (sample time, as the Mode S frame starts).
    pub start: f64,
    /// First and last sample the reply and its quiet stretches cover.
    pub span: (f64, f64),
    pub code: u16,
    pub ident: bool,
    /// Pulse amplitude (magnitude units).
    pub level: f32,
}

/// Thresholds of the detector, relative to the reply's level L (mean of F1
/// and F2) and the noise.
#[derive(Clone, Copy, Debug)]
pub struct AcGate {
    /// F2 / F1 within [1/ratio, ratio].
    pub framing_ratio: f32,
    /// A position is on above `on` x L, off below `off` x L (in between:
    /// not clear, the reply is dropped).
    pub on: f32,
    pub off: f32,
    /// No on pulse above this x L (a stronger overlapping reply).
    pub max: f32,
    /// Between positions and in the quiet stretches: no sample above
    /// `gap` x L, mean below `quiet` x L.
    pub gap: f32,
    pub quiet: f32,
    /// L over the noise rms at least this (amplitude ratio).
    pub snr: f32,
}

impl Default for AcGate {
    fn default() -> Self {
        Self { framing_ratio: 1.41, on: 0.55, off: 0.4, max: 1.45, gap: 0.5, quiet: 0.25, snr: 4.0 }
    }
}

/// Sample before which [`try_reply`] needs history, and after which it
/// needs samples, relative to a candidate peak (in µs).
pub const BEFORE_US: f64 = 3.5;
pub const AFTER_US: f64 = 31.0;

/// Linear interpolation of the magnitude at the fractional sample `q`.
#[inline]
fn at(m: &[f32], q: f64) -> f32 {
    let i = q.floor() as usize;
    let f = (q - i as f64) as f32;
    m[i] * (1.0 - f) + m[i + 1] * f
}

/// Why a candidate is not a clean reply (counters of the test mode).
pub const REJECTS: [&str; 8] = ["framing pulses", "too weak", "pulse between positions", "position not clear", "X on", "stronger pulse", "ident not clear", "not quiet before/after"];

/// Tries a reply whose F1 peaks at sample `n` (a local maximum). `sp`:
/// samples per µs; `win`: the magnitude's window (samples); `sigma`: noise
/// rms. The caller guarantees [`BEFORE_US`] and [`AFTER_US`] of samples.
/// Err: the index in [`REJECTS`].
pub fn try_reply(m: &[f32], n: usize, sp: f64, win: f64, sigma: f32, g: &AcGate) -> Result<Found, usize> {
    let (a, b, c) = (m[n - 1], m[n], m[n + 1]);
    let den = a - 2.0 * b + c;
    let d = if den < 0.0 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 } as f64;
    let p0 = n as f64 + d;
    let step = STEP_US * sp;
    let f1 = at(m, p0);
    let f2 = at(m, p0 + F2_K as f64 * step);
    if f2 * g.framing_ratio < f1 || f2 > f1 * g.framing_ratio {
        return Err(0);
    }
    let l = 0.5 * (f1 + f2);
    if l < g.snr * sigma {
        return Err(1);
    }
    let (on, off, max, gap, quiet) = (g.on * l, g.off * l, g.max * l, g.gap * l, g.quiet * l);
    // Gaps between consecutive positions, F1 to the ident pulse.
    for k in 0..SPI_K {
        if at(m, p0 + (k as f64 + 0.5) * step) > gap {
            return Err(2);
        }
    }
    let mut id13 = 0u32;
    let mut sum = f1 + f2;
    let mut count = 2.0f32;
    for k in 1..F2_K {
        let v = at(m, p0 + k as f64 * step);
        let bit = if v >= on {
            if v > max {
                return Err(5);
            }
            sum += v;
            count += 1.0;
            1
        } else if v <= off {
            0
        } else {
            return Err(3);
        };
        if k == 7 && bit == 1 {
            return Err(4);
        }
        id13 = (id13 << 1) | bit;
    }
    // The ident pulse, and the stretches around it.
    let spi_v = at(m, p0 + SPI_K as f64 * step);
    let ident = if spi_v >= on && spi_v <= max {
        true
    } else if spi_v <= off {
        false
    } else {
        return Err(6);
    };
    // After F2: the two grid positions before the ident pulse are empty.
    for k in F2_K + 1..SPI_K {
        if at(m, p0 + k as f64 * step) > off {
            return Err(7);
        }
    }
    let spi_p = p0 + SPI_K as f64 * step;
    let stretches = [(p0 - 3.0 * sp, p0 - 0.85 * sp), (spi_p + 0.85 * sp, spi_p + 2.5 * sp)];
    for (s, e) in stretches {
        let (i0, i1) = (s.ceil() as usize, e.floor() as usize);
        let mut mx = 0.0f32;
        let mut acc = 0.0f32;
        for &v in &m[i0..=i1] {
            mx = mx.max(v);
            acc += v;
        }
        if mx > gap || acc / (i1 + 1 - i0) as f32 > quiet {
            return Err(7);
        }
    }
    // Interpolated peaks of a 0.45 µs pulse seen through a 0.5 µs window:
    // the level is scaled to that of a full pulse (as the Mode S frames').
    let level = sum / count / (PULSE_US * sp / win).min(1.0) as f32;
    let start = p0 + 0.5 - 0.5 * win - 0.5 * PULSE_US * sp;
    Ok(Found { start, span: (p0 - 3.0 * sp, spi_p + 2.5 * sp), code: id13_squawk(id13), ident, level })
}

/// The altitude a dwell reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DwellAlt {
    /// No altitude replies counted.
    Unknown,
    /// Altitude replies without altitude (0000).
    Empty,
    Ft(i32),
}

/// A dwell with its code told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DwellSummary {
    pub code: u16,
    pub altitude: DwellAlt,
    pub ident: bool,
    pub replies: u32,
    pub first: f64,
    pub last: f64,
    pub level_db: f32,
}

/// What the Mode S table says about a dwell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The dwell is a Mode S aircraft: dropped.
    ModeS,
    /// Nothing could be compared with an aircraft of the same level: no
    /// row from this dwell.
    HeldBack,
    Free,
}

/// A Mode A/C aircraft (a row once `shown`).
#[derive(Clone, Debug, PartialEq)]
pub struct AcRow {
    /// Stable identifier of the row.
    pub id: u32,
    pub code: u16,
    pub altitude_ft: Option<i32>,
    /// The last altitude replies were empty (0000).
    pub alt_empty: bool,
    pub ident: bool,
    pub replies: u32,
    /// First and last reply (stream seconds).
    pub first: f64,
    pub last: f64,
    pub level_db: f32,
    pub shown: bool,
    first_dwell: f64,
}

struct Dwell {
    first: f64,
    level_sum: f32,
    replies: Vec<AcReply>,
}

impl Dwell {
    fn level(&self) -> f32 {
        self.level_sum / self.replies.len() as f32
    }
}

/// Outcome of the grouping of one dwell (tests).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DwellOutcome {
    /// No value seen 3 times.
    Nothing,
    Undetermined,
    Told(DwellSummary),
}

/// Groups a dwell's replies: values seen at least [`MIN_COUNT`] times, the
/// code and the altitude told apart.
pub fn summarise(replies: &[AcReply]) -> DwellOutcome {
    let mut values: Vec<(u16, u32, u32)> = Vec::new();
    for r in replies {
        match values.iter_mut().find(|v| v.0 == r.code) {
            Some(v) => {
                v.1 += 1;
                v.2 += r.ident as u32;
            }
            None => values.push((r.code, 1, r.ident as u32)),
        }
    }
    values.retain(|v| v.1 >= MIN_COUNT);
    if values.is_empty() {
        return DwellOutcome::Nothing;
    }
    let codes: Vec<&(u16, u32, u32)> = values.iter().filter(|v| v.0 != 0 && plausible_altitude(v.0).is_none()).collect();
    let alts: Vec<i32> = values.iter().filter_map(|v| plausible_altitude(v.0)).collect();
    let empty = values.iter().any(|v| v.0 == 0);
    if codes.len() != 1 || alts.len() + empty as usize > 1 {
        return DwellOutcome::Undetermined;
    }
    let c = codes[0];
    let altitude = match (alts.first(), empty) {
        (Some(&a), _) => DwellAlt::Ft(a),
        (None, true) => DwellAlt::Empty,
        (None, false) => DwellAlt::Unknown,
    };
    let level_db = replies.iter().map(|r| r.level_db).sum::<f32>() / replies.len() as f32;
    DwellOutcome::Told(DwellSummary {
        code: c.0,
        altitude,
        ident: c.2 >= 2,
        replies: replies.len() as u32,
        first: replies.iter().map(|r| r.time).fold(f64::MAX, f64::min),
        last: replies.iter().map(|r| r.time).fold(f64::MIN, f64::max),
        level_db,
    })
}

/// Counters of the Mode A/C side.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcStats {
    pub clean: u64,
    /// Dwells dropped as a Mode S aircraft, undetermined, held back.
    pub dropped: u64,
    pub undetermined: u64,
    pub held: u64,
}

/// Dwells and rows.
#[derive(Default)]
pub struct AcTracker {
    open: Vec<Dwell>,
    rows: Vec<AcRow>,
    next_id: u32,
    pub stats: AcStats,
}

impl AcTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// The rows (candidates included: see [`AcRow::shown`]).
    pub fn rows(&self) -> &[AcRow] {
        &self.rows
    }

    /// A clean reply (in time order).
    pub fn push(&mut self, r: AcReply) {
        self.stats.clean += 1;
        let best = self
            .open
            .iter_mut()
            .filter(|d| r.time - d.first <= DWELL_S && (d.level() - r.level_db).abs() <= DWELL_DB)
            .min_by(|a, b| (a.level() - r.level_db).abs().total_cmp(&(b.level() - r.level_db).abs()));
        match best {
            Some(d) => {
                d.level_sum += r.level_db;
                d.replies.push(r);
            }
            None => self.open.push(Dwell { first: r.time, level_sum: r.level_db, replies: vec![r] }),
        }
    }

    /// Closes the dwells that ended before `now` (stream seconds reached by
    /// the detector), judges them with `judge` and updates the rows; then
    /// the rows' expiry.
    pub fn close(&mut self, now: f64, judge: &mut dyn FnMut(&DwellSummary) -> Verdict) {
        let mut k = 0;
        while k < self.open.len() {
            if now - self.open[k].first > DWELL_S {
                let d = self.open.remove(k);
                match summarise(&d.replies) {
                    DwellOutcome::Nothing => {}
                    DwellOutcome::Undetermined => self.stats.undetermined += 1,
                    DwellOutcome::Told(s) => match judge(&s) {
                        Verdict::ModeS => self.stats.dropped += 1,
                        Verdict::HeldBack => self.stats.held += 1,
                        Verdict::Free => self.add_dwell(&s),
                    },
                }
            } else {
                k += 1;
            }
        }
        self.rows.retain(|r| now - r.last <= ROW_EXPIRY_S && (r.shown || now - r.first_dwell <= CONFIRM_MAX_S));
    }

    /// A dwell free of Mode S aircraft: continues a row or starts a candidate.
    pub fn add_dwell(&mut self, s: &DwellSummary) {
        // Candidates too old to be confirmed go first.
        self.rows.retain(|r| r.shown || s.first - r.first_dwell <= CONFIRM_MAX_S);
        let pos = self.rows.iter().position(|r| {
            r.code == s.code
                && match (r.altitude_ft, s.altitude) {
                    (Some(a), DwellAlt::Ft(b)) => (a - b).abs() <= 500,
                    _ => (r.level_db - s.level_db).abs() <= 6.0,
                }
        });
        match pos {
            Some(i) => {
                let r = &mut self.rows[i];
                if !r.shown && s.first - r.first_dwell >= CONFIRM_MIN_S {
                    r.shown = true;
                }
                match s.altitude {
                    DwellAlt::Ft(a) => {
                        r.altitude_ft = Some(a);
                        r.alt_empty = false;
                    }
                    DwellAlt::Empty => {
                        r.altitude_ft = None;
                        r.alt_empty = true;
                    }
                    DwellAlt::Unknown => {}
                }
                r.ident = s.ident;
                r.replies += s.replies;
                r.last = r.last.max(s.last);
                r.level_db = s.level_db;
            }
            None => {
                self.next_id += 1;
                self.rows.push(AcRow {
                    id: self.next_id,
                    code: s.code,
                    altitude_ft: if let DwellAlt::Ft(a) = s.altitude { Some(a) } else { None },
                    alt_empty: s.altitude == DwellAlt::Empty,
                    ident: s.ident,
                    replies: s.replies,
                    first: s.first,
                    last: s.last,
                    level_db: s.level_db,
                    shown: false,
                    first_dwell: s.first,
                });
            }
        }
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gillham_altitudes() {
        for alt in [-1000, 0, 2300, 6500, 36000, 12000, 100, -1200, 45000] {
            let c = gillham_code(alt);
            assert_eq!(gillham(c), Some(alt), "{alt} ft -> {c:04o}");
        }
        assert_eq!(gillham_code(2300), 0o0110);
        assert_eq!(gillham_code(36000), 0o5724);
        assert_eq!(gillham_code(6500), 0o4020);
        // Not altitudes: D1 set, 100-ft parts 0, 5 and 6.
        assert_eq!(gillham(0o0001), None, "D1");
        assert_eq!(gillham(0o7000), None, "C = 0");
        assert_eq!(gillham(0o7700), None, "C = 0");
        assert_eq!(gillham(0o0070), None, "100-ft part 5");
        assert_eq!(gillham(0o0050), None, "100-ft part 6");
        assert_eq!(gillham(0o2345), None, "D1 set");
        assert_eq!(gillham(0o0000), None);
    }

    fn reply(t: f64, code: u16, ident: bool, db: f32) -> AcReply {
        AcReply { time: t, code, ident, level_db: db }
    }

    fn dwell(t: f64, values: &[(u16, usize)], ident: usize, db: f32) -> Vec<AcReply> {
        let mut v = Vec::new();
        let mut k = 0;
        for &(c, n) in values {
            for i in 0..n {
                v.push(reply(t + 0.004 * k as f64, c, i < ident && plausible_altitude(c).is_none() && c != 0, db));
                k += 1;
            }
        }
        v
    }

    #[test]
    fn dwell_rules() {
        // Three replies make a value; two do not.
        assert_eq!(summarise(&dwell(0.0, &[(0o7000, 2)], 0, 20.0)), DwellOutcome::Nothing);
        match summarise(&dwell(0.0, &[(0o7000, 3), (gillham_code(2300), 3)], 2, 20.0)) {
            DwellOutcome::Told(s) => {
                assert_eq!(s.code, 0o7000);
                assert_eq!(s.altitude, DwellAlt::Ft(2300));
                assert!(s.ident);
            }
            o => panic!("{o:?}"),
        }
        // Lone code: no altitude; code with 0000: empty altitude.
        assert!(matches!(summarise(&dwell(0.0, &[(0o7700, 4)], 0, 20.0)), DwellOutcome::Told(DwellSummary { altitude: DwellAlt::Unknown, .. })));
        assert!(matches!(summarise(&dwell(0.0, &[(0o7700, 4), (0, 3)], 0, 20.0)), DwellOutcome::Told(DwellSummary { altitude: DwellAlt::Empty, .. })));
        // Undetermined: two plausible altitudes, a lone altitude.
        assert_eq!(summarise(&dwell(0.0, &[(gillham_code(2300), 3), (gillham_code(6500), 3)], 0, 20.0)), DwellOutcome::Undetermined);
        assert_eq!(summarise(&dwell(0.0, &[(gillham_code(2300), 5)], 0, 20.0)), DwellOutcome::Undetermined);
        // Ident needs two code replies with the pulse.
        match summarise(&dwell(0.0, &[(0o7000, 3)], 1, 20.0)) {
            DwellOutcome::Told(s) => assert!(!s.ident),
            o => panic!("{o:?}"),
        }
    }

    fn feed(t: &mut AcTracker, replies: Vec<AcReply>, judge: &mut dyn FnMut(&DwellSummary) -> Verdict) {
        let end = replies.last().map(|r| r.time).unwrap_or(0.0);
        for r in replies {
            t.push(r);
        }
        t.close(end + 0.2, judge);
    }

    #[test]
    fn rows_from_dwells() {
        let mut t = AcTracker::new();
        let mut free = |_: &DwellSummary| Verdict::Free;
        let alt = gillham_code(2300);
        feed(&mut t, dwell(1.0, &[(0o7000, 3), (alt, 3)], 3, 20.0), &mut free);
        assert_eq!(t.rows().len(), 1);
        assert!(!t.rows()[0].shown, "one dwell: a candidate");
        // A second dwell less than 1 s after the first does not confirm.
        feed(&mut t, dwell(1.5, &[(0o7000, 3), (alt, 3)], 3, 20.0), &mut free);
        assert!(!t.rows()[0].shown);
        feed(&mut t, dwell(5.0, &[(0o7000, 3), (alt, 3)], 0, 20.5), &mut free);
        assert!(t.rows()[0].shown, "second dwell 4 s later");
        assert!(!t.rows()[0].ident, "ident from the last dwell");
        assert_eq!(t.rows()[0].altitude_ft, Some(2300));
        // The same code at another altitude: another aircraft (two at 7000).
        feed(&mut t, dwell(6.0, &[(0o7000, 3), (gillham_code(6500), 3)], 0, 16.0), &mut free);
        assert_eq!(t.rows().len(), 2);
        // Code 7700 with empty altitude replies: a row of its own, continued by level.
        feed(&mut t, dwell(7.0, &[(0o7700, 3), (0, 3)], 0, 18.0), &mut free);
        feed(&mut t, dwell(12.0, &[(0o7700, 3), (0, 3)], 0, 19.0), &mut free);
        let r = t.rows().iter().find(|r| r.code == 0o7700).unwrap();
        assert!(r.shown && r.alt_empty);
        // Expiry: 60 s after the last reply.
        t.close(65.5, &mut free);
        assert!(t.rows().iter().all(|r| r.code != 0o7000 || r.altitude_ft != Some(2300)), "row of 5 s gone at 65.5 s");
        t.close(80.0, &mut free);
        assert!(t.rows().is_empty());
        // A candidate never confirmed within 30 s is dropped.
        let mut t = AcTracker::new();
        feed(&mut t, dwell(1.0, &[(0o1200, 3)], 0, 20.0), &mut free);
        feed(&mut t, dwell(40.0, &[(0o1200, 3)], 0, 20.0), &mut free);
        assert_eq!(t.rows().len(), 1);
        assert!(!t.rows()[0].shown, "40 s after the first dwell: a new candidate");
    }

    #[test]
    fn verdicts_counted() {
        let mut t = AcTracker::new();
        let mut v = Verdict::ModeS;
        let mut judge = |_: &DwellSummary| v;
        feed(&mut t, dwell(1.0, &[(0o2345, 3)], 0, 20.0), &mut judge);
        v = Verdict::HeldBack;
        let mut judge = |_: &DwellSummary| v;
        feed(&mut t, dwell(2.0, &[(0o2345, 3)], 0, 20.0), &mut judge);
        feed(&mut t, dwell(3.0, &[(gillham_code(2300), 3)], 0, 20.0), &mut judge);
        assert!(t.rows().is_empty());
        assert_eq!((t.stats.dropped, t.stats.held, t.stats.undetermined, t.stats.clean), (1, 1, 1, 9));
    }
}
