//! Decision logic of the automatic RF amplifier option ("Consenti ad Auto e
//! alla scansione di provare l'amplificatore RF", off by default; see
//! the README). Pure: the
//! engine measures, this module decides.
//!
//! 1. Safety check before every switch-on: the strongest input seen (this
//!    tuning, and a once-per-session survey of the strongest bands) must be
//!    far below the amplifier's -5 dBm limit, after allowing for the large
//!    uncertainty of converting ADC levels to dBm.
//! 2. Trial at equal LNA/VGA: amp off, then on. Kept on only if the
//!    signal-to-noise ratio improves by at least 2 dB (with a stable signal
//!    as reference), or, without a reference, if the noise floor rises at
//!    least 3 dB less than the amplifier's typical gain (so the receiver's
//!    own noise, not the antenna noise, was limiting).

/// Maximum safe input of the HackRF's RF amplifier, dBm.
pub const AMP_LIMIT_DBM: f32 = -5.0;
/// Rough conversion from the converter to the antenna connector:
/// input dBm ~ AC peak dBFS - LNA - VGA - 8 dB. Board-measured by the
/// architect on one frequency only.
pub const CAL_OFFSET_DB: f32 = 8.0;
/// Uncertainty of that estimate: nominal vs real gain steps (~1 dB per 8),
/// frequency response of the front end (several dB across 1 MHz - 6 GHz),
/// filter and mixer losses, peak vs average of modulated signals, and the
/// single-point calibration. Taken generously.
pub const ESTIMATE_UNCERTAINTY_DB: f32 = 15.0;
/// Margin kept below the limit even after adding the uncertainty.
pub const SAFETY_MARGIN_DB: f32 = 10.0;
/// Real gain of the amplifier measured on the board (6-8 dB, not 11).
pub const AMP_GAIN_TYPICAL_DB: f32 = 7.0;
/// Keep the amplifier when the SNR improves by at least this much.
pub const MIN_IMPROVEMENT_DB: f32 = 2.0;
/// Without a reference signal: keep it when the floor rises by at most
/// `AMP_GAIN_TYPICAL_DB - FLOOR_RULE_DB`.
pub const FLOOR_RULE_DB: f32 = 3.0;
/// Below this converter noise the trial cannot be trusted.
pub const MIN_TRIAL_NOISE_LSB: f32 = 1.0;

/// Estimated input level at the connector, dBm.
pub fn input_dbm(level_dbfs: f32, lna: u8, vga: u8, amp_on: bool) -> f32 {
    level_dbfs - lna as f32 - vga as f32 - if amp_on { AMP_GAIN_TYPICAL_DB } else { 0.0 } - CAL_OFFSET_DB
}

/// Highest estimated input that still allows switching on: the estimate
/// plus its uncertainty must stay `SAFETY_MARGIN_DB` below the limit.
pub fn max_safe_input_dbm() -> f32 {
    AMP_LIMIT_DBM - SAFETY_MARGIN_DB - ESTIMATE_UNCERTAINTY_DB
}

/// Where a level sample was taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// The tuning where the amplifier would be switched on.
    Here,
    /// The once-per-session survey of the FM broadcast band.
    FmBand,
}

/// One look at the converter with the amplifier off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelSample {
    /// Level for the estimate, dBFS: see `window_level`.
    pub level_dbfs: f32,
    pub clip_fraction: f32,
    pub lna: u8,
    pub vga: u8,
    pub site: Site,
}

impl LevelSample {
    pub fn clipped(&self) -> bool {
        // NaN counts as clipped.
        self.clip_fraction != 0.0 || !self.level_dbfs.is_finite()
    }
}

/// Gains for measuring the level again after a clipped measurement at
/// `lna`/`vga`: first the survey gains (LNA 0 / VGA 10), then the minimum
/// (LNA 0 / VGA 0); `None` when already at the minimum, i.e. the level is
/// truly unmeasurable. A clipped reading only gives a lower bound (at
/// LNA 40 / VGA 12 roughly "above -60 dBm"), so it is never used as a level.
/// Allowance for the peaks of the signals on top of the AC RMS (FM and
/// noise mixtures reach ~10 dB; a few strong carriers less).
pub const CREST_ALLOWANCE_DB: f32 = 12.0;
/// Two consecutive measurement windows must agree this well (AC RMS).
pub const WINDOW_AGREEMENT_DB: f32 = 3.0;

/// The level used for the safety estimate from two consecutive windows
/// (AC peak and AC RMS of each, dBFS), or `None` when they disagree (the
/// reading is not stable: measure again, then refuse). It is the higher of
/// the RMS plus the crest allowance and the *smaller* of the two peaks, so a
/// single stray sample (a transient after a retune or gain change, an
/// impulse) cannot move it, while a peak present in both windows still
/// counts in full.
pub fn window_level(w1: (f32, f32), w2: (f32, f32)) -> Option<f32> {
    let ((p1, r1), (p2, r2)) = (w1, w2);
    if !(p1.is_finite() && p2.is_finite() && r1.is_finite() && r2.is_finite()) {
        return None;
    }
    if (r1 - r2).abs() > WINDOW_AGREEMENT_DB {
        return None;
    }
    Some((r1.max(r2) + CREST_ALLOWANCE_DB).max(p1.min(p2)))
}

pub fn lower_gains_for_level(lna: u8, vga: u8) -> Option<(u8, u8)> {
    let total = lna as u32 + vga as u32;
    if total > (LEVEL_GAINS.0 + LEVEL_GAINS.1) as u32 {
        Some(LEVEL_GAINS)
    } else if total > 0 {
        Some((0, 0))
    } else {
        None
    }
}

/// Gains of the level survey and of the first re-measurement.
pub const LEVEL_GAINS: (u8, u8) = (0, 10);

/// Why the amplifier was not tried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NoMeasure,
    /// Clipped even at the minimum gains.
    Unmeasurable(Site),
    /// The estimated level (plus uncertainty and margin) is too close to the limit.
    TooStrong(Site),
    /// Consecutive measurements did not agree (several tries).
    Unstable(Site),
}

impl Refusal {
    /// Short plain reason (second line of the Auto box, scan notes).
    pub fn short(self) -> &'static str {
        match self {
            Refusal::NoMeasure => "no measurement of the strong signals",
            Refusal::Unmeasurable(Site::Here) => "not measurable even at minimum",
            Refusal::Unmeasurable(Site::FmBand) => "FM band not measurable even at minimum",
            Refusal::TooStrong(Site::Here) => "signal too strong close by",
            Refusal::TooStrong(Site::FmBand) => "signal too strong in the FM band",
            Refusal::Unstable(Site::Here) => "level unstable here, measurement uncertain",
            Refusal::Unstable(Site::FmBand) => "level unstable in the FM band",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Safety {
    /// Safe; `margin_db` = how far the worst estimate is below the allowed maximum.
    Pass { worst_dbm: f32, margin_db: f32 },
    /// `reason`: the short plain reason; `detail`: figures for the hover text.
    Fail { reason: Refusal, detail: String },
}

/// Safety verdict from the current tuning and the session survey (all
/// taken with the amplifier off). The engine passes a clipped sample only
/// when it clipped even at the minimum gains: that level is unknown, so it
/// fails.
pub fn safety_check(samples: &[LevelSample]) -> Safety {
    if samples.is_empty() {
        return Safety::Fail { reason: Refusal::NoMeasure, detail: "no measurement of the strong signals".into() };
    }
    let mut worst = f32::MIN;
    let mut worst_site = Site::Here;
    for s in samples {
        if s.clipped() {
            return Safety::Fail {
                reason: Refusal::Unmeasurable(s.site),
                detail: format!(
                    "signal so strong it saturates the converter even at LNA {} / VGA {}: level not measurable",
                    s.lna, s.vga
                ),
            };
        }
        let dbm = input_dbm(s.level_dbfs, s.lna, s.vga, false);
        if dbm > worst {
            worst = dbm;
            worst_site = s.site;
        }
    }
    let allowed = max_safe_input_dbm();
    if worst <= allowed {
        Safety::Pass { worst_dbm: worst, margin_db: allowed - worst }
    } else {
        Safety::Fail {
            reason: Refusal::TooStrong(worst_site),
            detail: format!(
                "strong signal estimated {worst:.0} dBm (±{ESTIMATE_UNCERTAINTY_DB:.0} dB, margin {SAFETY_MARGIN_DB:.0} dB): too close to the limit of {AMP_LIMIT_DBM:.0} dBm"
            ),
        }
    }
}

/// Text of a refusal for the reports ("amplificatore non provato: <short>
/// (<detail>)"); `autologic::amp_short` turns it back into the short form.
pub fn refusal_text(reason: Refusal, detail: &str) -> String {
    format!("{REFUSAL_PREFIX}{} ({detail})", reason.short())
}

pub const REFUSAL_PREFIX: &str = "amplifier not tried: ";

/// Clipping that decides the trial. AutoGain's own rule (any clipped
/// component is an overload) is right for choosing gains, but at low VHF
/// with LNA 40 impulsive noise puts a few components at the rails in almost
/// every probe (a probe holds 131 072 components; "a few" is ~1e-5), with
/// the amplifier off as well as on. So the trial calls it saturation only
/// when it is meaningful in itself (at least 1 component in 1000), or when
/// it is well above impulse level and clearly more than with the amplifier
/// off (at least 1e-4 and 4 times the off value).
pub const SATURATED_CLIP_FRACTION: f32 = 1e-3;
pub const CLIP_RISE_MIN_FRACTION: f32 = 1e-4;
pub const CLIP_RISE_FACTOR: f32 = 4.0;

pub fn amp_saturates(clip_off: f32, clip_on: f32) -> bool {
    if !clip_on.is_finite() {
        return true;
    }
    clip_on >= SATURATED_CLIP_FRACTION || (clip_on >= CLIP_RISE_MIN_FRACTION && clip_on > CLIP_RISE_FACTOR * clip_off.max(0.0))
}

/// One measurement of the trial (same LNA/VGA for both).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrialMeasure {
    pub floor_dbfs: f32,
    pub noise_lsb: f32,
    /// Fraction of components at the converter's rails.
    pub clip_fraction: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AmpVerdict {
    pub keep_on: bool,
    /// Measured (with reference) or estimated (floor rule) SNR change, dB.
    pub snr_change_db: f32,
    pub floor_rise_db: f32,
    /// True when a reference signal was used.
    pub with_reference: bool,
    /// Italian text for the user.
    pub text: String,
}

/// One look at the listened channel in the trial (each state at the gains
/// Auto would end with in that state).
#[derive(Clone, Debug, PartialEq)]
pub struct ChanMeas {
    /// Mean power per bin in the channel and of the noise right beside it
    /// (a few channel widths each side, signal excluded), dBFS per bin.
    pub channel_dbfs: f32,
    pub noise_dbfs: f32,
    pub snr_db: f32,
    /// LNA + VGA, dB (nominal).
    pub gain_db: f32,
    pub amp: bool,
    pub clip_fraction: f32,
    pub noise_lsb: f32,
    /// Levels at the band's reference carriers (same bins in every look).
    pub carriers_db: Vec<f32>,
}

/// A transmission is in the channel when its S/N is at least this in both
/// looks of a pair: the S/N change is then measured directly.
pub const CHANNEL_SIGNAL_SNR_DB: f32 = 6.0;

/// How a pair's change was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelMethod {
    /// S/N of the transmission in the channel, both states.
    Direct,
    /// Rise of the external carriers of the band against the rise of the
    /// noise right beside the channel (no transmission in the channel).
    Local,
}

/// S/N change of one pair (on minus off), if it can be measured.
pub fn channel_change(off: &ChanMeas, on: &ChanMeas) -> Option<(f32, ChannelMethod)> {
    if off.snr_db >= CHANNEL_SIGNAL_SNR_DB && on.snr_db >= CHANNEL_SIGNAL_SNR_DB {
        return Some((on.snr_db - off.snr_db, ChannelMethod::Direct));
    }
    // External carriers: those that rise once the nominal gain change is
    // taken out (receiver lines do not rise with the amplifier).
    let dg = on.gain_db - off.gain_db;
    let mut rises: Vec<f32> = off
        .carriers_db
        .iter()
        .zip(&on.carriers_db)
        .map(|(a, b)| b - a)
        .filter(|r| r - dg >= MIN_CARRIER_RISE_DB)
        .collect();
    if rises.len() < MIN_CARRIERS {
        return None;
    }
    let signal_rise = median(&mut rises);
    let noise_rise = on.noise_dbfs - off.noise_dbfs;
    Some((signal_rise - noise_rise, ChannelMethod::Local))
}

/// Amplifier gain assumed by the noise-only estimate, dB: deliberately low.
/// Board, 2026-12-05, external carriers, input-referred: 167-175 MHz +10.0
/// to +14.9 dB over some 600 looks (one single look at 173.461 read +5.3 and
/// is taken as an outlier); 1563-1567 MHz +8.2 dB (scan trial, equal gains:
/// carriers +2 dB S/N over a +6.2 dB floor). The lowest repeated figure,
/// 8 dB, is used for every band.
pub const ASSUMED_AMP_GAIN_DB: f32 = 8.0;
/// The input-referred noise rise must stay this far below the assumed gain.
/// Same bar as `MIN_IMPROVEMENT_DB`: with 3 dB the decision at 1575 MHz sat
/// exactly on the threshold (rises of 4.6-5.2 dB against 8 dB assumed) and
/// flipped between runs.
pub const NOISE_ONLY_MARGIN_DB: f32 = 2.0;
/// A rise below this is "negative beyond measurement error" (nominal gain
/// steps are good to about 1 dB).
pub const NOISE_RISE_FLOOR_DB: f32 = -1.0;

/// Input-referred rise of the noise beside the channel: what the amplifier
/// adds at the input, the nominal LNA/VGA change taken out.
pub fn input_noise_rise(off: &ChanMeas, on: &ChanMeas) -> f32 {
    (on.noise_dbfs - on.gain_db) - (off.noise_dbfs - off.gain_db)
}

/// Noise-only fallback (no transmission and no external carrier in any
/// pair): where the receiver's own noise is clearly the limit, the noise at
/// the input rises much less than the amplifier's gain, and the signal of a
/// station would rise by the gain. On only if the three rises agree within
/// `PAIR_AGREEMENT_DB`, none is negative beyond error, and the median is at
/// least `NOISE_ONLY_MARGIN_DB` below `ASSUMED_AMP_GAIN_DB`; the estimated
/// improvement is that difference.
fn noise_only(pairs: &[(ChanMeas, ChanMeas)]) -> AmpVerdict {
    let off_v = |text: String| AmpVerdict { keep_on: false, snr_change_db: f32::NAN, floor_rise_db: f32::NAN, with_reference: false, text };
    let mut rises: Vec<f32> = pairs.iter().map(|(a, b)| input_noise_rise(a, b)).collect();
    let listed = fmt_db_list(&rises);
    let spread = rises.iter().copied().fold(f32::MIN, f32::max) - rises.iter().copied().fold(f32::MAX, f32::min);
    let rise = median(&mut rises);
    let low = rises.iter().copied().fold(f32::MAX, f32::min);
    let delta = ASSUMED_AMP_GAIN_DB - rise;
    if !spread.is_finite() || spread > PAIR_AGREEMENT_DB || low < NOISE_RISE_FLOOR_DB || delta < NOISE_ONLY_MARGIN_DB {
        return off_v(format!(
            "left as it was: trial not conclusive (no signal in the channel and no carrier; noise at the input {listed} dB)"
        ));
    }
    AmpVerdict {
        keep_on: true,
        snr_change_db: delta,
        floor_rise_db: rise,
        with_reference: false,
        text: format!(
            "amplifier on: {delta:+.0} dB of signal-to-noise ratio (estimate from the noise: noise at the input {listed} dB against a cautious gain of {ASSUMED_AMP_GAIN_DB:.0} dB)"
        ),
    }
}
/// Decision from interleaved off/on looks at the listened channel. The
/// amplifier is kept on only when every pair could be measured, the pairs
/// agree within `PAIR_AGREEMENT_DB` and the median gains at least
/// `MIN_IMPROVEMENT_DB`; when the evidence is not conclusive it is left as it
/// was ("prova non affidabile").
pub fn decide_channel(pairs: &[(ChanMeas, ChanMeas)]) -> AmpVerdict {
    let off_v = |text: String| AmpVerdict { keep_on: false, snr_change_db: f32::NAN, floor_rise_db: f32::NAN, with_reference: false, text };
    if pairs.len() < TRIAL_PAIRS {
        return off_v(format!("left as it was: trial not reliable (only {} comparisons of {TRIAL_PAIRS})", pairs.len()));
    }
    for (off, on) in pairs {
        if amp_saturates(off.clip_fraction, on.clip_fraction) {
            return off_v(format!(
                "left off: with the amplifier the converter saturates ({:.2}% of samples at the limit, {:.2}% without)",
                on.clip_fraction * 100.0,
                off.clip_fraction * 100.0
            ));
        }
        if off.noise_lsb.is_nan() || off.noise_lsb < MIN_TRIAL_NOISE_LSB {
            return off_v(format!("left as it was: trial not reliable (noise at the converter {:.1} LSB)", off.noise_lsb));
        }
    }
    let ch: Vec<Option<(f32, ChannelMethod)>> = pairs.iter().map(|(a, b)| channel_change(a, b)).collect();
    if ch.iter().all(|c| c.is_none()) {
        // Neither a transmission nor an external carrier in any pair: the
        // conservative noise-only estimate.
        return noise_only(pairs);
    }
    if ch.iter().any(|c| c.is_none()) {
        return off_v("left as it was: trial not reliable (only part of the comparisons measurable)".into());
    }
    let mut deltas: Vec<f32> = ch.iter().flatten().map(|c| c.0).collect();
    let direct = ch.iter().flatten().filter(|c| c.1 == ChannelMethod::Direct).count();
    let listed = fmt_db_list(&deltas);
    let spread = deltas.iter().copied().fold(f32::MIN, f32::max) - deltas.iter().copied().fold(f32::MAX, f32::min);
    if !spread.is_finite() || spread > PAIR_AGREEMENT_DB {
        return off_v(format!("left as it was: trial not reliable (the {} comparisons do not agree: {listed} dB)", pairs.len()));
    }
    let delta = median(&mut deltas);
    let keep = delta >= MIN_IMPROVEMENT_DB;
    let how = match direct {
        0 => "in the channel, estimate from the nearby noise".to_string(),
        d if d == pairs.len() => "in the channel, with the transmission".to_string(),
        d => format!("in the channel, {d} comparisons of {} with the transmission", pairs.len()),
    };
    let tail = format!(" ({how}; {} comparisons: {listed} dB)", pairs.len());
    let text = if keep {
        format!("amplifier on: {delta:+.0} dB of signal-to-noise ratio{tail}")
    } else if delta < -0.5 {
        format!("left off: here it worsens by {:.0} dB{tail}", -delta)
    } else {
        format!("left off: no useful advantage ({delta:+.0} dB){tail}")
    };
    AmpVerdict { keep_on: keep, snr_change_db: delta, floor_rise_db: f32::NAN, with_reference: direct > 0, text }
}
/// The survey is cached for the session only when complete and unclipped
/// (a clipped sample means the minimum gains were reached and still
/// clipped: worth measuring again next time).
pub fn survey_cacheable(samples: &[LevelSample], expected: usize) -> bool {
    // A refusal is never cached: only a complete survey that passes on its own.
    samples.len() == expected && samples.iter().all(|s| !s.clipped()) && matches!(safety_check(samples), Safety::Pass { .. })
}

/// Off/on pairs of the trial: interleaved off, on, off, on ... and decided
/// on the median, never on a single comparison.
pub const TRIAL_PAIRS: usize = 3;
/// The pairs must agree within this (dB of S/N change), or the trial is
/// "non affidabile" and the amplifier stays off.
pub const PAIR_AGREEMENT_DB: f32 = 3.0;
/// External carriers used as the reference: at least this far over the
/// floor with the amplifier off ...
pub const CARRIER_MIN_SNR_DB: f32 = 12.0;
/// ... at most this many, the strongest, at least this many bins apart ...
pub const MAX_CARRIERS: usize = 8;
pub const CARRIER_SEPARATION_BINS: usize = 8;
/// ... and only those that rise with the amplifier on: the receiver's own
/// lines (generated after the amplifier) do not, and must not count.
pub const MIN_CARRIER_RISE_DB: f32 = 0.5;
pub const MIN_CARRIERS: usize = 2;

/// Strongest local maxima at least `CARRIER_MIN_SNR_DB` over `floor`
/// (bins of an averaged spectrum), separated by `CARRIER_SEPARATION_BINS`.
pub fn pick_carriers(db: &[f32], floor: f32) -> Vec<usize> {
    let mut cand: Vec<usize> = (1..db.len().saturating_sub(1))
        .filter(|&i| db[i] >= floor + CARRIER_MIN_SNR_DB && db[i] >= db[i - 1] && db[i] >= db[i + 1])
        .collect();
    cand.sort_by(|&a, &b| db[b].total_cmp(&db[a]));
    let mut out: Vec<usize> = Vec::with_capacity(MAX_CARRIERS);
    for i in cand {
        if out.iter().all(|&j| i.abs_diff(j) >= CARRIER_SEPARATION_BINS) {
            out.push(i);
            if out.len() == MAX_CARRIERS {
                break;
            }
        }
    }
    out
}

/// Level at a carrier bin (the highest of it and its two neighbours).
pub fn carrier_level(db: &[f32], i: usize) -> f32 {
    let a = i.saturating_sub(1);
    let b = (i + 1).min(db.len().saturating_sub(1));
    db[a..=b].iter().copied().fold(f32::MIN, f32::max)
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n == 0 {
        f32::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Median rise of the carriers that rose with the amplifier on, if at least
/// `MIN_CARRIERS` did.
pub fn carrier_gain(off: &[f32], on: &[f32]) -> Option<f32> {
    let mut rises: Vec<f32> = off.iter().zip(on).map(|(a, b)| b - a).filter(|r| *r >= MIN_CARRIER_RISE_DB).collect();
    (rises.len() >= MIN_CARRIERS).then(|| median(&mut rises))
}

/// One off/on pair of the trial (same LNA/VGA, same bins).
#[derive(Clone, Debug, PartialEq)]
pub struct TrialPair {
    pub off: TrialMeasure,
    pub on: TrialMeasure,
    /// Levels at the reference carriers (same bins in both states), dBFS.
    pub carriers_off: Vec<f32>,
    pub carriers_on: Vec<f32>,
}

/// S/N change of one pair, dB, and whether carriers were the reference.
pub fn pair_change(p: &TrialPair) -> (f32, bool) {
    let floor_rise = p.on.floor_dbfs - p.off.floor_dbfs;
    match carrier_gain(&p.carriers_off, &p.carriers_on) {
        Some(g) => (g - floor_rise, true),
        // No external carrier: the signal is assumed to rise by the
        // amplifier's typical gain.
        None => (AMP_GAIN_TYPICAL_DB - floor_rise, false),
    }
}

fn fmt_db_list(v: &[f32]) -> String {
    v.iter().map(|d| format!("{d:+.1}")).collect::<Vec<_>>().join(", ")
}

/// Decision from the interleaved pairs: the same every time for the same
/// conditions. Off unless every pair could be measured, they agree within
/// `PAIR_AGREEMENT_DB`, and the median meets the rule.
pub fn decide_series(pairs: &[TrialPair]) -> AmpVerdict {
    let off_v = |text: String| AmpVerdict { keep_on: false, snr_change_db: f32::NAN, floor_rise_db: f32::NAN, with_reference: false, text };
    if pairs.len() < TRIAL_PAIRS {
        return off_v(format!("left off: trial not reliable (only {} comparisons of {TRIAL_PAIRS})", pairs.len()));
    }
    for p in pairs {
        if amp_saturates(p.off.clip_fraction, p.on.clip_fraction) {
            return off_v(format!(
                "left off: with the amplifier the converter saturates ({:.2}% of samples at the limit, {:.2}% without)",
                p.on.clip_fraction * 100.0,
                p.off.clip_fraction * 100.0
            ));
        }
        if p.off.noise_lsb.is_nan() || p.off.noise_lsb < MIN_TRIAL_NOISE_LSB {
            return off_v(format!("left off: trial not reliable (noise at the converter {:.1} LSB)", p.off.noise_lsb));
        }
    }
    let ch: Vec<(f32, bool)> = pairs.iter().map(pair_change).collect();
    // The same rule for every pair: carriers only if every pair had them.
    let refd = ch.iter().all(|c| c.1);
    let mut deltas: Vec<f32> = if refd {
        ch.iter().map(|c| c.0).collect()
    } else {
        pairs.iter().map(|p| AMP_GAIN_TYPICAL_DB - (p.on.floor_dbfs - p.off.floor_dbfs)).collect()
    };
    let listed = fmt_db_list(&deltas);
    let mut rises: Vec<f32> = pairs.iter().map(|p| p.on.floor_dbfs - p.off.floor_dbfs).collect();
    let floor_rise = median(&mut rises);
    let spread = deltas.iter().copied().fold(f32::MIN, f32::max) - deltas.iter().copied().fold(f32::MAX, f32::min);
    if !spread.is_finite() || spread > PAIR_AGREEMENT_DB {
        return off_v(format!("left off: trial not reliable (the {} comparisons do not agree: {listed} dB)", pairs.len()));
    }
    let delta = median(&mut deltas);
    let keep = if refd { delta >= MIN_IMPROVEMENT_DB } else { floor_rise <= AMP_GAIN_TYPICAL_DB - FLOOR_RULE_DB };
    let how = if refd { "with reference carriers" } else { "estimate from the noise" };
    let tail = format!(" ({how}; {} comparisons: {listed} dB; noise floor {floor_rise:+.1} dB)", pairs.len());
    let text = if keep {
        format!("amplifier on: {delta:+.0} dB of signal-to-noise ratio{tail}")
    } else if delta < -0.5 {
        format!("left off: here it worsens by {:.0} dB{tail}", -delta)
    } else {
        format!("left off: no useful advantage ({delta:+.0} dB){tail}")
    };
    AmpVerdict { keep_on: keep, snr_change_db: delta, floor_rise_db: floor_rise, with_reference: refd, text }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn m(floor: f32, noise: f32) -> TrialMeasure {
        TrialMeasure { floor_dbfs: floor, noise_lsb: noise, clip_fraction: 0.0 }
    }

    /// Three identical pairs: floor `off` -> `on`, two carriers rising `rise`
    /// (`None`: no carriers).
    fn pairs(off: f32, on: f32, noise: f32, rise: Option<f32>) -> Vec<TrialPair> {
        let (co, cn) = match rise {
            Some(r) => (vec![-50.0, -55.0], vec![-50.0 + r, -55.0 + r]),
            None => (Vec::new(), Vec::new()),
        };
        (0..TRIAL_PAIRS).map(|_| TrialPair { off: m(off, noise), on: m(on, noise), carriers_off: co.clone(), carriers_on: cn.clone() }).collect()
    }

    #[test]
    fn safety_threshold_is_conservative() {
        assert_eq!(max_safe_input_dbm(), -30.0);
        // FM broadcast at this site: ~-50 dBm. AC peak -12 dBFS at LNA 24 / VGA 6
        // -> -12 - 30 - 8 = -50 dBm: passes with 20 dB to spare.
        match safety_check(&[LevelSample { level_dbfs: -12.0, clip_fraction: 0.0, lna: 24, vga: 6, site: Site::Here }]) {
            Safety::Pass { worst_dbm, margin_db } => {
                assert_eq!(worst_dbm, -50.0);
                assert_eq!(margin_db, 20.0);
            }
            f => panic!("{f:?}"),
        }
        // -20 dBm estimated: refused (it could be -5 within the uncertainty).
        assert!(matches!(safety_check(&[LevelSample { level_dbfs: -12.0, clip_fraction: 0.0, lna: 0, vga: 0, site: Site::Here }]), Safety::Fail { .. }));
        // Clipped: unknown level, refused.
        assert!(matches!(safety_check(&[LevelSample { level_dbfs: 0.0, clip_fraction: 1e-4, lna: 0, vga: 10, site: Site::Here }]), Safety::Fail { .. }));
        assert!(matches!(safety_check(&[]), Safety::Fail { .. }));
        // The worst sample decides.
        let s = [
            LevelSample { level_dbfs: -30.0, clip_fraction: 0.0, lna: 40, vga: 10, site: Site::Here },
            LevelSample { level_dbfs: -10.0, clip_fraction: 0.0, lna: 8, vga: 0, site: Site::Here },
        ];
        assert!(matches!(safety_check(&s), Safety::Fail { .. }), "-26 dBm is over -30");
    }

    /// Board ground truth (architect's hand measurements).
    #[test]
    fn ground_truth_cases() {
        // 173.825 MHz tonight: floor +4.5 dB, carriers +2.5 dB -> -2 dB: off.
        let v = decide_series(&pairs(-80.0, -75.5, 2.0, Some(2.5)));
        assert!(!v.keep_on && v.with_reference, "{}", v.text);
        assert!(v.text.contains("worsens by 2 dB"), "{}", v.text);
        // 113-176 MHz, floor +12 dB without carriers: off.
        assert!(!decide_series(&pairs(-80.0, -68.0, 2.0, None)).keep_on);
        // 390-470 / 868 MHz: neutral -> off under the 2 dB rule.
        let v = decide_series(&pairs(-80.0, -73.0, 2.0, Some(8.0)));
        assert!(!v.keep_on && v.text.contains("no useful advantage"), "{}", v.text);
        // ~1575 MHz: floor +2 dB, carriers +7 (or none: receiver noise
        // dominates, estimated +5): on.
        let v = decide_series(&pairs(-80.0, -78.0, 1.6, Some(7.0)));
        assert!(v.keep_on && v.text.starts_with("amplifier on: +5 dB"), "{}", v.text);
        let v = decide_series(&pairs(-80.0, -78.0, 1.6, None));
        assert!(v.keep_on && !v.with_reference && (v.snr_change_db - 5.0).abs() < 1e-6, "{}", v.text);
    }

    /// The decision never comes from a single comparison, and pairs that
    /// disagree (one noisy floor reading) give "not reliable", off.
    #[test]
    fn interleaved_pairs_must_agree() {
        assert!(!decide_series(&pairs(-80.0, -78.0, 2.0, None)[..2]).keep_on, "two pairs are not enough");
        // Tonight's three runs as one series: +8, -0, -4 dB.
        let mut p = pairs(-80.0, -79.0, 2.0, None);
        p[1].on.floor_dbfs = -73.0;
        p[2].on.floor_dbfs = -69.0;
        let v = decide_series(&p);
        assert!(!v.keep_on && v.text.contains("not reliable") && v.text.contains("+6.0, +0.0, -4.0"), "{}", v.text);
        // Within 3 dB: decided on the median.
        let mut p = pairs(-80.0, -78.0, 2.0, None);
        p[0].on.floor_dbfs = -79.0;
        p[2].on.floor_dbfs = -77.0;
        let v = decide_series(&p);
        assert!(v.keep_on && (v.snr_change_db - 5.0).abs() < 1e-6, "{}", v.text);
        // Receiver lines that do not rise are not carriers.
        let mut p = pairs(-80.0, -78.0, 2.0, Some(7.0));
        for x in &mut p {
            x.carriers_on = x.carriers_off.clone();
        }
        assert!(!decide_series(&p).with_reference);
        assert_eq!(carrier_gain(&[-50.0, -60.0, -40.0], &[-47.0, -60.1, -36.0]), Some(3.5));
        assert_eq!(carrier_gain(&[-50.0], &[-40.0]), None);
    }

    fn cm(snr: f32, noise: f32, gain: f32, amp: bool, carriers: &[f32]) -> ChanMeas {
        ChanMeas {
            channel_dbfs: noise + snr,
            noise_dbfs: noise,
            snr_db: snr,
            gain_db: gain,
            amp,
            clip_fraction: 0.0,
            noise_lsb: 2.0,
            carriers_db: carriers.to_vec(),
        }
    }

    /// Internal noise around the channel that the amplifier does not raise:
    /// the transmission gains several dB of S/N, measured directly; or, with
    /// no transmission, from the carriers' rise against the local noise.
    #[test]
    fn channel_trial_measures_what_is_heard() {
        // Transmission present: S/N 12 dB off, 17 dB on (on at lower gains).
        let p: Vec<_> = (0..3).map(|i| (cm(12.0 + i as f32 * 0.3, -70.0, 48.0, false, &[]), cm(17.0, -71.0, 40.0, true, &[]))).collect();
        let v = decide_channel(&p);
        assert!(v.keep_on && v.text.contains("with the transmission"), "{}", v.text);
        // No transmission: carriers +3 dB in dBFS with VGA 8 dB lower (= +11
        // input-referred, external), local noise +1 dB (internal): +2 dB.
        let p: Vec<_> = (0..3)
            .map(|_| (cm(0.0, -70.0, 48.0, false, &[-40.0, -45.0, -50.0]), cm(0.0, -69.0, 40.0, true, &[-37.0, -42.0, -58.0])))
            .collect();
        let v = decide_channel(&p);
        assert!(v.keep_on && v.text.contains("estimate from the nearby noise"), "{}", v.text);
        // The third "carrier" fell by 8 dB in dBFS = the gain change: internal, ignored.
        assert_eq!(channel_change(&p[0].0, &p[0].1), Some((2.0, ChannelMethod::Local)));
        // Nothing in the channel, no carrier: noise-only fallback. Here the
        // input noise rises +7 dB (antenna noise dominates): not conclusive.
        let p: Vec<_> = (0..3).map(|_| (cm(0.0, -70.0, 48.0, false, &[]), cm(0.0, -71.0, 40.0, true, &[]))).collect();
        let v = decide_channel(&p);
        assert!(!v.keep_on && v.text.contains("not conclusive"), "{}", v.text);
        // 1575 MHz on the board: the input noise rises ~4.7 dB (the
        // receiver's own noise is the limit): on, +3 dB estimated.
        let p: Vec<_> = [4.5f32, 4.7, 4.9].iter().map(|r| (cm(0.0, -70.0, 48.0, false, &[]), cm(0.0, -78.0 + r, 40.0, true, &[]))).collect();
        let v = decide_channel(&p);
        assert!(v.keep_on && v.text.contains("estimate from the noise") && (v.snr_change_db - 3.3).abs() < 1e-3, "{}", v.text);
        // Up to 6 dB of rise still leaves the 2 dB the reference rule asks
        // for (the board's 4.6-5.4 dB must not sit on the threshold) ...
        let p: Vec<_> = [5.5f32, 5.7, 5.9].iter().map(|r| (cm(0.0, -70.0, 48.0, false, &[]), cm(0.0, -78.0 + r, 40.0, true, &[]))).collect();
        assert!(decide_channel(&p).keep_on);
        // ... more than that: not conclusive.
        let p: Vec<_> = [6.5f32, 6.7, 6.9].iter().map(|r| (cm(0.0, -70.0, 48.0, false, &[]), cm(0.0, -78.0 + r, 40.0, true, &[]))).collect();
        assert!(!decide_channel(&p).keep_on);
        // Rises that disagree, or a clearly negative one: not conclusive.
        let p: Vec<_> = [0.0f32, 3.5, 1.0].iter().map(|r| (cm(0.0, -70.0, 48.0, false, &[]), cm(0.0, -78.0 + r, 40.0, true, &[]))).collect();
        assert!(!decide_channel(&p).keep_on);
        let p: Vec<_> = [-2.0f32, -1.5, -1.8].iter().map(|r| (cm(0.0, -70.0, 48.0, false, &[]), cm(0.0, -78.0 + r, 40.0, true, &[]))).collect();
        assert!(!decide_channel(&p).keep_on);
        // A carrier or a transmission in some pairs and nothing in others:
        // never the fallback.
        let mut p: Vec<_> = (0..3).map(|_| (cm(0.0, -70.0, 48.0, false, &[]), cm(0.0, -77.0, 40.0, true, &[]))).collect();
        p[0] = (cm(12.0, -70.0, 48.0, false, &[]), cm(12.0, -70.0, 40.0, true, &[]));
        let v = decide_channel(&p);
        assert!(!v.keep_on && v.text.contains("only part"), "{}", v.text);
        // Pairs that disagree: left as it was.
        let p = vec![
            (cm(12.0, -70.0, 48.0, false, &[]), cm(20.0, -70.0, 40.0, true, &[])),
            (cm(12.0, -70.0, 48.0, false, &[]), cm(12.0, -70.0, 40.0, true, &[])),
            (cm(12.0, -70.0, 48.0, false, &[]), cm(8.0, -70.0, 40.0, true, &[])),
        ];
        let v = decide_channel(&p);
        assert!(!v.keep_on && v.text.contains("do not agree"), "{}", v.text);
    }
    #[test]
    fn carriers_are_strong_separate_maxima() {
        let mut db = vec![-90.0f32; 200];
        db[50] = -60.0;
        db[51] = -62.0;
        db[53] = -61.0;
        db[120] = -70.0;
        db[150] = -85.0;
        let c = pick_carriers(&db, -90.0);
        assert_eq!(c, vec![50, 120]);
        assert_eq!(carrier_level(&db, 52), -61.0);
    }

    fn ls(peak: f32, clip: f32, lna: u8, vga: u8, site: Site) -> LevelSample {
        LevelSample { level_dbfs: peak, clip_fraction: clip, lna, vga, site }
    }

    /// The user's case: 76.4 MHz at LNA 40 / VGA 12 with a few impulses at
    /// the rails. The engine measures again at lower gains; an unclipped
    /// reading there lets the check proceed.
    #[test]
    fn clipped_at_working_gains_falls_back_to_lower_gains() {
        assert_eq!(lower_gains_for_level(40, 12), Some((0, 10)));
        assert_eq!(lower_gains_for_level(0, 10), Some((0, 0)));
        assert_eq!(lower_gains_for_level(0, 4), Some((0, 0)));
        assert_eq!(lower_gains_for_level(0, 0), None);
        // At 0/10, AC peak -30 dBFS: -48 dBm, 18 dB under the allowed -30.
        match safety_check(&[ls(-30.0, 0.0, 0, 10, Site::Here), ls(-25.0, 0.0, 0, 10, Site::FmBand)]) {
            Safety::Pass { worst_dbm, .. } => assert_eq!(worst_dbm, -43.0),
            f => panic!("{f:?}"),
        }
    }

    #[test]
    fn clipped_at_minimum_gains_refuses_with_its_site() {
        match safety_check(&[ls(-30.0, 0.0, 0, 10, Site::Here), ls(0.0, 2e-5, 0, 0, Site::FmBand)]) {
            Safety::Fail { reason, detail } => {
                assert_eq!(reason, Refusal::Unmeasurable(Site::FmBand));
                assert!(detail.contains("LNA 0 / VGA 0"), "{detail}");
            }
            f => panic!("{f:?}"),
        }
        match safety_check(&[ls(-10.0, 0.0, 0, 10, Site::FmBand), ls(-40.0, 0.0, 40, 12, Site::Here)]) {
            Safety::Fail { reason, .. } => assert_eq!(reason, Refusal::TooStrong(Site::FmBand)),
            f => panic!("{f:?}"),
        }
        match safety_check(&[ls(-30.0, 0.0, 0, 10, Site::FmBand), ls(-12.0, 0.0, 0, 0, Site::Here)]) {
            Safety::Fail { reason, .. } => assert_eq!(reason.short(), "signal too strong close by"),
            f => panic!("{f:?}"),
        }
        let t = refusal_text(Refusal::TooStrong(Site::FmBand), "strong signal estimated -20 dBm");
        assert!(t.starts_with(REFUSAL_PREFIX) && t.contains("in the FM band"), "{t}");
    }

    #[test]
    fn clipped_survey_is_not_cached() {
        let ok = [ls(-30.0, 0.0, 0, 10, Site::FmBand), ls(-28.0, 0.0, 0, 10, Site::FmBand), ls(-35.0, 0.0, 0, 10, Site::FmBand)];
        assert!(survey_cacheable(&ok, 3));
        assert!(!survey_cacheable(&ok[..2], 3), "incomplete");
        let mut bad = ok;
        bad[1].clip_fraction = 1e-5;
        assert!(!survey_cacheable(&bad, 3), "clipped even at minimum");
        bad[1].clip_fraction = f32::NAN;
        assert!(!survey_cacheable(&bad, 3));
    }

    /// Rare impulsive clipping with the amplifier off and on does not decide
    /// the trial: it is decided on S/N.
    #[test]
    fn rare_clipping_does_not_decide_the_trial() {
        let mut p = pairs(-80.0, -78.0, 1.6, Some(7.0));
        for (i, x) in p.iter_mut().enumerate() {
            x.off.clip_fraction = 2e-5;
            x.on.clip_fraction = 4e-5 + i as f32 * 1e-5;
        }
        assert!(decide_series(&p).keep_on);
        p[1].on.clip_fraction = 3e-4;
        let v = decide_series(&p);
        assert!(!v.keep_on && v.text.contains("saturates"), "{}", v.text);
        assert!(amp_saturates(8e-4, 1.2e-3));
        assert!(amp_saturates(0.0, f32::NAN));
        assert!(!amp_saturates(0.0, 5e-5));
    }

    #[test]
    fn refusals() {
        // Untrustworthy trial (stuck quantizer).
        let v = decide_series(&pairs(-95.0, -94.0, 0.3, None));
        assert!(!v.keep_on && v.text.contains("not reliable"));
        // A refused survey is never cached; a passed one is.
        let pass = [LevelSample { level_dbfs: -33.0, clip_fraction: 0.0, lna: 0, vga: 10, site: Site::FmBand }; 2];
        assert!(survey_cacheable(&pass, 2));
        let strong = [LevelSample { level_dbfs: -10.0, clip_fraction: 0.0, lna: 0, vga: 10, site: Site::FmBand }; 2];
        assert!(!survey_cacheable(&strong, 2));
    }
}
