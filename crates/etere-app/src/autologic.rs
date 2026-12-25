//! Pure logic of Auto on the UI side: the state machine that follows the
//! engine's reports (with cancellation), the Italian labels of the
//! classifier results and how a result is applied (mode, bandwidth, centre
//! correction landed on the step grid, squelch threshold).

use etere_dsp::{Classification, Mode, Outcome, SignalKind};

use crate::engine::{AutoPhase, AutoReport};
use crate::tuning::step_from;

/// Squelch threshold above the measured channel noise, dB.
pub const SQUELCH_MARGIN_DB: f32 = 6.0;
/// A corrected frequency within this fraction of a step from the step grid
/// lands on the grid.
pub const GRID_SNAP_FRACTION: f64 = 0.15;
/// Centre corrections smaller than this are below the estimate's accuracy
/// and leave the VFO where it is.
pub const MIN_CORRECTION_HZ: f64 = 30.0;
/// Broadcast FM: the centre estimate is only good to a few kHz, so smaller
/// offsets leave the VFO alone.
pub const WFM_MIN_CORRECTION_HZ: f64 = 15_000.0;

/// Label for a classification, for the status line.
// The scan list has its own vocabulary (scanfmt); kept for the other views.
#[allow(dead_code)]
pub fn kind_label(c: &Classification) -> String {
    match c.kind {
        SignalKind::Digital => match c.features.symbol_rate_hz {
            Some(r) => format!("digital signal, {} symbols/s, type not recognised", r.round()),
            None => "digital signal, type not recognised".into(),
        },
        k => kind_short(k).into(),
    }
}

/// Short label (tables, CSV).
// The scan list has its own vocabulary (scanfmt); kept for the other views.
#[allow(dead_code)]
pub fn kind_short(k: SignalKind) -> &'static str {
    match k {
        SignalKind::Wfm => "Wide FM (WFM)",
        SignalKind::Nfm => "Narrow FM (NFM)",
        SignalKind::Am => "AM",
        SignalKind::Usb => "USB",
        SignalKind::Lsb => "LSB",
        SignalKind::Tetra => "TETRA (digital voice, not listenable)",
        SignalKind::Digital => "digital, type not recognised",
        SignalKind::Carrier => "unmodulated carrier",
        SignalKind::NoSignal => "no signal",
        _ => "signal not recognised",
    }
}

/// Lands `f` on the step grid when it is close to it, otherwise keeps the
/// measured value (rounded to 1 Hz).
pub fn land_on_grid(f: f64, step: f64) -> f64 {
    let g = step_from(f, step, 0);
    if (f - g).abs() <= GRID_SNAP_FRACTION * step {
        g
    } else {
        f.round()
    }
}

/// Widest band raster used for centre corrections; coarser rasters (TV,
/// mobile networks) are not channel grids worth snapping to.
pub const MAX_CENTRE_GRID_HZ: f64 = 25_000.0;

/// Grid for centre corrections at `freq`: the band's channel raster when the
/// band is known and channelized, otherwise 1 Hz (the measured frequency).
/// Never the user's tuning step: `land_on_grid` then snaps only when the
/// measured centre is within `GRID_SNAP_FRACTION` of a raster point.
///
/// Disabled for now (always 1 Hz): the receiver's crystal is off by several
/// ppm (about -7 ppm on the user's board: a station on 173.7625 MHz is
/// received at 173.7613), so the nominal raster is up to a few kHz away from
/// where signals really are, and snapping to it detunes the receiver (the
/// user heard it). Re-enable only together with a frequency calibration.
pub fn centre_grid(_freq: f64) -> f64 {
    1.0
}

/// The band raster `centre_grid` will use once the receiver is calibrated
/// (also the raster of `crate::freqcal`).
pub fn band_raster(freq: f64) -> Option<f64> {
    crate::bandplan::lookup(freq).map(|b| b.step_hz).filter(|&s| s <= MAX_CENTRE_GRID_HZ)
}

/// Band defaults applied by Auto and by the scan's "listen" action: the
/// band's channel bandwidth for `mode`. The tuning step is never touched:
/// it belongs to the user (only their own control and a recalled favourite
/// change it).
pub fn apply_band_bandwidth(s: &mut crate::config::Settings, freq: f64, mode: Mode) {
    if crate::bandplan::lookup(freq).is_some_and(|b| b.mode == Some(mode)) {
        s.bandwidths[crate::config::mode_index(mode)] = standard_bandwidth(mode, freq);
    }
}


/// What to change after a classification.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoApply {
    pub mode: Option<Mode>,
    pub bandwidth_hz: Option<f32>,
    /// New VFO (unchanged when there is no centre estimate).
    pub vfo_hz: f64,
    /// New squelch threshold (whether squelch is on is not changed).
    pub squelch_db: Option<f32>,
    /// Italian summary for the status line.
    pub summary: String,
    /// Figures behind the width (hover text).
    pub width_note: String,
}

/// Short name for the side panel (lines of at most ~34 characters).
pub fn kind_ui(k: SignalKind) -> &'static str {
    match k {
        SignalKind::Wfm => "Wide FM (WFM)",
        SignalKind::Nfm => "Narrow FM (NFM)",
        SignalKind::Am => "AM",
        SignalKind::Usb => "USB",
        SignalKind::Lsb => "LSB",
        SignalKind::Tetra => "TETRA",
        SignalKind::Digital => "digital signal",
        SignalKind::Carrier => "unmodulated carrier",
        SignalKind::NoSignal => "no signal",
        _ => "signal not recognised",
    }
}

/// Shortest name, for the scan table's type column (full name on hover).
// The scan list has its own vocabulary (scanfmt); kept for the other views.
#[allow(dead_code)]
pub fn kind_table(k: SignalKind) -> &'static str {
    match k {
        SignalKind::Wfm => "Wide FM",
        SignalKind::Nfm => "Narrow FM",
        SignalKind::Carrier => "carrier",
        SignalKind::Digital => "digital",
        SignalKind::NoSignal => "no signal",
        SignalKind::Unknown => "not recognised",
        k => kind_ui(k),
    }
}

/// Standard channel width for `mode` at `freq`: the band's, when the band is
/// known and uses that mode, otherwise the mode's default. Used only where
/// nothing has been measured yet (the scan list's "listen" action); the
/// width tracker then widens it as the signal demands.
pub fn standard_bandwidth(mode: Mode, freq: f64) -> f32 {
    crate::bandplan::lookup(freq).filter(|b| b.mode == Some(mode)).map(|b| b.bw_hz).unwrap_or_else(|| mode.default_bandwidth())
}

/// A threshold as Auto stores it: whole decibels within the slider's range.
/// The squelch slider shows whole decibels and rounds what it is given; a
/// fractional value came back as "changed", which is how the window tells
/// that the user moved it (and then leaves the threshold alone).
pub fn whole_db(dbfs: f32) -> f32 {
    dbfs.clamp(-130.0, 0.0).round()
}

/// Squelch threshold for a measured noise density and a channel width.
pub fn squelch_for(noise_dbfs_per_hz: Option<f32>, bw: f32) -> Option<f32> {
    match noise_dbfs_per_hz {
        Some(n) if n.is_finite() && n > -190.0 && bw > 0.0 => Some(n + 10.0 * bw.log10() + SQUELCH_MARGIN_DB),
        _ => None,
    }
}

/// Auto's amplifier verdict, to be shown in the window's checkbox once: the
/// report keeps carrying it for as long as Auto runs (it may wait minutes for
/// a station), and re-applying it at every poll undid every click of the
/// user while the hardware followed the click (checkbox and amplifier apart).
/// `shown` is the verdict already applied (reset to `None` when Auto starts).
pub fn amp_verdict_to_show(reported: Option<bool>, shown: &mut Option<bool>) -> Option<bool> {
    if reported == *shown {
        return None;
    }
    *shown = reported;
    reported
}

/// Modes whose listening width is measured and followed.
pub fn width_kind(m: Mode) -> Option<etere_dsp::width::WidthKind> {
    use etere_dsp::width::WidthKind;
    match m {
        Mode::Nfm => Some(WidthKind::Fm),
        Mode::Am => Some(WidthKind::Am),
        Mode::Usb => Some(WidthKind::Usb),
        Mode::Lsb => Some(WidthKind::Lsb),
        Mode::Wfm => None,
    }
}

/// Approximate channel rate of the demodulator for `m` (bandwidth range).
pub fn channel_rate(m: Mode) -> f64 {
    if m.is_wide() {
        250_000.0
    } else {
        48_000.0
    }
}

/// Narrowest width Auto sets for speech in `m`. AM and SSB only: their
/// figure is how far the sidebands stand out of the noise, so on a weak
/// station it stops short of the speech and would leave a muffling filter
/// (AM: audio to 2.7 kHz; SSB: 2.4 kHz of audio). FM is measured from the
/// deviation, which does not shrink with the signal: no floor there. The
/// user can still go lower by hand.
pub fn speech_floor(m: Mode) -> f32 {
    match m {
        Mode::Am => 6_000.0,
        Mode::Usb | Mode::Lsb => 2_400.0,
        Mode::Nfm | Mode::Wfm => 0.0,
    }
}

/// A measured width clamped to the mode's legal range and to the speech
/// floor.
pub fn legal_width(m: Mode, hz: f32) -> f32 {
    let (lo, hi) = m.bandwidth_range(channel_rate(m));
    hz.clamp(lo.max(speech_floor(m)).min(hi), hi)
}

/// Hover text for a width figure: deviation, audio top, evidence, provisional.
pub fn width_note(dev: Option<f32>, top: Option<f32>, evidence_s: f32, provisional: bool) -> String {
    let mut parts = Vec::new();
    if let Some(d) = dev {
        parts.push(format!("peak deviation {}", crate::ui::fmt_hz_short(d as f64)));
    }
    if let Some(a) = top {
        parts.push(format!("audio up to {}", crate::ui::fmt_hz_short(a as f64)));
    }
    parts.push(format!("{evidence_s:.1} s of modulation"));
    if provisional {
        parts.push("provisional: width unchanged (too little speech to measure it)".into());
    }
    format!("Measured width: {}", parts.join(", "))
}

/// Follows the running width figure after Auto (or the scan's "listen"):
/// the first non-provisional figure sets the width in either direction (a
/// width carried over from before never survives); after that it only
/// widens (a louder passage), and stops after `FOLLOW_MODULATED_S` of
/// modulated signal or when the user touches width, mode or frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WidthFollower {
    pub mode: Option<Mode>,
    /// The first solid figure was applied.
    pub settled: bool,
    /// The second centring correction (measured carrier) was considered.
    pub centred: bool,
}

/// Seconds of modulated signal after which the width is left as it is.
pub const FOLLOW_MODULATED_S: f32 = 30.0;
/// Widen only when the figure exceeds the present width by this much (no
/// creeping by a few hertz).
pub const WIDEN_MIN_HZ: f32 = 250.0;

impl WidthFollower {
    pub fn idle() -> Self {
        WidthFollower { mode: None, settled: false, centred: false }
    }

    /// `settled`: a measured width was already applied (Auto's result).
    pub fn start(m: Mode, settled: bool) -> Self {
        WidthFollower { mode: width_kind(m).map(|_| m), settled, centred: false }
    }

    pub fn active(&self) -> bool {
        self.mode.is_some()
    }

    pub fn stop(&mut self) {
        self.mode = None;
    }

    /// New width to set, if any, for a figure (`required`, `modulated_s`,
    /// `provisional`) and the present width. Stops by itself at the limit.
    pub fn update(&mut self, required: Option<f32>, modulated_s: f32, provisional: bool, present: f32) -> Option<f32> {
        let m = self.mode?;
        let mut out = None;
        if !provisional {
            if let Some(r) = required {
                let r = legal_width(m, r.round());
                if !self.settled {
                    self.settled = true;
                    if (r - present).abs() >= 1.0 {
                        out = Some(r);
                    }
                } else if r > present + WIDEN_MIN_HZ {
                    out = Some(r);
                }
            }
        }
        if modulated_s >= FOLLOW_MODULATED_S {
            self.mode = None;
        }
        out
    }
}

/// Second centring correction from the carrier measured over the
/// transmission (FM: the width tracker's slow average): applied when at
/// least `MIN_CORRECTION_HZ` and within half the station's channel (never
/// towards a neighbour).
pub fn centre_refinement(carrier_offset_hz: Option<f32>, channel_hz: f64) -> Option<f64> {
    let o = carrier_offset_hz? as f64;
    (o.abs() >= MIN_CORRECTION_HZ && o.abs() <= channel_hz / 2.0).then_some(o)
}

/// Plans the application of `c`. `vfo` is the VFO the classifier ran on.
/// The summary is made of short lines (`\n`), so the side panel never has
/// to wrap a phrase in the middle.
pub fn plan_apply(c: &Classification, vfo: f64, step: f64, noise_dbfs_per_hz: Option<f32>) -> AutoApply {
    let mode = c.mode;
    // The measured listening width (etere-dsp) when it rests on enough
    // modulation; while provisional the width is not touched (it stays the
    // user's for that mode) and the width tracker refines it while listening.
    let bandwidth_hz = match mode {
        // Broadcast FM has no measured width yet (the figure is the band
        // occupied during one second of programme): never narrower than
        // the standard channel, or loud passages are clipped (seen on the
        // board: 155 kHz on a station that needs 180).
        Some(Mode::Wfm) => c.bandwidth_hz.map(|bw| bw.max(standard_bandwidth(Mode::Wfm, vfo))),
        Some(m) if !c.width_provisional => c.bandwidth_hz.map(|bw| legal_width(m, bw.round())),
        _ => None,
    };
    let width_note = match mode {
        Some(m) if width_kind(m).is_some() => width_note(c.peak_deviation_hz, c.audio_top_hz, c.width_evidence_s, c.width_provisional),
        _ => String::new(),
    };
    // Broadcast FM has no carrier line to measure: its "centre" is the
    // middle of what the programme occupied in that second and wanders by
    // kilohertz with the music (seen on the board: +2.8 kHz on a station
    // tuned exactly). Only a clearly mistuned VFO is moved, to the kHz.
    let vfo_hz = match c.centre_offset_hz {
        Some(off) if mode == Some(Mode::Wfm) => {
            if off.abs() >= WFM_MIN_CORRECTION_HZ {
                ((vfo + off) / 1_000.0).round() * 1_000.0
            } else {
                vfo
            }
        }
        Some(off) if mode.is_some() && off.abs() >= MIN_CORRECTION_HZ => land_on_grid(vfo + off, step),
        _ => vfo,
    };
    let squelch_db = bandwidth_hz.and_then(|bw| squelch_for(noise_dbfs_per_hz, bw));
    let pct = (c.confidence * 100.0).round();
    let bw = bandwidth_hz.map(|b| format!("width {}", crate::ui::fmt_hz_short(b as f64)));
    let mut lines: Vec<String> = Vec::new();
    let low = c.confidence < etere_dsp::classify::LOW_CONFIDENCE;
    // Second line when the mode comes from the band plan.
    let mode_line = || match mode {
        Some(m) => format!("Mode {} chosen from the band", crate::config::mode_name(m)),
        None => "no mode to apply".to_string(),
    };
    // The confidence is the classifier's certainty about the *kind*; for
    // "unknown", "carrier" and "nothing" it is not shown (98% sure of
    // "unknown" reads as a contradiction).
    match c.kind {
        SignalKind::Unknown => {
            lines.push("Signal present, type not recognised".into());
            lines.push(mode_line());
        }
        SignalKind::Carrier => {
            lines.push("Found an unmodulated carrier".into());
            lines.push(mode_line());
        }
        SignalKind::NoSignal => {
            lines.push("No signal to analyse".into());
            lines.push(mode_line());
        }
        k if k.is_digital() => {
            let name = match (k, c.features.symbol_rate_hz) {
                (SignalKind::Digital, Some(r)) => format!("digital, {} symbols/s", r.round()),
                _ => kind_ui(k).to_string(),
            };
            if low {
                lines.push(format!("Maybe {name} (confidence {pct}%)"));
            } else {
                lines.push(format!("Found: {name}"));
            }
            lines.push("nothing to listen to".into());
        }
        k if c.decided_by_hint || low => {
            lines.push(format!("Maybe {} (confidence {pct}%)", kind_ui(k)));
            lines.push(mode_line());
        }
        _ => {
            lines.push(format!("Found: {}", kind_ui(c.kind)));
            lines.push(match bw {
                Some(b) => format!("confidence {pct}%, {b}"),
                None => format!("confidence {pct}%"),
            });
        }
    }
    AutoApply { mode, bandwidth_hz, vfo_hz, squelch_db, summary: lines.join("\n"), width_note }
}

/// The Auto result text with its width figure set to `bw` ("width X"
/// replaced, or added to the confidence line when there was none).
pub fn summary_with_width(summary: &str, bw: f32) -> String {
    let fig = format!("width {}", crate::ui::fmt_hz_short(bw as f64));
    let mut lines: Vec<String> = summary.lines().map(str::to_string).collect();
    // The placeholder of a width still to be measured.
    if let Some(l) = lines.iter_mut().find(|l| l.starts_with("width:")) {
        *l = format!("{fig}, measured");
        return lines.join("\n");
    }
    for l in lines.iter_mut() {
        if let Some(i) = l.find("width ") {
            *l = format!("{}{fig}", &l[..i]);
            return lines.join("\n");
        }
    }
    if let Some(l) = lines.iter_mut().find(|l| l.starts_with("confidence")) {
        l.push_str(&format!(", {fig}"));
    }
    lines.join("\n")
}
/// The Auto result text with a line for the second centring correction.
pub fn summary_with_centre(summary: &str, offset_hz: f64) -> String {
    format!("{summary}\ncentring refined by {offset_hz:+.0} Hz")
}

/// Status line of Auto's setting search.
pub fn search_status(step: usize, search: Option<(usize, usize, bool)>) -> String {
    match search {
        Some((_, _, true)) => "Auto: waiting for it to transmit\nto try the gains".into(),
        Some((0, 0, false)) => "Auto: safety check\nfor the amplifier".into(),
        Some((d, t, false)) => format!("Auto: trying the gains, {} of {t}", (d + 1).min(t)),
        None => format!("Auto: adjusting the gains (trial {})", step + 1),
    }
}

/// `search_line`, knowing whether the activity tracker hears the station:
/// the search may be between two visits of a station that is transmitting,
/// and "waiting for it to transmit" must never be shown then.
pub fn search_line_heard(search: Option<(usize, usize, bool)>, heard: bool) -> String {
    match search {
        Some((d, t, true)) if heard => format!("Gains: transmitting, trials resumed, {d} of {t}"),
        s => search_line(s),
    }
}

/// The one line of the gain search under the applied classification:
/// pairs measured so far out of those planned.
pub fn search_line(search: Option<(usize, usize, bool)>) -> String {
    match search {
        Some((d, t, true)) => format!("Gains: waiting for it to transmit, {d} of {t}"),
        Some((0, 0, false)) | None => "Gains: check and first measurement".into(),
        Some((d, t, false)) => format!("Gains: trial {} of {t}", (d + 1).min(t.max(1))),
    }
}

/// What a finished gain search did, in plain words (one or two short
/// lines), and the technical figures for a hover text.
pub fn gains_label(o: &Outcome, amp_on: bool) -> (String, String) {
    use etere_dsp::Reason;
    let main = format!("Gains set: LNA {}, VGA {}", o.gains.lna, o.gains.vga);
    let note = match o.reason {
        Reason::DitherReached => None,
        Reason::PeakLimited => Some("limited by a strong nearby signal"),
        Reason::MaxGain => Some("at maximum: little signal arrives here"),
        Reason::NoiseAtMinimum => Some("at minimum: the antenna brings much noise"),
        Reason::StepLimit => Some("search interrupted: approximate values"),
        Reason::OverloadAtMinimum => None,
    };
    let why = match o.reason {
        Reason::DitherReached => "noise at the converter at the wanted level",
        Reason::PeakLimited => "the strongest signal of the band prevents going higher",
        Reason::MaxGain => "maximum gain reached before the wanted level",
        Reason::NoiseAtMinimum => "noise over the wanted level already at minimum gains",
        Reason::StepLimit => "too many trials",
        Reason::OverloadAtMinimum => "saturation already at minimum gains",
    };
    let detail = format!(
        "Noise at the converter {} LSB (target about 2), quantisation loss {} dB, {} measurements.\nReason: {why}.",
        num1(o.noise_lsb),
        num1(o.quantization_loss_db),
        o.steps
    );
    let text = match o.reason {
        Reason::OverloadAtMinimum if amp_on => "Saturates even at minimum gains:\nswitch off the RF amplifier".to_string(),
        Reason::OverloadAtMinimum => "Saturates even at minimum gains:\nsignal too strong".to_string(),
        _ => match (note, o.under_dithered) {
            (Some(n), _) => format!("{main}\n{n}"),
            (None, true) => format!("{main}\nweak signals may be missed"),
            (None, false) => main,
        },
    };
    (text, detail)
}

/// Short form of the amplifier outcome: one line, or two for a refusal
pub fn amp_short(text: &str) -> String {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix("amplifier on:") {
        let db: String = rest.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
        return format!("Amplifier on: {db} of S/N");
    }
    if t.starts_with("amplifier off: no improvement") {
        return "Amplifier off: no improvement".into();
    }
    if let Some(rest) = t.strip_prefix("amplifier left as it was:") {
        let why = if rest.contains("option") { "option off" } else { rest.split(" (").next().unwrap_or(rest).trim() };
        return format!("Amplifier left as it was:
{why}");
    }
    if t.starts_with("left as it was") {
        return "Amplifier off: trial not conclusive".into();
    }
    if t.starts_with("left off") {
        if let Some(i) = t.find("worsens by") {
            let db: String = t[i + "worsens by".len()..].split_whitespace().take(2).collect::<Vec<_>>().join(" ");
            return format!("Amplifier off: worsens by {db}");
        }
        if t.contains("no useful advantage") {
            return "Amplifier off: no advantage".into();
        }
        if t.contains("saturates") {
            return "Amplifier off: saturates the converter".into();
        }
        if t.contains("not reliable") {
            return "Amplifier off: trial not reliable".into();
        }
        return "Amplifier off".into();
    }
    // The user's amplifier left on although the safety check refused.
    if t.starts_with("Warning: strong signals") {
        return "Warning: strong signals,
the amplifier should be off".into();
    }
    // Refusal: "amplifier not tried: <reason> (<figures>)" -> two
    // lines, the reason in plain words; the figures stay in the hover.
    if let Some(rest) = t.strip_prefix(crate::ampdecide::REFUSAL_PREFIX) {
        let reason = rest.split(" (").next().unwrap_or(rest).trim();
        return format!("Amplifier not tried:\n{reason}");
    }
    wrap_short(t).lines().next().unwrap_or_default().to_string()
}
/// Breaks a phrase into lines of at most LINE characters at word
/// boundaries (for texts that come from elsewhere, e.g. the amplifier trial).
pub fn wrap_short(s: &str) -> String {
    const LINE: usize = 34;
    let mut out = String::new();
    let mut len = 0;
    for w in s.split_whitespace() {
        let n = w.chars().count();
        if len > 0 && len + 1 + n > LINE {
            out.push('\n');
            len = 0;
        } else if len > 0 {
            out.push(' ');
            len += 1;
        }
        out.push_str(w);
        len += n;
    }
    out
}

fn num1(v: f32) -> String {
    format!("{v:.1}")
}
/// UI-visible state of Auto.
#[derive(Clone, Debug, PartialEq)]
pub enum AutoView {
    Idle,
    /// `search`: Auto's setting search (points measured, points in all,
    /// waiting for a transmission), `None` while it starts.
    Gains { step: usize, search: Option<(usize, usize, bool)> },
    Waiting,
    Collecting { progress: f32 },
    /// The classification is applied (`text`: its lines); the gain search
    /// runs (`search`: as in `Gains`).
    Searching { text: String, search: Option<(usize, usize, bool)> },
    Finished { text: String },
    Cancelled { text: String },
    Failed { text: String },
}

impl AutoView {
    pub fn running(&self) -> bool {
        matches!(self, AutoView::Gains { .. } | AutoView::Waiting | AutoView::Collecting { .. } | AutoView::Searching { .. })
    }
}

/// Something the UI must do in response to a report.
#[derive(Clone, Debug, PartialEq)]
pub enum AutoEvent {
    /// The gain search finished: show these gains in the controls.
    Gains(Outcome),
    /// The classification finished: apply it.
    Result { c: Classification, noise_dbfs_per_hz: Option<f32>, offset_hz: f64 },
}

/// Follows one Auto run at a time; reports of other runs are ignored.
#[derive(Clone, Debug)]
pub struct AutoController {
    next_id: u32,
    current: Option<u32>,
    pub view: AutoView,
    gains_seen: bool,
    result_seen: bool,
}

impl Default for AutoController {
    fn default() -> Self {
        AutoController { next_id: 1, current: None, view: AutoView::Idle, gains_seen: false, result_seen: false }
    }
}

impl AutoController {
    /// Starts a new run; returns its id (to send with the start command).
    pub fn start(&mut self, with_gains: bool) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.current = Some(id);
        self.gains_seen = !with_gains;
        self.result_seen = false;
        // Classification first in every case; the gains follow it.
        self.view = AutoView::Waiting;
        id
    }

    pub fn running(&self) -> bool {
        self.view.running()
    }

    /// The user (or a manual retune / mode change) stops the run. Returns
    /// true if a cancel command must be sent to the engine.
    pub fn cancel(&mut self, text: &str) -> bool {
        if !self.running() {
            return false;
        }
        self.current = None;
        self.view = AutoView::Cancelled { text: text.to_string() };
        true
    }

    /// The classification is applied; the gain search follows.
    pub fn searching(&mut self, text: String) {
        self.view = AutoView::Searching { text, search: None };
    }

    /// The text of the applied classification while the search runs.
    pub fn found_text(&self) -> Option<&str> {
        match &self.view {
            AutoView::Searching { text, .. } => Some(text),
            _ => None,
        }
    }

    /// Marks the run finished with a text (after applying a result).
    pub fn finish(&mut self, text: String) {
        self.current = None;
        self.view = AutoView::Finished { text };
    }

    /// Engine stopped or failed: nothing is running any more.
    pub fn abort(&mut self, text: &str) {
        if self.running() {
            self.current = None;
            self.view = AutoView::Failed { text: text.to_string() };
        }
    }

    pub fn on_report(&mut self, r: &AutoReport) -> Vec<AutoEvent> {
        let mut ev = Vec::new();
        if self.current != Some(r.id) {
            return ev;
        }
        if !self.gains_seen {
            if let Some(o) = r.outcome {
                self.gains_seen = true;
                ev.push(AutoEvent::Gains(o));
            }
        }
        // The classification, whatever phase the engine is in by now.
        if !self.result_seen {
            if let Some(c) = r.result {
                self.result_seen = true;
                ev.push(AutoEvent::Result { c, noise_dbfs_per_hz: r.noise_dbfs_per_hz, offset_hz: r.offset_hz });
            }
        }
        match r.phase {
            AutoPhase::Idle | AutoPhase::Done => {}
            AutoPhase::Gains | AutoPhase::Waiting | AutoPhase::Collecting if matches!(self.view, AutoView::Searching { .. }) => {
                if let AutoView::Searching { search, .. } = &mut self.view {
                    *search = r.search_progress;
                }
            }
            AutoPhase::Gains => self.view = AutoView::Gains { step: r.steps.len(), search: r.search_progress },
            AutoPhase::Waiting => self.view = AutoView::Waiting,
            AutoPhase::Collecting => self.view = AutoView::Collecting { progress: r.progress },
            AutoPhase::Cancelled => {
                self.current = None;
                self.view = AutoView::Cancelled {
                    text: format!("Auto stopped:\n{}", r.message.clone().unwrap_or_default()),
                };
            }
            AutoPhase::Failed => {
                self.current = None;
                self.view = AutoView::Failed { text: format!("Auto failed:\n{}", wrap_short(&r.message.clone().unwrap_or_default())) };
            }
        }
        ev
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::{Gains, Reason};

    fn report(id: u32, phase: AutoPhase) -> AutoReport {
        AutoReport { id, phase, ..Default::default() }
    }

    /// A classification built through the streaming classifier on a
    /// synthetic NFM signal (the type is non-exhaustive, so it cannot be
    /// constructed by hand).
    fn sample_classification() -> Classification {
        use etere_dsp::synth::{generate_modulated, Audio, ModulatedSpec, Modulation};
        let fs = 2_000_000.0;
        let spec = ModulatedSpec {
            sample_rate: fs,
            offset_hz: 200_000.0,
            power: 0.05,
            modulation: Modulation::Fm { deviation_hz: 2_500.0 },
            audio: Audio::Speech,
            noise_rms: 0.01,
            seed: 7,
        };
        let iq = generate_modulated(&spec, (fs * 2.0) as usize);
        let mut cls = etere_dsp::Classifier::new(fs as u32, 200_000.0, Some(Mode::Nfm));
        for b in iq.chunks(65_536) {
            if let etere_dsp::ClassifierState::Done(c) = cls.push(b) {
                return c;
            }
        }
        panic!("classifier did not finish");
    }

    /// The measured width is applied when it rests on enough modulation; a
    /// provisional one leaves the width as it was (no fixed floor).
    #[test]
    fn measured_width_or_none() {
        let mut c = sample_classification();
        c.mode = Some(Mode::Nfm);
        c.bandwidth_hz = Some(13_040.0);
        c.width_provisional = false;
        c.peak_deviation_hz = Some(4_100.0);
        c.audio_top_hz = Some(2_400.0);
        c.width_evidence_s = 3.2;
        let p = plan_apply(&c, 173_761_316.0, 1.0, Some(-120.0));
        assert_eq!(p.bandwidth_hz, Some(13_040.0));
        assert!(p.width_note.contains("peak deviation") && !p.width_note.contains("provisional"), "{}", p.width_note);
        assert!(p.summary.contains("width 13"), "{}", p.summary);
        assert!(p.squelch_db.is_some());
        // Provisional: the width is not touched (nor the squelch derived from it).
        c.width_provisional = true;
        let p = plan_apply(&c, 173_761_316.0, 1.0, Some(-120.0));
        assert_eq!(p.bandwidth_hz, None);
        assert!(p.width_note.contains("width unchanged (too little speech to measure it)"), "{}", p.width_note);
        assert!(!p.summary.contains("width"), "{}", p.summary);
        // A measured width is clamped to the mode's legal range, never floored
        // at a fixed figure: 6.25 kHz stays 6.25 kHz when measured.
        c.width_provisional = false;
        c.bandwidth_hz = Some(6_250.0);
        assert_eq!(plan_apply(&c, 173_761_316.0, 1.0, None).bandwidth_hz, Some(6_250.0));
        c.bandwidth_hz = Some(1.0e6);
        let (_, hi) = Mode::Nfm.bandwidth_range(channel_rate(Mode::Nfm));
        assert_eq!(plan_apply(&c, 173_761_316.0, 1.0, None).bandwidth_hz, Some(hi));
        // AM: the sidebands of a weak station stand out of the noise only
        // near the carrier; the width never goes under the speech floor
        // (126.3 MHz, 2026-12-05: 8 kHz had become 2 kHz).
        let mut f = WidthFollower::start(Mode::Am, false);
        assert_eq!(f.update(Some(2_000.0), 2.0, false, 8_000.0), Some(6_000.0));
        let mut f = WidthFollower::start(Mode::Am, false);
        assert_eq!(f.update(Some(7_500.0), 2.0, false, 8_000.0), Some(7_500.0));
    }

    /// Measurement for the report (run with `--ignored --nocapture`): what a
    /// width change in mid-stream does to NFM audio: loudness before and
    /// after, and the largest sample step at the change against the largest
    /// step elsewhere (a click shows as a much larger step).
    #[test]
    #[ignore]
    fn measure_width_change_in_mid_stream() {
        use etere_dsp::synth::{generate_modulated, Audio, ModulatedSpec, Modulation};
        let fs = 2_000_000.0;
        let spec = ModulatedSpec {
            sample_rate: fs,
            offset_hz: 200_000.0,
            power: 0.05,
            modulation: Modulation::Fm { deviation_hz: 2_500.0 },
            audio: Audio::Tone { hz: 1_000.0 },
            noise_rms: 0.002,
            seed: 3,
        };
        let iq = generate_modulated(&spec, (fs * 2.0) as usize);
        for (from, to) in [(6_250.0f32, 13_000.0f32), (12_500.0, 15_000.0), (12_500.0, 25_000.0)] {
            let mut rx = etere_dsp::Receiver::new(fs as u32);
            rx.set_mode(Mode::Nfm);
            rx.set_offset(200_000.0);
            rx.set_bandwidth(from);
            let mut a = Vec::new();
            let half = iq.len() / 2;
            for b in iq[..half].chunks(65_536) {
                rx.process(b, &mut a);
            }
            let switch = a.len();
            rx.set_bandwidth(to);
            for b in iq[half..].chunks(65_536) {
                rx.process(b, &mut a);
            }
            let rms = |s: &[f32]| (s.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / s.len() as f64).sqrt();
            let before = rms(&a[switch - 24_000..switch - 2_400]);
            let after = rms(&a[switch + 2_400..switch + 24_000]);
            let step = |s: &[f32]| s.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
            let at = step(&a[switch - 480..switch + 480]);
            let elsewhere = step(&a[switch - 24_000..switch - 2_400]).max(step(&a[switch + 2_400..switch + 24_000]));
            eprintln!(
                "{from:.0} -> {to:.0} Hz: level {:+.2} dB (expected from the FM gain {:+.2} dB), largest jump at the switch {at:.3} against {elsewhere:.3} elsewhere",
                20.0 * (after / before).log10(),
                20.0 * (from as f64 / to as f64).log10()
            );
        }
    }

    #[test]
    fn width_figure_in_the_summary() {
        assert_eq!(summary_with_width("Found: Narrow FM (NFM)\nconfidence 90%, width 12.5 kHz", 15_000.0), "Found: Narrow FM (NFM)\nconfidence 90%, width 15 kHz");
        assert_eq!(summary_with_width("Found: AM\nconfidence 90%", 9_000.0), "Found: AM\nconfidence 90%, width 9 kHz");
    }

    /// While Auto waits for a station its report repeats the amplifier
    /// verdict at every poll: the checkbox takes it once, then it is the
    /// user's (their click stays, on and off).
    #[test]
    fn amp_checkbox_stays_with_the_user_after_the_verdict() {
        let mut shown = None;
        let mut checkbox = false;
        // No verdict yet.
        assert_eq!(amp_verdict_to_show(None, &mut shown), None);
        // Auto switched it on: shown once.
        if let Some(on) = amp_verdict_to_show(Some(true), &mut shown) {
            checkbox = on;
        }
        assert!(checkbox);
        // The user switches it off; Auto still waiting, same report, many polls.
        checkbox = false;
        for _ in 0..100 {
            if let Some(on) = amp_verdict_to_show(Some(true), &mut shown) {
                checkbox = on;
            }
        }
        assert!(!checkbox, "the click was undone by the repeated report");
        // And on again.
        checkbox = true;
        assert_eq!(amp_verdict_to_show(Some(true), &mut shown), None);
        assert!(checkbox);
        // The engine dropped the verdict after the click (None), then a new
        // Auto run gives a new one: shown again.
        assert_eq!(amp_verdict_to_show(None, &mut shown), None);
        assert_eq!(amp_verdict_to_show(Some(false), &mut shown), Some(false));
    }

    /// The follower widens on non-provisional figures, never narrows, stops
    /// after 30 s of modulation or when stopped (the user's own change).
    #[test]
    fn width_follower_widens_never_narrows() {
        let mut f = WidthFollower::start(Mode::Nfm, false);
        assert!(f.active());
        assert_eq!(f.update(Some(15_000.0), 2.0, true, 12_500.0), None, "provisional");
        assert_eq!(f.update(Some(15_000.0), 4.0, false, 12_500.0), Some(15_000.0));
        assert_eq!(f.update(Some(11_000.0), 6.0, false, 15_000.0), None, "never narrows");
        assert_eq!(f.update(Some(15_100.0), 8.0, false, 15_000.0), None, "no creeping");
        assert_eq!(f.update(Some(16_000.0), 31.0, false, 15_000.0), Some(16_000.0));
        assert!(!f.active(), "stops after 30 s of modulation");
        assert_eq!(f.update(Some(20_000.0), 32.0, false, 16_000.0), None);
        let mut f = WidthFollower::start(Mode::Am, true);
        f.stop();
        assert_eq!(f.update(Some(12_000.0), 5.0, false, 8_000.0), None, "the user's change stops it");
        assert!(!WidthFollower::start(Mode::Wfm, false).active(), "WFM is left alone");
        // The scan list's "listen": the standard width first, then followed.
        use crate::config::{mode_index, Settings};
        let mut s = Settings::default();
        apply_band_bandwidth(&mut s, 173_761_316.0, Mode::Nfm);
        let start = s.bandwidths[mode_index(Mode::Nfm)];
        assert_eq!(start, 12_500.0);
        let mut f = WidthFollower::start(Mode::Nfm, false);
        assert_eq!(f.update(Some(13_000.0), 3.0, false, start), Some(13_000.0));
    }

    /// The first solid figure sets the width in either direction: a width
    /// carried over from before (38.4 kHz) or set too narrow (6 kHz) does
    /// not survive; afterwards only widening.
    #[test]
    fn first_solid_width_goes_either_way_then_only_widens() {
        let mut f = WidthFollower::start(Mode::Nfm, false);
        assert_eq!(f.update(Some(14_500.0), 1.0, true, 38_400.0), None, "provisional: wait");
        assert_eq!(f.update(Some(14_500.0), 4.0, false, 38_400.0), Some(14_500.0), "narrower");
        assert_eq!(f.update(Some(12_000.0), 6.0, false, 14_500.0), None, "then never narrower");
        let mut f = WidthFollower::start(Mode::Nfm, false);
        assert_eq!(f.update(Some(14_500.0), 4.0, false, 6_000.0), Some(14_500.0), "wider");
        // Already measured by Auto's result: widen only.
        let mut f = WidthFollower::start(Mode::Nfm, true);
        assert_eq!(f.update(Some(12_000.0), 4.0, false, 14_500.0), None);
    }

    #[test]
    fn centring_refinement_stays_in_the_channel() {
        // 2 kHz off: corrected; 40 Hz: corrected; 20 Hz: left; a carrier
        // further than half a channel: never.
        assert_eq!(centre_refinement(Some(-2_000.0), 12_500.0), Some(-2_000.0));
        assert_eq!(centre_refinement(Some(40.0), 12_500.0), Some(40.0));
        assert_eq!(centre_refinement(Some(20.0), 12_500.0), None);
        assert_eq!(centre_refinement(Some(7_000.0), 12_500.0), None);
        assert_eq!(centre_refinement(None, 12_500.0), None);
    }
    /// Broadcast FM: the filter is never set under the standard channel and
    /// the VFO is not dragged around by the programme's momentary centre.
    #[test]
    fn broadcast_fm_keeps_its_width_and_its_tuning() {
        let mut c = sample_classification();
        c.kind = SignalKind::Wfm;
        c.mode = Some(Mode::Wfm);
        c.bandwidth_hz = Some(155_000.0);
        c.centre_offset_hz = Some(2_842.0);
        let p = plan_apply(&c, 104_500_000.0, 1.0, None);
        assert_eq!(p.bandwidth_hz, Some(180_000.0));
        assert_eq!(p.vfo_hz, 104_500_000.0);
        // A wider measurement is kept; a clearly mistuned VFO moves, to the kHz.
        c.bandwidth_hz = Some(210_000.0);
        c.centre_offset_hz = Some(41_300.0);
        let p = plan_apply(&c, 104_458_700.0, 1.0, None);
        assert_eq!(p.bandwidth_hz, Some(210_000.0));
        assert_eq!(p.vfo_hz, 104_500_000.0);
    }

    #[test]
    fn full_run_then_result_once() {
        let mut a = AutoController::default();
        let id = a.start(true);
        assert!(a.running());
        assert_eq!(a.view, AutoView::Waiting, "classification first");
        let mut r = report(id, AutoPhase::Collecting);
        r.progress = 0.4;
        a.on_report(&r);
        assert_eq!(a.view, AutoView::Collecting { progress: 0.4 });
        // The verdict: applied once, then the search runs.
        r.phase = AutoPhase::Done;
        r.result = Some(sample_classification());
        let ev = a.on_report(&r);
        assert!(matches!(ev[..], [AutoEvent::Result { .. }]));
        a.searching("Found: Narrow FM".into());
        assert!(a.running());
        // Seen in a later phase only: still once.
        r.phase = AutoPhase::Gains;
        r.search_progress = Some((4, 36, true));
        assert!(a.on_report(&r).is_empty(), "result applied once");
        assert_eq!(a.view, AutoView::Searching { text: "Found: Narrow FM".into(), search: Some((4, 36, true)) });
        assert_eq!(a.found_text(), Some("Found: Narrow FM"));
        // The search's outcome.
        r.phase = AutoPhase::Done;
        r.outcome = Some(Outcome { gains: Gains { lna: 32, vga: 10 }, reason: Reason::DitherReached, steps: 3, noise_lsb: 2.0, quantization_loss_db: 0.09, under_dithered: false });
        let ev = a.on_report(&r);
        assert!(matches!(ev[..], [AutoEvent::Gains(_)]));
        assert!(a.on_report(&r).is_empty(), "gains applied once");
        a.finish("ok".into());
        assert!(!a.running());
    }

    #[test]
    fn cancel_ignores_late_reports_and_other_runs() {
        let mut a = AutoController::default();
        let id = a.start(true);
        assert!(a.cancel("tuning changed"));
        assert!(matches!(a.view, AutoView::Cancelled { .. }));
        assert!(!a.cancel("again"), "nothing to cancel twice");
        let mut late = report(id, AutoPhase::Done);
        late.result = Some(sample_classification());
        assert!(a.on_report(&late).is_empty());
        assert!(matches!(a.view, AutoView::Cancelled { .. }));
        // New run; a report of the old id is ignored, the new one followed.
        let id2 = a.start(false);
        assert_ne!(id, id2);
        assert_eq!(a.view, AutoView::Waiting);
        assert!(a.on_report(&late).is_empty());
        let mut r = report(id2, AutoPhase::Cancelled);
        r.message = Some("tuning changed".into());
        a.on_report(&r);
        assert!(matches!(a.view, AutoView::Cancelled { .. }));
        assert!(!a.running());
        a.start(true);
        a.abort("engine stopped");
        assert!(matches!(a.view, AutoView::Failed { .. }));
    }

    #[test]
    fn apply_lands_on_grid_and_sets_squelch() {
        let step = 25_000.0 / 3.0;
        assert_eq!(land_on_grid(118_008_400.0, step), step_from(118_008_400.0, step, 0));
        assert_eq!(land_on_grid(118_011_000.0, step), 118_011_000.0, "far from the grid: measured value");
        assert_eq!(land_on_grid(145_500_300.0, 12_500.0), 145_500_000.0);
        let mut c = sample_classification();
        assert_eq!(c.kind, SignalKind::Nfm);
        // Two seconds of synthetic NFM; take the width as measured.
        c.width_provisional = false;
        let p = plan_apply(&c, 145_300_000.0, 12_500.0, Some(-120.0));
        assert_eq!(p.mode, Some(Mode::Nfm));
        let bw = p.bandwidth_hz.unwrap();
        let sq = p.squelch_db.unwrap();
        assert!((sq - (-120.0 + 10.0 * bw.log10() + SQUELCH_MARGIN_DB)).abs() < 1e-3);
        assert!(p.summary.starts_with("Found: Narrow FM (NFM)\nconfidence "), "{}", p.summary);
        assert!(p.summary.lines().all(|l| l.chars().count() <= 36), "{}", p.summary);
        // The centre correction is small for a signal on the VFO.
        assert!((p.vfo_hz - 145_300_000.0).abs() < 2_000.0, "{}", p.vfo_hz);
    }

    /// No summary pairs "unknown" (or "carrier", "nothing") with a
    /// percentage, and a low-confidence kind reads as a guess.
    #[test]
    fn summaries_do_not_contradict_themselves() {
        let base = sample_classification();
        let plan = |kind: SignalKind, conf: f32, hint: bool, mode: Option<Mode>| {
            let mut c = base;
            c.kind = kind;
            c.confidence = conf;
            c.decided_by_hint = hint;
            c.mode = mode;
            plan_apply(&c, 126_750_000.0, 25_000.0 / 3.0, None).summary
        };
        // The user's case: Unknown at 98%, AM from the band plan.
        let s = plan(SignalKind::Unknown, 0.98, true, Some(Mode::Am));
        assert_eq!(s, "Signal present, type not recognised\nMode AM chosen from the band");
        assert!(!plan(SignalKind::Unknown, 0.98, false, None).contains('%'));
        assert_eq!(plan(SignalKind::Nfm, 0.35, true, Some(Mode::Am)), "Maybe Narrow FM (NFM) (confidence 35%)\nMode AM chosen from the band");
        assert_eq!(plan(SignalKind::Carrier, 0.99, true, Some(Mode::Nfm)), "Found an unmodulated carrier\nMode NFM chosen from the band");
        assert_eq!(plan(SignalKind::NoSignal, 0.9, true, None), "No signal to analyse\nno mode to apply");
        assert_eq!(plan(SignalKind::Tetra, 0.97, false, None), "Found: TETRA\nnothing to listen to");
        assert_eq!(plan(SignalKind::Tetra, 0.4, false, None), "Maybe TETRA (confidence 40%)\nnothing to listen to");
        assert!(plan(SignalKind::Am, 0.9, false, Some(Mode::Am)).starts_with("Found: AM\nconfidence 90%"));
        for k in [SignalKind::Unknown, SignalKind::Carrier, SignalKind::NoSignal, SignalKind::Nfm, SignalKind::Tetra, SignalKind::Am] {
            for conf in [0.2, 0.6, 0.98] {
                for hint in [false, true] {
                    let s = plan(k, conf, hint, Some(Mode::Am));
                    assert!(!s.contains("low confidence"), "{s}");
                    assert!(s.lines().count() <= 2 && s.lines().all(|l| l.chars().count() <= 40), "{s}");
                }
            }
        }
    }

    /// The tuning step belongs to the user: Auto and the scan's "listen"
    /// action (both use `apply_band_bandwidth` and `centre_grid`) leave it
    /// alone; a favourite carries its own.
    #[test]
    fn automatic_actions_never_change_the_step() {
        use crate::config::{mode_index, Settings};
        let mut s = Settings { step_hz: 100.0, ..Settings::default() };
        // 25 kHz-raster band (VHF maritime, 12.5 kHz channels) and the airband.
        apply_band_bandwidth(&mut s, 156_800_000.0, Mode::Nfm);
        apply_band_bandwidth(&mut s, 126_750_000.0, Mode::Am);
        assert_eq!(s.step_hz, 100.0);
        assert_eq!(s.bandwidths[mode_index(Mode::Nfm)], 12_500.0);
        assert_eq!(s.bandwidths[mode_index(Mode::Am)], 8_000.0);
        // The centre correction keeps the measured frequency: no snapping to
        // the nominal raster until the receiver is calibrated (the board's
        // crystal offset puts real channels off the raster).
        let g = centre_grid(156_800_000.0);
        assert_eq!(g, 1.0);
        assert_eq!(band_raster(156_800_000.0), Some(25_000.0));
        assert_eq!(land_on_grid(156_800_900.0, g), 156_800_900.0);
        assert_eq!(land_on_grid(173_761_316.0, centre_grid(173_761_316.0)), 173_761_316.0);
        // `land_on_grid` itself still snaps on a real grid.
        assert_eq!(land_on_grid(156_800_900.0, 25_000.0), 156_800_000.0);
        assert_eq!(land_on_grid(156_809_000.0, 25_000.0), 156_809_000.0);
        // Outside the channelized table (TV raster 8 MHz) or outside it at
        // all: the measured frequency.
        assert_eq!(centre_grid(600_000_000.0), 1.0);
        assert_eq!(land_on_grid(600_123_457.4, centre_grid(600_000_000.0)), 600_123_457.0);
        // The Auto plan with the user's 100 Hz step in force: the VFO moves to
        // the measured centre on the band grid, the step is not in the plan.
        let mut c = sample_classification();
        c.centre_offset_hz = Some(820.0);
        let p = plan_apply(&c, 156_800_000.0, centre_grid(156_800_000.0), None);
        assert_eq!(p.vfo_hz, 156_800_820.0, "the VFO goes to the measured centre, not to the nominal raster");
        // A favourite stores and restores its own step.
        let fav = crate::favorites::Favorite::from_settings("x".into(), &Settings { step_hz: 12_500.0, ..Settings::default() }, false);
        assert_eq!(fav.step_hz, 12_500.0);
    }

    /// Outside the table above 30 MHz a weak signal the classifier calls SSB
    /// with low confidence is not plausible there: it comes back "unknown"
    /// and the NFM hint decides.
    #[test]
    fn implausible_ssb_outside_the_table_ends_as_nfm() {
        let f = 40_000_000.0;
        assert_eq!(crate::bandplan::mode_hint(f), Some(Mode::Nfm));
        assert!(!crate::bandplan::plausible_kinds(f).contains(&SignalKind::Usb));
        let mut c = sample_classification();
        c.kind = SignalKind::Unknown;
        c.runner_up = Some(SignalKind::Usb);
        c.confidence = 0.6;
        c.decided_by_hint = true;
        c.mode = crate::bandplan::mode_hint(f);
        let p = plan_apply(&c, f, centre_grid(f), None);
        assert_eq!(p.summary, "Signal present, type not recognised\nMode NFM chosen from the band");
        assert_eq!(p.mode, Some(Mode::Nfm));
    }

    #[test]
    fn amplifier_short_lines_say_why() {
        use crate::ampdecide::{refusal_text, Refusal, Site};
        let t = refusal_text(Refusal::TooStrong(Site::FmBand), "strong signal estimated -22 dBm (±15 dB, margin 10 dB)");
        assert_eq!(amp_short(&t), "Amplifier not tried:\nsignal too strong in the FM band");
        let t = refusal_text(Refusal::TooStrong(Site::Here), "x");
        assert_eq!(amp_short(&t), "Amplifier not tried:\nsignal too strong close by");
        let t = refusal_text(Refusal::Unmeasurable(Site::Here), "x");
        assert_eq!(amp_short(&t), "Amplifier not tried:\nnot measurable even at minimum");
        assert_eq!(amp_short("left off: with the amplifier the converter saturates (0.20% of samples at the limit, 0.00% without)"), "Amplifier off: saturates the converter");
        for r in [Refusal::NoMeasure, Refusal::Unmeasurable(Site::Here), Refusal::Unmeasurable(Site::FmBand), Refusal::TooStrong(Site::Here), Refusal::TooStrong(Site::FmBand)] {
            for l in amp_short(&refusal_text(r, "d")).lines() {
                assert!(l.chars().count() <= 42, "{l}");
            }
        }
    }

    #[test]
    fn labels() {
        assert_eq!(kind_short(SignalKind::Tetra), "TETRA (digital voice, not listenable)");
        assert_eq!(kind_short(SignalKind::Carrier), "unmodulated carrier");
        let o = Outcome { gains: Gains { lna: 0, vga: 0 }, reason: Reason::OverloadAtMinimum, steps: 1, noise_lsb: 0.1, quantization_loss_db: 6.0, under_dithered: true };
        assert!(gains_label(&o, true).0.contains("switch off the RF amplifier"));
        assert!(!gains_label(&o, false).0.contains("switch off"));
        let o = Outcome { gains: Gains { lna: 24, vga: 0 }, reason: Reason::PeakLimited, steps: 3, noise_lsb: 0.6, quantization_loss_db: 1.6, under_dithered: false };
        let (t, d) = gains_label(&o, false);
        assert_eq!(t, "Gains set: LNA 24, VGA 0\nlimited by a strong nearby signal");
        assert!(d.contains("0.6 LSB") && d.contains("1.6 dB"), "{d}");
        let o = Outcome { gains: Gains { lna: 40, vga: 62 }, reason: Reason::MaxGain, steps: 8, noise_lsb: 0.3, quantization_loss_db: 3.0, under_dithered: true };
        assert_eq!(gains_label(&o, false).0, "Gains set: LNA 40, VGA 62\nat maximum: little signal arrives here");
        let o = Outcome { gains: Gains { lna: 40, vga: 8 }, reason: Reason::DitherReached, steps: 2, noise_lsb: 2.1, quantization_loss_db: 0.08, under_dithered: false };
        assert_eq!(gains_label(&o, false).0, "Gains set: LNA 40, VGA 8");
        assert!(!gains_label(&o, false).0.contains("LSB"), "no technical figures in the main text");
        assert_eq!(amp_short("amplifier on: +5 dB of signal-to-noise ratio (reference)"), "Amplifier on: +5 dB of S/N");
        assert_eq!(amp_short("left off: here it worsens by 9 dB"), "Amplifier off: worsens by 9 dB");
        assert_eq!(amp_short("left off: no useful advantage (+1 dB)"), "Amplifier off: no advantage");
    }
}
