//! Status bar: DSP load, dropped blocks, signal level meter, measured rate.

use std::sync::atomic::Ordering;

use eframe::egui::{self, pos2, vec2, Color32, CornerRadius, Rect, RichText, Sense, Stroke, Ui};

use super::{fmt, theme, EtereApp};
use crate::engine::{Command, RunState};

const METER_MIN: f32 = -120.0;
const METER_MAX: f32 = 0.0;

impl EtereApp {
    pub(super) fn status_bar(&mut self, ui: &mut Ui) {
        let mut meter_set = None;
        ui.horizontal(|ui| {
            let Some(e) = self.engine.as_ref().filter(|e| e.shared.state() == RunState::Running) else {
                ui.label(RichText::new("Reception stopped").weak());
                if let Some(w) = &self.warning {
                    ui.separator();
                    ui.colored_label(theme::WARN, w);
                }
                return;
            };
            let s = &e.shared.stats;
            let scanning = self.scan.running();
            let load = s.dsp_load_pct.get();
            // During a scan the load is expected to be high: no warning colours.
            let load_color = if scanning || load <= 40.0 { theme::AXIS_TEXT } else if load > 70.0 { theme::ERROR } else { theme::WARN };
            ui.label(RichText::new(format!("DSP {} %", fmt::num(load as f64, 0))).color(load_color))
                .on_hover_text("Load of the DSP thread (percentage of one core)");
            ui.separator();
            let dropped = s.dropped_blocks.load(Ordering::Relaxed);
            let ovr = s.device_overruns.load(Ordering::Relaxed);
            let text = if ovr == u64::MAX { format!("Lost {dropped}") } else { format!("Lost {dropped} · overrun {ovr}") };
            let bad = dropped > 0 || (ovr != u64::MAX && ovr > 0);
            ui.label(RichText::new(text).color(if bad { theme::WARN } else { theme::AXIS_TEXT }))
                .on_hover_text("Blocks dropped by the program · overruns reported by the HackRF firmware");
            if scanning {
                // Rate, audio and channel level mean nothing while scanning.
                ui.separator();
                ui.label(RichText::new("Scan running: listening paused").color(theme::ACCENT));
            } else {
                ui.separator();
                let rate = s.rate_measured.get() as f64;
                ui.label(RichText::new(format!("{} MS/s", fmt::num(rate / 1e6, 3))).color(theme::AXIS_TEXT))
                    .on_hover_text("Measured sample rate");
                ui.separator();
                let fill = s.audio_fill_ms.get();
                let und = e.shared.audio.underruns.load(Ordering::Relaxed);
                ui.label(RichText::new(format!("Audio {} ms", fmt::num(fill as f64, 0))).color(theme::AXIS_TEXT))
                    .on_hover_text(format!(
                        "Audio buffer fill; interruptions: {und}; drift correction: {} ppm",
                        fmt::num((s.trim.get() as f64 - 1.0) * 1e6, 0)
                    ));
            }
            if let Some(w) = &self.warning {
                ui.separator();
                ui.colored_label(theme::WARN, w);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !scanning {
                    let level = s.level_dbfs.get();
                    let open = s.squelch_open.load(Ordering::Relaxed);
                    let snr = s.snr_db.get();
                    let snr_text = if !snr.is_finite() {
                        "S/N  --".to_string()
                    } else if snr < 0.5 {
                        "S/N ≤ 0 dB".to_string()
                    } else {
                        format!("S/N {:>3} dB", fmt::num(snr as f64, 0))
                    };
                    ui.add_sized(
                        egui::vec2(86.0, 18.0),
                        egui::Label::new(RichText::new(snr_text).monospace().strong()),
                    )
                    .on_hover_text(
                        "Signal-to-noise ratio of the channel: power in the channel over the noise measured \
                         in the spectrum beside it (average of about 1 s). Useful to compare two settings.",
                    );
                    ui.separator();
                    ui.add_sized(egui::vec2(84.0, 18.0), egui::Label::new(RichText::new(format!("{} dBFS", fmt::num(level as f64, 1))).monospace()));
                    meter_set = level_meter(ui, level, self.squelch_mark(), open);
                    ui.label("Signal");
                    ui.separator();
                }
                self.adc_indicator(ui);
            });
        });
        // A click or drag on the level bar: the squelch, as with the slider.
        if let Some(db) = meter_set {
            // A threshold set on the bar is a manual one.
            if self.settings.squelch_auto {
                self.settings.squelch_auto = false;
                self.send(Command::SquelchAuto(false));
            }
            if !self.settings.squelch_on || db != self.settings.squelch_db {
                self.settings.squelch_on = true;
                self.settings.squelch_db = db;
                self.squelch_touched();
                self.send(Command::Squelch(self.squelch()));
            }
        }
    }
    /// ADC peak; turns red with "Saturation" while samples are clipping.
    fn adc_indicator(&self, ui: &mut Ui) {
        let peak = fmt::num(self.sat.peak_dbfs.max(-99.0) as f64, 0);
        let hover = "Peak at the converter (0 dBFS = full scale). «Saturation»: samples at the limit, \
                     gain too high: lower LNA/VGA, switch off the AMP or use Auto.";
        if self.sat.active {
            let text = RichText::new(format!(" SATURATION  ADC {peak} dBFS ")).strong().color(Color32::WHITE);
            ui.add(egui::Label::new(text.background_color(Color32::from_rgb(190, 30, 30)))).on_hover_text(hover);
        } else {
            let color = if self.sat.peak_dbfs > -6.0 { theme::WARN } else { theme::AXIS_TEXT };
            ui.label(RichText::new(format!("ADC {peak} dBFS")).monospace().color(color)).on_hover_text(hover);
        }
    }
}

/// Pointer x on the level bar (left edge, width) -> threshold, whole dBFS,
/// clamped to the bar's scale.
fn meter_db(x: f32, left: f32, width: f32) -> f32 {
    (METER_MIN + (x - left) / width.max(1.0) * (METER_MAX - METER_MIN)).clamp(METER_MIN, METER_MAX).round()
}

/// Level bar with the squelch mark. Clicking on the bar or dragging the mark
/// returns the new threshold (whole dB).
fn level_meter(ui: &mut Ui, level: f32, squelch: Option<f32>, open: bool) -> Option<f32> {
    let (rect, resp) = ui.allocate_exact_size(vec2(180.0, 12.0), Sense::click_and_drag());
    let to_db = |x: f32| meter_db(x, rect.left(), rect.width());
    let mut set = None;
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if resp.dragged() || resp.clicked() || resp.drag_started() {
        if let Some(pos) = resp.interact_pointer_pos() {
            set = Some(to_db(pos.x));
        }
    }
    if let Some(db) = set {
        if resp.dragged() {
            resp.show_tooltip_text(format!("Squelch {} dBFS", fmt::num(db as f64, 0)));
        }
    } else {
        resp.on_hover_text("Drag or click on the bar to set the squelch (yellow line).");
    }
    let squelch = set.or(squelch);
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(3), theme::READOUT_BG);
    let frac = |db: f32| ((db - METER_MIN) / (METER_MAX - METER_MIN)).clamp(0.0, 1.0);
    let w = rect.width() * frac(level);
    // (The squelch reads open whenever it is off.)
    let color = if !open { Color32::from_rgb(90, 100, 110) } else { theme::OK };
    p.rect_filled(Rect::from_min_size(rect.min, vec2(w, rect.height())), CornerRadius::same(3), color);
    if let Some(sq) = squelch {
        let x = rect.left() + rect.width() * frac(sq);
        p.line_segment([pos2(x, rect.top() - 2.0), pos2(x, rect.bottom() + 2.0)], Stroke::new(2.0, theme::WARN));
    }
    set
}

/// Clipping indicator with hysteresis: a single clipped sample does not
/// light it, sustained clipping does, and it stays on for `HOLD_S` after
/// the last clipping window so it cannot flicker.
#[derive(Clone, Debug)]
pub struct SatIndicator {
    last_seq: u64,
    /// Consecutive meter windows (~250 ms) with any clipping.
    streak: u32,
    hold_until: f64,
    pub active: bool,
    pub peak_dbfs: f32,
}

impl Default for SatIndicator {
    fn default() -> Self {
        SatIndicator { last_seq: u64::MAX, streak: 0, hold_until: f64::NEG_INFINITY, active: false, peak_dbfs: -200.0 }
    }
}

/// A window with at least this fraction of components at the rails counts
/// on its own (one sample in a 250 ms window at 8 MS/s and stride 8 is
/// ~2e-6; 1e-5 means sustained, not incidental, clipping).
pub const SAT_FRACTION: f32 = 1e-5;
/// Any clipping in this many consecutive windows counts too.
pub const SAT_STREAK: u32 = 2;
pub const HOLD_S: f64 = 2.0;

impl SatIndicator {
    /// Feeds the meter window `seq` (ignored if already seen) at time `now_s`.
    pub fn update(&mut self, seq: u64, clip_fraction: f32, peak_dbfs: f32, now_s: f64) {
        if seq != self.last_seq {
            self.last_seq = seq;
            self.peak_dbfs = peak_dbfs;
            if clip_fraction > 0.0 {
                self.streak += 1;
            } else {
                self.streak = 0;
            }
            if clip_fraction >= SAT_FRACTION || self.streak >= SAT_STREAK {
                self.hold_until = now_s + HOLD_S;
            }
        }
        self.active = now_s < self.hold_until;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_bar_pointer_to_threshold() {
        // A 180 px bar from x = 100: -120 dBFS at the left edge, 0 at the right.
        assert_eq!(meter_db(100.0, 100.0, 180.0), -120.0);
        assert_eq!(meter_db(280.0, 100.0, 180.0), 0.0);
        assert_eq!(meter_db(190.0, 100.0, 180.0), -60.0);
        // Whole dB: 1.5 px per dB.
        assert_eq!(meter_db(191.0, 100.0, 180.0), -59.0);
        assert_eq!(meter_db(190.6, 100.0, 180.0), -60.0);
        assert_eq!(meter_db(190.8, 100.0, 180.0), -59.0);
        // Clamped outside the bar (drag beyond its ends).
        assert_eq!(meter_db(20.0, 100.0, 180.0), -120.0);
        assert_eq!(meter_db(400.0, 100.0, 180.0), 0.0);
        for i in 0..=180 {
            let db = meter_db(100.0 + i as f32, 100.0, 180.0);
            assert_eq!(db, db.round());
            assert!((METER_MIN..=METER_MAX).contains(&db));
        }
    }

    #[test]
    fn saturation_hysteresis() {
        let mut s = SatIndicator::default();
        // One clipped sample in one window: off.
        s.update(1, 2e-6, -0.1, 0.0);
        assert!(!s.active);
        s.update(2, 0.0, -3.0, 0.25);
        assert!(!s.active);
        // The same window seen again does not count twice.
        s.update(3, 2e-6, -0.1, 0.5);
        s.update(3, 2e-6, -0.1, 0.55);
        assert!(!s.active);
        // Sustained light clipping (two windows in a row): on.
        s.update(4, 3e-6, -0.1, 0.75);
        assert!(s.active);
        // Stays on through clean windows for the hold time, then off.
        s.update(5, 0.0, -8.0, 1.0);
        assert!(s.active);
        s.update(6, 0.0, -8.0, 2.7);
        assert!(s.active);
        s.update(7, 0.0, -8.0, 2.8);
        assert!(!s.active);
        // Heavy clipping in a single window: on at once.
        s.update(8, 1e-3, 0.0, 3.0);
        assert!(s.active);
        assert_eq!(s.peak_dbfs, 0.0);
    }
}
