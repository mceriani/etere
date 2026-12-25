//! "Scansione" tab: range, presets, threshold, start/stop, progress and the
//! results list (sortable; a click on a row tunes it, previous / next step
//! through the visible rows; save to favourites, CSV export).

use std::time::Instant;

use eframe::egui::{self, Align, Layout, RichText, Ui};
use etere_dsp::LogEntry;

use super::{fmt, theme, EtereApp};
use crate::autologic;
use crate::bandplan;
use crate::config;
use crate::freqcal;
use crate::engine::{Command, ScanRequest};
use crate::favorites::{self, Favorite};
use crate::scanfmt::{self, Group, SortKey};

pub struct ScanUi {
    next_id: u32,
    id: u32,
    running: bool,
    start_text: String,
    stop_text: String,
    threshold: f32,
    sort: SortKey,
    pub entries: Vec<LogEntry>,
    pub passes: u32,
    seq: u64,
    progress: String,
    message: Option<(String, bool)>,
    save_prompt: Option<(LogEntry, String)>,
    started: Option<Instant>,
    /// Composite view (absolute Hz).
    pub view_center: f64,
    pub view_span: f64,
    pub range: (f64, f64),
    pub(super) show: scanfmt::Show,
    under_dithered: u32,
    chunks: u32,
    amp_summary: Option<String>,
    amp_detail: String,
    /// The row tuned last (entry id): highlighted, the base of previous /
    /// next; and what was said about it (shown under the controls).
    tuned: Option<u32>,
    tune_note: Option<(String, bool)>,
    /// Scroll the tuned row into view once (after previous / next).
    scroll_to_tuned: bool,
    /// Frequency correction in force when the scan started: the rows were
    /// measured in that frame.
    scan_ppm: f32,
    /// The board's error measured from this scan's rows (scan frame).
    estimate: Option<freqcal::Measure>,
    /// The board's absolute error (correction + missing) from the last
    /// valid estimate of the session; never saved.
    session_error_ppm: Option<f64>,
}

impl Default for ScanUi {
    fn default() -> Self {
        ScanUi {
            next_id: 1,
            id: 0,
            running: false,
            start_text: "118".into(),
            stop_text: "137".into(),
            threshold: 10.0,
            sort: SortKey::Frequency,
            entries: Vec::new(),
            passes: 0,
            seq: u64::MAX,
            progress: String::new(),
            message: None,
            save_prompt: None,
            started: None,
            view_center: 127.5e6,
            view_span: 19e6,
            range: (118e6, 137e6),
            show: scanfmt::Show::default(),
            under_dithered: 0,
            chunks: 0,
            amp_summary: None,
            amp_detail: String::new(),
            tuned: None,
            tune_note: None,
            scroll_to_tuned: false,
            scan_ppm: 0.0,
            estimate: None,
            session_error_ppm: None,
        }
    }
}

impl ScanUi {
    pub fn running(&self) -> bool {
        self.running
    }

    /// The central plot shows the composite while a scan runs.
    pub fn showing(&self) -> bool {
        self.running
    }

    pub fn set_range(&mut self, a: f64, b: f64) {
        self.start_text = fmt::num(a.min(b) / 1e6, 3);
        self.stop_text = fmt::num(a.max(b) / 1e6, 3);
    }

    /// The line shown after tuning a row (tests print it).
    pub fn tune_note_text(&self) -> Option<(String, bool)> {
        self.tune_note.clone()
    }

    /// A row's frequency in the current frame and, when it is on a
    /// channel (see `freqcal::channel`), the channel's frequency.
    pub fn row_freq(&self, e: &LogEntry) -> (f64, Option<f64>) {
        let now = crate::freqcorr::ppm() as f64;
        let hz = freqcal::convert(e.centre_hz, self.scan_ppm as f64, now);
        let cal = freqcal::calibrated(self.session_error_ppm, now);
        (hz, freqcal::row_of(e, hz).and_then(|r| freqcal::channel(&r, cal)))
    }

    /// The frequency a click on the row tunes: the channel, or the measured
    /// frequency (current frame, rounded to 1 Hz).
    pub fn tune_freq(&self, e: &LogEntry) -> f64 {
        let (hz, ch) = self.row_freq(e);
        ch.unwrap_or_else(|| autologic::land_on_grid(hz, autologic::centre_grid(hz)))
    }

    /// Recomputes the estimate from the rows (after they change).
    fn update_estimate(&mut self) {
        let rows: Vec<freqcal::Row> = self.entries.iter().filter_map(|e| freqcal::row_of(e, e.centre_hz)).collect();
        let m = freqcal::estimate(&rows);
        if let Some(v) = m.valid() {
            self.session_error_ppm = Some(self.scan_ppm as f64 + v.missing_ppm);
        }
        self.estimate = Some(m);
    }

    /// The offer: this scan's valid estimate, the correction missing in
    /// the current frame and the value the button would set, when at least
    /// `OFFER_MIN_PPM` is missing.
    pub fn offer(&self) -> Option<(freqcal::Estimate, f64, f32)> {
        let v = self.estimate?.valid()?;
        let now = crate::freqcorr::ppm() as f64;
        let missing = self.scan_ppm as f64 + v.missing_ppm - now;
        let new = freqcal::applied_value(now, missing);
        (missing.abs() >= freqcal::OFFER_MIN_PPM && new as f64 != now).then_some((v, missing, new))
    }

    pub fn on_engine_stopped(&mut self) {
        self.running = false;
    }

    fn parse_range(&self) -> Result<(f64, f64), String> {
        let p = |s: &str| s.trim().replace(',', ".").parse::<f64>().ok().map(|v| v * 1e6);
        let (Some(a), Some(b)) = (p(&self.start_text), p(&self.stop_text)) else {
            return Err("start and stop in MHz, e.g. 118 and 137".into());
        };
        if !(1e6..=6e9).contains(&a) || !(1e6..=6e9).contains(&b) {
            return Err("the range must lie between 1 MHz and 6 GHz".into());
        }
        if b - a < 1e6 {
            return Err("the stop must exceed the start by at least 1 MHz".into());
        }
        Ok((a, b))
    }
}

impl EtereApp {
    pub(super) fn start_scan(&mut self) {
        let (a, b) = match self.scan.parse_range() {
            Ok(r) => r,
            Err(e) => {
                self.scan.message = Some((e, false));
                return;
            }
        };
        self.cancel_auto("scan started");
        if !self.running() {
            self.start_engine_now();
        }
        let id = self.scan.next_id;
        self.scan.next_id += 1;
        self.scan.id = id;
        self.scan.running = true;
        self.scan.entries.clear();
        self.scan.passes = 0;
        self.scan.seq = u64::MAX;
        self.scan.message = None;
        self.scan.started = Some(Instant::now());
        self.scan.tuned = None;
        self.scan.tune_note = None;
        self.scan.scan_ppm = crate::freqcorr::ppm();
        self.scan.estimate = None;
        self.scan.range = (a, b);
        self.scan.view_center = (a + b) / 2.0;
        self.scan.view_span = b - a;
        self.scan.progress = "Starting…".into();
        self.settings.right_panel_open = true;
        self.settings.right_tab = 1;
        let mut req = ScanRequest::new(id, a, b, self.scan.threshold);
        req.try_amp = self.settings.amp_auto_allowed;
        self.send(Command::ScanStart(req));
    }

    pub(super) fn stop_scan(&mut self) {
        if self.scan.running {
            self.scan.running = false;
            self.send(Command::ScanStop);
        }
    }

    pub(super) fn poll_scan(&mut self) {
        let Some(e) = &self.engine else { return };
        if self.scan.id == 0 {
            return;
        }
        let s = e.shared.lock_scan();
        if s.id != self.scan.id {
            return;
        }
        if s.seq != self.scan.seq {
            self.scan.seq = s.seq;
            if let Some(sc) = s.scanner.as_ref() {
                self.scan.entries.clear();
                self.scan.entries.extend_from_slice(sc.log().entries());
                scanfmt::sort_entries(&mut self.scan.entries, self.scan.sort);
                self.scan.passes = sc.passes_completed();
                self.scan.update_estimate();
            }
            self.scan.under_dithered = s.under_dithered_chunks;
            self.scan.chunks = s.chunks;
            if s.amp_texts.is_empty() {
                self.scan.amp_summary = None;
            } else {
                let on = s.amp_texts.iter().filter(|(_, t)| t.starts_with("amplifier on")).count();
                self.scan.amp_summary = Some(format!("Amplifier: on at {on} tunings of {}", s.amp_texts.len()));
                self.scan.amp_detail = s.amp_texts.iter().map(|(c, t)| format!("{} MHz: {t}", fmt::num(c / 1e6, 3))).collect::<Vec<_>>().join("\n");
            }
            if let Some(err) = &s.error {
                self.scan.message = Some((format!("Scan interrupted: {err}"), false));
            }
            if self.scan.running && !s.running {
                self.scan.running = false;
            }
        }
        let elapsed = self.scan.started.map_or(0, |t| t.elapsed().as_secs());
        let pass = s.pass_seconds.len() + 1;
        let last = s.pass_seconds.last().map(|p| format!(" · last pass {} s", fmt::num(*p, 1))).unwrap_or_default();
        let what = if s.activity == "scan" || s.activity.is_empty() {
            format!("tuning {}/{}", s.tune_index.min(s.tunes), s.tunes)
        } else {
            s.activity.clone()
        };
        self.scan.progress = format!("Pass {pass} · {what} · {}:{:02}{last}", elapsed / 60, elapsed % 60);
    }

    /// Stops the scan and tunes a result. A listenable type sets its mode;
    /// DMR, TETRA and telemetry set NFM, where their decoders run; another
    /// type with nothing to listen to leaves the mode and says why; a
    /// signal not identified gets the band plan's mode.
    pub(super) fn tune_to_entry(&mut self, e: &LogEntry) {
        self.stop_scan();
        let t = scanfmt::type_info(e);
        let f = self.scan.tune_freq(e);
        let freq = format!("{} MHz", fmt::num(f / 1e6, 4));
        let band_mode = bandplan::lookup(e.centre_hz).and_then(|b| b.mode).or(bandplan::mode_hint(e.centre_hz));
        // DMR, TETRA, P25 and telemetry are decoded while listening (tab
        // "Digital"): a narrow mode, since the decoders do not run in WFM.
        let decoded = t.text == "TETRA" || t.text == "DMR" || t.text == "P25" || t.text == scanfmt::TELEMETRY;
        let (mode, note, ok) = if let Some(m) = t.mode {
            (Some(m), format!("{freq}: {}", t.text), true)
        } else if decoded {
            (Some(etere_dsp::Mode::Nfm), format!("{freq}: {}, decoding in the Digital tab", t.text), true)
        } else if !t.why_not.is_empty() {
            (None, format!("{freq}: {}", t.why_not), false)
        } else if band_mode.is_some() {
            (band_mode, format!("{freq}: {}, mode chosen from the band", t.text), false)
        } else {
            (None, format!("{freq}: {}, mode unchanged", t.text), false)
        };
        if let Some(m) = mode {
            // The band's channel width; the tuning step stays the user's.
            autologic::apply_band_bandwidth(&mut self.settings, e.centre_hz, m);
            if m != self.mode() {
                self.set_mode(m);
            } else {
                self.send(Command::Bandwidth(self.settings.bandwidth()));
            }
        }
        crate::applog!(
            "scansione: sintonizzato su {:.0} Hz (voce {:.6} MHz, {:?}, {}, {:.1} dB sul rumore, larghezza {:.1} kHz, vista {}/{}), modo {}",
            f,
            e.centre_hz / 1e6,
            scanfmt::group(e),
            t.text,
            e.snr_db,
            e.width_hz / 1e3,
            e.observations,
            e.looked,
            mode.map(crate::config::mode_name).unwrap_or("invariato")
        );
        self.scan.tuned = Some(e.id);
        self.last_list = super::right::ListKind::Scan;
        self.scan.tune_note = Some((note, ok));
        self.tune(f);
        // A DMR row: the analogue audio of the channel waits for a DMR sync
        // at every squelch opening (no 4FSK buzz before the decoded voice).
        if t.text == "DMR" {
            self.send(Command::DmrHint);
        }
        // A TETRA row: the analogue audio (only hiss on a TETRA carrier) is
        // paused from now on, while TETRA is recognised there.
        #[cfg(feature = "tetra-voice")]
        if t.text == "TETRA" {
            self.send(Command::TetraHint);
        }
        // Nothing measured yet: the standard width, then the measurement
        // widens it as the signal demands.
        self.start_width_follow(false);
    }

    /// "Applica correzione": sets the frequency correction to the value
    /// offered (what the side panel's control does) and stops the scan like
    /// a click on a row. The rows stay, shown in the new frame. Returns the
    /// value set, if there was an offer.
    pub(super) fn apply_scan_correction(&mut self) -> Option<f32> {
        let (_, _, new) = self.scan.offer()?;
        self.stop_scan();
        self.set_freq_correction(new);
        crate::applog!("scansione: correzione di frequenza applicata {} ppm", freqcal::ppm_text(new as f64));
        self.scan.message = Some((format!("Frequency correction set to {} ppm", freqcal::ppm_text(new as f64)), true));
        Some(new)
    }

    /// The visible rows in the list's order.
    fn visible_rows(&self) -> Vec<LogEntry> {
        let show = self.scan.show;
        self.scan.entries.iter().filter(|e| scanfmt::visible(e, show)).copied().collect()
    }

    /// Tunes the visible row `step` places from the last tuned one (the
    /// first or last row if none was tuned or it is no longer shown).
    fn tune_step(&mut self, step: isize) {
        self.scan_move(super::keys::RowMove::By(step as i64));
    }

    /// Moves through the visible rows (buttons and keys): tunes the row
    /// reached, as a click on it does; nothing at the ends.
    pub(super) fn scan_move(&mut self, mv: super::keys::RowMove) {
        let rows = self.visible_rows();
        let at = self.scan.tuned.and_then(|id| rows.iter().position(|e| e.id == id));
        let Some(i) = super::keys::move_index(at, rows.len(), mv) else { return };
        if at == Some(i) {
            return;
        }
        self.scan.scroll_to_tuned = true;
        self.tune_to_entry(&rows[i]);
    }

    /// Test runs (`--keys`): the tuned row among the visible ones.
    pub(super) fn scan_position_text(&self) -> String {
        let rows = self.visible_rows();
        match self.scan.tuned.and_then(|id| rows.iter().position(|e| e.id == id)) {
            Some(i) => format!("Scan list, row {} of {} ({:.0} Hz)", i + 1, rows.len(), self.scan.tune_freq(&rows[i])),
            None => format!("Scan list, no row chosen ({} rows visible)", rows.len()),
        }
    }

    /// Tunes the `n`-th visible row (1-based), for `--scan-pick`.
    pub(super) fn tune_visible_row(&mut self, n: usize) -> bool {
        let rows = self.visible_rows();
        match rows.get(n.saturating_sub(1)) {
            Some(e) => {
                self.scan.scroll_to_tuned = true;
                self.tune_to_entry(e);
                true
            }
            None => false,
        }
    }

    pub(super) fn scan_tab(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        let running = self.scan.running;
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal(|ui| {
                ui.label("From");
                ui.add(egui::TextEdit::singleline(&mut self.scan.start_text).desired_width(64.0));
                ui.label("to");
                ui.add(egui::TextEdit::singleline(&mut self.scan.stop_text).desired_width(64.0));
                ui.label("MHz");
                let mut chosen: Option<&bandplan::Band> = None;
                egui::ComboBox::from_id_salt("scan_preset").selected_text("Bands").width(90.0).show_ui(ui, |ui| {
                    for b in bandplan::presets() {
                        let label = format!("{} ({}–{} MHz)", b.name, fmt::num(b.lo_hz / 1e6, 1), fmt::num(b.hi_hz / 1e6, 1));
                        if ui.selectable_label(false, label).clicked() {
                            chosen = Some(b);
                        }
                    }
                });
                if let Some(b) = chosen {
                    self.scan.set_range(b.lo_hz, b.hi_hz);
                }
            });
            ui.horizontal(|ui| {
                ui.spacing_mut().slider_width = 120.0;
                ui.add(egui::Slider::new(&mut self.scan.threshold, 4.0..=30.0).text("threshold").suffix(" dB").fixed_decimals(0))
                    .on_hover_text("A signal is detected when it exceeds the estimated noise by these dB");
            });
        });
        ui.horizontal(|ui| {
            if running {
                if ui.add(egui::Button::new(RichText::new("Stop scan").strong()).fill(egui::Color32::from_rgb(120, 40, 40))).clicked() {
                    self.stop_scan();
                }
                ui.label(RichText::new("listening paused").size(12.0).weak());
            } else if ui.add(egui::Button::new(RichText::new("Start scan").strong()).fill(egui::Color32::from_rgb(30, 100, 60))).clicked() {
                self.start_scan();
            }
        });
        if running {
            ui.label(RichText::new(&self.scan.progress).size(12.0).color(theme::ACCENT));
        }
        if let Some((m, ok)) = &self.scan.message {
            ui.label(RichText::new(m).size(12.0).color(if *ok { theme::OK } else { theme::ERROR }));
        }
        if let Some((m, ok)) = &self.scan.tune_note {
            let t = RichText::new(m).size(12.0);
            ui.label(if *ok { t.color(theme::OK) } else { t });
        }
        if self.scan.under_dithered > 0 {
            ui.label(
                RichText::new(format!(
                    "Warning: {} tunings of {} with little noise at the converter:\nweak signals may be missed (gains redone at the next pass).",
                    self.scan.under_dithered, self.scan.chunks
                ))
                .size(12.0)
                .color(theme::WARN),
            );
        }
        if let Some(a) = &self.scan.amp_summary {
            ui.label(RichText::new(a).size(12.0).weak()).on_hover_text(self.scan.amp_detail.as_str());
        }
        self.scan_save_prompt(ui);
        if self.scan.entries.is_empty() {
            if !running {
                ui.label(RichText::new("No results: the scan repeats its passes until you stop it.").weak());
            }
            return;
        }
        let count = |g: Group| self.scan.entries.iter().filter(|e| scanfmt::group(e) == g).count();
        let (n_unconf, n_noise, n_art, n_wide) = (count(Group::Unconfirmed), count(Group::Noise), count(Group::Artefact), count(Group::WideDigital));
        let show = self.scan.show;
        let n_shown = self.scan.entries.iter().filter(|e| scanfmt::visible(e, show)).count();
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{n_shown} signals")).strong());
            ui.label(RichText::new(format!("in {} passes", self.scan.passes)).weak());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("Export CSV").on_hover_text("All entries, hidden ones too").clicked() {
                    self.export_csv();
                }
            });
        });
        if let Some((v, missing, new)) = self.scan.offer() {
            ui.label(RichText::new(freqcal::offer_text(&v, missing, new)).size(12.0).color(theme::WARN)).on_hover_text(
                "Measured from the confirmed signals on the channels of their band (12.5 or 25 kHz): \
                 most of them fall shifted by the same fraction. The correction is not applied by itself",
            );
            if ui
                .button("Apply correction")
                .on_hover_text("Sets the frequency correction (like the control in the left panel) and stops the scan")
                .clicked()
            {
                self.apply_scan_correction();
            }
        }
        // Unobtrusive toggles, each with its count and its reason.
        let small = |s: String| RichText::new(s).size(12.0);
        let n_await = self.scan.entries.iter().filter(|e| scanfmt::awaiting_check(e)).count();
        let n_unrec = self.scan.entries.iter().filter(|e| scanfmt::present_unrecognised(e)).count();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Show also:").size(12.0).weak());
            ui.checkbox(&mut self.scan.show.unrecognised, small(format!("present, not recognised ({n_unrec})"))).on_hover_text(
                "Signals that are really there (seen again at another sample rate too) but whose content is not understood yet:                  carrier, modulation without measured speech, unknown type, not analysed yet.                  They become confirmed when the content is recognised",
            );
        });
        ui.horizontal(|ui| {
            let n_other = n_unconf - n_unrec;
            let label = if n_await > 0 { format!("not confirmed ({n_other}: {n_await} to be verified)") } else { format!("not confirmed ({n_other})") };
            ui.checkbox(&mut self.scan.show.unconfirmed, small(label)).on_hover_text(
                "Seen only once and weak: they become confirmed if they repeat. To be verified: seen several times, waiting for the                  check at another sample rate (they could be copies of a strong signal)",
            );
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.scan.show.noise, small(format!("noise floor ({n_noise})"))).on_hover_text(
                "Wide, weak rises of the noise, from the place or from the receiver itself (for example \
                 interference coming from the USB cable): they are not signals",
            );
            ui.checkbox(&mut self.scan.show.artefacts, small(format!("interference ({n_art})")))
                .on_hover_text("Rows made by the HackRF itself, not signals at the antenna; the reason is in each row's hover text");
        });
        if n_wide > 0 {
            ui.checkbox(&mut self.scan.show.wide, small(format!("digital TV and radio, telephony ({n_wide})"))).on_hover_text(
                "Pieces of wide digital transmissions (TV, DAB radio, telephony) that the scan sees in fragments: \
                 nothing to listen to",
            );
        }
        ui.horizontal(|ui| {
            if ui.button("« previous").on_hover_text("Tunes the row before the one being heard").clicked() {
                self.tune_step(-1);
            }
            if ui.button("next »").on_hover_text("Tunes the row after the one being heard").clicked() {
                self.tune_step(1);
            }
        });
        self.scan_table(ui);
    }

    /// Results as a table with fixed column widths (aligned, one line per
    /// row); the type column takes what is left, then the "+" button. A
    /// click anywhere on a row tunes it; listenable rows are green.
    fn scan_table(&mut self, ui: &mut Ui) {
        const H: f32 = 20.0;
        const ACTIONS_W: f32 = 26.0;
        let gap = ui.spacing().item_spacing.x;
        let fixed: [(f32, &str, bool); 4] = [(66.0, "MHz", true), (34.0, "kHz", true), (26.0, "dB", true), (36.0, "act.", true)];
        // A margin of a few points: a row wider than the panel would make the
        // resizable panel grow by itself.
        let type_w = (ui.available_width() - fixed.iter().map(|c| c.0 + gap).sum::<f32>() - ACTIONS_W - gap - 12.0).max(96.0);
        let cols = [fixed[0], fixed[1], fixed[2], fixed[3], (type_w, "type", false)];
        let sorts = [Some(SortKey::Frequency), None, Some(SortKey::Level), Some(SortKey::Activity), None];
        let hover = [
            "Centre frequency (click: sort)",
            "Width at -15 dB from the peak",
            "Level over the noise, dB (click: sort)",
            "Fraction of the observations in which it was present (click: sort)",
            "What it is, from the snapshots taken during the scan; «to be analysed» until it has been caught transmitting. Click on a row: you hear it",
        ];
        let cell = |ui: &mut Ui, w: f32, text: RichText, right: bool| -> egui::Response {
            let layout = if right { Layout::right_to_left(Align::Center) } else { Layout::left_to_right(Align::Center) };
            ui.allocate_ui_with_layout(egui::vec2(w, H), layout, |ui| {
                ui.set_min_size(egui::vec2(w, H));
                ui.set_max_width(w);
                ui.add(egui::Label::new(text).wrap_mode(egui::TextWrapMode::Extend).sense(egui::Sense::click()))
            })
            .inner
        };
        // Header.
        ui.horizontal(|ui| {
            for (k, &(w, name, right)) in cols.iter().enumerate() {
                let active = sorts[k] == Some(self.scan.sort);
                let t = RichText::new(name).size(12.0).strong();
                let t = if active { t.color(theme::ACCENT) } else { t };
                if cell(ui, w, t, right).on_hover_text(hover[k]).clicked() {
                    if let Some(s) = sorts[k] {
                        self.scan.sort = s;
                        scanfmt::sort_entries(&mut self.scan.entries, s);
                    }
                }
            }
        });
        let mut tune: Option<LogEntry> = None;
        let mut save: Option<LogEntry> = None;
        let show = self.scan.show;
        let by_freq = self.scan.sort == SortKey::Frequency;
        let tuned = self.scan.tuned;
        let scroll_to = std::mem::take(&mut self.scan.scroll_to_tuned);
        let scan = &self.scan;
        // Row cells: hover text, a click tunes.
        let row_cell = |ui: &mut Ui, w: f32, text: RichText, right: bool| -> egui::Response {
            let layout = if right { Layout::right_to_left(Align::Center) } else { Layout::left_to_right(Align::Center) };
            ui.allocate_ui_with_layout(egui::vec2(w, H), layout, |ui| {
                ui.set_min_size(egui::vec2(w, H));
                ui.set_max_width(w);
                ui.add(egui::Label::new(text).wrap_mode(egui::TextWrapMode::Truncate).sense(egui::Sense::click()))
            })
            .inner
        };
        egui::ScrollArea::vertical().id_salt("scan_results").auto_shrink([false, false]).show(ui, |ui| {
            let mut last_band: Option<&str> = None;
            for (row, e) in scan.entries.iter().filter(|e| scanfmt::visible(e, show)).enumerate() {
                let band = bandplan::service_name(e.centre_hz);
                if by_freq && band != last_band {
                    last_band = band;
                    ui.label(RichText::new(scanfmt::band_label(e.centre_hz)).size(11.5).italics().weak());
                }
                let rect = ui.available_rect_before_wrap();
                let bg = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), H));
                // The row itself (gaps between cells) also tunes.
                let row_resp = ui.interact(bg, ui.make_persistent_id(("scan_row", e.id)), egui::Sense::click());
                let is_tuned = tuned == Some(e.id);
                if is_tuned {
                    ui.painter().rect_filled(bg, 2.0, theme::ACCENT_DIM);
                } else if row_resp.hovered() {
                    ui.painter().rect_filled(bg, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
                } else if row % 2 == 1 {
                    ui.painter().rect_filled(bg, 2.0, ui.visuals().faint_bg_color);
                }
                let group = scanfmt::group(e);
                let reason = scanfmt::artefact_label(e);
                let ti = scanfmt::type_info(e);
                let (hz, channel) = scan.row_freq(e);
                let tip = {
                    let mut s = match channel {
                        Some(ch) => format!("channel {} (measured {}) · {}", fmt::mhz_auto(ch), fmt::mhz_auto(hz), scanfmt::state_label(e)),
                        None => format!("{} · {}", fmt::mhz_auto(hz), scanfmt::state_label(e)),
                    };
                    let b = scanfmt::band_label(e.centre_hz);
                    if !b.is_empty() {
                        s.push_str(&format!("\n{b}"));
                    }
                    if let Some(a) = &reason {
                        s.push_str(&format!("\n{a}"));
                    }
                    s.push_str(&format!("\n{}", ti.hover));
                    s.push_str(&format!("\nobserved {} times of {}", e.observations, e.looked));
                    s.push_str(&format!(
                        "\nseen from both tunings in {} passes, contradicted by the other in {}",
                        e.corroborated, e.contradicted
                    ));
                    s.push_str("\nclick: listen · up/down arrows: scroll");
                    s
                };
                // Green (listenable) only for confirmed rows.
                let plain = group == Group::Confirmed;
                let listenable = ti.look == scanfmt::Look::Listenable && plain;
                let style = |t: RichText| {
                    if listenable {
                        t.color(theme::OK)
                    } else if plain {
                        t
                    } else {
                        t.weak()
                    }
                };
                let mut clicked = row_resp.clicked();
                let r = ui.horizontal(|ui| {
                    let mut r = row_cell(ui, cols[0].0, style(RichText::new(fmt::num(channel.unwrap_or(hz) / 1e6, 4)).monospace()), true).on_hover_text(&tip);
                    r |= row_cell(ui, cols[1].0, style(RichText::new(fmt::num(e.width_hz / 1e3, 1)).monospace()), true);
                    r |= row_cell(ui, cols[2].0, style(RichText::new(fmt::num(e.snr_db as f64, 0)).monospace()), true);
                    r |= row_cell(ui, cols[3].0, style(RichText::new(format!("{:.0}%", e.seen_fraction() * 100.0)).monospace()), true);
                    let kind = match group {
                        Group::Artefact => RichText::new(scanfmt::artefact_short(e)).color(theme::WARN),
                        Group::Noise => RichText::new("noise floor").weak(),
                        _ => {
                            let t = RichText::new(scanfmt::type_column(e, &ti));
                            match ti.look {
                                scanfmt::Look::Listenable if plain => t.color(theme::OK),
                                scanfmt::Look::Listenable => t.weak(),
                                scanfmt::Look::Dim => t.weak(),
                                scanfmt::Look::Pending => t.weak().italics(),
                                scanfmt::Look::Normal if plain => t.color(theme::ACCENT),
                                scanfmt::Look::Normal => t.weak(),
                            }
                        }
                    };
                    r |= row_cell(ui, cols[4].0, kind.size(12.5), false).on_hover_text(&tip);
                    if ui
                        .add(egui::Button::new(RichText::new("+").size(14.0)).min_size(egui::vec2(ACTIONS_W, H - 2.0)))
                        .on_hover_text("Save in the favourites")
                        .clicked()
                    {
                        save = Some(*e);
                    }
                    r
                });
                clicked |= r.inner.clicked();
                if clicked {
                    tune = Some(*e);
                }
                if is_tuned && scroll_to {
                    r.response.scroll_to_me(Some(Align::Center));
                }
            }
        });
        if let Some(e) = tune {
            self.tune_to_entry(&e);
        }
        if let Some(e) = save {
            self.scan.save_prompt = Some((e, favorites::default_name(self.scan.tune_freq(&e))));
        }
    }    /// Asks the label for a favourite created from a scan result.
    fn scan_save_prompt(&mut self, ui: &mut Ui) {
        let Some(at) = self.scan.save_prompt.as_ref().map(|(e, _)| self.scan.tune_freq(e)) else { return };
        let Some((_, name)) = &mut self.scan.save_prompt else { return };
        ui.separator();
        ui.label(format!("Favourite name for {}", fmt::mhz_auto(at)));
        let r = ui.add(egui::TextEdit::singleline(name).desired_width(f32::INFINITY));
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let (mut save, mut cancel) = (enter, false);
        ui.horizontal(|ui| {
            save |= ui.button("Save").clicked();
            cancel = ui.button("Cancel").clicked();
        });
        if cancel {
            self.scan.save_prompt = None;
        } else if save {
            let (e, name) = self.scan.save_prompt.take().unwrap();
            let mut s = self.settings.clone();
            s.vfo_hz = self.scan.tune_freq(&e);
            let band = bandplan::lookup(e.centre_hz);
            let measured = scanfmt::type_info(&e).mode;
            if let Some(m) = measured.or(band.and_then(|b| b.mode)) {
                s.mode = config::mode_name(m).to_string();
                if let Some(b) = band.filter(|b| b.mode == Some(m)) {
                    s.bandwidths[config::mode_index(m)] = b.bw_hz;
                }
            }
            let mut label = favorites::clean_name(&name);
            if label.is_empty() {
                label = favorites::default_name(s.vfo_hz);
            }
            self.favorites.list.push(Favorite::from_settings(label.clone(), &s, self.amp));
            if !self.automated {
                if let Err(err) = favorites::save(&self.favorites) {
                    self.scan.message = Some((err, false));
                    return;
                }
            }
            self.scan.message = Some((format!("Saved in the favourites: {label}"), true));
        }
    }

    fn export_csv(&mut self) {
        let dir = dirs::document_dir().unwrap_or_else(std::env::temp_dir).join("Etere");
        let (a, b) = self.scan.range;
        let base = format!("scan_{}-{}MHz", fmt::num(a / 1e6, 3), fmt::num(b / 1e6, 3));
        let mut path = dir.join(format!("{base}.csv"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.csv"));
            k += 1;
        }
        let csv = scanfmt::to_csv(&self.scan.entries, self.scan.passes, |e| self.scan.row_freq(e));
        let r = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, csv));
        self.scan.message = Some(match r {
            Ok(()) => (format!("CSV saved in {}", path.display()), true),
            Err(e) => (format!("CSV not saved: {e}"), false),
        });
    }
}
