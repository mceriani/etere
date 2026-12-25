//! Right-hand panel with three tabs: "Preferiti" (favourites), "Scansione"
//! (filled by phase 2, part B) and "Digitale" (DMR / TETRA decoding of the
//! tuned channel).

use eframe::egui::{self, Align, Key, Layout, RichText, Ui};

use super::keys::{move_index, RowMove};
use super::{fmt, theme, EtereApp};
use crate::engine::digital::{DigitalReport, DigitalSetting};
use crate::engine::Command;
use crate::favorites::{self, Favorite};
use etere_dsp::digital::System;

#[derive(Default)]
pub struct RightState {
    /// Favourite being renamed and the edited name.
    rename: Option<(usize, String)>,
    /// Favourite whose "Elimina" was clicked once (asks for confirmation).
    confirm_delete: Option<usize>,
    error: Option<String>,
    /// Name being typed for a new favourite ("Salva frequenza attuale").
    new_name: Option<String>,
    focus_new: bool,
    /// Copy of the digital decoder's report, refreshed when it changes.
    pub(super) digital: Option<DigitalReport>,
    /// Test runs: "Sistema" and "Identità" as shown, and whether the
    /// "Chiamata" row was (last frame of the Digitale tab).
    pub(super) shown_rows: Option<(String, String, bool)>,
    /// The favourite recalled last (click or keys): where the arrow keys
    /// continue from, even after the user retuned by hand.
    fav_cursor: Option<usize>,
    /// Scroll the cursor's favourite into view once (after a key).
    fav_scroll: bool,
}

/// The lists the Up / Down keys move through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ListKind {
    #[default]
    Favorites,
    Scan,
}

const TAB_FAVORITES: u8 = 0;
const TAB_SCAN: u8 = 1;
const TAB_DIGITAL: u8 = 2;

impl EtereApp {
    pub(super) fn right_panel(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            for (tab, name) in [(TAB_FAVORITES, "Favourites"), (TAB_SCAN, "Scan"), (TAB_DIGITAL, "Digital")] {
                let sel = self.settings.right_tab == tab;
                if ui.selectable_label(sel, RichText::new(name).size(15.0).strong()).clicked() {
                    self.settings.right_tab = tab;
                }
            }
        });
        ui.separator();
        match self.settings.right_tab {
            TAB_SCAN => self.scan_tab(ui),
            TAB_DIGITAL => self.digital_tab(ui),
            _ => self.favorites_tab(ui),
        }
    }

    /// Up / Down / PageUp / PageDown / Home / End: the list shown in the
    /// right panel; with the "Digitale" tab or the panel closed, the list
    /// used last (favourites if none).
    pub(super) fn list_move(&mut self, mv: RowMove) {
        let target = match (self.settings.right_panel_open, self.settings.right_tab) {
            (true, TAB_FAVORITES) => ListKind::Favorites,
            (true, TAB_SCAN) => ListKind::Scan,
            _ => self.last_list,
        };
        match target {
            ListKind::Favorites => {
                let Some(i) = move_index(self.right.fav_cursor, self.favorites.list.len(), mv) else { return };
                if self.right.fav_cursor != Some(i) {
                    self.right.fav_scroll = true;
                    self.recall_favorite(i);
                }
            }
            ListKind::Scan => self.scan_move(mv),
        }
    }

    /// A favourite chosen in the list (click or keys): recalls it.
    fn recall_favorite(&mut self, i: usize) {
        let Some(f) = self.favorites.list.get(i).cloned() else { return };
        self.right.fav_cursor = Some(i);
        self.last_list = ListKind::Favorites;
        self.cancel_auto("favourite recalled");
        if self.scan.running() {
            self.stop_scan();
        }
        self.recall(&f);
    }

    /// Test runs (`--keys`): where the list cursor is.
    pub(super) fn list_position_text(&self) -> String {
        match self.last_list {
            ListKind::Favorites => match self.right.fav_cursor.and_then(|i| self.favorites.list.get(i).map(|f| (i, f))) {
                Some((i, f)) => format!("Favourites list, row {} of {} «{}» ({:.0} Hz)", i + 1, self.favorites.list.len(), f.name, f.vfo_hz),
                None => "Favourites list, no row chosen".to_string(),
            },
            ListKind::Scan => self.scan_position_text(),
        }
    }

    pub(super) fn save_favorites(&mut self) {
        if self.automated {
            return;
        }
        self.right.error = favorites::save(&self.favorites).err();
    }

    fn favorites_tab(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        if let Some(name) = &mut self.right.new_name {
            // Ask for the label; default = the formatted frequency.
            ui.label("Favourite name");
            let r = ui.add(
                egui::TextEdit::singleline(name)
                    .desired_width(f32::INFINITY)
                    .hint_text("e.g. London information"),
            );
            if self.right.focus_new {
                r.request_focus();
                if let Some(mut st) = egui::TextEdit::load_state(ui.ctx(), r.id) {
                    // Select the default text so typing replaces it.
                    let all = egui::text::CCursorRange::two(
                        egui::text::CCursor::new(0),
                        egui::text::CCursor::new(name.chars().count()),
                    );
                    st.cursor.set_char_range(Some(all));
                    st.store(ui.ctx(), r.id);
                }
                self.right.focus_new = false;
            }
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            let mut save = false;
            let mut cancel = ui.input(|i| i.key_pressed(Key::Escape));
            ui.horizontal(|ui| {
                save = ui.button("Save").clicked() || enter;
                cancel |= ui.button("Cancel").clicked();
            });
            if save {
                let mut label = favorites::clean_name(name);
                if label.is_empty() {
                    label = favorites::default_name(self.tuning.vfo);
                }
                let mut s = self.settings.clone();
                s.vfo_hz = self.tuning.vfo;
                self.favorites.list.push(Favorite::from_settings(label, &s, self.amp));
                self.right.new_name = None;
                self.save_favorites();
            } else if cancel {
                self.right.new_name = None;
            }
            ui.separator();
        } else if ui
            .button("Save current frequency")
            .on_hover_text(
                "Stores frequency, mode, width, squelch, LNA/VGA gains, sample rate, filter and step. \
                 The AMP is never switched back on by the recall: it is only reminded.",
            )
            .clicked()
        {
            self.right.new_name = Some(favorites::default_name(self.tuning.vfo));
            self.right.focus_new = true;
            self.right.rename = None;
            self.right.confirm_delete = None;
        }
        if let Some(e) = &self.right.error {
            ui.colored_label(theme::ERROR, e);
        }
        self.watch_box(ui);
        ui.add_space(4.0);
        if self.favorites.list.is_empty() {
            ui.label(RichText::new("No favourites. Tune a station and press «Save current frequency».").weak());
            return;
        }

        let mut recall: Option<usize> = None;
        let mut delete: Option<usize> = None;
        let mut renamed = false;
        let mut ignore: Option<(f64, bool)> = None;
        let scroll_to = std::mem::take(&mut self.right.fav_scroll);
        let cursor = self.right.fav_cursor;
        // Compact list: two lines per favourite (name, then frequency and
        // mode), click to tune; rename and delete in a small menu.
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            for i in 0..self.favorites.list.len() {
                let f = &self.favorites.list[i];
                let current = (f.vfo_hz - self.tuning.vfo).abs() < 1.0 && f.mode == self.settings.mode;
                let fill = if current {
                    theme::ACCENT_DIM
                } else if i % 2 == 1 {
                    ui.visuals().faint_bg_color
                } else {
                    egui::Color32::TRANSPARENT
                };
                let row = egui::Frame::new().fill(fill).corner_radius(3.0).inner_margin(egui::Margin::symmetric(6, 3)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if let Some((idx, text)) = &mut self.right.rename {
                        if *idx == i {
                            let r = ui.add(egui::TextEdit::singleline(text).desired_width(f32::INFINITY));
                            if !r.has_focus() && !r.lost_focus() {
                                r.request_focus();
                            }
                            let enter = ui.input(|inp| inp.key_pressed(Key::Enter));
                            let esc = ui.input(|inp| inp.key_pressed(Key::Escape));
                            if esc {
                                self.right.rename = None;
                            } else if enter || r.lost_focus() {
                                let t = favorites::clean_name(text);
                                if !t.is_empty() {
                                    self.favorites.list[i].name = t;
                                    renamed = true;
                                }
                                self.right.rename = None;
                            }
                            return;
                        }
                    }
                    let f = &self.favorites.list[i];
                    let detail = format!(
                        "{} · {} · {}{}",
                        fmt::mhz_auto(f.vfo_hz),
                        f.mode,
                        fmt::hz_short(f.bandwidth_hz as f64),
                        if f.amp_was_on { " · AMP" } else { "" }
                    );
                    let name = f.name.clone();
                    let (fav_hz, ignored) = (f.vfo_hz, f.watch_ignored);
                    ui.horizontal(|ui| {
                        // Actions on the right, the name takes the rest; a very
                        // long name is cut with "…" (full text on hover).
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if self.right.confirm_delete == Some(i) {
                                if ui.small_button("No").clicked() {
                                    self.right.confirm_delete = None;
                                }
                                if ui.small_button(RichText::new("Delete").color(theme::ERROR)).clicked() {
                                    delete = Some(i);
                                }
                            } else {
                                ui.menu_button("…", |ui| {
                                    if ui.button("Rename").clicked() {
                                        self.right.rename = Some((i, name.clone()));
                                        ui.close();
                                    }
                                    let (text, hover) = if ignored {
                                        ("Watch again", "Watch jumps to this favourite again when it transmits")
                                    } else {
                                        ("Ignore in Watch", "Watch no longer jumps to this favourite; a click still tunes it")
                                    };
                                    if ui.button(text).on_hover_text(hover).clicked() {
                                        ignore = Some((fav_hz, !ignored));
                                        ui.close();
                                    }
                                    if ui.button("Delete…").clicked() {
                                        self.right.confirm_delete = Some(i);
                                        ui.close();
                                    }
                                })
                                .response
                                .on_hover_text("Rename, ignore in Watch or delete");
                            }
                            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                let title = ui
                                    .add(egui::Label::new(RichText::new(&name).strong().size(14.0)).sense(egui::Sense::click()).truncate())
                                    .on_hover_text(format!("{name}\nClick: tune · double click: rename · up/down arrows: scroll"));
                                if title.double_clicked() {
                                    self.right.rename = Some((i, name.clone()));
                                } else if title.clicked() {
                                    recall = Some(i);
                                }
                            });
                        });
                    });
                    ui.horizontal(|ui| {
                        let d = ui.add(egui::Label::new(RichText::new(detail).size(11.5).weak()).sense(egui::Sense::click()));
                        if d.on_hover_text("Click: tune · up/down arrows: scroll").clicked() {
                            recall = Some(i);
                        }
                        if ignored {
                            ui.add(egui::Label::new(RichText::new("· ignored").size(11.5).weak().italics())).on_hover_text(
                                "Ignored by Watch: it never jumps there. A click still tunes it.\n\
                                 To undo: menu «…» on the right, «Watch again».",
                            );
                        }
                    });
                });
                if scroll_to && cursor == Some(i) {
                    row.response.scroll_to_me(Some(Align::Center));
                }
            }
        });        if let Some(i) = delete {
            self.favorites.list.remove(i);
            self.right.fav_cursor = match self.right.fav_cursor {
                Some(c) if c == i => None,
                Some(c) if c > i => Some(c - 1),
                c => c,
            };
            self.right.confirm_delete = None;
            self.right.rename = None;
            self.save_favorites();
        } else if renamed {
            self.save_favorites();
        }
        if let Some((hz, on)) = ignore {
            self.set_watch_ignored(hz, on);
        }
        if let Some(i) = recall {
            self.recall_favorite(i);
        }
    }

    /// The digital decoder's report (a copy, refreshed only when it changed).
    pub(super) fn digital_report(&mut self) -> Option<&DigitalReport> {
        let e = self.engine.as_ref()?;
        let seq = e.shared.digital.lock().seq;
        if self.right.digital.as_ref().is_none_or(|r| r.seq != seq) {
            self.right.digital = Some(e.shared.digital.report());
        }
        self.right.digital.as_ref()
    }

    fn digital_tab(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        let mut setting = self.settings.digital();
        ui.horizontal(|ui| {
            ui.label("Decoding");
            egui::ComboBox::from_id_salt("digital")
                .selected_text(setting.label())
                .show_ui(ui, |ui| {
                    for s in DigitalSetting::ALL {
                        ui.selectable_value(&mut setting, s, s.label());
                    }
                })
                .response
                .on_hover_text(
                    "Automatic: looks for DMR and TETRA, and in NFM for P25, on the channel heard and decodes what it finds; \
                     also the data messages of the frequency heard (APRS and the amateur satellites' \
                     9600 bit/s packets at 144-146 and 430-440 MHz, \
                     ACARS at 118-137 MHz, VDL2 at 136.7-137 MHz, the pagers of POCSAG and FLEX elsewhere; the 300 Bd telemetry \
                     on FM channels in NFM). APRS, VDL2, ACARS, POCSAG, FLEX, Telemetry 300 Bd, Packet 9600: only that \
                     system, on any frequency. In USB or LSB, Automatic also reads \
                     Morse (CW) and RTTY in the listening band, and in USB FT8, FT4, WSPR or PSK31 \
                     on their frequencies (for example 14.074, 14.080, 14.0956, 14.070 MHz); FT8, FT4, \
                     WSPR, PSK31, Morse (CW), RTTY: only that, in any mode. Automatic also receives SSTV pictures in USB (not on the FT8 \
                     frequencies), LSB and NFM; SSTV: only pictures, in any mode. In USB on the weather-fax frequencies \
                     (1.9 kHz below the published ones, for example 7.8781 MHz) Automatic receives the charts; \
                     Weather fax: only those, in any mode. In USB on the HFDL channels (for example 17.967 MHz) Automatic \
                     reads only the aircraft data link, on every channel within 100 kHz; HFDL: only that, in any mode. In USB on the ships' calling channels (1.7 kHz below the \
                     published ones, for example 6.3103 MHz) Automatic reads only their digital selective calls, on all \
                     the channels heard there; DSC (ships): only those, on any frequency. At 433.05-434.79 and 868-870 MHz Automatic also \
                     reads LoRa packets, on the usual channels within 350 kHz (for example 433.775 and 868.3 MHz); \
                     LoRa: only those, on any frequency. In AM on the aircraft radio beacons \
                     (108-117.95 MHz) Automatic measures only their direction; VOR: only that, in any mode. Automatic also \
                     receives the Meteor-M weather satellite pictures within 30 kHz of 137.100 and \
                     137.900 MHz, in any mode; Meteor: only those, on the frequency tuned. \
                     Data never touch the audio. \
                     Only what is transmitted in clear: encryption is only reported when the \
                     transmission declares it, never decoded.",
                );
        });
        if setting != self.settings.digital() {
            self.settings.digital = setting.key().to_string();
            self.send(Command::Digital(setting));
        }
        if let Some(line) = self.meteor_tab_line() {
            ui.add_space(2.0);
            ui.label(RichText::new(line).color(theme::ACCENT));
        }
        let wide = self.settings.mode() == etere_dsp::Mode::Wfm;
        let scanning = self.scan.running();
        let Some(r) = self.digital_report().cloned() else {
            ui.label(RichText::new("Reception stopped").weak());
            return;
        };
        ui.add_space(4.0);
        // What is searched for: DMR / TETRA and the data systems running.
        let searching = || {
            let mut names: Vec<&str> = match setting {
                _ if r.hfdl.running || r.vor.running => Vec::new(),
                _ if r.data.iter().any(|d| d.system == etere_dsp::data::DataSystem::Dsc) => Vec::new(),
                DigitalSetting::Auto if r.dstar_search && r.ysf_search => vec!["DMR", "TETRA", "NXDN", "dPMR", "P25", "D-STAR", "YSF"],
                DigitalSetting::Auto if r.dstar_search => vec!["DMR", "TETRA", "NXDN", "dPMR", "P25", "D-STAR"],
                DigitalSetting::Auto if r.p25_search => vec!["DMR", "TETRA", "NXDN", "dPMR", "P25"],
                DigitalSetting::Auto => vec!["DMR", "TETRA", "NXDN", "dPMR"],
                DigitalSetting::Dmr => vec!["DMR"],
                DigitalSetting::Dstar => vec!["D-STAR"],
                DigitalSetting::Ysf => vec!["YSF"],
                DigitalSetting::Dpmr => vec!["dPMR"],
                DigitalSetting::P25 => vec!["P25"],
                DigitalSetting::Tetra => vec!["TETRA"],
                _ => Vec::new(),
            };
            names.extend(r.data.iter().map(|d| d.system.name()));
            let hf = r.hf.running;
            names.extend([(hf.ft8, "FT8"), (hf.ft4, "FT4"), (hf.wspr, "WSPR"), (hf.psk, "PSK31"), (hf.cw, "Morse (CW)"), (hf.rtty, "RTTY"), (r.sstv.running, "SSTV"), (r.fax.running, "Weather fax"), (r.hfdl.running, "HFDL"), (r.lora.running, "LoRa"), (r.vor.running, "VOR")].into_iter().filter(|x| x.0).map(|x| x.1));
            match names.split_last() {
                None => "seeking…".to_string(),
                Some((last, [])) => format!("seeking {last}…"),
                Some((last, rest)) => format!("seeking {}, {last}…", rest.join(", ")),
            }
        };
        let (system, color) = match (r.system, setting) {
            (_, DigitalSetting::Off) => ("off".to_string(), theme::AXIS_TEXT),
            // DAB+ runs in any mode (its data are under the waterfall).
            _ if self.dab_active() => ("DAB+".to_string(), theme::ACCENT),
            _ if wide =>("not active in WFM".to_string(), theme::AXIS_TEXT),
            _ if scanning => ("paused during the scan".to_string(), theme::AXIS_TEXT),
            (Some(System::Dmr), _) => ("DMR".to_string(), theme::ACCENT),
            (Some(System::Tetra), _) => ("TETRA".to_string(), theme::ACCENT),
            (None, _) if r.nxdn => ("NXDN".to_string(), theme::ACCENT),
            (None, _) if r.dstar => ("D-STAR".to_string(), theme::ACCENT),
            (None, _) if r.ysf => ("YSF".to_string(), theme::ACCENT),
            (None, _) if r.dpmr => ("dPMR".to_string(), theme::ACCENT),
            (None, _) if r.p25 => ("P25".to_string(), theme::ACCENT),
            (None, _) if r.sonde.is_some() => ("Radiosonde".to_string(), theme::ACCENT),
            (None, _) if r.hfdl.running && r.hfdl.bursts > 0 => ("HFDL".to_string(), theme::ACCENT),
            (None, _) if r.vor.running && r.vor.state >= etere_dsp::vor::State::Weak => ("VOR".to_string(), theme::ACCENT),
            (None, _) if r.hf.shown.is_some() => (r.hf.shown.map_or("", |k| k.name()).to_string(), theme::ACCENT),
            (None, _) => match r.data_shown {
                Some(s) => (s.name().to_string(), theme::ACCENT),
                None if !r.sensor.is_empty() => ("Sensor".to_string(), theme::ACCENT),
                None if r.lora.packets > 0 => ("LoRa".to_string(), theme::ACCENT),
                None => (searching(), theme::AXIS_TEXT),
            },
        };
        // "Identità": the DMR / TETRA identity, otherwise the counts of the
        // data system shown, or of the one the user forced. In automatic
        // mode a system not proven by a valid message shows no counts: its
        // decoder trying and failing on speech or noise is not news.
        let forced = !matches!(setting, DigitalSetting::Auto | DigitalSetting::Off | DigitalSetting::Dmr | DigitalSetting::Tetra | DigitalSetting::Dstar | DigitalSetting::Ysf | DigitalSetting::Dpmr | DigitalSetting::P25);
        let data_sys = r.data_shown.or_else(|| (forced && r.data.len() == 1).then(|| r.data[0].system));
        let identity = match data_sys {
            _ if r.system.is_some() || !r.identity.is_empty() => r.identity.clone(),
            _ if r.sonde.is_some() && !wide && !scanning => r.sonde.as_ref().map(|h| h.identity()).unwrap_or_default(),
            _ if r.hfdl.running && !wide && !scanning => crate::ui::hfdlpanel::listening_text(r.hfdl.channels),
            _ if r.vor.running && !wide && !scanning => crate::engine::vor::state_text(&r.vor),
            _ if r.hf.shown.is_some() && !wide && !scanning => super::hfpanel::hf_parts(&r, !self.hf.rtty.is_empty()).join(" · "),
            Some(s) if !wide && !scanning && setting != DigitalSetting::Off => r.data_identity(s),
            None if !wide && !scanning && !r.sensor.is_empty() => r.sensor.clone(),
            None if !wide && !scanning && r.lora.packets > 0 => super::hfdlpanel::listening_text(r.lora.channels),
            _ => String::new(),
        };
        // "Chiamata" only where there are calls (DMR, NXDN, TETRA) or while
        // nothing is recognised; not beside a system without calls (tones,
        // telemetry, radiosonde, sensors, data, FT8, telegraphy,
        // teleprinter, ADS-B).
        let no_calls = r.call.is_empty()
            && r.system.is_none()
            && !r.nxdn
            && !r.dstar
            && !r.ysf
            && !r.dpmr
            && !r.p25
            && (self.adsb_active() || self.gsm_active() || self.dab_active() || r.sonde.is_some() || r.hf.shown.is_some() || r.hfdl.running || r.vor.running || data_sys.is_some() || !r.sensor.is_empty() || r.lora.packets > 0 || r.tones.shown(crate::engine::items::unix_now()));
        self.right.shown_rows = Some((system.clone(), identity.clone(), !no_calls));
        let paused = !wide && !scanning && setting != DigitalSetting::Off && self.engine.as_ref().is_some_and(|e| e.shared.digital.hint_muted.load(std::sync::atomic::Ordering::Relaxed));
        #[cfg(feature = "tetra-voice")]
        let tetra_paused = !wide && !scanning && setting != DigitalSetting::Off && self.engine.as_ref().is_some_and(|e| e.shared.digital.tetra.paused.load(std::sync::atomic::Ordering::Relaxed));
        egui::Grid::new("digitale_stato").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
            ui.label(RichText::new("System").weak());
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(system).strong().size(14.0).color(color));
                if paused {
                    ui.label(RichText::new(if r.nxdn { "· analogue audio paused: NXDN channel" } else { "· analogue audio paused: DMR channel" }).color(theme::AXIS_TEXT))
                        .on_hover_text(if r.nxdn {
                            "The channel is NXDN: the buzz of the digital signal does not go to the speaker; only the voice decoded in clear is heard. If no NXDN frame arrives within 300 ms, the analogue audio returns."
                        } else {
                            "The channel is DMR: the buzz of the digital signal does not go to the speaker; only the voice decoded in clear is heard. If no DMR sync arrives within 120 ms, the analogue audio returns."
                        });
                }
                #[cfg(feature = "tetra-voice")]
                if tetra_paused && !paused {
                    ui.label(RichText::new(format!("· {}", crate::engine::tetra_voice::PAUSED)).color(theme::AXIS_TEXT)).on_hover_text(
                        "The frequency is a TETRA carrier: FM demodulation would give only hiss, so the analogue audio                          stays muted (with the squelch open or closed) and only clear TETRA voice is heard. It returns when changing                          frequency, with Decoding \"Off\" or after 2 s without TETRA syncs.",
                    );
                }
            });
            ui.end_row();
            ui.label(RichText::new("Identity").weak());
            ui.add(egui::Label::new(if identity.is_empty() { "—".to_string() } else { identity }).wrap());
            ui.end_row();
            if !no_calls {
                ui.label(RichText::new("Call").weak());
                if r.call.is_empty() {
                    ui.label("none");
                } else {
                    ui.vertical(|ui| {
                        ui.add(egui::Label::new(RichText::new(&r.call).strong()).wrap());
                        let c = if r.call_state.starts_with("encrypted") {
                            theme::WARN
                        } else if r.call_state.contains("clear") {
                            theme::OK
                        } else {
                            theme::AXIS_TEXT
                        };
                        ui.add(egui::Label::new(RichText::new(&r.call_state).color(c)).wrap());
                    });
                }
                ui.end_row();
            }
            #[cfg(feature = "tetra-voice")]
            if r.system == Some(System::Tetra) || setting == DigitalSetting::Tetra {
                self.tetra_voice_row(ui, &r.tetra_voice);
            }
        });
        if r.voice_not_played {
            ui.label(RichText::new("Clear voice not played: this version is built without the voice decoder.").size(11.5).color(theme::WARN));
        }
        ui.separator();
        let mut clear = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Events ({})", r.events.len())).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                clear = ui.small_button("Clear").on_hover_text("Clear the list of events").clicked();
            });
        });
        if clear {
            if let Some(e) = &self.engine {
                e.shared.digital.clear_events();
            }
        }
        if r.events.is_empty() {
            ui.label(RichText::new("No events.").weak());
            return;
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for ev in &r.events {
                // Long lines (APRS comments, ACARS text) wrap inside the
                // list; selectable so they can be copied.
                ui.horizontal_top(|ui| {
                    ui.label(RichText::new(&ev.clock).monospace().size(11.5).weak());
                    // The system is the line's first word.
                    let tint = super::digipanel::dsc_color(ev.text.split(' ').next().unwrap_or(""), &ev.text);
                    ui.add(egui::Label::new(super::digipanel::tinted(RichText::new(&ev.text).size(12.0), tint)).wrap().selectable(true));
                });
            }
        });
    }

    /// The "Voce" row of the Digitale tab on a TETRA carrier: the timeslot
    /// choice and the state of each timeslot with traffic.
    #[cfg(feature = "tetra-voice")]
    fn tetra_voice_row(&self, ui: &mut Ui, v: &crate::engine::tetra_voice::View) {
        use crate::engine::tetra_voice::SlotState;
        ui.label(RichText::new("Voice").weak());
        ui.vertical(|ui| {
            let Some(e) = self.engine.as_ref() else { return };
            let atom = &e.shared.digital.tetra.slot_choice;
            let mut choice = atom.load(std::sync::atomic::Ordering::Relaxed);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.label("Timeslot:");
                for (c, name) in [(0u8, "auto"), (1, "1"), (2, "2"), (3, "3"), (4, "4")] {
                    ui.selectable_value(&mut choice, c, name).on_hover_text(if c == 0 {
                        "Automatic: the first timeslot with decodable voice, kept while its traffic lasts"
                    } else {
                        "Listen to this timeslot only"
                    });
                }
            });
            if choice != atom.load(std::sync::atomic::Ordering::Relaxed) {
                atom.store(choice, std::sync::atomic::Ordering::Relaxed);
            }
            let lines = v.lines();
            if lines.is_empty() {
                ui.label(RichText::new("no traffic").weak());
            }
            for (text, state) in lines {
                let c = match state {
                    SlotState::Encrypted => theme::WARN,
                    SlotState::Clear => theme::OK,
                    _ if v.missing.is_some() && !text.starts_with("timeslot") => theme::WARN,
                    _ => theme::AXIS_TEXT,
                };
                ui.add(egui::Label::new(RichText::new(text).color(c)).wrap());
            }
        });
        ui.end_row();
    }
}
