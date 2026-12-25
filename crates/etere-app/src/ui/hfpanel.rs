//! FT8, FT4, WSPR, PSK31, telegraphy and teleprinter in the "Digitale"
//! panel (the tuned frequency only; see `engine::hfdigi`).
//!
//! FT8: the header says "FT8" with the frequency and the counts of messages
//! and stations; the body lists the messages, newest first (UTC slot time,
//! dB, the message in a fixed-width font, "Da te" for a locator once the
//! receiver's position is set; general calls in green) with the PC clock's
//! offset under it, and the stations with a locator on the map on the
//! right. FT4 the same. WSPR: the spots (UTC, dB, time offset, frequency,
//! drift, call sign, locator, power, distance) with the map. Telegraphy,
//! teleprinter and PSK31: the header gives speed and signal (or speed and
//! shift, or the signal's audio frequency), the body the running text, one
//! line per pause.

use std::collections::VecDeque;

use eframe::egui::{self, text::LayoutJob, Color32, FontId, Layout, RichText, TextFormat, Ui};

use super::digipanel::Head;
use super::trackmap::{MapObj, MapStyle};
use super::{geo, theme, EtereApp};
use crate::engine::digital::DigitalReport;
use crate::engine::hfdigi::{self, Ft8Row, HfKind, TextLine, WsprRow};

/// The window's copy of the engine's FT8 messages and text lines.
#[derive(Default)]
pub struct HfUi {
    ft8: VecDeque<Ft8Row>,
    cw: VecDeque<TextLine>,
    pub(super) rtty: VecDeque<TextLine>,
    ft4: VecDeque<Ft8Row>,
    wspr: VecDeque<WsprRow>,
    psk: VecDeque<TextLine>,
    /// The engine's log they were copied from: its address and seq.
    engine_id: usize,
    seq: u64,
    /// The receiver's position last handed to the engine.
    rx_sent: Option<Option<(f64, f64)>>,
}

fn badge_fill(k: HfKind) -> Color32 {
    match k {
        HfKind::Ft8 => Color32::from_rgb(35, 90, 130),
        HfKind::Cw => Color32::from_rgb(105, 60, 130),
        HfKind::Rtty => Color32::from_rgb(120, 85, 35),
        HfKind::Ft4 => Color32::from_rgb(30, 105, 115),
        HfKind::Wspr => Color32::from_rgb(45, 110, 70),
        HfKind::Psk31 => Color32::from_rgb(130, 60, 80),
    }
}

/// The header's parts of FT8 / telegraphy / teleprinter. `rtty_text`: the
/// teleprinter's text lines are listed; then a weak signal is only "weak"
/// ("too weak to read" would contradict the text shown).
pub(super) fn hf_parts(r: &DigitalReport, rtty_text: bool) -> Vec<String> {
    let mut parts = r.hf.head_parts();
    if rtty_text && r.hf.shown == Some(HfKind::Rtty) {
        for p in &mut parts {
            if p == WEAK_LONG {
                *p = "weak".into();
            }
        }
    }
    parts
}

/// The engine's word for a teleprinter recognised but unreadable.
const WEAK_LONG: &str = "too weak to read";

/// The header of FT8 / telegraphy / teleprinter, or None when none of them
/// is shown. `rtty_text`: as in [`hf_parts`].
pub(super) fn hf_head(r: &DigitalReport, ui: &Ui, rtty_text: bool) -> Option<Head> {
    let k = r.hf.shown?;
    let font = FontId::proportional(14.0);
    let parts = hf_parts(r, rtty_text);
    let mut job = LayoutJob::default();
    let mut short = LayoutJob::default();
    let mut plain = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        // Narrow header: the numbers without words.
        let s = p.replace(WEAK_LONG, "weak").replace("offset ", "").replace(" words per minute", " wpm").replace("signal ", "");
        let s = if i == 0 { s } else { format!("· {s}") };
        let weak = p == WEAK_LONG || (k == HfKind::Rtty && p == "weak");
        short.append(&s, if i == 0 { 0.0 } else { 4.0 }, TextFormat { font_id: font.clone(), color: if weak { theme::WARN } else { ui.visuals().text_color() }, ..Default::default() });
        let lead = if i == 0 { 0.0 } else { 4.0 };
        let text = if i == 0 { p.clone() } else { format!("· {p}") };
        job.append(&text, lead, TextFormat { font_id: font.clone(), color: if weak { theme::WARN } else { ui.visuals().text_color() }, ..Default::default() });
        plain.push(p.clone());
    }
    Some(Head::Badge { name: k.name(), fill: badge_fill(k), job, plain, short: Some(short) })
}

/// "−6" (typographic minus) for dB.
fn db_text(v: f64) -> String {
    let r = v.round();
    if r < 0.0 {
        format!("\u{2212}{}", -r)
    } else {
        format!("{r}")
    }
}

impl EtereApp {
    /// What the panel shows of the three (None: none of them).
    pub(super) fn hf_shown(&self) -> Option<HfKind> {
        if self.adsb_active() || self.gsm_active() || self.pictures_shown() {
            return None;
        }
        self.right.digital.as_ref().filter(|r| r.system.is_none() && !r.nxdn && !r.dstar && !r.ysf && !r.dpmr && !r.p25).and_then(|r| r.hf.shown)
    }

    /// Every frame: the engine's messages and lines when they changed, and
    /// the receiver's position for the FT8 distances.
    pub(super) fn poll_hf(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.digital;
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        if self.hf.rx_sent != Some(rx) {
            *sh.rx_pos.lock().unwrap_or_else(|p| p.into_inner()) = rx;
            self.hf.rx_sent = Some(rx);
        }
        let id = std::sync::Arc::as_ptr(sh) as usize;
        let log = sh.hf.lock().unwrap_or_else(|p| p.into_inner());
        if id == self.hf.engine_id && log.seq == self.hf.seq {
            return;
        }
        let h = &mut self.hf;
        h.ft8.clone_from(&log.ft8);
        h.cw.clone_from(&log.cw);
        h.rtty.clone_from(&log.rtty);
        h.ft4.clone_from(&log.ft4);
        h.wspr.clone_from(&log.wspr);
        h.psk.clone_from(&log.psk);
        (h.engine_id, h.seq) = (id, log.seq);
    }

    /// The panel has something to export or clear.
    pub(super) fn hf_has_rows(&self) -> bool {
        match self.hf_shown() {
            Some(HfKind::Ft8) => !self.hf.ft8.is_empty(),
            Some(HfKind::Cw) => !self.hf.cw.is_empty(),
            Some(HfKind::Rtty) => !self.hf.rtty.is_empty(),
            Some(HfKind::Ft4) => !self.hf.ft4.is_empty(),
            Some(HfKind::Wspr) => !self.hf.wspr.is_empty(),
            Some(HfKind::Psk31) => !self.hf.psk.is_empty(),
            None => false,
        }
    }

    /// "Svuota": the messages and lines go (the decoders go on).
    pub(super) fn hf_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.digital.clear_hf();
        }
        let n = self.hf.ft8.len() + self.hf.cw.len() + self.hf.rtty.len() + self.hf.ft4.len() + self.hf.wspr.len() + self.hf.psk.len();
        self.digi.clear_log.push(format!("FT8, FT4, WSPR, PSK31, Morse (CW), RTTY: {n} rows removed"));
        self.hf.ft8.clear();
        self.hf.cw.clear();
        self.hf.rtty.clear();
        self.hf.ft4.clear();
        self.hf.wspr.clear();
        self.hf.psk.clear();
    }

    pub(super) fn hf_body(&mut self, ui: &mut Ui) {
        match self.hf_shown() {
            Some(HfKind::Ft8) => self.ft8_body(ui, false),
            Some(HfKind::Ft4) => self.ft8_body(ui, true),
            Some(HfKind::Wspr) => self.wspr_body(ui),
            Some(HfKind::Cw) => text_body(ui, &self.hf.cw, "cw_text"),
            Some(HfKind::Rtty) => text_body(ui, &self.hf.rtty, "rtty_text"),
            Some(HfKind::Psk31) => text_body(ui, &self.hf.psk, "psk_text"),
            None => {}
        }
    }

    /// FT8 / FT4: the messages on the left, the stations' map on the right.
    fn ft8_body(&mut self, ui: &mut Ui, ft4: bool) {
        let rows = std::mem::take(if ft4 { &mut self.hf.ft4 } else { &mut self.hf.ft8 });
        self.ft_rows_body(ui, &rows, ft4);
        *(if ft4 { &mut self.hf.ft4 } else { &mut self.hf.ft8 }) = rows;
    }

    fn ft_rows_body(&mut self, ui: &mut Ui, rows: &VecDeque<Ft8Row>, ft4: bool) {
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let clock = self.right.digital.as_ref().and_then(|r| r.hf.clock_text());
        let avail = ui.available_size();
        let side = avail.y.min(avail.x * 0.42).max(80.0);
        ui.horizontal_top(|ui| {
            let left_w = (avail.x - side - 4.0 - 2.0 * ui.spacing().item_spacing.x).max(120.0);
            ui.allocate_ui_with_layout(egui::vec2(left_w, avail.y), Layout::top_down(egui::Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left_w, avail.y));
                if self.digi.pos_edit.is_some() {
                    self.position_line(ui);
                }
                let foot = if clock.is_some() { 18.0 } else { 0.0 };
                let list_h = (ui.available_height() - foot).max(20.0);
                egui::ScrollArea::vertical().id_salt(if ft4 { "ft4_messages" } else { "ft8_messages" }).max_height(list_h).auto_shrink([false, false]).show(ui, |ui| {
                    egui::Grid::new(if ft4 { "ft4_grid" } else { "ft8_grid" }).num_columns(4).spacing([14.0, 1.0]).show(ui, |ui| {
                        let head = |ui: &mut Ui, t: &str| ui.label(RichText::new(t).size(12.5).color(theme::AXIS_TEXT));
                        head(ui, "Time UTC");
                        head(ui, "dB");
                        head(ui, "Message");
                        if rx.is_some() {
                            head(ui, "Distance");
                        }
                        ui.end_row();
                        for m in rows.iter().rev() {
                            ui.label(RichText::new(hfdigi::utc_clock(m.slot_unix)).size(13.0).color(theme::AXIS_TEXT));
                            ui.label(RichText::new(db_text(m.snr_db)).size(13.0));
                            if m.decoded {
                                let t = RichText::new(&m.text).size(13.0).monospace();
                                ui.add(egui::Label::new(t.color(if m.cq { theme::OK } else { theme::READOUT_FG })).extend());
                            } else {
                                ui.label(RichText::new("type not decoded").size(12.5).color(theme::AXIS_TEXT));
                            }
                            let dist = match (rx, m.locator.as_deref().and_then(hfdigi::locator_centre)) {
                                (Some(a), Some(b)) => hfdigi::distance_text(geo::distance_km(a.0, a.1, b.0, b.1)),
                                _ => String::new(),
                            };
                            if rx.is_some() {
                                ui.label(RichText::new(dist).size(13.0));
                            }
                            ui.end_row();
                        }
                    });
                    if rows.is_empty() {
                        let every = if ft4 { "7.5 seconds" } else { "15 seconds" };
                        ui.label(RichText::new(format!("no messages yet: they arrive in groups every {every}")).size(12.5).weak());
                    }
                });
                if let Some(c) = &clock {
                    ui.add(egui::Label::new(RichText::new(c).size(12.5).color(theme::AXIS_TEXT)).truncate());
                }
            });
            ui.add_space(4.0);
            if rx.is_some() {
                // The stations with a locator: the centre of their square.
                let mut st: Vec<(String, (f64, f64), Ft8Row)> = Vec::new();
                for m in rows.iter().rev() {
                    if let (Some(c), Some(p)) = (&m.call, m.locator.as_deref().and_then(hfdigi::locator_centre)) {
                        if !st.iter().any(|s| &s.0 == c) {
                            st.push((c.clone(), p, m.clone()));
                        }
                    }
                }
                let objs: Vec<MapObj> = st.iter().enumerate().map(|(i, s)| MapObj { id: i as u64 + 1, name: s.0.clone(), pos: Some(s.1), trail: &[], track_deg: None, line_deg: None }).collect();
                let tip = |i: usize| {
                    let (c, p, m) = &st[i];
                    let mut t = format!("{c}, {}", m.locator.clone().unwrap_or_default());
                    if let Some(a) = rx {
                        t.push_str(&format!("\n{} from you", hfdigi::distance_text(geo::distance_km(a.0, a.1, p.0, p.1))));
                    }
                    t.push_str(&format!("\nlast message at {}: {}", hfdigi::utc_clock(m.slot_unix), m.text));
                    t
                };
                let style = MapStyle { fit_all: true, rx_label: true, beacons: false, map_needs_rx: true, empty: "no station with a locator", centred_on: "" };
                self.track_map(ui, side, &objs, None, &style, &tip);
            } else {
                self.no_position(ui, side, avail.y);
            }
        });
    }

    /// Beside the rows when the receiver's position is not set.
    fn no_position(&mut self, ui: &mut Ui, side: f32, h: f32) {
        ui.allocate_ui_with_layout(egui::vec2(side, h), Layout::top_down(egui::Align::Min), |ui| {
            ui.label(RichText::new("map and distances: receiver position not set").size(12.0).weak());
            if ui
                .small_button("Position…")
                .on_hover_text("Receiver position (latitude and longitude in decimal degrees): centre of the map and distances. Stays on this PC.")
                .clicked()
            {
                self.digi.pos_edit = Some((String::new(), String::new()));
                self.digi.pos_error = None;
            }
        });
    }

    /// WSPR: the spots on the left, the stations' map on the right.
    fn wspr_body(&mut self, ui: &mut Ui) {
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let rows = std::mem::take(&mut self.hf.wspr);
        let avail = ui.available_size();
        // Without a position the side holds only a note: the spots get the room.
        let side = if rx.is_some() { avail.y.min(avail.x * 0.36).max(80.0) } else { 96.0 };
        ui.horizontal_top(|ui| {
            let left_w = (avail.x - side - 4.0 - 2.0 * ui.spacing().item_spacing.x).max(120.0);
            ui.allocate_ui_with_layout(egui::vec2(left_w, avail.y), Layout::top_down(egui::Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left_w, avail.y));
                if self.digi.pos_edit.is_some() {
                    self.position_line(ui);
                }
                egui::ScrollArea::both().id_salt("wspr_spots").auto_shrink([false, false]).show(ui, |ui| {
                    egui::Grid::new("wspr_grid").num_columns(9).spacing([8.0, 1.0]).show(ui, |ui| {
                        let head = |ui: &mut Ui, t: &str| ui.label(RichText::new(t).size(12.5).color(theme::AXIS_TEXT));
                        for h in ["UTC", "dB", "dt", "MHz", "Drift", "Call sign", "Locator", "Power"] {
                            head(ui, h);
                        }
                        if rx.is_some() {
                            head(ui, "Distance");
                        }
                        ui.end_row();
                        for m in rows.iter().rev() {
                            ui.label(RichText::new(&hfdigi::utc_clock(m.slot_unix)[..5]).size(13.0).color(theme::AXIS_TEXT));
                            ui.label(RichText::new(db_text(m.snr_db)).size(13.0));
                            ui.label(RichText::new(format!("{:.1}", m.dt_s)).size(13.0));
                            ui.label(RichText::new(format!("{:.6}", m.freq_hz / 1e6)).size(13.0).monospace());
                            ui.label(RichText::new(format!("{:+.1}", m.drift)).size(13.0));
                            ui.label(RichText::new(&m.call).size(13.0).monospace().color(theme::READOUT_FG));
                            ui.label(RichText::new(&m.locator).size(13.0).monospace());
                            ui.label(RichText::new(format!("{} dBm", m.dbm)).size(13.0)).on_hover_text(etere_dsp::wspr::watts_text(m.dbm));
                            if let Some(a) = rx {
                                let d = hfdigi::locator_centre(&m.locator).map(|b| hfdigi::distance_text(geo::distance_km(a.0, a.1, b.0, b.1))).unwrap_or_default();
                                ui.label(RichText::new(d).size(13.0));
                            }
                            ui.end_row();
                        }
                    });
                    if rows.is_empty() {
                        ui.label(RichText::new("no spots yet: they arrive every two minutes, at the end of each transmission").size(12.5).weak());
                    }
                });
            });
            ui.add_space(4.0);
            if rx.is_some() {
                let mut st: Vec<(String, (f64, f64), WsprRow)> = Vec::new();
                for m in rows.iter().rev() {
                    if let Some(p) = hfdigi::locator_centre(&m.locator) {
                        if !st.iter().any(|s| s.0 == m.call) {
                            st.push((m.call.clone(), p, m.clone()));
                        }
                    }
                }
                let objs: Vec<MapObj> = st.iter().enumerate().map(|(i, s)| MapObj { id: i as u64 + 1, name: s.0.clone(), pos: Some(s.1), trail: &[], track_deg: None, line_deg: None }).collect();
                let tip = |i: usize| {
                    let (c, p, m) = &st[i];
                    let mut t = format!("{c}, {}, {} dBm", m.locator, m.dbm);
                    if let Some(a) = rx {
                        t.push_str(&format!("\n{} from you", hfdigi::distance_text(geo::distance_km(a.0, a.1, p.0, p.1))));
                    }
                    t.push_str(&format!("\nlast spot at {}, {} dB", &hfdigi::utc_clock(m.slot_unix)[..5], db_text(m.snr_db)));
                    t
                };
                let style = MapStyle { fit_all: true, rx_label: true, beacons: false, map_needs_rx: true, empty: "no station with a locator", centred_on: "" };
                self.track_map(ui, side, &objs, None, &style, &tip);
            } else {
                self.no_position(ui, side, avail.y);
            }
        });
        self.hf.wspr = rows;
    }

    /// "Esporta": one CSV line per message or text line (`;`, decimal
    /// comma, UTF-8 with BOM), in the folder of the other exports.
    pub(super) fn hf_export(&mut self) {
        let Some(k) = self.hf_shown() else { return };
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let (name, csv, n) = match k {
            HfKind::Ft8 => ("ft8", hfdigi::ft8_csv(&self.hf.ft8.iter().cloned().collect::<Vec<_>>(), rx), self.hf.ft8.len()),
            HfKind::Cw => ("cw", hfdigi::text_csv(&self.hf.cw.iter().cloned().collect::<Vec<_>>()), self.hf.cw.len()),
            HfKind::Rtty => ("rtty", hfdigi::text_csv(&self.hf.rtty.iter().cloned().collect::<Vec<_>>()), self.hf.rtty.len()),
            HfKind::Ft4 => ("ft4", hfdigi::ft8_csv(&self.hf.ft4.iter().cloned().collect::<Vec<_>>(), rx), self.hf.ft4.len()),
            HfKind::Wspr => ("wspr", hfdigi::wspr_csv(&self.hf.wspr.iter().cloned().collect::<Vec<_>>(), rx), self.hf.wspr.len()),
            HfKind::Psk31 => ("psk31", hfdigi::text_csv(&self.hf.psk.iter().cloned().collect::<Vec<_>>()), self.hf.psk.len()),
        };
        self.save_csv(name, csv, n);
    }

    /// Writes an export of this panel, `<name>_<date>_<time>.csv`, in the
    /// folder of the other exports, and says so.
    pub(super) fn save_csv(&mut self, name: &str, csv: String, n: usize) {
        let dir = if self.automated {
            match &self.digi.export_dir {
                Some(d) => d.clone(),
                None => {
                    self.digi.note = Some(("automatic test: no file (needs --export-dir)".into(), false));
                    return;
                }
            }
        } else {
            dirs::document_dir().unwrap_or_else(std::env::temp_dir).join("Etere")
        };
        let (y, mo, d, h, mi, _) = crate::recorder::local_time();
        let base = format!("{name}_{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}");
        let mut path = dir.join(format!("{base}.csv"));
        let mut i = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{i}.csv"));
            i += 1;
        }
        let r = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, csv));
        self.digi.note = Some(match r {
            Ok(()) => (format!("CSV saved in {} ({n} rows)", path.display()), true),
            Err(e) => (format!("CSV not saved: {e}"), false),
        });
    }

    /// Test runs: what the panel holds.
    pub(super) fn hf_test_report(&self) -> String {
        let v = self.right.digital.as_ref().map(|r| r.hf.clone()).unwrap_or_default();
        let last = |l: &VecDeque<TextLine>| l.back().map(|l| format!("{} {}", l.clock, l.text)).unwrap_or_else(|| "-".into());
        format!(
            "FT8/Morse (CW)/RTTY: panel {}; FT8 {} messages in the window ({} CQ, {} with locator){}; Morse (CW) {} rows (last «{}»); RTTY {} rows (last «{}»); FT4 {} messages; WSPR {} spots (last «{}»); PSK31 {} rows (last «{}»)",
            self.hf_shown().map_or("none", |k| k.name()),
            self.hf.ft8.len(),
            self.hf.ft8.iter().filter(|m| m.cq).count(),
            self.hf.ft8.iter().filter(|m| m.locator.is_some()).count(),
            v.clock_text().map(|c| format!(", {c}")).unwrap_or_default(),
            self.hf.cw.len(),
            last(&self.hf.cw),
            self.hf.rtty.len(),
            last(&self.hf.rtty),
            self.hf.ft4.len(),
            self.hf.wspr.len(),
            self.hf.wspr.back().map(hfdigi::wspr_line).unwrap_or_else(|| "-".into()),
            self.hf.psk.len(),
            last(&self.hf.psk)
        )
    }
}

/// Telegraphy / teleprinter: the running text, one line per pause, newest
/// at the bottom (the view follows it).
fn text_body(ui: &mut Ui, lines: &VecDeque<TextLine>, id: &str) {
    egui::ScrollArea::vertical().id_salt(id).auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
        egui::Grid::new(format!("{id}_grid")).num_columns(2).spacing([14.0, 2.0]).show(ui, |ui| {
            for l in lines {
                ui.label(RichText::new(&l.clock).size(13.0).color(theme::AXIS_TEXT));
                ui.add(egui::Label::new(RichText::new(&l.text).size(13.5).monospace().color(theme::READOUT_FG)).wrap().selectable(true));
                ui.end_row();
            }
        });
        if lines.is_empty() {
            ui.label(RichText::new("waiting for text").size(12.5).weak());
        }
    });
}

