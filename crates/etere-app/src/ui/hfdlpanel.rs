//! HFDL, the aircraft data link on short wave, in the panel under the
//! waterfall: the table of messages of every channel listened to (see
//! `engine::hfdl`) and, under it, the row chosen in full.

use eframe::egui::{self, text::LayoutJob, Align, Color32, FontId, Label, Layout, RichText, Sense, TextFormat, Ui};
use etere_dsp::hfdl::stations;
use etere_dsp::hfdl::track::{khz_text, Row, Rows};

use super::adsbpanel::{thousands, unbroken_numbers};
use super::digipanel::Head;
use super::{fmt, geo, theme, EtereApp};
use crate::engine::hfdigi::utc_clock;
use crate::engine::hfdl;

/// Columns: their names, natural and smallest widths. The message takes
/// what is left. The distance is there only with the receiver's position;
/// where the message would have too little room the aircraft's position is
/// left to the details.
const NAMES: [&str; 7] = ["Time", "From", "To", "Message", "Position", "Distance", "Channel"];
const COLS: [f32; 7] = [66.0, 120.0, 120.0, 0.0, 130.0, 96.0, 58.0];
const COLS_MIN: [f32; 7] = [54.0, 80.0, 80.0, 0.0, 104.0, 78.0, 44.0];
const POSITION: usize = 4;
const DISTANCE: usize = 5;
/// Least room for the message before the other columns shrink.
const MESSAGE_W: f32 = 260.0;
/// Least room for it at all.
const MESSAGE_MIN_W: f32 = 140.0;
const ROW_H: f32 = 20.0;
/// Height the table keeps when the details need the room: heading and two
/// rows.
const TABLE_MIN_H: f32 = 72.0;

/// The window's side.
#[derive(Default)]
pub struct HfdlUi {
    /// Copied from the engine: its address and seq then.
    engine_id: usize,
    seq: u64,
    /// In the order shown.
    rows: Vec<Row>,
    /// Kept for the export.
    all: Rows,
    selected: Option<u64>,
    /// `--hfdl-pick`: the n-th row is kept chosen (test runs).
    pub(super) pick: Option<usize>,
    scroll_to: bool,
    /// Seconds from UTC to local time.
    zone_s: i64,
}

/// "listening on 10 channels".
pub fn listening_text(n: usize) -> String {
    format!("listening on {n} {}", if n == 1 { "channel" } else { "channels" })
}

/// "45.70 N 9.11 E".
fn position_text(p: Option<(f64, f64)>) -> String {
    p.map_or_else(|| "—".into(), |(a, o)| format!("{:.2} {} {:.2} {}", a.abs(), if a < 0.0 { "S" } else { "N" }, o.abs(), if o < 0.0 { "W" } else { "E" }))
}

/// "27 km N"; "—" without the receiver's position or the row's.
fn distance_text(p: Option<(f64, f64)>, rx: Option<(f64, f64)>) -> String {
    match (rx, p) {
        (Some((a, o)), Some((la, lo))) => {
            let d = geo::distance_km(a, o, la, lo);
            let km = if d < 10.0 { fmt::num(d, 1) } else { thousands(d.round() as i64) };
            format!("{km} km {}", geo::compass(geo::bearing_deg(a, o, la, lo)))
        }
        _ => "—".into(),
    }
}

/// The cells of a row, as shown.
fn cells(r: &Row, rx: Option<(f64, f64)>, zone_s: i64) -> [String; 7] {
    [
        utc_clock(r.unix.floor() as i64 + zone_s),
        r.from.clone(),
        r.to.clone(),
        r.text(),
        position_text(r.position),
        distance_text(r.position, rx),
        khz_text(r.channel_hz / 1e3),
    ]
}

/// Widths of the columns in a table this wide (0: left out).
fn widths(width: f32, gap: f32, distance: bool) -> [f32; 7] {
    let fit = |position: bool| {
        let shown = |i: usize| i != 3 && (i != DISTANCE || distance) && (i != POSITION || position);
        let sum = |c: &[f32; 7]| c.iter().enumerate().filter(|(i, _)| shown(*i)).map(|(_, w)| w).sum::<f32>();
        let gaps = 6 - !distance as usize - !position as usize;
        let room = width - gaps as f32 * gap - 16.0;
        let (nat, min) = (sum(&COLS), sum(&COLS_MIN));
        let t = ((room - MESSAGE_W - min) / (nat - min)).clamp(0.0, 1.0);
        let mut w = [0.0; 7];
        for i in (0..7).filter(|&i| shown(i)) {
            w[i] = (COLS_MIN[i] + (COLS[i] - COLS_MIN[i]) * t).floor();
        }
        w[3] = (room - w.iter().sum::<f32>()).max(60.0).floor();
        w
    };
    let w = fit(true);
    if w[3] < MESSAGE_MIN_W {
        fit(false)
    } else {
        w
    }
}

fn cell(ui: &mut Ui, w: f32, t: RichText) -> egui::Response {
    ui.allocate_ui_with_layout(egui::vec2(w, ROW_H), Layout::left_to_right(Align::Center), |ui| {
        ui.set_min_size(egui::vec2(w, ROW_H));
        ui.set_max_width(w);
        ui.add(Label::new(t).truncate().sense(Sense::click()))
    })
    .inner
}

impl EtereApp {
    /// The panel is HFDL's: it runs on the tuned frequency.
    pub(super) fn hfdl_shown(&self) -> bool {
        if self.adsb_active() || self.gsm_active() {
            return false;
        }
        self.right.digital.as_ref().is_some_and(|r| r.hfdl.running && r.system.is_none() && !r.nxdn && !r.dstar && !r.ysf && !r.dpmr && !r.p25)
    }

    /// Every frame: the engine's rows when they changed.
    pub(super) fn poll_hfdl(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.digital;
        let id = std::sync::Arc::as_ptr(sh) as usize;
        let h = &mut self.hfdl;
        {
            let log = sh.hfdl.log.lock().unwrap_or_else(|p| p.into_inner());
            if id == h.engine_id && log.seq == h.seq {
                return;
            }
            h.all.clone_from(&log.rows);
            (h.engine_id, h.seq) = (id, log.seq);
        }
        h.rows = h.all.shown().into_iter().cloned().collect();
        h.zone_s = hfdl::local_offset_s();
        if let Some(r) = h.pick.and_then(|n| h.rows.get(n - 1)) {
            h.selected = Some(r.id);
            h.scroll_to = true;
        }
        if !h.rows.iter().any(|r| Some(r.id) == h.selected) {
            h.selected = None;
        }
    }

    pub(super) fn hfdl_head(&self, ui: &Ui) -> Head {
        let n = self.right.digital.as_ref().map_or(0, |r| r.hfdl.channels);
        let f = |c: Color32| TextFormat { font_id: FontId::proportional(14.0), color: c, ..Default::default() };
        let (what, on) = ("aircraft data link", listening_text(n));
        let mut job = LayoutJob::default();
        job.append(what, 0.0, f(ui.visuals().text_color()));
        job.append(&on, 14.0, f(theme::OK));
        let mut short = LayoutJob::default();
        short.append(&on, 0.0, f(theme::OK));
        Head::Badge { name: "HFDL", fill: Color32::from_rgb(23, 73, 107), job, plain: vec![what.into(), on], short: Some(short) }
    }

    pub(super) fn hfdl_count_text(&self) -> String {
        match self.hfdl.rows.len() {
            0 => "no messages".into(),
            1 => "1 message".into(),
            n => format!("{n} messages"),
        }
    }

    pub(super) fn hfdl_has_rows(&self) -> bool {
        !self.hfdl.rows.is_empty()
    }

    /// "Clear": the rows go; who is who stays known.
    pub(super) fn hfdl_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.digital.hfdl.clear();
        }
        self.digi.clear_log.push(format!("HFDL: {} rows removed", self.hfdl.rows.len()));
        self.hfdl.rows.clear();
        self.hfdl.all.clear();
        self.hfdl.selected = None;
    }

    pub(super) fn hfdl_export(&mut self) {
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let text = hfdl::csv(&self.hfdl.all, rx);
        self.save_csv("hfdl", text, self.hfdl.rows.len());
    }

    pub(super) fn hfdl_body(&mut self, ui: &mut Ui) {
        if self.digi.pos_edit.is_some() {
            self.position_line(ui);
        }
        if self.hfdl.rows.is_empty() {
            ui.label(RichText::new("no messages yet: aircraft and ground stations send short bursts, often minutes apart").size(12.5).weak());
            return;
        }
        let avail = ui.available_size();
        let gap = ui.spacing().item_spacing.y;
        let chosen = self.hfdl.selected.and_then(|id| self.hfdl.rows.iter().find(|r| r.id == id));
        let detail = chosen.map(|r| detail_jobs(r, self.settings.receiver_lat.zip(self.settings.receiver_lon), ui.visuals().strong_text_color())).unwrap_or_default();
        let wrap = avail.x - 24.0;
        let galleys: Vec<_> = detail
            .into_iter()
            .map(|mut j| {
                j.wrap.max_width = wrap;
                ui.painter().layout_job(j)
            })
            .collect();
        let need = galleys.iter().map(|g| g.size().y + gap).sum::<f32>() + 8.0;
        let detail_h = if galleys.is_empty() { 0.0 } else { need.min((avail.y - TABLE_MIN_H).max(24.0)) };
        let mut pick = None;
        ui.allocate_ui_with_layout(egui::vec2(avail.x, avail.y - detail_h), Layout::top_down(Align::Min), |ui| {
            ui.set_min_height(avail.y - detail_h - gap);
            pick = self.hfdl_table(ui, avail.x);
        });
        if !galleys.is_empty() {
            let y = ui.cursor().top();
            ui.painter().hline(ui.max_rect().x_range(), y, egui::Stroke::new(1.0, theme::GRID));
            ui.add_space(4.0);
            egui::ScrollArea::vertical().id_salt("hfdl_detail").auto_shrink([false, false]).show(ui, |ui| {
                for g in galleys {
                    ui.horizontal_top(|ui| {
                        ui.add_space(10.0);
                        ui.add(Label::new(g).selectable(true));
                    });
                }
            });
        }
        if let Some(id) = pick {
            self.hfdl.selected = if self.hfdl.selected == Some(id) { None } else { Some(id) };
            // The table may shrink for the details: the row stays in view.
            self.hfdl.scroll_to = self.hfdl.selected.is_some();
        }
    }

    /// The table; the row clicked.
    fn hfdl_table(&mut self, ui: &mut Ui, width: f32) -> Option<u64> {
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let w = widths(width, ui.spacing().item_spacing.x, rx.is_some());
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.horizontal(|ui| {
            for (w, name) in w.iter().zip(NAMES).filter(|x| *x.0 > 0.0) {
                let r = cell(ui, *w, RichText::new(name).size(12.0).color(theme::AXIS_TEXT));
                if name == "Channel" {
                    r.on_hover_text("Dial frequency, kHz (USB)");
                }
            }
        });
        let mut picked = None;
        let h = &mut self.hfdl;
        let step = ROW_H + ui.spacing().item_spacing.y;
        let mut area = egui::ScrollArea::vertical().id_salt("hfdl_rows").auto_shrink([false, false]);
        if std::mem::take(&mut h.scroll_to) {
            if let Some(i) = h.rows.iter().position(|r| Some(r.id) == h.selected) {
                let room = ui.available_height();
                area = area.vertical_scroll_offset((i as f32 * step + 0.5 * step - 0.5 * room).max(0.0));
            }
        }
        // Only the rows in view are laid out.
        area.show_rows(ui, ROW_H, h.rows.len(), |ui, range| {
            for r in &h.rows[range] {
                let bg = egui::Rect::from_min_size(ui.available_rect_before_wrap().min, egui::vec2(width - 8.0, ROW_H));
                let resp = ui.interact(bg, ui.make_persistent_id(("hfdl_row", r.id)), Sense::click());
                let sel = h.selected == Some(r.id);
                if sel {
                    ui.painter().rect_filled(bg, 2.0, theme::ACCENT_DIM);
                } else if resp.hovered() {
                    ui.painter().rect_filled(bg, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
                }
                let c = cells(r, rx, h.zone_s);
                let clicked = ui
                    .horizontal(|ui| {
                        let mut hit = false;
                        for (i, (t, w)) in c.iter().zip(w).enumerate().filter(|x| x.1 .1 > 0.0) {
                            let mut text = RichText::new(t).size(13.0);
                            if r.squitter && !sel {
                                text = text.color(theme::AXIS_TEXT.gamma_multiply(0.72));
                            } else if i == 6 || (t == "—" && !sel) {
                                text = text.color(theme::AXIS_TEXT);
                            } else if i == 0 {
                                text = text.color(theme::READOUT_FG);
                            }
                            let cr = cell(ui, w, text);
                            hit |= cr.clicked();
                            // Station names in full (a text cut short shows itself whole).
                            if (i == 1 && r.from_ground()) || (i == 2 && !r.from_ground()) {
                                cr.on_hover_text(stations::full_name(r.station));
                            }
                        }
                        hit
                    })
                    .inner;
                if resp.clicked() || clicked {
                    picked = Some(r.id);
                }
            }
        });
        picked
    }

    /// Test runs: what the panel holds.
    pub(super) fn hfdl_test_report(&self) -> String {
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let h = &self.hfdl;
        let mut s = format!("HFDL: panel {}; {}, {}", if self.hfdl_shown() { "yes" } else { "no" }, listening_text(self.right.digital.as_ref().map_or(0, |r| r.hfdl.channels)), self.hfdl_count_text());
        for r in h.rows.iter().take(30) {
            s.push_str(&format!("\n  {}{}", if h.selected == Some(r.id) { "> " } else { "" }, cells(r, rx, h.zone_s).join(" | ")));
        }
        if let Some(r) = h.rows.iter().find(|r| h.selected == Some(r.id)) {
            s.push_str(&format!("\n  Selected: {}", r.details.join("\n  ")));
        }
        s
    }
}

/// The details of a row, one paragraph each: the first starts with who, in
/// bold, and ends with where.
fn detail_jobs(r: &Row, rx: Option<(f64, f64)>, strong: Color32) -> Vec<LayoutJob> {
    let f = |size: f32, c: Color32| TextFormat { font_id: FontId::proportional(size), color: c, ..Default::default() };
    r.details
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let d = unbroken_numbers(d);
            let mut j = LayoutJob::default();
            if let (0, Some((who, rest))) = (i, d.split_once(" · ")) {
                j.append(&format!("Selected: {who}"), 0.0, f(13.0, strong));
                j.append(&format!(" · {rest}"), 0.0, f(12.5, theme::AXIS_TEXT));
                if r.position.is_some() {
                    let far = if rx.is_some() { format!(", {} from you", distance_text(r.position, rx)) } else { String::new() };
                    j.append(&unbroken_numbers(&format!(" · at {}{far}", position_text(r.position))), 0.0, f(12.5, theme::AXIS_TEXT));
                }
            } else {
                j.append(&d, 0.0, f(12.5, theme::AXIS_TEXT));
            }
            j
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_of_a_row() {
        let r = Row { unix: 1_797_933_600.4, channel_hz: 17_967e3, from: "ABC123".into(), to: "Al Muharraq".into(), station: 15, message: "Log-on (resume)".into(), position: Some((45.7, -9.11)), count: 1, ..Default::default() };
        let c = cells(&r, Some((45.46, -9.11)), 3600);
        assert_eq!(c[3..], ["Log-on (resume)", "45.70 N 9.11 W", "27 km N", "17 967"]);
        assert_eq!(c[0], utc_clock(1_797_937_200));
        assert_eq!(cells(&r, None, 0)[5], "—");
        assert!(distance_text(Some((27.97, -15.41)), Some((45.46, 9.19))).starts_with("2 9"));
        assert_eq!(listening_text(1), "listening on 1 channel");
    }

    #[test]
    fn columns_fill_the_width() {
        for width in [500.0, 564.0, 760.0, 1264.0, 1900.0] {
            for distance in [false, true] {
                let w = widths(width, 8.0, distance);
                let sum = w.iter().sum::<f32>() + (w.iter().filter(|w| **w > 0.0).count() - 1) as f32 * 8.0;
                assert!(sum <= width && sum > width - 24.0, "{width}: {sum}");
                assert_eq!(w[DISTANCE] > 0.0, distance);
                assert!(w[3] >= if width < 564.0 { 100.0 } else { MESSAGE_MIN_W }, "{width}: {w:?}");
            }
        }
        // Both side panels open in a 1280-point window: the position stays
        // until the distance needs the room.
        assert!(widths(564.0, 8.0, false)[POSITION] > 0.0 && widths(564.0, 8.0, true)[POSITION] == 0.0);
        assert!(widths(1264.0, 8.0, true)[3] > 500.0);
    }
}
