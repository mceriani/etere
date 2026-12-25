//! LoRa in the panel under the waterfall: the amateur stations with their
//! map, their messages, and the other packets in the order they came (see
//! `engine::lora`). What the frequency showed before LoRa was there (a
//! sensor, messages) stays, under it.

use eframe::egui::{self, text::LayoutJob, Align, Color32, FontId, Label, Layout, RichText, Sense, TextFormat, Ui};

use super::adsbpanel::unbroken_numbers;
use super::digipanel::Head;
use super::hfdlpanel::listening_text;
use super::trackmap::{MapObj, MapStyle};
use super::{fmt, geo, theme, EtereApp};
use crate::engine::digital::DigitalSetting;
use crate::engine::hfdigi::utc_clock;
use crate::engine::hfdl::local_offset_s;
use crate::engine::lorarows::{self, Link, Message, Other, Rows, Station};

const ROW_H: f32 = 20.0;
/// Columns: names, natural and smallest widths; 0 takes what is left.
const STATIONS: [(&str, f32, f32); 5] = [("Station", 104.0, 74.0), ("Last", 50.0, 38.0), ("Distance", 86.0, 68.0), ("Note", 0.0, 0.0), ("Signal", 62.0, 46.0)];
const OTHERS: [(&str, f32, f32); 6] = [("Time", 72.0, 60.0), ("Network", 82.0, 64.0), ("Device", 60.0, 48.0), ("Content", 0.0, 0.0), ("Channel", 120.0, 100.0), ("Signal", 62.0, 52.0)];
const DISTANCE: usize = 2;
/// Room for the column that takes the rest before the others shrink.
const TEXT_W: f32 = 190.0;
/// The table is at least this wide beside the map: in less room there is no
/// map.
const TABLE_MIN_W: f32 = 380.0;
const MAP_MIN: f32 = 110.0;
/// Height the table keeps when the details need the room.
const TABLE_MIN_H: f32 = 66.0;
/// And what was there before LoRa, under it.
const BELOW_MIN_H: f32 = 78.0;
const FILL: Color32 = Color32::from_rgb(92, 62, 138);

/// The window's side.
#[derive(Default)]
pub struct LoraUi {
    /// Copied from the engine: its address and seq then.
    engine_id: usize,
    seq: u64,
    rows: Rows,
    selected: Option<u64>,
    /// `--lora-pick`: the n-th row is kept chosen (test runs).
    pub(super) pick: Option<usize>,
    scroll_to: bool,
    /// Seconds from UTC to local time.
    zone_s: i64,
}

/// A line of the table: all of one height, so that only those in view are
/// laid out.
#[derive(Clone, Copy)]
enum Line<'a> {
    Station(&'a Station),
    Message(&'a Message),
    /// The heading of the other packets under the stations.
    Heading,
    Other(&'a Other),
}

impl Line<'_> {
    fn id(&self) -> Option<u64> {
        match self {
            Line::Station(s) => Some(s.id),
            Line::Other(o) => Some(o.id),
            _ => None,
        }
    }
}

/// In the order shown: stations, messages, other packets, each newest
/// first.
fn lines(r: &Rows) -> Vec<Line<'_>> {
    let mut st: Vec<&Station> = r.stations.iter().collect();
    st.sort_by(|a, b| b.unix.total_cmp(&a.unix));
    let mut v: Vec<Line> = st.into_iter().map(Line::Station).collect();
    v.extend(r.messages.iter().rev().map(Line::Message));
    if !v.is_empty() && !r.others.is_empty() {
        v.push(Line::Heading);
    }
    v.extend(r.others.iter().rev().map(Line::Other));
    v
}

/// "−14 dB", "+3 dB".
fn signal_text(l: &Link) -> String {
    let d = l.snr_db.round() as i64;
    format!("{}{} dB", if d < 0 { "−" } else { "+" }, d.abs())
}

/// "27 km NE"; empty without the station's position.
fn distance_text(p: Option<(f64, f64)>, rx: Option<(f64, f64)>) -> String {
    match (rx, p) {
        (Some((a, o)), Some((la, lo))) => {
            let d = geo::distance_km(a, o, la, lo);
            format!("{} km {}", fmt::num(d, if d < 10.0 { 1 } else { 0 }), geo::compass(geo::bearing_deg(a, o, la, lo)))
        }
        _ => String::new(),
    }
}

fn message_text(m: &Message, zone_s: i64) -> String {
    let who = if m.to.is_empty() { m.from.clone() } else { format!("{} to {}", m.from, m.to) };
    format!("{} · {who}: {}", &utc_clock(m.unix.floor() as i64 + zone_s)[..5], m.text)
}

fn station_cells(s: &Station, rx: Option<(f64, f64)>, zone_s: i64) -> [String; 5] {
    [s.name.clone(), utc_clock(s.unix.floor() as i64 + zone_s)[..5].to_string(), distance_text(s.position, rx), s.note.clone(), signal_text(&s.link)]
}

fn other_cells(o: &Other, zone_s: i64) -> [String; 6] {
    [utc_clock(o.unix.floor() as i64 + zone_s), o.network().into(), o.device_text(), o.what.clone(), format!("{} · SF{}", o.link.channel_text(), o.link.sf), signal_text(&o.link)]
}

/// Widths in a table this wide; `skip`: a column left out (0).
fn widths<const N: usize>(cols: &[(&str, f32, f32); N], width: f32, gap: f32, skip: Option<usize>) -> [f32; N] {
    let shown = |i: usize| Some(i) != skip;
    let n = N - skip.is_some() as usize;
    let room = width - (n - 1) as f32 * gap - 16.0;
    let (nat, min) = cols.iter().enumerate().filter(|(i, _)| shown(*i)).fold((0.0, 0.0), |(a, b), (_, c)| (a + c.1, b + c.2));
    let t = ((room - TEXT_W - min) / (nat - min)).clamp(0.0, 1.0);
    let mut w = [0.0; N];
    for i in (0..N).filter(|&i| shown(i)) {
        w[i] = (cols[i].2 + (cols[i].1 - cols[i].2) * t).floor();
    }
    let rest = (room - w.iter().sum::<f32>()).max(50.0).floor();
    for (w, _) in w.iter_mut().zip(cols).filter(|(_, c)| c.1 == 0.0) {
        *w = rest;
    }
    w
}

/// What a click opens: one paragraph.
fn detail(l: &Line, zone_s: i64) -> Option<(String, String)> {
    let link = |k: &Link| {
        format!("{} · offset {}{} kHz · S/N {} · check ok", k.text(), if k.offset_hz < 0.0 { "−" } else { "+" }, fmt::num(k.offset_hz.abs() / 1e3, 1), signal_text(k))
    };
    let clock = |u: f64| utc_clock(u.floor() as i64 + zone_s);
    match l {
        Line::Station(s) => {
            let mut t = link(&s.link);
            t.push_str(&match &s.via {
                Some(v) => format!(" · heard through {v}"),
                None => " · heard directly".into(),
            });
            if let Some((a, o)) = s.position {
                t.push_str(&format!(" · at {} {} {} {}", fmt::num(a.abs(), 4), if a < 0.0 { "S" } else { "N" }, fmt::num(o.abs(), 4), if o < 0.0 { "W" } else { "E" }));
            }
            t.push_str(&format!(" · {}, the last at {}", if s.count == 1 { "1 packet".into() } else { format!("{} packets", s.count) }, clock(s.unix)));
            if !s.note.is_empty() {
                t.push_str(&format!(" · {}", s.note));
            }
            Some((s.name.clone(), t))
        }
        Line::Other(o) => {
            let who = if o.device.is_some() { format!("{} {}", o.network(), o.device_text()) } else { o.network().to_string() };
            Some((who, format!("{} · {} · at {}", link(&o.link), o.text(), clock(o.unix))))
        }
        _ => None,
    }
}

fn cell(ui: &mut Ui, w: f32, t: impl Into<egui::WidgetText>) -> egui::Response {
    ui.allocate_ui_with_layout(egui::vec2(w, ROW_H), Layout::left_to_right(Align::Center), |ui| {
        ui.set_min_size(egui::vec2(w, ROW_H));
        ui.set_max_width(w);
        ui.add(Label::new(t).truncate().sense(Sense::click()))
    })
    .inner
}

fn heading<const N: usize>(ui: &mut Ui, cols: &[(&str, f32, f32); N], w: &[f32; N]) {
    ui.horizontal(|ui| {
        for (w, c) in w.iter().zip(cols).filter(|x| *x.0 > 0.0) {
            let r = cell(ui, *w, RichText::new(c.0).size(12.0).color(theme::AXIS_TEXT));
            match c.0 {
                "Signal" => {
                    r.on_hover_text("Signal against the noise in the channel's bandwidth: LoRa is read also below the noise (negative)");
                }
                "Device" => {
                    r.on_hover_text("Last two digits of the device's address");
                }
                _ => {}
            }
        }
    });
}

impl EtereApp {
    /// The panel starts with LoRa: it runs, and has packets, or the dial is
    /// on a channel known for it, or nothing else was asked for.
    pub(super) fn lora_shown(&self) -> bool {
        if self.adsb_active() || self.gsm_active() {
            return false;
        }
        let asked = self.settings.digital() == DigitalSetting::Lora;
        self.right.digital.as_ref().is_some_and(|r| r.lora.running && (asked || r.lora.near || !self.lora.rows.is_empty()) && r.system.is_none() && !r.nxdn && !r.dstar && !r.ysf && !r.dpmr && !r.p25)
    }

    /// Every frame: the engine's rows when they changed.
    pub(super) fn poll_lora(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.digital;
        let id = std::sync::Arc::as_ptr(sh) as usize;
        let l = &mut self.lora;
        {
            let log = sh.lora.log.lock().unwrap_or_else(|p| p.into_inner());
            if id == l.engine_id && log.seq == l.seq {
                return;
            }
            l.rows.clone_from(&log.rows);
            (l.engine_id, l.seq) = (id, log.seq);
        }
        l.zone_s = local_offset_s();
        let ids: Vec<u64> = lines(&l.rows).iter().filter_map(Line::id).collect();
        if let Some(&r) = l.pick.and_then(|n| ids.get(n - 1)) {
            l.selected = Some(r);
            l.scroll_to = true;
        }
        if !l.selected.is_some_and(|s| ids.contains(&s)) {
            l.selected = None;
        }
    }

    /// `other`: what the header would say without LoRa; a badge (a sensor,
    /// tones) is said after it.
    pub(super) fn lora_head(&self, ui: &Ui, other: Head) -> Head {
        let n = self.right.digital.as_ref().map_or(0, |r| r.lora.channels);
        let f = |c: Color32| TextFormat { font_id: FontId::proportional(14.0), color: c, ..Default::default() };
        let r = &self.lora.rows;
        let what = match (r.stations.is_empty(), r.others.is_empty()) {
            (false, true) => "APRS",
            (true, false) => "packets",
            (false, false) => "APRS and packets",
            _ => "",
        };
        let on = listening_text(n);
        let (mut job, mut short, mut plain) = (LayoutJob::default(), LayoutJob::default(), Vec::new());
        if !what.is_empty() {
            job.append(what, 0.0, f(ui.visuals().widgets.inactive.text_color()));
            plain.push(what.to_string());
        }
        job.append(&on, if what.is_empty() { 0.0 } else { 14.0 }, f(theme::OK));
        // The buttons take the room of the open panel.
        short.append(on.trim_start_matches("listening on "), 0.0, f(theme::OK));
        plain.push(on);
        if let Head::Badge { name, plain: p, .. } = other {
            let t = format!("{name}: {}", p.join(" · "));
            job.append(&t, 18.0, f(theme::AXIS_TEXT));
            plain.push(t);
        }
        Head::Badge { name: "LoRa", fill: FILL, job, plain, short: Some(short) }
    }

    pub(super) fn lora_count_text(&self) -> String {
        let r = &self.lora.rows;
        let pl = |n: u64, one: &str| format!("{n} {one}{}", if n == 1 { "" } else { "s" });
        let mut parts = Vec::new();
        if !r.stations.is_empty() {
            parts.push(pl(r.stations.len() as u64, "station"));
        }
        parts.push(if r.packets == 0 { "no packets".into() } else { pl(r.packets, "packet") });
        let below = self.digi.count_text();
        if !below.is_empty() {
            parts.push(below);
        }
        parts.join(" · ")
    }

    pub(super) fn lora_has_rows(&self) -> bool {
        !self.lora.rows.is_empty() || self.digi.has_items()
    }

    /// "Clear": the packets, and what was under them.
    pub(super) fn lora_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.digital.lora.clear();
        }
        let n = self.lora.rows.len();
        if self.digi.has_items() {
            self.digi.clear_frequency(self.tuning.vfo);
        }
        self.digi.clear_log.push(format!("LoRa: {n} rows removed"));
        self.lora.rows.clear();
        self.lora.selected = None;
    }

    pub(super) fn lora_export(&mut self) {
        // What is under the packets has its own file.
        if self.digi.has_items() {
            self.export_items();
        }
        if !self.lora.rows.is_empty() {
            let text = lorarows::csv(&self.lora.rows, self.receiver_pos());
            self.save_csv("lora", text, self.lora.rows.len());
        }
    }

    pub(super) fn lora_body(&mut self, ui: &mut Ui) {
        let avail = ui.available_size();
        let gap = ui.spacing().item_spacing.y;
        // Something else of this frequency: its part at the bottom.
        let empty = self.lora.rows.is_empty();
        let below = if !self.digi.has_items() {
            0.0
        } else if empty {
            avail.y - 34.0
        } else {
            (0.42 * avail.y).max(BELOW_MIN_H).floor()
        };
        ui.allocate_ui_with_layout(egui::vec2(avail.x, avail.y - below), Layout::top_down(Align::Min), |ui| {
            ui.set_min_height(avail.y - below - gap);
            ui.set_max_height(avail.y - below - gap);
            if empty {
                if self.digi.pos_edit.is_some() && below == 0.0 {
                    self.position_line(ui);
                }
                ui.add(Label::new(RichText::new("no LoRa packets yet: they are short and often minutes apart").size(12.5).weak()).truncate());
            } else {
                self.lora_part(ui);
            }
        });
        if below > 0.0 {
            let y = ui.cursor().top();
            ui.painter().hline(ui.max_rect().x_range(), y, egui::Stroke::new(1.0, theme::GRID));
            ui.add_space(4.0);
            self.items_body(ui);
        }
    }

    /// Table, details and, with amateur stations, the map.
    fn lora_part(&mut self, ui: &mut Ui) {
        let avail = ui.available_size();
        let gap = ui.spacing().item_spacing.x;
        let stations = !self.lora.rows.stations.is_empty();
        let side = avail.y.min(avail.x * 0.42).min(avail.x - TABLE_MIN_W - 4.0 - 2.0 * gap).floor();
        let map = stations && side >= MAP_MIN;
        let mut pick = None;
        ui.horizontal_top(|ui| {
            let left = if map { avail.x - side - 4.0 - 2.0 * gap } else { avail.x };
            ui.allocate_ui_with_layout(egui::vec2(left, avail.y), Layout::top_down(Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left, avail.y));
                if stations && (self.digi.pos_edit.is_some() || !map) {
                    self.position_line(ui);
                }
                pick = self.lora_left(ui, left);
            });
            if map {
                ui.add_space(4.0);
                if let Some(id) = self.lora_map(ui, side) {
                    pick = Some(id);
                }
            }
        });
        if let Some(id) = pick {
            let l = &mut self.lora;
            l.selected = if l.selected == Some(id) { None } else { Some(id) };
            // The table may shrink for the details: the row stays in view.
            l.scroll_to = l.selected.is_some();
        }
    }

    /// Table and, under it, the row chosen in full; the row clicked.
    fn lora_left(&mut self, ui: &mut Ui, width: f32) -> Option<u64> {
        let l = &self.lora;
        let avail = ui.available_height();
        let gap = ui.spacing().item_spacing.y;
        let galley = lines(&l.rows).iter().find(|x| x.id().is_some() && x.id() == l.selected).and_then(|x| detail(x, l.zone_s)).map(|(who, rest)| {
            let f = |size: f32, c: Color32| TextFormat { font_id: FontId::proportional(size), color: c, ..Default::default() };
            let mut j = LayoutJob::default();
            j.append(&format!("Selected: {}", unbroken_numbers(&who)), 0.0, f(13.0, ui.visuals().strong_text_color()));
            j.append(&unbroken_numbers(&format!(" · {rest}")), 0.0, f(12.5, theme::AXIS_TEXT));
            j.wrap.max_width = width - 24.0;
            ui.painter().layout_job(j)
        });
        let detail_h = galley.as_ref().map_or(0.0, |g| (g.size().y + gap + 8.0).min((avail - TABLE_MIN_H).max(24.0)));
        let mut pick = None;
        ui.allocate_ui_with_layout(egui::vec2(width, avail - detail_h), Layout::top_down(Align::Min), |ui| {
            ui.set_min_height(avail - detail_h - gap);
            pick = self.lora_table(ui, width);
        });
        if let Some(g) = galley {
            let (x, y) = (ui.min_rect().left(), ui.cursor().top());
            ui.painter().hline(x..=x + width - 8.0, y, egui::Stroke::new(1.0, theme::GRID));
            ui.add_space(4.0);
            egui::ScrollArea::vertical().id_salt("lora_detail").min_scrolled_height(16.0).auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.add_space(10.0);
                    ui.add(Label::new(g).selectable(true));
                });
            });
        }
        pick
    }

    fn lora_table(&mut self, ui: &mut Ui, width: f32) -> Option<u64> {
        let rx = self.receiver_pos();
        let l = &mut self.lora;
        let v = lines(&l.rows);
        let gap = ui.spacing().item_spacing.x;
        let ws = widths(&STATIONS, width, gap, rx.is_none().then_some(DISTANCE));
        let wo = widths(&OTHERS, width, gap, None);
        ui.spacing_mut().item_spacing.y = 2.0;
        if l.rows.stations.is_empty() {
            heading(ui, &OTHERS, &wo);
        } else {
            heading(ui, &STATIONS, &ws);
        }
        let step = ROW_H + ui.spacing().item_spacing.y;
        let mut area = egui::ScrollArea::vertical().id_salt("lora_rows").min_scrolled_height(ROW_H).auto_shrink([false, false]);
        if std::mem::take(&mut l.scroll_to) {
            if let Some(i) = v.iter().position(|x| x.id().is_some() && x.id() == l.selected) {
                let room = ui.available_height();
                area = area.vertical_scroll_offset((i as f32 * step + 0.5 * step - 0.5 * room).max(0.0));
            }
        }
        let (selected, zone_s) = (l.selected, l.zone_s);
        let mut picked = None;
        // Only the rows in view are laid out.
        area.show_rows(ui, ROW_H, v.len(), |ui, range| {
            for x in &v[range] {
                let bg = egui::Rect::from_min_size(ui.available_rect_before_wrap().min, egui::vec2(width - 8.0, ROW_H));
                let Some(id) = x.id() else {
                    match x {
                        Line::Message(m) => {
                            let t = message_text(m, zone_s);
                            ui.horizontal(|ui| cell(ui, width - 16.0, RichText::new(&t).size(12.5).color(theme::AXIS_TEXT)).on_hover_text(&m.text));
                        }
                        _ => heading(ui, &OTHERS, &wo),
                    }
                    continue;
                };
                let resp = ui.interact(bg, ui.make_persistent_id(("lora_row", id)), Sense::click());
                let sel = selected == Some(id);
                if sel {
                    ui.painter().rect_filled(bg, 2.0, theme::ACCENT_DIM);
                } else if resp.hovered() {
                    ui.painter().rect_filled(bg, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
                }
                let weak = |t: RichText| if sel { t } else { t.color(theme::AXIS_TEXT) };
                let mut hit = resp.clicked();
                ui.horizontal(|ui| match x {
                    Line::Station(s) => {
                        for (i, (t, w)) in station_cells(s, rx, zone_s).iter().zip(ws).enumerate().filter(|x| x.1 .1 > 0.0) {
                            let t = RichText::new(t).size(13.0);
                            hit |= cell(ui, w, match i {
                                0 => t.strong(),
                                4 => weak(t),
                                _ => t,
                            })
                            .clicked();
                        }
                    }
                    Line::Other(o) => {
                        for (i, (t, w)) in other_cells(o, zone_s).iter().zip(wo).enumerate() {
                            if i == 3 && !o.aside.is_empty() {
                                // "Data, 24 octets · encrypted", the end grey.
                                let f = |c: Color32| TextFormat { font_id: FontId::proportional(13.0), color: c, ..Default::default() };
                                let mut j = LayoutJob::default();
                                j.append(t, 0.0, f(if sel { ui.visuals().strong_text_color() } else { ui.visuals().widgets.inactive.text_color() }));
                                j.append(&format!(" · {}", o.aside), 0.0, f(theme::AXIS_TEXT));
                                hit |= cell(ui, w, j).clicked();
                                continue;
                            }
                            let r = RichText::new(t).size(13.0);
                            hit |= cell(ui, w, if i >= 4 || t == "—" { weak(r) } else { r }).clicked();
                        }
                    }
                    _ => {}
                });
                if hit {
                    picked = Some(id);
                }
            }
        });
        picked
    }

    fn lora_map(&mut self, ui: &mut Ui, side: f32) -> Option<u64> {
        let rx = self.receiver_pos();
        let zone_s = self.lora.zone_s;
        let st: Vec<Station> = self.lora.rows.stations.iter().filter(|s| s.position.is_some()).cloned().collect();
        let objs: Vec<MapObj> = st.iter().map(|s| MapObj { id: s.id, name: s.name.clone(), pos: s.position, trail: &[], track_deg: None, line_deg: None }).collect();
        let tip = |i: usize| {
            let s = &st[i];
            let mut t = format!("{}\nlast packet at {}", s.name, utc_clock(s.unix.floor() as i64 + zone_s));
            if rx.is_some() {
                t.push_str(&format!("\n{} from you", distance_text(s.position, rx)));
            }
            if !s.note.is_empty() {
                t.push_str(&format!("\n{}", s.note));
            }
            t
        };
        let style = MapStyle { fit_all: false, rx_label: false, beacons: false, map_needs_rx: false, empty: "no station with a position", centred_on: ", centred on the stations (receiver position not set)" };
        self.track_map(ui, side, &objs, self.lora.selected, &style, &tip)
    }

    /// Test runs: what the panel holds.
    pub(super) fn lora_test_report(&self) -> String {
        let rx = self.receiver_pos();
        let l = &self.lora;
        let mut s = format!("LoRa: panel {}; {}, {}", if self.lora_shown() { "yes" } else { "no" }, listening_text(self.right.digital.as_ref().map_or(0, |r| r.lora.channels)), self.lora_count_text());
        let v = lines(&l.rows);
        for x in v.iter().take(30) {
            let t = match x {
                Line::Station(x) => station_cells(x, rx, l.zone_s).join(" | "),
                Line::Message(m) => message_text(m, l.zone_s),
                Line::Heading => "(packets)".into(),
                Line::Other(o) => format!("{}{}", other_cells(o, l.zone_s).join(" | "), if o.aside.is_empty() { String::new() } else { format!(" ({})", o.aside) }),
            };
            s.push_str(&format!("\n  {}{t}", if x.id().is_some() && x.id() == l.selected { "> " } else { "" }));
        }
        if let Some((who, t)) = v.iter().find(|x| x.id().is_some() && x.id() == l.selected).and_then(|x| detail(x, l.zone_s)) {
            s.push_str(&format!("\n  Selected: {who} · {t}"));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::lora::Packet;

    fn rows() -> Rows {
        let mut r = Rows::default();
        let mut add = |octets: &[u8], sync: u8, snr_db: f64, t: f64| {
            r.add(&Packet { channel: crate::engine::lora::KNOWN[0], time_s: 0.0, end_s: 1.0, sf: 12, cr: 1, sync, snr_db, offset_hz: -2600.0, octets: octets.to_vec() }, 1_797_933_600.0 + t);
        };
        add(b"<\xff\x01IW2QQ-9>APLRT1,IR2ZZ-13*:!4530.60N/00919.80E>088/036", 0x12, -14.4, 0.0);
        add(b"<\xff\x01IR2ZZ-13>APLRG1:>testing", 0x12, -9.0, 60.0);
        add(b"<\xff\x01IW2QQ-9>APLRT1,IR2ZZ-13*::IR2ZZ-13 :a stasera", 0x12, 3.2, 120.0);
        add(&[200; 32], 0x12, -5.0, 180.0);
        r
    }

    #[test]
    fn lines_in_order_with_their_cells() {
        let r = rows();
        let v = lines(&r);
        let kinds: String = v.iter().map(|l| match l {
            Line::Station(_) => 's',
            Line::Message(_) => 'm',
            Line::Heading => 'h',
            Line::Other(_) => 'o',
        }).collect();
        assert_eq!(kinds, "ssmmho");
        let Line::Station(s) = v[0] else { panic!() };
        let c = station_cells(s, Some((45.46, 9.19)), 0);
        assert_eq!((c[0].as_str(), c[1].as_str(), c[3].as_str(), c[4].as_str()), ("IW2QQ-9", "10:02", "67 km/h", "+3 dB"));
        assert!(c[2].ends_with("km NE"), "{c:?}");
        let Line::Message(m) = v[2] else { panic!() };
        assert_eq!(message_text(m, 0), "10:02 · IW2QQ-9 to IR2ZZ-13: a stasera");
        let (who, t) = detail(&v[0], 0).unwrap();
        assert_eq!(who, "IW2QQ-9");
        assert!(t.starts_with("433.775 MHz · SF12, 125 kHz, rate 4/5 · offset −2.6 kHz · S/N +3 dB · check ok · heard through IR2ZZ-13 · at 45.5100 N 9.3300 E · 2 packets"), "{t}");
        let Line::Other(o) = v[5] else { panic!() };
        assert_eq!(other_cells(o, 0)[1..], ["Private", "—", "Data, 32 octets", "433.775 · SF12", "−5 dB"]);
    }

    #[test]
    fn columns_fill_the_width() {
        for width in [380.0, 500.0, 760.0, 1264.0] {
            for skip in [None, Some(DISTANCE)] {
                let w = widths(&STATIONS, width, 8.0, skip);
                let n = w.iter().filter(|w| **w > 0.0).count();
                let sum = w.iter().sum::<f32>() + (n - 1) as f32 * 8.0;
                assert!(sum <= width && sum > width - 24.0 && n == 5 - skip.is_some() as usize && w[3] >= 60.0, "{width}: {w:?}");
            }
        }
    }
}
