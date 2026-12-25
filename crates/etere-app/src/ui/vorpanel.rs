//! VOR, the radio beacons of the airways, in the panel under the waterfall:
//! the beacons heard with the direction the receiver is in, the chosen one
//! in full, and their lines on the map (see `engine::vor`). Where the lines
//! cross is where the user is: it is never worked out, marked or logged.

use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{self, text::LayoutJob, Align, Color32, FontId, Label, Layout, RichText, Sense, TextFormat, Ui};
use etere_dsp::vor::stations::{How, Station};
use etere_dsp::vor::State;

use super::digipanel::Head;
use super::trackmap::{MapObj, MapStyle};
use super::{adsbpanel::thousands, fmt, geo, theme, EtereApp};
use crate::engine::hfdigi::utc_clock;
use crate::engine::vor::{self, VorLog, VorRow, MEASURING_S};

/// Columns: their names, natural and smallest widths.
const NAMES: [&str; 5] = ["Beacon", "Frequency", "You are at", "Accuracy", "Last heard"];
const COLS: [f32; 5] = [170.0, 76.0, 190.0, 66.0, 74.0];
const COLS_MIN: [f32; 5] = [122.0, 60.0, 112.0, 52.0, 60.0];
const ROW_H: f32 = 22.0;
/// Height the table keeps when the details need the room: heading and two
/// rows.
const TABLE_MIN_H: f32 = 74.0;
/// "Last heard" says "now" under this many seconds.
const NOW_S: f64 = 3.0;

/// The window's side.
#[derive(Default)]
pub struct VorUi {
    /// Copied from the engine: its address and seq then.
    engine_id: usize,
    pub(super) log: VorLog,
    /// Frequency of the chosen row, kHz.
    selected: Option<u32>,
    /// The list of stations is open for this frequency.
    choosing: Option<u32>,
    zone_s: i64,
}

fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// "113.700".
fn mhz(khz: u32) -> String {
    fmt::num(f64::from(khz) / 1e3, 3)
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The beacon's cell: its name and, dimmer, its identifier; what stands for
/// them while it has none, and whether a click opens the list of stations.
fn beacon_text(r: &VorRow) -> (String, String, bool) {
    let morse = || r.last.ident.clone().unwrap_or_default();
    match (r.named.how, r.named.station) {
        (_, Some(s)) => (s.name.to_string(), s.ident.to_string(), false),
        (How::Copy(k), _) => (format!("copy of {}", mhz(k)), String::new(), false),
        (How::Choose, _) => (plural(r.named.possible.len(), "possible station", "possible stations"), morse(), true),
        _ if r.last.ident.is_some() => (morse(), "not in the table".into(), false),
        _ => ("not in the table".into(), String::new(), false),
    }
}

/// "190° from it, S": the compass point on the map when the station is known.
fn where_text(r: &VorRow) -> Option<(String, String)> {
    let b = r.last.bearing?;
    let on_map = r.named.station.map_or(b, |s| s.true_bearing(b));
    Some((whole_deg(b), format!("from it, {}", geo::compass16(on_map))))
}

/// "190°"; never "360°".
fn whole_deg(b: f64) -> String {
    format!("{}°", (b.round() as i64).rem_euclid(360))
}

fn accuracy_text(r: &VorRow) -> String {
    r.last.accuracy.map_or_else(|| "—".into(), |a| format!("±{}°", a.round() as i64))
}

/// Without a bearing: still measuring, or too weak for one.
fn no_bearing_text(r: &VorRow, tuned: bool) -> &'static str {
    if tuned && r.last.seconds < MEASURING_S {
        "measuring…"
    } else {
        "too weak for a bearing"
    }
}

/// The four lines under the table: label and text.
fn details(r: &VorRow) -> [(&'static str, String); 4] {
    let l = &r.last;
    let bearing = match (l.bearing, r.named.station) {
        (Some(b), Some(s)) => format!("{} magnetic · {} on the map", whole_deg(b), whole_deg(s.true_bearing(b))),
        (Some(b), None) => format!("{} magnetic · the line needs the station", whole_deg(b)),
        (None, _) => "none: the signal is too weak, or its bearing does not stay the same".into(),
    };
    let from = match r.named.how {
        How::Morse => "from its Morse identifier".to_string(),
        How::Position => "the nearest to the receiver position".into(),
        How::Together => "from the lines that cross".into(),
        How::Chosen => "chosen by you".into(),
        How::Choose => format!("{} on this frequency", plural(r.named.possible.len(), "station", "stations")),
        How::Copy(k) => format!("the receiver's copy of {}, not another beacon", mhz(k)),
        How::Unknown if !r.named.possible.is_empty() => "no station of this frequency has this identifier".into(),
        How::Unknown => "no station of the table on this frequency".into(),
    };
    let morse = match &l.ident {
        Some(i) => format!("Morse {i}"),
        None => "Morse not heard".into(),
    };
    let mut modulation = Vec::new();
    if let Some(d) = l.depth {
        modulation.push(format!("30 Hz {} %", fmt::num(d, 0)));
    }
    modulation.push(l.sub_hz.map_or_else(|| "subcarrier not found".into(), |f| format!("subcarrier {} Hz", thousands(f.round() as i64))));
    let mut signal = format!("carrier {} dB above the noise in 1 Hz", fmt::num(l.cn0.unwrap_or(0.0), 0));
    if let Some(o) = l.offset_hz {
        signal.push_str(&format!(" · tuning error {} Hz corrected", thousands(o.round() as i64)));
    }
    [("Bearing", bearing), ("Name", format!("{from} · {morse}")), ("Modulation", modulation.join(" · ")), ("Signal", signal)]
}

fn widths(width: f32, gap: f32) -> [f32; 5] {
    let (nat, min): (f32, f32) = (COLS.iter().sum(), COLS_MIN.iter().sum());
    let t = ((width - 14.0 - 4.0 * gap - min) / (nat - min)).clamp(0.0, 1.0);
    std::array::from_fn(|i| (COLS_MIN[i] + (COLS[i] - COLS_MIN[i]) * t).floor())
}

fn cell(ui: &mut Ui, w: f32, t: impl Into<egui::WidgetText>) -> egui::Response {
    ui.allocate_ui_with_layout(egui::vec2(w, ROW_H), Layout::left_to_right(Align::Center), |ui| {
        ui.set_min_size(egui::vec2(w, ROW_H));
        ui.set_max_width(w);
        ui.add(Label::new(t).truncate().sense(Sense::click()))
    })
    .inner
}

/// Two pieces of text of different colours on one line.
fn two(a: (&str, Color32), b: (&str, Color32), size: f32) -> LayoutJob {
    let mut j = LayoutJob::default();
    for (i, (t, c)) in [a, b].into_iter().filter(|x| !x.0.is_empty()).enumerate() {
        j.append(t, if i > 0 { 5.0 } else { 0.0 }, TextFormat { font_id: FontId::proportional(size), color: c, ..Default::default() });
    }
    j
}

/// What the user did in the body.
#[derive(Default)]
struct Asked {
    select: Option<u32>,
    list: Option<Option<u32>>,
    station: Option<(u32, Option<(&'static str, i32)>)>,
}

impl EtereApp {
    /// The panel is VOR's: it runs on the tuned frequency.
    pub(super) fn vor_shown(&self) -> bool {
        if self.adsb_active() || self.gsm_active() {
            return false;
        }
        self.right.digital.as_ref().is_some_and(|r| r.vor.running)
    }

    /// Every frame: the engine's list when it changed; a new engine gets the
    /// list of the one before.
    pub(super) fn poll_vor(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.digital;
        let id = std::sync::Arc::as_ptr(sh) as usize;
        let v = &mut self.vor;
        if id != v.engine_id {
            v.engine_id = id;
            if !v.log.rows.is_empty() {
                sh.vor.restore(&v.log);
            }
            // Whatever its number, the new engine's list is to be copied.
            v.log.seq = u64::MAX;
            v.zone_s = crate::engine::hfdl::local_offset_s();
        }
        let log = sh.vor.log();
        if log.seq != v.log.seq {
            v.log.clone_from(&log);
        }
        drop(log);
        if !v.log.rows.iter().any(|r| Some(r.khz) == v.selected) {
            v.selected = None;
        }
    }

    pub(super) fn vor_head(&self, ui: &Ui) -> Head {
        let view = self.right.digital.as_ref().map(|r| r.vor).unwrap_or_default();
        let f = |c: Color32| TextFormat { font_id: FontId::proportional(14.0), color: c, ..Default::default() };
        let (what, state) = ("aircraft radio beacons", vor::state_text(&view));
        let colour = match view.state {
            State::Bearing => theme::OK,
            State::Weak => theme::WARN,
            _ => theme::AXIS_TEXT,
        };
        let mut job = LayoutJob::default();
        job.append(what, 0.0, f(ui.visuals().text_color()));
        job.append(&state, 14.0, f(colour));
        let mut short = LayoutJob::default();
        short.append(&state, 0.0, f(colour));
        Head::Badge { name: "VOR", fill: Color32::from_rgb(23, 73, 107), job, plain: vec![what.into(), state], short: Some(short) }
    }

    pub(super) fn vor_count_text(&self) -> String {
        match self.vor.log.rows.len() {
            0 => "no beacons".into(),
            n => plural(n, "beacon", "beacons"),
        }
    }

    pub(super) fn vor_has_rows(&self) -> bool {
        !self.vor.log.rows.is_empty()
    }

    pub(super) fn vor_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.digital.vor.clear();
        }
        self.digi.clear_log.push(format!("VOR: {} rows removed", self.vor.log.rows.len()));
        self.vor.log.rows.clear();
        self.vor.selected = None;
        self.vor.choosing = None;
    }

    pub(super) fn vor_export(&mut self) {
        self.save_csv("vor", vor::csv(&self.vor.log), self.vor.log.rows.len());
    }

    /// The tuned beacon, kHz.
    fn vor_tuned(&self) -> u32 {
        self.right.digital.as_ref().map_or(0, |r| r.vor.khz)
    }

    pub(super) fn vor_body(&mut self, ui: &mut Ui) {
        if self.digi.pos_edit.is_some() {
            self.position_line(ui);
        }
        if self.sat.active {
            ui.label(RichText::new("Receiver overloaded: lower the LNA").size(13.0).strong().color(theme::ERROR))
                .on_hover_text("The signals reach the converter's full scale: the weak beacons are lost in what that adds.");
        }
        if self.vor.log.rows.is_empty() {
            ui.label(RichText::new("No beacon heard yet. Stay on a beacon's frequency for 10 to 30 seconds: its direction appears by itself, better as time goes on.").size(12.5).weak());
            return;
        }
        let avail = ui.available_size();
        // As the aircraft: the map takes what the table leaves, at least
        // 30 % of the width, at most square.
        let extra = 5.0 * ui.spacing().item_spacing.x + 24.0;
        let (table_w, table_min) = (COLS.iter().sum::<f32>() + extra, COLS_MIN.iter().sum::<f32>() + extra);
        let side = (avail.x - table_w).max((avail.x - table_min).min(avail.x * 0.3)).min(avail.y).max(80.0);
        let mut asked = Asked::default();
        ui.horizontal_top(|ui| {
            let left = (avail.x - side - 4.0 - 2.0 * ui.spacing().item_spacing.x).max(120.0);
            ui.allocate_ui_with_layout(egui::vec2(left, avail.y), Layout::top_down(Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left, avail.y));
                self.vor_left(ui, left, &mut asked);
            });
            ui.add_space(4.0);
            if let Some(k) = self.vor_map(ui, side) {
                asked.select = Some(k);
            }
        });
        if let Some(k) = asked.select {
            self.vor.selected = if self.vor.selected == Some(k) { None } else { Some(k) };
            self.vor.choosing = None;
        }
        if let Some(l) = asked.list {
            self.vor.choosing = l;
            self.vor.selected = l.or(self.vor.selected);
        }
        if let (Some((k, s)), Some(e)) = (asked.station, &self.engine) {
            let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
            e.shared.digital.vor.choose(k, s, rx);
            self.vor.choosing = None;
        }
    }

    /// The table and, under it, the chosen row in full or its stations.
    fn vor_left(&self, ui: &mut Ui, width: f32, asked: &mut Asked) {
        let rows = &self.vor.log.rows;
        let chosen = self.vor.selected.and_then(|k| rows.iter().find(|r| r.khz == k));
        let gap = ui.spacing().item_spacing.y;
        let listing = chosen.filter(|r| self.vor.choosing == Some(r.khz));
        let need: f32 = match (chosen, listing) {
            (_, Some(_)) => 260.0,
            (Some(_), None) => 4.0 * 20.0 + 10.0,
            _ => 0.0,
        };
        let h = ui.available_height();
        let below = if need == 0.0 { 0.0 } else { need.min((h - TABLE_MIN_H).max(24.0)) };
        ui.allocate_ui_with_layout(egui::vec2(width, h - below), Layout::top_down(Align::Min), |ui| {
            ui.set_min_height((h - below - gap).max(0.0));
            egui::ScrollArea::vertical().id_salt("vor_rows").auto_shrink([false, false]).show(ui, |ui| self.vor_table(ui, width, asked));
        });
        let Some(r) = chosen else { return };
        if listing.is_some() {
            self.vor_stations(ui, r, asked);
            return;
        }
        egui::ScrollArea::vertical().id_salt("vor_detail").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for (label, text) in details(r) {
                ui.horizontal(|ui| {
                    ui.set_height(18.0);
                    ui.allocate_ui_with_layout(egui::vec2(84.0, 18.0), Layout::left_to_right(Align::Center), |ui| {
                        ui.set_min_width(84.0);
                        ui.label(RichText::new(label).size(12.5).color(theme::AXIS_TEXT));
                    });
                    // A name that is not from the identifier may be put right.
                    let choice = label == "Name" && r.named.possible.len() > 1 && !matches!(r.named.how, How::Morse | How::Copy(_));
                    if choice {
                        if ui.small_button("Choose…").on_hover_text("The stations of this frequency").clicked() {
                            asked.list = Some(Some(r.khz));
                        }
                        if r.named.how == How::Chosen && ui.small_button("Undo").on_hover_text("Forget the station chosen").clicked() {
                            asked.station = Some((r.khz, None));
                        }
                    }
                    ui.add(Label::new(RichText::new(text).size(12.5)).truncate());
                });
            }
        });
    }

    fn vor_table(&self, ui: &mut Ui, width: f32, asked: &mut Asked) {
        let w = widths(width, ui.spacing().item_spacing.x);
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.horizontal(|ui| {
            for (w, name) in w.iter().zip(NAMES) {
                let r = cell(ui, *w, RichText::new(name).size(12.0).color(theme::AXIS_TEXT));
                if name == "You are at" {
                    r.on_hover_text("The direction you are in as seen from the beacon (magnetic north)");
                } else if name == "Accuracy" {
                    r.on_hover_text("The error is within twice this 95 times in 100");
                }
            }
        });
        let (now, tuned) = (unix_now(), self.vor_tuned());
        let live = self.right.digital.as_ref().is_some_and(|r| r.vor.state >= State::Weak);
        let text = theme::READOUT_FG;
        for r in &self.vor.log.rows {
            let here = r.khz == tuned;
            let bg = egui::Rect::from_min_size(ui.available_rect_before_wrap().min, egui::vec2(width - 8.0, ROW_H));
            let resp = ui.interact(bg, ui.make_persistent_id(("vor_row", r.khz)), Sense::click());
            let sel = self.vor.selected == Some(r.khz);
            if sel {
                ui.painter().rect_filled(bg, 2.0, theme::ACCENT_DIM);
            } else if resp.hovered() {
                ui.painter().rect_filled(bg, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
            }
            let copy = matches!(r.named.how, How::Copy(_));
            let dim = if sel { text } else { theme::AXIS_TEXT };
            let mut hit = resp.clicked();
            ui.horizontal(|ui| {
                let (name, ident, open) = beacon_text(r);
                let colour = if open { theme::ACCENT } else if copy { dim } else { text };
                let c = cell(ui, w[0], two((&name, colour), (&ident, dim), 13.0));
                if open {
                    if c.on_hover_text("Several stations use this frequency: click to say which one it is").clicked() {
                        asked.list = Some(Some(r.khz));
                    }
                } else {
                    hit |= c.clicked();
                }
                hit |= cell(ui, w[1], RichText::new(mhz(r.khz)).size(13.0)).clicked();
                hit |= match where_text(r) {
                    Some((b, rest)) => cell(ui, w[2], two((&b, if copy { dim } else { ui.visuals().strong_text_color() }), (&rest, if copy { dim } else { text }), 13.0)),
                    None => {
                        let t = no_bearing_text(r, here && live);
                        let weak = t.starts_with("too");
                        // A narrow column: the words that matter.
                        let t = if weak && w[2] < 136.0 { "too weak" } else { t };
                        cell(ui, w[2], RichText::new(t).size(13.0).color(if weak { theme::WARN } else { dim }))
                    }
                }
                .clicked();
                hit |= cell(ui, w[3], RichText::new(accuracy_text(r)).size(13.0)).clicked();
                let last = if here && live || now - r.heard < NOW_S { "now".to_string() } else { utc_clock(r.heard as i64 + self.vor.zone_s)[..5].to_string() };
                hit |= cell(ui, w[4], RichText::new(last).size(13.0).color(dim)).clicked();
            });
            if hit {
                asked.select = Some(r.khz);
            }
        }
    }

    /// The stations a row can be: a click on one says so.
    fn vor_stations(&self, ui: &mut Ui, r: &VorRow, asked: &mut Asked) {
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let far = |s: &Station| rx.map(|p| geo::distance_km(p.0, p.1, s.lat, s.lon));
        let mut list: Vec<&Station> = r.named.possible.iter().collect();
        list.sort_by(|a, b| match (far(a), far(b)) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            _ => (a.country, a.name).cmp(&(b.country, b.name)),
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Which station is {}?", mhz(r.khz))).size(12.5).strong());
            if ui.small_button("Cancel").clicked() {
                asked.list = Some(None);
            }
        });
        ui.spacing_mut().item_spacing.y = 1.0;
        egui::ScrollArea::vertical().id_salt("vor_stations").auto_shrink([false, false]).show_rows(ui, ROW_H, list.len(), |ui, range| {
            for s in &list[range] {
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width() - 14.0, ROW_H), Sense::click());
                if r.named.station == Some(**s) {
                    ui.painter().rect_filled(rect, 2.0, theme::ACCENT_DIM);
                } else if resp.hovered() {
                    ui.painter().rect_filled(rect, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
                }
                let km = far(s).map_or(String::new(), |d| format!(" · {} km", thousands(d.round() as i64)));
                let (font, y) = (FontId::proportional(13.0), rect.center().y);
                ui.painter().text(egui::pos2(rect.left() + 4.0, y), egui::Align2::LEFT_CENTER, s.ident, font.clone(), theme::ACCENT);
                ui.painter().text(egui::pos2(rect.left() + 50.0, y), egui::Align2::LEFT_CENTER, format!("{} · {}{km}", s.name, s.country), font, theme::READOUT_FG);
                if resp.clicked() {
                    asked.station = Some((r.khz, Some(s.key())));
                }
            }
        });
    }

    /// The stations known with their lines; the one clicked. A copy has
    /// neither.
    fn vor_map(&mut self, ui: &mut Ui, side: f32) -> Option<u32> {
        let rows: Vec<(u32, Station, Option<f64>)> = self.vor.log.rows.iter().filter_map(|r| r.named.station.map(|s| (r.khz, s, r.last.bearing.map(|b| s.true_bearing(b))))).collect();
        // On a small map only the chosen one with its name in full.
        let name = |k: u32, s: &Station| if side > 280.0 || (side >= 150.0 && self.vor.selected == Some(k)) { format!("{} {}", s.ident, s.name) } else { s.ident.to_string() };
        let objs: Vec<MapObj> = rows.iter().map(|(k, s, b)| MapObj { id: u64::from(*k), name: name(*k, s), pos: Some((s.lat, s.lon)), trail: &[], track_deg: None, line_deg: *b }).collect();
        let tip = |i: usize| {
            let (k, s, b) = &rows[i];
            format!("{} {}\n{} MHz\n{}", s.ident, s.name, mhz(*k), b.map_or("no bearing".into(), |b| format!("you are at {} from it on the map", whole_deg(b))))
        };
        let style = MapStyle { fit_all: true, rx_label: false, beacons: true, map_needs_rx: false, empty: "no station yet", centred_on: ", centred on the beacons" };
        self.track_map(ui, side, &objs, self.vor.selected.map(u64::from), &style, &tip).map(|k| k as u32)
    }

    /// Test runs: what the panel holds.
    pub(super) fn vor_test_report(&self) -> String {
        let v = &self.vor;
        let state = self.right.digital.as_ref().map(|r| vor::state_text(&r.vor)).unwrap_or_default();
        let mut s = format!("VOR: panel {}; {state}; {}{}", if self.vor_shown() { "yes" } else { "no" }, self.vor_count_text(), if self.sat.active { "; receiver overloaded" } else { "" });
        for r in &v.log.rows {
            let (name, ident, _) = beacon_text(r);
            let at = where_text(r).map_or_else(|| no_bearing_text(r, false).to_string(), |(a, b)| format!("{a} {b}"));
            s.push_str(&format!("\n  {}{name} {ident} | {} | {at} | {} | {}", if v.selected == Some(r.khz) { "> " } else { "" }, mhz(r.khz), accuracy_text(r), r.named.how.word()));
        }
        if let Some(r) = v.log.rows.iter().find(|r| v.selected == Some(r.khz)) {
            for (l, t) in details(r) {
                s.push_str(&format!("\n  {l}: {t}"));
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::vor::stations::Named;
    use etere_dsp::vor::Status;

    fn row() -> VorRow {
        let s = Station { ident: "ABC", name: "Invented", country: "XX", lat: 10.0, lon: 20.0, variation: 3.0 };
        VorRow {
            khz: 113_700,
            last: Status { bearing: Some(359.6), accuracy: Some(1.6), depth: Some(32.6), sub_hz: Some(9_999.9), cn0: Some(25.3), offset_hz: Some(-1_230.4), ..Default::default() },
            named: Named { how: How::Together, station: Some(s), possible: vec![s, s] },
            ..Default::default()
        }
    }

    #[test]
    fn cells_and_details() {
        let mut r = row();
        assert_eq!(beacon_text(&r), ("Invented".into(), "ABC".into(), false));
        assert_eq!(where_text(&r), Some(("0°".into(), "from it, N".into())));
        assert_eq!((accuracy_text(&r), mhz(r.khz)), ("±2°".into(), "113.700".into()));
        let d = details(&r).map(|x| x.1);
        assert_eq!(d[0], "0° magnetic · 3° on the map");
        assert_eq!(d[1], "from the lines that cross · Morse not heard");
        assert_eq!(d[2], "30 Hz 33 % · subcarrier 10 000 Hz");
        assert_eq!(d[3], "carrier 25 dB above the noise in 1 Hz · tuning error -1 230 Hz corrected");
        r.named = Named { how: How::Choose, station: None, ..r.named };
        assert_eq!(beacon_text(&r), ("2 possible stations".into(), String::new(), true));
        r.named.how = How::Copy(111_700);
        assert_eq!(beacon_text(&r).0, "copy of 111.700");
        r.last = Status { seconds: 20, ..Default::default() };
        assert!(where_text(&r).is_none() && accuracy_text(&r) == "—");
        assert_eq!((no_bearing_text(&r, true), no_bearing_text(&r, false)), ("measuring…", "too weak for a bearing"));
    }

    #[test]
    fn columns_fit_the_width() {
        for width in [460.0, 520.0, 640.0, 900.0] {
            let w = widths(width, 8.0);
            assert!(w.iter().sum::<f32>() + 4.0 * 8.0 <= width, "{width}: {w:?}");
        }
        assert_eq!(widths(900.0, 8.0), COLS);
    }
}
