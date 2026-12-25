//! Aircraft (ADS-B) in the "Digitale" panel: shown instead of the decoded
//! items while the engine decodes 1090 MHz (see `engine::adsb`). The header
//! keeps its place and size; the body, opened only by the user's button,
//! shows the aircraft table on the left and the map on the right.
//!
//! Units: altitude in feet, ground speed in km/h (knots and metres on
//! hover), track in degrees with the compass point.

use eframe::egui::{self, text::LayoutJob, Align, Color32, FontId, Layout, RichText, Sense, TextFormat, Ui};

use super::digipanel::Head;
use super::trackmap::{MapObj, MapStyle};
use super::{fmt, geo, theme, EtereApp};
use crate::engine::adsb::{AdsbSnapshot, AdsbState, Plane};
use etere_dsp::adsb::frame::{nacp_metres, Category};
use crate::engine::RunState;

/// The vertical rate shows as an arrow beyond this, ft/min.
pub const CLIMB_FPM: i32 = 250;
/// "Sentito" says "ora" under this many seconds.
pub const NOW_S: f64 = 2.0;
const FT_M: f64 = 0.3048;
const KT_KMH: f64 = 1.852;
/// Natural and smallest column widths of the table (narrower windows
/// shrink the columns down to the smallest, then the map gives way).
const COLS: [f32; 6] = [80.0, 100.0, 76.0, 66.0, 74.0, 46.0];
const COLS_MIN: [f32; 6] = [64.0, 86.0, 64.0, 58.0, 62.0, 42.0];
/// Height the table keeps when the detail lines of the chosen row need the
/// room: its heading and two rows.
const TABLE_MIN_H: f32 = 81.0;

/// The window's side of the aircraft view.
#[derive(Default)]
pub struct AdsbUi {
    /// The latest snapshot copied from the engine.
    snap: AdsbSnapshot,
    /// The engine the snapshot and the receiver position belong to.
    engine_id: usize,
    /// Receiver position last given to the engine.
    rx_sent: Option<Option<(f64, f64)>>,
    /// Selected aircraft (address, or the Mode A/C row's id); the row is
    /// to be scrolled into view.
    pub(super) selected: Option<u32>,
    /// `--adsb-pick`: the n-th row is kept chosen (test runs).
    pub(super) pick: Option<usize>,
    scroll_to: bool,
    /// Test runs: the last tooltip shown on the table, "Svuota" outcomes.
    tip_log: Option<String>,
    clear_log: Vec<String>,
}

/// `36000` -> "36 000".
pub fn thousands(v: i64) -> String {
    let digits = v.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + 4);
    if v < 0 {
        out.push('-');
    }
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// "36 000 ft", with ↑ / ↓ beyond ±[`CLIMB_FPM`] (the GNSS altitude when
/// there is no barometric one).
pub fn altitude_text(p: &Plane) -> String {
    match p.altitude_ft.or(if p.modeac.is_none() { p.extra.gnss_alt_ft } else { None }) {
        Some(ft) => {
            let arrow = match p.vertical_rate_fpm {
                Some(v) if v > CLIMB_FPM => " ↑",
                Some(v) if v < -CLIMB_FPM => " ↓",
                _ => "",
            };
            format!("{} ft{arrow}", thousands(ft as i64))
        }
        None if p.surface => "on the ground".into(),
        None => "—".into(),
    }
}

/// Hover on the altitude: "10 973 m · climbing 320 m/min" or "level altitude".
pub fn altitude_tip(p: &Plane) -> String {
    if p.altitude_ft.is_none() && p.modeac.is_none() && p.extra.gnss_alt_ft.is_some() {
        return "GPS altitude (no barometric altitude)".into();
    }
    let m = p.altitude_ft.map(|ft| format!("{} m", thousands((ft as f64 * FT_M).round() as i64)));
    let vr = p.vertical_rate_fpm.map(|v| {
        let mpm = thousands((v.abs() as f64 * FT_M).round() as i64);
        if v > CLIMB_FPM {
            format!("climbing {mpm} m/min")
        } else if v < -CLIMB_FPM {
            format!("descending {mpm} m/min")
        } else {
            "level altitude".to_string()
        }
    });
    match (m, vr) {
        (Some(m), Some(v)) => format!("{m} · {v}"),
        (Some(m), None) => m,
        (None, Some(v)) => v,
        (None, None) => "altitude not received".into(),
    }
}

/// The vertical rate in words (detail line).
fn climb_words(p: &Plane) -> Option<String> {
    p.vertical_rate_fpm.map(|v| {
        if v > CLIMB_FPM {
            format!("climbing {} m/min", thousands((v as f64 * FT_M).round() as i64))
        } else if v < -CLIMB_FPM {
            format!("descending {} m/min", thousands((-v as f64 * FT_M).round() as i64))
        } else {
            "level altitude".into()
        }
    })
}

/// "802 km/h" (ground speed).
pub fn speed_text(p: &Plane) -> String {
    p.ground_speed_kt.map_or("—".into(), |kt| format!("{} km/h", thousands((kt as f64 * KT_KMH).round() as i64)))
}

/// Hover on the speed: "433 kt".
pub fn speed_tip(p: &Plane) -> String {
    p.ground_speed_kt.map_or("speed not received".into(), |kt| format!("{} kt", kt.round() as i64))
}

/// "50° NE".
pub fn track_text(p: &Plane) -> String {
    p.track_deg.map_or("—".into(), |t| {
        let d = (t.round() as i64).rem_euclid(360);
        format!("{d}° {}", geo::compass(d as f64))
    })
}

/// "42 km E" from the receiver; "—" without its position or the aircraft's.
pub fn distance_text(p: &Plane, rx: Option<(f64, f64)>) -> String {
    match (rx, p.position) {
        (Some((a, o)), Some((la, lo))) => {
            let d = geo::distance_km(a, o, la, lo);
            format!("{} km {}", fmt::num(d, if d < 10.0 { 1 } else { 0 }), geo::compass(geo::bearing_deg(a, o, la, lo)))
        }
        _ => "—".into(),
    }
}

/// "now" under [`NOW_S`], then "3 s".
pub fn heard_text(age_s: f64) -> String {
    if age_s < NOW_S {
        "now".into()
    } else {
        format!("{} s", age_s.floor() as i64)
    }
}

/// The flight's name: the callsign, else the address (shown grey); a Mode
/// A/C row "A/C 7000" (grey).
pub fn name_text(p: &Plane) -> (String, bool) {
    if p.modeac.is_some() {
        return (format!("A/C {}", code_text(p.squawk)), false);
    }
    match &p.callsign {
        Some(c) => (c.clone(), true),
        None => (format!("{:06X}", p.address), false),
    }
}

/// "7000" (four octal digits), "—" when not known.
fn code_text(q: Option<u16>) -> String {
    q.map_or("—".into(), |q| format!("{q:04o}"))
}

/// Hover on the flight cell of a Mode A/C row.
pub fn modeac_tip(p: &Plane) -> String {
    format!("Mode A/C reply: transponder code {} · no name, no position", code_text(p.squawk))
}

/// Words for the special transponder codes.
pub fn code_words(q: u16) -> Option<&'static str> {
    Some(match q {
        0o7700 => "emergency",
        0o7600 => "radio failure",
        0o7500 => "unlawful interference",
        0o7000 => "visual flight",
        0o2000 => "no code assigned",
        _ => return None,
    })
}

/// "7000 (visual flight)".
fn code_with_words(q: u16) -> String {
    match code_words(q) {
        Some(w) => format!("{q:04o} ({w})"),
        None => format!("{q:04o}"),
    }
}

/// The type-28 emergency state in words.
pub fn emergency_words(e: u8) -> &'static str {
    match e {
        1 => "general emergency",
        2 => "medical",
        3 => "minimum fuel",
        4 => "no communications",
        5 => "unlawful interference",
        6 => "downed aircraft",
        7 => "reserved",
        _ => "none",
    }
}

/// The cells of one row, as displayed.
pub fn row_cells(p: &Plane, rx: Option<(f64, f64)>) -> [String; 6] {
    [name_text(p).0, altitude_text(p), speed_text(p), track_text(p), distance_text(p, rx), heard_text(p.age_s)]
}

/// "6 aircraft · 2 with position · 3 Mode A/C only" ("1 aircraft").
pub fn count_text(planes: &[Plane]) -> String {
    let n = planes.len();
    if n == 0 {
        return "no aircraft".into();
    }
    let with_pos = planes.iter().filter(|p| p.position.is_some()).count();
    let ac = planes.iter().filter(|p| p.modeac.is_some()).count();
    let mut s = format!("{n} aircraft");
    if with_pos > 0 {
        s.push_str(&format!(" · {with_pos} with position"));
    }
    if ac > 0 {
        s.push_str(&format!(" · {ac} Mode A/C only"));
    }
    s
}

impl EtereApp {
    /// Every frame: the snapshot when it changed, the receiver position
    /// when it changed (or a new engine started).
    pub(super) fn poll_adsb(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.adsb;
        let id = std::sync::Arc::as_ptr(sh) as usize;
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let a = &mut self.adsb;
        if id != a.engine_id {
            a.engine_id = id;
            a.rx_sent = None;
            a.snap = AdsbSnapshot::default();
        }
        if a.rx_sent != Some(rx) {
            sh.set_receiver(rx);
            a.rx_sent = Some(rx);
        }
        let s = sh.lock();
        if s.seq != a.snap.seq {
            a.snap.clone_from(&s);
        }
        drop(s);
        if let Some(n) = a.pick {
            if let Some(p) = a.snap.planes.get(n - 1) {
                a.selected = Some(p.address);
            }
        }
    }

    pub(super) fn receiver_pos(&self) -> Option<(f64, f64)> {
        self.settings.receiver_lat.zip(self.settings.receiver_lon)
    }

    /// The engine's ADS-B state (not tuned on 1090 MHz while stopped).
    pub(super) fn adsb_state(&self) -> AdsbState {
        match &self.engine {
            Some(e) if e.shared.state() == RunState::Running => e.shared.adsb.state(),
            _ => AdsbState::NotTuned,
        }
    }

    pub(super) fn adsb_active(&self) -> bool {
        self.adsb_state() == AdsbState::Active
    }

    /// The header's left part while tuned on 1090 MHz, or None.
    pub(super) fn adsb_head(&self, ui: &Ui) -> Option<Head> {
        let st = self.adsb_state();
        if let Some((long, short)) = st.reason() {
            return Some(Head::Weak(long, short));
        }
        if st != AdsbState::Active {
            return None;
        }
        let mut job = LayoutJob::default();
        job.append("aircraft", 0.0, TextFormat { font_id: FontId::proportional(14.0), color: ui.visuals().text_color(), ..Default::default() });
        // No room beside the buttons and the count: the word goes (the count
        // says "aircraft" too) instead of being cut to "…".
        Some(Head::Badge { name: "ADS-B", fill: Color32::from_rgb(20, 115, 120), job, plain: vec!["aircraft".into()], short: Some(LayoutJob::default()) })
    }

    pub(super) fn adsb_count_text(&self) -> String {
        count_text(&self.adsb.snap.planes)
    }

    pub(super) fn adsb_has_rows(&self) -> bool {
        !self.adsb.snap.planes.is_empty()
    }

    /// "Svuota": the worker empties its table; the window's copy goes now.
    pub(super) fn adsb_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.adsb.clear();
        }
        let n = self.adsb.snap.planes.len();
        self.adsb.clear_log.push(format!("{n} rows removed"));
        self.adsb.snap.planes.clear();
        self.adsb.selected = None;
    }

    /// The body: the table (and the receiver position's line) on the left,
    /// the map on the right, as the positions layout of the other data.
    pub(super) fn adsb_body(&mut self, ui: &mut Ui) {
        let avail = ui.available_size();
        // The table keeps its natural width while it can; the map gets the
        // rest (at most square), never less than 30 % of the width.
        // Columns, their gaps, the scroll bar and the space before the map.
        let extra = 7.0 * ui.spacing().item_spacing.x + 30.0;
        let table_w: f32 = COLS.iter().sum::<f32>() + extra;
        let table_min: f32 = COLS_MIN.iter().sum::<f32>() + extra;
        let side = (avail.x - table_w).max((avail.x - table_min).min(avail.x * 0.3)).min(avail.y).max(80.0);
        let mut pick: Option<u32> = None;
        ui.horizontal_top(|ui| {
            let left_w = (avail.x - side - 4.0 - 2.0 * ui.spacing().item_spacing.x).max(120.0);
            ui.allocate_ui_with_layout(egui::vec2(left_w, avail.y), Layout::top_down(Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left_w, avail.y));
                self.position_line(ui);
                if self.adsb.snap.planes.is_empty() {
                    ui.label(RichText::new("No aircraft received so far (an aircraft appears after 2 valid messages)").weak());
                    return;
                }
                let detail = self.adsb.selected.and_then(|a| self.adsb.snap.planes.iter().find(|p| p.address == a)).map(detail_lines).unwrap_or_default();
                // Wrapped lines never break inside a number ("36 000 ft").
                let detail: Vec<String> = detail.iter().map(|d| unbroken_numbers(d)).collect();
                // The detail lines are shown whole, wrapped on the table's
                // width, under the table: the table keeps at least its
                // heading and two rows, and the detail scrolls when even
                // that leaves it too little room.
                let font = FontId::proportional(12.5);
                let gap = ui.spacing().item_spacing.y;
                let need: f32 = detail.iter().map(|d| ui.painter().layout(d.clone(), font.clone(), theme::AXIS_TEXT, left_w - 4.0).size().y + gap).sum();
                let avail_h = ui.available_height();
                let detail_h = if detail.is_empty() { 0.0 } else { (need + 4.0).min((avail_h - TABLE_MIN_H).max(22.0)) };
                egui::ScrollArea::vertical().id_salt("adsb_aircraft").max_height((avail_h - detail_h).max(40.0)).auto_shrink([false, false]).show(ui, |ui| {
                    pick = self.adsb_table(ui, left_w);
                });
                if !detail.is_empty() {
                    ui.add_space(2.0);
                    egui::ScrollArea::vertical().id_salt("adsb_detail").max_height(detail_h - 2.0).auto_shrink([false, true]).show(ui, |ui| {
                        ui.set_max_width(left_w - 4.0);
                        for d in &detail {
                            ui.add(egui::Label::new(RichText::new(d).font(font.clone()).color(theme::AXIS_TEXT)).wrap());
                        }
                    });
                }
            });
            ui.add_space(4.0);
            if let Some(a) = self.adsb_map(ui, side) {
                // From the map: the row is selected and scrolled into view.
                if self.adsb.selected != Some(a) {
                    self.adsb.selected = Some(a);
                    self.adsb.scroll_to = true;
                }
            }
        });
        if let Some(a) = pick {
            self.adsb.selected = if self.adsb.selected == Some(a) { None } else { Some(a) };
            // The table may shrink for the detail lines: the row stays in view.
            self.adsb.scroll_to = self.adsb.selected.is_some();
        }
    }

    /// The table; returns the row clicked. Columns narrow with the window.
    fn adsb_table(&mut self, ui: &mut Ui, width: f32) -> Option<u32> {
        const H: f32 = 20.0;
        let gap = ui.spacing().item_spacing.x;
        let (nat, min): (f32, f32) = (COLS.iter().sum(), COLS_MIN.iter().sum());
        let t = ((width - 14.0 - 5.0 * gap - min) / (nat - min)).clamp(0.0, 1.0);
        let mut widths = COLS;
        for (w, m) in widths.iter_mut().zip(COLS_MIN) {
            *w = (m + (*w - m) * t).floor();
        }
        let cell = |ui: &mut Ui, w: f32, t: RichText| {
            ui.allocate_ui_with_layout(egui::vec2(w, H), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_size(egui::vec2(w, H));
                ui.set_max_width(w);
                ui.add(egui::Label::new(t).truncate().sense(Sense::click()))
            })
            .inner
        };
        ui.horizontal(|ui| {
            for (w, name) in widths.iter().zip(["Flight", "Altitude", "Speed", "Track", "Distance", "Heard"]) {
                cell(ui, *w, RichText::new(name).size(12.0).color(theme::AXIS_TEXT));
            }
        });
        let rx = self.receiver_pos();
        let mut picked = None;
        let scroll = std::mem::take(&mut self.adsb.scroll_to);
        for p in &self.adsb.snap.planes {
            let rect = ui.available_rect_before_wrap();
            let bg = egui::Rect::from_min_size(rect.min, egui::vec2(width - 6.0, H));
            let resp = ui.interact(bg, ui.make_persistent_id(("adsb_row", p.address)), Sense::click());
            let sel = self.adsb.selected == Some(p.address);
            if sel {
                ui.painter().rect_filled(bg, 2.0, theme::ACCENT_DIM);
                if scroll {
                    ui.scroll_to_rect(bg, Some(Align::Center));
                }
            } else if resp.hovered() {
                ui.painter().rect_filled(bg, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
            }
            let c = row_cells(p, rx);
            let (_, named) = name_text(p);
            let r = ui.horizontal(|ui| {
                let name = RichText::new(&c[0]).size(13.0);
                let mut r = cell(ui, widths[0], if named { name.strong() } else { name.color(theme::AXIS_TEXT) });
                if p.modeac.is_some() {
                    r = r.on_hover_text(modeac_tip(p));
                    if r.hovered() {
                        self.adsb.tip_log = Some(format!("{}: «{}»", c[0], modeac_tip(p)));
                    }
                }
                // The fonts have no ↑ / ↓: the arrow is drawn.
                let (alt, dir) = match c[1].strip_suffix(" ↑").map(|t| (t, -1.0)).or_else(|| c[1].strip_suffix(" ↓").map(|t| (t, 1.0))) {
                    Some((t, d)) => (t, d),
                    None => (c[1].as_str(), 0.0),
                };
                let ra = cell(ui, widths[1], RichText::new(alt).size(13.0));
                if dir != 0.0 && ra.rect.right() + 12.0 <= ra.rect.left() + widths[1] {
                    let x = ra.rect.right() + 8.0;
                    let y = ra.rect.center().y;
                    let col = ui.visuals().text_color();
                    let (tip, tail) = (egui::pos2(x, y + 5.0 * dir), egui::pos2(x, y - 5.0 * dir));
                    let painter = ui.painter();
                    painter.line_segment([tail, tip], egui::Stroke::new(1.5, col));
                    painter.line_segment([tip, egui::pos2(x - 3.5, tip.y - 3.5 * dir)], egui::Stroke::new(1.5, col));
                    painter.line_segment([tip, egui::pos2(x + 3.5, tip.y - 3.5 * dir)], egui::Stroke::new(1.5, col));
                }
                let ra = ra.on_hover_text(altitude_tip(p));
                if ra.hovered() {
                    self.adsb.tip_log = Some(format!("{}: «{}»", c[1], altitude_tip(p)));
                }
                r |= ra;
                let rs = cell(ui, widths[2], RichText::new(&c[2]).size(13.0)).on_hover_text(speed_tip(p));
                if rs.hovered() {
                    self.adsb.tip_log = Some(format!("{}: «{}»", c[2], speed_tip(p)));
                }
                r |= rs;
                r |= cell(ui, widths[3], RichText::new(&c[3]).size(13.0));
                r |= cell(ui, widths[4], RichText::new(&c[4]).size(13.0));
                r |= cell(ui, widths[5], RichText::new(&c[5]).size(13.0).color(theme::AXIS_TEXT));
                r
            });
            if resp.clicked() || r.inner.clicked() {
                picked = Some(p.address);
            }
        }
        picked
    }

    /// The map (painter only): receiver at the centre with the rings, or
    /// without its position the aircraft's mean position (no distances);
    /// each aircraft an arrow along its track (a dot without one), its
    /// trail and its name; the scale and "Posizione…" under it. The wheel
    /// changes the scale, a double click returns to the automatic one.
    /// Returns the aircraft clicked.
    fn adsb_map(&mut self, ui: &mut Ui, side: f32) -> Option<u32> {
        let planes = std::mem::take(&mut self.adsb.snap.planes);
        // Mode A/C rows have no position: never on the map.
        let on_map: Vec<&Plane> = planes.iter().filter(|q| q.modeac.is_none()).collect();
        let objs: Vec<MapObj<'_>> = on_map.iter().map(|q| MapObj { id: q.address as u64, name: name_text(q).0, pos: q.position, trail: &q.trail, track_deg: q.track_deg, line_deg: None }).collect();
        let rx = self.receiver_pos();
        let tip = |i: usize| {
            let q = on_map[i];
            let mut t = format!("{}\n{} · {}\ntrack {}", name_text(q).0, altitude_text(q).replace(" ↑", "").replace(" ↓", ""), speed_text(q), track_text(q));
            if rx.is_some() {
                t.push_str(&format!("\n{} from the receiver", distance_text(q, rx)));
            }
            t.push_str(&format!("\nheard {}", heard_text(q.age_s)));
            t
        };
        let style = MapStyle { fit_all: false, rx_label: false, beacons: false, map_needs_rx: true, empty: "no aircraft with position", centred_on: ", centred on the aircraft (receiver position not set)" };
        let picked = self.track_map(ui, side, &objs, self.adsb.selected.map(|a| a as u64), &style, &tip);
        drop(objs);
        drop(on_map);
        self.adsb.snap.planes = planes;
        picked.map(|a| a as u32)
    }

    /// "Esporta": the current table as CSV (`;`, decimal comma, UTF-8 with
    /// BOM), in the same folder as the other exports.
    pub(super) fn adsb_export(&mut self) {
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
        let (y, mo, d, h, mi, s) = crate::recorder::local_time();
        let base = format!("aircraft_{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}");
        let mut path = dir.join(format!("{base}.csv"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.csv"));
            k += 1;
        }
        let now_s = h as f64 * 3600.0 + mi as f64 * 60.0 + s as f64;
        let csv = export_csv(&self.adsb.snap.planes, now_s);
        let r = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, csv));
        self.digi.note = Some(match r {
            Ok(()) => (format!("CSV saved in {}", path.display()), true),
            Err(e) => (format!("CSV not saved: {e}"), false),
        });
    }

    /// Test runs: the ADS-B state, the table as displayed, the counters.
    pub(super) fn adsb_test_report(&self) -> String {
        let st = self.adsb_state();
        let s = &self.adsb.snap;
        let mut out = match st {
            AdsbState::Active => format!(
                "ADS-B: active ({}, 1090 MHz at {:+.1} kHz from the centre)",
                fmt::sample_rate(s.rate),
                s.offset_hz / 1e3
            ),
            AdsbState::NotTuned => "ADS-B: not active (not tuned to 1090 MHz)".into(),
            _ => format!("ADS-B: not active ({})", st.reason().map_or("", |r| r.0)),
        };
        if st != AdsbState::Active {
            return out;
        }
        out.push_str(&format!("; {}", count_text(&s.planes)));
        let rx = self.receiver_pos();
        for p in &s.planes {
            let c = row_cells(p, rx);
            if p.modeac.is_some() {
                out.push_str(&format!(
                    "\nADS-B row: {} | {} | {} | {} | {} | {}   (Mode A/C row {}; {}; {} replies; hover «{}»)",
                    c[0],
                    c[1],
                    c[2],
                    c[3],
                    c[4],
                    c[5],
                    p.address & !crate::engine::adsb::MODE_AC_ID,
                    altitude_tip(p),
                    p.frames,
                    modeac_tip(p)
                ));
                continue;
            }
            let pos = p.position.map_or("no position".to_string(), |(a, o)| format!("{} {}", fmt::num(a, 5), fmt::num(o, 5)));
            let more = detail_lines(p).into_iter().skip(1).collect::<Vec<_>>().join(" / ");
            out.push_str(&format!(
                "\nADS-B row: {} | {} | {} | {} | {} | {}   (address {:06X}; {pos}; {}; {}; track {}; squawk {}; {} frames; trail {} points{}{})",
                c[0],
                c[1],
                c[2],
                c[3],
                c[4],
                c[5],
                p.address,
                speed_tip(p),
                altitude_tip(p),
                p.track_deg.map_or("—".into(), |t| format!("{}°", fmt::num(t as f64, 1))),
                p.squawk.map_or("—".into(), |q| format!("{q:04o}")),
                p.frames,
                p.trail.len(),
                if more.is_empty() { "" } else { "; " },
                more
            ));
        }
        let (dropped, sent) = self.engine.as_ref().map_or((0, 0), |e| {
            use std::sync::atomic::Ordering;
            (e.shared.adsb.dropped.load(Ordering::Relaxed), e.shared.adsb.sent.load(Ordering::Relaxed))
        });
        out.push_str(&format!(
            "\nADS-B counters: valid frames {}, lost blocks {dropped} (of {} passed to the decoder), time spent in the decoder (wall clock, includes the system's waits) {} s for {} s of signal = {} %",
            s.frames_valid,
            sent + dropped,
            fmt::num(s.busy_s, 2),
            fmt::num(s.stream_s, 1),
            fmt::num(100.0 * s.busy_s / s.stream_s.max(1e-9), 1)
        ));
        let sel = self.adsb.selected.and_then(|a| s.planes.iter().find(|p| p.address == a));
        match sel {
            Some(p) => {
                for (i, l) in detail_lines(p).iter().enumerate() {
                    if i == 0 {
                        out.push_str(&format!("\nADS-B chosen: {l}"));
                    } else {
                        out.push_str(&format!("\nADS-B chosen, line {}: {l}", i + 1));
                    }
                }
            }
            None => out.push_str("\nADS-B chosen: none"),
        }
        if let Some(t) = &self.adsb.tip_log {
            out.push_str(&format!("\nADS-B last hover text on the table: {t}"));
        }
        if !self.adsb.clear_log.is_empty() {
            out.push_str(&format!("\nADS-B clear: {}", self.adsb.clear_log.join("; ")));
        }
        out.push_str("\naudio: muted (ADS-B)");
        out
    }
}

/// The CSV of the table; `now_s`: local clock now, seconds of the day (the
/// "time" column is when each aircraft was last heard).
pub fn export_csv(planes: &[Plane], now_s: f64) -> String {
    let mut out = String::from("\u{feff}time;address;flight;latitude;longitude;altitude_ft;speed_kmh;track_degrees;vertical_rate_ft_min;squawk;kind;gnss_altitude_ft;selected_altitude_ft;pressure_setting_hpa;selected_heading_degrees;indicated_airspeed_kmh;mach;true_airspeed_kmh;magnetic_heading_degrees;roll_degrees;emergency;ident\r\n");
    for p in planes {
        let t = (now_s - p.age_s.floor()).rem_euclid(86_400.0) as u32;
        let opt = |v: Option<String>| v.unwrap_or_default();
        let x = &p.extra;
        let kmh = |v: Option<f32>| v.map(|kt| ((kt as f64 * KT_KMH).round() as i64).to_string());
        let ident = match p.modeac {
            Some(a) => Some(a.ident),
            None => x.ident,
        };
        out.push_str(&format!(
            "{:02}:{:02}:{:02};{};{};{};{};{};{};{};{};{};{};{};{};{};{};{};{};{};{};{};{};{}\r\n",
            t / 3600,
            t / 60 % 60,
            t % 60,
            if p.modeac.is_some() { String::new() } else { format!("{:06X}", p.address) },
            super::digipanel::csv_field(if p.modeac.is_some() { "" } else { p.callsign.as_deref().unwrap_or("") }),
            opt(p.position.map(|q| fmt::num_csv(q.0, 6))),
            opt(p.position.map(|q| fmt::num_csv(q.1, 6))),
            opt(p.altitude_ft.map(|v| v.to_string())),
            opt(p.ground_speed_kt.map(|v| ((v as f64 * KT_KMH).round() as i64).to_string())),
            opt(p.track_deg.map(|v| fmt::num_csv(v as f64, 1))),
            opt(p.vertical_rate_fpm.map(|v| v.to_string())),
            opt(p.squawk.map(|q| format!("{q:04o}"))),
            if p.modeac.is_some() { "mode-ac" } else { "mode-s" },
            opt(x.gnss_alt_ft.map(|v| v.to_string())),
            opt(x.sel_alt_ft.map(|v| v.to_string())),
            opt(x.baro_hpa.map(|v| fmt::num_csv(v as f64, 1))),
            opt(x.sel_hdg_deg.map(|v| fmt::num_csv(v as f64, 1))),
            opt(kmh(x.ias_kt)),
            opt(x.mach.map(|v| fmt::num_csv(v as f64, 3))),
            opt(kmh(x.tas_kt)),
            opt(x.mag_hdg_deg.map(|v| fmt::num_csv(v as f64, 1))),
            opt(x.roll_deg.map(|v| fmt::num_csv(v as f64, 1))),
            emergency_state(p).filter(|&e| e != 0).map(emergency_words).unwrap_or(""),
            opt(ident.map(|v| if v { "yes".to_string() } else { "no".to_string() })),
        ));
    }
    out
}

/// The emitter category in words (DO-260B), None when not given.
pub fn category_text(c: Category) -> Option<&'static str> {
    Some(match (c.set, c.code) {
        ('A', 1) => "light aircraft",
        ('A', 2) => "small aircraft",
        ('A', 3) => "large aircraft",
        ('A', 4) => "large aircraft, strong wake",
        ('A', 5) => "heavy aircraft",
        ('A', 6) => "high performance",
        ('A', 7) => "helicopter",
        ('B', 1) => "glider",
        ('B', 2) => "lighter than air",
        ('B', 3) => "parachutist",
        ('B', 4) => "ultralight",
        ('B', 6) => "drone",
        ('B', 7) => "space vehicle",
        ('C', 1) => "surface emergency vehicle",
        ('C', 2) => "surface service vehicle",
        ('C', 3) | ('C', 4) | ('C', 5) => "obstacle",
        _ => return None,
    })
}

/// The text with the spaces inside numbers ("36 000") and before their
/// unit made non-breaking, for wrapped lines.
pub fn unbroken_numbers(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    (0..c.len())
        .map(|i| {
            let digit_before = i > 0 && c[i - 1].is_ascii_digit();
            if c[i] == ' ' && digit_before && c.get(i + 1).is_some_and(|a| a.is_ascii_alphanumeric()) {
                '\u{a0}'
            } else {
                c[i]
            }
        })
        .collect()
}

/// The emergency state to show (type 28 when not none, else from the
/// code), as the type-28 number.
fn emergency_state(p: &Plane) -> Option<u8> {
    let by_code = p.squawk.and_then(etere_dsp::adsb::code_emergency);
    match (p.extra.emergency, by_code) {
        (Some(e), _) if e != 0 => Some(e),
        (_, Some(c)) => Some(c),
        (e, None) => e,
    }
}

/// The detail lines of the selected row, under the table (each present
/// only when it has something; the first always).
pub fn detail_lines(p: &Plane) -> Vec<String> {
    if let Some(ac) = p.modeac {
        let mut parts = vec!["Row chosen: Mode A/C reply".to_string(), format!("transponder code {}", p.squawk.map_or("—".into(), code_with_words))];
        parts.push(match p.altitude_ft {
            Some(a) => format!("altitude {} ft", thousands(a as i64)),
            None => "no altitude reported".into(),
        });
        if ac.ident {
            parts.push("ident pressed".into());
        }
        parts.push("no name, no position".into());
        return vec![parts.join(" · ")];
    }
    let x = &p.extra;
    let (name, _) = name_text(p);
    let mut parts = vec![format!("Row chosen: {name}"), format!("address {:06X}", p.address)];
    if let Some(q) = p.squawk {
        parts.push(format!("transponder {}", code_with_words(q)));
    }
    if let Some(c) = climb_words(p) {
        parts.push(c);
    }
    if let Some(c) = p.category.and_then(category_text) {
        parts.push(c.to_string());
    }
    if let Some(e) = x.emergency.filter(|&e| e != 0) {
        if p.squawk.and_then(etere_dsp::adsb::code_emergency) != Some(e) {
            parts.push(format!("emergency: {}", emergency_words(e)));
        }
    }
    if x.alert == Some(true) {
        parts.push("alert".into());
    }
    if x.ident == Some(true) {
        parts.push("ident pressed".into());
    }
    if x.ground == Some(true) {
        parts.push("on the ground".into());
    }
    if x.name_from_replies {
        parts.push("name from radar replies".into());
    }
    let mut lines = vec![parts.join(" · ")];
    let mut two = Vec::new();
    if let Some(g) = x.gnss_alt_ft {
        two.push(format!("GPS altitude {} ft", thousands(g as i64)));
    }
    let set: Vec<String> = [x.sel_alt_ft.map(|a| format!("{} ft", thousands(a as i64))), x.sel_hdg_deg.map(|h| format!("heading {}°", (h.round() as i64).rem_euclid(360)))].into_iter().flatten().collect();
    if !set.is_empty() {
        let who = if x.sel_alt_fms && x.sel_alt_ft.is_some() { "flight computer" } else { "autopilot" };
        two.push(format!("{who} set to {}", set.join(", ")));
    }
    if let Some(b) = x.baro_hpa {
        two.push(format!("pressure setting {b:.1} hPa"));
    }
    if let Some(m) = x.modes {
        let on: Vec<&str> = [(m.autopilot, "autopilot on"), (m.vnav, "VNAV"), (m.alt_hold, "altitude hold"), (m.approach, "approach"), (m.lnav, "LNAV")].iter().filter(|v| v.0).map(|v| v.1).collect();
        two.push(if on.is_empty() { "autopilot off".to_string() } else { on.join(", ") });
    }
    match (x.tcas, x.acas) {
        (Some(true), _) | (_, Some(true)) => two.push("collision avoidance on".into()),
        (Some(false), _) | (_, Some(false)) => two.push("collision avoidance off".into()),
        _ => {}
    }
    if let Some(m) = x.nacp.and_then(nacp_metres) {
        two.push(format!("position accuracy better than {} m", thousands(m as i64)));
    }
    if let Some(v) = x.version {
        two.push(format!("ADS-B version {v}"));
    }
    if !two.is_empty() {
        lines.push(two.join(" · "));
    }
    let kmh = |kt: f32| format!("{} km/h", thousands((kt as f64 * KT_KMH).round() as i64));
    let mut three = Vec::new();
    if let Some(v) = x.ias_kt {
        three.push(format!("indicated airspeed {}", kmh(v)));
    }
    if let Some(m) = x.mach {
        three.push(format!("Mach {m:.2}"));
    }
    if let Some(v) = x.tas_kt {
        three.push(format!("true airspeed {}", kmh(v)));
    }
    if let Some(h) = x.mag_hdg_deg {
        three.push(format!("magnetic heading {}°", (h.round() as i64).rem_euclid(360)));
    }
    if let Some(r) = x.roll_deg.filter(|r| r.abs() >= 0.5) {
        three.push(format!("roll {}° {}", r.abs().round() as i64, if r < 0.0 { "left" } else { "right" }));
    }
    if let Some(t) = x.turn_deg_s.filter(|t| t.abs() >= 0.1) {
        three.push(format!("turning {}°/s {}", fmt::num(t.abs() as f64, 1), if t < 0.0 { "left" } else { "right" }));
    }
    if !three.is_empty() {
        lines.push(format!("From radar replies: {}", three.join(" · ")));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane() -> Plane {
        Plane { address: 0x4D2A01, callsign: Some("TEST101".into()), altitude_ft: Some(36000), vertical_rate_fpm: Some(0), ground_speed_kt: Some(433.0), track_deg: Some(49.7), squawk: Some(0o1000), ..Default::default() }
    }

    #[test]
    fn numbers_stay_whole() {
        assert_eq!(unbroken_numbers("altitude 2 300 ft · code 7000 (visual flight) · Mach 0.78 · 31 km NE"), "altitude 2\u{a0}300\u{a0}ft · code 7000 (visual flight) · Mach 0.78 · 31\u{a0}km NE");
    }

    #[test]
    fn units_and_texts() {
        let mut p = plane();
        assert_eq!(thousands(36000), "36 000");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1_234_567), "1 234 567");
        assert_eq!(thousands(-1500), "-1 500");
        assert_eq!(altitude_text(&p), "36 000 ft");
        assert_eq!(altitude_tip(&p), "10 973 m · level altitude");
        assert_eq!(speed_text(&p), "802 km/h");
        assert_eq!(speed_tip(&p), "433 kt");
        assert_eq!(track_text(&p), "50° NE");
        // Arrows beyond ±250 ft/min only.
        p.vertical_rate_fpm = Some(250);
        assert_eq!(altitude_text(&p), "36 000 ft");
        p.vertical_rate_fpm = Some(256);
        assert_eq!(altitude_text(&p), "36 000 ft ↑");
        p.vertical_rate_fpm = Some(1050);
        assert_eq!(altitude_tip(&p), "10 973 m · climbing 320 m/min");
        p.vertical_rate_fpm = Some(-250);
        assert_eq!(altitude_text(&p), "36 000 ft");
        p.vertical_rate_fpm = Some(-320);
        assert_eq!(altitude_text(&p), "36 000 ft ↓");
        assert_eq!(altitude_tip(&p), "10 973 m · descending 98 m/min");
        p.vertical_rate_fpm = None;
        assert_eq!(altitude_tip(&p), "10 973 m");
        // Missing values.
        let q = Plane { address: 0x4D2A09, ..Default::default() };
        assert_eq!(row_cells(&q, Some((45.0, 9.0))), ["4D2A09", "—", "—", "—", "—", "now"].map(String::from));
        assert_eq!(name_text(&q), ("4D2A09".into(), false));
        // "Heard".
        assert_eq!(heard_text(0.0), "now");
        assert_eq!(heard_text(1.99), "now");
        assert_eq!(heard_text(2.0), "2 s");
        assert_eq!(heard_text(3.7), "3 s");
        // Distance: made-up positions, receiver to a point 0.5 degrees east.
        p.position = Some((45.0, 9.5));
        assert_eq!(distance_text(&p, Some((45.0, 9.0))), "39 km E");
        assert_eq!(distance_text(&p, None), "—");
        p.track_deg = Some(359.6);
        assert_eq!(track_text(&p), "0° N");
        // Counts.
        assert_eq!(count_text(&[]), "no aircraft");
        assert_eq!(count_text(&[p.clone()]), "1 aircraft · 1 with position");
        assert_eq!(count_text(&[p.clone(), q.clone(), q]), "3 aircraft · 1 with position");
        assert_eq!(count_text(&[plane()]), "1 aircraft");
        assert_eq!(detail_lines(&plane()), vec!["Row chosen: TEST101 · address 4D2A01 · transponder 1000 · level altitude"]);
        let p = Plane { category: Some(Category { set: 'A', code: 3 }), ..plane() };
        assert_eq!(detail_lines(&p), vec!["Row chosen: TEST101 · address 4D2A01 · transponder 1000 · level altitude · large aircraft"]);
    }

    fn ac_row(code: u16, alt: Option<i32>, ident: bool) -> Plane {
        Plane {
            address: crate::engine::adsb::MODE_AC_ID | 3,
            squawk: Some(code),
            altitude_ft: alt,
            age_s: 2.0,
            modeac: Some(crate::engine::adsb::ModeAc { ident, alt_empty: alt.is_none(), replies: 12 }),
            ..Default::default()
        }
    }

    #[test]
    fn modeac_and_extra_texts() {
        use etere_dsp::adsb::frame::Modes;
        use etere_dsp::adsb::Extra;
        let ac = ac_row(0o7000, Some(2300), true);
        assert_eq!(row_cells(&ac, Some((45.0, 9.0))), ["A/C 7000", "2 300 ft", "—", "—", "—", "2 s"].map(String::from));
        assert_eq!(name_text(&ac), ("A/C 7000".into(), false));
        assert_eq!(modeac_tip(&ac), "Mode A/C reply: transponder code 7000 · no name, no position");
        assert_eq!(detail_lines(&ac), vec!["Row chosen: Mode A/C reply · transponder code 7000 (visual flight) · altitude 2 300 ft · ident pressed · no name, no position"]);
        let empty = ac_row(0o7700, None, false);
        assert_eq!(altitude_text(&empty), "—");
        assert_eq!(detail_lines(&empty), vec!["Row chosen: Mode A/C reply · transponder code 7700 (emergency) · no altitude reported · no name, no position"]);
        // Count: the Mode A/C rows are in the total.
        let with_pos = Plane { position: Some((45.0, 9.5)), ..plane() };
        let rows = [with_pos.clone(), with_pos, plane(), ac.clone(), empty.clone(), ac_row(0o7000, Some(6500), false)];
        assert_eq!(count_text(&rows), "6 aircraft · 2 with position · 3 Mode A/C only");
        assert_eq!(count_text(&rows[..3]), "3 aircraft · 2 with position");
        // Special codes.
        for (q, w) in [(0o7700, "emergency"), (0o7600, "radio failure"), (0o7500, "unlawful interference"), (0o7000, "visual flight"), (0o2000, "no code assigned")] {
            assert_eq!(code_words(q), Some(w));
        }
        assert_eq!(code_words(0o1000), None);
        // The three lines of a Mode S row.
        let extra = Extra {
            gnss_alt_ft: Some(36450),
            sel_alt_ft: Some(36000),
            sel_hdg_deg: Some(52.03),
            baro_hpa: Some(1013.6),
            modes: Some(Modes { autopilot: true, vnav: true, lnav: true, ..Default::default() }),
            tcas: Some(true),
            nacp: Some(10),
            version: Some(2),
            emergency: Some(2),
            alert: Some(true),
            ident: Some(true),
            ias_kt: Some(258.0),
            mach: Some(0.78),
            tas_kt: Some(440.0),
            mag_hdg_deg: Some(47.1),
            roll_deg: Some(-1.4),
            turn_deg_s: Some(0.5),
            ..Default::default()
        };
        let p = Plane { squawk: Some(0o7700), extra, ..plane() };
        assert_eq!(
            detail_lines(&p),
            vec![
                "Row chosen: TEST101 · address 4D2A01 · transponder 7700 (emergency) · level altitude · emergency: medical · alert · ident pressed",
                "GPS altitude 36 450 ft · autopilot set to 36 000 ft, heading 52° · pressure setting 1013.6 hPa · autopilot on, VNAV, LNAV · collision avoidance on · position accuracy better than 10 m · ADS-B version 2",
                "From radar replies: indicated airspeed 478 km/h · Mach 0.78 · true airspeed 815 km/h · magnetic heading 47° · roll 1° left · turning 0.5°/s right",
            ]
        );
        // The state said by the code is not repeated; the name's source; small roll and turn omitted.
        let p = Plane {
            squawk: Some(0o7700),
            extra: Extra { emergency: Some(1), name_from_replies: true, roll_deg: Some(0.4), turn_deg_s: Some(-0.05), mach: Some(0.5), ..Default::default() },
            ..plane()
        };
        let l = detail_lines(&p);
        assert_eq!(l[0], "Row chosen: TEST101 · address 4D2A01 · transponder 7700 (emergency) · level altitude · name from radar replies");
        assert_eq!(l[1], "From radar replies: Mach 0.50");
        // GNSS altitude only: shown in the column with its hover.
        let g = Plane { altitude_ft: None, extra: Extra { gnss_alt_ft: Some(10000), ..Default::default() }, ..plane() };
        assert_eq!(altitude_text(&g), "10 000 ft");
        assert_eq!(altitude_tip(&g), "GPS altitude (no barometric altitude)");
    }

    #[test]
    fn export_columns() {
        use etere_dsp::adsb::Extra;
        let p = Plane { extra: Extra { gnss_alt_ft: Some(36450), sel_alt_ft: Some(36000), baro_hpa: Some(1013.6), sel_hdg_deg: Some(52.0), ias_kt: Some(258.0), mach: Some(0.78), tas_kt: Some(440.0), mag_hdg_deg: Some(47.1), roll_deg: Some(-1.4), ident: Some(false), ..Default::default() }, ..plane() };
        let csv = export_csv(&[p, ac_row(0o7700, None, true)], 3600.0);
        let lines: Vec<&str> = csv.trim_end().split("\r\n").collect();
        assert_eq!(lines[0], "\u{feff}time;address;flight;latitude;longitude;altitude_ft;speed_kmh;track_degrees;vertical_rate_ft_min;squawk;kind;gnss_altitude_ft;selected_altitude_ft;pressure_setting_hpa;selected_heading_degrees;indicated_airspeed_kmh;mach;true_airspeed_kmh;magnetic_heading_degrees;roll_degrees;emergency;ident");
        assert_eq!(lines[1], "01:00:00;4D2A01;TEST101;;;36000;802;49,7;0;1000;mode-s;36450;36000;1013,6;52,0;478;0,780;815;47,1;-1,4;;no");
        assert_eq!(lines[2], "00:59:58;;;;;;;;;7700;mode-ac;;;;;;;;;;general emergency;yes");
    }
}
