//! GSM cell information in the "Digital" panel: shown instead of the
//! decoded items while the engine reads a GSM carrier (see `engine::gsm`).
//! The header keeps its place and size; the body, opened only by the user's
//! button, is a table Information | Value | Heard.
//!
//! Only the cell's own broadcast is shown. The area code, the routing area
//! code, the cell identity and the text of the public messages (it may
//! name places) appear in this table and in the user's own export only:
//! never in the log, in tooltips of other panels, in the status bar or in
//! test output.

use eframe::egui::{self, text::LayoutJob, Align, Color32, FontId, Layout, RichText, TextFormat, Ui};

use super::adsbpanel::thousands;
use super::digipanel::Head;
use super::{theme, EtereApp};
use crate::engine::gsm::{CellState, GsmSnapshot, GsmState};
use crate::engine::RunState;
use etere_dsp::gsm;
use etere_dsp::gsm::cb::{self, CbChannel, TextKind};

/// "Heard" says "now" under this many seconds.
pub const NOW_S: f64 = 2.0;
/// Duration of a 51-frame multiframe (s).
const MULTIFRAME_S: f64 = 51.0 * 120e-3 / 26.0;
/// Width of the "Information" and "Heard" columns.
const INFO_W: f32 = 165.0;
const HEARD_W: f32 = 48.0;
/// Label of the row of radio rules (English; also used by the tests).
pub const RULES_ROW: &str = "Radio rules";
/// Label of the activity row (the duration follows).
const ACTIVITY: &str = "Activity, last";
/// The footnote under the table.
pub const FOOTNOTE: &str = "Only the cell's own broadcast information is read. Calls, messages and data of phones are never read.";

/// The window's side of the cell view.
#[derive(Default)]
pub struct GsmUi {
    /// The latest snapshot copied from the engine.
    snap: GsmSnapshot,
    /// The engine the snapshot belongs to.
    engine_id: usize,
    /// Test runs: "Clear" outcomes.
    clear_log: Vec<String>,
}

/// One row of the table.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub label: String,
    pub value: String,
    /// Seconds since the value was heard.
    pub age_s: f64,
    /// Area, routing area, cell identity or a message's text inside (kept
    /// out of test output).
    pub positional: bool,
    /// A dim small line under the value (public messages).
    pub note: Option<String>,
}

/// "now" under [`NOW_S`], then "5 s", "2 min", "1 h".
pub fn age_text(age_s: f64) -> String {
    let a = age_s.max(0.0);
    if a < NOW_S {
        "now".into()
    } else if a < 60.0 {
        format!("{} s", a.floor() as u64)
    } else if a < 3600.0 {
        format!("{} min", (a / 60.0).floor() as u64)
    } else {
        format!("{} h", (a / 3600.0).floor() as u64)
    }
}

/// Power in watts: "2 W", "3.2 W" (one decimal at most from 1 W up), "3 mW" below.
pub fn watts_text(dbm: i32) -> String {
    let w = 10f64.powf((dbm as f64 - 30.0) / 10.0);
    if w >= 0.995 {
        let r = (w * 10.0).round() / 10.0;
        if r.fract() == 0.0 {
            format!("{} W", r as u64)
        } else {
            format!("{r:.1} W")
        }
    } else {
        format!("{} mW", (w * 1000.0).round() as u64)
    }
}

/// Minutes as "40 min", "2 h", "1 h 30 min".
pub fn minutes_text(min: u32) -> String {
    match (min / 60, min % 60) {
        (0, m) => format!("{m} min"),
        (h, 0) => format!("{h} h"),
        (h, m) => format!("{h} h {m} min"),
    }
}

/// T3212 (units of 6 minutes): "phones report every 2 h" / "no periodic report".
pub fn t3212_text(t3212: u8) -> String {
    if t3212 == 0 {
        "no periodic report".into()
    } else {
        format!("phones report every {}", minutes_text(t3212 as u32 * 6))
    }
}

/// dBm with a true minus sign: "−104 dBm".
fn dbm_text(v: i32) -> String {
    if v < 0 {
        format!("\u{2212}{} dBm", -v)
    } else {
        format!("{v} dBm")
    }
}

/// "935.2 · 945.6 · 949.0".
fn carriers(list: &[u16]) -> String {
    list.iter().filter_map(|&n| gsm::freq_of(n)).map(|f| format!("{:.1}", f / 1e6)).collect::<Vec<_>>().join(" · ")
}

fn plural(n: u64, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The rows of the table, in order; a row appears once its first value has
/// been read, values not read yet are left out.
pub fn rows(s: &GsmSnapshot) -> Vec<Row> {
    let i = &s.info;
    let now = s.now;
    let age = |t: f64| (now - t).max(0.0);
    let newest = |ts: &[Option<f64>]| ts.iter().flatten().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let band_1800 = s.arfcn.is_some_and(gsm::is_1800);
    let mut out = Vec::new();
    let mut push = |label: &str, value: String, t: f64, positional: bool| out.push(Row { label: label.into(), value, age_s: age(t), positional, note: None });
    let si3 = i.si3.as_ref();
    let si4 = i.si4.as_ref();
    // Network: from the newer of SI 3 and SI 4.
    let lai = match (si3, si4) {
        (Some(a), Some(b)) if b.time > a.time => Some((b.value.lai, b.time)),
        (Some(a), _) => Some((a.value.lai, a.time)),
        (None, Some(b)) => Some((b.value.lai, b.time)),
        (None, None) => None,
    };
    if let Some((l, t)) = lai {
        let country = match gsm::country_name(l.mcc) {
            Some(c) => format!("{c} ({:03})", l.mcc),
            None => format!("country {:03}", l.mcc),
        };
        let mnc = if l.mnc_digits == 3 { format!("{:03}", l.mnc) } else { format!("{:02}", l.mnc) };
        let mut v = format!("{country} · operator {mnc}");
        if let Some(n) = gsm::operator_name(l.mcc, l.mnc) {
            v.push_str(&format!(" · {n}"));
        }
        push("Network", v, t, false);
        let mut parts = vec![thousands(l.lac as i64)];
        let mut ts = vec![Some(t)];
        if let Some(c) = si3 {
            parts.push(thousands(c.value.cell_id as i64));
            ts.push(Some(c.time));
        }
        if let Some(r) = i.si13.as_ref().and_then(|x| x.value.rac.map(|r| (r, x.time))) {
            parts.push(format!("routing area {}", r.0));
            ts.push(Some(r.1));
        }
        push("Area code · cell identity", parts.join(" · "), newest(&ts), true);
    }
    if let Some(c) = &i.si1 {
        let l = &c.value.cells.arfcns;
        push("Carriers of this cell", format!("{}: {} MHz", l.len(), carriers(l)), c.time, false);
    }
    if i.si2.is_some() || i.si2bis.is_some() || i.si2ter.is_some() {
        let nb = i.neighbours();
        let t = newest(&[i.si2.as_ref().map(|x| x.time), i.si2bis.as_ref().map(|x| x.time), i.si2ter.as_ref().map(|x| x.time)]);
        let v = if nb.is_empty() { "none".to_string() } else { format!("{}: {} MHz", plural(nb.len() as u64, "carrier", "carriers"), carriers(&nb)) };
        push("Neighbour cells (2G)", v, t, false);
    }
    match (&i.si2quater, si3.map(|c| (c.value.rest.si2quater, c.time))) {
        (Some(q), _) => push("Neighbours on 3G / 4G", "announced (lists not read)".into(), q.time, false),
        (None, Some((Some(Some(_)), t))) => push("Neighbours on 3G / 4G", "announced (lists not read)".into(), t, false),
        (None, Some((Some(None), t))) => push("Neighbours on 3G / 4G", "not announced".into(), t, false),
        _ => {}
    }
    if let Some(c) = si3 {
        let v = &c.value;
        let r = &v.rach;
        let mut p = vec![if r.barred { "barred" } else { "open" }.to_string()];
        p.push(if r.emergency_allowed { "emergency calls allowed" } else { "emergency calls only for special classes" }.into());
        let cl: Vec<String> = (0..16).filter(|&k| k != 10 && r.barred_classes >> k & 1 == 1).map(|k: u32| k.to_string()).collect();
        if !cl.is_empty() {
            p.push(format!("classes barred: {}", cl.join(", ")));
        }
        p.push(if r.reestablishment_allowed { "re-establishment allowed" } else { "re-establishment not allowed" }.into());
        p.push(t3212_text(v.control.t3212));
        if v.control.attach {
            p.push("attach required".into());
        }
        push("Access", p.join(" · "), c.time, false);
        let dbm = gsm::max_power_dbm(v.selection.max_power, band_1800);
        push(
            "Limits for phones",
            format!("maximum power {} ({dbm} dBm) · minimum level to use the cell {}", watts_text(dbm), dbm_text(gsm::rxlev_dbm(v.selection.rxlev_min))),
            c.time,
            false,
        );
    }
    // Services: GPRS from SI 3's rest octets or SI 13, the public message channel from SI 4.
    {
        let mut p = Vec::new();
        let mut ts = Vec::new();
        let gprs = match (si3.and_then(|c| c.value.rest.gprs.map(|g| (g.is_some(), c.time))), &i.si13) {
            (_, Some(x)) => Some((true, x.time)),
            (g, None) => g,
        };
        if let Some((g, t)) = gprs {
            p.push(format!("GPRS data: {}", if g { "yes" } else { "no" }));
            ts.push(Some(t));
        }
        if let Some(c) = si4 {
            p.push(match &c.value.cbch {
                Some(b) => format!("public message channel: yes (timeslot {}){}", b.timeslot, if b.hopping { ", hopping" } else { "" }),
                None => "public message channel: no".into(),
            });
            ts.push(Some(c.time));
        }
        if !p.is_empty() {
            push("Services", p.join(" · "), newest(&ts), false);
        }
    }
    if let Some(c) = si3 {
        let v = &c.value;
        let cc = &v.control;
        let shared = if cc.combined() { "timeslot 0 shared with dedicated channels" } else { "timeslot 0 not shared" };
        let agb = match cc.ag_blocks {
            0 => "no block reserved for assignments".to_string(),
            1 => "1 block reserved for assignments".to_string(),
            n => format!("{n} blocks reserved for assignments"),
        };
        let mf = cc.pa_mfrms as u32 + 2;
        push("Control channel", format!("{shared} · {agb} · paging cycle {mf} multiframes ({:.2} s)", mf as f64 * MULTIFRAME_S), c.time, false);
        let op = &v.options;
        let dtx = ["phones may use it", "phones shall use it", "phones shall not use it", "reserved"][op.dtx as usize & 3];
        let n = v.rach.retransmissions() as u64;
        let mut t = format!(
            "power control {} · DTX: {dtx} · link timeout {} blocks · hysteresis {} dB · up to {} over {} slots",
            if op.power_control { "yes" } else { "no" },
            4 * (op.radio_link_timeout as u32 + 1),
            2 * v.selection.hysteresis as u32,
            plural(n, "retransmission", "retransmissions"),
            v.rach.tx_slots()
        );
        if let Some(sp) = v.rest.selection {
            t.push_str(&format!(" · reselect offset {} dB", 2 * sp.reselect_offset as u32));
        }
        push(RULES_ROW, t, c.time, false);
    }
    if !i.kinds.is_empty() && s.heard_s > 0.0 {
        let label = if s.heard_s >= 59.5 { format!("{ACTIVITY} minute") } else { format!("{ACTIVITY} {} s", s.heard_s.round() as u64) };
        let v = format!("{} · {} (never to whom)", plural(s.calls, "call to phones", "calls to phones"), plural(s.assignments, "channel assigned", "channels assigned"));
        let t = if s.state == CellState::Locked { now } else { i.sync.as_ref().map_or(now, |x| x.time) };
        push(&label, v, t, false);
    }
    if let Some(sy) = &i.sync {
        let mut p = Vec::new();
        if let Some(n) = s.arfcn {
            p.push(format!("channel {n}"));
        }
        p.push(format!("colour code {}", sy.value.0));
        if let Some(x) = s.snr_db {
            p.push(format!("S/N {} dB", x.round() as i64));
        }
        if let Some(x) = s.ppm {
            p.push(format!("receiver error {x:+.1} ppm"));
        }
        let t = if s.state == CellState::Locked { now } else { sy.time };
        push("Signal", p.join(" · "), t, false);
    }
    if let Some(si4) = si4 {
        public_message_rows(s, si4.time, &mut out);
    }
    out
}

/// A duration: "40 s", "12 min", "2 h".
fn duration_text(s: f64) -> String {
    let s = s.max(0.0);
    if s < 60.0 {
        format!("{} s", s.floor() as u64)
    } else if s < 3600.0 {
        format!("{} min", (s / 60.0).floor() as u64)
    } else {
        format!("{} h", (s / 3600.0).floor() as u64)
    }
}

/// The row "Public messages" and one row per listed message, in the order
/// they were first listed.
fn public_message_rows(s: &GsmSnapshot, si4_time: f64, out: &mut Vec<Row>) {
    let store = &s.info.cb;
    let age = |t: f64| (s.now - t).max(0.0);
    let row = |label: String, value: String, t: f64, positional: bool, note: Option<String>| Row { label, value, age_s: age(t), positional, note };
    let (value, t) = match s.cb {
        CbChannel::NotAnnounced => ("channel not announced".to_string(), si4_time),
        CbChannel::Hopping => ("sent on a frequency-hopping channel: not read".into(), si4_time),
        CbChannel::OtherCarrier(n) => (format!("sent on {}: not read from this carrier", gsm::channel_text(n)), si4_time),
        CbChannel::Unexpected => ("channel described in an unexpected way: not read".into(), si4_time),
        CbChannel::Read { .. } => {
            let listed = store.listed();
            let mut v = match (listed.len(), store.first_valid) {
                (0, None) => "none read yet".to_string(),
                (0, Some(_)) => "none sent so far".into(),
                (n, _) => plural(n as u64, "message", "messages"),
            };
            if let Some(t0) = store.first_valid {
                v.push_str(&format!(" · channel read for {}", duration_text(s.now - t0)));
            }
            if s.cb_read > 0 && 2 * s.cb_valid < s.cb_read {
                v.push_str(&format!(" · blocks valid {} %", (100.0 * s.cb_valid as f64 / s.cb_read as f64).round() as u64));
            }
            let t = store.last_page().or(store.last_valid).unwrap_or(si4_time);
            (v, t)
        }
    };
    out.push(row("Public messages".into(), value, t, false, None));
    for m in store.listed() {
        let (value, positional) = match m.text.kind {
            TextKind::Text => (m.text.text.replace("\r\n", "\n").replace('\r', "\n"), true),
            TextKind::Data8 => ("(8-bit data: not shown)".into(), false),
            TextKind::Compressed => ("(compressed text: not read)".into(), false),
            TextKind::NotRead => ("(not a text: not read)".into(), false),
        };
        let mut note: Vec<String> = Vec::new();
        if let Some(w) = cb::id_words(m.id) {
            note.push(w.into());
        }
        if m.text.language != "unspecified" {
            note.push(m.text.language.clone());
        }
        note.push(plural(m.total as u64, "page", "pages"));
        note.push(format!("update {}", m.update));
        note.push(match m.heard() {
            1 => "heard once".into(),
            n => format!("heard {n} times"),
        });
        out.push(row(format!("Message {}", m.id), value, m.time, positional, Some(note.join(" · "))));
    }
}

/// The header parts: ("GSM", parts) and the right-aligned text.
pub fn head_parts(s: &GsmSnapshot) -> (Vec<String>, String) {
    let f = format!("{:.1} MHz", s.carrier_hz / 1e6);
    match s.state {
        CellState::Searching => (vec![f, "searching for a cell".into()], String::new()),
        CellState::NoCell => (vec![f, "no cell information on this carrier".into()], String::new()),
        CellState::LostSearching => (vec![f, "cell lost, searching".into()], String::new()),
        CellState::Locked => {
            let mut p = vec!["cell".to_string()];
            let lai = s.info.si3.as_ref().map(|c| c.value.lai).or(s.info.si4.as_ref().map(|c| c.value.lai));
            if let Some(l) = lai {
                if let Some(c) = gsm::country_name(l.mcc) {
                    p.push(c.to_string());
                }
                p.push(format!("network {}", l.network()));
            }
            p.push(f);
            let right = if s.read > 0 { format!("blocks valid {} %", (100.0 * s.valid as f64 / s.read as f64).round() as u64) } else { String::new() };
            (p, right)
        }
    }
}

/// The CSV of the rows: a comment line, the header, one line per row.
pub fn export_csv(rows: &[Row], carrier_hz: f64, arfcn: Option<u16>, when: &str) -> String {
    let mut out = format!(
        "\u{feff}# GSM cell information, carrier {:.1} MHz{}, exported {when}\r\ninformation;value;heard\r\n",
        carrier_hz / 1e6,
        arfcn.map(|n| format!(" (channel {n})")).unwrap_or_default()
    );
    for r in rows {
        let value = match &r.note {
            Some(n) => format!("{}\n{n}", r.value),
            None => r.value.clone(),
        };
        out.push_str(&format!("{};{};{}\r\n", super::digipanel::csv_field(&r.label), super::digipanel::csv_field(&value), age_text(r.age_s)));
    }
    out
}

impl EtereApp {
    /// Every frame: the snapshot when it changed.
    pub(super) fn poll_gsm(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.gsm;
        let id = std::sync::Arc::as_ptr(sh) as usize;
        let g = &mut self.gsm;
        if id != g.engine_id {
            g.engine_id = id;
            g.snap = GsmSnapshot::default();
        }
        let s = sh.lock();
        if s.seq != g.snap.seq {
            g.snap.clone_from(&s);
        }
    }

    /// The engine's GSM state (not tuned while stopped).
    pub(super) fn gsm_state(&self) -> GsmState {
        match &self.engine {
            Some(e) if e.shared.state() == RunState::Running => e.shared.gsm.state(),
            _ => GsmState::NotTuned,
        }
    }

    pub(super) fn gsm_active(&self) -> bool {
        self.gsm_state() == GsmState::Active
    }

    /// The header's left part while tuned on a GSM carrier, or None.
    pub(super) fn gsm_head(&self, ui: &Ui) -> Option<Head> {
        let st = self.gsm_state();
        if let Some((long, short)) = st.reason() {
            return Some(Head::Weak(long, short));
        }
        if st != GsmState::Active {
            return None;
        }
        let (parts, _) = head_parts(&self.gsm.snap);
        let fmt = TextFormat { font_id: FontId::proportional(14.0), color: ui.visuals().text_color(), ..Default::default() };
        let mut job = LayoutJob::default();
        job.append(&parts.join(" · "), 0.0, fmt.clone());
        // Narrow header: without the country name, and the shorter
        // "no cell information".
        let short_parts: Vec<&str> = parts
            .iter()
            .filter(|p| !self.gsm.snap.info.si3.as_ref().map(|c| c.value.lai.mcc).or(self.gsm.snap.info.si4.as_ref().map(|c| c.value.lai.mcc)).and_then(gsm::country_name).is_some_and(|c| c == p.as_str()))
            .map(|p| if p == "no cell information on this carrier" { "no cell information" } else { p.as_str() })
            .collect();
        let short = (short_parts.len() != parts.len() || short_parts.iter().zip(&parts).any(|(a, b)| a != b)).then(|| {
            let mut j = LayoutJob::default();
            j.append(&short_parts.join(" · "), 0.0, fmt);
            j
        });
        Some(Head::Badge { name: "GSM", fill: Color32::from_rgb(120, 70, 40), job, plain: parts, short })
    }

    /// The right-aligned text: "blocks valid 100 %" while open and locked;
    /// "GSM cell" on the closed panel once something has been read.
    pub(super) fn gsm_count_text(&self) -> String {
        let s = &self.gsm.snap;
        if self.settings.digital_panel_open {
            head_parts(s).1
        } else if s.has_info() {
            "GSM cell".into()
        } else {
            String::new()
        }
    }

    pub(super) fn gsm_has_rows(&self) -> bool {
        !rows(&self.gsm.snap).is_empty()
    }

    /// "Clear": the worker forgets what it read; the window's copy goes now.
    pub(super) fn gsm_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.gsm.clear();
        }
        let n = rows(&self.gsm.snap).len();
        self.gsm.clear_log.push(format!("{n} rows removed"));
        let s = &mut self.gsm.snap;
        s.info = Default::default();
        (s.calls, s.assignments, s.valid, s.read, s.heard_s) = (0, 0, 0, 0, 0.0);
        (s.cb_read, s.cb_valid, s.cb_other) = (0, 0, 0);
    }

    /// The body: the table and the footnote.
    pub(super) fn gsm_body(&mut self, ui: &mut Ui) {
        let rows = rows(&self.gsm.snap);
        if rows.is_empty() {
            return;
        }
        let width = ui.available_width();
        let gap = ui.spacing().item_spacing.x;
        let value_w = (width - INFO_W - HEARD_W - 2.0 * gap - 14.0).max(120.0);
        let foot_h = 20.0;
        // One row per line: each column a fixed width laid out from the
        // top, the row as tall as its tallest cell (long values wrap).
        let cell = |ui: &mut Ui, w: f32, text: RichText| {
            ui.allocate_ui_with_layout(egui::vec2(w, 0.0), Layout::top_down(Align::Min), |ui| {
                ui.set_min_width(w);
                ui.set_max_width(w);
                ui.add(egui::Label::new(text).wrap());
            });
        };
        egui::ScrollArea::vertical().id_salt("gsm_cell").max_height((ui.available_height() - foot_h).max(40.0)).auto_shrink([false, true]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.horizontal_top(|ui| {
                for (t, w) in [("Information", INFO_W), ("Value", value_w), ("Heard", HEARD_W)] {
                    cell(ui, w, RichText::new(t).size(12.0).color(theme::AXIS_TEXT));
                }
            });
            for r in &rows {
                ui.horizontal_top(|ui| {
                    cell(ui, INFO_W, RichText::new(&r.label).size(13.0).color(theme::AXIS_TEXT));
                    match &r.note {
                        None => cell(ui, value_w, RichText::new(&r.value).size(13.0)),
                        Some(n) => {
                            ui.allocate_ui_with_layout(egui::vec2(value_w, 0.0), Layout::top_down(Align::Min), |ui| {
                                ui.set_min_width(value_w);
                                ui.set_max_width(value_w);
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.add(egui::Label::new(RichText::new(&r.value).size(13.0)).wrap());
                                ui.add(egui::Label::new(RichText::new(n).size(11.5).color(theme::AXIS_TEXT).weak()).wrap());
                            });
                        }
                    }
                    cell(ui, HEARD_W, RichText::new(age_text(r.age_s)).size(13.0).color(theme::AXIS_TEXT));
                });
            }
        });
        ui.add_space(2.0);
        ui.add(egui::Label::new(RichText::new(FOOTNOTE).size(11.5).color(theme::AXIS_TEXT).weak()).wrap());
    }

    /// "Export": the rows as CSV (`;`, UTF-8 with BOM), in the same folder
    /// as the other exports. The user's own file: everything in full.
    pub(super) fn gsm_export(&mut self) {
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
        let base = format!("gsm_{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}");
        let mut path = dir.join(format!("{base}.csv"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.csv"));
            k += 1;
        }
        let s = &self.gsm.snap;
        let csv = export_csv(&rows(s), s.carrier_hz, s.arfcn, &format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}"));
        let r = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, csv));
        self.digi.note = Some(match r {
            Ok(()) => (format!("CSV saved in {}", path.display()), true),
            Err(e) => (format!("CSV not saved: {e}"), false),
        });
    }

    /// Test runs: the GSM state and the rows as displayed (positional rows
    /// left out: they are shown in the window only).
    pub(super) fn gsm_test_report(&self) -> String {
        let st = self.gsm_state();
        let s = &self.gsm.snap;
        let mut out = match st {
            GsmState::Active => format!("GSM: active, carrier {:.1} MHz", s.carrier_hz / 1e6),
            GsmState::NotTuned => "GSM: not active (not on a GSM carrier)".into(),
            _ => format!("GSM: not active ({})", st.reason().map_or("", |r| r.0)),
        };
        if st != GsmState::Active {
            return out;
        }
        let (parts, right) = head_parts(s);
        out.push_str(&format!("; header «GSM {}» «{right}»", parts.join(" · ")));
        for r in rows(s) {
            let v = if r.positional { "(shown in the window only)".to_string() } else { r.value.clone() };
            out.push_str(&format!("\nGSM row: {} | {} | {}", r.label, v, age_text(r.age_s)));
            if let Some(n) = &r.note {
                out.push_str(&format!(" | {n}"));
            }
        }
        if !self.gsm.clear_log.is_empty() {
            out.push_str(&format!("\nGSM clear: {}", self.gsm.clear_log.join("; ")));
        }
        out.push_str(&format!("\nGSM: blocks valid {}", s.blocks_valid));
        out.push_str("\naudio: muted (GSM)");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::gsm::freqlist::FreqList;
    use etere_dsp::gsm::msg::{Cbch, Lai, SelectionParams, Si1, Si13, Si2quater, Si2x, Si3, Si4};
    use etere_dsp::gsm::{CellInfo, Stamped};

    /// Invented cell (synthetic cell A's values): area 12345, cell 23456.
    fn snap() -> GsmSnapshot {
        let lai = Lai { mcc: 222, mnc: 10, mnc_digits: 2, lac: 12345 };
        let mut si3 = Si3 { cell_id: 23456, lai, ..Default::default() };
        si3.control.attach = true;
        si3.control.ag_blocks = 2;
        si3.control.pa_mfrms = 2;
        si3.control.t3212 = 20;
        si3.options.power_control = true;
        si3.options.dtx = 1;
        si3.options.radio_link_timeout = 5;
        si3.selection.hysteresis = 3;
        si3.selection.max_power = 5;
        si3.selection.rxlev_min = 6;
        si3.rach.max_retrans = 1;
        si3.rach.tx_integer = 10;
        si3.rach.reestablishment_allowed = true;
        si3.rach.emergency_allowed = true;
        si3.rest.gprs = Some(Some((5, 0)));
        si3.rest.si2quater = Some(Some(0));
        let cells = FreqList { arfcns: vec![1, 53, 70], ..Default::default() };
        let nb = FreqList { arfcns: vec![63, 65, 67], ..Default::default() };
        let info = CellInfo {
            sync: Some(Stamped { value: (55, 1000), time: 9.5 }),
            si1: Some(Stamped { value: Si1 { cells, ..Default::default() }, time: 4.0 }),
            si2: Some(Stamped { value: Si2x { neighbours: nb, ..Default::default() }, time: 5.0 }),
            si3: Some(Stamped { value: si3, time: 8.0 }),
            si4: Some(Stamped { value: Si4 { lai, cbch: Some(Cbch { timeslot: 1, hopping: true, ..Default::default() }), ..Default::default() }, time: 7.0 }),
            si13: Some(Stamped { value: Si13 { present: true, rac: Some(77), ..Default::default() }, time: 6.0 }),
            kinds: [(gsm::msg::Kind::Paging1, 3)].into_iter().collect(),
            ..Default::default()
        };
        GsmSnapshot {
            carrier_hz: 949.0e6,
            arfcn: Some(70),
            state: CellState::Locked,
            now: 10.0,
            info,
            calls: 410,
            assignments: 48,
            valid: 99,
            read: 100,
            heard_s: 60.0,
            snr_db: Some(19.2),
            ppm: Some(7.5),
            ..Default::default()
        }
    }

    fn row(s: &GsmSnapshot, label: &str) -> Option<Row> {
        rows(s).into_iter().find(|r| r.label.starts_with(label))
    }

    #[test]
    fn texts() {
        assert_eq!(age_text(0.0), "now");
        assert_eq!(age_text(1.99), "now");
        assert_eq!(age_text(5.4), "5 s");
        assert_eq!(age_text(59.9), "59 s");
        assert_eq!(age_text(150.0), "2 min");
        assert_eq!(age_text(3700.0), "1 h");
        assert_eq!(watts_text(33), "2 W");
        assert_eq!(watts_text(30), "1 W");
        assert_eq!(watts_text(35), "3.2 W");
        assert_eq!(watts_text(39), "7.9 W");
        assert_eq!(watts_text(29), "794 mW");
        assert_eq!(watts_text(5), "3 mW");
        assert_eq!(t3212_text(0), "no periodic report");
        assert_eq!(t3212_text(10), "phones report every 1 h");
        assert_eq!(t3212_text(20), "phones report every 2 h");
        assert_eq!(t3212_text(15), "phones report every 1 h 30 min");
        assert_eq!(t3212_text(5), "phones report every 30 min");
        assert_eq!(minutes_text(40), "40 min");
    }

    #[test]
    fn row_network() {
        let s = snap();
        let r = row(&s, "Network").unwrap();
        assert_eq!(r.value, "Italy (222) · operator 10 · Vodafone");
        assert_eq!(r.age_s, 2.0);
        let mut t = snap();
        t.info.si3.as_mut().unwrap().value.lai = Lai { mcc: 998, mnc: 123, mnc_digits: 3, lac: 7 };
        t.info.si4 = None;
        assert_eq!(row(&t, "Network").unwrap().value, "country 998 · operator 123");
    }

    #[test]
    fn row_area_and_cell() {
        let s = snap();
        let r = row(&s, "Area code · cell identity").unwrap();
        assert_eq!(r.value, "12 345 · 23 456 · routing area 77");
        assert!(r.positional);
        let mut t = snap();
        t.info.si13 = None;
        t.info.si3 = None;
        assert_eq!(row(&t, "Area code").unwrap().value, "12 345", "area from SI 4, cell not read yet");
    }

    #[test]
    fn row_carriers_and_neighbours() {
        let s = snap();
        assert_eq!(row(&s, "Carriers of this cell").unwrap().value, "3: 935.2 · 945.6 · 949.0 MHz");
        assert_eq!(row(&s, "Neighbour cells (2G)").unwrap().value, "3 carriers: 947.6 · 948.0 · 948.4 MHz");
        let mut t = snap();
        t.info.si1 = None;
        t.info.si2 = None;
        assert!(row(&t, "Carriers").is_none() && row(&t, "Neighbour cells").is_none());
    }

    #[test]
    fn row_3g4g() {
        let mut s = snap();
        assert_eq!(row(&s, "Neighbours on 3G").unwrap().value, "announced (lists not read)");
        s.info.si3.as_mut().unwrap().value.rest.si2quater = Some(None);
        assert_eq!(row(&s, "Neighbours on 3G").unwrap().value, "not announced");
        s.info.si2quater = Some(Stamped { value: Si2quater::default(), time: 9.0 });
        assert_eq!(row(&s, "Neighbours on 3G").unwrap().value, "announced (lists not read)");
        s.info.si2quater = None;
        s.info.si3.as_mut().unwrap().value.rest.si2quater = None;
        assert!(row(&s, "Neighbours on 3G").is_none());
    }

    #[test]
    fn row_access() {
        let mut s = snap();
        assert_eq!(row(&s, "Access").unwrap().value, "open · emergency calls allowed · re-establishment allowed · phones report every 2 h · attach required");
        let r = &mut s.info.si3.as_mut().unwrap().value;
        r.rach.barred = true;
        r.rach.emergency_allowed = false;
        r.rach.barred_classes = 1 << 3 | 1 << 7 | 1 << 10;
        r.rach.reestablishment_allowed = false;
        r.control.t3212 = 0;
        r.control.attach = false;
        assert_eq!(
            row(&s, "Access").unwrap().value,
            "barred · emergency calls only for special classes · classes barred: 3, 7 · re-establishment not allowed · no periodic report"
        );
    }

    #[test]
    fn row_limits() {
        let mut s = snap();
        assert_eq!(row(&s, "Limits for phones").unwrap().value, "maximum power 2 W (33 dBm) · minimum level to use the cell \u{2212}104 dBm");
        // 1800 MHz: code 0 = 30 dBm.
        s.arfcn = Some(600);
        s.info.si3.as_mut().unwrap().value.selection.max_power = 0;
        assert!(row(&s, "Limits").unwrap().value.starts_with("maximum power 1 W (30 dBm)"));
    }

    #[test]
    fn row_services() {
        let mut s = snap();
        assert_eq!(row(&s, "Services").unwrap().value, "GPRS data: yes · public message channel: yes (timeslot 1), hopping");
        s.info.si13 = None;
        s.info.si3.as_mut().unwrap().value.rest.gprs = Some(None);
        s.info.si4.as_mut().unwrap().value.cbch = None;
        assert_eq!(row(&s, "Services").unwrap().value, "GPRS data: no · public message channel: no");
        s.info.si4 = None;
        s.info.si3.as_mut().unwrap().value.rest.gprs = None;
        assert!(row(&s, "Services").is_none(), "nothing read yet");
    }

    #[test]
    fn row_control_channel() {
        let mut s = snap();
        assert_eq!(row(&s, "Control channel").unwrap().value, "timeslot 0 not shared · 2 blocks reserved for assignments · paging cycle 4 multiframes (0.94 s)");
        let c = &mut s.info.si3.as_mut().unwrap().value.control;
        c.ccch_conf = 1;
        c.ag_blocks = 1;
        c.pa_mfrms = 0;
        assert_eq!(row(&s, "Control channel").unwrap().value, "timeslot 0 shared with dedicated channels · 1 block reserved for assignments · paging cycle 2 multiframes (0.47 s)");
    }

    #[test]
    fn row_radio_rules() {
        let mut s = snap();
        assert_eq!(row(&s, RULES_ROW).unwrap().value, "power control yes · DTX: phones shall use it · link timeout 24 blocks · hysteresis 6 dB · up to 2 retransmissions over 14 slots");
        s.info.si3.as_mut().unwrap().value.rest.selection = Some(SelectionParams { reselect_offset: 15, ..Default::default() });
        assert!(row(&s, RULES_ROW).unwrap().value.ends_with(" · reselect offset 30 dB"));
    }

    #[test]
    fn row_activity() {
        let mut s = snap();
        let r = row(&s, "Activity").unwrap();
        assert_eq!(r.label, "Activity, last minute");
        assert_eq!(r.value, "410 calls to phones · 48 channels assigned (never to whom)");
        assert_eq!(r.age_s, 0.0);
        s.heard_s = 23.2;
        s.calls = 1;
        s.assignments = 1;
        let r = row(&s, "Activity").unwrap();
        assert_eq!(r.label, "Activity, last 23 s");
        assert_eq!(r.value, "1 call to phones · 1 channel assigned (never to whom)");
        s.info.kinds.clear();
        assert!(row(&s, "Activity").is_none());
    }

    #[test]
    fn row_signal_and_order() {
        let mut s = snap();
        let r = row(&s, "Signal").unwrap();
        assert_eq!(r.value, "channel 70 · colour code 55 · S/N 19 dB · receiver error +7.5 ppm");
        assert_eq!(age_text(r.age_s), "now");
        s.state = CellState::LostSearching;
        assert_eq!(row(&s, "Signal").unwrap().age_s, 0.5);
        let labels: Vec<String> = rows(&snap()).into_iter().map(|r| r.label).collect();
        assert_eq!(
            labels,
            [
                "Network",
                "Area code · cell identity",
                "Carriers of this cell",
                "Neighbour cells (2G)",
                "Neighbours on 3G / 4G",
                "Access",
                "Limits for phones",
                "Services",
                "Control channel",
                RULES_ROW,
                "Activity, last minute",
                "Signal",
                "Public messages"
            ]
        );
        // Nothing read: no row.
        assert!(rows(&GsmSnapshot::default()).is_empty());
        let only_sync = GsmSnapshot { info: CellInfo { sync: Some(Stamped { value: (5, 1), time: 0.0 }), ..Default::default() }, ..Default::default() };
        assert_eq!(rows(&only_sync).len(), 1);
    }

    #[test]
    fn header_and_export() {
        let mut s = snap();
        let (p, right) = head_parts(&s);
        assert_eq!(format!("GSM {}", p.join(" · ")), "GSM cell · Italy · network 222-10 · 949.0 MHz");
        assert_eq!(right, "blocks valid 99 %");
        s.state = CellState::Searching;
        assert_eq!(head_parts(&s).0.join(" · "), "949.0 MHz · searching for a cell");
        s.state = CellState::NoCell;
        assert_eq!(head_parts(&s).0.join(" · "), "949.0 MHz · no cell information on this carrier");
        s.state = CellState::LostSearching;
        assert_eq!(head_parts(&s).0.join(" · "), "949.0 MHz · cell lost, searching");
        let csv = export_csv(&rows(&snap()), 949.0e6, Some(70), "2026-12-17 21:30");
        let lines: Vec<&str> = csv.split("\r\n").collect();
        assert_eq!(lines[0], "\u{feff}# GSM cell information, carrier 949.0 MHz (channel 70), exported 2026-12-17 21:30");
        assert_eq!(lines[1], "information;value;heard");
        assert_eq!(lines[3], "Area code · cell identity;12 345 · 23 456 · routing area 77;2 s");
        assert_eq!(lines.len(), 2 + 13 + 1);
    }

    /// A page of 7-bit text (padded with CR) of an invented message.
    fn cb_page(id: u16, code: u16, update: u8, dcs: u8, (page, total): (u8, u8), t: f64, text: &[u8]) -> gsm::cb::CbPage {
        let mut s = text.to_vec();
        s.resize(93, 0x0D);
        let mut content = vec![0u8; 82];
        for (i, &c) in s.iter().enumerate() {
            for b in 0..7 {
                if c >> b & 1 == 1 {
                    content[(i * 7 + b) / 8] |= 1 << ((i * 7 + b) % 8);
                }
            }
        }
        gsm::cb::CbPage { fn_: 8, time: t, chan: gsm::cb::CbChan::Basic, id, scope: 3, code, update, dcs, page, total, content }
    }

    #[test]
    fn row_public_messages() {
        let mut s = snap();
        let pm = |s: &GsmSnapshot| row(s, "Public messages").unwrap();
        // Every state of the channel.
        assert_eq!(pm(&s).value, "channel not announced");
        assert_eq!(pm(&s).age_s, 3.0, "heard with SI 4");
        s.cb = CbChannel::Hopping;
        assert_eq!(pm(&s).value, "sent on a frequency-hopping channel: not read");
        s.cb = CbChannel::OtherCarrier(81);
        assert_eq!(pm(&s).value, "sent on 951.2 MHz: not read from this carrier");
        s.cb = CbChannel::Unexpected;
        assert_eq!(pm(&s).value, "channel described in an unexpected way: not read");
        s.cb = CbChannel::Read { timeslot: 1, tsc: 7, first: 8 };
        assert_eq!(pm(&s).value, "none read yet");
        (s.cb_read, s.cb_valid) = (8, 1);
        assert_eq!(pm(&s).value, "none read yet · blocks valid 13 %");
        (s.cb_read, s.cb_valid) = (250, 250);
        s.now = 130.0;
        s.info.cb.valid_block(10.0);
        s.info.cb.valid_block(129.0);
        assert_eq!(pm(&s).value, "none sent so far · channel read for 2 min");
        assert_eq!(age_text(pm(&s).age_s), "now");
        // A text message of two pages heard twice, then the three other kinds.
        let st = &mut s.info.cb;
        for t in [100.0, 120.0] {
            st.add(&cb_page(4370, 1, 3, 0x02, (1, 2), t, b"Test: line one\nline two "));
            st.add(&cb_page(4370, 1, 3, 0x02, (2, 2), t + 1.0, b"end."));
        }
        st.add(&cb_page(2000, 2, 0, 0x44, (1, 1), 125.0, b"x"));
        st.add(&cb_page(2001, 3, 0, 0x60, (1, 1), 126.0, b"x"));
        st.add(&cb_page(2002, 4, 0, 0x91, (1, 1), 127.0, b"x"));
        let r = pm(&s);
        assert_eq!(r.value, "4 messages · channel read for 2 min");
        assert_eq!(r.age_s, 3.0, "age of the last page");
        let msgs: Vec<Row> = rows(&s).into_iter().filter(|r| r.label.starts_with("Message ")).collect();
        assert_eq!(msgs.iter().map(|r| r.label.as_str()).collect::<Vec<_>>(), ["Message 4370", "Message 2000", "Message 2001", "Message 2002"]);
        assert_eq!(msgs[0].value, "Test: line one\nline two end.");
        assert!(msgs[0].positional);
        assert_eq!(msgs[0].note.as_deref(), Some("public warning · Italian · 2 pages · update 3 · heard 2 times"));
        assert_eq!(msgs[0].age_s, 9.0);
        assert_eq!((msgs[1].value.as_str(), msgs[1].positional), ("(8-bit data: not shown)", false));
        assert_eq!(msgs[1].note.as_deref(), Some("1 page · update 0 · heard once"));
        assert_eq!(msgs[2].value, "(compressed text: not read)");
        assert_eq!(msgs[3].value, "(not a text: not read)");
        // The order of the rows: after "Signal".
        let labels: Vec<String> = rows(&s).into_iter().map(|r| r.label).collect();
        let i = labels.iter().position(|l| l == "Signal").unwrap();
        assert_eq!(labels[i + 1], "Public messages");
        // Export: the text in full; no SI 4: no row.
        let csv = export_csv(&rows(&s), 949.0e6, Some(70), "x");
        assert!(csv.contains("Message 4370;\"Test: line one\nline two end.\npublic warning · Italian"));
        s.info.si4 = None;
        assert!(row(&s, "Public messages").is_none());
    }
}
