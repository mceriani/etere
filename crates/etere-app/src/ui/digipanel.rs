//! "Digitale" panel at the bottom of the central panel, under spectrum and
//! waterfall (and under the scan plot): a header line always visible, with
//! what the digital decoder recognises on the tuned frequency, and under it
//! a body that only the user opens or closes, with the decoded items
//! (messages, non-text data, positions on a map) of the tuned frequency
//! only.
//!
//! The items come from the digital worker ([`crate::engine::items`]); the
//! window keeps them while the program is open (across retunes, rate
//! changes and engine restarts), at most [`ITEMS_KEEP`], never on disk.

use std::collections::VecDeque;

use eframe::egui::{self, text::LayoutJob, Align, Color32, FontId, Layout, RichText, Sense, Stroke, TextFormat, Ui};
use etere_dsp::data::DataSystem;
use etere_dsp::digital::System;

use super::{fmt, geo, theme, EtereApp};
use crate::config;
use crate::engine::digital::DigitalSetting;
use crate::engine::items::{DataItem, ItemKind};
use crate::engine::RunState;

/// Items kept by the window (all frequencies; the oldest go first).
pub const ITEMS_KEEP: usize = 2000;
/// An item belongs to the tuned frequency within this distance, Hz.
pub const SAME_FREQ_HZ: f64 = 3_000.0;
/// The same message within this many seconds raises its counter.
pub const REPEAT_S: f64 = 60.0;
/// Header height, points.
pub const HEAD_H: f32 = 28.0;

/// A window item: a message (repeats counted) or a station (updated in
/// place).
#[derive(Clone, Debug)]
pub struct Item {
    /// Arrival order (also for "new since the body was last open").
    serial: u64,
    freq_hz: f64,
    system: &'static str,
    clock: String,
    unix_s: f64,
    kind: Kind,
}

#[derive(Clone, Debug)]
enum Kind {
    Message { from: String, to: String, text: String, note: &'static str, count: u32 },
    /// Data that is not text: one row per sender, updated in place (`to`,
    /// `what`, `raw`: the last one).
    Data { from: String, to: String, what: String, raw: String, count: u32 },
    Station { name: String, lat: f64, lon: f64, note: String, reports: u32 },
}

/// The counts of one frequency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    msgs: u32,
    data: u32,
    stations: u32,
    reports: u32,
}

/// A station is the same one when the name before " · " is (a DMR radio
/// whose alias arrives later keeps its row).
fn station_key(name: &str) -> &str {
    name.split(" · ").next().unwrap_or(name)
}

/// What the body shows, chosen by what the frequency has. Room for an
/// image layout (SSTV, satellites) later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BodyLayout {
    Empty,
    Messages,
    Positions,
}

#[derive(Default)]
pub struct DigiPanel {
    items: VecDeque<Item>,
    next_serial: u64,
    /// Items copied from the current engine's queue.
    seen: u64,
    /// Items with a serial below this were there while the body was open.
    read_upto: u64,
    /// Bumped on every change of `items`.
    version: u64,
    /// The tuned frequency's items: (version, VFO) they were computed for.
    view_key: (u64, i64),
    view: Vec<usize>,
    incoming: Vec<DataItem>,
    /// Selected station (map and table).
    selected: Option<String>,
    /// "Posizione…": latitude and longitude being typed, and the error.
    pub(super) pos_edit: Option<(String, String)>,
    pub(super) pos_error: Option<String>,
    /// Outcome of "Esporta".
    pub(super) note: Option<(String, bool)>,
    /// Map scale chosen with the wheel (ring spacing, km); None: automatic.
    pub(super) map_step: Option<f64>,
    /// Wheel movement in points not yet turned into a scale step.
    pub(super) wheel_acc: f32,
    /// `--export-dir` (automated runs: "Esporta" writes only there).
    pub(super) export_dir: Option<std::path::PathBuf>,
    /// Test runs: the map's scale and the last tooltip shown on it, what
    /// "Posizione…" saved or refused, what "Svuota" removed.
    pub(super) map_scale: String,
    pub(super) map_tip: Option<String>,
    pub(super) pos_log: Vec<String>,
    pub(super) clear_log: Vec<String>,
    pub(super) map_log: Vec<String>,
    /// Test runs: the last map drawn (see `trackmap`).
    pub(super) map_drawn: String,
    /// A radar map was drawn in the body this frame: the header shows the
    /// "Cartina" toggle, enabled when the map may be switched on.
    pub(super) map_toggle: Option<bool>,
    /// Test runs: the header's "Cartina" toggle in the last frame.
    pub(super) map_toggle_shown: Option<bool>,
    /// Test runs: the header's text in the last frame, the panel's state at
    /// the start, and the first DMR / TETRA badge (recording position, text).
    pub(super) last_head: String,
    pub(super) open_at_start: Option<bool>,
    pub(super) first_badge: Option<(f32, String)>,
}

impl DigiPanel {
    /// Called when a new engine starts: its queue counts from zero.
    pub fn on_engine_start(&mut self) {
        self.seen = 0;
    }

    /// Adds the items that arrived; returns true if something changed.
    fn ingest(&mut self) -> bool {
        if self.incoming.is_empty() {
            return false;
        }
        let new = std::mem::take(&mut self.incoming);
        for it in &new {
            self.add(it);
        }
        self.incoming = new;
        self.incoming.clear();
        while self.items.len() > ITEMS_KEEP {
            self.items.pop_front();
        }
        self.version += 1;
        true
    }

    fn add(&mut self, it: &DataItem) {
        let serial = self.next_serial;
        self.next_serial += 1;
        let near = |x: &Item| (x.freq_hz - it.freq_hz).abs() <= SAME_FREQ_HZ && x.system == it.system;
        match &it.kind {
            &ItemKind::Message { ref from, ref to, ref text, note } => {
                let same = self.items.iter().rposition(|x| {
                    near(x)
                        && it.unix_s - x.unix_s <= REPEAT_S
                        && matches!(&x.kind, Kind::Message { from: f, to: t, text: s, .. } if f == from && t == to && s == text)
                });
                if let Some(i) = same {
                    // Newest first: the repeated message moves to the top.
                    let mut x = self.items.remove(i).expect("index from rposition");
                    if let Kind::Message { count, .. } = &mut x.kind {
                        *count += 1;
                    }
                    (x.serial, x.clock, x.unix_s, x.freq_hz) = (serial, it.clock.clone(), it.unix_s, it.freq_hz);
                    self.items.push_back(x);
                    return;
                }
                self.items.push_back(Item {
                    serial,
                    freq_hz: it.freq_hz,
                    system: it.system,
                    clock: it.clock.clone(),
                    unix_s: it.unix_s,
                    kind: Kind::Message { from: from.clone(), to: to.clone(), text: text.clone(), note, count: 1 },
                });
            }
            ItemKind::Data { from, to, what, raw } => {
                let same = self.items.iter().rposition(|x| near(x) && matches!(&x.kind, Kind::Data { from: f, .. } if f == from));
                if let Some(i) = same {
                    // One row per sender: the newest data moves it to the top.
                    let mut x = self.items.remove(i).expect("index from rposition");
                    if let Kind::Data { to: t, what: w, raw: r, count, .. } = &mut x.kind {
                        t.clone_from(to);
                        w.clone_from(what);
                        r.clone_from(raw);
                        *count += 1;
                    }
                    (x.serial, x.clock, x.unix_s, x.freq_hz) = (serial, it.clock.clone(), it.unix_s, it.freq_hz);
                    self.items.push_back(x);
                    return;
                }
                self.items.push_back(Item {
                    serial,
                    freq_hz: it.freq_hz,
                    system: it.system,
                    clock: it.clock.clone(),
                    unix_s: it.unix_s,
                    kind: Kind::Data { from: from.clone(), to: to.clone(), what: what.clone(), raw: raw.clone(), count: 1 },
                });
            }
            ItemKind::Position { station, lat, lon, note } => {
                let key = station_key(station);
                let same = self.items.iter().position(|x| near(x) && matches!(&x.kind, Kind::Station { name, .. } if station_key(name) == key));
                if let Some(i) = same {
                    let x = &mut self.items[i];
                    if let Kind::Station { name, lat: a, lon: o, note: n, reports } = &mut x.kind {
                        if station.len() > name.len() {
                            // The alias arrived: the longer name.
                            name.clone_from(station);
                        }
                        (*a, *o) = (*lat, *lon);
                        if !note.is_empty() {
                            n.clone_from(note);
                        }
                        *reports += 1;
                    }
                    (x.serial, x.clock, x.unix_s, x.freq_hz) = (serial, it.clock.clone(), it.unix_s, it.freq_hz);
                    return;
                }
                self.items.push_back(Item {
                    serial,
                    freq_hz: it.freq_hz,
                    system: it.system,
                    clock: it.clock.clone(),
                    unix_s: it.unix_s,
                    kind: Kind::Station { name: station.clone(), lat: *lat, lon: *lon, note: note.clone(), reports: 1 },
                });
            }
        }
    }

    /// The indices of the items of the frequency `vfo` (recomputed only
    /// when the items or the frequency change).
    fn update_view(&mut self, vfo: f64) {
        let key = (self.version, vfo.round() as i64);
        if key == self.view_key && self.version != 0 {
            return;
        }
        self.view_key = key;
        self.view.clear();
        self.view.extend(self.items.iter().enumerate().filter(|(_, x)| (x.freq_hz - vfo).abs() <= SAME_FREQ_HZ).map(|(i, _)| i));
    }

    fn view_items(&self) -> impl DoubleEndedIterator<Item = &Item> {
        self.view.iter().map(|&i| &self.items[i])
    }

    fn counts_of<'a>(items: impl Iterator<Item = &'a Item>) -> Counts {
        let mut c = Counts::default();
        for x in items {
            match &x.kind {
                Kind::Message { count, .. } => c.msgs += count,
                Kind::Data { count, .. } => c.data += count,
                Kind::Station { reports, .. } => {
                    c.stations += 1;
                    c.reports += reports;
                }
            }
        }
        c
    }

    /// The tuned frequency's counts.
    fn counts(&self) -> Counts {
        Self::counts_of(self.view_items())
    }

    fn layout(&self) -> BodyLayout {
        let c = self.counts();
        if c.stations > 0 {
            BodyLayout::Positions
        } else if c.msgs + c.data > 0 {
            BodyLayout::Messages
        } else {
            BodyLayout::Empty
        }
    }

    /// There is something of the tuned frequency.
    pub(super) fn has_items(&self) -> bool {
        self.layout() != BodyLayout::Empty
    }

    /// "3 messages · 56 data", "3 stations · 14 reports · 1 message",
    /// or empty.
    pub(super) fn count_text(&self) -> String {
        let c = self.counts();
        let pl = |n: u32, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
        let mut parts = Vec::new();
        if c.stations > 0 {
            parts.push(pl(c.stations, "station", "stations"));
            parts.push(pl(c.reports, "report", "reports"));
        }
        if c.msgs > 0 {
            parts.push(pl(c.msgs, "message", "messages"));
        }
        if c.data > 0 {
            parts.push(pl(c.data, "data", "data"));
        }
        parts.join(" · ")
    }

    /// "Svuota": the items of the frequency `vfo` go, the others stay.
    pub(super) fn clear_frequency(&mut self, vfo: f64) {
        let before = self.items.len();
        self.items.retain(|x| (x.freq_hz - vfo).abs() > SAME_FREQ_HZ);
        self.clear_log.push(format!("{} MHz: {} rows removed, {} left in memory", fmt::num(vfo / 1e6, 4), before - self.items.len(), self.items.len()));
        self.version += 1;
        self.update_view(vfo);
        self.selected = None;
        self.note = None;
    }

    fn unread(&self) -> bool {
        self.view_items().any(|x| x.serial >= self.read_upto)
    }

    /// Test runs: the counts per frequency, "460,8250 MHz: 3 messaggi; ...".
    pub(super) fn per_frequency_text(&self) -> String {
        let mut freqs: Vec<f64> = Vec::new();
        for x in &self.items {
            if !freqs.iter().any(|f| (f - x.freq_hz).abs() <= SAME_FREQ_HZ) {
                freqs.push(x.freq_hz);
            }
        }
        if freqs.is_empty() {
            return "none".into();
        }
        freqs
            .iter()
            .map(|&f| {
                let near = || self.items.iter().filter(move |x| (x.freq_hz - f).abs() <= SAME_FREQ_HZ);
                let c = Self::counts_of(near());
                let rows = near().filter(|x| matches!(x.kind, Kind::Message { .. })).count();
                let senders = near().filter(|x| matches!(x.kind, Kind::Data { .. })).count();
                format!(
                    "{} MHz: {} messages in {rows} rows, {} non-text data from {senders} senders, {} stations with position ({} reports)",
                    fmt::num(f / 1e6, 4),
                    c.msgs,
                    c.data,
                    c.stations,
                    c.reports
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Test runs (`--test-items`): `n` synthetic messages over 20
    /// frequencies, to measure the memory at the cap.
    pub(super) fn add_test_items(&mut self, n: usize) {
        for k in 0..n {
            self.incoming.push(DataItem {
                clock: "00:00:00".into(),
                unix_s: k as f64 * 100.0,
                freq_hz: 430e6 + (k % 20) as f64 * 25e3,
                system: "POCSAG",
                kind: ItemKind::Message { from: String::new(), to: format!("RIC {}", 1000 + k), text: format!("test message number {k} with a text of normal length"), note: "" },
            });
        }
        self.ingest();
    }

    /// Test runs: body height, selection, map scale and tooltip, export,
    /// position and "Svuota" outcomes.
    pub(super) fn test_report(&self, body_h: f32) -> String {
        let mut parts = vec![format!("body height {body_h:.0} px")];
        parts.push(format!("station chosen: {}", self.selected.as_deref().unwrap_or("none")));
        if !self.map_scale.is_empty() {
            parts.push(format!("map scale {}", self.map_scale));
        }
        if let Some(t) = &self.map_tip {
            parts.push(format!("last hover text on the map: «{t}»"));
        }
        if let Some((m, _)) = &self.note {
            parts.push(format!("export: {m}"));
        }
        if !self.pos_log.is_empty() {
            parts.push(format!("receiver position (test, not written to disk): {}", self.pos_log.join("; ")));
        }
        if let Some(e) = &self.pos_error {
            parts.push(format!("error shown: «{e}»"));
        }
        if !self.map_log.is_empty() {
            parts.push(format!("map: {}", self.map_log.join("; ")));
        }
        parts.push(format!(
            "Base map button in the header: {}",
            match self.map_toggle_shown {
                Some(true) => "on",
                Some(false) => "off",
                None => "absent",
            }
        ));
        if !self.map_drawn.is_empty() {
            parts.push(self.map_drawn.clone());
        }
        if !self.clear_log.is_empty() {
            parts.push(format!("clear: {}", self.clear_log.join("; ")));
        }
        parts.join("; ")
    }

    pub(super) fn item_count(&self) -> usize {
        self.items.len()
    }
}

/// The header's left part.
pub(super) enum Head {
    /// A weak text, and its short form for a narrow window.
    Weak(&'static str, &'static str),
    /// `plain`: the parts as text (test runs' summary).
    /// `short`: a shorter text for when `job` does not fit (never cut
    /// mid-word where a shorter form exists).
    Badge { name: &'static str, fill: Color32, job: LayoutJob, plain: Vec<String>, short: Option<LayoutJob> },
}

/// The colour of a DSC line or text: distress red, urgency orange.
pub(super) fn dsc_color(system: &str, text: &str) -> Option<Color32> {
    use etere_dsp::dsc::{alert_of, Alert};
    if system != DataSystem::Dsc.name() {
        return None;
    }
    match alert_of(text) {
        Alert::Distress => Some(theme::ERROR),
        Alert::Urgency => Some(theme::WARN),
        Alert::None => None,
    }
}

/// `t` in colour `c`, if any.
pub(super) fn tinted(t: RichText, c: Option<Color32>) -> RichText {
    match c {
        Some(c) => t.color(c),
        None => t,
    }
}

fn badge_fill(name: &str) -> Color32 {
    match name {
        "DMR" => Color32::from_rgb(30, 120, 60),
        "TETRA" => Color32::from_rgb(30, 85, 150),
        "APRS" | "AX.25 9600" => Color32::from_rgb(140, 100, 20),
        "POCSAG" | "FLEX" => Color32::from_rgb(105, 60, 150),
        "Sensor" => Color32::from_rgb(95, 110, 40),
        _ => Color32::from_rgb(20, 115, 120),
    }
}

/// "network 222-35 · colour code 5" -> "222-35 · CC 5"; "colour code 3 (BS)" -> "CC 3".
fn compact_identity(s: &str) -> String {
    s.replace("network ", "").replace("colour code", "CC").replace(" (BS)", "").replace(" (MS)", "").replace(" (direct)", "")
}

/// The open / close button: a chevron drawn with the painter (pointing
/// up while closed, down while open).
fn chevron(ui: &mut Ui, open: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(30.0, 18.0), Sense::click());
    let v = ui.style().interact(&resp);
    ui.painter().rect_filled(rect, 3.0, v.weak_bg_fill);
    let c = rect.center();
    let (w, h) = (5.0, 3.0);
    let pts = if open {
        [egui::pos2(c.x - w, c.y - h), egui::pos2(c.x, c.y + h), egui::pos2(c.x + w, c.y - h)]
    } else {
        [egui::pos2(c.x - w, c.y + h), egui::pos2(c.x, c.y - h), egui::pos2(c.x + w, c.y + h)]
    };
    ui.painter().add(egui::Shape::line(pts.to_vec(), Stroke::new(2.0, v.fg_stroke.color)));
    resp
}

/// The wheel's scale steps of this frame over the map (away from the user:
/// negative, smaller rings); `acc` keeps the points not yet a step.
pub(super) fn wheel_steps(ui: &Ui, acc: &mut f32) -> i32 {
    let mut steps = 0i32;
    ui.input(|i| {
        for e in &i.events {
            if let egui::Event::MouseWheel { unit, delta, .. } = e {
                match unit {
                    egui::MouseWheelUnit::Point => {
                        *acc += delta.y;
                        while acc.abs() >= 50.0 {
                            steps += if *acc > 0.0 { -1 } else { 1 };
                            *acc -= 50.0 * acc.signum();
                        }
                    }
                    _ => {
                        if delta.y > 0.0 {
                            steps -= 1;
                        } else if delta.y < 0.0 {
                            steps += 1;
                        }
                    }
                }
            }
        }
    });
    steps
}

pub(super) fn csv_field(s: &str) -> String {
    if s.contains([';', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

impl EtereApp {
    /// Copies the new items from the engine (every frame; no lock while
    /// nothing is new).
    pub(super) fn poll_items(&mut self) {
        if let Some(e) = &self.engine {
            let p = &mut self.digi;
            p.seen = e.shared.digital.items.since(p.seen, &mut p.incoming);
        }
        self.digi.ingest();
    }

    fn head(&mut self, ui: &Ui) -> Head {
        let running = self.engine.as_ref().is_some_and(|e| e.shared.state() == RunState::Running);
        if !running {
            return Head::Weak("Digital: reception stopped", "Digital: stopped");
        }
        if self.scan.running() {
            return Head::Weak("Digital: paused during the scan", "Digital: paused");
        }
        if let Some(h) = self.adsb_head(ui) {
            return h;
        }
        if let Some(h) = self.gsm_head(ui) {
            return h;
        }
        if let Some(h) = self.dab_head(ui) {
            return h;
        }
        // Meteor-M: in any listening mode.
        if let Some(h) = self.meteor_head(ui) {
            return h;
        }
        let setting = self.settings.digital();
        if setting == DigitalSetting::Off {
            return Head::Weak("Digital: off", "Digital: off");
        }
        if self.mode() == etere_dsp::Mode::Wfm {
            // What the FM station says of itself, once it has.
            if let Some(h) = self.rds_head() {
                return h;
            }
            return Head::Weak("Digital: not active in WFM", "Digital: not in WFM");
        }
        // Refresh the cached report, then read it as a field (the panel's
        // items are read below too).
        if self.digital_report().is_none() {
            return Head::Weak("Digital: reception stopped", "Digital: stopped");
        }
        let Some(r) = self.right.digital.as_ref() else { return Head::Weak("Digital: reception stopped", "Digital: stopped") };
        // A radiosonde on the tuned frequency (400-406 MHz).
        if r.system.is_none() && !r.nxdn && !r.dstar && !r.ysf && !r.dpmr && !r.p25 {
            if let Some(h) = super::sondepanel::sonde_head(r, ui) {
                return h;
            }
            if self.hfdl_shown() {
                return self.hfdl_head(ui);
            }
            if self.vor_shown() {
                return self.vor_head(ui);
            }
            if self.fax_shown() {
                return self.fax_head(ui);
            }
            if self.sstv_shown() {
                return self.sstv_head(ui);
            }
            if let Some(h) = super::hfpanel::hf_head(r, ui, !self.hf.rtty.is_empty()) {
                return h;
            }
        }
        // LoRa first, and beside it what the frequency says without it.
        if self.lora_shown() {
            return self.lora_head(ui, self.system_head(ui));
        }
        self.system_head(ui)
    }

    /// The header of what is recognised in the channel itself: voice
    /// systems, data, sensors, tones.
    fn system_head(&self, ui: &Ui) -> Head {
        let Some(r) = self.right.digital.as_ref() else { return Head::Weak("Digital: reception stopped", "Digital: stopped") };
        let font = FontId::proportional(14.0);
        let fmt_of = |c: Color32| TextFormat { font_id: font.clone(), color: c, ..Default::default() };
        let text_c = ui.visuals().text_color();
        let mut job = LayoutJob::default();
        let mut plain: Vec<String> = Vec::new();
        let mut app = |job: &mut LayoutJob, t: &str, lead: f32, f: TextFormat| {
            job.append(t, lead, f);
            plain.push(t.to_string());
        };
        // D-STAR: repeaters, call, state; the short form (panel open: the
        // buttons take the room) the call and "voce non riprodotta".
        // YSF: mode and route, call, state; the short form the call and
        // the state.
        // dPMR: who to whom, mode and channel, state; the short form the
        // call and the state.
        if r.system.is_none() && r.dpmr {
            app(&mut job, &r.call, 0.0, fmt_of(text_c));
            app(&mut job, &r.identity, 12.0, fmt_of(theme::AXIS_TEXT));
            app(&mut job, &r.call_state, 8.0, fmt_of(theme::AXIS_TEXT));
            let mut short = LayoutJob::default();
            short.append(&r.call, 0.0, fmt_of(text_c));
            short.append(r.call_state.split(" (").next().unwrap_or(""), 8.0, fmt_of(theme::AXIS_TEXT));
            return Head::Badge { name: "dPMR", fill: badge_fill("dPMR"), job, plain, short: Some(short) };
        }
        if r.system.is_none() && r.ysf {
            if !r.identity.is_empty() {
                app(&mut job, &r.identity, 0.0, fmt_of(text_c));
            }
            app(&mut job, &r.call, 12.0, fmt_of(theme::AXIS_TEXT));
            app(&mut job, &r.call_state, 8.0, fmt_of(theme::AXIS_TEXT));
            let mut short = LayoutJob::default();
            short.append(&r.call, 0.0, fmt_of(text_c));
            short.append(r.call_state.split(" (").next().unwrap_or(""), 8.0, fmt_of(theme::AXIS_TEXT));
            return Head::Badge { name: "YSF", fill: badge_fill("YSF"), job, plain, short: Some(short) };
        }
        if r.system.is_none() && r.dstar {
            if !r.identity.is_empty() {
                app(&mut job, &r.identity, 0.0, fmt_of(text_c));
            }
            app(&mut job, &r.call, 12.0, fmt_of(theme::AXIS_TEXT));
            app(&mut job, &r.call_state, 8.0, fmt_of(theme::AXIS_TEXT));
            let mut short = LayoutJob::default();
            short.append(&r.call, 0.0, fmt_of(text_c));
            short.append(r.call_state.split(" (").next().unwrap_or(""), 8.0, fmt_of(theme::AXIS_TEXT));
            return Head::Badge { name: "D-STAR", fill: badge_fill("D-STAR"), job, plain, short: Some(short) };
        }
        // P25: like dPMR; a control channel says what system it is.
        if r.system.is_none() && r.p25 {
            let mut short = LayoutJob::default();
            if r.call.is_empty() {
                app(&mut job, &r.identity, 0.0, fmt_of(text_c));
                // The system alone ("network ABCDE · system 321").
                let t = r.identity.split(" · site ").next().unwrap_or("");
                short.append(t.strip_prefix("control channel · ").unwrap_or(t), 0.0, fmt_of(text_c));
            } else {
                let c = if r.call_state.contains("encrypted") { theme::WARN } else { theme::AXIS_TEXT };
                app(&mut job, &r.call, 0.0, fmt_of(text_c));
                app(&mut job, &r.call_state, 12.0, fmt_of(c));
                app(&mut job, &r.identity, 8.0, fmt_of(theme::AXIS_TEXT));
                short.append(&r.call, 0.0, fmt_of(text_c));
                short.append(r.call_state.split(" · key").next().unwrap_or(""), 8.0, fmt_of(c));
            }
            return Head::Badge { name: "P25", fill: badge_fill("P25"), job, plain, short: Some(short) };
        }
        let name = match r.system {
            Some(System::Dmr) => "DMR",
            Some(System::Tetra) => "TETRA",
            None if r.nxdn => "NXDN",
            None => match r.data_shown {
                // Telemetry polls every few seconds: the last message, not
                // the count (shown at the right already).
                Some(s) if s == DataSystem::Tlm => {
                    let last = self.digi.view_items().rev().find_map(|x| match &x.kind {
                        Kind::Message { from, text, .. } if x.system == s.name() => {
                            Some(format!("{from} · {}", text.split(" · data").next().unwrap_or(text)))
                        }
                        _ => None,
                    });
                    let mut t = last.unwrap_or_default();
                    // Short form (panel open: the buttons take the room):
                    // the address alone.
                    let mut short = LayoutJob::default();
                    short.append(t.split(" · ").next().unwrap_or(""), 0.0, fmt_of(text_c));
                    let failed = r.data_count(s).map_or(0, |c| c.failed);
                    if failed > 0 {
                        t.push_str(&format!(" · {failed} not decoded"));
                    }
                    app(&mut job, &t, 0.0, fmt_of(text_c));
                    return Head::Badge { name: s.name(), fill: badge_fill(s.name()), job, plain, short: Some(short) };
                }
                Some(s) => {
                    let valid = r.data_count(s).map_or(0, |c| c.valid);
                    let t = format!("{valid} {}", if valid == 1 { "valid message" } else { "valid messages" });
                    app(&mut job, &format!("{t} on the channel"), 0.0, fmt_of(theme::AXIS_TEXT));
                    // DSC: a short form for beside the Digital tab.
                    let short = (s == DataSystem::Dsc).then(|| LayoutJob::single_section(t, fmt_of(theme::AXIS_TEXT)));
                    return Head::Badge { name: s.name(), fill: badge_fill(s.name()), job, plain, short };
                }
                // A small device (433 / 868 MHz) on the tuned frequency:
                // "Sensor · Oregon thermometer · channel 2 · 21.4 °C".
                None if !r.sensor.is_empty() => {
                    app(&mut job, &r.sensor, 0.0, fmt_of(text_c));
                    return Head::Badge { name: "Sensor", fill: badge_fill("Sensor"), job, plain, short: None };
                }
                // Selective tones on an FM voice channel; without any the
                // header stays as it was.
                None => match super::sondepanel::tones_head(r, ui) {
                    Some(h) => return h,
                    None => return Head::Weak("Digital: no digital signal on this frequency", "Digital: no signal"),
                },
            },
        };
        if !r.identity.is_empty() {
            app(&mut job, &compact_identity(&r.identity), 0.0, fmt_of(text_c));
        }
        if !r.call.is_empty() {
            app(&mut job, &r.call, 12.0, fmt_of(theme::AXIS_TEXT));
            if !r.call_state.is_empty() {
                let c = if r.call_state.starts_with("encrypted") {
                    theme::WARN
                } else if r.call_state.contains("clear") {
                    theme::OK
                } else {
                    theme::AXIS_TEXT
                };
                app(&mut job, &r.call_state, 8.0, fmt_of(c));
            }
        }
        #[cfg(feature = "tetra-voice")]
        if r.system == Some(System::Tetra) {
            if let Some(v) = r.tetra_voice.status() {
                app(&mut job, &v, 12.0, fmt_of(theme::AXIS_TEXT));
            }
        }
        Head::Badge { name, fill: badge_fill(name), job, plain, short: None }
    }

    /// The header line (fixed height, always there) and, when the user
    /// opened it, the body under it down to the status bar. Called first in
    /// the central panel.
    pub(super) fn digital_panel(&mut self, ui: &mut Ui) {
        self.poll_items();
        self.poll_adsb();
        self.poll_gsm();
        self.poll_dab();
        self.poll_sonde();
        self.poll_hf();
        self.poll_sstv();
        self.poll_fax();
        self.poll_hfdl();
        self.poll_lora();
        self.poll_vor();
        self.digi.update_view(self.tuning.vfo);
        if self.digi.open_at_start.is_none() {
            self.digi.open_at_start = Some(self.settings.digital_panel_open);
        }
        let mut drag = None;
        // Set again by the map, if the body draws one this frame.
        self.digi.map_toggle = None;
        if self.settings.digital_panel_open {
            self.digi.read_upto = self.digi.next_serial;
            let max = (ui.available_height() - HEAD_H - config::PLOTS_MIN_H).clamp(config::DIGITAL_PANEL_MIN, config::DIGITAL_PANEL_MAX);
            // The saved height changes only when the user drags the top
            // edge; a small window shows less of it without changing it.
            let h = self.settings.digital_panel_h.clamp(config::DIGITAL_PANEL_MIN, max);
            drag = Some((h, max));
            // No vertical frame margin: the panel would grow by it and run
            // under the header; the space is added inside.
            let body_frame = egui::Frame::new().fill(ui.visuals().panel_fill).inner_margin(egui::Margin::symmetric(8, 0));
            egui::Panel::bottom("digital_body").exact_size(h).resizable(false).show_separator_line(false).frame(body_frame).show(ui, |ui| {
                ui.add_space(6.0);
                ui.set_max_height(ui.available_height() - 6.0);
                self.digital_body(ui);
            });
        }
        let head_frame = egui::Frame::new().fill(theme::AXIS_BG).inner_margin(egui::Margin::symmetric(8, 0));
        egui::Panel::bottom("digitale_testa").exact_size(HEAD_H).resizable(false).show_separator_line(false).frame(head_frame).show(ui, |ui| {
            self.digital_head(ui, drag);
        });
    }

    /// The header line. `drag`: with the body open, its height and the
    /// largest allowed; the header's top edge then resizes it.
    fn digital_head(&mut self, ui: &mut Ui, drag: Option<(f32, f32)>) {
        let full = ui.max_rect().expand2(egui::vec2(8.0, 0.0));
        // The plots above end exactly on the header's top line (and win
        // there): the grip starts one point below it.
        let edge = egui::Rect::from_min_max(egui::pos2(full.left(), full.top() + 1.0), egui::pos2(full.right(), full.top() + 6.0));
        let mut edge_lit = false;
        if let Some((h, max)) = drag {
            let resp = ui.interact(edge, ui.make_persistent_id("digital_edge"), Sense::drag());
            edge_lit = resp.hovered() || resp.dragged();
            if edge_lit {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
            }
            if resp.dragged() {
                self.settings.digital_panel_h = (h - resp.drag_delta().y).clamp(config::DIGITAL_PANEL_MIN, max).round();
            }
            resp.on_hover_text("Drag to change the height of the panel");
        }
        ui.painter().line_segment([full.left_top(), full.right_top()], Stroke::new(if edge_lit { 2.0 } else { 1.0 }, if edge_lit { theme::ACCENT } else { theme::GRID }));
        let head = self.head(ui);
        let adsb = self.adsb_active();
        let gsm = !adsb && self.gsm_active();
        let dab = !adsb && !gsm && self.dab_active();
        let meteor = !adsb && !gsm && !dab && self.meteor_shown();
        let rds = !adsb && !gsm && !dab && !meteor && self.rds_shown();
        let (rds_text, rds_good) = if rds { self.rds_count() } else { Default::default() };
        let count = if adsb {
            self.adsb_count_text()
        } else if gsm {
            self.gsm_count_text()
        } else if dab {
            self.dab_count_text()
        } else if meteor {
            self.meteor_count_text()
        } else if rds {
            rds_text
        } else if self.hfdl_shown() {
            self.hfdl_count_text()
        } else if self.vor_shown() {
            self.vor_count_text()
        } else if self.sonde_shown().is_none() && !self.pictures_shown() && self.lora_shown() {
            self.lora_count_text()
        } else if self.sonde_shown().is_none() && self.pictures_shown() {
            self.sstv_count_text()
        } else {
            self.digi.count_text()
        };
        let unread = !adsb && !gsm && !dab && !meteor && !rds && !self.settings.digital_panel_open && self.digi.unread();
        let open = self.settings.digital_panel_open;
        let sonde = !adsb && !gsm && !dab && !meteor && !rds && self.sonde_shown().is_some();
        let sstv = !adsb && !gsm && !dab && !meteor && !rds && !sonde && self.pictures_shown();
        let hfdl = !adsb && !gsm && !dab && !meteor && !rds && !sonde && self.hfdl_shown();
        let vor = !adsb && !gsm && !dab && !meteor && !rds && !sonde && self.vor_shown();
        let hf = !adsb && !gsm && !dab && !meteor && !rds && !sonde && !sstv && self.hf_shown().is_some();
        let lora = !adsb && !gsm && !dab && !meteor && !rds && !sonde && !sstv && !hf && !hfdl && !vor && self.lora_shown();
        let has_items = if adsb {
            self.adsb_has_rows()
        } else if gsm {
            self.gsm_has_rows()
        } else if dab {
            self.dab_has_rows()
        } else if meteor {
            self.meteor_has_pictures()
        } else if rds {
            true
        } else if hfdl {
            self.hfdl_has_rows()
        } else if vor {
            self.vor_has_rows()
        } else if lora {
            self.lora_has_rows()
        } else if sstv {
            self.sstv_has_pictures()
        } else if hf {
            self.hf_has_rows()
        } else {
            sonde || self.digi.has_items()
        };
        let (mut export, mut clear, mut save) = (false, false, false);
        let picture = dab && self.dab_picture_drawn();
        let mut weak_shown = "";
        let mut short_shown = false;
        ui.horizontal_centered(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if chevron(ui, open).on_hover_text(if open { "Close" } else { "Open the data panel" }).clicked() {
                    self.settings.digital_panel_open = !open;
                    self.digi.note = None;
                }
                if !count.is_empty() {
                    let t = RichText::new(&count).size(13.0);
                    ui.label(if unread { t.color(theme::ACCENT).strong() } else { t.color(if rds_good { theme::OK } else { theme::AXIS_TEXT }) })
                        .on_hover_text(if rds { "Share of the station's data received without errors in the last 5 seconds" } else { "Data decoded on this frequency" });
                }
                if open && has_items {
                    ui.add_space(6.0);
                    // DAB+: the list is the multiplex's own, nothing to clear;
                    // RDS: what the station says now.
                    if meteor {
                        // Right to left: "Save image" ends up left of "Clear".
                        clear = ui.small_button("Clear").on_hover_text("Remove the pictures (a pass in progress starts again from the next strip)").clicked();
                        export = ui.small_button("Save image").on_hover_text("Save the picture shown large, in the view shown, as a PNG file at full size (1568 points wide)").clicked();
                    } else if !dab && !rds && !sstv {
                        clear = ui.small_button("Clear").on_hover_text("Clear the data of this frequency").clicked();
                    }
                    if sstv {
                        clear = ui.small_button("Clear").on_hover_text("Remove the pictures kept (a picture being received goes on)").clicked();
                        export = ui.small_button("Save image").on_hover_text("Save the picture shown large as a PNG file").clicked();
                    } else if !meteor {
                        export = ui.small_button("Export").on_hover_text("Save the data of this frequency in a CSV file").clicked();
                    }
                    if picture {
                        save = ui.small_button("Save image").on_hover_text("Save the picture of the station as a file, as it was received").clicked();
                    }
                }
                // "Cartina": the base map under the radar map of the body
                // (one setting for every map).
                self.digi.map_toggle_shown = None;
                if let (true, Some(allowed)) = (open, self.digi.map_toggle) {
                    let on = self.settings.base_map;
                    if !has_items {
                        ui.add_space(6.0);
                    }
                    let r = ui
                        .add_enabled(allowed, egui::Button::new("Base map").small().selected(on && allowed))
                        .on_hover_text(match self.basemap.error() {
                            Some(e) => format!("Base map not available: {e}"),
                            None => "Base map under the circles: coasts, borders, lakes, rivers, main roads and towns (Natural Earth data, inside the program, no internet).".into(),
                        })
                        .on_disabled_hover_text("The base map needs the receiver position: set it with «Position…».");
                    if r.clicked() {
                        self.settings.base_map = !on;
                        self.digi.map_log.push(format!("base map {}", if on { "off" } else { "on" }));
                    }
                    self.digi.map_toggle_shown = Some(allowed);
                }
                ui.add_space(8.0);
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| match &head {
                    Head::Weak(long, short) => {
                        let w = ui.painter().layout_no_wrap(long.to_string(), FontId::proportional(13.5), theme::AXIS_TEXT).size().x;
                        // Never cut mid-word: the short form when the long
                        // one does not fit.
                        weak_shown = if w <= ui.available_width() { long } else { short };
                        ui.add(egui::Label::new(RichText::new(weak_shown).size(13.5).color(theme::AXIS_TEXT)).truncate());
                    }
                    Head::Badge { name, fill, job, short, .. } => {
                        egui::Frame::new().fill(*fill).corner_radius(3.0).inner_margin(egui::Margin::symmetric(8, 1)).show(ui, |ui| {
                            ui.label(RichText::new(*name).size(14.0).strong().color(Color32::WHITE));
                        });
                        let fits = |j: &LayoutJob| ui.painter().layout_job(j.clone()).size().x <= ui.available_width() - ui.spacing().item_spacing.x;
                        let mut job = match short {
                            Some(s) if !fits(job) => {
                                short_shown = true;
                                s.clone()
                            }
                            _ => job.clone(),
                        };
                        job.wrap.max_rows = 1;
                        job.wrap.break_anywhere = true;
                        ui.add(egui::Label::new(job).truncate());
                    }
                });
            });
        });
        if export {
            if adsb {
                self.adsb_export();
            } else if gsm {
                self.gsm_export();
            } else if dab {
                self.dab_export();
            } else if meteor {
                self.meteor_save();
            } else if rds {
                self.rds_export();
            } else if sonde {
                self.sonde_export();
            } else if hfdl {
                self.hfdl_export();
            } else if vor {
                self.vor_export();
            } else if lora {
                self.lora_export();
            } else if sstv {
                self.sstv_save();
            } else if hf {
                self.hf_export();
            } else {
                self.export_items();
            }
        }
        if save {
            self.dab_save();
        }
        if clear {
            if adsb {
                self.adsb_clear();
            } else if gsm {
                self.gsm_clear();
            } else if meteor {
                self.meteor_clear();
            } else if sonde {
                self.sonde_clear();
            } else if hfdl {
                self.hfdl_clear();
            } else if vor {
                self.vor_clear();
            } else if lora {
                self.lora_clear();
            } else if sstv {
                self.sstv_clear();
            } else if hf {
                self.hf_clear();
            } else {
                self.digi.clear_frequency(self.tuning.vfo);
            }
        }
        // Test runs: what the header said.
        let text = match &head {
            Head::Weak(..) => weak_shown.to_string(),
            Head::Badge { name, plain, .. } => {
                format!("{name} {}{}", plain.join(" · "), if short_shown { " (short form shown)" } else { "" })
            }
        };
        if matches!(&head, Head::Badge { name: "DMR" | "TETRA", job, .. } if !job.text.is_empty()) && self.digi.first_badge.is_none() {
            self.digi.first_badge = Some((self.file_pos(), text.clone()));
        }
        self.digi.last_head = if count.is_empty() { text } else { format!("{text} | {count}") };
    }

    fn digital_body(&mut self, ui: &mut Ui) {
        if let Some((m, ok)) = &self.digi.note {
            ui.add(egui::Label::new(RichText::new(m).size(12.0).color(if *ok { theme::OK } else { theme::ERROR })).truncate());
        }
        if self.adsb_active() {
            self.adsb_body(ui);
            return;
        }
        if self.gsm_active() {
            self.gsm_body(ui);
            return;
        }
        if self.dab_active() {
            self.dab_body(ui);
            return;
        }
        if self.meteor_shown() {
            self.meteor_body(ui);
            return;
        }
        if self.rds_shown() {
            self.rds_body(ui);
            return;
        }
        if self.sonde_shown().is_some() {
            self.sonde_body(ui);
            return;
        }
        if self.hfdl_shown() {
            self.hfdl_body(ui);
            return;
        }
        if self.vor_shown() {
            self.vor_body(ui);
            return;
        }
        if self.fax_shown() {
            self.fax_body(ui);
            return;
        }
        if self.sstv_shown() {
            self.sstv_body(ui);
            return;
        }
        if self.hf_shown().is_some() {
            self.hf_body(ui);
            return;
        }
        if self.lora_shown() {
            self.lora_body(ui);
            return;
        }
        self.items_body(ui);
    }

    /// The messages, data and positions of the tuned frequency.
    pub(super) fn items_body(&mut self, ui: &mut Ui) {
        match self.digi.layout() {
            BodyLayout::Empty => {
                ui.label(RichText::new("No data decoded on this frequency").weak());
            }
            BodyLayout::Messages => {
                egui::ScrollArea::vertical().id_salt("digital_messages").auto_shrink([false, false]).show(ui, |ui| self.message_list(ui));
            }
            BodyLayout::Positions => self.positions_body(ui),
        }
    }

    /// The receiver position's fields while "Posizione…" is open, else the
    /// note that it is not set.
    pub(super) fn position_line(&mut self, ui: &mut Ui) {
        let mut save_pos = false;
        let mut cancel_pos = false;
        if let Some((lat, lon)) = &mut self.digi.pos_edit {
            ui.horizontal(|ui| {
                ui.set_height(22.0);
                ui.label("Latitude");
                ui.add(egui::TextEdit::singleline(lat).desired_width(80.0).hint_text("45,4642"));
                ui.label("Longitude");
                ui.add(egui::TextEdit::singleline(lon).desired_width(80.0).hint_text("9,1900"));
                save_pos = ui.small_button("Save").clicked();
                cancel_pos = ui.small_button("Cancel").clicked();
            });
            if let Some(e) = &self.digi.pos_error {
                ui.add(egui::Label::new(RichText::new(e).size(12.0).color(theme::WARN)).truncate());
            }
        } else if self.settings.receiver_lat.is_none() {
            ui.label(RichText::new("receiver position not set").size(12.0).weak());
        }
        if save_pos {
            self.save_receiver_position();
        }
        if cancel_pos {
            self.digi.pos_edit = None;
            self.digi.pos_error = None;
        }
    }

    /// The messages of the tuned frequency, newest first.
    fn message_list(&self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 2.0;
        let mut first = true;
        for x in self.digi.view_items().rev() {
            if let Kind::Data { from, to, what, raw, count } = &x.kind {
                if !first {
                    ui.separator();
                }
                first = false;
                // One weak row per sender; the octets of the last on hover.
                let mut line = if from.is_empty() { String::new() } else { format!("from {from} · ") };
                line.push_str(&format!("non-text data ×{count} · last {}", x.clock));
                if !to.is_empty() {
                    line.push_str(&format!(" to {to}"));
                }
                let tip = format!("last: {what}{}", if raw.is_empty() { String::new() } else { format!("\n{raw}") });
                ui.add(egui::Label::new(RichText::new(line).size(12.0).color(theme::AXIS_TEXT)).truncate()).on_hover_text(tip);
                continue;
            }
            let Kind::Message { from, to, text, note, count } = &x.kind else { continue };
            if !first {
                ui.separator();
            }
            first = false;
            let mut head = x.clock.clone();
            // Telemetry: the frame does not say who sends it (polls and
            // answers carry the same address), so no "from".
            if x.system == DataSystem::Tlm.name() {
                head.push_str(&format!(" · {from}"));
            } else {
                match (from.is_empty(), to.is_empty()) {
                    (false, false) => head.push_str(&format!(" · from {from} to {to}")),
                    (false, true) => head.push_str(&format!(" · from {from}")),
                    (true, false) => head.push_str(&format!(" · to {to}")),
                    _ => {}
                }
            }
            if *count > 1 {
                head.push_str(&format!(" · ×{count}"));
            }
            if !note.is_empty() {
                head.push_str(&format!(" · {note}"));
            }
            let head = egui::Label::new(RichText::new(head).size(11.5).color(theme::AXIS_TEXT));
            // Who calls whom is the call itself: never cut.
            ui.add(if x.system == DataSystem::Dsc.name() { head.wrap() } else { head.truncate() });
            ui.add(egui::Label::new(tinted(RichText::new(text).size(13.5), dsc_color(x.system, text))).wrap().selectable(true));
        }
    }

    /// The map's centre: the receiver, or the mean of the stations.
    fn map_centre(&self) -> Option<(f64, f64, bool)> {
        if let (Some(a), Some(o)) = (self.settings.receiver_lat, self.settings.receiver_lon) {
            return Some((a, o, true));
        }
        let (mut n, mut sa, mut so) = (0.0, 0.0, 0.0);
        for x in self.digi.view_items() {
            if let Kind::Station { lat, lon, .. } = &x.kind {
                n += 1.0;
                sa += lat;
                so += lon;
            }
        }
        (n > 0.0).then(|| (sa / n, so / n, false))
    }

    fn positions_body(&mut self, ui: &mut Ui) {
        let avail = ui.available_size();
        let side = avail.y.min(avail.x * 0.42).max(80.0);
        let centre = self.map_centre();
        let mut pick: Option<String> = None;
        ui.horizontal_top(|ui| {
            let left_w = (avail.x - side - 4.0 - 2.0 * ui.spacing().item_spacing.x).max(120.0);
            ui.allocate_ui_with_layout(egui::vec2(left_w, avail.y), Layout::top_down(Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left_w, avail.y));
                self.position_line(ui);
                egui::ScrollArea::vertical().id_salt("digital_stations").auto_shrink([false, false]).show(ui, |ui| {
                    pick = self.station_table(ui, left_w, centre);
                    let c = self.digi.counts();
                    if c.msgs + c.data > 0 {
                        ui.add_space(4.0);
                        ui.separator();
                        self.message_list(ui);
                    }
                });
            });
            ui.add_space(4.0);
            if let Some(p) = self.station_map(ui, side, centre) {
                pick = Some(p);
            }
        });
        if let Some(p) = pick {
            self.digi.selected = if self.digi.selected.as_deref() == Some(p.as_str()) { None } else { Some(p) };
        }
    }

    /// The stations of the tuned frequency, newest report first; returns
    /// the station clicked.
    fn station_table(&self, ui: &mut Ui, width: f32, centre: Option<(f64, f64, bool)>) -> Option<String> {
        const H: f32 = 20.0;
        let cols = [110.0f32, 64.0, 86.0];
        let gap = ui.spacing().item_spacing.x;
        let note_w = (width - cols.iter().sum::<f32>() - 4.0 * gap - 14.0).max(60.0);
        let widths = [cols[0], cols[1], cols[2], note_w];
        let cell = |ui: &mut Ui, w: f32, t: RichText| {
            ui.allocate_ui_with_layout(egui::vec2(w, H), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_size(egui::vec2(w, H));
                ui.set_max_width(w);
                ui.add(egui::Label::new(t).truncate().sense(Sense::click()))
            })
            .inner
        };
        ui.horizontal(|ui| {
            for (w, name) in widths.iter().zip(["Station", "Last", "Distance", "Note"]) {
                cell(ui, *w, RichText::new(name).size(12.0).color(theme::AXIS_TEXT));
            }
        });
        let mut rows: Vec<&Item> = self.digi.view_items().filter(|x| matches!(x.kind, Kind::Station { .. })).collect();
        rows.sort_by_key(|x| std::cmp::Reverse(x.serial));
        let mut picked = None;
        for x in rows {
            let Kind::Station { name, lat, lon, note, reports } = &x.kind else { continue };
            let rect = ui.available_rect_before_wrap();
            let bg = egui::Rect::from_min_size(rect.min, egui::vec2(width - 6.0, H));
            let resp = ui.interact(bg, ui.make_persistent_id(("digital_station", name.as_str())), Sense::click());
            let sel = self.digi.selected.as_deref() == Some(name.as_str());
            if sel {
                ui.painter().rect_filled(bg, 2.0, theme::ACCENT_DIM);
            } else if resp.hovered() {
                ui.painter().rect_filled(bg, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
            }
            let dist = match centre {
                Some((a, o, true)) => {
                    let d = geo::distance_km(a, o, *lat, *lon);
                    format!("{} km {}", fmt::num(d, if d < 10.0 { 1 } else { 0 }), geo::compass(geo::bearing_deg(a, o, *lat, *lon)))
                }
                _ => String::new(),
            };
            let time: String = x.clock.chars().take(5).collect();
            let tip = format!("{name}\nlast report {} · {reports} reports\n{} {}{}", x.clock, fmt::num(*lat, 4), fmt::num(*lon, 4), if note.is_empty() { String::new() } else { format!("\n{note}") });
            let r = ui.horizontal(|ui| {
                let mut r = cell(ui, widths[0], RichText::new(name).size(13.0).strong());
                r |= cell(ui, widths[1], RichText::new(time).size(13.0).monospace());
                r |= cell(ui, widths[2], RichText::new(dist).size(13.0));
                r |= cell(ui, widths[3], tinted(RichText::new(note).size(12.5), dsc_color(x.system, note)));
                r
            });
            if resp.on_hover_text(&tip).clicked() || r.inner.clicked() {
                picked = Some(name.clone());
            }
        }
        picked
    }

    /// The map (painter only): receiver at the centre, north up, three
    /// rings, the stations; under it the scale and "Posizione…". Returns
    /// the station clicked. The automatic scale fits the nearest three
    /// quarters of the stations; the others sit on the outer ring in their
    /// direction, hollow. The wheel changes the scale in 1-2-5 steps, a
    /// double click returns to the automatic one.
    fn station_map(&mut self, ui: &mut Ui, side: f32, centre: Option<(f64, f64, bool)>) -> Option<String> {
        const STRIP: f32 = 22.0;
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(side, side), Sense::click());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 3.0, theme::PLOT_BG);
        let disc = egui::Rect::from_min_size(rect.min, egui::vec2(side, side - STRIP));
        let c = disc.center();
        let radius = (disc.height() * 0.5 - 14.0).max(20.0);
        let stations: Vec<(Item, String, f64, f64)> = self
            .digi
            .view_items()
            .filter_map(|x| match &x.kind {
                Kind::Station { name, lat, lon, .. } => Some((x.clone(), name.clone(), *lat, *lon)),
                _ => None,
            })
            .collect();
        let (ca, co, has_rx) = centre.unwrap_or((0.0, 0.0, false));
        let polar: Vec<(f64, f64)> = stations.iter().map(|s| (geo::distance_km(ca, co, s.2, s.3), geo::bearing_deg(ca, co, s.2, s.3))).collect();
        let dists: Vec<f64> = polar.iter().map(|d| d.0).collect();
        let auto_step = geo::ring_step(geo::fit_distance(&dists));
        // Wheel: away from the user zooms in (smaller rings).
        if resp.hovered() {
            let steps = wheel_steps(ui, &mut self.digi.wheel_acc);
            if steps != 0 {
                let new = geo::step_shift(self.digi.map_step.unwrap_or(auto_step), steps);
                self.digi.map_step = Some(new);
                self.digi.map_log.push(format!("wheel {steps:+}: circles every {} km", fmt::num(new, if new < 1.0 { 1 } else { 0 })));
            }
        }
        if resp.double_clicked() {
            self.digi.map_step = None;
            self.digi.map_log.push("double click: automatic scale".into());
        }
        let step = self.digi.map_step.unwrap_or(auto_step);
        let grid = Stroke::new(1.0, theme::GRID);
        p.line_segment([egui::pos2(c.x, c.y - radius), egui::pos2(c.x, c.y + radius)], grid);
        p.line_segment([egui::pos2(c.x - radius, c.y), egui::pos2(c.x + radius, c.y)], grid);
        for k in 1..=3 {
            p.circle_stroke(c, radius * k as f32 / 3.0, Stroke::new(1.0, Color32::from_rgb(70, 80, 92)));
        }
        p.text(egui::pos2(c.x, c.y - radius - 1.0), egui::Align2::CENTER_BOTTOM, "N", FontId::proportional(11.5), theme::AXIS_TEXT);
        let dec = if step < 1.0 { 1 } else { 0 };
        let scale = format!("{} / {} / {} km", fmt::num(step, dec), fmt::num(2.0 * step, dec), fmt::num(3.0 * step, dec));
        let manual = self.digi.map_step.is_some();
        self.digi.map_scale = format!("{scale} ({})", if manual { "chosen with the wheel" } else { "automatic" });
        let strip_y = rect.bottom() - STRIP * 0.5;
        p.text(egui::pos2(rect.left() + 6.0, strip_y), egui::Align2::LEFT_CENTER, &scale, FontId::proportional(11.5), if manual { theme::ACCENT } else { theme::AXIS_TEXT });
        if has_rx {
            p.circle_filled(c, 3.5, Color32::WHITE);
        }
        let hover = resp.hover_pos();
        let clicked = resp.clicked();
        let mut picked = None;
        let mut tip: Option<String> = None;
        let mut labels: Vec<egui::Rect> = Vec::new();
        // The selected station first: its name always shows.
        let mut order: Vec<usize> = (0..stations.len()).collect();
        order.sort_by_key(|&i| self.digi.selected.as_deref() != Some(stations[i].1.as_str()));
        // Position on the map; beyond the outer ring: on it, flagged.
        let dots: Vec<(egui::Pos2, bool)> = polar
            .iter()
            .map(|(d, b)| {
                let r = (d / (3.0 * step)) as f32 * radius;
                let (s, co_) = (b.to_radians() as f32).sin_cos();
                let out = r > radius + 0.5;
                let r = r.min(radius);
                (c + egui::vec2(s * r, -co_ * r), out)
            })
            .collect();
        // Dots first, names after: a dot never covers a name.
        for &i in &order {
            let sel = self.digi.selected.as_deref() == Some(stations[i].1.as_str());
            let (pos, out) = dots[i];
            let col = if sel { theme::WARN } else { theme::ACCENT };
            if sel {
                p.circle_stroke(pos, 8.0, Stroke::new(2.0, theme::WARN));
            }
            if out {
                p.circle_filled(pos, 4.5, theme::PLOT_BG);
                p.circle_stroke(pos, 4.0, Stroke::new(1.5, col));
            } else {
                p.circle_filled(pos, if sel { 5.0 } else { 4.0 }, col);
            }
        }
        let font = FontId::proportional(11.5);
        for &i in &order {
            let ((x, name, lat, lon), (d, b), (pos, out)) = (&stations[i], &polar[i], dots[i]);
            let sel = self.digi.selected.as_deref() == Some(name.as_str());
            // Names inside the rings (and the selected one), on the side
            // with room; a name over another name or dot is left out (it
            // shows on hover and in the table).
            if !out || sel {
                let w = p.layout_no_wrap(name.clone(), font.clone(), Color32::WHITE).size().x;
                // Clear of the dot (and of the selection ring).
                let gap = if sel { 11.0 } else { 7.0 };
                let (at, align) = if pos.x + gap + w > rect.right() - 2.0 { (pos - egui::vec2(gap, 0.0), egui::Align2::RIGHT_CENTER) } else { (pos + egui::vec2(gap, 0.0), egui::Align2::LEFT_CENTER) };
                let r = align.anchor_size(at, egui::vec2(w, 13.0));
                let over_dot = dots.iter().enumerate().any(|(j, q)| j != i && r.expand(4.0).contains(q.0));
                // A name too long for either side would be cut by the edge:
                // left out like the others.
                let fits = r.left() >= rect.left() + 2.0;
                if fits && (sel || (!over_dot && !labels.iter().any(|l: &egui::Rect| l.intersects(r)))) {
                    labels.push(r);
                    p.text(at, align, name, font.clone(), if sel { theme::WARN } else { theme::READOUT_FG });
                }
            }
            if hover.is_some_and(|h| h.distance(pos) <= 8.0) {
                let Kind::Station { note, reports, .. } = &x.kind else { continue };
                let dist = if has_rx {
                    format!("\n{} km {}", fmt::num(*d, 1), geo::compass(*b))
                } else {
                    format!("\n{} km {} from the centre of the map", fmt::num(*d, 1), geo::compass(*b))
                };
                let beyond = if out { "\nbeyond the outer circle" } else { "" };
                tip = Some(format!(
                    "{name}\nlast report {} · {reports} reports{dist}{beyond}\n{} {}{}",
                    x.clock,
                    fmt::num(*lat, 4),
                    fmt::num(*lon, 4),
                    if note.is_empty() { String::new() } else { format!("\n{note}") }
                ));
                if clicked {
                    picked = Some(name.clone());
                }
            }
        }
        // "Posizione…": the receiver's position, typed by the user.
        let btn = egui::Rect::from_min_size(egui::pos2(rect.right() - 90.0, rect.bottom() - STRIP + 2.0), egui::vec2(86.0, STRIP - 5.0));
        if ui
            .put(btn, egui::Button::new(RichText::new("Position…").size(12.0)))
            .on_hover_text("Receiver position (latitude and longitude in decimal degrees): centre of the map and distances. Stays on this PC.")
            .clicked()
        {
            let f = |v: Option<f64>| v.map(|v| fmt::num(v, 4)).unwrap_or_default();
            self.digi.pos_edit = Some((f(self.settings.receiver_lat), f(self.settings.receiver_lon)));
            self.digi.pos_error = None;
        }
        if let Some(t) = tip {
            self.digi.map_tip = Some(t.replace('\n', " | "));
            resp.on_hover_text(t);
        }
        picked
    }

    fn save_receiver_position(&mut self) {
        let Some((lat, lon)) = &self.digi.pos_edit else { return };
        let p = |s: &str| s.trim().replace(',', ".").parse::<f64>().ok();
        match (p(lat), p(lon)) {
            (None, _) | (_, None) if lat.trim().is_empty() && lon.trim().is_empty() => {
                // Both empty: the position is removed.
                (self.settings.receiver_lat, self.settings.receiver_lon) = (None, None);
                self.digi.pos_log.push("removed".into());
                self.digi.pos_edit = None;
                self.digi.pos_error = None;
            }
            (Some(a), Some(o)) if config::valid_position(a, o) => {
                (self.settings.receiver_lat, self.settings.receiver_lon) = (Some(a), Some(o));
                self.digi.pos_log.push(format!("accepted {a}, {o} (would be saved)"));
                self.digi.pos_edit = None;
                self.digi.pos_error = None;
            }
            _ => {
                self.digi.pos_log.push(format!("refused «{}», «{}»", lat.trim(), lon.trim()));
                self.digi.pos_error = Some("latitude from -90 to 90, longitude from -180 to 180 (e.g. 45.4642 and 9.19)".into());
            }
        }
    }

    /// "Esporta": the tuned frequency's items as CSV (`;`, decimal comma,
    /// UTF-8 with BOM), in the same folder as the scan's export.
    pub(super) fn export_items(&mut self) {
        let dir = if self.automated {
            // Automated runs write only where --export-dir says.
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
        let base = format!("data_{}MHz", fmt::num(self.tuning.vfo / 1e6, 4));
        let mut path = dir.join(format!("{base}.csv"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.csv"));
            k += 1;
        }
        let mut out = String::from("\u{feff}time;system;frequency_MHz;type;from;to;text;note;latitude;longitude;repeats_or_reports\r\n");
        for x in self.digi.view_items() {
            let f = fmt::num_csv(x.freq_hz / 1e6, 6);
            let line = match &x.kind {
                Kind::Message { from, to, text, note, count } => {
                    format!("{};{};{f};message;{};{};{};{};;;{count}", x.clock, x.system, csv_field(from), csv_field(to), csv_field(text), csv_field(note))
                }
                Kind::Data { from, to, what, raw, count } => {
                    format!("{};{};{f};data;{};{};{};{};;;{count}", x.clock, x.system, csv_field(from), csv_field(to), csv_field(raw), csv_field(what))
                }
                Kind::Station { name, lat, lon, note, reports } => format!(
                    "{};{};{f};position;{};;;{};{};{};{reports}",
                    x.clock,
                    x.system,
                    csv_field(name),
                    csv_field(note),
                    fmt::num_csv(*lat, 6),
                    fmt::num_csv(*lon, 6)
                ),
            };
            out.push_str(&line);
            out.push_str("\r\n");
        }
        let r = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, out));
        self.digi.note = Some(match r {
            Ok(()) => (format!("CSV saved in {}", path.display()), true),
            Err(e) => (format!("CSV not saved: {e}"), false),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsc_colours() {
        let line = "DSC 6312 kHz: DISTRESS from ship 235000111 (United Kingdom): grounding";
        assert_eq!(dsc_color("DSC", line), Some(theme::ERROR));
        assert_eq!(dsc_color("DSC", "6312 kHz: DISTRESS relay: ship not identified: sinking"), Some(theme::ERROR));
        assert_eq!(dsc_color("DSC", "6312 kHz: urgency, call: radiotelephony, on 6215 kHz"), Some(theme::WARN));
        assert_eq!(dsc_color("DSC", "6312 kHz: safety, test"), None);
        assert_eq!(dsc_color("DSC", "DISTRESS, grounding, 13:42 UTC"), Some(theme::ERROR));
        // Another system's text is never coloured.
        assert_eq!(dsc_color("APRS", line), None);
    }

    #[test]
    fn non_text_data_is_one_row_per_sender() {
        let data = |from: &str, to: &str, raw: &str| ItemKind::Data { from: from.into(), to: to.into(), what: "data, not text (scheme 1)".into(), raw: raw.into() };
        let mut p = DigiPanel {
            incoming: vec![
                item(460.825e6, 0.0, data("6999999", "6001", "02 01")),
                item(460.825e6, 1.0, m("ciao")),
                item(460.825e6, 2.0, data("6999999", "6002", "02 02")),
                item(460.825e6, 3.0, data("7000", "6002", "02 03")),
                item(460.825e6, 400.0, data("6999999", "6003", "02 04")),
            ],
            ..Default::default()
        };
        p.ingest();
        p.update_view(460.825e6);
        assert_eq!(p.counts(), Counts { msgs: 1, data: 4, ..Default::default() });
        assert_eq!(p.count_text(), "1 message · 4 data");
        assert_eq!(p.view.len(), 3);
        // The sender's row holds the last one and is the newest.
        let last = p.view_items().last().unwrap();
        assert!(matches!(&last.kind, Kind::Data { to, raw, count: 3, .. } if to == "6003" && raw == "02 04"));
        assert_eq!(p.layout(), BodyLayout::Messages);
    }

    fn item(f: f64, t: f64, kind: ItemKind) -> DataItem {
        DataItem { clock: "12:00:00".into(), unix_s: t, freq_hz: f, system: "TETRA", kind }
    }

    fn m(text: &str) -> ItemKind {
        ItemKind::Message { from: "5012".into(), to: "5001".into(), text: text.into(), note: "" }
    }

    #[test]
    fn repeats_collapse_and_stations_update_in_place() {
        let mut p = DigiPanel { incoming: vec![item(460.825e6, 0.0, m("a")), item(460.825e6, 30.0, m("a")), item(460.8255e6, 50.0, m("a")), item(460.825e6, 200.0, m("a")), item(460.825e6, 201.0, m("b"))], ..Default::default() };
        p.ingest();
        p.update_view(460.825e6);
        // a x3 (within 60 s of each other), a again after 150 s, b.
        assert_eq!(p.counts(), Counts { msgs: 5, ..Default::default() });
        assert_eq!(p.view.len(), 3);
        assert_eq!(p.count_text(), "5 messages");
        let pos = |lat: f64| ItemKind::Position { station: "IQ2XX-9".into(), lat, lon: 9.0, note: String::new() };
        p.incoming = vec![item(144.8e6, 0.0, pos(45.0)), item(144.8e6, 10.0, pos(45.1))];
        p.ingest();
        p.update_view(144.8e6);
        assert_eq!(p.counts(), Counts { stations: 1, reports: 2, ..Default::default() });
        assert_eq!(p.count_text(), "1 station · 2 reports");
        assert_eq!(p.layout(), BodyLayout::Positions);
        // Back on the first frequency: its items are still there.
        p.update_view(460.825e6);
        assert_eq!(p.layout(), BodyLayout::Messages);
        assert_eq!(p.counts().msgs, 5);
        p.update_view(100e6);
        assert_eq!(p.layout(), BodyLayout::Empty);
        // A DMR radio named again once its alias arrives keeps its row.
        let radio = |name: &str| ItemKind::Position { station: name.into(), lat: 45.0, lon: 9.0, note: String::new() };
        p.incoming = vec![item(172.7e6, 0.0, radio("radio 2221234")), item(172.7e6, 5.0, radio("radio 2221234 · U. TRAF"))];
        p.ingest();
        p.update_view(172.7e6);
        assert_eq!(p.counts(), Counts { stations: 1, reports: 2, ..Default::default() });
        // "Clear" empties this frequency only.
        p.clear_frequency(172.7e6);
        assert_eq!(p.counts(), Counts::default());
        p.update_view(460.825e6);
        assert_eq!(p.counts().msgs, 5);
        // Cap.
        p.add_test_items(ITEMS_KEEP + 10);
        assert_eq!(p.item_count(), ITEMS_KEEP);
    }
}
