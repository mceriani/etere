//! What an FM station says of itself (RDS) in the "Digital" panel, in WFM:
//! header with the chip "RDS", the station's name and programme type, on the
//! right the share of valid data; body, opened only by the user's button,
//! one row per thing the station really sends. A click on one of the other
//! frequencies tunes there, in the same mode.

use std::collections::VecDeque;

use eframe::egui::{self, text::LayoutJob, Color32, FontId, RichText, TextFormat, Ui};
use etere_dsp::rds::{tables, RdsState};
use etere_dsp::Mode;

use super::digipanel::{csv_field, Head};
use super::{theme, EtereApp};
use crate::engine::digital::DigitalSetting;
use crate::source::SourceKind;

const CHIP: Color32 = Color32::from_rgb(28, 93, 88);
/// The title on air (the yellow of the drawing).
pub(super) const TITLE_YELLOW: Color32 = Color32::from_rgb(240, 200, 90);
/// Width of the labels' column.
const LABEL_W: f32 = 118.0;
/// Blocks the share of valid data is taken over (45.7 a second: 5 s).
const SHARE_BLOCKS: u64 = 228;

/// The window's copy of the decoder's state.
#[derive(Default)]
pub struct RdsUi {
    state: Option<RdsState>,
    engine_id: usize,
    /// (valid, all) blocks at a few moments of the last seconds.
    counts: VecDeque<(u64, u64)>,
    /// Test runs: frequencies clicked, what was saved.
    log: Vec<String>,
}

impl RdsUi {
    pub fn state(&self) -> Option<&RdsState> {
        self.state.as_ref()
    }

    fn count(&mut self, good: u64, total: u64) {
        if self.counts.back().is_some_and(|b| total < b.1) {
            self.counts.clear();
        }
        if self.counts.back().is_none_or(|b| total > b.1) {
            self.counts.push_back((good, total));
        }
        while self.counts.get(1).is_some_and(|c| total - c.1 >= SHARE_BLOCKS) {
            self.counts.pop_front();
        }
    }

    /// Percentage of valid blocks in the last seconds.
    fn share(&self) -> Option<u64> {
        let (a, b) = (self.counts.front()?, self.counts.back()?);
        let n = b.1 - a.1;
        // Fewer than a second of them say nothing yet.
        (n >= 45).then(|| (100 * b.0.saturating_sub(a.0) / n).min(100))
    }
}

/// "Pop Music" of the standard as the window writes it: "Pop music".
pub(super) fn sentence_case(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_string() + &c.as_str().to_lowercase()).unwrap_or_default()
}

/// One row of the body.
#[derive(Clone, Debug, Default, PartialEq)]
struct Row {
    label: &'static str,
    /// The value, and what follows it in grey (joined with " · ").
    value: String,
    weak: Vec<String>,
    /// Other frequencies, kHz: buttons.
    khz: Vec<u32>,
}

impl Row {
    fn plain(&self) -> String {
        let f = self.khz.iter().map(|k| mhz(*k)).collect::<Vec<_>>().join(" ");
        let v = [&self.value, &f].into_iter().filter(|s| !s.is_empty()).chain(&self.weak).cloned().collect::<Vec<_>>();
        format!("{}: {}", self.label, v.join(" · "))
    }
}

fn mhz(khz: u32) -> String {
    format!("{:.1}", khz as f64 / 1e3)
}

/// "24 December 2026, 15:02".
fn clock_text(c: &tables::StationClock) -> String {
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let (y, m, d, h, mi) = c.local();
    format!("{d} {} {y}, {h:02}:{mi:02}", MONTHS.get((m as usize).wrapping_sub(1)).copied().unwrap_or_default())
}

/// "1 minute behind this computer".
fn ahead_text(min: i32, recording: bool) -> String {
    let whose = if recording { "the recording's clock" } else { "this computer" };
    let n = min.unsigned_abs();
    let one = |n: u32, w: &str| format!("{n} {w}{}", if n == 1 { "" } else { "s" });
    let how = match (n / 60, n % 60) {
        (0, m) => one(m, "minute"),
        (h, _) if h >= 48 => one(h / 24, "day"),
        (h, 0) => one(h, "hour"),
        (h, m) => format!("{} {}", one(h, "hour"), one(m, "minute")),
    };
    match min {
        0 => format!("same as {whose}"),
        1.. => format!("{how} ahead of {whose}"),
        _ => format!("{how} behind {whose}"),
    }
}

/// The rows of the body: only what the station sends.
fn rows(r: &RdsState, recording: bool) -> Vec<Row> {
    let mut v = Vec::new();
    let mut add = |label: &'static str, value: String, weak: Vec<String>, khz: Vec<u32>| v.push(Row { label, value, weak, khz });
    let a = &r.on_air;
    if !a.title.is_empty() || !a.artist.is_empty() {
        let artist = Some(a.artist.clone()).filter(|s| !s.is_empty());
        add("Now playing", a.title.clone(), artist.into_iter().collect(), Vec::new());
    }
    if !r.text.trim().is_empty() {
        add("Text", r.text.trim().to_string(), Vec::new(), Vec::new());
    }
    let mut kind = tables::pty_name(r.pty).map(sentence_case).unwrap_or_default();
    if !r.type_name.is_empty() {
        kind = if kind.is_empty() { r.type_name.clone() } else { format!("{kind} ({})", r.type_name) };
    }
    let traffic = (r.traffic == Some(true)).then(|| format!("Traffic news: yes, {}", if r.announcement { "on now" } else { "not now" }));
    if !kind.is_empty() || traffic.is_some() {
        add("Programme type", kind, traffic.into_iter().collect(), Vec::new());
    }
    if let Some(c) = &r.clock {
        add("Station clock", clock_text(c), r.clock_ahead_min.map(|m| ahead_text(m, recording)).into_iter().collect(), Vec::new());
    }
    if !r.other_khz.is_empty() {
        add("Also on", String::new(), vec!["MHz".into(), "click to tune".into()], r.other_khz.clone());
    }
    if let Some(pi) = r.pi {
        let sound = r.stereo.map(|s| if s { "stereo" } else { "mono" }.to_string());
        let weak = [Some(format!("{pi:04X}")), r.country.map(str::to_string), sound];
        add("Station code", String::new(), weak.into_iter().flatten().collect(), Vec::new());
    }
    v
}

/// The CSV: one line per thing said (`;`, decimal comma, UTF-8 with BOM).
fn export_csv(r: &RdsState, vfo_hz: f64, when: &str) -> String {
    let num = |mhz: f64, n: usize| format!("{mhz:.n$}").replace('.', ",");
    let mut out = format!("\u{feff}# RDS at {} MHz, exported {when}\r\nitem;value\r\n", num(vfo_hz / 1e6, 4));
    let mut line = |k: &str, v: &str| {
        if !v.trim().is_empty() {
            out.push_str(&format!("{};{}\r\n", csv_field(k), csv_field(v.trim())));
        }
    };
    line("station name", r.ps.as_deref().unwrap_or_default());
    line("station code", &r.pi.map(|p| format!("{p:04X}")).unwrap_or_default());
    line("country", r.country.unwrap_or_default());
    line("programme type", &tables::pty_name(r.pty).map(sentence_case).unwrap_or_default());
    line("programme type name", &r.type_name);
    line("title", &r.on_air.title);
    line("artist", &r.on_air.artist);
    for (code, text) in &r.on_air.tags {
        line(&etere_dsp::plus::tag_name(*code).map_or_else(|| format!("content type {code}"), str::to_lowercase), text);
    }
    line("text", &r.text);
    let yes = |b: Option<bool>| b.map_or("", |b| if b { "yes" } else { "no" });
    line("traffic news", yes(r.traffic));
    line("traffic announcement now", yes(r.traffic.map(|_| r.announcement)));
    line("stereo", yes(r.stereo));
    if let Some(c) = &r.clock {
        line("station clock", &c.label());
    }
    line("clock ahead, minutes", &r.clock_ahead_min.map(|m| m.to_string()).unwrap_or_default());
    for k in &r.other_khz {
        line("also on, MHz", &num(*k as f64 / 1e3, 1));
    }
    out
}

impl EtereApp {
    /// Every frame: the engine's state, copied only when something changed
    /// (the clock and the block counts always go on).
    pub(super) fn poll_rds(&mut self) {
        let wfm = self.mode() == Mode::Wfm;
        let u = &mut self.rds;
        let Some(e) = self.engine.as_ref().filter(|_| wfm) else {
            u.state = None;
            u.counts.clear();
            return;
        };
        let id = std::sync::Arc::as_ptr(&e.shared) as usize;
        let slot = e.shared.rds.lock().unwrap_or_else(|p| p.into_inner());
        match (slot.as_ref(), u.state.as_mut()) {
            (None, _) => {
                u.state = None;
                u.counts.clear();
            }
            (Some(s), Some(o)) if u.engine_id == id && o.generation == s.generation => {
                (o.good_blocks, o.total_blocks, o.clock, o.clock_ahead_min) = (s.good_blocks, s.total_blocks, s.clock, s.clock_ahead_min);
            }
            (Some(s), _) => u.state = Some(s.clone()),
        }
        u.engine_id = id;
        if let Some((g, t)) = u.state.as_ref().map(|s| (s.good_blocks, s.total_blocks)) {
            u.count(g, t);
        }
    }

    /// The panel is of the FM station: WFM, and it has said who it is.
    pub(super) fn rds_shown(&self) -> bool {
        self.mode() == Mode::Wfm
            && self.settings.digital() != DigitalSetting::Off
            && !self.scan.running()
            && self.engine.as_ref().is_some_and(|e| e.shared.state() == crate::engine::RunState::Running)
            && self.rds.state.as_ref().is_some_and(|r| r.pi.is_some())
    }

    pub(super) fn rds_head(&self) -> Option<Head> {
        let r = self.rds.state.as_ref().filter(|_| self.rds_shown())?;
        let name = r.ps.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let name = name.unwrap_or_else(|| format!("station {:04X}", r.pi.unwrap_or(0)));
        let kind = tables::pty_name(r.pty).map(sentence_case).unwrap_or_default();
        let fmt = |c| TextFormat { font_id: FontId::proportional(14.0), color: c, ..Default::default() };
        let mut short = LayoutJob::default();
        short.append(&name, 0.0, fmt(theme::READOUT_FG));
        let mut job = short.clone();
        let mut plain = vec![name];
        if !kind.is_empty() {
            job.append(&kind, 12.0, fmt(theme::AXIS_TEXT));
            plain.push(kind);
        }
        Some(Head::Badge { name: "RDS", fill: CHIP, job, plain, short: Some(short) })
    }

    /// "data 97 % valid", and whether that is good.
    pub(super) fn rds_count(&self) -> (String, bool) {
        self.rds.share().map_or((String::new(), false), |p| (format!("data {p} % valid"), p >= 80))
    }

    pub(super) fn rds_body(&mut self, ui: &mut Ui) {
        let recording = self.source_kind == SourceKind::File;
        let Some(rows) = self.rds.state.as_ref().map(|r| rows(r, recording)) else { return };
        let tuned = (self.tuning.vfo / 1e5).round() as u32 * 100;
        let mut go = None;
        ui.add_space(4.0);
        egui::ScrollArea::vertical().id_salt("rds_rows").auto_shrink([false, false]).show(ui, |ui| {
            for r in &rows {
                ui.horizontal_top(|ui| {
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(LABEL_W, 20.0), egui::Sense::hover());
                    ui.painter().text(rect.left_top() + egui::vec2(0.0, 1.0), egui::Align2::LEFT_TOP, r.label, FontId::proportional(13.0), theme::AXIS_TEXT);
                    if !r.khz.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                            for &k in &r.khz {
                                let mut b = egui::Button::new(RichText::new(mhz(k)).size(13.0)).small().min_size(egui::vec2(44.0, 20.0));
                                if k == tuned {
                                    b = b.fill(theme::ACCENT_DIM);
                                }
                                if ui.add(b).on_hover_text(format!("Tune to {} MHz", mhz(k))).clicked() {
                                    go = Some(k);
                                }
                            }
                            ui.add(egui::Label::new(RichText::new(r.weak.join(" · ")).size(13.0).color(theme::AXIS_TEXT)).extend());
                        });
                        return;
                    }
                    let fmt = |c| TextFormat { font_id: FontId::proportional(13.0), color: c, ..Default::default() };
                    let mut job = LayoutJob::default();
                    job.append(&r.value, 0.0, fmt(if r.label == "Now playing" { TITLE_YELLOW } else { theme::READOUT_FG }));
                    let weak = r.weak.join(" · ");
                    if !weak.is_empty() {
                        job.append(&if r.value.is_empty() { weak } else { format!(" · {weak}") }, 0.0, fmt(theme::AXIS_TEXT));
                    }
                    ui.add(egui::Label::new(job).wrap().selectable(true));
                });
            }
        });
        if let Some(k) = go {
            self.rds.log.push(format!("click on {} MHz", mhz(k)));
            self.cancel_auto("tuning changed by hand");
            self.tune(k as f64 * 1e3);
        }
    }

    /// "Export": what the station says, as CSV in the folder of the others.
    pub(super) fn rds_export(&mut self) {
        let Some(r) = &self.rds.state else { return };
        let (y, mo, d, h, mi, _) = crate::recorder::local_time();
        let csv = export_csv(r, self.tuning.vfo, &format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}"));
        let note = self.write_export(&format!("rds_{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}"), "csv", csv.as_bytes(), "CSV");
        self.rds.log.push(note);
    }

    /// Writes a file of the panel in the exports folder (test runs: only with
    /// `--export-dir`), never over another; says how it went in the panel and
    /// returns that text.
    pub(super) fn write_export(&mut self, base: &str, ext: &str, data: &[u8], what: &str) -> String {
        let dir = match (&self.digi.export_dir, self.automated) {
            (Some(d), true) => d.clone(),
            (None, true) => {
                let m = "automatic test: no file (needs --export-dir)".to_string();
                self.digi.note = Some((m.clone(), false));
                return m;
            }
            _ => dirs::document_dir().unwrap_or_else(std::env::temp_dir).join("Etere"),
        };
        let mut path = dir.join(format!("{base}.{ext}"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.{ext}"));
            k += 1;
        }
        let (m, ok) = match std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, data)) {
            Ok(()) => (format!("{what} saved in {}", path.display()), true),
            Err(e) => (format!("{what} not saved: {e}"), false),
        };
        self.digi.note = Some((m.clone(), ok));
        m
    }

    /// Test runs: the rows shown and what was clicked.
    pub(super) fn rds_test_report(&self) -> String {
        let mut out = format!("RDS panel: {}", if self.rds_shown() { "shown" } else { "not shown" });
        if let Some(r) = self.rds.state.as_ref().filter(|_| self.rds_shown()) {
            for row in rows(r, self.source_kind == SourceKind::File) {
                out.push_str(&format!("\nRDS row: {}", row.plain()));
            }
        }
        if !self.rds.log.is_empty() {
            out.push_str(&format!("\nRDS actions: {}; mode {:?}, VFO {:.4} MHz", self.rds.log.join("; "), self.mode(), self.tuning.vfo / 1e6));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::plus::OnAir;

    fn state() -> RdsState {
        RdsState {
            pi: Some(0x5ABC),
            ps: Some("ALFA FM ".into()),
            text: "Now on air: Example Artist - Example Song".into(),
            pty: 10,
            traffic: Some(true),
            stereo: Some(true),
            other_khz: vec![92_200, 95_300],
            country: Some("Italy"),
            on_air: OnAir { title: "Example Song".into(), artist: "Example Artist".into(), tags: vec![(31, "Alfa FM".into())] },
            // 2026-12-24 14:02 UTC, one hour ahead.
            clock: Some(tables::StationClock { utc_min: (61_398 - tables::MJD_1970) * 1440 + 842, offset_half_h: 2, age_s: 10.0 }),
            clock_ahead_min: Some(-1),
            ..Default::default()
        }
    }

    fn plain(r: &RdsState) -> Vec<String> {
        rows(r, false).iter().map(Row::plain).collect()
    }

    #[test]
    fn rows_as_in_the_drawing() {
        let mut r = state();
        let want = [
            "Now playing: Example Song · Example Artist",
            "Text: Now on air: Example Artist - Example Song",
            "Programme type: Pop music · Traffic news: yes, not now",
            "Station clock: 24 December 2026, 15:02 · 1 minute behind this computer",
            "Also on: 92.2 95.3 · MHz · click to tune",
            "Station code: 5ABC · Italy · stereo",
        ];
        assert_eq!(plain(&r), want);
        r.announcement = true;
        r.type_name = "TOP HITS".into();
        r.stereo = Some(false);
        let p = plain(&r);
        assert_eq!(p[2], "Programme type: Pop music (TOP HITS) · Traffic news: yes, on now");
        assert_eq!(p[5], "Station code: 5ABC · Italy · mono");
    }

    #[test]
    fn only_what_the_station_sends() {
        let r = RdsState { pi: Some(0x5DEF), traffic: Some(false), ..Default::default() };
        assert_eq!(plain(&r), ["Station code: 5DEF"]);
        let r = RdsState { pi: Some(0x5DEF), on_air: OnAir { artist: "Example Artist".into(), ..Default::default() }, ..Default::default() };
        assert_eq!(plain(&r)[0], "Now playing: Example Artist");
    }

    #[test]
    fn clock_differences() {
        assert_eq!(ahead_text(0, false), "same as this computer");
        assert_eq!(ahead_text(3, true), "3 minutes ahead of the recording's clock");
        assert_eq!(ahead_text(-60, false), "1 hour behind this computer");
        assert_eq!(ahead_text(-125, false), "2 hours 5 minutes behind this computer");
        assert_eq!(ahead_text(3 * 1440, false), "3 days ahead of this computer");
    }

    #[test]
    fn share_of_the_last_seconds() {
        let mut u = RdsUi::default();
        u.count(0, 0);
        u.count(20, 30);
        assert_eq!(u.share(), None);
        for k in 1..=20u64 {
            u.count(20 + 23 * k, 30 + 23 * k);
        }
        assert_eq!(u.share(), Some(100), "the start is forgotten");
        for k in 1..=20u64 {
            u.count(480, 490 + 23 * k);
        }
        assert_eq!(u.share(), Some(0));
        // Another station: the counts start again.
        u.count(5, 10);
        assert_eq!(u.share(), None);
    }

    #[test]
    fn export() {
        let csv = export_csv(&state(), 97.3e6, "2026-12-24 15:03");
        let l: Vec<&str> = csv.split("\r\n").collect();
        assert_eq!(l[0], "\u{feff}# RDS at 97,3000 MHz, exported 2026-12-24 15:03");
        assert_eq!(l[1..5], ["item;value", "station name;ALFA FM", "station code;5ABC", "country;Italy"]);
        assert!(l.contains(&"station;Alfa FM") && l.contains(&"title;Example Song") && l.contains(&"also on, MHz;95,3"));
        assert!(l.contains(&"clock ahead, minutes;-1") && !l.iter().any(|x| x.starts_with("programme type name")));
    }
}
