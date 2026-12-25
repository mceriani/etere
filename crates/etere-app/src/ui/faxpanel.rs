//! Weather faxes in the picture panel (see `engine::fax` and `sstvpanel`,
//! whose buttons serve both).
//!
//! Header: chip "FAX" and "Weather fax 120 · receiving · line 712" / "… ·
//! complete" / "… · top missing" / "… · to line 120". Body: the large chart
//! as wide as the thumbnails leave, scrolled up and down; while it arrives
//! the view follows the newest lines, unless the user scrolled up, until
//! they scroll back to the bottom. On the right the earlier charts, newest
//! first; below, a line of details.
//!
//! Textures: half the points and half the lines ([`TEX_W`] wide), in tiles
//! of [`TILE_LINES`] lines; only the new rows go to the graphics card, at
//! most four times a second and only while the chart is shown.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, text::LayoutJob, Color32, ColorImage, FontId, Layout, RichText, Sense, Stroke, TextFormat, TextureHandle, TextureOptions, Ui};
use etere_dsp::fax::{FaxInfo, Start, NAME, WIDTH};

use super::digipanel::Head;
use super::{theme, EtereApp};
use crate::engine::digital::{DigitalSetting, DigitalShared};
use crate::engine::fax::{self as ef, KeptFax};
use crate::engine::sstv as es;

const UPLOAD: Duration = Duration::from_millis(250);
const CHIP_FILL: Color32 = Color32::from_rgb(112, 74, 20);
/// Points and lines are halved for the screen.
const HALF: usize = 2;
const TEX_W: usize = WIDTH / HALF;
const TILE_LINES: usize = 1024;
const TILE_ROWS: usize = TILE_LINES / HALF;
/// Thumbnails: one point in this many each way.
const THUMB: usize = 8;

/// What the window knows of the chart in progress (its points stay with the
/// engine).
struct Live {
    info: FaxInfo,
    started: String,
    stamp: String,
}

/// The chart shown large, as textures.
#[derive(Default)]
struct Big {
    /// Start of the chart they belong to, and whether it was in progress.
    of: Option<(String, bool)>,
    tiles: Vec<TextureHandle>,
    rows: usize,
    redrawn: u64,
    uploaded: Option<Instant>,
}

impl Big {
    /// The rows of `grey` not in the textures yet.
    fn upload(&mut self, grey: &[u8], ctx: &egui::Context) {
        let rows = grey.len() / WIDTH / HALF;
        while self.rows < rows {
            let (tile, y) = (self.rows / TILE_ROWS, self.rows % TILE_ROWS);
            if tile == self.tiles.len() {
                self.tiles.push(ctx.load_texture(format!("fax_{tile}"), ColorImage::filled([TEX_W, TILE_ROWS], Color32::BLACK), TextureOptions::LINEAR));
            }
            let n = (TILE_ROWS - y).min(rows - self.rows);
            self.tiles[tile].set_partial([0, y], reduced(grey, HALF, self.rows, n), TextureOptions::LINEAR);
            self.rows += n;
        }
        self.tiles.truncate(rows.div_ceil(TILE_ROWS));
    }
}

#[derive(Default)]
pub struct FaxUi {
    live: Option<Live>,
    /// Newest last.
    done: Vec<KeptFax>,
    engine_id: usize,
    seq: u64,
    /// The kept chart shown large (none: the one in progress, else the
    /// newest).
    large: Option<u64>,
    big: Big,
    thumbs: HashMap<u64, TextureHandle>,
    show_done: bool,
    /// Test runs: what was shown.
    save_log: Vec<String>,
    thumbs_shown: Vec<String>,
    foot_shown: String,
    view_shown: String,
}

/// "complete" / "top missing" / "to line 120".
fn state_text(i: &FaxInfo) -> (String, Color32) {
    match (i.start, i.complete) {
        (Start::Start, true) => ("complete".into(), theme::OK),
        (Start::Late, _) => ("top missing".into(), theme::AXIS_TEXT),
        (Start::Start, false) => (format!("to line {}", i.lines), theme::AXIS_TEXT),
    }
}

/// The details under the large chart.
fn foot(i: &FaxInfo, started: &str) -> String {
    let mut p = vec![NAME.to_string(), format!("{WIDTH} points per line")];
    if !started.is_empty() {
        p.push(format!("started {started}"));
    }
    p.push(if i.tuning_hz.abs() >= 3.0 { format!("tuning error {} corrected", es::signed_hz(i.tuning_hz)) } else { "tuned correctly".into() });
    p.push(if i.aligned { "lines aligned" } else { "lines not aligned" }.into());
    // From three points over the chart on it could be seen.
    if i.clock_ppm.abs() * 1e-6 * (WIDTH * i.lines) as f64 >= 3.0 {
        p.push("slant corrected".into());
    }
    p.push(format!("signal {}", if i.weak { "weak" } else { "good" }));
    p.join(" \u{b7} ")
}

/// `rows` rows from `row` on of the chart reduced `k` times both ways.
fn reduced(grey: &[u8], k: usize, row: usize, rows: usize) -> ColorImage {
    let w = WIDTH / k;
    let mut px = Vec::with_capacity(w * rows);
    let n = (k * k) as u32;
    for r in row..row + rows {
        for c in 0..w {
            let s: u32 = (0..k).map(|l| grey[(r * k + l) * WIDTH + c * k..][..k].iter().map(|&v| v as u32).sum::<u32>()).sum();
            px.push(Color32::from_gray(((s + n / 2) / n) as u8));
        }
    }
    ColorImage::new([w, rows], px)
}

fn hhmm(t: &str) -> &str {
    t.get(..5).unwrap_or(t)
}

impl EtereApp {
    /// The weather fax holds the panel, or is forced and running.
    pub(super) fn fax_shown(&self) -> bool {
        if self.adsb_active() || self.gsm_active() {
            return false;
        }
        self.right.digital.as_ref().filter(|r| r.system.is_none() && !r.nxdn && !r.dstar && !r.ysf && !r.dpmr && !r.p25).is_some_and(|r| r.fax.holds || (r.fax.running && self.settings.digital() == DigitalSetting::Fax))
    }

    /// Every frame: the engine's charts when they changed.
    pub(super) fn poll_fax(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.digital;
        let id = Arc::as_ptr(sh) as usize;
        let log = sh.fax.lock().unwrap_or_else(|p| p.into_inner());
        let s = &mut self.fax;
        if id == s.engine_id && log.seq == s.seq {
            return;
        }
        s.live = log.live.as_ref().map(|l| Live { info: l.info.clone(), started: l.started.clone(), stamp: l.stamp.clone() });
        s.done = log.done.iter().cloned().collect();
        (s.engine_id, s.seq) = (id, log.seq);
        drop(log);
        let done = &s.done;
        s.thumbs.retain(|k, _| done.iter().any(|d| d.id == *k));
        s.large = s.large.filter(|k| done.iter().any(|d| d.id == *k));
        if s.live.is_none() && s.done.is_empty() {
            s.big = Big::default();
        }
    }

    /// The kept chart shown large (none: the one in progress, or nothing).
    fn fax_kept_large(&self) -> Option<&KeptFax> {
        let s = &self.fax;
        match s.large {
            Some(k) => s.done.iter().find(|d| d.id == k),
            None if s.live.is_some() => None,
            None => s.done.last(),
        }
    }

    pub(super) fn fax_head(&self, ui: &Ui) -> Head {
        let mut job = LayoutJob::default();
        let mut plain = Vec::new();
        let text_c = ui.visuals().text_color();
        let mut add = |t: String, c: Color32| {
            let lead = if plain.is_empty() { 0.0 } else { 4.0 };
            job.append(&if plain.is_empty() { t.clone() } else { format!("\u{b7} {t}") }, lead, TextFormat { font_id: FontId::proportional(14.0), color: c, ..Default::default() });
            plain.push(t);
        };
        match (self.fax_kept_large(), &self.fax.live) {
            (Some(p), _) => {
                add(NAME.into(), text_c);
                let (t, c) = state_text(&p.info);
                add(t, c);
            }
            (None, Some(l)) => {
                add(NAME.into(), text_c);
                add("receiving".into(), theme::OK);
                add(format!("line {}", l.info.lines), text_c);
            }
            (None, None) => add("waiting for a chart".into(), theme::AXIS_TEXT),
        }
        Head::Badge { name: "FAX", fill: CHIP_FILL, job, plain, short: None }
    }

    pub(super) fn fax_count(&self) -> usize {
        self.fax.done.len()
    }

    pub(super) fn fax_has_pictures(&self) -> bool {
        !self.fax.done.is_empty() || self.fax.live.is_some()
    }

    /// "Clear": the kept charts go (one in progress goes on).
    pub(super) fn fax_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.digital.clear_sstv();
        }
        self.digi.clear_log.push(format!("Weather fax: {} pictures removed", self.fax.done.len()));
        self.fax.done.clear();
        self.fax.thumbs.clear();
        self.fax.large = None;
    }

    /// "Save image": the chart shown large, all its points, as a grey PNG
    /// `fax_<date>_<time>.png`, never over an existing file.
    pub(super) fn fax_save(&mut self) {
        let (lines, grey, stamp) = match self.fax_kept_large() {
            Some(p) => (p.info.lines, p.grey.clone(), p.stamp.clone()),
            None => {
                let Some(e) = &self.engine else { return };
                let log = e.shared.digital.fax.lock().unwrap_or_else(|p| p.into_inner());
                let Some(l) = &log.live else { return };
                (l.grey.len() / WIDTH, Arc::new(l.grey.clone()), l.stamp.clone())
            }
        };
        if lines == 0 {
            return;
        }
        let Some((path, dir)) = self.picture_path(&format!("fax_{stamp}")) else {
            self.fax.save_log.push("automatic test: no file (needs --export-dir)".into());
            return;
        };
        let r = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|_| ef::write_png(&path, lines, &grey));
        let (m, ok) = match r {
            Ok(()) => (format!("Saved {}", path.display()), true),
            Err(e) => (format!("Image not saved: {e}"), false),
        };
        self.fax.save_log.push(m.clone());
        self.digi.note = Some((m, ok));
    }

    /// The textures of the chart shown large brought up to date; how many
    /// texture rows they show.
    fn fax_big(&mut self, ctx: &egui::Context) -> usize {
        let kept = self.fax_kept_large().map(|p| (p.stamp.clone(), p.grey.clone()));
        let shared: Option<Arc<DigitalShared>> = self.engine.as_ref().map(|e| e.shared.digital.clone());
        let s = &mut self.fax;
        let of = match (&kept, &s.live) {
            (Some((stamp, _)), _) => (stamp.clone(), false),
            (None, Some(l)) => (l.stamp.clone(), true),
            _ => return 0,
        };
        let b = &mut s.big;
        if b.of.as_ref() != Some(&of) {
            // The chart just finished keeps its textures until redrawn below.
            let same = b.of.as_ref().is_some_and(|o| o.0 == of.0);
            let tiles = if same { std::mem::take(&mut b.tiles) } else { Vec::new() };
            *b = Big { of: Some(of), tiles, ..Big::default() };
        } else if kept.is_some() {
            return b.rows;
        } else if b.uploaded.is_some_and(|t| t.elapsed() < UPLOAD) {
            ctx.request_repaint_after(UPLOAD);
            return b.rows;
        }
        match kept {
            Some((_, grey)) => b.upload(&grey, ctx),
            None => {
                if let Some(sh) = shared {
                    let log = sh.fax.lock().unwrap_or_else(|p| p.into_inner());
                    if let Some(l) = &log.live {
                        if l.redrawn != b.redrawn || l.grey.len() / WIDTH / HALF < b.rows {
                            b.rows = 0;
                            b.redrawn = l.redrawn;
                        }
                        b.upload(&l.grey, ctx);
                    }
                }
                b.uploaded = Some(Instant::now());
            }
        }
        b.rows
    }

    pub(super) fn fax_body(&mut self, ui: &mut Ui) {
        // `--sstv-show n`: the n-th earlier chart large, once there.
        if let (false, Some(n)) = (self.fax.show_done, es::test_show()) {
            if let Some(p) = self.fax.done.iter().rev().nth(n - 1) {
                self.fax.large = Some(p.id);
                self.fax.show_done = true;
            }
        }
        let ctx = ui.ctx().clone();
        let large_id = self.fax_kept_large().map(|p| p.id);
        let shown = match (self.fax_kept_large(), &self.fax.live) {
            (Some(p), _) => Some((foot(&p.info, &p.started), p.stamp.clone(), false)),
            (None, Some(l)) => Some((foot(&l.info, &l.started), l.stamp.clone(), true)),
            _ => None,
        };
        let Some((foot_text, stamp, live)) = shown else {
            ui.label(RichText::new("waiting for a chart: it starts with its start tone, or after about ten seconds when tuned in the middle").weak());
            self.fax.thumbs_shown.clear();
            self.fax.foot_shown.clear();
            self.fax.view_shown.clear();
            return;
        };
        let rows = self.fax_big(&ctx);
        // The thumbnails: the chart in progress (if not large), then the
        // kept ones newest first, without the one shown large.
        let mut thumbs: Vec<(Option<u64>, String, String, Color32)> = Vec::new();
        if let (Some(l), Some(_)) = (&self.fax.live, large_id) {
            thumbs.push((None, format!("{} \u{b7} {NAME}", hhmm(&l.started)), format!("receiving \u{b7} line {}", l.info.lines), theme::OK));
        }
        for p in self.fax.done.iter().rev().filter(|p| Some(p.id) != large_id) {
            let (t, c) = state_text(&p.info);
            thumbs.push((Some(p.id), format!("{} \u{b7} {NAME}", hhmm(&p.started)), t, c));
        }
        let avail = ui.available_size();
        let h = (avail.y - 20.0).max(40.0);
        let side_w = (avail.x * 0.22).clamp(140.0, 216.0);
        let big_w = (avail.x - side_w - 12.0).max(80.0);
        let mut pick = None;
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(big_w, h), Layout::top_down(egui::Align::Min), |ui| {
                let back = egui::Rect::from_min_size(ui.cursor().min, egui::vec2(big_w, h));
                ui.painter().rect_filled(back, 0.0, Color32::from_gray(12));
                ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
                let out = egui::ScrollArea::vertical().id_salt(("fax", &stamp)).auto_shrink([false, false]).stick_to_bottom(live).show(ui, |ui| {
                    let w = ui.available_width();
                    let k = w / TEX_W as f32;
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, rows as f32 * k), Sense::hover());
                    for (i, t) in self.fax.big.tiles.iter().enumerate() {
                        let n = (rows - i * TILE_ROWS).min(TILE_ROWS);
                        let top = rect.top() + (i * TILE_ROWS) as f32 * k;
                        let r = egui::Rect::from_min_size(egui::pos2(rect.left(), top), egui::vec2(w, n as f32 * k));
                        if ui.is_rect_visible(r) {
                            ui.painter().image(t.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, n as f32 / TILE_ROWS as f32)), Color32::WHITE);
                        }
                    }
                    if live {
                        ui.painter().hline(rect.x_range(), rect.bottom(), Stroke::new(1.0, theme::ACCENT));
                    }
                });
                self.fax.view_shown = format!("scrolled {:.0} of {:.0} points, {:.0} shown", out.state.clamped_offset().y, out.content_size.y, out.inner_rect.height());
            });
            ui.add_space(8.0);
            ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), h), Layout::top_down(egui::Align::Min), |ui| {
                if thumbs.is_empty() {
                    return;
                }
                ui.label(RichText::new("Earlier pictures").size(12.5).color(theme::AXIS_TEXT));
                egui::ScrollArea::vertical().id_salt("fax_thumbs").auto_shrink([false, false]).show(ui, |ui| {
                    let tw = (ui.available_width() - 14.0).max(60.0);
                    for (id, caption, state, colour) in &thumbs {
                        let r = ui
                            .vertical(|ui| {
                                if let Some(t) = id.and_then(|id| self.fax_thumb(&ctx, id)) {
                                    // The top of the chart, at most half as high as wide.
                                    let [w, rows] = t.resolution();
                                    let th = tw * rows as f32 / w as f32;
                                    let cut = th.min(tw * 0.5);
                                    let (rect, _) = ui.allocate_exact_size(egui::vec2(tw, cut), Sense::hover());
                                    ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, cut / th)), Color32::WHITE);
                                }
                                ui.label(RichText::new(caption).size(12.5));
                                ui.label(RichText::new(state).size(12.0).color(*colour));
                            })
                            .response
                            .interact(Sense::click());
                        if r.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Click to see it large").clicked() {
                            pick = Some(*id);
                        }
                        ui.add_space(4.0);
                    }
                });
            });
        });
        ui.add(egui::Label::new(RichText::new(&foot_text).size(12.5).color(theme::AXIS_TEXT)).truncate());
        if let Some(p) = pick {
            self.fax.large = p;
        }
        self.fax.thumbs_shown = thumbs.iter().map(|t| format!("\u{ab}{}\u{bb} \u{ab}{}\u{bb}", t.1, t.2)).collect();
        self.fax.foot_shown = foot_text;
    }

    fn fax_thumb(&mut self, ctx: &egui::Context, id: u64) -> Option<TextureHandle> {
        if let Some(t) = self.fax.thumbs.get(&id) {
            return Some(t.clone());
        }
        let p = self.fax.done.iter().find(|d| d.id == id)?;
        let t = ctx.load_texture(format!("fax_thumb_{id}"), reduced(&p.grey, THUMB, 0, p.info.lines / THUMB), TextureOptions::LINEAR);
        self.fax.thumbs.insert(id, t.clone());
        Some(t)
    }

    /// Test runs: the panel's state.
    pub(super) fn fax_test_report(&self) -> String {
        let s = &self.fax;
        let or = |v: &Vec<String>, none: &str, sep: &str| if v.is_empty() { none.to_string() } else { v.join(sep) };
        format!(
            "Fax panel: shown {}; kept {}; in progress {}; large: {} ({} tiles, {}); details «{}»; earlier pictures listed: {}; save image: {}",
            if self.fax_shown() { "yes" } else { "no" },
            s.done.len(),
            s.live.as_ref().map_or("none".into(), |l| format!("line {}", l.info.lines)),
            match (self.fax_kept_large(), &s.live) {
                (Some(p), _) => format!("started {}, {} lines, {}", p.started, p.info.lines, state_text(&p.info).0),
                (None, Some(_)) => "the one in progress".into(),
                _ => "none".into(),
            },
            s.big.tiles.len(),
            if s.view_shown.is_empty() { "not drawn" } else { &s.view_shown },
            s.foot_shown,
            or(&s.thumbs_shown, "none", " / "),
            or(&s.save_log, "not pressed", "; ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_and_reduction() {
        let mut i = FaxInfo { start: Start::Start, lines: 300, aligned: true, complete: true, tuning_hz: 95.2, clock_ppm: 7.0, weak: false };
        assert_eq!(foot(&i, "10:34:05"), "Weather fax 120 \u{b7} 1810 points per line \u{b7} started 10:34:05 \u{b7} tuning error +95 Hz corrected \u{b7} lines aligned \u{b7} slant corrected \u{b7} signal good");
        assert_eq!(state_text(&i).0, "complete");
        i.complete = false;
        assert_eq!(state_text(&i).0, "to line 300");
        i.start = Start::Late;
        assert_eq!(state_text(&i).0, "top missing");
        // Two lines, left half black, right half white, become one row.
        let grey: Vec<u8> = (0..2 * WIDTH).map(|k| if k % WIDTH < WIDTH / 2 { 0 } else { 255 }).collect();
        let r = reduced(&grey, 2, 0, 1);
        assert_eq!(r.resolution(), [TEX_W, 1]);
        assert_eq!((r.pixels()[0], r.pixels()[TEX_W - 1]), (Color32::BLACK, Color32::WHITE));
    }
}
