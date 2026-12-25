//! Meteor-M pictures in the "Digital" panel (see `engine::meteor`).
//!
//! Header: chip "Meteor", the state ("Meteor-M · receiving · line 1,240 ·
//! 3 min 10 s", "… · pass ended · 4,310 lines · 11 min", "… · signal too
//! weak", "… · waiting for the satellite"), on the right "1 earlier pass
//! kept" and the buttons "Save image" and "Clear". Body: the picture on
//! the left (it grows downwards, scrolled with the wheel, a blue line where
//! the strips arrive), on the right the view buttons (Colour, Channel N)
//! and the other pass as a thumbnail (a click shows it large), and under
//! them the details line.
//!
//! The picture stays in the engine; the window keeps only textures, at the
//! width shown, in tiles of at most 1024 picture rows. Only tiles that
//! changed are uploaded again, at most twice a second.

use std::time::{Duration, Instant};

use eframe::egui::{self, text::LayoutJob, Color32, ColorImage, FontId, Layout, RichText, Sense, TextFormat, TextureHandle, TextureOptions, Ui};

use super::digipanel::Head;
use super::{theme, EtereApp};
use crate::engine::meteor::{self as em, MeteorState, MeteorView, PassRecord, TILE_ROWS};
use etere_dsp::meteor::consts::WIDTH;
use etere_dsp::meteor::image::PassImage;

/// Textures change at most this often.
const UPLOAD: Duration = Duration::from_millis(500);
/// Thumbnail of the other pass: this often at most.
const THUMB_UPLOAD: Duration = Duration::from_secs(3);
const THUMB_W: usize = 112;
const CHIP_FILL: Color32 = Color32::from_rgb(25, 105, 85);
const ARRIVAL: Color32 = Color32::from_rgb(90, 160, 240);

/// What the picture shows: 0 = colour, n = channel n.
type View = usize;

#[derive(Default)]
struct Tile {
    tex: Option<TextureHandle>,
    rev: u64,
}

/// The window's textures of the Meteor-M pictures.
#[derive(Default)]
pub struct MeteorUi {
    /// The earlier pass shown large instead of the one in progress.
    earlier_large: bool,
    view: View,
    view_set: bool,
    tiles: Vec<Tile>,
    /// Key of the tiles: (which pass, its start stamp, view, texture width).
    tiles_key: (bool, String, View, usize),
    uploaded: Option<Instant>,
    thumb: Option<(TextureHandle, String, u64, Instant)>,
    show_done: bool,
    save_log: Vec<String>,
    foot_shown: String,
    thumb_shown: String,
}

/// `4310` -> "4,310" (British English, as in the drawing).
fn thousands(v: i64) -> String {
    let d = v.unsigned_abs().to_string();
    let mut out = String::new();
    if v < 0 {
        out.push('-');
    }
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// "3 min 10 s", "40 s".
fn duration(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    if s < 60 {
        format!("{s} s")
    } else {
        format!("{} min {} s", s / 60, s % 60)
    }
}

/// "11 min" (the pass ended).
fn minutes(s: f64) -> String {
    if s < 60.0 {
        format!("{:.0} s", s.max(0.0))
    } else {
        format!("{:.0} min", s / 60.0)
    }
}

/// The view buttons: colour, then the channels present.
fn views(img: &PassImage) -> Vec<View> {
    let mut v = vec![0];
    v.extend(img.present().into_iter().map(|c| c + 1));
    v
}

/// Rows `r0..r1` of the picture at width `w` (area average).
fn scaled(img: &PassImage, view: View, r0: usize, r1: usize, w: usize) -> ColorImage {
    let w = w.clamp(1, WIDTH);
    let step = WIDTH as f32 / w as f32;
    let h = (((r1 - r0) as f32 / step).ceil() as usize).max(1);
    let mut px = vec![0u8; w * h * 3];
    let mut acc = vec![0u32; w * 3];
    let mut row = vec![0u8; WIDTH * 3];
    let col_of: Vec<usize> = (0..WIDTH).map(|x| ((x as f32 / step) as usize).min(w - 1)).collect();
    let mut cnt = vec![0u32; w];
    for y in 0..h {
        let a = r0 + (y as f32 * step) as usize;
        let b = (r0 + ((y + 1) as f32 * step) as usize).clamp(a + 1, r1);
        acc.fill(0);
        cnt.fill(0);
        for r in a..b {
            em::view_row(img, view, r, &mut row);
            for (x, p) in row.chunks(3).enumerate() {
                let c = col_of[x];
                acc[3 * c] += p[0] as u32;
                acc[3 * c + 1] += p[1] as u32;
                acc[3 * c + 2] += p[2] as u32;
                cnt[c] += 1;
            }
        }
        let o = &mut px[y * w * 3..(y + 1) * w * 3];
        for c in 0..w {
            let n = cnt[c].max(1);
            for k in 0..3 {
                o[3 * c + k] = (acc[3 * c + k] / n) as u8;
            }
        }
    }
    ColorImage::from_rgb([w, h], &px)
}

/// "channels 1, 2, 4".
fn channels_text(img: &PassImage) -> String {
    let p = img.present();
    match p.len() {
        0 => String::new(),
        1 => format!("channel {}", p[0] + 1),
        _ => format!("channels {}", p.iter().map(|c| (c + 1).to_string()).collect::<Vec<_>>().join(", ")),
    }
}

/// The details line of a pass.
fn foot(r: &PassRecord, v: &MeteorView, live: bool) -> String {
    let mut parts = vec![format!("{:.3} MHz", r.nominal_hz / 1e6)];
    if let Some(m) = r.stats.mode {
        parts.push(format!("{} symbols/s", thousands(m.symbol_rate() as i64)));
    }
    let q = if live { v.status.quality_pct.or(r.stats.quality_pct()) } else { r.stats.quality_pct() };
    if let Some(q) = q {
        parts.push(format!("signal quality {q:.0} %"));
    }
    let shift = if live { v.status.offset_hz.or(r.stats.offset_last_hz) } else { r.stats.offset_last_hz };
    if let Some(s) = shift {
        parts.push(format!("frequency shift {}{:.1} kHz followed", if s < 0.0 { "\u{2212}" } else { "+" }, s.abs() / 1e3));
    }
    let lost = r.img.rows_lost();
    parts.push(match lost {
        1 => "1 line lost".to_string(),
        n => format!("{} lines lost", thousands(n as i64)),
    });
    let ch = channels_text(&r.img);
    if !ch.is_empty() {
        parts.push(ch);
    }
    parts.join(" \u{b7} ")
}

impl EtereApp {
    fn meteor_state(&self) -> MeteorState {
        self.engine.as_ref().map_or(MeteorState::NotTuned, |e| e.shared.meteor.state())
    }

    /// Meteor holds the panel: tuned to it (also out of band, to say why).
    pub(super) fn meteor_shown(&self) -> bool {
        matches!(self.meteor_state(), MeteorState::Active | MeteorState::OutOfBand)
    }

    /// The large pass: the earlier one when picked (or alone).
    fn meteor_large_is_earlier(&self, v: &MeteorView) -> bool {
        v.current.is_none() || (self.meteor.earlier_large && v.earlier.is_some())
    }

    pub(super) fn meteor_head(&self, ui: &Ui) -> Option<Head> {
        if !self.meteor_shown() {
            return None;
        }
        if let Some((long, short)) = self.meteor_state().reason() {
            return Some(Head::Weak(long, short));
        }
        let e = self.engine.as_ref()?;
        let v = e.shared.meteor.lock();
        let font = FontId::proportional(14.0);
        let text_c = ui.visuals().text_color();
        let mut job = LayoutJob::default();
        let mut plain = Vec::new();
        let mut add = |job: &mut LayoutJob, t: String, c: Color32, lead: f32| {
            job.append(&t, lead, TextFormat { font_id: font.clone(), color: c, ..Default::default() });
            plain.push(t.trim_start_matches("\u{b7} ").to_string());
        };
        add(&mut job, "Meteor-M".into(), text_c, 0.0);
        let mut short = None;
        let earlier = self.meteor_large_is_earlier(&v);
        match (if earlier { v.earlier.as_ref() } else { v.current.as_ref() }, earlier) {
            (Some(c), false) => {
                if v.weak {
                    add(&mut job, "\u{b7} signal too weak".into(), theme::WARN, 4.0);
                } else {
                    add(&mut job, "\u{b7} receiving".into(), theme::OK, 4.0);
                }
                let line = format!("\u{b7} line {}", thousands(c.img.rows as i64));
                add(&mut job, line.clone(), text_c, 4.0);
                add(&mut job, format!("\u{b7} {}", duration(c.seconds())), text_c, 4.0);
                let mut s = LayoutJob::default();
                s.append("Meteor-M", 0.0, TextFormat { font_id: font.clone(), color: text_c, ..Default::default() });
                s.append(&line, 4.0, TextFormat { font_id: font.clone(), color: text_c, ..Default::default() });
                short = Some(s);
            }
            (Some(p), true) => {
                if v.weak {
                    add(&mut job, "\u{b7} signal too weak".into(), theme::WARN, 4.0);
                } else {
                    add(&mut job, "\u{b7} pass ended".into(), theme::AXIS_TEXT, 4.0);
                }
                let lines = format!("\u{b7} {} lines", thousands(p.img.rows as i64));
                add(&mut job, lines.clone(), text_c, 4.0);
                add(&mut job, format!("\u{b7} {}", minutes(p.seconds())), text_c, 4.0);
                let mut s = LayoutJob::default();
                s.append("Meteor-M", 0.0, TextFormat { font_id: font.clone(), color: text_c, ..Default::default() });
                s.append(&lines, 4.0, TextFormat { font_id: font.clone(), color: text_c, ..Default::default() });
                short = Some(s);
            }
            (None, _) if v.weak => add(&mut job, "\u{b7} signal too weak".into(), theme::WARN, 4.0),
            (None, _) => add(&mut job, "\u{b7} waiting for the satellite".into(), theme::AXIS_TEXT, 4.0),
        }
        Some(Head::Badge { name: "Meteor", fill: CHIP_FILL, job, plain, short })
    }

    /// "1 earlier pass kept".
    pub(super) fn meteor_count_text(&self) -> String {
        let Some(e) = &self.engine else { return String::new() };
        if e.shared.meteor.lock().earlier.is_some() {
            "1 earlier pass kept".into()
        } else {
            String::new()
        }
    }

    pub(super) fn meteor_has_pictures(&self) -> bool {
        self.engine.as_ref().is_some_and(|e| e.shared.meteor.lock().has_pass())
    }

    /// "Clear": both passes go (one in progress starts again).
    pub(super) fn meteor_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.meteor.clear();
        }
        self.digi.clear_log.push("Meteor-M: pictures removed".into());
        self.meteor.tiles.clear();
        self.meteor.thumb = None;
        self.meteor.earlier_large = false;
    }

    /// "Save image": the large pass in the view shown, full size, PNG in
    /// the exports folder, `meteor_<date>_<time>_<colour|ch1…>.png`, never
    /// over an existing file.
    pub(super) fn meteor_save(&mut self) {
        let dir = if self.automated {
            match &self.digi.export_dir {
                Some(d) => d.clone(),
                None => {
                    let m = "automatic test: no file (needs --export-dir)".to_string();
                    self.meteor.save_log.push(m.clone());
                    self.digi.note = Some((m, false));
                    return;
                }
            }
        } else {
            dirs::document_dir().unwrap_or_else(std::env::temp_dir).join("Etere")
        };
        let Some(e) = &self.engine else { return };
        let sh = e.shared.meteor.clone();
        let v = sh.lock();
        let earlier = self.meteor_large_is_earlier(&v);
        let Some(r) = (if earlier { v.earlier.as_ref() } else { v.current.as_ref() }) else { return };
        if r.img.rows == 0 {
            return;
        }
        let view = self.meteor.view;
        let rows = r.img.rows;
        let name = if view == 0 { "colour".to_string() } else { format!("ch{view}") };
        let base = format!("meteor_{}_{name}", r.stamp);
        let mut path = dir.join(format!("{base}.png"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.png"));
            k += 1;
        }
        // Row by row from the engine's picture (held locked meanwhile: a
        // pass is written in well under a second).
        let res = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|_| em::write_png_rows(&path, WIDTH, rows, |row, out| em::view_row(&r.img, view, row, out)));
        drop(v);
        let (m, ok) = match res {
            Ok(()) => {
                sh.mark_saved(earlier);
                (format!("Saved {} ({WIDTH} \u{d7} {rows})", path.display()), true)
            }
            Err(e) => (format!("Image not saved: {e}"), false),
        };
        self.meteor.save_log.push(m.clone());
        self.digi.note = Some((m, ok));
    }

    /// The textures of the large pass at width `tw` (only changed tiles,
    /// at most twice a second).
    fn meteor_tiles(&mut self, ctx: &egui::Context, tw: usize) {
        let Some(e) = &self.engine else { return };
        let sh = e.shared.meteor.clone();
        let v = sh.lock();
        let earlier = self.meteor_large_is_earlier(&v);
        let Some(r) = (if earlier { v.earlier.as_ref() } else { v.current.as_ref() }) else {
            self.meteor.tiles.clear();
            return;
        };
        let m = &mut self.meteor;
        let key = (earlier, r.stamp.clone(), m.view, tw);
        let fresh = key != m.tiles_key;
        if fresh {
            m.tiles.clear();
            m.tiles_key = key;
        }
        let n = r.img.rows.div_ceil(TILE_ROWS);
        m.tiles.resize_with(n, Tile::default);
        let due = fresh || m.uploaded.is_none_or(|t| t.elapsed() >= UPLOAD);
        let mut pending = false;
        for (i, t) in m.tiles.iter_mut().enumerate() {
            let rev = r.tile_rev.get(i).copied().unwrap_or(0);
            let r0 = i * TILE_ROWS;
            let r1 = (r0 + TILE_ROWS).min(r.img.rows);
            // The last tile also grows without a new piece in it (rows of
            // a later strip): its size is part of what changes.
            let want = rev ^ ((r1 - r0) as u64) << 48;
            if t.tex.is_some() && t.rev == want {
                continue;
            }
            if !due && t.tex.is_some() {
                pending = true;
                continue;
            }
            let img = scaled(&r.img, m.view, r0, r1, tw);
            match &mut t.tex {
                Some(tex) if tex.resolution() == img.resolution() => tex.set(img, TextureOptions::LINEAR),
                _ => t.tex = Some(ctx.load_texture(format!("meteor_tile_{i}"), img, TextureOptions::LINEAR)),
            }
            t.rev = want;
            m.uploaded = Some(Instant::now());
        }
        if pending {
            ctx.request_repaint_after(UPLOAD);
        }
    }

    /// The thumbnail of the other pass.
    fn meteor_thumb(&mut self, ctx: &egui::Context, r: &PassRecord, which: &str) -> Option<TextureHandle> {
        let key = format!("{which}{}", r.stamp);
        if let Some((t, k, rev, at)) = &self.meteor.thumb {
            if *k == key && (*rev == r.rev || at.elapsed() < THUMB_UPLOAD) {
                return Some(t.clone());
            }
        }
        if r.img.rows == 0 {
            return None;
        }
        let img = scaled(&r.img, 0, 0, r.img.rows, THUMB_W);
        let t = ctx.load_texture("meteor_thumb", img, TextureOptions::LINEAR);
        self.meteor.thumb = Some((t.clone(), key, r.rev, Instant::now()));
        Some(t)
    }

    pub(super) fn meteor_body(&mut self, ui: &mut Ui) {
        if let Some((long, _)) = self.meteor_state().reason() {
            ui.label(RichText::new(long).weak());
            return;
        }
        let Some(e) = &self.engine else { return };
        let sh = e.shared.meteor.clone();
        // `--meteor-show n` (1 = the earlier pass) and `--meteor-view`, once.
        if !self.meteor.show_done && em::test_show().is_some() && sh.lock().earlier.is_some() {
            self.meteor.earlier_large = true;
            self.meteor.show_done = true;
        }
        let ctx = ui.ctx().clone();
        let avail = ui.available_size();
        let foot_h = 20.0;
        let pic_h = (avail.y - foot_h).max(40.0);
        let pic_w = (avail.x * 0.42).clamp(120.0, WIDTH as f32);
        let tw = ((pic_w * ctx.pixels_per_point()).round() as usize).min(WIDTH);
        self.meteor_tiles(&ctx, tw);
        let (large_earlier, rows, arrival, views_avail, foot_text, other) = {
            let v = sh.lock();
            let earlier = self.meteor_large_is_earlier(&v);
            let large = if earlier { v.earlier.as_ref() } else { v.current.as_ref() };
            let other = if earlier { v.current.as_ref().filter(|_| v.earlier.is_some()) } else { v.earlier.as_ref() };
            let foot_text = large.map(|r| foot(r, &v, !earlier)).unwrap_or_else(|| format!("{:.3} MHz \u{b7} waiting for the satellite", v.nominal_hz / 1e6));
            let other = other.map(|r| (r.clone_meta(), if earlier { "current" } else { "earlier" }));
            (earlier, large.map_or(0, |r| r.img.rows), large.map_or(0, |r| r.arrival_row), large.map_or(vec![0], |r| views(&r.img)), foot_text, other)
        };
        // `--meteor-view`: once that view exists.
        if !self.meteor.view_set {
            if let Some(v) = em::test_view().filter(|v| views_avail.contains(v)) {
                self.meteor.view = v;
                self.meteor.view_set = true;
            }
        }
        if !views_avail.contains(&self.meteor.view) {
            self.meteor.view = 0;
        }
        let mut pick_other = false;
        ui.horizontal_top(|ui| {
            // The picture: grows downwards; the wheel scrolls it.
            let (frame, _) = ui.allocate_exact_size(egui::vec2(pic_w, pic_h), Sense::hover());
            ui.painter().rect_filled(frame, 0.0, Color32::from_rgb(10, 12, 16));
            ui.painter().rect_stroke(frame, 0.0, egui::Stroke::new(1.0, theme::GRID), egui::StrokeKind::Inside);
            let scale = pic_w / WIDTH as f32;
            let content_h = rows as f32 * scale;
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(frame).layout(Layout::top_down(egui::Align::Min)));
            egui::ScrollArea::vertical().id_salt("meteor_picture").auto_shrink([false, false]).stick_to_bottom(!large_earlier).show(&mut child, |ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(pic_w, content_h.max(1.0)), Sense::hover());
                for (i, t) in self.meteor.tiles.iter().enumerate() {
                    let Some(tex) = &t.tex else { continue };
                    let r0 = (i * TILE_ROWS) as f32 * scale;
                    let r1 = (((i + 1) * TILE_ROWS).min(rows)) as f32 * scale;
                    let tr = egui::Rect::from_min_max(egui::pos2(rect.left(), rect.top() + r0), egui::pos2(rect.right(), rect.top() + r1));
                    if ui.is_rect_visible(tr) {
                        ui.painter().image(tex.id(), tr, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                    }
                }
                if !large_earlier && rows > 0 {
                    let y = rect.top() + arrival.min(rows) as f32 * scale;
                    ui.painter().hline(rect.x_range(), y, egui::Stroke::new(1.5, ARRIVAL));
                }
            });
            ui.add_space(14.0);
            ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), pic_h), Layout::top_down(egui::Align::Min), |ui| {
                ui.label(RichText::new("View").size(12.5).color(theme::AXIS_TEXT));
                ui.horizontal_wrapped(|ui| {
                    for &v in &views_avail {
                        let name = if v == 0 { "Colour".to_string() } else { format!("Channel {v}") };
                        if ui.selectable_label(self.meteor.view == v, name).clicked() {
                            self.meteor.view = v;
                        }
                    }
                });
                if let Some((meta, which)) = &other {
                    ui.add_space(8.0);
                    let title = if *which == "current" { "Pass in progress (click to see it large)" } else { "Earlier passes (click one to see it large)" };
                    ui.label(RichText::new(title).size(12.5).color(theme::AXIS_TEXT));
                    let tex = {
                        let v = sh.lock();
                        let r = if *which == "current" { v.current.as_ref() } else { v.earlier.as_ref() };
                        r.and_then(|r| self.meteor_thumb(&ctx, r, which))
                    };
                    let tw = 96.0f32;
                    // Never taller than the room left (the panel must not grow).
                    let th = (tw * meta.rows.max(1) as f32 / WIDTH as f32).min(ui.available_height() - 4.0).max(16.0);
                    let r = ui.horizontal(|ui| {
                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(tw, th), Sense::click());
                        match &tex {
                            Some(t) => {
                                ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                            }
                            None => {
                                ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
                            }
                        }
                        let lab = ui.vertical(|ui| {
                            ui.label(RichText::new(&meta.caption).size(12.5));
                            ui.label(RichText::new(&meta.lines).size(12.5));
                            if !meta.state.is_empty() {
                                ui.label(RichText::new(&meta.state).size(12.0).color(theme::OK));
                            }
                        });
                        resp.union(lab.response.interact(Sense::click()))
                    });
                    if r.inner.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        pick_other = true;
                    }
                    self.meteor.thumb_shown = format!("«{}» «{}» «{}»", meta.caption, meta.lines, meta.state);
                } else {
                    self.meteor.thumb_shown.clear();
                }
            });
        });
        ui.add(egui::Label::new(RichText::new(&foot_text).size(12.5).color(theme::AXIS_TEXT)).truncate());
        if pick_other {
            self.meteor.earlier_large = !large_earlier;
        }
        self.meteor.foot_shown = foot_text;
    }

    /// The right tab's line ("Meteor-M: receiving, 1,240 lines").
    pub(super) fn meteor_tab_line(&self) -> Option<String> {
        let st = self.meteor_state();
        if let Some((_, short)) = st.reason() {
            return Some(short.to_string());
        }
        if st != MeteorState::Active {
            return None;
        }
        let v = self.engine.as_ref()?.shared.meteor.lock();
        Some(match (&v.current, &v.earlier) {
            (Some(c), _) if v.weak => format!("Meteor-M: signal too weak, {} lines", thousands(c.img.rows as i64)),
            (Some(c), _) => format!("Meteor-M: receiving, {} lines", thousands(c.img.rows as i64)),
            (None, _) if v.weak => "Meteor-M: signal too weak".into(),
            (None, Some(p)) => format!("Meteor-M: pass ended, {} lines", thousands(p.img.rows as i64)),
            (None, None) => "Meteor-M: waiting for the satellite".into(),
        })
    }

    /// Test runs: the panel's state.
    pub(super) fn meteor_test_report(&self) -> String {
        let m = &self.meteor;
        let (cur, earlier) = match &self.engine {
            Some(e) => {
                let v = e.shared.meteor.lock();
                (
                    v.current.as_ref().map_or("none".to_string(), |c| format!("{} lines, {} strips", c.img.rows, c.img.strips_received())),
                    v.earlier.as_ref().map_or("none".to_string(), |c| format!("{} lines{}", c.img.rows, if c.saved { ", saved" } else { "" })),
                )
            }
            None => ("none".into(), "none".into()),
        };
        format!(
            "Meteor panel: shown {}; state {:?}; in progress {cur}; earlier {earlier}; large: {}; view {}; textures {} tiles at {} px; details «{}»; other pass listed: {}; Digital tab line «{}»; save image: {}",
            if self.meteor_shown() { "yes" } else { "no" },
            self.meteor_state(),
            if m.earlier_large { "the earlier pass" } else { "the pass in progress (or the earlier one alone)" },
            if m.view == 0 { "colour".to_string() } else { format!("channel {}", m.view) },
            m.tiles.iter().filter(|t| t.tex.is_some()).count(),
            m.tiles_key.3,
            m.foot_shown,
            if m.thumb_shown.is_empty() { "none".to_string() } else { m.thumb_shown.clone() },
            self.meteor_tab_line().unwrap_or_default(),
            if m.save_log.is_empty() { "not pressed".to_string() } else { m.save_log.join("; ") }
        )
    }
}

/// Text of the other pass's thumbnail.
pub(super) struct PassMeta {
    rows: usize,
    caption: String,
    lines: String,
    state: String,
}

trait Meta {
    fn clone_meta(&self) -> PassMeta;
}

impl Meta for PassRecord {
    fn clone_meta(&self) -> PassMeta {
        PassMeta {
            rows: self.img.rows,
            caption: format!("{} \u{b7} {}", self.started.get(..5).unwrap_or(&self.started), minutes(self.seconds())),
            lines: format!("{} lines", thousands(self.img.rows as i64)),
            state: if self.saved {
                "saved".into()
            } else if !self.ended {
                "receiving".into()
            } else {
                String::new()
            },
        }
    }
}
