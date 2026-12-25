//! SSTV pictures in the "Digital" panel (the tuned frequency only; see
//! `engine::sstv`).
//!
//! Header: chip "SSTV", the state of the picture shown large ("Martin M1 ·
//! receiving · line 143 of 256", "… · complete", "… · from line 61", "… ·
//! to line 120", or "waiting for a picture"), on the right the pictures
//! kept and the buttons "Save image" and "Clear". Body: the large picture
//! on the left (aspect kept, as high as the panel; the one in progress by
//! default), the earlier pictures as thumbnails on the right (newest
//! first, a click shows one large), and a line of details under the large
//! picture. Textures change only when lines arrived, at most four times a
//! second.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, text::LayoutJob, Color32, ColorImage, FontId, Layout, RichText, Sense, TextFormat, TextureHandle, TextureOptions, Ui};

use super::digipanel::Head;
use super::{theme, EtereApp};
use crate::engine::digital::DigitalSetting;
use crate::engine::sstv::{self as es, KeptPicture, LivePicture};

/// Texture of the picture in progress: at most this often.
const LIVE_UPLOAD: Duration = Duration::from_millis(250);
const CHIP_FILL: Color32 = Color32::from_rgb(150, 70, 95);

/// What is shown large.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Large {
    /// The picture in progress, else the newest kept.
    #[default]
    Latest,
    /// A kept picture by id.
    Kept(u64),
}

/// The window's copy of the engine's pictures.
#[derive(Default)]
pub struct SstvUi {
    live: Option<LivePicture>,
    /// Newest last.
    done: Vec<KeptPicture>,
    engine_id: usize,
    seq: u64,
    large: Large,
    live_tex: Option<TextureHandle>,
    live_dirty: bool,
    live_uploaded: Option<Instant>,
    /// Size of the live texture (a new picture may differ).
    live_size: [usize; 2],
    tex: HashMap<u64, TextureHandle>,
    /// `--sstv-show` applied.
    show_done: bool,
    /// Test runs: Save image outcomes.
    save_log: Vec<String>,
    /// Test runs: what the thumbnails said.
    thumbs_shown: Vec<String>,
    foot_shown: String,
}

/// "Martin M1 · complete" / "· from line 61" / "· to line 120".
fn state_text(p: &KeptPicture) -> String {
    let i = &p.info;
    if i.complete {
        "complete".into()
    } else if i.first_line > 1 {
        format!("from line {}", i.first_line)
    } else {
        format!("to line {}", i.last_line)
    }
}

/// The details under the large picture.
fn foot(name: &str, w: usize, h: usize, started: &str, tuning_hz: f64, ppm: f64, weak: bool) -> String {
    let mut parts = vec![name.to_string(), format!("{w} \u{d7} {h}")];
    if !started.is_empty() {
        parts.push(format!("started {started}"));
    }
    parts.push(if tuning_hz.abs() >= 3.0 { format!("tuning error {} corrected", es::signed_hz(tuning_hz)) } else { "tuned correctly".into() });
    if ppm.abs() >= 50.0 {
        parts.push("slant corrected".into());
    }
    parts.push(format!("signal {}", if weak { "weak" } else { "good" }));
    parts.join(" \u{b7} ")
}

fn image(w: usize, h: usize, rgb: &[u8]) -> ColorImage {
    ColorImage::from_rgb([w, h], rgb)
}

impl EtereApp {
    /// SSTV holds the panel (see `engine::sstv::SstvView::holds`), or is
    /// forced and running.
    pub(super) fn sstv_shown(&self) -> bool {
        if self.adsb_active() || self.gsm_active() {
            return false;
        }
        self.right.digital.as_ref().filter(|r| r.system.is_none() && !r.nxdn && !r.dstar && !r.ysf && !r.dpmr && !r.p25).is_some_and(|r| r.sstv.holds || (r.sstv.running && self.settings.digital() == DigitalSetting::Sstv))
    }

    /// The panel shows pictures: SSTV's or weather faxes (the two never run
    /// on the same frequency at once, and each clears its own when it stops).
    pub(super) fn pictures_shown(&self) -> bool {
        self.fax_shown() || self.sstv_shown()
    }

    /// Every frame: the engine's pictures when they changed.
    pub(super) fn poll_sstv(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.digital;
        let id = Arc::as_ptr(sh) as usize;
        let log = sh.sstv.lock().unwrap_or_else(|p| p.into_inner());
        if id == self.sstv.engine_id && log.seq == self.sstv.seq {
            return;
        }
        let s = &mut self.sstv;
        match (&log.live, &mut s.live) {
            (Some(l), Some(x)) if std::ptr::eq(l.mode, x.mode) && l.start == x.start => x.clone_from(l),
            (l, x) => *x = l.clone(),
        }
        s.live_dirty = true;
        s.done = log.done.iter().cloned().collect();
        (s.engine_id, s.seq) = (id, log.seq);
        drop(log);
        // Textures of pictures no longer kept go.
        let keep: Vec<u64> = s.done.iter().map(|d| d.id).collect();
        s.tex.retain(|k, _| keep.contains(k));
        if let Large::Kept(k) = s.large {
            if !keep.contains(&k) {
                s.large = Large::Latest;
            }
        }
    }

    /// The header.
    pub(super) fn sstv_head(&self, ui: &Ui) -> Head {
        let font = FontId::proportional(14.0);
        let text_c = ui.visuals().text_color();
        let mut job = LayoutJob::default();
        let mut plain = Vec::new();
        let mut short = None;
        let mut add = |job: &mut LayoutJob, t: String, c: Color32, lead: f32| {
            job.append(&t, lead, TextFormat { font_id: font.clone(), color: c, ..Default::default() });
            plain.push(t.trim_start_matches("\u{b7} ").to_string());
        };
        match self.sstv_large() {
            Some(Ok(l)) => {
                let line = format!("\u{b7} line {} of {}", l.lines.min(l.mode.height), l.mode.height);
                add(&mut job, l.mode.name.to_string(), text_c, 0.0);
                add(&mut job, "\u{b7} receiving".into(), theme::OK, 4.0);
                add(&mut job, line.clone(), text_c, 4.0);
                // A narrow window: the line count stays, "receiving" goes.
                let mut s = LayoutJob::default();
                let f = |c: Color32| TextFormat { font_id: font.clone(), color: c, ..Default::default() };
                s.append(l.mode.name, 0.0, f(text_c));
                s.append(&line, 4.0, f(text_c));
                short = Some(s);
            }
            Some(Err(p)) => {
                add(&mut job, p.info.mode.name.to_string(), text_c, 0.0);
                add(&mut job, format!("\u{b7} {}", state_text(p)), if p.info.complete { theme::OK } else { theme::AXIS_TEXT }, 4.0);
            }
            None => add(&mut job, "waiting for a picture".into(), theme::AXIS_TEXT, 0.0),
        }
        Head::Badge { name: "SSTV", fill: CHIP_FILL, job, plain, short }
    }

    /// "3 pictures kept".
    pub(super) fn sstv_count_text(&self) -> String {
        match if self.fax_shown() { self.fax_count() } else { self.sstv.done.len() } {
            0 => String::new(),
            1 => "1 picture kept".into(),
            n => format!("{n} pictures kept"),
        }
    }

    pub(super) fn sstv_has_pictures(&self) -> bool {
        if self.fax_shown() {
            return self.fax_has_pictures();
        }
        !self.sstv.done.is_empty() || self.sstv.live.is_some()
    }

    /// The picture shown large: Ok = in progress, Err = kept.
    fn sstv_large(&self) -> Option<Result<&LivePicture, &KeptPicture>> {
        let s = &self.sstv;
        match s.large {
            Large::Kept(k) => s.done.iter().find(|d| d.id == k).map(Err),
            Large::Latest => s.live.as_ref().map(Ok).or_else(|| s.done.last().map(Err)),
        }
    }

    /// "Clear": the kept pictures go (one in progress goes on).
    pub(super) fn sstv_clear(&mut self) {
        if self.fax_shown() {
            return self.fax_clear();
        }
        if let Some(e) = &self.engine {
            e.shared.digital.clear_sstv();
        }
        let n = self.sstv.done.len();
        self.digi.clear_log.push(format!("SSTV: {n} pictures removed"));
        self.sstv.done.clear();
        self.sstv.tex.clear();
        self.sstv.large = Large::Latest;
    }

    /// "Save image": the picture shown large as PNG in the exports folder,
    /// `sstv_<date>_<time>_<code>.png`, never over an existing file.
    pub(super) fn sstv_save(&mut self) {
        if self.fax_shown() {
            return self.fax_save();
        }
        let (w, h, rgb, stamp, code) = match self.sstv_large() {
            Some(Ok(l)) => (l.mode.width, l.mode.height, l.rgb.clone(), l.stamp.clone(), l.mode.code),
            Some(Err(p)) => (p.info.mode.width, p.info.mode.height, p.rgb.to_vec(), p.stamp.clone(), p.info.mode.code),
            None => return,
        };
        let Some((path, dir)) = self.picture_path(&format!("sstv_{stamp}_{code}")) else {
            self.sstv.save_log.push("automatic test: no file (needs --export-dir)".into());
            return;
        };
        let r = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|_| es::write_png(&path, w, h, &rgb));
        let (m, ok) = match r {
            Ok(()) => (format!("Saved {}", path.display()), true),
            Err(e) => (format!("Image not saved: {e}"), false),
        };
        self.sstv.save_log.push(m.clone());
        self.digi.note = Some((m, ok));
    }

    /// A new PNG file `<base>.png` for "Save image" and its folder (none in
    /// automatic tests without `--export-dir`).
    pub(super) fn picture_path(&mut self, base: &str) -> Option<(PathBuf, PathBuf)> {
        let dir = if self.automated {
            let Some(d) = &self.digi.export_dir else {
                self.digi.note = Some(("automatic test: no file (needs --export-dir)".into(), false));
                return None;
            };
            d.clone()
        } else {
            dirs::document_dir().unwrap_or_else(std::env::temp_dir).join("Etere")
        };
        let mut path = dir.join(format!("{base}.png"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.png"));
            k += 1;
        }
        Some((path, dir))
    }

    fn sstv_texture(&mut self, ctx: &egui::Context, id: u64) -> Option<TextureHandle> {
        if let Some(t) = self.sstv.tex.get(&id) {
            return Some(t.clone());
        }
        let p = self.sstv.done.iter().find(|d| d.id == id)?;
        let t = ctx.load_texture(format!("sstv_{id}"), image(p.info.mode.width, p.info.mode.height, &p.rgb), TextureOptions::LINEAR);
        self.sstv.tex.insert(id, t.clone());
        Some(t)
    }

    fn sstv_live_texture(&mut self, ctx: &egui::Context) -> Option<TextureHandle> {
        let s = &mut self.sstv;
        let l = s.live.as_ref()?;
        let size = [l.mode.width, l.mode.height];
        let due = s.live_uploaded.is_none_or(|t| t.elapsed() >= LIVE_UPLOAD);
        match &mut s.live_tex {
            Some(t) if s.live_size == size => {
                if s.live_dirty && due {
                    t.set(image(size[0], size[1], &l.rgb), TextureOptions::LINEAR);
                    s.live_dirty = false;
                    s.live_uploaded = Some(Instant::now());
                }
            }
            _ => {
                s.live_tex = Some(ctx.load_texture("sstv_live", image(size[0], size[1], &l.rgb), TextureOptions::LINEAR));
                s.live_size = size;
                s.live_dirty = false;
                s.live_uploaded = Some(Instant::now());
            }
        }
        if s.live_dirty {
            ctx.request_repaint_after(LIVE_UPLOAD);
        }
        s.live_tex.clone()
    }

    pub(super) fn sstv_body(&mut self, ui: &mut Ui) {
        // `--sstv-show n`: the n-th earlier picture large, once there.
        if !self.sstv.show_done {
            if let Some(n) = es::test_show() {
                if let Some(p) = self.sstv.done.iter().rev().nth(n - 1) {
                    self.sstv.large = Large::Kept(p.id);
                    self.sstv.show_done = true;
                }
            }
        }
        let ctx = ui.ctx().clone();
        let large = match self.sstv_large() {
            Some(Ok(l)) => Some((None, l.mode.width, l.mode.height, foot(l.mode.name, l.mode.width, l.mode.height, &l.started, l.tuning_hz, l.clock_ppm, l.weak))),
            Some(Err(p)) => Some((Some(p.id), p.info.mode.width, p.info.mode.height, foot(p.info.mode.name, p.info.mode.width, p.info.mode.height, &p.started, p.info.tuning_hz, p.info.clock_ppm, p.info.weak))),
            None => None,
        };
        let Some((large_id, w, h, foot_text)) = large else {
            ui.label(RichText::new("waiting for a picture: SSTV starts with its header or is recognised by its line rhythm").weak());
            self.sstv.thumbs_shown.clear();
            self.sstv.foot_shown.clear();
            return;
        };
        let tex = match large_id {
            Some(id) => self.sstv_texture(&ctx, id),
            None => self.sstv_live_texture(&ctx),
        };
        let avail = ui.available_size();
        let foot_h = 18.0;
        let pic_h = (avail.y - foot_h).max(40.0);
        let side_w = (avail.x * 0.30).clamp(140.0, 300.0);
        let pic_w = (pic_h * w as f32 / h as f32).min(avail.x - side_w - 12.0).max(40.0);
        let pic_h = pic_w * h as f32 / w as f32;
        // The thumbnails: the picture in progress (if not large), then the
        // kept ones newest first, without the one shown large.
        let mut thumbs: Vec<(Large, Option<u64>, String, String, Color32)> = Vec::new();
        if let (Some(l), Some(_)) = (&self.sstv.live, large_id) {
            thumbs.push((Large::Latest, None, format!("{} \u{b7} {}", hhmm(&l.started), l.mode.name), "receiving".into(), theme::OK));
        }
        for p in self.sstv.done.iter().rev() {
            if Some(p.id) == large_id {
                continue;
            }
            let c = if p.info.complete { theme::OK } else { theme::AXIS_TEXT };
            thumbs.push((Large::Kept(p.id), Some(p.id), format!("{} \u{b7} {}", hhmm(&p.started), p.info.mode.name), state_text(p), c));
        }
        let mut pick = None;
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(pic_w, pic_h), Layout::top_down(egui::Align::Min), |ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(pic_w, pic_h), Sense::hover());
                match &tex {
                    Some(t) => {
                        ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                    }
                    None => {
                        ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
                    }
                }
            });
            ui.add_space(8.0);
            ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), pic_h), Layout::top_down(egui::Align::Min), |ui| {
                if thumbs.is_empty() {
                    return;
                }
                ui.label(RichText::new("Earlier pictures (click one to see it large)").size(12.5).color(theme::AXIS_TEXT));
                egui::ScrollArea::vertical().id_salt("sstv_thumbs").auto_shrink([false, false]).show(ui, |ui| {
                    let tw = 96.0f32;
                    for (target, id, caption, state, colour) in &thumbs {
                        let t = match id {
                            Some(id) => self.sstv_texture(&ctx, *id),
                            None => self.sstv_live_texture(&ctx),
                        };
                        let (pw, ph) = match id.and_then(|k| self.sstv.done.iter().find(|d| d.id == k)) {
                            Some(p) => (p.info.mode.width, p.info.mode.height),
                            None => self.sstv.live.as_ref().map_or((320, 256), |l| (l.mode.width, l.mode.height)),
                        };
                        let th = tw * ph as f32 / pw as f32;
                        let r = ui.horizontal(|ui| {
                            let (rect, resp) = ui.allocate_exact_size(egui::vec2(tw, th), Sense::click());
                            if let Some(t) = &t {
                                ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                            }
                            let lab = ui.vertical(|ui| {
                                ui.label(RichText::new(caption).size(12.5));
                                ui.label(RichText::new(state).size(12.0).color(*colour));
                            });
                            resp.union(lab.response.interact(Sense::click()))
                        });
                        if r.inner.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                            pick = Some(*target);
                        }
                        ui.add_space(4.0);
                    }
                });
            });
        });
        // The details line spans the whole panel, under the picture and the
        // thumbnails, so it is not cut at the width of the picture.
        ui.add(egui::Label::new(RichText::new(&foot_text).size(12.5).color(theme::AXIS_TEXT)).truncate());
        if let Some(p) = pick {
            self.sstv.large = p;
        }
        self.sstv.thumbs_shown = thumbs.iter().map(|t| format!("«{}» «{}»", t.2, t.3)).collect();
        self.sstv.foot_shown = foot_text;
    }

    /// Test runs: the panel's state.
    pub(super) fn sstv_test_report(&self) -> String {
        let s = &self.sstv;
        let large = match self.sstv_large() {
            Some(Ok(l)) => format!("the picture in progress ({}, {} lines)", l.mode.name, l.lines),
            Some(Err(p)) => format!("{} started {} ({})", p.info.mode.name, p.started, state_text(p)),
            None => "none".into(),
        };
        format!(
            "SSTV panel: shown {}; kept {} ({}); in progress {}; large: {large}; details «{}»; earlier pictures listed: {}; save image: {}",
            if self.sstv_shown() { "yes" } else { "no" },
            s.done.len(),
            s.done.iter().rev().map(|p| format!("{} · {} · {}", hhmm(&p.started), p.info.mode.name, state_text(p))).collect::<Vec<_>>().join(" / "),
            s.live.as_ref().map_or("none".to_string(), |l| format!("{} line {} of {}", l.mode.name, l.lines, l.mode.height)),
            s.foot_shown,
            if s.thumbs_shown.is_empty() { "none".to_string() } else { s.thumbs_shown.join(" / ") },
            if s.save_log.is_empty() { "not pressed".to_string() } else { s.save_log.join("; ") }
        )
    }
}

/// "10:34:05" -> "10:34".
fn hhmm(t: &str) -> &str {
    t.get(..5).unwrap_or(t)
}
