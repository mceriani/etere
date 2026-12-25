//! Waterfall as a ring texture: one row is uploaded per spectrum frame and
//! scrolling is done with texture coordinates, never by copying the image.

use eframe::egui::{self, pos2, Color32, ColorImage, Rect, TextureHandle, TextureOptions};

use super::theme;

pub const MAX_WIDTH: usize = 2048;
pub const HEIGHT: usize = 1200;

pub struct Waterfall {
    tex: Option<TextureHandle>,
    width: usize,
    /// Row holding the newest line; older lines follow at increasing indices.
    head: usize,
    /// Band of the rows currently stored.
    pub center_hz: u64,
    pub rate: u32,
    cols: Vec<f32>,
    lut: [Color32; 256],
    pub has_rows: bool,
}

impl Waterfall {
    pub fn new() -> Waterfall {
        Waterfall {
            tex: None,
            width: 0,
            head: 0,
            center_hz: 0,
            rate: 0,
            cols: Vec::new(),
            lut: theme::waterfall_lut(),
            has_rows: false,
        }
    }

    fn options() -> TextureOptions {
        TextureOptions::LINEAR
    }

    /// Clears the history (one full upload; only on retune / size change).
    pub fn reset(&mut self, ctx: &egui::Context, width: usize, center_hz: u64, rate: u32) {
        let blank = ColorImage::filled([width, HEIGHT], theme::WATERFALL_BG);
        match &mut self.tex {
            Some(t) if self.width == width => t.set(blank, Self::options()),
            _ => self.tex = Some(ctx.load_texture("waterfall", blank, Self::options())),
        }
        self.width = width;
        self.head = 0;
        self.center_hz = center_hz;
        self.rate = rate;
        self.cols.resize(width, 0.0);
        self.has_rows = false;
    }

    /// Adds one line computed from a full spectrum frame (dBFS bins).
    pub fn push(&mut self, ctx: &egui::Context, bins: &[f32], center_hz: u64, rate: u32, db_min: f32, db_max: f32) {
        let width = bins.len().clamp(1, MAX_WIDTH);
        if self.tex.is_none() || width != self.width || center_hz != self.center_hz || rate != self.rate {
            self.reset(ctx, width, center_hz, rate);
        }
        etere_dsp::reduce_max(bins, &mut self.cols);
        let scale = 255.0 / (db_max - db_min).max(1.0);
        let pixels: Vec<Color32> = self
            .cols
            .iter()
            .map(|&db| self.lut[((db - db_min) * scale).clamp(0.0, 255.0) as usize])
            .collect();
        self.head = (self.head + HEIGHT - 1) % HEIGHT;
        if let Some(t) = &mut self.tex {
            t.set_partial([0, self.head], ColorImage::new([self.width, 1], pixels), Self::options());
        }
        self.has_rows = true;
    }

    /// Draws the frequency range `[f0, f1]` (Hz, absolute) into `rect`, newest line on top.
    pub fn paint(&self, painter: &egui::Painter, rect: Rect, f0: f64, f1: f64) {
        painter.rect_filled(rect, 0.0, theme::WATERFALL_BG);
        let Some(t) = &self.tex else { return };
        if self.rate == 0 {
            return;
        }
        let lo = self.center_hz as f64 - self.rate as f64 / 2.0;
        let u0 = ((f0 - lo) / self.rate as f64) as f32;
        let u1 = ((f1 - lo) / self.rate as f64) as f32;
        // One texture row per physical pixel: the scroll speed does not
        // depend on the window height.
        let ppp = painter.pixels_per_point();
        let rows = ((rect.height() * ppp).round() as usize).clamp(1, HEIGHT);
        let h = HEIGHT as f32;
        let uv = |r0: usize, r1: usize| Rect::from_min_max(pos2(u0, r0 as f32 / h), pos2(u1, r1 as f32 / h));
        let first = rows.min(HEIGHT - self.head); // rows before the wrap
        let split = rect.top() + rect.height() * first as f32 / rows as f32;
        let top = Rect::from_x_y_ranges(rect.x_range(), rect.top()..=split);
        painter.image(t.id(), top, uv(self.head, self.head + first), Color32::WHITE);
        if first < rows {
            let bottom = Rect::from_x_y_ranges(rect.x_range(), split..=rect.bottom());
            painter.image(t.id(), bottom, uv(0, rows - first), Color32::WHITE);
        }
    }
}
