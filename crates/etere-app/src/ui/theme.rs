//! Colours, waterfall palette and egui style.

use eframe::egui::{self, Color32};

pub const ACCENT: Color32 = Color32::from_rgb(90, 200, 250);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(30, 70, 95);
pub const WARN: Color32 = Color32::from_rgb(255, 180, 60);
pub const ERROR: Color32 = Color32::from_rgb(255, 95, 95);
pub const OK: Color32 = Color32::from_rgb(110, 210, 120);

pub const READOUT_BG: Color32 = Color32::from_rgb(14, 18, 22);
pub const READOUT_HOVER: Color32 = Color32::from_rgb(40, 48, 58);
pub const READOUT_FG: Color32 = Color32::from_rgb(235, 240, 245);
pub const READOUT_DIM: Color32 = Color32::from_rgb(75, 82, 92);

pub const PLOT_BG: Color32 = Color32::from_rgb(12, 15, 19);
pub const GRID: Color32 = Color32::from_rgb(38, 44, 52);
pub const AXIS_BG: Color32 = Color32::from_rgb(22, 26, 31);
pub const AXIS_TEXT: Color32 = Color32::from_rgb(170, 178, 188);
pub const SPECTRUM_LINE: Color32 = Color32::from_rgb(120, 215, 255);
pub const SPECTRUM_FILL_TOP: Color32 = Color32::from_rgba_premultiplied(30, 70, 95, 150);
pub const SPECTRUM_FILL_BOTTOM: Color32 = Color32::from_rgba_premultiplied(4, 10, 16, 60);
pub const VFO_BAND: Color32 = Color32::from_rgba_premultiplied(60, 50, 20, 70);
pub const VFO_EDGE: Color32 = Color32::from_rgb(200, 170, 70);
pub const VFO_LINE: Color32 = Color32::from_rgb(255, 90, 80);
pub const WATERFALL_BG: Color32 = Color32::from_rgb(0, 0, 20);

/// 256-entry waterfall palette: black-blue -> cyan -> yellow -> red -> white.
pub fn waterfall_lut() -> [Color32; 256] {
    const STOPS: [(f32, [f32; 3]); 7] = [
        (0.00, [0.0, 0.0, 15.0]),
        (0.35, [0.0, 25.0, 110.0]),
        (0.55, [0.0, 130.0, 210.0]),
        (0.70, [40.0, 215.0, 170.0]),
        (0.82, [240.0, 230.0, 40.0]),
        (0.92, [255.0, 90.0, 20.0]),
        (1.00, [255.0, 255.0, 255.0]),
    ];
    let mut lut = [Color32::BLACK; 256];
    for (i, c) in lut.iter_mut().enumerate() {
        let t = i as f32 / 255.0;
        let k = STOPS.iter().position(|s| s.0 >= t).unwrap_or(STOPS.len() - 1).max(1);
        let (t0, c0) = STOPS[k - 1];
        let (t1, c1) = STOPS[k];
        let f = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
        let ch = |j: usize| (c0[j] + (c1[j] - c0[j]) * f).round() as u8;
        *c = Color32::from_rgb(ch(0), ch(1), ch(2));
    }
    lut
}

pub fn setup(ctx: &egui::Context) {
    // Always dark, whatever the Windows theme: the plots are dark.
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.set_visuals(egui::Visuals::dark());
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        s.spacing.slider_width = 150.0;
        s.spacing.interact_size.y = 22.0;
        // No animations: they cost repaints for nothing.
        s.animation_time = 0.0;
        s.visuals.selection.bg_fill = Color32::from_rgb(35, 95, 130);
        s.visuals.hyperlink_color = ACCENT;
    });
}
