//! Spectrum (top) and waterfall (bottom) sharing one frequency axis.
//! Click tunes the VFO, wheel zooms around the cursor, drag pans; dragging
//! the axis strip between the two resizes them.

use eframe::egui::{
    self, pos2, vec2, Align2, Color32, CursorIcon, FontId, Mesh, Pos2, Rect, Sense, Shape, Stroke, Ui,
};
use etere_dsp::Mode;

use super::fmt;
use super::freq::wheel_notches;
use super::theme;
use super::waterfall::Waterfall;
use crate::engine::Shared;

const DB_AXIS_W: f32 = 46.0;
const FREQ_AXIS_H: f32 = 22.0;
const MIN_SPAN_HZ: f64 = 2_000.0;

pub struct PlotInput {
    pub vfo: f64,
    /// Current hardware centre and rate (the band the view is clamped to).
    pub center: f64,
    pub rate: f64,
    pub mode: Mode,
    pub bandwidth: f64,
    pub db_min: f32,
    pub db_max: f32,
    pub step_hz: f64,
    pub running: bool,
    pub squelch: Option<f32>,
}

#[derive(Default)]
pub struct PlotOutput {
    pub tune_to: Option<f64>,
}

pub struct Plot {
    seq: u64,
    /// Latest raw frame and its band.
    bins: Vec<f32>,
    avg: Vec<f32>,
    frame_center: u64,
    frame_rate: u32,
    pub waterfall: Waterfall,
    /// Visible range, absolute Hz.
    pub view_center: f64,
    pub view_span: f64,
    cols: Vec<f32>,
    wheel_acc: f32,
}

impl Plot {
    pub fn new(view_center: f64, view_span: f64) -> Plot {
        Plot {
            seq: 0,
            bins: Vec::new(),
            avg: Vec::new(),
            frame_center: 0,
            frame_rate: 0,
            waterfall: Waterfall::new(),
            view_center,
            view_span,
            cols: Vec::new(),
            wheel_acc: 0.0,
        }
    }

    pub fn has_frame(&self) -> bool {
        !self.avg.is_empty()
    }

    /// Takes the newest spectrum frame, if any (swap, no copy). Updates the
    /// average and adds a waterfall line.
    pub fn take_frame(&mut self, ctx: &egui::Context, shared: &Shared, averaging: f32, db_min: f32, db_max: f32) {
        let (center, rate) = {
            let mut slot = shared.lock_spectrum();
            if slot.seq == self.seq || slot.bins.is_empty() {
                return;
            }
            self.seq = slot.seq;
            std::mem::swap(&mut slot.bins, &mut self.bins);
            (slot.center_hz, slot.rate)
        };
        if self.avg.len() != self.bins.len() || center != self.frame_center || rate != self.frame_rate {
            self.avg.clear();
            self.avg.extend_from_slice(&self.bins);
        } else {
            let k = 1.0 - averaging.clamp(0.0, 0.95);
            for (a, &b) in self.avg.iter_mut().zip(&self.bins) {
                *a += (b - *a) * k;
            }
        }
        self.frame_center = center;
        self.frame_rate = rate;
        self.waterfall.push(ctx, &self.bins, center, rate, db_min, db_max);
    }

    /// Forgets the displayed frame (e.g. after a sample-rate change).
    pub fn clear(&mut self) {
        self.avg.clear();
        self.waterfall.has_rows = false;
    }

    /// Clamps the view inside the band `[center - rate/2, center + rate/2]`.
    pub fn clamp_view(&mut self, center: f64, rate: f64) {
        let min_span = MIN_SPAN_HZ.max(rate / 16_384.0);
        if !self.view_span.is_finite() || self.view_span <= 0.0 || self.view_span > rate {
            self.view_span = rate;
        }
        self.view_span = self.view_span.max(min_span);
        let lo = center - rate / 2.0 + self.view_span / 2.0;
        let hi = center + rate / 2.0 - self.view_span / 2.0;
        self.view_center = if lo <= hi { self.view_center.clamp(lo, hi) } else { center };
    }

    /// Moves the view so that `f` is visible (centred on it if it was not).
    /// Keyboard tuning: scrolls the view just enough to keep `f` inside a
    /// 10% margin (no jump, no zoom change).
    pub fn follow(&mut self, f: f64, center: f64, rate: f64) {
        self.clamp_view(center, rate);
        let half = self.view_span / 2.0;
        let margin = self.view_span * 0.1;
        let (lo, hi) = (self.view_center - half + margin, self.view_center + half - margin);
        if (f - self.view_center).abs() > self.view_span * 2.0 {
            self.view_center = f;
        } else if f < lo {
            self.view_center -= lo - f;
        } else if f > hi {
            self.view_center += f - hi;
        }
        self.clamp_view(center, rate);
    }

    pub fn ensure_visible(&mut self, f: f64, center: f64, rate: f64) {
        let half = self.view_span / 2.0;
        if f < self.view_center - half * 0.95 || f > self.view_center + half * 0.95 {
            self.view_center = f;
        }
        self.clamp_view(center, rate);
    }

    pub fn show(&mut self, ui: &mut Ui, inp: &PlotInput, spectrum_frac: &mut f32) -> PlotOutput {
        let mut out = PlotOutput::default();
        self.clamp_view(inp.center, inp.rate);
        let full = ui.available_rect_before_wrap();
        ui.allocate_rect(full, Sense::hover());
        let plot_x = (full.left() + DB_AXIS_W)..=full.right();
        let usable_h = (full.height() - FREQ_AXIS_H).max(40.0);
        let spec_h = (usable_h * *spectrum_frac).round();
        let spec_rect = Rect::from_x_y_ranges(plot_x.clone(), full.top()..=full.top() + spec_h);
        let axis_rect = Rect::from_x_y_ranges(full.x_range(), spec_rect.bottom()..=spec_rect.bottom() + FREQ_AXIS_H);
        let wf_rect = Rect::from_x_y_ranges(plot_x, axis_rect.bottom()..=full.bottom());
        let db_rect = Rect::from_x_y_ranges(full.left()..=spec_rect.left(), spec_rect.y_range());

        let f0 = self.view_center - self.view_span / 2.0;
        let f1 = self.view_center + self.view_span / 2.0;
        let x_of = |f: f64, r: Rect| r.left() + ((f - f0) / (f1 - f0)) as f32 * r.width();
        let f_of = |x: f32, r: Rect| f0 + ((x - r.left()) / r.width()) as f64 * (f1 - f0);

        let painter = ui.painter();
        // --- spectrum ---
        painter.rect_filled(spec_rect, 0.0, theme::PLOT_BG);
        painter.rect_filled(db_rect, 0.0, theme::AXIS_BG);
        let (db_min, db_max) = (inp.db_min, inp.db_max.max(inp.db_min + 1.0));
        let y_of = |db: f32| spec_rect.bottom() - (db - db_min) / (db_max - db_min) * spec_rect.height();
        let db_step = if spec_rect.height() / ((db_max - db_min) / 10.0) >= 22.0 { 10.0 } else { 20.0 };
        let mut db = (db_min / db_step).ceil() * db_step;
        let small = FontId::proportional(11.5);
        while db <= db_max {
            let y = y_of(db);
            painter.hline(spec_rect.x_range(), y, Stroke::new(1.0, theme::GRID));
            if y > spec_rect.top() + 6.0 && y < spec_rect.bottom() - 4.0 {
                painter.text(pos2(db_rect.right() - 5.0, y), Align2::RIGHT_CENTER, fmt::num(db as f64, 0), small.clone(), theme::AXIS_TEXT);
            }
            db += db_step;
        }
        painter.text(pos2(db_rect.center().x - 2.0, db_rect.top() + 3.0), Align2::CENTER_TOP, "dBFS", small.clone(), theme::AXIS_TEXT);

        // Frequency grid (both panes) and axis labels.
        painter.rect_filled(axis_rect, 0.0, theme::AXIS_BG);
        let step = nice_step(self.view_span, spec_rect.width());
        let decimals = (-(step / 1e6).log10().floor()).max(0.0) as usize;
        let mut f = (f0 / step).ceil() * step;
        while f <= f1 {
            let x = x_of(f, spec_rect);
            painter.vline(x, spec_rect.y_range(), Stroke::new(1.0, theme::GRID));
            painter.vline(x, axis_rect.top()..=axis_rect.top() + 4.0, Stroke::new(1.0, theme::AXIS_TEXT));
            let label = fmt::mhz(f, decimals);
            if x - 30.0 > axis_rect.left() + DB_AXIS_W - 10.0 && x + 30.0 < axis_rect.right() + 10.0 {
                painter.text(pos2(x, axis_rect.center().y + 2.0), Align2::CENTER_CENTER, label, small.clone(), theme::AXIS_TEXT);
            }
            f += step;
        }
        painter.text(pos2(axis_rect.left() + DB_AXIS_W / 2.0, axis_rect.center().y + 2.0), Align2::CENTER_CENTER, "MHz", small.clone(), theme::AXIS_TEXT);

        // Spectrum trace.
        if self.has_frame() && self.frame_rate > 0 {
            let w = spec_rect.width().max(1.0) as usize;
            self.columns(w, f0, f1);
            let mut mesh = Mesh::default();
            mesh.reserve_vertices(2 * w);
            mesh.reserve_triangles(2 * w);
            let mut line: Vec<Pos2> = Vec::with_capacity(w);
            for (i, &v) in self.cols.iter().enumerate() {
                let x = spec_rect.left() + i as f32 + 0.5;
                let y = y_of(v).clamp(spec_rect.top(), spec_rect.bottom());
                mesh.colored_vertex(pos2(x, y), theme::SPECTRUM_FILL_TOP);
                mesh.colored_vertex(pos2(x, spec_rect.bottom()), theme::SPECTRUM_FILL_BOTTOM);
                if i > 0 {
                    let k = (2 * i) as u32;
                    mesh.add_triangle(k - 2, k - 1, k);
                    mesh.add_triangle(k - 1, k, k + 1);
                }
                line.push(pos2(x, y));
            }
            painter.add(Shape::mesh(mesh));
            painter.add(Shape::line(line, Stroke::new(1.2, theme::SPECTRUM_LINE)));
        } else {
            let msg = if inp.running { "Waiting for samples…" } else { "Press «Start reception» to begin receiving" };
            painter.text(spec_rect.center(), Align2::CENTER_CENTER, msg, FontId::proportional(16.0), theme::AXIS_TEXT);
        }

        // Squelch threshold.
        if let Some(sq) = inp.squelch {
            if sq > db_min && sq < db_max {
                let y = y_of(sq);
                let dash = Shape::dashed_line(&[pos2(spec_rect.left(), y), pos2(spec_rect.right(), y)], Stroke::new(1.0, theme::WARN), 6.0, 5.0);
                painter.extend(dash);
            }
        }

        // --- waterfall ---
        self.waterfall.paint(painter, wf_rect, f0, f1);
        let wf_gutter = Rect::from_x_y_ranges(full.left()..=wf_rect.left(), wf_rect.y_range());
        painter.rect_filled(wf_gutter, 0.0, theme::AXIS_BG);

        // Hardware centre (DC) marker on the axis.
        let xc = x_of(inp.center, axis_rect.with_min_x(spec_rect.left()));
        if xc >= spec_rect.left() && xc <= spec_rect.right() {
            let t = axis_rect.bottom();
            painter.add(Shape::convex_polygon(
                vec![pos2(xc - 5.0, t), pos2(xc + 5.0, t), pos2(xc, t - 6.0)],
                theme::ACCENT_DIM,
                Stroke::NONE,
            ));
        }

        // VFO band and line on both panes.
        let (b0, b1) = match inp.mode {
            Mode::Usb => (inp.vfo, inp.vfo + inp.bandwidth),
            Mode::Lsb => (inp.vfo - inp.bandwidth, inp.vfo),
            _ => (inp.vfo - inp.bandwidth / 2.0, inp.vfo + inp.bandwidth / 2.0),
        };
        for (r, fill) in [(spec_rect, theme::VFO_BAND), (wf_rect, theme::VFO_BAND.gamma_multiply(0.4))] {
            let xa = x_of(b0, r).max(r.left());
            let xb = x_of(b1, r).min(r.right());
            if xb > xa {
                let band = Rect::from_x_y_ranges(xa..=xb.max(xa + 1.0), r.y_range());
                painter.rect_filled(band, 0.0, fill);
                for x in [x_of(b0, r), x_of(b1, r)] {
                    if x >= r.left() && x <= r.right() {
                        painter.vline(x, r.y_range(), Stroke::new(1.0, theme::VFO_EDGE.gamma_multiply(0.6)));
                    }
                }
            }
            let xv = x_of(inp.vfo, r);
            if xv >= r.left() && xv <= r.right() {
                painter.vline(xv, r.y_range(), Stroke::new(1.0, theme::VFO_LINE));
            }
        }

        // --- interaction ---
        let id = ui.scope_id().with("plot");
        let spec_resp = ui.interact(spec_rect, id.with("spec"), Sense::click_and_drag());
        let wf_resp = ui.interact(wf_rect, id.with("wf"), Sense::click_and_drag());
        let axis_resp = ui.interact(axis_rect, id.with("axis"), Sense::drag());
        if axis_resp.hovered() || axis_resp.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
        }
        if axis_resp.dragged() {
            let dy = axis_resp.drag_delta().y;
            *spectrum_frac = ((spec_h + dy) / usable_h).clamp(0.15, 0.85);
        }

        for (resp, r) in [(&spec_resp, spec_rect), (&wf_resp, wf_rect)] {
            if resp.clicked() {
                if let Some(p) = resp.interact_pointer_pos() {
                    let f = f_of(p.x, r);
                    out.tune_to = Some(crate::tuning::step_from(f, inp.step_hz, 0));
                }
            }
            if resp.dragged() {
                let dx = resp.drag_delta().x as f64;
                self.view_center -= dx / r.width() as f64 * self.view_span;
                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            }
            if resp.hovered() {
                let notches = wheel_notches(ui, &mut self.wheel_acc);
                if notches != 0 {
                    if let Some(p) = resp.hover_pos() {
                        let fc = f_of(p.x, r);
                        let k = 0.8f64.powi(notches);
                        let new_span = (self.view_span * k).clamp(MIN_SPAN_HZ.max(inp.rate / 16_384.0), inp.rate);
                        let frac = ((p.x - r.left()) / r.width()) as f64;
                        self.view_span = new_span;
                        self.view_center = fc - (frac - 0.5) * new_span;
                    }
                }
                if let Some(p) = resp.hover_pos() {
                    self.hover(ui, inp, r, spec_rect, p, f_of(p.x, r));
                }
            }
        }
        self.clamp_view(inp.center, inp.rate);
        out
    }

    /// Hover readout: frequency (and level on the spectrum) at the cursor.
    fn hover(&self, ui: &Ui, inp: &PlotInput, r: Rect, spec_rect: Rect, p: Pos2, f: f64) {
        let painter = ui.painter();
        painter.vline(p.x, r.y_range(), Stroke::new(1.0, Color32::from_white_alpha(60)));
        let snapped = crate::tuning::step_from(f, inp.step_hz, 0);
        let mut text = fmt::mhz_auto(snapped);
        if r == spec_rect && !self.cols.is_empty() {
            let i = ((p.x - spec_rect.left()) as usize).min(self.cols.len() - 1);
            text.push_str(&format!("   {} dBFS", fmt::num(self.cols[i] as f64, 1)));
        }
        let font = FontId::proportional(13.0);
        let galley = painter.layout_no_wrap(text, font, theme::READOUT_FG);
        let size = galley.size() + vec2(10.0, 6.0);
        let mut pos = pos2(p.x + 12.0, r.top() + 8.0);
        if pos.x + size.x > r.right() {
            pos.x = p.x - 12.0 - size.x;
        }
        let bg = Rect::from_min_size(pos, size);
        painter.rect_filled(bg, 4.0, Color32::from_black_alpha(200));
        painter.galley(bg.min + vec2(5.0, 3.0), galley, theme::READOUT_FG);
    }

    /// Reduces the averaged bins to `w` pixel columns over `[f0, f1]`,
    /// taking the maximum of the bins under each column.
    fn columns(&mut self, w: usize, f0: f64, f1: f64) {
        self.cols.clear();
        self.cols.resize(w, etere_dsp::spectrum::FLOOR_DB);
        let n = self.avg.len();
        let bin_hz = self.frame_rate as f64 / n as f64;
        let lo = self.frame_center as f64 - self.frame_rate as f64 / 2.0;
        // Bin k is centred on lo + k * bin_hz.
        let pos = |f: f64| (f - lo) / bin_hz + 0.5;
        let px_hz = (f1 - f0) / w as f64;
        for (c, col) in self.cols.iter_mut().enumerate() {
            let fa = f0 + c as f64 * px_hz;
            let a = pos(fa).floor();
            let b = pos(fa + px_hz).floor().max(a);
            if b < 0.0 || a >= n as f64 {
                continue;
            }
            let a = a.max(0.0) as usize;
            let b = (b as usize).min(n - 1);
            *col = self.avg[a..=b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
    }

    /// Noise floor (median) and peak of the current averaged frame.
    pub fn floor_and_peak(&self) -> Option<(f32, f32)> {
        if self.avg.is_empty() {
            return None;
        }
        let mut v = self.avg.clone();
        let mid = v.len() / 2;
        let (_, median, _) = v.select_nth_unstable_by(mid, f32::total_cmp);
        let median = *median;
        let peak = self.avg.iter().copied().fold(f32::MIN, f32::max);
        Some((median, peak))
    }
}

/// 1/2/5 x 10^k step giving labels roughly every 100 px.
pub(super) fn nice_step(span: f64, px: f32) -> f64 {
    let target = span * 100.0 / px.max(50.0) as f64;
    let p = 10f64.powf(target.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * p >= target {
            return m * p;
        }
    }
    10.0 * p
}

#[cfg(test)]
mod tests {
    use super::nice_step;

    #[test]
    fn steps() {
        assert_eq!(nice_step(10e6, 1000.0), 1e6);
        assert_eq!(nice_step(2e6, 1000.0), 200e3);
        assert_eq!(nice_step(300e3, 1000.0), 50e3);
    }
}
