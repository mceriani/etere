//! Central plot while scanning: the composite spectrum of the scan range
//! (current pass and max-hold) with the detected signals marked. Wheel zooms
//! around the cursor, drag pans.

use eframe::egui::{pos2, Align2, Color32, CursorIcon, FontId, Pos2, Rect, Sense, Shape, Stroke, Ui};
use etere_dsp::scan::Trace;

use super::freq::wheel_notches;
use super::{fmt, plot, theme, EtereApp};

const DB_AXIS_W: f32 = 46.0;
const FREQ_AXIS_H: f32 = 22.0;

impl EtereApp {
    pub(super) fn scan_plot(&mut self, ui: &mut Ui) {
        let full = ui.available_rect_before_wrap();
        ui.allocate_rect(full, Sense::hover());
        let plot_rect = Rect::from_min_max(pos2(full.left() + DB_AXIS_W, full.top() + 22.0), pos2(full.right(), full.bottom() - FREQ_AXIS_H));
        let axis_rect = Rect::from_min_max(pos2(full.left(), plot_rect.bottom()), full.max);
        let db_rect = Rect::from_x_y_ranges(full.left()..=plot_rect.left(), plot_rect.y_range());
        let title_rect = Rect::from_min_max(full.min, pos2(full.right(), plot_rect.top()));

        let (lo, hi) = self.scan.range;
        let span_max = hi - lo;
        let min_span = 20_000.0f64.min(span_max);
        self.scan.view_span = self.scan.view_span.clamp(min_span, span_max);
        let half = self.scan.view_span / 2.0;
        self.scan.view_center = self.scan.view_center.clamp(lo + half, hi - half);
        let f0 = self.scan.view_center - half;
        let f1 = self.scan.view_center + half;
        let x_of = |f: f64| plot_rect.left() + ((f - f0) / (f1 - f0)) as f32 * plot_rect.width();
        let f_of = |x: f32| f0 + ((x - plot_rect.left()) / plot_rect.width()) as f64 * (f1 - f0);

        let painter = ui.painter();
        painter.rect_filled(full, 0.0, theme::AXIS_BG);
        painter.rect_filled(plot_rect, 0.0, theme::PLOT_BG);
        let title = painter.layout_no_wrap(
            format!("Scan {} – {} MHz · {}", fmt::num(lo / 1e6, 3), fmt::num(hi / 1e6, 3), self.scan_progress_text()),
            FontId::proportional(13.0),
            theme::READOUT_FG,
        );
        let legend = painter.layout_no_wrap(
            "dB over noise · light blue: last pass · grey: maximum".to_string(),
            FontId::proportional(11.5),
            theme::AXIS_TEXT,
        );
        let legend_short = painter.layout_no_wrap("dB over noise".to_string(), FontId::proportional(11.5), theme::AXIS_TEXT);
        let tw = title.size().x;
        painter.galley(pos2(title_rect.left() + 8.0, title_rect.center().y - title.size().y / 2.0), title, theme::READOUT_FG);
        // The legend only where it fits beside the title (never overlapping).
        let room = title_rect.width() - 8.0 - tw - 24.0;
        let legend = if legend.size().x <= room { Some(legend) } else if legend_short.size().x <= room { Some(legend_short) } else { None };
        if let Some(l) = legend {
            let pos = pos2(title_rect.right() - 8.0 - l.size().x, title_rect.center().y - l.size().y / 2.0);
            painter.galley(pos, l, theme::AXIS_TEXT);
        }

        // The composite holds dB over the local noise floor (gains differ per tuning).
        let (db_min, db_max) = (-5.0f32, 65.0f32);
        let y_of = |db: f32| plot_rect.bottom() - (db - db_min) / (db_max - db_min) * plot_rect.height();
        let small = FontId::proportional(11.5);
        let mut db = (db_min / 10.0).ceil() * 10.0;
        while db <= db_max {
            let y = y_of(db);
            painter.hline(plot_rect.x_range(), y, Stroke::new(1.0, theme::GRID));
            painter.text(pos2(db_rect.right() - 5.0, y), Align2::RIGHT_CENTER, fmt::num(db as f64 + 0.0, 0), small.clone(), theme::AXIS_TEXT);
            db += 10.0;
        }
        let step = plot::nice_step(f1 - f0, plot_rect.width());
        let decimals = (-(step / 1e6).log10().floor()).max(0.0) as usize;
        let mut f = (f0 / step).ceil() * step;
        while f <= f1 {
            let x = x_of(f);
            painter.vline(x, plot_rect.y_range(), Stroke::new(1.0, theme::GRID));
            if x > plot_rect.left() + 20.0 && x < plot_rect.right() - 20.0 {
                painter.text(pos2(x, axis_rect.center().y), Align2::CENTER_CENTER, fmt::mhz(f, decimals), small.clone(), theme::AXIS_TEXT);
            }
            f += step;
        }
        painter.text(pos2(axis_rect.left() + DB_AXIS_W / 2.0, axis_rect.center().y), Align2::CENTER_CENTER, "MHz", small, theme::AXIS_TEXT);

        // Traces from the composite (rendered under the lock, a few k columns).
        let w = plot_rect.width().max(1.0) as usize;
        let mut last = vec![f32::NEG_INFINITY; w];
        let mut max = vec![f32::NEG_INFINITY; w];
        if let Some(e) = &self.engine {
            let s = e.shared.lock_scan();
            if let Some(sc) = s.scanner.as_ref() {
                sc.composite().render(f0, f1, Trace::Last, &mut last);
                sc.composite().render(f0, f1, Trace::MaxHold, &mut max);
            }
        }
        let line = |v: &[f32]| -> Vec<Vec<Pos2>> {
            // Break the polyline where there is no data yet.
            let mut parts = Vec::new();
            let mut cur = Vec::new();
            for (i, &d) in v.iter().enumerate() {
                if d.is_finite() {
                    cur.push(pos2(plot_rect.left() + i as f32 + 0.5, y_of(d).clamp(plot_rect.top(), plot_rect.bottom())));
                } else if !cur.is_empty() {
                    parts.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                parts.push(cur);
            }
            parts
        };
        for p in line(&max) {
            painter.add(Shape::line(p, Stroke::new(1.0, Color32::from_gray(110))));
        }
        for p in line(&last) {
            painter.add(Shape::line(p, Stroke::new(1.2, theme::SPECTRUM_LINE)));
        }
        // Detections.
        for e in &self.scan.entries {
            if e.hi_hz < f0 || e.lo_hz > f1 || !crate::scanfmt::visible(e, crate::scanfmt::Show::default()) {
                continue;
            }
            let xa = x_of(e.lo_hz).max(plot_rect.left());
            let xb = x_of(e.hi_hz).min(plot_rect.right()).max(xa + 2.0);
            let measured = e.identification.is_some_and(|i| i.measured);
            let color = if measured { Color32::from_rgba_unmultiplied(90, 200, 250, 45) } else { Color32::from_rgba_unmultiplied(255, 200, 60, 35) };
            painter.rect_filled(Rect::from_x_y_ranges(xa..=xb, plot_rect.y_range()), 0.0, color);
            let y = y_of(e.snr_db).clamp(plot_rect.top() + 8.0, plot_rect.bottom());
            let xm = (xa + xb) / 2.0;
            painter.add(Shape::convex_polygon(
                vec![pos2(xm - 4.0, y - 9.0), pos2(xm + 4.0, y - 9.0), pos2(xm, y - 3.0)],
                if measured { theme::ACCENT } else { theme::WARN },
                Stroke::NONE,
            ));
        }

        // Interaction: wheel zoom, drag pan, hover readout.
        let resp = ui.interact(plot_rect, ui.scope_id().with("scanplot"), Sense::click_and_drag());
        if resp.dragged() {
            self.scan.view_center -= resp.drag_delta().x as f64 / plot_rect.width() as f64 * self.scan.view_span;
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        }
        if resp.hovered() {
            let notches = wheel_notches(ui, &mut 0.0);
            if let Some(p) = resp.hover_pos() {
                if notches != 0 {
                    let fc = f_of(p.x);
                    let new_span = (self.scan.view_span * 0.8f64.powi(notches)).clamp(min_span, span_max);
                    let frac = ((p.x - plot_rect.left()) / plot_rect.width()) as f64;
                    self.scan.view_span = new_span;
                    self.scan.view_center = fc - (frac - 0.5) * new_span;
                }
                let i = ((p.x - plot_rect.left()) as usize).min(w - 1);
                let lvl = if last[i].is_finite() { format!("   {} dB over noise", fmt::num(last[i] as f64, 1)) } else { String::new() };
                let painter = ui.painter();
                painter.vline(p.x, plot_rect.y_range(), Stroke::new(1.0, Color32::from_white_alpha(60)));
                painter.text(
                    pos2(p.x + 10.0, plot_rect.top() + 10.0),
                    Align2::LEFT_TOP,
                    format!("{}{lvl}", fmt::mhz_auto(f_of(p.x))),
                    FontId::proportional(13.0),
                    theme::READOUT_FG,
                );
            }
        }
    }

    /// The list's count (what its toggles show), then every detection.
    fn scan_progress_text(&self) -> String {
        let show = self.scan.show;
        let shown = self.scan.entries.iter().filter(|e| crate::scanfmt::visible(e, show)).count();
        format!("{shown} signals ({} detections in all)", self.scan.entries.len())
    }
}
