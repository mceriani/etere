//! The map of moving objects of the "Digitale" panel (aircraft, the
//! radiosonde's balloon): painter only, north up, the receiver at the centre
//! with three range rings when its position is set, otherwise centred on the
//! objects; each object an arrow along its track (a dot without one), its
//! trail and its name; the scale and "Posizione…" under it. The wheel
//! changes the scale (1-2-5 steps), a double click returns to the automatic
//! one. The "Cartina" toggle in the panel's header (`digipanel`) switches
//! the base map on under the rings (`basemap`); the map tells the header
//! whether it may (`DigiPanel::map_toggle`).

use eframe::egui::{self, Color32, FontId, RichText, Sense, Ui};

use etere_map::{Projection, MAX_DRAWN_KM};

use super::{fmt, geo, theme, EtereApp};

/// A beacon's line is this long, km (cut at the edge of the map), and the
/// map of the beacons shows at least this much around their middle.
const LINE_KM: f64 = 300.0;
const BEACON_KM: f64 = 60.0;
const BEACON: Color32 = Color32::from_rgb(255, 209, 102);
/// Width of the "Posizione…" button, points.
const POS_BTN_W: f32 = 86.0;

/// Screen position of `q` (lat, lon) on a map centred at `c` with `scale`
/// px per km (azimuthal equidistant: at its great-circle distance and
/// initial bearing from the centre); None near the antipode (beyond
/// `MAX_DRAWN_KM`), where nothing is drawn.
pub(super) fn screen_pos(c: egui::Pos2, scale: f64, proj: &Projection, q: (f64, f64)) -> Option<egui::Pos2> {
    let (x, y, d) = proj.km_dist(q.0, q.1);
    (d <= MAX_DRAWN_KM).then(|| c + egui::vec2((x * scale) as f32, (-y * scale) as f32))
}

/// One object on the map.
pub(super) struct MapObj<'a> {
    pub id: u64,
    pub name: String,
    pub pos: Option<(f64, f64)>,
    /// Earlier positions, oldest first (the current one is not repeated).
    pub trail: &'a [(f64, f64)],
    pub track_deg: Option<f32>,
    /// Radio beacons: the direction of the line drawn from it, degrees from
    /// north there (none: drawn grey).
    pub line_deg: Option<f64>,
}

/// How the map fits and labels its objects.
pub(super) struct MapStyle {
    /// The automatic scale (and, without the receiver's position, the
    /// centre) take every point drawn, trails included: a track is shown
    /// whole. Otherwise the scale fits the nearest three quarters of the
    /// current positions and the centre is their mean (aircraft).
    pub fit_all: bool,
    /// Radio beacons: triangles with their lines, centred on themselves; no
    /// circles and no receiver (where the lines cross is for the user to
    /// see: it is not worked out, nor is a position marked).
    pub beacons: bool,
    /// "you" beside the receiver's dot.
    pub rx_label: bool,
    /// Said in the middle when no object has a position.
    pub empty: &'static str,
    /// Test output: what the map is centred on without the receiver.
    pub centred_on: &'static str,
    /// The base map needs the receiver's position (aircraft: without it
    /// the centre is a mean of the aircraft and moves all the time).
    pub map_needs_rx: bool,
}

impl EtereApp {
    /// Draws the map in a `side` x `side` square; returns the object
    /// clicked. `sel`: the selected object (drawn on top, always named);
    /// `tip`: the hover text of object `i`.
    pub(super) fn track_map(&mut self, ui: &mut Ui, side: f32, objs: &[MapObj<'_>], sel: Option<u64>, style: &MapStyle, tip_of: &dyn Fn(usize) -> String) -> Option<u64> {
        const STRIP: f32 = 22.0;
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(side, side), Sense::click());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 3.0, theme::PLOT_BG);
        let disc = egui::Rect::from_min_size(rect.min, egui::vec2(side, side - STRIP));
        let c = disc.center();
        let radius = (disc.height() * 0.5 - 14.0).max(20.0);
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon).filter(|_| !style.beacons);
        let points = || objs.iter().flat_map(|o| o.trail.iter().copied().chain(o.pos));
        let centre = rx.or_else(|| {
            if style.fit_all {
                let (mut a0, mut a1, mut o0, mut o1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                for q in points() {
                    (a0, a1, o0, o1) = (a0.min(q.0), a1.max(q.0), o0.min(q.1), o1.max(q.1));
                }
                a0.is_finite().then_some((0.5 * (a0 + a1), 0.5 * (o0 + o1)))
            } else {
                let (n, sa, so) = objs.iter().filter_map(|o| o.pos).fold((0.0, 0.0, 0.0), |(n, a, o), q| (n + 1.0, a + q.0, o + q.1));
                (n > 0.0).then(|| (sa / n, so / n))
            }
        });
        let (ca, co) = centre.unwrap_or((0.0, 0.0));
        // Azimuthal equidistant projection around the centre, km east /
        // north (the base map uses the same one): the distance from the
        // centre is the great-circle distance. Points beyond MAX_DRAWN_KM
        // are neither drawn nor fitted.
        let proj = Projection::new(ca, co);
        let dist = |q: (f64, f64)| {
            let d = proj.km_dist(q.0, q.1).2;
            (d <= MAX_DRAWN_KM).then_some(d)
        };
        let map_allowed = centre.is_some() && (rx.is_some() || !style.map_needs_rx);
        let map_on = self.settings.base_map && map_allowed;
        let auto_step = if style.beacons {
            // Room for the lines beside the stations.
            geo::ring_step((1.8 * points().filter_map(dist).fold(0.0, f64::max)).max(BEACON_KM))
        } else if style.fit_all {
            geo::ring_step(points().filter_map(dist).fold(0.0, f64::max))
        } else {
            let mut far = [0.0f64; 64];
            let mut nf = 0;
            for d in objs.iter().filter_map(|o| o.pos).filter_map(dist) {
                if nf < far.len() {
                    far[nf] = d;
                    nf += 1;
                }
            }
            geo::ring_step(geo::fit_distance(&far[..nf]))
        };
        if resp.hovered() {
            let steps = super::digipanel::wheel_steps(ui, &mut self.digi.wheel_acc);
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
        let scale = radius as f64 / (3.0 * step);
        // The base map's square: half-width in km.
        let map_radius_km = f64::from(disc.width()) * 0.5 / scale;
        // Without the receiver the centre follows the objects: the map's
        // own centre is kept while it is within 2 % of the radius.
        let draw_proj = if map_on && rx.is_none() {
            let (a, o) = self.basemap.held_centre((ca, co), map_radius_km);
            Projection::new(a, o)
        } else {
            proj
        };
        let to_screen = |q: (f64, f64)| screen_pos(c, scale, &draw_proj, q);
        let dec = if step < 1.0 { 1 } else { 0 };
        // A small map (narrow window): no ring labels, scale or other names.
        let tiny = side < 150.0;
        // Ring labels in km, on the north-east diagonal (where the base
        // map's place names keep off, with "N").
        let ring_label = |k: usize| {
            let r = radius * k as f32 / 3.0;
            let at = c + egui::vec2(r * std::f32::consts::FRAC_1_SQRT_2 + 2.0, -r * std::f32::consts::FRAC_1_SQRT_2 - 1.0);
            (rx.is_some() && !tiny && at.x + 40.0 <= rect.right()).then_some(at)
        };
        let t_map = std::time::Instant::now();
        if map_on {
            let mut avoid = [egui::Rect::NOTHING; 4];
            for (k, a) in avoid.iter_mut().take(3).enumerate() {
                if let Some(at) = ring_label(k + 1) {
                    *a = egui::Rect::from_min_max(at - egui::vec2(0.0, 13.0), at + egui::vec2(48.0, 0.0));
                }
            }
            avoid[3] = egui::Rect::from_center_size(egui::pos2(c.x, c.y - radius - 7.0), egui::vec2(12.0, 14.0));
            self.basemap.paint(&p.with_clip_rect(disc.intersect(p.clip_rect())), disc, (draw_proj.lat0, draw_proj.lon0), map_radius_km, &avoid);
        }
        self.basemap.note_frame(t_map.elapsed(), disc);
        let grid = egui::Stroke::new(1.0, theme::GRID);
        if !style.beacons {
            p.line_segment([egui::pos2(c.x, c.y - radius), egui::pos2(c.x, c.y + radius)], grid);
            p.line_segment([egui::pos2(c.x - radius, c.y), egui::pos2(c.x + radius, c.y)], grid);
        }
        let small = FontId::proportional(11.0);
        for k in (1..=3).filter(|_| !style.beacons) {
            let r = radius * k as f32 / 3.0;
            p.circle_stroke(c, r, egui::Stroke::new(1.0, Color32::from_rgb(70, 80, 92)));
            if let Some(at) = ring_label(k) {
                p.text(at, egui::Align2::LEFT_BOTTOM, format!("{} km", fmt::num(step * k as f64, dec)), small.clone(), theme::READOUT_DIM);
            }
        }
        p.text(egui::pos2(c.x, c.y - radius - 1.0), egui::Align2::CENTER_BOTTOM, "N", FontId::proportional(11.5), theme::AXIS_TEXT);
        // Long form only where it fits left of "Posizione…".
        let room = side - POS_BTN_W - 4.0 - 6.0 - 8.0;
        let long = if style.beacons { format!("{} km", fmt::num(step, dec)) } else { format!("circles every {} km", fmt::num(step, dec)) };
        let scale_font = FontId::proportional(11.5);
        let fits = |t: &str| p.layout_no_wrap(t.to_string(), scale_font.clone(), theme::AXIS_TEXT).size().x <= room;
        let scale_text = if fits(&long) { long } else { format!("{} km", fmt::num(step, dec)) };
        let manual = self.digi.map_step.is_some();
        self.digi.map_scale = format!("{} / {} / {} km ({}){}", fmt::num(step, dec), fmt::num(2.0 * step, dec), fmt::num(3.0 * step, dec), if manual { "chosen with the wheel" } else { "automatic" }, if rx.is_some() { "" } else { style.centred_on });
        let strip_y = rect.bottom() - STRIP * 0.5;
        if style.beacons && !tiny {
            // No circles: the scale as a bar.
            let (x, y) = (disc.left() + 8.0, disc.bottom() - 6.0);
            let w = (step * scale) as f32;
            let s = egui::Stroke::new(1.0, theme::AXIS_TEXT);
            p.line_segment([egui::pos2(x, y), egui::pos2(x + w, y)], s);
            for x in [x, x + w] {
                p.line_segment([egui::pos2(x, y - 3.0), egui::pos2(x, y)], s);
            }
        }
        if fits(&scale_text) {
            p.text(egui::pos2(rect.left() + 6.0, strip_y), egui::Align2::LEFT_CENTER, &scale_text, scale_font.clone(), if manual { theme::ACCENT } else { theme::AXIS_TEXT });
        }
        if rx.is_some() {
            p.circle_filled(c, 3.5, Color32::WHITE);
            if style.rx_label && !tiny {
                p.text(c - egui::vec2(7.0, 0.0), egui::Align2::RIGHT_CENTER, "you", FontId::proportional(11.5), theme::READOUT_FG);
            }
        }
        let inside = |q: egui::Pos2| disc.shrink(2.0).contains(q);
        let hover = resp.hover_pos();
        let mut picked = None;
        let mut tip: Option<(u64, String)> = None;
        // Trails first, then the objects, then the names (the selected one
        // last: drawn on top).
        let order = objs.iter().enumerate().filter(|(_, q)| q.pos.is_some() && Some(q.id) != sel).chain(objs.iter().enumerate().filter(|(_, q)| q.pos.is_some() && Some(q.id) == sel));
        let trail_c = Color32::from_rgb(60, 110, 140);
        for (_, q) in order.clone() {
            let col = if Some(q.id) == sel { theme::WARN.gamma_multiply(0.6) } else { trail_c };
            let mut last: Option<egui::Pos2> = None;
            for &t in q.trail.iter().chain(q.pos.iter()) {
                let s = to_screen(t);
                if let (Some(l), Some(s)) = (last, s) {
                    if inside(l) && inside(s) {
                        p.line_segment([l, s], egui::Stroke::new(1.2, col));
                    }
                }
                last = s;
            }
        }
        // The beacons' lines: from each, the way the receiver is.
        if style.beacons {
            let lines = p.with_clip_rect(disc.intersect(p.clip_rect()));
            for (_, q) in order.clone() {
                let (Some(from), Some(deg)) = (q.pos, q.line_deg) else { continue };
                let stroke = if Some(q.id) == sel { egui::Stroke::new(2.0, theme::ACCENT) } else { egui::Stroke::new(1.5, Color32::from_rgb(150, 158, 168)) };
                let pts: Vec<egui::Pos2> = (0..=30).map_while(|k| to_screen(geo::destination(from, deg, LINE_KM / 30.0 * f64::from(k)))).collect();
                lines.add(egui::Shape::line(pts, stroke));
            }
        }
        // Name beside the object, on the left near the right edge.
        let label = |q: &MapObj<'_>, s: egui::Pos2| {
            let w = q.name.len() as f32 * 7.0;
            let gap = 10.0;
            let (at, align) = if s.x + gap + w > rect.right() - 2.0 { (s - egui::vec2(gap, 0.0), egui::Align2::RIGHT_CENTER) } else { (s + egui::vec2(gap, 0.0), egui::Align2::LEFT_CENTER) };
            (at, align, align.anchor_size(at, egui::vec2(w, 13.0)))
        };
        let mut labels = [egui::Rect::NOTHING; 64];
        let mut nl = 0;
        // The selected object's name is always shown: the others give way.
        if let Some(q) = objs.iter().find(|q| Some(q.id) == sel) {
            if let Some(s) = q.pos.and_then(to_screen) {
                labels[0] = label(q, s).2;
                nl = 1;
            }
        }
        for (i, q) in order {
            let Some(s) = q.pos.and_then(to_screen) else { continue };
            if !inside(s) {
                continue;
            }
            let is_sel = Some(q.id) == sel;
            let col = match (style.beacons, q.line_deg) {
                (true, Some(_)) => BEACON,
                (true, None) => theme::READOUT_DIM,
                _ if is_sel => theme::WARN,
                _ => theme::ACCENT,
            };
            match q.track_deg {
                _ if style.beacons => {
                    let h = if is_sel { 7.0 } else { 6.0 };
                    p.add(egui::Shape::convex_polygon(vec![s + egui::vec2(0.0, -h), s + egui::vec2(h, 0.8 * h), s + egui::vec2(-h, 0.8 * h)], col, egui::Stroke::NONE));
                }
                Some(t) => {
                    let (sn, cs) = t.to_radians().sin_cos();
                    let d = egui::vec2(sn, -cs);
                    let n = egui::vec2(-d.y, d.x);
                    let len = if is_sel { 9.0 } else { 7.5 };
                    let tipp = s + d * len;
                    let back = s - d * len * 0.8;
                    p.add(egui::Shape::convex_polygon(vec![tipp, back + n * len * 0.6, s - d * len * 0.35, back - n * len * 0.6], col, egui::Stroke::NONE));
                }
                None => {
                    p.circle_filled(s, if is_sel { 5.0 } else { 4.0 }, col);
                }
            }
            let (at, align, r) = label(q, s);
            if is_sel || (!tiny && !labels[..nl].iter().any(|l| l.intersects(r))) {
                if !is_sel && nl < labels.len() {
                    labels[nl] = r;
                    nl += 1;
                }
                p.text(at, align, &q.name, FontId::proportional(11.5), match (is_sel, style.beacons, q.line_deg) {
                    (true, false, _) => theme::WARN,
                    (false, true, None) => theme::AXIS_TEXT,
                    _ => theme::READOUT_FG,
                });
            }
            if hover.is_some_and(|h| h.distance(s) <= 9.0) {
                tip = Some((q.id, tip_of(i)));
            }
        }
        if let Some((a, t)) = tip {
            if resp.clicked() {
                picked = Some(a);
            }
            self.digi.map_tip = Some(t.replace('\n', " | "));
            resp.clone().on_hover_text(t);
        }
        if objs.iter().all(|q| q.pos.is_none()) {
            p.text(c + egui::vec2(0.0, 18.0), egui::Align2::CENTER_TOP, style.empty, FontId::proportional(12.0), theme::AXIS_TEXT);
        }
        // Test runs (screenshot mode only): the square, the centre and
        // scale, and where the first objects were drawn (distance from the
        // centre on screen, in px and km, against the great-circle distance).
        if self.screenshot.is_some() {
            let mut drawn = format!("map drawn: side {side:.0} px, centre {:.1},{:.1}, {:.6} px/km, centre of the projection {:.5},{:.5}", c.x, c.y, scale, draw_proj.lat0, draw_proj.lon0);
            for (i, q) in objs.iter().enumerate().filter(|(_, q)| q.pos.is_some()).take(8) {
                let Some(pos) = q.pos else { continue };
                match to_screen(pos) {
                    Some(s) => {
                        let r = s.distance(c) as f64;
                        drawn.push_str(&format!(" | object {}: {:.5},{:.5} at {:.1},{:.1}, {:.1} px from the centre = {:.1} km, distance {:.1} km", i + 1, pos.0, pos.1, s.x, s.y, r, r / scale, geo::distance_km(draw_proj.lat0, draw_proj.lon0, pos.0, pos.1)));
                    }
                    None => drawn.push_str(&format!(" | object {}: beyond {MAX_DRAWN_KM} km, not drawn", i + 1)),
                }
            }
            self.digi.map_drawn = drawn;
        }
        // "Cartina" is in the panel's header: it may be switched on here.
        // (The beacons' map is empty until one of them has a name.)
        self.digi.map_toggle = (map_allowed || !style.beacons).then_some(map_allowed);
        // "Posizione…": the receiver's position, typed by the user.
        let btn = egui::Rect::from_min_size(egui::pos2(rect.right() - POS_BTN_W - 4.0, rect.bottom() - STRIP + 2.0), egui::vec2(POS_BTN_W, STRIP - 5.0));
        if ui
            .put(btn, egui::Button::new(RichText::new("Position…").size(12.0)))
            .on_hover_text("Receiver position (latitude and longitude in decimal degrees): centre of the map and distances. Stays on this PC.")
            .clicked()
        {
            let f = |v: Option<f64>| v.map(|v| fmt::num(v, 4)).unwrap_or_default();
            self.digi.pos_edit = Some((f(self.settings.receiver_lat), f(self.settings.receiver_lon)));
            self.digi.pos_error = None;
        }
        picked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check C: places of the Milano 400 km view land where the map would
    /// draw an object at the same coordinates (within 0.5 px).
    #[test]
    fn base_map_and_objects_agree() {
        let (ca, co) = (45.4642, 9.19);
        let side = 800.0f32;
        let radius_km = 400.0;
        let mut m = etere_map::Map::builtin();
        let v = m.view(&etere_map::ViewSpec { lat: ca, lon: co, radius_km, side_px: f64::from(side) }).unwrap();
        assert!(v.places.len() >= 20, "{} places", v.places.len());
        let c = egui::pos2(400.0, 389.0);
        // As trackmap computes it: rings radius / (3 step); the map's half-width.
        let radius_px = 375.0f32;
        let step = 2.0 * radius_km * f64::from(radius_px) / (3.0 * f64::from(side));
        let scale = radius_px as f64 / (3.0 * step);
        let map_radius_km = f64::from(side) * 0.5 / scale;
        let map_scale = (f64::from(side) * 0.5 / map_radius_km) as f32;
        let proj = Projection::new(ca, co);
        let mut worst = 0.0f32;
        for p in v.places.iter().take(20) {
            let a = super::super::basemap::screen(c, map_scale, p.pos);
            let b = screen_pos(c, scale, &proj, (p.lat, p.lon)).unwrap();
            worst = worst.max(a.distance(b));
        }
        println!("20 places, worst difference {worst:.4} px");
        assert!(worst < 0.5);
    }
}
