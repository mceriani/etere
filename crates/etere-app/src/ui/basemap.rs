//! "Cartina": the base map under the radar-style maps (coastlines,
//! borders, lakes, rivers, main roads, places; crate `etere-map`). Dim, so
//! that rings, objects, trails and their names stay on top.
//!
//! Nothing of the map file is parsed until the map is first switched on.
//! The view is rebuilt only when the centre, the radius, the size or the
//! screen position change; between rebuilds a frame only re-adds the
//! cached, already tessellated mesh (an `Arc`) and the labels at their
//! cached places (text laid out through egui's galley cache: a galley kept
//! across frames could point into a font atlas egui has since cleared).

use std::sync::Arc;
use std::time::Duration;

use eframe::egui::epaint::{Mesh, PathShape, TessellationOptions, Tessellator};
use eframe::egui::{self, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke};
use etere_map::{Map, Projection, View, ViewSpec};

/// At most this many place names per view.
const MAX_LABELS: usize = 40;
/// Smallest distance between consecutive line points drawn, points.
const MIN_STEP: f32 = 1.0;
/// A centre that moved less than this share of the radius keeps the map.
const FOLLOW_SHARE: f64 = 0.02;

const LAKE_FILL: Color32 = Color32::from_rgb(20, 33, 50);
const LAKE_SHORE: Color32 = Color32::from_rgb(36, 62, 92);
const RIVER: Color32 = Color32::from_rgb(34, 64, 100);
const COAST: Color32 = Color32::from_rgb(62, 82, 100);
const NATIONAL: Color32 = Color32::from_rgb(92, 94, 100);
const INTERNAL: Color32 = Color32::from_rgb(48, 52, 58);
const ROAD: Color32 = Color32::from_rgb(80, 66, 46);
const PLACE_MAIN: Color32 = Color32::from_rgb(150, 156, 164);
const PLACE: Color32 = Color32::from_rgb(100, 106, 114);
/// Places of this rank or lower (more important) are brighter.
const MAIN_RANK: u8 = 50;

fn layer_style(layer: u8) -> (Color32, bool) {
    match layer {
        etere_map::COASTLINE => (COAST, false),
        etere_map::LAKES => (LAKE_SHORE, false),
        etere_map::RIVERS => (RIVER, false),
        etere_map::NATIONAL_BORDERS => (NATIONAL, true),
        etere_map::INTERNAL_BORDERS => (INTERNAL, false),
        _ => (ROAD, false),
    }
}

/// What a view was built for.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    centre: (f64, f64),
    radius_km: f64,
    side: f32,
}

struct Cache {
    key: Key,
    view: View,
    /// Where the mesh and labels were laid out.
    rect: Rect,
    ppp: f32,
    mesh: Arc<Mesh>,
    /// Top-left corner, name, colour.
    labels: Vec<Label>,
}

/// The base map of the window: reader (created on first use) and cache.
#[derive(Default)]
pub(crate) struct BaseMap {
    map: Option<Map<'static>>,
    cache: Option<Cache>,
    error: Option<String>,
    /// Map drawing time over the frames that drew a radar map (test output).
    time: Duration,
    frames: u64,
    builds: u64,
    /// The last map square drawn (test output).
    last_rect: Option<Rect>,
}

/// Screen position of map coordinates (km east, north).
#[inline]
pub(super) fn screen(c: Pos2, scale: f32, p: [f32; 2]) -> Pos2 {
    egui::pos2(c.x + p[0] * scale, c.y - p[1] * scale)
}

/// Tessellates a view (lake fill, lines, place dots) for a square of
/// half-width `radius_km` centred at `c` with `scale` px per km; only what
/// touches `clip` is kept.
pub(crate) fn build_mesh(view: &View, c: Pos2, scale: f32, clip: Rect, ppp: f32, dots: &[(Pos2, Color32)]) -> Mesh {
    let mut mesh = Mesh::default();
    // Lakes: triangles as they are (no outline feathering: the shore line
    // is drawn over them).
    let base = mesh.vertices.len() as u32;
    for &v in &view.lake_vertices {
        mesh.colored_vertex(screen(c, scale, v), LAKE_FILL);
    }
    for t in &view.lake_triangles {
        let p = t.map(|i| mesh.vertices[(base + i) as usize].pos);
        let bb = Rect::from_points(&p);
        if bb.intersects(clip) {
            mesh.add_triangle(base + t[0], base + t[1], base + t[2]);
        }
    }
    if mesh.indices.is_empty() {
        mesh.vertices.clear();
    }
    let mut tess = Tessellator::new(ppp, TessellationOptions::default(), [1, 1], Vec::new());
    tess.set_clip_rect(clip);
    let mut pts: Vec<Pos2> = Vec::new();
    let mut dashes: Vec<Shape> = Vec::new();
    // Lines are cut to the runs of segments that touch the square, and
    // points closer than MIN_STEP to the last one kept are skipped (the
    // mesh egui copies every frame stays small at large scales).
    let near = clip.expand(2.0);
    let mut emit = |pts: &mut Vec<Pos2>, layer: u8, mesh: &mut Mesh| {
        if pts.len() >= 2 {
            let (col, dashed) = layer_style(layer);
            let stroke = Stroke::new(1.0, col);
            if dashed {
                dashes.clear();
                Shape::dashed_line_many(pts, stroke, 4.0, 3.0, &mut dashes);
                for d in dashes.drain(..) {
                    tess.tessellate_shape(d, mesh);
                }
            } else {
                tess.tessellate_path(&PathShape::line(std::mem::take(pts), stroke), mesh);
            }
        }
        pts.clear();
    };
    for l in &view.lines {
        let s = &view.points[l.start as usize..(l.start + l.len) as usize];
        pts.clear();
        let mut prev = screen(c, scale, s[0]);
        let mut last_kept = prev;
        for (i, &q) in s.iter().enumerate().skip(1) {
            let p = screen(c, scale, q);
            if Rect::from_two_pos(prev, p).intersects(near) {
                if pts.is_empty() {
                    pts.push(prev);
                    last_kept = prev;
                }
                if p.distance(last_kept) >= MIN_STEP || i + 1 == s.len() {
                    pts.push(p);
                    last_kept = p;
                }
            } else if !pts.is_empty() {
                // Leaving the square: end this run at `prev`.
                if last_kept != prev {
                    pts.push(prev);
                }
                emit(&mut pts, l.layer, &mut mesh);
            }
            prev = p;
        }
        if last_kept != prev && !pts.is_empty() {
            pts.push(prev);
        }
        emit(&mut pts, l.layer, &mut mesh);
    }
    for &(p, col) in dots {
        tess.tessellate_shape(Shape::circle_filled(p, 1.8, col), &mut mesh);
    }
    mesh.vertices.shrink_to_fit();
    mesh.indices.shrink_to_fit();
    mesh
}

impl BaseMap {
    /// The centre to draw around: the map's own centre while `centre` is
    /// within 2 % of the radius of it (a moving sonde does not rebuild
    /// the map every frame), otherwise `centre`.
    pub(crate) fn held_centre(&self, centre: (f64, f64), radius_km: f64) -> (f64, f64) {
        match &self.cache {
            Some(c) if c.key.radius_km == radius_km => {
                let (x, y) = Projection::new(c.key.centre.0, c.key.centre.1).km(centre.0, centre.1);
                if x.hypot(y) < FOLLOW_SHARE * radius_km {
                    c.key.centre
                } else {
                    centre
                }
            }
            _ => centre,
        }
    }

    /// Counts the time of one radar-map frame spent on the map (also when
    /// it is off: then nearly nothing).
    pub(crate) fn note_frame(&mut self, t: Duration, rect: Rect) {
        self.last_rect = Some(rect);
        self.time += t;
        self.frames += 1;
    }

    /// Test output: frames, mean µs per frame, view builds.
    pub(crate) fn frame_report(&self) -> Option<String> {
        (self.frames > 0).then(|| {
            format!(
                "base map: mean time per frame {:.1} µs over {} frames, views built {}, reader memory {} bytes, cache {} bytes, box {:.0},{:.0}-{:.0},{:.0}",
                self.time.as_secs_f64() * 1e6 / self.frames as f64,
                self.frames,
                self.builds,
                self.map.as_ref().map_or(0, |m| m.bytes_held()),
                self.cache_bytes(),
                self.last_rect.unwrap_or(Rect::ZERO).min.x,
                self.last_rect.unwrap_or(Rect::ZERO).min.y,
                self.last_rect.unwrap_or(Rect::ZERO).max.x,
                self.last_rect.unwrap_or(Rect::ZERO).max.y
            )
        })
    }

    fn cache_bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| {
            c.view.bytes_held()
                + c.mesh.vertices.capacity() * std::mem::size_of::<egui::epaint::Vertex>()
                + c.mesh.indices.capacity() * 4
                // Labels: an estimate (the galleys are shared with egui's cache).
                + c.labels.iter().map(|l| l.1.capacity()).sum::<usize>()
                + c.labels.capacity() * std::mem::size_of::<Label>()
        })
    }

    /// The reason the map could not be drawn, if any.
    pub(crate) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Draws the map under a radar view: `rect` is the square (its centre
    /// is `centre`), `radius_km` the distance from the centre to the middle
    /// of its left and right edges; `avoid`: places where no place name
    /// may go (the view's own labels; they depend only on the other
    /// arguments). Clipped to `rect`.
    pub(crate) fn paint(&mut self, painter: &Painter, rect: Rect, centre: (f64, f64), radius_km: f64, avoid: &[Rect]) {
        if self.error.is_some() || radius_km.is_nan() || radius_km <= 0.0 || !rect.is_positive() {
            return;
        }
        let key = Key { centre, radius_km, side: rect.width() };
        let ppp = painter.ctx().pixels_per_point();
        let fresh = self.cache.as_ref().is_some_and(|c| c.key == key);
        if !fresh {
            let map = self.map.get_or_insert_with(Map::builtin);
            let spec = ViewSpec { lat: centre.0, lon: centre.1, radius_km, side_px: f64::from(rect.width()) };
            match map.view(&spec) {
                Ok(view) => {
                    self.builds += 1;
                    self.cache = Some(Cache { key, view, rect: Rect::NOTHING, ppp: 0.0, mesh: Arc::new(Mesh::default()), labels: Vec::new() });
                }
                Err(e) => {
                    crate::applog!("cartina: {e}");
                    self.error = Some(e.to_string());
                    self.cache = None;
                    return;
                }
            }
        }
        let Some(cache) = self.cache.as_mut() else { return };
        if cache.rect != rect || cache.ppp != ppp {
            let c = rect.center();
            let scale = (f64::from(rect.width()) * 0.5 / radius_km) as f32;
            let (labels, dots) = place_labels(&cache.view, c, scale, rect, avoid, painter);
            cache.mesh = Arc::new(build_mesh(&cache.view, c, scale, rect, ppp, &dots));
            cache.labels = labels;
            cache.rect = rect;
            cache.ppp = ppp;
        }
        painter.add(Shape::Mesh(cache.mesh.clone()));
        for (at, name, col) in &cache.labels {
            let g = painter.layout_no_wrap(name.clone(), label_font(), *col);
            painter.galley(*at, g, *col);
        }
    }
}

/// Place names: the file's priority order, at most `MAX_LABELS`, none over
/// another nor over the centre (the receiver's dot and "you").
fn label_font() -> FontId {
    FontId::proportional(10.5)
}

/// A place name: top-left corner, text, colour.
type Label = (Pos2, String, Color32);
/// A place dot: centre, colour.
type Dot = (Pos2, Color32);

fn place_labels(view: &View, c: Pos2, scale: f32, clip: Rect, avoid: &[Rect], painter: &Painter) -> (Vec<Label>, Vec<Dot>) {
    let mut taken: Vec<Rect> = vec![Rect::from_min_max(egui::pos2(c.x - 32.0, c.y - 9.0), egui::pos2(c.x + 9.0, c.y + 9.0))];
    taken.extend(avoid.iter().filter(|r| r.is_positive()));
    let inner = clip.shrink(3.0);
    let (mut labels, mut dots) = (Vec::new(), Vec::new());
    for p in &view.places {
        if labels.len() >= MAX_LABELS {
            break;
        }
        let s = screen(c, scale, p.pos);
        if !inner.contains(s) || taken[0].contains(s) {
            continue;
        }
        let col = if p.rank <= MAIN_RANK { PLACE_MAIN } else { PLACE };
        let g = painter.layout_no_wrap(p.name.clone(), label_font(), col);
        let sz = g.size();
        let mut r = Rect::from_min_size(egui::pos2(s.x + 4.0, s.y - sz.y * 0.5), sz);
        if r.right() > inner.right() {
            r = Rect::from_min_size(egui::pos2(s.x - 4.0 - sz.x, s.y - sz.y * 0.5), sz);
        }
        if !inner.contains_rect(r) || taken.iter().any(|t| t.intersects(r)) {
            continue;
        }
        taken.push(r.expand(1.0));
        labels.push((r.min, p.name.clone(), col));
        dots.push((s, col));
    }
    (labels, dots)
}
