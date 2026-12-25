//! Building a view: level and rank rules, selection, decoding, projection.

use crate::projection::{wrap_lon, Projection, EARTH_KM, MAX_DRAWN_KM};
use crate::reader::{Map, CELL, NCOL, NROW, XMAX, YMAX};
use crate::{Result, LINE_LAYERS};

/// 1e-5 degree per coordinate unit.
const U: f64 = 1e-5;

/// What to show: centre in degrees, radius in km from the centre to the
/// middle of an edge of the square view, side of the square in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewSpec {
    pub lat: f64,
    pub lon: f64,
    pub radius_km: f64,
    pub side_px: f64,
}

/// A run of `View::points` that is one polyline of a layer.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub layer: u8,
    pub start: u32,
    pub len: u32,
}

/// A place in the view, in the file's priority order.
#[derive(Clone, Debug)]
pub struct PlaceOut {
    pub name: String,
    pub rank: u8,
    /// Natural Earth feature class ("Admin-0 capital", ...).
    pub kind: String,
    pub lat: f64,
    pub lon: f64,
    /// km east, km north of the centre.
    pub pos: [f32; 2],
}

/// Counts of one build (test output).
#[derive(Clone, Copy, Debug, Default)]
pub struct ViewStats {
    /// Sections parsed for this view (already parsed ones are not counted).
    pub sections_read: usize,
    pub pieces_decoded: usize,
    /// Points of the pieces drawn, per line layer.
    pub points: [usize; LINE_LAYERS],
    pub lake_polygons: usize,
    pub lake_triangles: usize,
    pub places: usize,
}

/// The map of one view, projected (km east / north of the centre).
#[derive(Clone, Debug, Default)]
pub struct View {
    pub level: u8,
    pub zoom: f64,
    pub max_rank: i64,
    pub points: Vec<[f32; 2]>,
    pub lines: Vec<Line>,
    pub lake_vertices: Vec<[f32; 2]>,
    pub lake_triangles: Vec<[u32; 3]>,
    pub places: Vec<PlaceOut>,
    pub stats: ViewStats,
}

impl View {
    /// Heap bytes held.
    pub fn bytes_held(&self) -> usize {
        self.points.capacity() * 8
            + self.lines.capacity() * std::mem::size_of::<Line>()
            + self.lake_vertices.capacity() * 8
            + self.lake_triangles.capacity() * 12
            + self.places.iter().map(|p| p.name.capacity() + p.kind.capacity()).sum::<usize>()
            + self.places.capacity() * std::mem::size_of::<PlaceOut>()
    }
}

/// Level of detail (§3): r_eff = r x 800 / side.
pub fn level_for(radius_km: f64, side_px: f64) -> u8 {
    let r = radius_km * 800.0 / side_px.max(1.0);
    if r < 150.0 {
        0
    } else if r < 1500.0 {
        1
    } else {
        2
    }
}

/// Web-map zoom of the view (§4).
pub fn view_zoom(radius_km: f64, side_px: f64) -> f64 {
    (40075.017 * side_px.max(1.0) / (512.0 * radius_km.max(1e-3))).log2()
}

/// Largest rank drawn (§4): floor(10 z).
pub fn max_rank(radius_km: f64, side_px: f64) -> i64 {
    (10.0 * view_zoom(radius_km, side_px)).floor() as i64
}

/// The longitude/latitude boxes (min x, min y, max x, max y in 1e-5
/// degree) covering the cap of radius `r_km` around the centre (§7).
pub fn cap_boxes(lat0: f64, lon0: f64, r_km: f64) -> Vec<[i64; 4]> {
    let d = (r_km / EARTH_KM).to_degrees();
    let (la0, la1) = (lat0 - d, lat0 + d);
    let y0 = (la0.max(-90.0) / U).floor() as i64;
    let y1 = (la1.min(90.0) / U).ceil() as i64;
    if la1 >= 90.0 || la0 <= -90.0 {
        return vec![[-XMAX, y0, XMAX, y1]];
    }
    let s = d.to_radians().sin() / lat0.to_radians().cos();
    if s >= 1.0 {
        return vec![[-XMAX, y0, XMAX, y1]];
    }
    let dl = s.asin().to_degrees();
    let (mut lo0, mut lo1) = (lon0 - dl, lon0 + dl);
    let mut boxes = Vec::with_capacity(2);
    if lo0 < -180.0 {
        boxes.push([((lo0 + 360.0) / U).floor() as i64, y0, XMAX, y1]);
        lo0 = -180.0;
    }
    if lo1 > 180.0 {
        boxes.push([-XMAX, y0, ((lo1 - 360.0) / U).ceil() as i64, y1]);
        lo1 = 180.0;
    }
    boxes.push([(lo0 / U).floor() as i64, y0, (lo1 / U).ceil() as i64, y1]);
    boxes
}

fn cells(b: &[i64; 4]) -> impl Iterator<Item = usize> {
    let col = |x: i64| ((x + XMAX).div_euclid(CELL)).clamp(0, NCOL - 1);
    let row = |y: i64| ((y + YMAX).div_euclid(CELL)).clamp(0, NROW - 1);
    let (c0, c1, r0, r1) = (col(b[0]), col(b[2]), row(b[1]), row(b[3]));
    (r0..=r1).flat_map(move |r| (c0..=c1).map(move |c| (r * NCOL + c) as usize))
}

fn touches_boxes(bb: &[i32; 4], boxes: &[[i64; 4]]) -> bool {
    boxes.iter().any(|b| i64::from(bb[0]) <= b[2] && i64::from(bb[2]) >= b[0] && i64::from(bb[1]) <= b[3] && i64::from(bb[3]) >= b[1])
}

/// Drawing order of the line layers: faint ones first.
const ORDER: [u8; LINE_LAYERS] = [crate::INTERNAL_BORDERS, crate::ROADS, crate::RIVERS, crate::LAKES, crate::COASTLINE, crate::NATIONAL_BORDERS];

impl Map<'_> {
    /// Builds the view `spec` (level rule §3, rank rule §4, selection §7
    /// with the half diagonal of the square as radius: in the azimuthal
    /// equidistant projection the square's circumscribed circle is exactly
    /// that cap, so the cap boxes are the bounding-box test in degrees).
    /// Lines come out in drawing order, broken where a point lies beyond
    /// 1.5 x the half diagonal (or beyond `MAX_DRAWN_KM`).
    pub fn view(&mut self, spec: &ViewSpec) -> Result<View> {
        let before = self.sections_read();
        let r = if spec.radius_km.is_finite() { spec.radius_km.max(1e-3) } else { 1e-3 };
        let side = if spec.side_px.is_finite() { spec.side_px.max(1.0) } else { 1.0 };
        let level = level_for(r, side);
        let zoom = view_zoom(r, side);
        let mr = max_rank(r, side);
        let proj = Projection::new(spec.lat, spec.lon);
        let half_diag = r * std::f64::consts::SQRT_2;
        let boxes = cap_boxes(spec.lat, spec.lon, half_diag);
        let far = (1.5 * half_diag).min(MAX_DRAWN_KM);
        let mut v = View { level, zoom, max_rank: mr, ..Default::default() };
        let mut ids: Vec<u32> = Vec::new();
        let mut pts: Vec<[i32; 2]> = Vec::with_capacity(64);
        let data = self.data;
        for layer in ORDER {
            let Some(sec) = self.line(layer, level)? else { continue };
            ids.clear();
            for b in &boxes {
                for c in cells(b) {
                    let (a, z) = (sec.cell_start[c] as usize, sec.cell_start[c + 1] as usize);
                    ids.extend_from_slice(&sec.cell_ids[a..z]);
                }
            }
            ids.sort_unstable();
            ids.dedup();
            for &id in &ids {
                let pc = &sec.pieces[id as usize];
                if i64::from(pc.rank) > mr || !touches_boxes(&pc.bbox, &boxes) {
                    continue;
                }
                pts.clear();
                sec.piece_points(data, id as usize, &mut pts)?;
                v.stats.pieces_decoded += 1;
                v.stats.points[layer as usize] += pts.len();
                push_polyline(&mut v, layer, &proj, &pts, far);
            }
        }
        // Lakes.
        if self.ensure_fill(level)? {
            let (Some(fill), Some(shore)) = (self.fills[level as usize].as_ref(), self.line_ref(crate::LAKES, level)) else { return Err(crate::Error::Malformed("lake sections")) };
            let (mut verts, mut tris) = (Vec::new(), Vec::new());
            for k in 0..fill.polys.len() {
                let p = &fill.polys[k];
                if i64::from(p.rank) > mr || !touches_boxes(&p.bbox, &boxes) {
                    continue;
                }
                fill.polygon(self.data, shore, k, &mut verts, &mut tris)?;
                // A polygon across the seam opposite the centre is left out.
                let (mut d0, mut d1) = (f64::INFINITY, f64::NEG_INFINITY);
                for q in &verts {
                    let d = wrap_lon(f64::from(q[0]) * U - proj.lon0);
                    (d0, d1) = (d0.min(d), d1.max(d));
                }
                if d1 - d0 > 180.0 {
                    continue;
                }
                // A polygon reaching beyond the drawn distance is left out.
                let base = v.lake_vertices.len() as u32;
                let mut too_far = false;
                for q in &verts {
                    let (x, y, d) = proj.km_dist(f64::from(q[1]) * U, f64::from(q[0]) * U);
                    too_far |= d > MAX_DRAWN_KM;
                    v.lake_vertices.push([x as f32, y as f32]);
                }
                if too_far {
                    v.lake_vertices.truncate(base as usize);
                    continue;
                }
                v.lake_triangles.extend(tris.iter().map(|t| t.map(|i| i + base)));
                v.stats.lake_polygons += 1;
                v.stats.lake_triangles += tris.len();
            }
        }
        // Places.
        if self.ensure_places()? {
            if let Some(pl) = &self.places {
                for p in &pl.list {
                    // Outside the cap boxes is outside the square: skip
                    // the projection (the places are many).
                    if i64::from(p.rank) > mr || !touches_boxes(&[p.x, p.y, p.x, p.y], &boxes) {
                        continue;
                    }
                    let (lat, lon) = (f64::from(p.y) * U, f64::from(p.x) * U);
                    let (x, y) = proj.km(lat, lon);
                    if x.abs() > r || y.abs() > r {
                        continue;
                    }
                    v.places.push(PlaceOut {
                        name: pl.name(p).to_string(),
                        rank: p.rank,
                        kind: pl.kinds.get(p.kind as usize).cloned().unwrap_or_default(),
                        lat,
                        lon,
                        pos: [x as f32, y as f32],
                    });
                }
            }
        }
        v.stats.places = v.places.len();
        v.stats.sections_read = self.sections_read() - before;
        Ok(v)
    }
}

/// Projects one piece; breaks it where a point lies farther than `far`
/// km from the centre (that point is dropped).
fn push_polyline(v: &mut View, layer: u8, proj: &Projection, pts: &[[i32; 2]], far: f64) {
    let mut start = v.points.len();
    for q in pts {
        let (x, y, d) = proj.km_dist(f64::from(q[1]) * U, f64::from(q[0]) * U);
        if d > far {
            close(v, layer, start);
            start = v.points.len();
            continue;
        }
        v.points.push([x as f32, y as f32]);
    }
    close(v, layer, start);
}

fn close(v: &mut View, layer: u8, start: usize) {
    let n = v.points.len() - start;
    if n >= 2 {
        v.lines.push(Line { layer, start: start as u32, len: n as u32 });
    } else {
        v.points.truncate(start);
    }
}
