//! Etere's built-in base map: coastlines, borders, lakes, rivers, main roads
//! and places of the whole world, drawn under the radar-style maps.
//!
//! The data is `data/cartina.bin` (Natural Earth 1:10m, public domain),
//! embedded in the program; its format is described completely in
//! `data/FORMATO.md`. Nothing is read until the first [`Map::view`]: then
//! only the table of contents and the directories and indexes of the
//! sections that view needs are parsed (and kept), and only the pieces whose
//! index cells and bounding boxes touch the view are decoded.
//!
//! A [`View`] is already projected to map coordinates: km east and north of
//! the view's centre, with the same azimuthal equidistant projection the
//! maps use for their objects ([`Projection`]). A malformed file gives an [`Error`], never a
//! panic.

#![forbid(unsafe_code)]

mod projection;
mod reader;
mod view;

pub use projection::{bearing_deg, distance_km, wrap_lon, Projection, EARTH_KM, MAX_DRAWN_KM};
pub use reader::Map;
pub use view::{cap_boxes, level_for, max_rank, view_zoom, Line, PlaceOut, View, ViewSpec, ViewStats};

/// The map file built into the program.
pub static BUILTIN: &[u8] = include_bytes!("../data/cartina.bin");

/// Line layers, by the layer id of the file (§2 of the format).
pub const LINE_LAYERS: usize = 6;
/// Layer ids.
pub const COASTLINE: u8 = 0;
pub const LAKES: u8 = 1;
pub const RIVERS: u8 = 2;
pub const NATIONAL_BORDERS: u8 = 3;
pub const INTERNAL_BORDERS: u8 = 4;
pub const ROADS: u8 = 5;
pub const PLACES: u8 = 6;

/// English names of the line layers, by id (test output).
pub const LAYER_NAMES: [&str; LINE_LAYERS] = ["coastline", "lake shores", "rivers", "national borders", "internal borders", "roads"];

/// Why the map file could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A read went past the end of the file or of a section.
    Truncated,
    /// Not a map file.
    BadMagic,
    /// A format version this reader does not know.
    Version(u16),
    /// The header's length is not the file's.
    Length,
    /// A value out of its allowed range (what is wrong).
    Malformed(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Truncated => write!(f, "map file truncated"),
            Error::BadMagic => write!(f, "not a map file"),
            Error::Version(v) => write!(f, "map file version {v} not supported"),
            Error::Length => write!(f, "map file length does not match its header"),
            Error::Malformed(w) => write!(f, "map file malformed: {w}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(lat: f64, lon: f64, r: f64) -> ViewSpec {
        ViewSpec { lat, lon, radius_km: r, side_px: 800.0 }
    }

    #[test]
    fn nothing_held_before_the_first_view() {
        let m = Map::builtin();
        assert_eq!(m.bytes_held(), 0);
        assert_eq!(m.sections_read(), 0);
    }

    #[test]
    fn milano_views() {
        let mut m = Map::builtin();
        let v = m.view(&spec(45.4642, 9.19, 100.0)).unwrap();
        println!("100 km: level {} rank {} {:?}", v.level, v.max_rank, v.stats);
        assert_eq!(v.level, 0);
        // Natural Earth's name where it differs from the Italian one.
        assert!(v.places.iter().any(|p| p.name == "Milan"));
        assert!(!v.places.iter().any(|p| p.name == "Milano"));
        assert!(v.stats.points.iter().sum::<usize>() > 1000);
        // Only level 0 line sections, the lake fill and the places.
        assert_eq!(m.sections_read(), 8);
        let v = m.view(&spec(45.4642, 9.19, 8000.0)).unwrap();
        assert_eq!(v.level, 2);
        assert!(v.points.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
    }

    #[test]
    fn antimeridian_and_poles_are_finite() {
        let mut m = Map::builtin();
        for (lat, lon, r) in [(-17.7, 178.0, 1500.0), (-17.7, -179.9, 300.0), (90.0, 0.0, 1500.0), (-90.0, 0.0, 2000.0), (89.99, 180.0, 50.0), (0.0, 180.0, 8000.0)] {
            let v = m.view(&spec(lat, lon, r)).unwrap();
            assert!(v.points.iter().chain(v.lake_vertices.iter()).all(|p| p[0].is_finite() && p[1].is_finite()), "{lat} {lon} {r}");
            assert!(v.places.iter().all(|p| p.pos[0].is_finite() && p.pos[1].is_finite()));
            for l in &v.lines {
                // No polyline jumps across the view: consecutive points are close.
                let s = &v.points[l.start as usize..(l.start + l.len) as usize];
                assert!(s.windows(2).all(|w| (w[0][0] - w[1][0]).abs() < 20_000.0));
            }
            for t in &v.lake_triangles {
                assert!(t.iter().all(|&i| (i as usize) < v.lake_vertices.len()));
            }
        }
    }

    /// The cap boxes in degrees hold every point within the half diagonal,
    /// at any latitude, across the antimeridian and with a pole inside.
    #[test]
    fn cap_boxes_cover_the_view_circle() {
        let mut seed = 0x1234_5678_u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for (lat0, lon0, r) in [(45.4642, 9.19, 400.0), (45.4642, 9.19, 8000.0), (-17.7, 178.0, 1500.0), (0.0, 180.0, 8000.0), (89.0, 15.6, 1500.0), (78.2, 15.6, 1500.0), (-60.0, -179.5, 3000.0), (64.1, -21.9, 500.0)] {
            let half = r * std::f64::consts::SQRT_2;
            let boxes = cap_boxes(lat0, lon0, half);
            let p = Projection::new(lat0, lon0);
            for _ in 0..2000 {
                // A random point of the circle (radius up to the half diagonal).
                let (x, y) = ((rnd() * 2.0 - 1.0) * half, (rnd() * 2.0 - 1.0) * half);
                if x.hypot(y) > half * 0.999_999 {
                    continue;
                }
                let (lat, lon) = p.latlon(x, y);
                let (qx, qy) = ((lon / 1e-5).round() as i64, (lat / 1e-5).round() as i64);
                assert!(boxes.iter().any(|b| qx >= b[0] - 1 && qx <= b[2] + 1 && qy >= b[1] - 1 && qy <= b[3] + 1), "{lat0} {lon0} {r}: {lat} {lon} outside {boxes:?}");
            }
        }
    }

    #[test]
    fn the_whole_file_parses() {
        let mut m = Map::builtin();
        for level in 0..3u8 {
            for layer in 0..LINE_LAYERS as u8 {
                assert!(m.line(layer, level).unwrap().is_some());
            }
            assert!(m.ensure_fill(level).unwrap());
        }
        assert!(m.ensure_places().unwrap());
        assert_eq!(m.sections_read(), 22);
        println!("whole file parsed: {} bytes held", m.bytes_held());
        assert!(m.bytes_held() < 4_000_000);
    }
}
