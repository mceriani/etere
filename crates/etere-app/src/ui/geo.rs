//! Great-circle distance and bearing, compass names and the map's range
//! rings (the "Digital" panel's map).

/// Great-circle distance and initial bearing: the very functions the
/// maps' projection uses (`etere_map::Projection`), so a "Da te" distance
/// and the dot's ring agree.
pub use etere_map::{bearing_deg, distance_km};

/// Eight-point compass name (N, NE, E, SE, S, SW, W, NW).
pub fn compass(deg: f64) -> &'static str {
    const NAMES: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    NAMES[((deg.rem_euclid(360.0) / 45.0).round() as usize) % 8]
}

/// Sixteen-point compass name (N, NNE, NE, ...).
pub fn compass16(deg: f64) -> &'static str {
    const NAMES: [&str; 16] = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
    NAMES[((deg.rem_euclid(360.0) / 22.5).round() as usize) % 16]
}

/// The point `km` away along the great circle that leaves `from` (latitude,
/// longitude) at `deg` from north.
pub fn destination(from: (f64, f64), deg: f64, km: f64) -> (f64, f64) {
    let (d, b) = (km / etere_map::EARTH_KM, deg.to_radians());
    let (la, lo) = (from.0.to_radians(), from.1.to_radians());
    let s = la.sin() * d.cos() + la.cos() * d.sin() * b.cos();
    let east = (b.sin() * d.sin() * la.cos()).atan2(d.cos() - la.sin() * s);
    (s.clamp(-1.0, 1.0).asin().to_degrees(), (lo + east).to_degrees())
}

/// Eight-point compass direction in words ("north", "south-east", ...).
pub fn compass_words(deg: f64) -> &'static str {
    const NAMES: [&str; 8] = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];
    NAMES[((deg.rem_euclid(360.0) / 45.0).round() as usize) % 8]
}

/// Ring spacing, km: 1, 2 or 5 x 10^n, the smallest whose third ring holds
/// `max_km` (at least 0.1 km).
pub fn ring_step(max_km: f64) -> f64 {
    let need = (max_km / 3.0).max(0.1);
    let mut p = 10f64.powf(need.log10().floor());
    loop {
        for m in [1.0, 2.0, 5.0] {
            if m * p >= need * (1.0 - 1e-9) {
                return m * p;
            }
        }
        p *= 10.0;
    }
}

/// The 1-2-5 step `k` places away from `step` (negative: smaller), kept
/// within 0.1 km and 20 000 km.
pub fn step_shift(step: f64, k: i32) -> f64 {
    let mut s = ring_step(step * 3.0);
    for _ in 0..k.unsigned_abs() {
        let p = 10f64.powf(s.log10().floor());
        let m = (s / p).round();
        s = if k > 0 {
            match m as i64 {
                1 => 2.0 * p,
                2 => 5.0 * p,
                _ => 10.0 * p,
            }
        } else {
            match m as i64 {
                5 => 2.0 * p,
                2 => p,
                _ => 0.5 * p,
            }
        };
        s = s.clamp(0.1, 20_000.0);
    }
    s
}

/// The distance the automatic map scale fits: the nearest three quarters
/// of the stations (all of them when they are four or fewer), so that one
/// far station does not squeeze the others into the centre.
pub fn fit_distance(dists: &[f64]) -> f64 {
    if dists.is_empty() {
        return 0.0;
    }
    let mut d = dists.to_vec();
    d.sort_by(f64::total_cmp);
    let n = d.len();
    let i = if n <= 4 { n - 1 } else { (n * 3).div_ceil(4) - 1 };
    d[i]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_along_a_bearing() {
        for (deg, km) in [(0.0, 50.0), (77.0, 120.0), (200.0, 300.0), (310.0, 5.0)] {
            let from = (45.0, 179.5);
            let to = destination(from, deg, km);
            assert!((distance_km(from.0, from.1, to.0, to.1) - km).abs() < 1e-6, "{deg}");
            assert!((bearing_deg(from.0, from.1, to.0, to.1) - deg).abs() < 1e-6, "{deg}");
        }
        assert_eq!((compass16(190.0), compass16(251.0), compass16(359.0)), ("S", "WSW", "N"));
    }

    #[test]
    fn scale_steps_and_fit() {
        assert_eq!(step_shift(10.0, 1), 20.0);
        assert_eq!(step_shift(20.0, 1), 50.0);
        assert_eq!(step_shift(50.0, 1), 100.0);
        assert_eq!(step_shift(100.0, -1), 50.0);
        assert_eq!(step_shift(50.0, -2), 10.0);
        assert!((step_shift(1.0, -1) - 0.5).abs() < 1e-9);
        assert_eq!(step_shift(0.1, -3), 0.1);
        // Four or fewer: all; nine stations with one far away: the nearest 7.
        assert_eq!(fit_distance(&[5.0, 800.0, 20.0]), 800.0);
        let d = [27.0, 32.0, 167.0, 180.0, 31.0, 150.0, 60.0, 90.0, 800.0];
        assert_eq!(fit_distance(&d), 167.0);
    }

    #[test]
    fn known_city_pairs() {
        // Milano Duomo -> Roma Colosseo: about 477 km towards SE.
        let d = distance_km(45.4642, 9.1900, 41.8902, 12.4922);
        assert!((d - 477.0).abs() < 3.0, "{d}");
        let b = bearing_deg(45.4642, 9.1900, 41.8902, 12.4922);
        assert!((b - 145.1).abs() < 1.0, "{b}");
        assert_eq!(compass(b), "SE");
        // Paris -> London: 344 km, about 330 degrees (NO).
        let d = distance_km(48.8566, 2.3522, 51.5074, -0.1278);
        assert!((d - 343.5).abs() < 2.0, "{d}");
        let b = bearing_deg(48.8566, 2.3522, 51.5074, -0.1278);
        assert!((b - 330.0).abs() < 1.0, "{b}");
        assert_eq!(compass(b), "NW");
        // A quarter of the equator: 10 008 km due east.
        let d = distance_km(0.0, 0.0, 0.0, 90.0);
        assert!((d - 10_007.5).abs() < 1.0, "{d}");
        assert!((bearing_deg(0.0, 0.0, 0.0, 90.0) - 90.0).abs() < 1e-9);
        assert!((bearing_deg(0.0, 0.0, 10.0, 0.0)).abs() < 1e-9);
        assert_eq!(compass(359.0), "N");
        assert_eq!(compass(200.0), "S");
        assert_eq!(compass(260.0), "W");
        assert_eq!(distance_km(45.0, 9.0, 45.0, 9.0), 0.0);
    }

    #[test]
    fn ring_steps() {
        assert_eq!(ring_step(0.0), 0.1);
        assert_eq!(ring_step(2.9), 1.0);
        assert_eq!(ring_step(3.1), 2.0);
        assert_eq!(ring_step(41.0), 20.0);
        assert_eq!(ring_step(45.0), 20.0);
        assert_eq!(ring_step(14.0), 5.0);
        assert_eq!(ring_step(15.0), 5.0);
        assert_eq!(ring_step(160.0), 100.0);
        assert_eq!(ring_step(477.0), 200.0);
        for d in [0.5, 7.0, 33.0, 999.0] {
            assert!(3.0 * ring_step(d) >= d);
        }
    }
}
