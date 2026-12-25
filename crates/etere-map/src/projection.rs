//! The projection shared by the map and the objects drawn on it, and the
//! great-circle distance and bearing the distance texts use.

/// Mean Earth radius, km (IUGG; as in the format's §7).
pub const EARTH_KM: f64 = 6371.0088;

/// Points farther than this from the centre (near the antipode, where the
/// projection stretches without bound) are not drawn, km.
pub const MAX_DRAWN_KM: f64 = 19_000.0;

/// Great-circle distance (haversine), km.
pub fn distance_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
    let dp = p2 - p1;
    let dl = (lon2 - lon1).to_radians();
    let a = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    2.0 * EARTH_KM * a.sqrt().min(1.0).asin()
}

/// Initial great-circle bearing from point 1 to point 2, degrees 0..360
/// (0 = north, 90 = east).
pub fn bearing_deg(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
    let dl = (lon2 - lon1).to_radians();
    let y = dl.sin() * p2.cos();
    let x = p1.cos() * p2.sin() - p1.sin() * p2.cos() * dl.cos();
    (y.atan2(x).to_degrees() + 360.0) % 360.0
}

/// Azimuthal equidistant projection around a centre: every point at its
/// great-circle distance ([`distance_km`]) from the centre, in the
/// direction of its initial bearing ([`bearing_deg`]); x east, y north, km.
/// Distances from the centre are true at every scale, so a dot sits on the
/// ring of its "Da te" distance. The same spherical formulas, arranged to
/// cost two `sin_cos`, one `atan2` and one square root per point (the
/// tests hold it to `distance_km` / `bearing_deg` within 1e-6 km and
/// 1e-6 degree).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    pub lat0: f64,
    pub lon0: f64,
    /// sin and cos of the centre's latitude.
    sin0: f64,
    cos0: f64,
}

/// A longitude difference brought into -180..180 degrees (one turn at
/// most; unchanged, to the bit, when already inside).
#[inline]
pub fn wrap_lon(d: f64) -> f64 {
    if d > 180.0 {
        d - 360.0
    } else if d < -180.0 {
        d + 360.0
    } else {
        d
    }
}

impl Projection {
    pub fn new(lat0: f64, lon0: f64) -> Self {
        let (sin0, cos0) = lat0.to_radians().sin_cos();
        Projection { lat0, lon0, sin0, cos0 }
    }

    /// (km east, km north, distance from the centre in km) of a point
    /// given in degrees.
    #[inline]
    pub fn km_dist(&self, lat: f64, lon: f64) -> (f64, f64, f64) {
        let (sp, cp) = lat.to_radians().sin_cos();
        let (sl, cl) = (lon - self.lon0).to_radians().sin_cos();
        // Direction (unnormalised: its length is the sine of the angle at
        // the Earth's centre) and the cosine of that angle.
        let e = cp * sl;
        let n = self.cos0 * sp - self.sin0 * cp * cl;
        let cos_c = self.sin0 * sp + self.cos0 * cp * cl;
        let sin_c = e.hypot(n);
        if sin_c == 0.0 {
            // The centre itself (or its antipode, never drawn).
            let d = if cos_c < 0.0 { std::f64::consts::PI * EARTH_KM } else { 0.0 };
            return (0.0, 0.0, d);
        }
        let d = sin_c.atan2(cos_c) * EARTH_KM;
        let k = d / sin_c;
        (e * k, n * k, d)
    }

    /// (km east, km north) of a point given in degrees.
    #[inline]
    pub fn km(&self, lat: f64, lon: f64) -> (f64, f64) {
        let (x, y, _) = self.km_dist(lat, lon);
        (x, y)
    }

    /// The point (lat, lon in degrees) at `x` km east, `y` km north: the
    /// inverse of [`Projection::km`] (distances up to half the Earth's
    /// circumference).
    pub fn latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let d = x.hypot(y) / EARTH_KM;
        if d == 0.0 {
            return (self.lat0, self.lon0);
        }
        let b = x.atan2(y);
        let p1 = self.lat0.to_radians();
        let p2 = (p1.sin() * d.cos() + p1.cos() * d.sin() * b.cos()).clamp(-1.0, 1.0).asin();
        let dl = (b.sin() * d.sin() * p1.cos()).atan2(d.cos() - p1.sin() * p2.sin());
        (p2.to_degrees(), wrap_lon(self.lon0 + dl.to_degrees()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_keeps_inside_values() {
        for d in [-180.0, -179.99, -1.5, 0.0, 3.25, 180.0] {
            assert_eq!(wrap_lon(d).to_bits(), f64::to_bits(d));
        }
        assert!((wrap_lon(181.0) + 179.0).abs() < 1e-12);
        assert!((wrap_lon(-358.0) - 2.0).abs() < 1e-12);
    }

    /// Small deterministic generator (no crates).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The destination at `d_km` along initial bearing `b_deg` (direct
    /// formula, written independently of the projection's inverse).
    fn destination(lat0: f64, lon0: f64, b_deg: f64, d_km: f64) -> (f64, f64) {
        let (p1, b, s) = (lat0.to_radians(), b_deg.to_radians(), d_km / EARTH_KM);
        let p2 = (p1.sin() * s.cos() + p1.cos() * s.sin() * b.cos()).asin();
        let dl = (b.sin() * s.sin() * p1.cos()).atan2(s.cos() - p1.sin() * p2.sin());
        (p2.to_degrees(), wrap_lon(lon0 + dl.to_degrees()))
    }

    /// Check B: radius = great-circle distance within 0.01 %, direction =
    /// initial bearing within 0.01 degree, and the inverse returns the
    /// point; 200 random points up to 18 000 km from five centres.
    #[test]
    fn radius_and_direction_are_true() {
        let mut rng = Rng(0x5eed_e7e7e);
        let (mut worst_r, mut worst_b, mut worst_inv) = (0.0f64, 0.0f64, 0.0f64);
        for (lat0, lon0) in [(0.0, 9.19), (45.5, 9.19), (70.0, -21.9), (89.0, 139.77), (-60.0, 178.0)] {
            let p = Projection::new(lat0, lon0);
            for _ in 0..200 {
                let d0 = 1.0 + rng.next() * 17_999.0;
                let b0 = rng.next() * 360.0;
                let (lat, lon) = destination(lat0, lon0, b0, d0);
                let (x, y) = p.km(lat, lon);
                let gc = distance_km(lat0, lon0, lat, lon);
                let br = bearing_deg(lat0, lon0, lat, lon);
                let rel = (x.hypot(y) - gc).abs() / gc;
                let dir = (x.atan2(y).to_degrees() - br + 540.0).rem_euclid(360.0) - 180.0;
                // Also against the generator's own distance and bearing.
                let rel0 = (x.hypot(y) - d0).abs() / d0;
                let dir0 = (x.atan2(y).to_degrees() - b0 + 540.0).rem_euclid(360.0) - 180.0;
                worst_r = worst_r.max(rel).max(rel0);
                worst_b = worst_b.max(dir.abs()).max(dir0.abs());
                let (la, lo) = p.latlon(x, y);
                let back = distance_km(lat, lon, la, lo);
                worst_inv = worst_inv.max(back);
                // The same distance and bearing as the distance texts.
                let (_, _, d) = p.km_dist(lat, lon);
                assert!((d - gc).abs() < 1e-6, "{d} {gc}");
                assert!(dir.abs() < 1e-6, "{dir}");
            }
        }
        println!("projection: worst radius error {:.2e} (relative), worst direction error {:.2e} deg, worst inverse error {:.2e} km", worst_r, worst_b, worst_inv);
        assert!(worst_r < 1e-4, "{worst_r}");
        assert!(worst_b < 0.01, "{worst_b}");
        assert!(worst_inv < 1e-3, "{worst_inv}");
    }

    #[test]
    fn centre_and_neighbourhood() {
        let p = Projection::new(45.4642, 9.19);
        assert_eq!(p.km(45.4642, 9.19), (0.0, 0.0));
        // Milano -> Roma: the distance text's 477 km, south-east.
        let (x, y, d) = p.km_dist(41.8902, 12.4922);
        assert!((d - distance_km(45.4642, 9.19, 41.8902, 12.4922)).abs() < 1e-9);
        assert!((x.atan2(y).to_degrees() - bearing_deg(45.4642, 9.19, 41.8902, 12.4922)).abs() < 1e-9);
        // 1 degree north: 111.195 km straight up.
        let (x, y) = p.km(46.4642, 9.19);
        assert!(x.abs() < 1e-9 && (y - 111.195).abs() < 0.01, "{x} {y}");
    }
}
