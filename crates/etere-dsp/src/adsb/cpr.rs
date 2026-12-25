//! Compact Position Reporting (CPR): global decoding of an even/odd pair and
//! local decoding against a reference position, airborne (360° zones) and
//! surface (90° zones).

use std::f64::consts::PI;

const NZ: f64 = 15.0;
const SCALE: f64 = 131_072.0; // 2^17

/// Number of longitude zones at a latitude.
pub fn nl(lat: f64) -> u32 {
    let lat = lat.abs();
    if lat < 1e-9 {
        return 59;
    }
    if lat >= 87.0 {
        return if lat > 87.0 { 1 } else { 2 };
    }
    let a = 1.0 - (PI / (2.0 * NZ)).cos();
    let c = (PI / 180.0 * lat).cos();
    let x = 1.0 - a / (c * c);
    if x <= -1.0 {
        return 1;
    }
    (2.0 * PI / x.acos()).floor() as u32
}

fn modp(a: f64, b: f64) -> f64 {
    a - b * (a / b).floor()
}

/// Global airborne decoding from an even and an odd frame (raw 17-bit
/// values). `latest_odd` says which one arrived last: its position is
/// returned. None when the two latitudes are in different NL zones.
pub fn global_airborne(even: (u32, u32), odd: (u32, u32), latest_odd: bool) -> Option<(f64, f64)> {
    let (lat0, lon0) = (even.0 as f64 / SCALE, even.1 as f64 / SCALE);
    let (lat1, lon1) = (odd.0 as f64 / SCALE, odd.1 as f64 / SCALE);
    let dlat0 = 360.0 / 60.0;
    let dlat1 = 360.0 / 59.0;
    let j = (59.0 * lat0 - 60.0 * lat1 + 0.5).floor();
    let mut rlat0 = dlat0 * (modp(j, 60.0) + lat0);
    let mut rlat1 = dlat1 * (modp(j, 59.0) + lat1);
    if rlat0 >= 270.0 {
        rlat0 -= 360.0;
    }
    if rlat1 >= 270.0 {
        rlat1 -= 360.0;
    }
    if !(-90.0..=90.0).contains(&rlat0) || !(-90.0..=90.0).contains(&rlat1) {
        return None;
    }
    if nl(rlat0) != nl(rlat1) {
        return None;
    }
    let (lat, ni, lon_cpr) = if latest_odd {
        (rlat1, nl(rlat1).saturating_sub(1).max(1), lon1)
    } else {
        (rlat0, nl(rlat0).max(1), lon0)
    };
    let nlat = nl(lat) as f64;
    let m = (lon0 * (nlat - 1.0) - lon1 * nlat + 0.5).floor();
    let ni = ni as f64;
    let mut lon = (360.0 / ni) * (modp(m, ni) + lon_cpr);
    if lon >= 180.0 {
        lon -= 360.0;
    }
    Some((lat, lon))
}

/// Local decoding of one frame against a reference position (must be within
/// half a zone: about 330 km airborne, 80 km on the surface).
pub fn local(reference: (f64, f64), cpr: (u32, u32), odd: bool, surface: bool) -> (f64, f64) {
    let span = if surface { 90.0 } else { 360.0 };
    let i = if odd { 1.0 } else { 0.0 };
    let (yz, xz) = (cpr.0 as f64 / SCALE, cpr.1 as f64 / SCALE);
    let dlat = span / (60.0 - i);
    let (rlat, rlon) = reference;
    let j = (rlat / dlat).floor() + (0.5 + modp(rlat, dlat) / dlat - yz).floor();
    let lat = dlat * (j + yz);
    let n = (nl(lat) as f64 - i).max(1.0);
    let dlon = span / n;
    let m = (rlon / dlon).floor() + (0.5 + modp(rlon, dlon) / dlon - xz).floor();
    let mut lon = dlon * (m + xz);
    if lon >= 180.0 {
        lon -= 360.0;
    } else if lon < -180.0 {
        lon += 360.0;
    }
    (lat, lon)
}

/// Great-circle distance in km.
pub fn distance_km(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (la1, lo1) = (a.0.to_radians(), a.1.to_radians());
    let (la2, lo2) = (b.0.to_radians(), b.1.to_radians());
    let h = ((la2 - la1) / 2.0).sin().powi(2) + la1.cos() * la2.cos() * ((lo2 - lo1) / 2.0).sin().powi(2);
    2.0 * 6371.0 * h.sqrt().min(1.0).asin()
}
