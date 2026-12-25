//! The message field (MB, 56 bits) of the long replies DF20/21. Its
//! content is not labelled: it is recognised by structure.
//!
//! All zero: ignored. MB 1-8 = 0x20 with eight valid characters: the name.
//! MB 1-8 = 0x10 or 0x30: "other" (not shown). Otherwise three layouts are
//! tried ("4,0" selected altitude, "5,0" track and turn, "6,0" heading and
//! speed); in each a field whose status bit is 0 must be all zero, the
//! reserved bits must be zero and the values must be in range, then the
//! cross-checks with what the same aircraft says elsewhere ([`Context`]).
//! A message is used only when exactly one layout fits. Bit numbers are
//! 1-based ("MB k").

use super::frame::{ident_char, RawFrame};

/// "4,0": selected vertical intention.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SelVert {
    /// Autopilot panel and flight computer selected altitudes (ft).
    pub mcp_ft: Option<i32>,
    pub fms_ft: Option<i32>,
    pub baro_hpa: Option<f32>,
    /// VNAV, altitude hold, approach (MB 49-51) when MB 48 is set.
    pub modes: Option<(bool, bool, bool)>,
}

/// "5,0": track and turn.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrackTurn {
    /// Roll angle, degrees (negative = left wing down).
    pub roll_deg: Option<f32>,
    pub track_deg: f32,
    pub gs_kt: f32,
    /// Track angle rate, degrees/s (negative = turning left).
    pub turn_deg_s: Option<f32>,
    pub tas_kt: Option<f32>,
}

/// "6,0": heading and speed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadingSpeed {
    pub mag_hdg_deg: f32,
    pub ias_kt: Option<f32>,
    pub mach: Option<f32>,
    pub baro_rate_fpm: Option<i32>,
    pub inertial_rate_fpm: Option<i32>,
}

/// What a DF20/21 message field holds.
#[derive(Clone, Debug, PartialEq)]
pub enum Mb {
    /// All 56 bits zero.
    Zero,
    Name(String),
    /// MB 1-8 = 0x10 or 0x30.
    Other,
    SelVert(SelVert),
    TrackTurn(TrackTurn),
    HeadingSpeed(HeadingSpeed),
    /// No layout, or more than one, fits.
    NotRecognised,
}

impl Mb {
    /// Index of the layout in the per-aircraft counters: 0 "4,0", 1 "5,0",
    /// 2 "6,0", 3 name, 4 not recognised; None for zero and other.
    pub fn slot(&self) -> Option<usize> {
        Some(match self {
            Mb::SelVert(_) => 0,
            Mb::TrackTurn(_) => 1,
            Mb::HeadingSpeed(_) => 2,
            Mb::Name(_) => 3,
            Mb::NotRecognised => 4,
            Mb::Zero | Mb::Other => return None,
        })
    }

    /// In words (the test mode's frame list).
    pub fn describe(&self) -> String {
        let o = |v: Option<String>| v.unwrap_or_else(|| "?".into());
        match self {
            Mb::Zero => "message field empty".into(),
            Mb::Other => "message field: other content (not shown)".into(),
            Mb::NotRecognised => "message field not recognised".into(),
            Mb::Name(n) => format!("message field: name {n}"),
            Mb::SelVert(s) => format!(
                "message field 4,0: selected altitude {} (autopilot panel), {} (flight computer), pressure setting {}",
                o(s.mcp_ft.map(|v| format!("{v} ft"))),
                o(s.fms_ft.map(|v| format!("{v} ft"))),
                o(s.baro_hpa.map(|v| format!("{v:.1} hPa")))
            ),
            Mb::TrackTurn(t) => format!(
                "message field 5,0: roll {}, track {:.1}°, ground speed {:.0} kt, turn {}, true airspeed {}",
                o(t.roll_deg.map(|v| format!("{v:.1}°"))),
                t.track_deg,
                t.gs_kt,
                o(t.turn_deg_s.map(|v| format!("{v:.2}°/s"))),
                o(t.tas_kt.map(|v| format!("{v:.0} kt")))
            ),
            Mb::HeadingSpeed(h) => format!(
                "message field 6,0: magnetic heading {:.1}°, indicated airspeed {}, Mach {}, barometric rate {}, inertial rate {}",
                h.mag_hdg_deg,
                o(h.ias_kt.map(|v| format!("{v:.0} kt"))),
                o(h.mach.map(|v| format!("{v:.3}"))),
                o(h.baro_rate_fpm.map(|v| format!("{v} ft/min"))),
                o(h.inertial_rate_fpm.map(|v| format!("{v} ft/min")))
            ),
        }
    }
}

/// What the same aircraft says elsewhere, for the cross-checks.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    /// ADS-B ground speed (kt) and track (degrees) heard in the last 10 s.
    pub velocity: Option<(f32, f32)>,
    /// Barometric altitude (ft).
    pub baro_alt_ft: Option<i32>,
}

/// The 56-bit message field of a DF20/21 frame.
pub fn mb_of(f: &RawFrame) -> u64 {
    f.field(33, 56)
}

/// MB bits `k`..`k + n - 1` (1-based).
fn b(mb: u64, k: u32, n: u32) -> u64 {
    (mb >> (56 - (k - 1) - n)) & ((1u64 << n) - 1)
}

/// Two's complement of `n` bits (the sign is the top bit).
fn signed(v: u64, n: u32) -> i32 {
    if v >> (n - 1) & 1 == 1 {
        v as i32 - (1i32 << n)
    } else {
        v as i32
    }
}

/// A status bit and its field: Some(value) when set, None when clear and
/// the field zero, Err when clear with a non-zero field.
fn status(mb: u64, s: u32, k: u32, n: u32) -> Result<Option<u64>, ()> {
    let v = b(mb, k, n);
    if b(mb, s, 1) == 1 {
        Ok(Some(v))
    } else if v == 0 {
        Ok(None)
    } else {
        Err(())
    }
}

fn angle_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

fn wrap360(d: f32) -> f32 {
    if d < 0.0 {
        d + 360.0
    } else {
        d
    }
}

/// "4,0" if the field fits.
pub fn sel_vert(mb: u64) -> Option<SelVert> {
    if b(mb, 40, 8) != 0 || b(mb, 52, 2) != 0 {
        return None;
    }
    let mcp = status(mb, 1, 2, 12).ok()?;
    let fms = status(mb, 14, 15, 12).ok()?;
    let baro = status(mb, 27, 28, 12).ok()?;
    let modes = status(mb, 48, 49, 3).ok()?;
    status(mb, 54, 55, 2).ok()?;
    if mcp.is_none() && fms.is_none() && baro.is_none() {
        return None;
    }
    let alt = |v: Option<u64>| -> Result<Option<i32>, ()> {
        match v {
            Some(v) => {
                let ft = v as i32 * 16;
                if (1000..=50000).contains(&ft) {
                    Ok(Some(ft))
                } else {
                    Err(())
                }
            }
            None => Ok(None),
        }
    };
    let mcp_ft = alt(mcp).ok()?;
    let fms_ft = alt(fms).ok()?;
    let baro_hpa = match baro {
        Some(v) => {
            let h = 800.0 + v as f32 * 0.1;
            if !(850.0..=1100.0).contains(&h) {
                return None;
            }
            Some(h)
        }
        None => None,
    };
    let modes = modes.map(|m| (m & 4 != 0, m & 2 != 0, m & 1 != 0));
    Some(SelVert { mcp_ft, fms_ft, baro_hpa, modes })
}

/// "5,0" if the field fits (with the cross-check against an ADS-B velocity).
pub fn track_turn(mb: u64, ctx: &Context) -> Option<TrackTurn> {
    let roll = status(mb, 1, 2, 10).ok()?;
    let trk = status(mb, 12, 13, 11).ok()??;
    let gs = status(mb, 24, 25, 10).ok()??;
    let turn = status(mb, 35, 36, 10).ok()?;
    let tas = status(mb, 46, 47, 10).ok()?;
    let roll_deg = roll.map(|v| signed(v, 10) as f32 * 45.0 / 256.0);
    if roll_deg.is_some_and(|r| r.abs() > 50.0) {
        return None;
    }
    let track_deg = wrap360(signed(trk, 11) as f32 * 90.0 / 512.0);
    let gs_kt = gs as f32 * 2.0;
    let tas_kt = tas.map(|v| v as f32 * 2.0);
    if gs_kt > 600.0 || tas_kt.is_some_and(|v| v > 600.0 || (gs_kt - v).abs() > 200.0) {
        return None;
    }
    if let Some((v, t)) = ctx.velocity {
        if (gs_kt - v).abs() > 20.0 || angle_diff(track_deg, t) > 15.0 {
            return None;
        }
    }
    let turn_deg_s = turn.map(|v| signed(v, 10) as f32 * 8.0 / 256.0);
    Some(TrackTurn { roll_deg, track_deg, gs_kt, turn_deg_s, tas_kt })
}

/// "6,0" if the field fits (with the cross-check of Mach against the
/// indicated airspeed at the barometric altitude).
pub fn heading_speed(mb: u64, ctx: &Context) -> Option<HeadingSpeed> {
    let hdg = status(mb, 1, 2, 11).ok()??;
    let ias = status(mb, 13, 14, 10).ok()?;
    let mach = status(mb, 24, 25, 10).ok()?;
    let br = status(mb, 35, 36, 10).ok()?;
    let ir = status(mb, 46, 47, 10).ok()?;
    if ias.is_none() && mach.is_none() {
        return None;
    }
    let ias_kt = ias.map(|v| v as f32);
    let mach = mach.map(|v| v as f32 * 0.004);
    let baro_rate_fpm = br.map(|v| signed(v, 10) * 32);
    let inertial_rate_fpm = ir.map(|v| signed(v, 10) * 32);
    if ias_kt.is_some_and(|v| v > 500.0) || mach.is_some_and(|m| m > 1.0) || baro_rate_fpm.is_some_and(|v| v.abs() > 6000) || inertial_rate_fpm.is_some_and(|v| v.abs() > 6000) {
        return None;
    }
    if let (Some(i), Some(m), Some(h)) = (ias_kt, mach, ctx.baro_alt_ft) {
        if (cas_from_mach(m as f64, h as f64) as f32 - i).abs() > 20.0 {
            return None;
        }
    }
    Some(HeadingSpeed { mag_hdg_deg: wrap360(signed(hdg, 11) as f32 * 90.0 / 512.0), ias_kt, mach, baro_rate_fpm, inertial_rate_fpm })
}

/// Calibrated airspeed (kt) of Mach `m` at pressure altitude `h_ft`
/// (standard atmosphere).
pub fn cas_from_mach(m: f64, h_ft: f64) -> f64 {
    const P0: f64 = 101_325.0;
    const A0_KT: f64 = 661.4786;
    let h_m = h_ft * 0.3048;
    let p = if h_m <= 11_000.0 {
        P0 * (1.0 - 2.255_77e-5 * h_m).powf(5.255_88)
    } else {
        22_632.06 * (-(h_m - 11_000.0) / 6_341.62).exp()
    };
    let qc = p * ((1.0 + 0.2 * m * m).powf(3.5) - 1.0);
    A0_KT * (5.0 * ((qc / P0 + 1.0).powf(2.0 / 7.0) - 1.0)).sqrt()
}

/// Recognises the message field.
pub fn classify(mb: u64, ctx: &Context) -> Mb {
    if mb == 0 {
        return Mb::Zero;
    }
    let head = b(mb, 1, 8);
    if head == 0x20 {
        let name: String = (0..8).map(|i| ident_char(b(mb, 9 + 6 * i, 6) as u32)).collect();
        if !name.contains('#') && !name.trim().is_empty() {
            return Mb::Name(name.trim_end().to_string());
        }
    }
    if head == 0x10 || head == 0x30 {
        return Mb::Other;
    }
    let a = sel_vert(mb).map(Mb::SelVert);
    let t = track_turn(mb, ctx).map(Mb::TrackTurn);
    let h = heading_speed(mb, ctx).map(Mb::HeadingSpeed);
    let mut fits = [a, t, h].into_iter().flatten();
    match (fits.next(), fits.next()) {
        (Some(m), None) => m,
        _ => Mb::NotRecognised,
    }
}

/// Whether two accepted messages of the same layout agree (ground speed 20
/// kt, track and heading 15 degrees, airspeed 20 kt, Mach 0.05, selected
/// altitudes and pressure equal; only the values present in both, and at
/// least one of them).
pub fn agree(a: &Mb, b: &Mb) -> bool {
    fn cmp<T: Copy>(x: Option<T>, y: Option<T>, n: &mut u32, ok: impl Fn(T, T) -> bool) -> bool {
        match (x, y) {
            (Some(x), Some(y)) => {
                *n += 1;
                ok(x, y)
            }
            _ => true,
        }
    }
    let mut n = 0;
    let good = match (a, b) {
        (Mb::SelVert(x), Mb::SelVert(y)) => {
            cmp(x.mcp_ft, y.mcp_ft, &mut n, |p, q| p == q) && cmp(x.fms_ft, y.fms_ft, &mut n, |p, q| p == q) && cmp(x.baro_hpa, y.baro_hpa, &mut n, |p, q| (p - q).abs() < 0.05)
        }
        (Mb::TrackTurn(x), Mb::TrackTurn(y)) => {
            cmp(Some(x.gs_kt), Some(y.gs_kt), &mut n, |p, q| (p - q).abs() <= 20.0)
                && cmp(Some(x.track_deg), Some(y.track_deg), &mut n, |p, q| angle_diff(p, q) <= 15.0)
                && cmp(x.tas_kt, y.tas_kt, &mut n, |p, q| (p - q).abs() <= 20.0)
        }
        (Mb::HeadingSpeed(x), Mb::HeadingSpeed(y)) => {
            cmp(Some(x.mag_hdg_deg), Some(y.mag_hdg_deg), &mut n, |p, q| angle_diff(p, q) <= 15.0)
                && cmp(x.ias_kt, y.ias_kt, &mut n, |p, q| (p - q).abs() <= 20.0)
                && cmp(x.mach, y.mach, &mut n, |p, q| (p - q).abs() <= 0.05)
        }
        _ => false,
    };
    good && n > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a message field from (first bit, width, value) triples.
    pub(crate) fn mb(fields: &[(u32, u32, u64)]) -> u64 {
        let mut m = 0u64;
        for &(k, n, v) in fields {
            m |= (v & ((1u64 << n) - 1)) << (56 - (k - 1) - n);
        }
        m
    }

    fn sel(mcp: u64, baro: u64) -> u64 {
        mb(&[(1, 1, 1), (2, 12, mcp), (27, 1, 1), (28, 12, baro)])
    }

    fn trk(roll: i64, track: i64, gs: u64, tas: u64) -> u64 {
        mb(&[(1, 1, 1), (2, 10, roll as u64), (12, 1, 1), (13, 11, track as u64), (24, 1, 1), (25, 10, gs), (35, 1, 1), (36, 10, 16), (46, 1, 1), (47, 10, tas)])
    }

    fn hdg(h: i64, ias: u64, mach: u64, br: i64) -> u64 {
        mb(&[(1, 1, 1), (2, 11, h as u64), (13, 1, 1), (14, 10, ias), (24, 1, 1), (25, 10, mach), (35, 1, 1), (36, 10, br as u64)])
    }

    #[test]
    fn layouts_accepted() {
        let c = Context::default();
        // 5008 ft = 313 x 16, 1021.0 hPa = 800 + 2210 x 0.1.
        match classify(sel(313, 2210), &c) {
            Mb::SelVert(s) => {
                assert_eq!(s.mcp_ft, Some(5008));
                assert_eq!(s.fms_ft, None);
                assert!((s.baro_hpa.unwrap() - 1021.0).abs() < 0.01);
            }
            m => panic!("{m:?}"),
        }
        // Roll 60 x 45/256 = 10.5°, track 683 x 90/512 = 120.1°, 250 kt, TAS 246 kt.
        match classify(trk(60, 683, 125, 123), &c) {
            Mb::TrackTurn(t) => {
                assert!((t.roll_deg.unwrap() - 10.55).abs() < 0.01);
                assert!((t.track_deg - 120.06).abs() < 0.01);
                assert_eq!(t.gs_kt, 250.0);
                assert_eq!(t.tas_kt, Some(246.0));
                assert!((t.turn_deg_s.unwrap() - 0.5).abs() < 1e-6);
            }
            m => panic!("{m:?}"),
        }
        // Negative roll and track (two's complement).
        match classify(trk(-8, -100, 125, 123), &c) {
            Mb::TrackTurn(t) => {
                assert!((t.roll_deg.unwrap() + 1.406).abs() < 0.01);
                assert!((t.track_deg - (360.0 - 17.58)).abs() < 0.01);
            }
            m => panic!("{m:?}"),
        }
        // Heading 671 x 90/512 = 118°, 205 kt, Mach 96 x 0.004 = 0.384, -22 x 32 = -704 ft/min.
        match classify(hdg(671, 205, 96, -22), &c) {
            Mb::HeadingSpeed(h) => {
                assert!((h.mag_hdg_deg - 117.95).abs() < 0.01);
                assert_eq!(h.ias_kt, Some(205.0));
                assert!((h.mach.unwrap() - 0.384).abs() < 1e-5);
                assert_eq!(h.baro_rate_fpm, Some(-704));
            }
            m => panic!("{m:?}"),
        }
        // The name (MB 1-8 = 0x20, "TEST202").
        let chars: Vec<u64> = "TEST202 ".bytes().map(|ch| match ch {
            b'A'..=b'Z' => (ch - b'A' + 1) as u64,
            b'0'..=b'9' => (ch - b'0' + 48) as u64,
            _ => 32,
        }).collect();
        let mut f: Vec<(u32, u32, u64)> = vec![(1, 8, 0x20)];
        for (i, &v) in chars.iter().enumerate() {
            f.push((9 + 6 * i as u32, 6, v));
        }
        assert_eq!(classify(mb(&f), &c), Mb::Name("TEST202".into()));
        assert_eq!(classify(0, &c), Mb::Zero);
        assert_eq!(classify(mb(&[(1, 8, 0x10), (20, 4, 3)]), &c), Mb::Other);
        assert_eq!(classify(mb(&[(1, 8, 0x30), (20, 4, 3)]), &c), Mb::Other);
    }

    #[test]
    fn layouts_rejected() {
        let c = Context::default();
        // Status rule: "4,0" with the flight computer's status clear but its field set.
        assert!(sel_vert(sel(313, 2210) | mb(&[(15, 12, 5)])).is_none());
        // Status rule: "5,0" without the track status.
        assert!(track_turn(trk(60, 683, 125, 123) & !mb(&[(12, 1, 1)]) & !mb(&[(13, 11, 0x7FF)]), &c).is_none());
        // Status rule: "6,0" without airspeed and Mach.
        assert!(heading_speed(mb(&[(1, 1, 1), (2, 11, 671)]), &c).is_none());
        // Reserved bit: "4,0" with MB 40 set.
        assert!(sel_vert(sel(313, 2210) | mb(&[(40, 1, 1)])).is_none());
        // Ranges.
        assert!(sel_vert(sel(40, 2210)).is_none(), "640 ft");
        assert!(sel_vert(sel(313, 400)).is_none(), "840 hPa");
        assert!(track_turn(trk(300, 683, 125, 123), &c).is_none(), "roll 52.7°");
        assert!(track_turn(trk(60, 683, 320, 200), &c).is_none(), "640 kt");
        assert!(track_turn(trk(60, 683, 250, 120), &c).is_none(), "|GS - TAS| 260 kt");
        assert!(heading_speed(hdg(671, 510, 96, -22), &c).is_none(), "510 kt");
        assert!(heading_speed(hdg(671, 205, 260, -22), &c).is_none(), "Mach 1.04");
        assert!(heading_speed(hdg(671, 205, 96, -200), &c).is_none(), "6400 ft/min");
        // Cross-checks: ground speed against ADS-B, Mach against the indicated airspeed.
        let v = Context { velocity: Some((300.0, 120.0)), baro_alt_ft: None };
        assert!(track_turn(trk(60, 683, 125, 123), &v).is_none(), "250 kt against 300 kt");
        let v = Context { velocity: Some((255.0, 140.0)), baro_alt_ft: None };
        assert!(track_turn(trk(60, 683, 125, 123), &v).is_none(), "track 120° against 140°");
        let v = Context { velocity: Some((255.0, 125.0)), baro_alt_ft: None };
        assert!(track_turn(trk(60, 683, 125, 123), &v).is_some());
        let alt = Context { velocity: None, baro_alt_ft: Some(12000) };
        assert!(heading_speed(hdg(671, 205, 96, -22), &alt).is_some(), "Mach 0.384 at 12000 ft is about 204 kt");
        assert!(heading_speed(hdg(671, 250, 96, -22), &alt).is_none(), "250 kt against about 204 kt");
        assert!(heading_speed(hdg(671, 250, 96, -22), &c).is_some(), "no altitude: no check");
    }

    #[test]
    fn ambiguity_not_used() {
        // A field that two layouts accept at once (found by search) is not used.
        let c = Context::default();
        let mut found = None;
        // Search a small space for a field that fits two layouts.
        'outer: for a in 70..200u64 {
            for x in 0..64u64 {
                let m = mb(&[(1, 1, 1), (2, 12, a), (13, 1, 1), (14, 6, x)]);
                let n = [sel_vert(m).is_some(), track_turn(m, &c).is_some(), heading_speed(m, &c).is_some()].iter().filter(|&&v| v).count();
                if n >= 2 {
                    found = Some(m);
                    break 'outer;
                }
            }
        }
        let m = found.expect("a field fitting two layouts");
        assert_eq!(classify(m, &c), Mb::NotRecognised);
    }

    #[test]
    fn agreement() {
        let c = Context::default();
        let a = classify(trk(60, 683, 125, 123), &c);
        let b = classify(trk(60, 690, 130, 123), &c);
        let far = classify(trk(60, 683, 150, 150), &c);
        assert!(agree(&a, &b));
        assert!(!agree(&a, &far), "ground speed 50 kt apart");
        let h1 = classify(hdg(671, 205, 96, -22), &c);
        let h2 = classify(hdg(671, 205, 120, -22), &c);
        assert!(!agree(&h1, &h2), "Mach 0.096 apart");
        assert!(!agree(&a, &h1), "different layouts");
        let s1 = classify(sel(313, 2210), &c);
        let s2 = classify(sel(314, 2210), &c);
        assert!(agree(&s1, &s1.clone()));
        assert!(!agree(&s1, &s2), "selected altitude must be equal");
    }

    #[test]
    fn cas_of_mach() {
        assert!((cas_from_mach(0.384, 12000.0) - 203.9).abs() < 1.0);
        assert!((cas_from_mach(0.78, 36000.0) - 258.4).abs() < 1.0);
        assert!((cas_from_mach(0.3, 0.0) - 198.4).abs() < 1.0);
    }
}
