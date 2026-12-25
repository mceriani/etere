//! AIS message contents (ITU-R M.1371; field layout as described on the
//! gpsd "AIVDM/AIVDO protocol decoding" page,
//! <https://gpsd.gitlab.io/gpsd/AIVDM.html>).
//!
//! The message bits are the de-stuffed HDLC bytes read most significant bit
//! first. Read here: types 1, 2, 3 (class A position), 4 (base station),
//! 5 (static and voyage data), 9 (SAR aircraft), 18 and 19 (class B
//! position), 21 (aid to navigation), 24 parts A and B (class B static).
//! Any other type is reported by number only ("not read"). Values the
//! standard marks "not available" are `None`, never numbers.

/// Reads big-endian bit fields of a message (bit 0 = MSB of byte 0).
pub struct Bits<'a> {
    b: &'a [u8],
}

impl<'a> Bits<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Bits { b }
    }

    pub fn len(&self) -> usize {
        self.b.len() * 8
    }

    pub fn is_empty(&self) -> bool {
        self.b.is_empty()
    }

    /// Unsigned field; bits past the end read as 0.
    pub fn u(&self, start: usize, len: usize) -> u64 {
        let mut v = 0u64;
        for i in start..start + len {
            let bit = self.b.get(i / 8).map_or(0, |x| (x >> (7 - i % 8)) & 1);
            v = (v << 1) | bit as u64;
        }
        v
    }

    /// Two's-complement signed field.
    pub fn i(&self, start: usize, len: usize) -> i64 {
        let v = self.u(start, len);
        if len > 0 && v >> (len - 1) & 1 == 1 {
            v as i64 - (1i64 << len)
        } else {
            v as i64
        }
    }

    /// Six-bit text of `chars` characters: cut at the first `@` (padding),
    /// trailing spaces removed. Characters past the end are not read.
    pub fn text(&self, start: usize, chars: usize) -> String {
        let mut s = String::with_capacity(chars);
        for k in 0..chars {
            let p = start + 6 * k;
            if p + 6 > self.len() {
                break;
            }
            let v = self.u(p, 6) as u8;
            if v == 0 {
                break;
            }
            s.push(if v < 32 { (v + 64) as char } else { v as char });
        }
        s.trim_end().to_string()
    }
}

/// A position report's kinematics (types 1-3, 4, 9, 18, 19, 21).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Position {
    /// Degrees, north positive.
    pub lat: Option<f64>,
    /// Degrees, east positive.
    pub lon: Option<f64>,
    /// Speed over ground, knots (`speed_over` = 1022: at least that).
    pub sog_kn: Option<f64>,
    pub sog_over: bool,
    /// Course over ground, degrees.
    pub cog: Option<f64>,
    /// True heading, degrees.
    pub heading: Option<u16>,
    /// Navigation status (0-14; 15 "not defined" is `None`).
    pub status: Option<u8>,
    /// Altitude of a SAR aircraft, m (`alt_over`: 4094 m or more).
    pub altitude_m: Option<u16>,
    pub alt_over: bool,
}

/// Estimated time of arrival: month, day, hour, minute (each optional).
pub type Eta = (Option<u8>, Option<u8>, Option<u8>, Option<u8>);

/// Static data (types 5, 19, 21, 24).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Static {
    pub name: Option<String>,
    pub callsign: Option<String>,
    pub imo: Option<u32>,
    pub ship_type: Option<u8>,
    /// To bow, stern, port, starboard, m.
    pub dims: Option<[u16; 4]>,
    pub mothership: Option<u32>,
    pub vendor: Option<String>,
    /// Month, day, hour, minute (each optional).
    pub eta: Option<Eta>,
    pub draught_m: Option<f64>,
    pub destination: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    /// Types 1, 2, 3 (class A), 18 (class B), 9 (SAR aircraft).
    Position(Position),
    /// Type 4: UTC date and time (year, month, day, hour, minute, second)
    /// when all valid, and the station's position.
    Base { utc: Option<(u16, u8, u8, u8, u8, u8)>, pos: Position },
    /// Type 5.
    Voyage(Static),
    /// Type 19: class B extended position with static data.
    Extended(Position, Static),
    /// Type 21.
    AidToNavigation { aid_type: u8, pos: Position, stat: Static, off_position: Option<bool>, virtual_aid: bool },
    /// Type 24 part A (name) or B (the rest).
    StaticB { part: u8, stat: Static },
    /// A type not read here (or a type 24 with a part number not allowed).
    Unread,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AisMessage {
    pub msg_type: u8,
    pub repeat: u8,
    pub mmsi: u32,
    /// Message length, bits.
    pub bits: usize,
    pub body: Body,
    /// The message bytes (without FCS).
    pub raw: Vec<u8>,
}

/// Plausible lengths (bits) of the types read here: a frame of another
/// length is not taken as that type (a 16-bit FCS alone lets through about
/// one random frame in 65536).
fn length_ok(t: u8, bits: usize) -> bool {
    match t {
        1..=4 | 9 | 18 => bits == 168,
        // Type 5 is 424 bits; 420 and 422 are seen in the wild (whole bytes here).
        5 => (416..=424).contains(&bits),
        19 => bits == 312,
        21 => (272..=360).contains(&bits),
        24 => bits == 160 || bits == 168,
        _ => true,
    }
}

fn lon(b: &Bits, at: usize) -> Option<f64> {
    let v = b.i(at, 28) as f64 / 600_000.0;
    (v.abs() <= 180.0).then_some(v)
}

fn lat(b: &Bits, at: usize) -> Option<f64> {
    let v = b.i(at, 27) as f64 / 600_000.0;
    (v.abs() <= 90.0).then_some(v)
}

fn sog(b: &Bits, at: usize, tenths: bool) -> (Option<f64>, bool) {
    let v = b.u(at, 10);
    match v {
        1023 => (None, false),
        _ => (Some(if tenths { v as f64 / 10.0 } else { v as f64 }), v == 1022),
    }
}

fn cog(b: &Bits, at: usize) -> Option<f64> {
    let v = b.u(at, 12);
    (v < 3600).then(|| v as f64 / 10.0)
}

fn heading(b: &Bits, at: usize) -> Option<u16> {
    let v = b.u(at, 9) as u16;
    (v < 360).then_some(v)
}

fn dims(b: &Bits, at: usize) -> Option<[u16; 4]> {
    let d = [b.u(at, 9) as u16, b.u(at + 9, 9) as u16, b.u(at + 18, 6) as u16, b.u(at + 24, 6) as u16];
    (d.iter().any(|&v| v > 0)).then_some(d)
}

fn opt_text(s: String) -> Option<String> {
    (!s.is_empty()).then_some(s)
}

fn ship_type(b: &Bits, at: usize) -> Option<u8> {
    let v = b.u(at, 8) as u8;
    (1..100).contains(&v).then_some(v)
}

/// An auxiliary craft's MMSI: 98XXXYYYY.
pub fn is_auxiliary(mmsi: u32) -> bool {
    (980_000_000..990_000_000).contains(&mmsi)
}

impl AisMessage {
    /// Parses a message whose FCS was checked (bytes without FCS). `None`
    /// when the type number is not an AIS one (0 or above 27) or the length
    /// does not fit the type.
    pub fn parse(raw: &[u8]) -> Option<AisMessage> {
        let b = Bits::new(raw);
        let bits = b.len();
        if bits < 40 {
            return None;
        }
        let t = b.u(0, 6) as u8;
        if !(1..=27).contains(&t) || !length_ok(t, bits) {
            return None;
        }
        let mmsi = b.u(8, 30) as u32;
        let body = match t {
            1..=3 => {
                let (sog_kn, sog_over) = sog(&b, 50, true);
                let st = b.u(38, 4) as u8;
                Body::Position(Position {
                    lat: lat(&b, 89),
                    lon: lon(&b, 61),
                    sog_kn,
                    sog_over,
                    cog: cog(&b, 116),
                    heading: heading(&b, 128),
                    status: (st != 15).then_some(st),
                    ..Default::default()
                })
            }
            4 => {
                let (y, mo, d, h, mi, s) = (b.u(38, 14) as u16, b.u(52, 4) as u8, b.u(56, 5) as u8, b.u(61, 5) as u8, b.u(66, 6) as u8, b.u(72, 6) as u8);
                let utc = (y > 0 && (1..=12).contains(&mo) && (1..=31).contains(&d) && h < 24 && mi < 60 && s < 60).then_some((y, mo, d, h, mi, s));
                Body::Base { utc, pos: Position { lat: lat(&b, 107), lon: lon(&b, 79), ..Default::default() } }
            }
            5 => {
                let imo = b.u(40, 30) as u32;
                let (mo, d, h, mi) = (b.u(274, 4) as u8, b.u(278, 5) as u8, b.u(283, 5) as u8, b.u(288, 6) as u8);
                let eta = ((1..=12).contains(&mo).then_some(mo), (1..=31).contains(&d).then_some(d), (h < 24).then_some(h), (mi < 60).then_some(mi));
                let draught = b.u(294, 8);
                Body::Voyage(Static {
                    name: opt_text(b.text(112, 20)),
                    callsign: opt_text(b.text(70, 7)),
                    imo: (imo > 0).then_some(imo),
                    ship_type: ship_type(&b, 232),
                    dims: dims(&b, 240),
                    eta: (eta.0.is_some() || eta.1.is_some()).then_some(eta),
                    draught_m: (draught > 0).then(|| draught as f64 / 10.0),
                    destination: opt_text(b.text(302, 20)),
                    ..Default::default()
                })
            }
            9 => {
                let (sog_kn, sog_over) = sog(&b, 50, false);
                let alt = b.u(38, 12) as u16;
                Body::Position(Position {
                    lat: lat(&b, 89),
                    lon: lon(&b, 61),
                    sog_kn,
                    sog_over,
                    cog: cog(&b, 116),
                    altitude_m: (alt != 4095).then_some(alt),
                    alt_over: alt == 4094,
                    ..Default::default()
                })
            }
            18 | 19 => {
                let (sog_kn, sog_over) = sog(&b, 46, true);
                let pos = Position { lat: lat(&b, 85), lon: lon(&b, 57), sog_kn, sog_over, cog: cog(&b, 112), heading: heading(&b, 124), ..Default::default() };
                if t == 18 {
                    Body::Position(pos)
                } else {
                    Body::Extended(pos, Static { name: opt_text(b.text(143, 20)), ship_type: ship_type(&b, 263), dims: dims(&b, 271), ..Default::default() })
                }
            }
            21 => {
                let mut name = b.text(43, 20);
                // Name extension: only when the 20-character name is full.
                if name.len() == 20 && bits > 272 {
                    name.push_str(&b.text(272, (bits - 272) / 6));
                    name = name.trim_end().to_string();
                }
                let second = b.u(253, 6);
                Body::AidToNavigation {
                    aid_type: b.u(38, 5) as u8,
                    pos: Position { lat: lat(&b, 192), lon: lon(&b, 164), ..Default::default() },
                    stat: Static { name: opt_text(name), dims: dims(&b, 219), ..Default::default() },
                    off_position: (second <= 59).then(|| b.u(259, 1) == 1),
                    virtual_aid: b.u(269, 1) == 1,
                }
            }
            24 => match b.u(38, 2) as u8 {
                0 => Body::StaticB { part: 0, stat: Static { name: opt_text(b.text(40, 20)), ..Default::default() } },
                1 => {
                    let mut stat = Static { ship_type: ship_type(&b, 40), vendor: opt_text(b.text(48, 3)), callsign: opt_text(b.text(90, 7)), ..Default::default() };
                    if is_auxiliary(mmsi) {
                        let m = b.u(132, 30) as u32;
                        stat.mothership = (m > 0).then_some(m);
                    } else {
                        stat.dims = dims(&b, 132);
                    }
                    Body::StaticB { part: 1, stat }
                }
                _ => Body::Unread,
            },
            _ => Body::Unread,
        };
        Some(AisMessage { msg_type: t, repeat: b.u(6, 2) as u8, mmsi, bits, body, raw: raw.to_vec() })
    }

    /// The position carried, if any.
    pub fn position(&self) -> Option<&Position> {
        match &self.body {
            Body::Position(p) | Body::Base { pos: p, .. } | Body::Extended(p, _) | Body::AidToNavigation { pos: p, .. } => Some(p),
            _ => None,
        }
    }

    /// The static data carried, if any.
    pub fn static_data(&self) -> Option<&Static> {
        match &self.body {
            Body::Voyage(s) | Body::Extended(_, s) | Body::AidToNavigation { stat: s, .. } | Body::StaticB { stat: s, .. } => Some(s),
            _ => None,
        }
    }

    /// Who sent it, in Italian: "nave 123456789", "nave classe B ...",
    /// "stazione base ...", "aereo SAR ...", "aiuto alla navigazione ...".
    pub fn station(&self) -> String {
        let what = match self.msg_type {
            1..=3 | 5 => "ship",
            18 | 19 | 24 => "class B ship",
            4 => "base station",
            9 => "SAR aircraft",
            21 => "aid to navigation",
            _ => "station",
        };
        format!("{what} {}", mmsi_text(self.mmsi))
    }

    /// One line in Italian (without the "AIS:" prefix).
    pub fn text(&self) -> String {
        let mut parts: Vec<String> = vec![self.station()];
        match &self.body {
            Body::Position(p) => {
                position_parts(p, &mut parts);
                if let Some(s) = p.status {
                    parts.push(nav_status(s).to_string());
                }
            }
            Body::Base { utc, pos } => {
                if let Some((y, mo, d, h, mi, s)) = utc {
                    parts.push(format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02} UTC"));
                }
                position_parts(pos, &mut parts);
            }
            Body::Voyage(s) => static_parts(s, &mut parts),
            Body::Extended(p, s) => {
                position_parts(p, &mut parts);
                static_parts(s, &mut parts);
            }
            Body::AidToNavigation { aid_type, pos, stat, off_position, virtual_aid } => {
                if let Some(n) = &stat.name {
                    parts.push(format!("\"{n}\""));
                }
                parts.push(aid_type_text(*aid_type));
                position_parts(pos, &mut parts);
                if let Some(d) = stat.dims {
                    parts.push(dims_text(d));
                }
                if *virtual_aid {
                    parts.push("virtual".into());
                }
                if *off_position == Some(true) {
                    parts.push("off position".into());
                }
            }
            Body::StaticB { part, stat } => {
                parts.push(format!("static data, part {}", if *part == 0 { "A" } else { "B" }));
                static_parts(stat, &mut parts);
            }
            Body::Unread => {
                return format!("message of type {} from {}, not read", self.msg_type, mmsi_text(self.mmsi));
            }
        }
        parts.join(" · ")
    }
}

fn mmsi_text(m: u32) -> String {
    format!("{m:09}")
}

/// A decimal number (decimal point).
pub fn num(v: f64, decimals: usize) -> String {
    format!("{v:.decimals$}")
}

/// "45.1234° N 9.1234° E" (W for west).
pub fn latlon_text(lat: f64, lon: f64) -> String {
    format!("{}° {} {}° {}", num(lat.abs(), 4), if lat >= 0.0 { 'N' } else { 'S' }, num(lon.abs(), 4), if lon >= 0.0 { 'E' } else { 'W' })
}

fn position_parts(p: &Position, parts: &mut Vec<String>) {
    if let (Some(la), Some(lo)) = (p.lat, p.lon) {
        parts.push(latlon_text(la, lo));
    } else {
        parts.push("position not available".into());
    }
    if let Some(a) = p.altitude_m {
        parts.push(format!("altitude {}{a} m", if p.alt_over { "≥" } else { "" }));
    }
    if let Some(c) = p.cog {
        parts.push(format!("course {}°", num(c, 0)));
    }
    if let Some(h) = p.heading {
        parts.push(format!("heading {h}°"));
    }
    if let Some(s) = p.sog_kn {
        parts.push(format!("{}{} knots ({} km/h)", if p.sog_over { "≥" } else { "" }, num(s, 1), num(s * 1.852, 0)));
    }
}

fn dims_text(d: [u16; 4]) -> String {
    format!("{} × {} m", d[0] + d[1], d[2] + d[3])
}

fn static_parts(s: &Static, parts: &mut Vec<String>) {
    if let Some(n) = &s.name {
        parts.push(format!("\"{n}\""));
    }
    if let Some(c) = &s.callsign {
        parts.push(format!("call sign {c}"));
    }
    if let Some(i) = s.imo {
        parts.push(format!("IMO {i}"));
    }
    if let Some(t) = s.ship_type {
        parts.push(format!("type {t} ({})", ship_type_text(t)));
    }
    if let Some(d) = s.dims {
        parts.push(dims_text(d));
    }
    if let Some(m) = s.mothership {
        parts.push(format!("mother ship {}", mmsi_text(m)));
    }
    if let Some(d) = s.draught_m {
        parts.push(format!("draught {} m", num(d, 1)));
    }
    if let Some(d) = &s.destination {
        parts.push(format!("destination \"{d}\""));
    }
    if let Some((mo, d, h, mi)) = s.eta {
        let day = match (d, mo) {
            (Some(d), Some(m)) => format!("{d:02}/{m:02}"),
            (None, Some(m)) => format!("month {m:02}"),
            (Some(d), None) => format!("day {d:02}"),
            (None, None) => String::new(),
        };
        let time = match (h, mi) {
            (Some(h), Some(mi)) => format!(" {h:02}:{mi:02} UTC"),
            _ => String::new(),
        };
        parts.push(format!("expected arrival {day}{time}"));
    }
    if let Some(v) = &s.vendor {
        parts.push(format!("builder {v}"));
    }
}

/// Navigation status (types 1-3).
pub fn nav_status(s: u8) -> &'static str {
    match s {
        0 => "under way using engine",
        1 => "at anchor",
        2 => "not under command",
        3 => "restricted manoeuvrability",
        4 => "constrained by draught",
        5 => "moored",
        6 => "aground",
        7 => "engaged in fishing",
        8 => "under way sailing",
        14 => "AIS-SART active",
        _ => "reserved status",
    }
}

/// Ship and cargo type, by category (first digit, a few second digits).
pub fn ship_type_text(t: u8) -> &'static str {
    match t {
        20..=29 => "wing in ground",
        30 => "fishing",
        31 | 32 => "towing",
        33 => "dredging",
        34 => "diving",
        35 => "military",
        36 => "sailing",
        37 => "pleasure craft",
        40..=49 => "high speed",
        50 => "pilot",
        51 => "search and rescue",
        52 => "tug",
        53 => "port tender",
        54 => "anti-pollution",
        55 => "law enforcement",
        58 => "medical transport",
        60..=69 => "passenger",
        70..=79 => "cargo",
        80..=89 => "tanker",
        90..=99 => "other",
        _ => "reserved",
    }
}

/// Aid-to-navigation type (type 21).
pub fn aid_type_text(t: u8) -> String {
    let s = match t {
        0 => return "type not given".into(),
        1 => "reference point",
        2 => "RACON",
        3 => "fixed structure off shore",
        5 => "light without sectors",
        6 => "light with sectors",
        7 => "leading light front",
        8 => "leading light rear",
        9..=12 => "cardinal beacon",
        13 => "port hand beacon",
        14 => "starboard hand beacon",
        15 | 16 => "preferred channel beacon",
        17 => "isolated danger beacon",
        18 => "safe water beacon",
        19 => "special mark beacon",
        20..=23 => "cardinal buoy",
        24 => "port hand buoy",
        25 => "starboard hand buoy",
        26 | 27 => "preferred channel buoy",
        28 => "isolated danger buoy",
        29 => "safe water buoy",
        30 => "special mark buoy",
        31 => "light vessel or rig",
        _ => "reserved type",
    };
    let dir = match t {
        9 | 20 => " north",
        10 | 21 => " east",
        11 | 22 => " south",
        12 | 23 => " west",
        _ => "",
    };
    format!("{s}{dir}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ais::synth::dearmor;

    // Test vectors: the sample sentences of the gpsd project's
    // test/sample.aivdm (https://gitlab.com/gpsd/gpsd/-/raw/master/test/sample.aivdm),
    // with the decoded values stated there and in gpsd's own decoding of
    // them (https://gitlab.com/gpsd/gpsd/-/raw/master/test/sample.aivdm.chk);
    // field layout from https://gpsd.gitlab.io/gpsd/AIVDM.html.

    fn parse(payload: &str, fill: usize) -> AisMessage {
        AisMessage::parse(&dearmor(payload, fill)).expect("parsed")
    }

    fn close(a: Option<f64>, b: f64, eps: f64) -> bool {
        a.is_some_and(|a| (a - b).abs() < eps)
    }

    #[test]
    fn type_1_class_a_position() {
        let m = parse("15RTgt0PAso;90TKcjM8h6g208CQ", 0);
        assert_eq!((m.msg_type, m.mmsi), (1, 371798000));
        let Body::Position(p) = &m.body else { panic!("{m:?}") };
        assert_eq!(p.status, Some(0));
        assert!(close(p.sog_kn, 12.3, 1e-9) && close(p.cog, 224.0, 1e-9));
        assert_eq!(p.heading, Some(215));
        assert!(close(p.lon, -123.395383333, 1e-8) && close(p.lat, 48.38163333333, 1e-8), "{p:?}");
        assert_eq!(m.text(), "ship 371798000 · 48.3816° N 123.3954° W · course 224° · heading 215° · 12.3 knots (23 km/h) · under way using engine");
    }

    #[test]
    fn type_4_base_station() {
        let m = parse("403OviQuMGCqWrRO9>E6fE700@GO", 0);
        assert_eq!((m.msg_type, m.mmsi), (4, 3669702));
        let Body::Base { utc, pos } = &m.body else { panic!("{m:?}") };
        assert_eq!(*utc, Some((2007, 5, 14, 19, 57, 39)));
        assert!(close(pos.lon, -76.35236166666667, 1e-8) && close(pos.lat, 36.88376666666667, 1e-8));
        assert!(m.text().starts_with("base station 003669702 · 2007-05-14 19:57:39 UTC · 36.8838° N 76.3524° W"), "{}", m.text());
    }

    #[test]
    fn type_5_two_part_static_and_voyage() {
        // The two NMEA fragments joined; the second has 2 fill bits.
        let p = concat!("55?MbV02;H;s<HtKR20EHE:0@T4@Dn2222222216L961O5Gf0NSQEp6ClRp8", "88888888880");
        let m = parse(p, 2);
        assert_eq!((m.msg_type, m.mmsi), (5, 351759000));
        let Body::Voyage(s) = &m.body else { panic!("{m:?}") };
        assert_eq!(s.imo, Some(9134270));
        assert_eq!(s.callsign.as_deref(), Some("3FOF8"));
        assert_eq!(s.name.as_deref(), Some("EVER DIADEM"));
        assert_eq!(s.ship_type, Some(70));
        assert_eq!(s.dims, Some([225, 70, 1, 31]));
        // ETA 05-15 14:00 in sample.aivdm.chk (the comment in sample.aivdm
        // says hour 16; the bits say 14, as gpsd's decoding).
        assert_eq!(s.eta, Some((Some(5), Some(15), Some(14), Some(0))));
        assert_eq!(s.draught_m, Some(12.2));
        assert_eq!(s.destination.as_deref(), Some("NEW YORK"));
        assert_eq!(
            m.text(),
            "ship 351759000 · \"EVER DIADEM\" · call sign 3FOF8 · IMO 9134270 · type 70 (cargo) · 295 × 32 m · draught 12.2 m · destination \"NEW YORK\" · expected arrival 15/05 14:00 UTC"
        );
    }

    #[test]
    fn type_9_sar_aircraft() {
        let m = parse("91b77=h3h00nHt0Q3r@@07000<0b", 0);
        assert_eq!((m.msg_type, m.mmsi), (9, 111265591));
        let Body::Position(p) = &m.body else { panic!("{m:?}") };
        assert_eq!(p.altitude_m, Some(15));
        assert_eq!(p.sog_kn, Some(0.0));
        assert_eq!(p.cog, Some(0.0));
        // 7128960 and 34667073 in 1/10000 minute.
        assert!(close(p.lon, 7128960.0 / 600_000.0, 1e-9) && close(p.lat, 34667073.0 / 600_000.0, 1e-9), "{p:?}");
    }

    #[test]
    fn type_18_class_b_position_heading_not_available() {
        let m = parse("B52K>;h00Fc>jpUlNV@ikwpUoP06", 0);
        assert_eq!((m.msg_type, m.mmsi), (18, 338087471));
        let Body::Position(p) = &m.body else { panic!("{m:?}") };
        assert!(close(p.sog_kn, 0.1, 1e-9) && close(p.cog, 79.6, 1e-9));
        assert_eq!(p.heading, None);
        assert!(close(p.lon, -74.07213166666667, 1e-8) && close(p.lat, 40.68454, 1e-8));
        assert!(!m.text().contains("heading"), "{}", m.text());
    }

    #[test]
    fn type_21_aid_to_navigation_with_name_extension() {
        let p = concat!("E1mg=5J1T4W0h97aRh6ba84<h2d;W:Te=eLvH50```q", ":D44QDlp0C1DU00");
        let m = parse(p, 2);
        assert_eq!((m.msg_type, m.mmsi), (21, 123456789));
        let Body::AidToNavigation { aid_type, pos, stat, off_position, virtual_aid } = &m.body else { panic!("{m:?}") };
        assert_eq!(*aid_type, 20);
        assert_eq!(stat.name.as_deref(), Some("CHINA ROSE MURPHY EXPRESS ALERT"));
        assert!(close(pos.lon, -122.698591667, 1e-8) && close(pos.lat, 47.9206183333, 1e-8));
        assert_eq!(stat.dims, Some([5, 5, 5, 5]));
        assert_eq!(*off_position, Some(false));
        assert!(!virtual_aid);
        assert!(m.text().contains("cardinal buoy north"), "{}", m.text());
    }

    #[test]
    fn type_24_parts_a_and_b() {
        let a = parse("H42O55i18tMET00000000000000", 2);
        assert_eq!((a.msg_type, a.mmsi), (24, 271041815));
        assert_eq!(a.body, Body::StaticB { part: 0, stat: Static { name: Some("PROGUY".into()), ..Default::default() } });
        let b = parse("H42O55lti4hhhilD3nink000?050", 0);
        assert_eq!((b.msg_type, b.mmsi), (24, 271041815));
        let Body::StaticB { part: 1, stat } = &b.body else { panic!("{b:?}") };
        assert_eq!(stat.ship_type, Some(60));
        // gpsd prints the old 7-character vendor field "1D00014" (model 12,
        // serial 199796 in ITU-R M.1371-4 terms): the vendor is "1D0".
        assert_eq!(stat.vendor.as_deref(), Some("1D0"));
        assert_eq!(stat.callsign.as_deref(), Some("TC6163"));
        assert_eq!(stat.dims, Some([0, 15, 0, 5]));
        assert_eq!(b.text(), "class B ship 271041815 · static data, part B · call sign TC6163 · type 60 (passenger) · 15 × 5 m · builder 1D0");
    }

    #[test]
    fn not_available_values_are_absent() {
        // Type 1 built with every "not available" value (invented MMSI).
        let mut w = crate::ais::synth::BitWriter::default();
        w.put(1, 6).put(0, 2).put(999_000_001, 30).put(15, 4).put(0x80, 8).put(1023, 10).put(0, 1);
        w.put_i(181 * 600_000, 28).put_i(91 * 600_000, 27).put(3600, 12).put(511, 9).put(60, 6).put(0, 2).put(0, 3).put(0, 1).put(0, 19);
        let m = AisMessage::parse(&w.bytes()).unwrap();
        let Body::Position(p) = &m.body else { panic!() };
        assert_eq!(*p, Position::default());
        assert_eq!(m.text(), "ship 999000001 · position not available");
    }

    #[test]
    fn other_types_are_not_read_and_bad_frames_refused() {
        let mut w = crate::ais::synth::BitWriter::default();
        w.put(8, 6).put(0, 2).put(999_000_002, 30).put(0, 2).put(0x1234, 16).put(0xAB, 8).put(0, 8);
        let m = AisMessage::parse(&w.bytes()).unwrap();
        assert_eq!(m.body, Body::Unread);
        assert_eq!(m.text(), "message of type 8 from 999000002, not read");
        // Type 0, type 40 and a type 1 of the wrong length.
        assert!(AisMessage::parse(&[0u8; 21]).is_none());
        assert!(AisMessage::parse(&[40 << 2; 21]).is_none());
        assert!(AisMessage::parse(&[1 << 2; 20]).is_none());
    }
}
