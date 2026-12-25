//! Mode S frames: the 24-bit parity (CRC, generator 0xFFF409), field access
//! and the decoding of the formats this receiver understands.
//!
//! Bit numbers in this file follow the standard: the first bit of a frame is
//! bit 1. The extended squitter message field (ME) is bits 33-88; "ME bit k"
//! is frame bit 32 + k.

/// The 24-bit generator polynomial (x^24 term implicit).
pub const POLY: u32 = 0xFF_F409;

const fn make_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 16;
        let mut k = 0;
        while k < 8 {
            c <<= 1;
            if c & 0x100_0000 != 0 {
                c ^= 0x100_0000 | POLY;
            }
            k += 1;
        }
        t[i] = c & 0xFF_FFFF;
        i += 1;
    }
    t
}

static CRC_TABLE: [u32; 256] = make_table();

/// Parity of the data bytes: data * x^24 mod G.
pub fn crc24(data: &[u8]) -> u32 {
    let mut c = 0u32;
    for &b in data {
        c = ((c << 8) & 0xFF_FFFF) ^ CRC_TABLE[(((c >> 16) as u8) ^ b) as usize];
    }
    c
}

/// A received frame: 7 bytes (56 bits) or 14 bytes (112 bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawFrame {
    pub bytes: [u8; 14],
    /// Length in bytes: 7 or 14.
    pub len: u8,
}

/// Length in bits of a frame of downlink format `df`.
pub fn frame_bits(df: u8) -> usize {
    if df >= 16 {
        112
    } else {
        56
    }
}

impl RawFrame {
    pub fn new(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 7 && bytes.len() != 14 {
            return None;
        }
        let mut b = [0u8; 14];
        b[..bytes.len()].copy_from_slice(bytes);
        Some(Self { bytes: b, len: bytes.len() as u8 })
    }

    pub fn from_hex(s: &str) -> Option<Self> {
        let s = s.trim();
        if !s.len().is_multiple_of(2) || !s.is_ascii() {
            return None;
        }
        let v: Option<Vec<u8>> = (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect();
        Self::new(&v?)
    }

    pub fn data(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    pub fn bits(&self) -> usize {
        self.len as usize * 8
    }

    pub fn hex(&self) -> String {
        self.data().iter().map(|b| format!("{b:02X}")).collect()
    }

    /// Downlink format (first five bits).
    pub fn df(&self) -> u8 {
        self.bytes[0] >> 3
    }

    /// Field of `n` bits (n <= 56) starting at frame bit `first` (1-based).
    pub fn field(&self, first: usize, n: usize) -> u64 {
        let mut v = 0u64;
        for k in first - 1..first - 1 + n {
            v = (v << 1) | ((self.bytes[k / 8] >> (7 - k % 8)) & 1) as u64;
        }
        v
    }

    /// Parity remainder: CRC of all but the last 24 bits XOR the last 24 bits.
    /// Zero for an undamaged DF11 (interrogator 0), DF17 or DF18; the
    /// aircraft address for the formats with address/parity overlay.
    pub fn remainder(&self) -> u32 {
        let n = self.len as usize;
        let pi = ((self.bytes[n - 3] as u32) << 16) | ((self.bytes[n - 2] as u32) << 8) | self.bytes[n - 1] as u32;
        crc24(&self.bytes[..n - 3]) ^ pi
    }

    /// Announced address field AA (bits 9-32) of DF11/17/18.
    pub fn aa(&self) -> u32 {
        self.field(9, 24) as u32
    }

    /// Flips one bit (0-based index).
    pub fn flip(&mut self, bit: usize) {
        self.bytes[bit / 8] ^= 0x80 >> (bit % 8);
    }
}

/// Aircraft category from identification (TC 1-4 and the category field).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Category {
    /// Set: 'A' (TC 4), 'B' (TC 3), 'C' (TC 2), 'D' (TC 1).
    pub set: char,
    pub code: u8,
}

impl std::fmt::Display for Category {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.set, self.code)
    }
}

/// Decoded content of a frame. CPR coordinates are raw (17 bits); positions
/// are resolved by the decoder that keeps the aircraft table.
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    /// ES type codes 1-4.
    Identification { category: Category, callsign: String },
    /// ES type codes 9-18 (barometric altitude) and 20-22 (GNSS height in
    /// metres, `gnss_height_m`; `altitude_ft` is None). `ss`: surveillance
    /// status (ME 6-7: 1 permanent alert, 2 temporary alert, 3 ident).
    AirbornePosition { tc: u8, altitude_ft: Option<i32>, odd: bool, lat_cpr: u32, lon_cpr: u32, ss: u8, gnss_height_m: Option<i32> },
    /// ES type codes 5-8.
    SurfacePosition { tc: u8, speed_kt: Option<f32>, track_deg: Option<f32>, odd: bool, lat_cpr: u32, lon_cpr: u32 },
    /// ES type code 19, subtypes 1-2 (over ground). `gnss_diff_ft`: GNSS
    /// minus barometric altitude (ME 49-56).
    GroundVelocity { subtype: u8, speed_kt: Option<f32>, track_deg: Option<f32>, vertical_rate_fpm: Option<i32>, gnss_diff_ft: Option<i32> },
    /// ES type code 19, subtypes 3-4 (air referenced).
    AirVelocity { subtype: u8, airspeed_kt: Option<f32>, true_airspeed: bool, heading_deg: Option<f32>, vertical_rate_fpm: Option<i32>, gnss_diff_ft: Option<i32> },
    /// ES type code 28 subtype 1: emergency state (0-7) and the squawk.
    AircraftStatus { emergency: u8, squawk: u16 },
    /// ES type code 29 with ME 6-7 = 1.
    TargetState(TargetState),
    /// ES type code 31 subtypes 0-1. NACp and SIL only for versions 1-2.
    OperationalStatus { subtype: u8, version: u8, nacp: Option<u8>, sil: Option<u8> },
    /// An ES type code not decoded here.
    OtherSquitter { tc: u8, subtype: u8 },
    /// DF18 with a control field not decoded (TIS-B, ADS-R).
    OtherDf18 { cf: u8 },
    /// DF11 all-call reply.
    AllCall { capability: u8 },
    /// DF0/4/16/20 altitude (None when not reported or not in 25 ft units).
    Altitude { altitude_ft: Option<i32> },
    /// DF5/21 identity: the squawk as four octal digits (e.g. 0o7700).
    Identity { squawk: u16 },
}

/// Autopilot modes of the target state message (ME 48-54).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Modes {
    pub autopilot: bool,
    pub vnav: bool,
    pub alt_hold: bool,
    pub approach: bool,
    pub lnav: bool,
}

impl Modes {
    /// "autopilot,vnav,lnav" (the modes set, in a fixed order; empty when none).
    pub fn keys(&self) -> String {
        let all = [(self.autopilot, "autopilot"), (self.vnav, "vnav"), (self.alt_hold, "alt_hold"), (self.approach, "approach"), (self.lnav, "lnav")];
        all.iter().filter(|(on, _)| *on).map(|(_, k)| *k).collect::<Vec<_>>().join(",")
    }
}

/// Target state and status (ES type 29, ME 6-7 = 1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TargetState {
    /// Selected altitude (ft) and whether it comes from the flight computer
    /// (false: the autopilot panel).
    pub sel_alt_ft: Option<i32>,
    pub sel_alt_fms: bool,
    /// Pressure setting (hPa).
    pub baro_hpa: Option<f32>,
    pub sel_hdg_deg: Option<f32>,
    pub nacp: u8,
    pub sil: u8,
    /// None when the mode bits are not valid (ME 47 = 0).
    pub modes: Option<Modes>,
    /// Collision avoidance (TCAS) operational.
    pub tcas: bool,
}

/// Position accuracy of a NACp value, metres (None for 0 = unknown, and
/// for values out of the table).
pub fn nacp_metres(nacp: u8) -> Option<u32> {
    Some(match nacp {
        11 => 3,
        10 => 10,
        9 => 30,
        8 => 93,
        7 => 185,
        6 => 556,
        5 => 926,
        4 => 1852,
        3 => 3704,
        2 => 7408,
        1 => 18520,
        _ => return None,
    })
}

/// Emergency state of the aircraft status message, as a key.
pub fn emergency_key(e: u8) -> &'static str {
    match e {
        0 => "none",
        1 => "general_emergency",
        2 => "medical",
        3 => "minimum_fuel",
        4 => "no_communications",
        5 => "unlawful_interference",
        6 => "downed_aircraft",
        _ => "reserved",
    }
}

const CHARSET: &[u8; 64] = b"#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######";

/// The identification character of a 6-bit code ('#' = not a valid one).
pub fn ident_char(c: u32) -> char {
    CHARSET[(c & 63) as usize] as char
}

/// Altitude in a 12-bit ES altitude field (AC12). Only Q = 1 (25 ft) is decoded.
pub fn ac12_altitude(a: u32) -> Option<i32> {
    if a == 0 || a & 0x10 == 0 {
        return None;
    }
    let n = ((a >> 5) << 4) | (a & 0xF);
    Some(n as i32 * 25 - 1000)
}

/// Altitude in a 13-bit altitude code (AC13, DF0/4/16/20). Only M = 0, Q = 1.
pub fn ac13_altitude(a: u32) -> Option<i32> {
    if a == 0 || a & 0x40 != 0 || a & 0x10 == 0 {
        return None;
    }
    let n = ((a >> 7) << 5) | (((a >> 5) & 1) << 4) | (a & 0xF);
    Some(n as i32 * 25 - 1000)
}

/// Squawk from the 13-bit identity field (C1 A1 C2 A2 C4 A4 X B1 D1 B2 D2 B4 D4).
pub fn id13_squawk(id: u32) -> u16 {
    let b = |k: u32| ((id >> (12 - k)) & 1) as u16;
    let a = b(5) * 4 + b(3) * 2 + b(1);
    let bb = b(11) * 4 + b(9) * 2 + b(7);
    let c = b(4) * 4 + b(2) * 2 + b(0);
    let d = b(12) * 4 + b(10) * 2 + b(8);
    (a << 9) | (bb << 6) | (c << 3) | d
}

/// Ground speed from the surface movement field (knots); None = no information.
pub fn movement_kt(m: u32) -> Option<f32> {
    let m = m as f32;
    Some(match m as u32 {
        1 => 0.0,
        2..=8 => 0.125 + (m - 2.0) * 0.125,
        9..=12 => 1.0 + (m - 9.0) * 0.25,
        13..=38 => 2.0 + (m - 13.0) * 0.5,
        39..=93 => 15.0 + (m - 39.0),
        94..=108 => 70.0 + (m - 94.0) * 2.0,
        109..=123 => 100.0 + (m - 109.0) * 5.0,
        124 => 175.0,
        _ => return None,
    })
}

fn vertical_rate(f: &RawFrame) -> Option<i32> {
    // ME bits 37 (sign, 1 = down) and 38-46 (rate + 1, 64 ft/min units).
    let v = f.field(32 + 38, 9) as i32;
    if v == 0 {
        return None;
    }
    let r = (v - 1) * 64;
    Some(if f.field(32 + 37, 1) == 1 { -r } else { r })
}

/// Decodes the extended squitter message (DF17, DF18 with CF 0/1).
pub fn decode_me(f: &RawFrame) -> Content {
    let me = |k: usize, n: usize| f.field(32 + k, n) as u32;
    let tc = me(1, 5) as u8;
    match tc {
        1..=4 => {
            let set = [' ', 'D', 'C', 'B', 'A'][tc as usize];
            let callsign = (0..8).map(|i| CHARSET[me(9 + 6 * i, 6) as usize] as char).collect();
            Content::Identification { category: Category { set, code: me(6, 3) as u8 }, callsign }
        }
        5..=8 => {
            let speed_kt = movement_kt(me(6, 7));
            let track_deg = (me(13, 1) == 1).then(|| me(14, 7) as f32 * 360.0 / 128.0);
            Content::SurfacePosition { tc, speed_kt, track_deg, odd: me(22, 1) == 1, lat_cpr: me(23, 17), lon_cpr: me(40, 17) }
        }
        9..=18 | 20..=22 => {
            let altitude_ft = if tc <= 18 { ac12_altitude(me(9, 12)) } else { None };
            let gnss_height_m = (tc >= 20).then(|| me(9, 12) as i32);
            Content::AirbornePosition { tc, altitude_ft, odd: me(22, 1) == 1, lat_cpr: me(23, 17), lon_cpr: me(40, 17), ss: me(6, 2) as u8, gnss_height_m }
        }
        28 if me(6, 3) == 1 => Content::AircraftStatus { emergency: me(9, 3) as u8, squawk: id13_squawk(me(12, 13)) },
        29 if me(6, 2) == 1 => {
            let alt = me(10, 11);
            let baro = me(21, 9);
            let mode_ok = me(47, 1) == 1;
            Content::TargetState(TargetState {
                sel_alt_ft: (alt != 0).then(|| (alt as i32 - 1) * 32),
                sel_alt_fms: me(9, 1) == 1,
                baro_hpa: (baro != 0).then_some(800.0 + (baro as f32 - 1.0) * 0.8),
                sel_hdg_deg: (me(30, 1) == 1).then(|| me(31, 9) as f32 * 180.0 / 256.0),
                nacp: me(40, 4) as u8,
                sil: me(45, 2) as u8,
                modes: mode_ok.then(|| Modes { autopilot: me(48, 1) == 1, vnav: me(49, 1) == 1, alt_hold: me(50, 1) == 1, approach: me(52, 1) == 1, lnav: me(54, 1) == 1 }),
                tcas: me(53, 1) == 1,
            })
        }
        31 if me(6, 3) <= 1 => {
            let version = me(41, 3) as u8;
            let v12 = version == 1 || version == 2;
            Content::OperationalStatus { subtype: me(6, 3) as u8, version, nacp: v12.then(|| me(45, 4) as u8), sil: v12.then(|| me(51, 2) as u8) }
        }
        19 => {
            let st = me(6, 3) as u8;
            let vr = vertical_rate(f);
            let d = me(50, 7) as i32;
            let gnss_diff_ft = (d != 0 && d != 127).then(|| (d - 1) * 25 * if me(49, 1) == 1 { -1 } else { 1 });
            match st {
                1 | 2 => {
                    let k = if st == 2 { 4.0 } else { 1.0 };
                    let (vew, vns) = (me(15, 10), me(26, 10));
                    let (speed_kt, track_deg) = if vew == 0 || vns == 0 {
                        (None, None)
                    } else {
                        let vx = (vew as f32 - 1.0) * k * if me(14, 1) == 1 { -1.0 } else { 1.0 };
                        let vy = (vns as f32 - 1.0) * k * if me(25, 1) == 1 { -1.0 } else { 1.0 };
                        let mut trk = vx.atan2(vy).to_degrees();
                        if trk < 0.0 {
                            trk += 360.0;
                        }
                        (Some((vx * vx + vy * vy).sqrt()), Some(trk))
                    };
                    Content::GroundVelocity { subtype: st, speed_kt, track_deg, vertical_rate_fpm: vr, gnss_diff_ft }
                }
                3 | 4 => {
                    let k = if st == 4 { 4.0 } else { 1.0 };
                    let heading_deg = (me(14, 1) == 1).then(|| me(15, 10) as f32 * 360.0 / 1024.0);
                    let v = me(26, 10);
                    let airspeed_kt = (v != 0).then_some((v as f32 - 1.0) * k);
                    Content::AirVelocity { subtype: st, airspeed_kt, true_airspeed: me(25, 1) == 1, heading_deg, vertical_rate_fpm: vr, gnss_diff_ft }
                }
                _ => Content::OtherSquitter { tc, subtype: st },
            }
        }
        _ => Content::OtherSquitter { tc, subtype: me(6, 3) as u8 },
    }
}

/// Decodes the content of a frame already validated by its parity.
pub fn decode(f: &RawFrame) -> Content {
    match f.df() {
        17 => decode_me(f),
        18 => {
            let cf = f.field(6, 3) as u8;
            if cf <= 1 {
                decode_me(f)
            } else {
                Content::OtherDf18 { cf }
            }
        }
        11 => Content::AllCall { capability: f.field(6, 3) as u8 },
        0 | 4 | 16 | 20 => Content::Altitude { altitude_ft: ac13_altitude(f.field(20, 13) as u32) },
        5 | 21 => Content::Identity { squawk: id13_squawk(f.field(20, 13) as u32) },
        df => Content::OtherSquitter { tc: 0, subtype: df },
    }
}

/// A GNSS height in metres in feet, rounded to 25 ft.
pub fn gnss_m_to_ft(m: i32) -> i32 {
    ((m as f64 / 0.3048 / 25.0).round() * 25.0) as i32
}

fn gnss_diff_text(d: Option<i32>) -> String {
    d.map(|d| format!(", GNSS altitude {d:+} ft from the barometric one")).unwrap_or_default()
}

fn opt<T: std::fmt::Display>(v: Option<T>, unit: &str) -> String {
    v.map(|v| format!("{v}{unit}")).unwrap_or_else(|| "?".into())
}

impl Content {
    /// Short description in Italian (for the test mode and the window).
    pub fn describe(&self) -> String {
        match self {
            Content::Identification { category, callsign } => format!("identification: {} (category {category})", callsign.trim_end()),
            Content::AirbornePosition { tc, altitude_ft, odd, ss, gnss_height_m, .. } => format!(
                "airborne position ({}), {}{}",
                if *odd { "odd" } else { "even" },
                match gnss_height_m {
                    Some(m) if *tc >= 20 => format!("GNSS height {m} m ({} ft)", gnss_m_to_ft(*m)),
                    _ => format!("altitude {}", opt(*altitude_ft, " ft")),
                },
                match ss {
                    1 => ", permanent alert",
                    2 => ", temporary alert",
                    3 => ", ident",
                    _ => "",
                }
            ),
            Content::SurfacePosition { speed_kt, track_deg, odd, .. } => format!(
                "surface position ({}), speed {}, track {}",
                if *odd { "odd" } else { "even" },
                opt(speed_kt.map(|v| format!("{v:.1}")), " kt"),
                opt(track_deg.map(|v| format!("{v:.1}")), "°")
            ),
            Content::GroundVelocity { speed_kt, track_deg, vertical_rate_fpm, gnss_diff_ft, .. } => format!(
                "ground speed {}, track {}, vertical rate {}{}",
                opt(speed_kt.map(|v| format!("{v:.1}")), " kt"),
                opt(track_deg.map(|v| format!("{v:.2}")), "°"),
                opt(*vertical_rate_fpm, " ft/min"),
                gnss_diff_text(*gnss_diff_ft)
            ),
            Content::AirVelocity { airspeed_kt, true_airspeed, heading_deg, vertical_rate_fpm, gnss_diff_ft, .. } => format!(
                "airspeed {} {}, heading {}, vertical rate {}{}",
                if *true_airspeed { "TAS" } else { "IAS" },
                opt(airspeed_kt.map(|v| format!("{v:.0}")), " kt"),
                opt(heading_deg.map(|v| format!("{v:.2}")), "°"),
                opt(*vertical_rate_fpm, " ft/min"),
                gnss_diff_text(*gnss_diff_ft)
            ),
            Content::AircraftStatus { emergency, squawk } => format!("aircraft status: emergency {}, squawk {squawk:04o}", emergency_key(*emergency).replace('_', " ")),
            Content::TargetState(s) => {
                let mut p = Vec::new();
                if let Some(a) = s.sel_alt_ft {
                    p.push(format!("selected altitude {a} ft ({})", if s.sel_alt_fms { "flight computer" } else { "autopilot panel" }));
                }
                if let Some(b) = s.baro_hpa {
                    p.push(format!("pressure setting {b:.1} hPa"));
                }
                if let Some(h) = s.sel_hdg_deg {
                    p.push(format!("selected heading {h:.1}°"));
                }
                p.push(format!("NACp {}, SIL {}", s.nacp, s.sil));
                if let Some(m) = s.modes {
                    let k = m.keys();
                    p.push(format!("modes {}", if k.is_empty() { "none".into() } else { k }));
                }
                p.push(format!("TCAS {}", if s.tcas { "on" } else { "off" }));
                format!("target state: {}", p.join(", "))
            }
            Content::OperationalStatus { subtype, version, nacp, sil } => {
                let mut s = format!("operational status ({}): ADS-B version {version}", if *subtype == 0 { "airborne" } else { "surface" });
                if let (Some(n), Some(q)) = (nacp, sil) {
                    s.push_str(&format!(", NACp {n}, SIL {q}"));
                }
                s
            }
            Content::OtherSquitter { tc, subtype } => format!("type {tc}/{subtype} not decoded"),
            Content::OtherDf18 { cf } => format!("DF18 CF {cf} (TIS-B/ADS-R) not decoded"),
            Content::AllCall { capability } => format!("all-call reply (capability {capability})"),
            Content::Altitude { altitude_ft } => format!("altitude {}", opt(*altitude_ft, " ft")),
            Content::Identity { squawk } => format!("squawk {squawk:04o}"),
        }
    }
}
