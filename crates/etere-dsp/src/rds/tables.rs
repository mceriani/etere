//! RDS tables (EN 50067): programme types, countries, calendar.

/// Programme type (annex F), `None` for 0 "no programme type".
pub fn pty_name(pty: u8) -> Option<&'static str> {
    const NAMES: [&str; 31] = [
        "News", "Current Affairs", "Information", "Sport", "Education", "Drama", "Culture", "Science", "Varied", "Pop Music", "Rock Music", //
        "Easy Listening", "Light Classical", "Classical Music", "Other Music", "Weather", "Finance", "Children's", "Social Affairs", "Religion", //
        "Phone In", "Travel", "Leisure", "Jazz", "Country Music", "National Music", "Oldies Music", "Folk Music", "Documentary", "Alarm Test", "Alarm",
    ];
    NAMES.get((pty as usize).wrapping_sub(1)).copied()
}

/// Country from the extended country code (group 1A) and the first digit of
/// the PI code, European Broadcasting Area (table D.1).
pub fn country(ecc: u8, pi: u16) -> Option<&'static str> {
    const T: [[&str; 15]; 5] = [
        ["Germany", "Algeria", "Andorra", "Israel", "Italy", "Belgium", "Russia", "Palestine", "Albania", "Austria", "Hungary", "Malta", "Germany", "", "Egypt"],
        ["Greece", "Cyprus", "San Marino", "Switzerland", "Jordan", "Finland", "Luxembourg", "Bulgaria", "Denmark", "Gibraltar", "Iraq", "United Kingdom", "Libya", "Romania", "France"],
        ["Morocco", "Czech Republic", "Poland", "Vatican City", "Slovakia", "Syria", "Tunisia", "", "Liechtenstein", "Iceland", "Monaco", "Lithuania", "Serbia", "Spain", "Norway"],
        ["", "Ireland", "Turkey", "North Macedonia", "", "", "", "Netherlands", "Latvia", "Lebanon", "", "Croatia", "", "Sweden", "Belarus"],
        ["Moldova", "Estonia", "", "", "", "Ukraine", "", "Portugal", "Slovenia", "", "", "", "", "", "Bosnia and Herzegovina"],
    ];
    let row = T.get((ecc as usize).checked_sub(0xE0)?)?;
    row.get((pi >> 12).wrapping_sub(1) as usize).copied().filter(|s| !s.is_empty())
}

/// Year, month and day of a day counted from 1970-01-01.
pub fn civil_date(day: i64) -> (i64, u8, u8) {
    let z = day + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m as u8, d as u8)
}

/// Modified Julian Day of 1970-01-01.
pub const MJD_1970: i64 = 40_587;

/// Clock of a station (group 4A): the last time received and how long ago,
/// in seconds of the received signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StationClock {
    /// UTC minutes from 1970.
    pub utc_min: i64,
    /// Local time minus UTC, half hours.
    pub offset_half_h: i8,
    pub age_s: f64,
}

impl StationClock {
    /// The station's local time now, seconds from 1970 as if it were UTC.
    pub fn local_s(&self) -> f64 {
        (self.utc_min * 60 + self.offset_half_h as i64 * 1800) as f64 + self.age_s
    }

    /// Local time of the station: year, month, day, hour, minute.
    pub fn local(&self) -> (i64, u8, u8, u8, u8) {
        let min = (self.local_s() / 60.0).floor() as i64;
        let (y, m, d) = civil_date(min.div_euclid(1440));
        (y, m, d, (min.rem_euclid(1440) / 60) as u8, min.rem_euclid(60) as u8)
    }

    /// The same as `YYYY-MM-DD HH:MM`.
    pub fn label(&self) -> String {
        let (y, m, d, h, mi) = self.local();
        format!("{y:04}-{m:02}-{d:02} {h:02}:{mi:02}")
    }

    /// Whole minutes the station is ahead of another clock (seconds from
    /// 1970 of its local time, taken now).
    pub fn minutes_ahead_of(&self, local_s: f64) -> i32 {
        ((self.local_s() - local_s) / 60.0).round() as i32
    }
}

/// Group 4A: UTC minutes from 1970 and local offset (half hours). `None` if
/// the station has no clock (all zero) or the values cannot be a time.
pub fn clock_time(b: u16, c: u16, d: u16) -> Option<(i64, i8)> {
    let mjd = (b as i64 & 3) << 15 | c as i64 >> 1;
    let hour = (c as i64 & 1) << 4 | d as i64 >> 12;
    let min = d as i64 >> 6 & 63;
    let off = (d & 31) as i8;
    // Nothing on air is older than the standard's own century.
    let first = MJD_1970 + 10_957; // 2000-01-01
    if !(first..100_000).contains(&mjd) || hour > 23 || min > 59 || off > 28 {
        return None;
    }
    Some(((mjd - MJD_1970) * 1440 + hour * 60 + min, if d >> 5 & 1 == 1 { -off } else { off }))
}
