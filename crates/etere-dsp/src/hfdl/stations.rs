//! Ground stations of HFDL and their frequencies: system table 51, as
//! published by UDXF ("Digital Aero document", 19 November 2020). A station
//! names its frequencies by their place in its list, the highest first.

/// Version and date of the table below.
pub const TABLE_VERSION: u16 = 51;

pub struct Station {
    pub id: u8,
    /// As in the table, without the country.
    pub name: &'static str,
    pub country: &'static str,
    /// Degrees, north and east positive.
    pub lat: f64,
    pub lon: f64,
    /// Dial frequencies, kHz, rising.
    pub khz: &'static [u16],
}

const fn dms(d: i32, m: i32, s: i32) -> f64 {
    d as f64 + m as f64 / 60.0 + s as f64 / 3600.0
}

pub const STATIONS: [Station; 16] = [
    Station { id: 1, name: "San Francisco", country: "California", lat: dms(38, 23, 4), lon: -dms(121, 45, 33), khz: &[5508, 6559, 8927, 10081, 11327, 13276, 17919, 21934] },
    Station { id: 2, name: "Molokai", country: "Hawaii", lat: dms(21, 11, 3), lon: -dms(157, 11, 11), khz: &[5514, 6565, 8912, 8936, 10027, 11312, 11348, 13276, 13312, 13324, 17919, 21937] },
    Station { id: 3, name: "Reykjavik", country: "Iceland", lat: dms(63, 50, 49), lon: -dms(22, 27, 19), khz: &[3900, 5720, 6712, 8977, 11184, 15025, 17985] },
    Station { id: 4, name: "Riverhead", country: "New York", lat: dms(40, 52, 54), lon: -dms(72, 38, 14), khz: &[5652, 6661, 8912, 11387, 13276, 17919, 21931] },
    Station { id: 5, name: "Auckland", country: "New Zealand", lat: -dms(37, 0, 55), lon: dms(174, 48, 34), khz: &[5583, 6535, 8921, 10084, 13351, 17916] },
    Station { id: 6, name: "Hat Yai", country: "Thailand", lat: dms(6, 56, 15), lon: dms(100, 23, 18), khz: &[5655, 6535, 8825, 10066, 13270, 17928, 21949] },
    Station { id: 7, name: "Shannon", country: "Ireland", lat: dms(52, 44, 38), lon: -dms(8, 55, 35), khz: &[2998, 3455, 5547, 6532, 8843, 8942, 10081, 11384] },
    Station { id: 8, name: "Johannesburg", country: "South Africa", lat: -dms(26, 7, 45), lon: dms(28, 12, 21), khz: &[3016, 4681, 5529, 8834, 11321, 13321, 17922, 21949] },
    Station {
        id: 9,
        name: "Barrow",
        country: "Alaska",
        lat: dms(71, 15, 30),
        lon: -dms(156, 34, 37),
        khz: &[2944, 2992, 3007, 3497, 4654, 4687, 5529, 5538, 5544, 6646, 8927, 8936, 10027, 10093, 11354, 17919, 17934, 21928, 21937],
    },
    Station { id: 10, name: "Muan", country: "South Korea", lat: dms(35, 1, 56), lon: dms(126, 14, 19), khz: &[2941, 5502, 6619, 8939, 10060, 13342, 17958, 21931] },
    Station { id: 11, name: "Albrook", country: "Panama", lat: dms(9, 5, 4), lon: -dms(79, 22, 25), khz: &[5589, 6589, 8894, 10063, 13264, 17901] },
    Station { id: 13, name: "Santa Cruz", country: "Bolivia", lat: -dms(17, 40, 15), lon: -dms(63, 9, 24), khz: &[4660, 6628, 8957, 11318, 13315, 17916, 21997] },
    Station { id: 14, name: "Krasnoyarsk", country: "Russia", lat: dms(56, 9, 9), lon: dms(92, 35, 0), khz: &[5622, 6596, 8886, 10087, 13321, 17912, 21990] },
    Station { id: 15, name: "Al Muharraq", country: "Bahrain", lat: dms(26, 16, 25), lon: dms(50, 38, 23), khz: &[5544, 8885, 10075, 13354, 17967, 21982] },
    Station { id: 16, name: "Agana", country: "Guam", lat: dms(13, 29, 19), lon: dms(144, 49, 41), khz: &[5451, 6652, 8927, 11306, 13312, 17919, 21928] },
    Station { id: 17, name: "Canarias", country: "Spain", lat: dms(27, 57, 39), lon: -dms(15, 24, 18), khz: &[6529, 8948, 11348, 13303, 17928, 21955] },
];

pub fn station(id: u8) -> Option<&'static Station> {
    STATIONS.iter().find(|s| s.id == id)
}

/// "Al Muharraq", or "station 12" for one not in the table.
pub fn name(id: u8) -> String {
    station(id).map_or_else(|| format!("station {id}"), |s| s.name.to_string())
}

/// "Al Muharraq, Bahrain".
pub fn full_name(id: u8) -> String {
    station(id).map_or_else(|| format!("station {id}"), |s| format!("{}, {}", s.name, s.country))
}

/// The frequencies (kHz) of a station's bit field, the highest first; bits
/// beyond its list are left out.
pub fn frequencies(id: u8, bits: u32) -> Vec<u16> {
    station(id).map_or_else(Vec::new, |s| s.khz.iter().rev().enumerate().filter(|(i, _)| bits >> i & 1 == 1).map(|(_, &f)| f).collect())
}

/// Every channel of the table once, kHz, rising.
pub fn channels() -> Vec<u16> {
    let mut v: Vec<u16> = STATIONS.iter().flat_map(|s| s.khz.iter().copied()).collect();
    v.sort_unstable();
    v.dedup();
    v
}
