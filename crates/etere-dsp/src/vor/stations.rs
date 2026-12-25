//! The beacons of the world and which one is heard: [`TEXT`] is made from
//! OurAirports' list (public domain, 22 December 2026) by `vor_tabella.py`,
//! kept with the base map's script. A frequency has up to 87 of them: a
//! name is said only when something tells them apart.

use super::bearing::turn;

/// By frequency: `=<kHz>`, then a line for each beacon, `ident|name|country|
/// latitude|longitude|magnetic variation` (0.0001, 0.0001 and 0.1 degree,
/// north, east and east positive).
const TEXT: &str = include_str!("stations.txt");

/// With the receiver's position: the nearest beacon, if within this, km.
const NEAR_KM: f64 = 400.0;
/// Two beacons' lines cross at most this far from each, km, ...
const CROSS_KM: f64 = 300.0;
/// ... and when only two lines say so, this far: farther away some other
/// two stations of the world do as well by chance.
const PAIR_KM: f64 = 150.0;
/// The next best set is at least so many times larger.
const CLEARER: f64 = 2.0;
/// Lines crossing at less than this do not say where, degrees.
const ANGLE_DEG: f64 = 8.0;
/// Beacons with a bearing used together, at most (the strongest).
const TOGETHER: usize = 10;
/// A copy: bearings within this, degrees, sub-carriers within this, Hz.
const COPY_DEG: f64 = 4.0;
const COPY_SUB_HZ: f64 = 0.5;
const EARTH_KM: f64 = 6_371.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Station {
    pub ident: &'static str,
    pub name: &'static str,
    pub country: &'static str,
    /// Degrees, north and east positive.
    pub lat: f64,
    pub lon: f64,
    /// Magnetic variation there, degrees, east positive.
    pub variation: f64,
}

impl Station {
    /// Angle on the map (from true north) of a magnetic bearing from it.
    pub fn true_bearing(&self, magnetic: f64) -> f64 {
        (magnetic + self.variation).rem_euclid(360.0)
    }

    /// Unique in the table's frequency: beacons with the same identifier
    /// are in different countries or places.
    pub fn key(&self) -> (&'static str, i32) {
        (self.ident, (self.lon * 100.0) as i32)
    }
}

/// The beacons on a frequency, kHz.
pub fn at(khz: u32) -> Vec<Station> {
    let mut lines = TEXT.lines().skip_while(|l| l.strip_prefix('=').and_then(|f| f.parse().ok()) != Some(khz));
    lines.next();
    lines.take_while(|l| !l.starts_with('=')).filter_map(parse).collect()
}

fn parse(l: &'static str) -> Option<Station> {
    let mut f = l.split('|');
    let (ident, name, country) = (f.next()?, f.next()?, f.next()?);
    let mut num = |unit: f64| f.next()?.parse::<i32>().ok().map(|v| f64::from(v) / unit);
    Some(Station { ident, name, country, lat: num(1e4)?, lon: num(1e4)?, variation: num(10.0)? })
}

/// A beacon as heard.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    pub khz: u32,
    pub ident: Option<String>,
    pub bearing: Option<f64>,
    pub sub_hz: Option<f64>,
    pub cn0: f64,
    /// Sampling rate of the receiver then, Hz.
    pub rate: f64,
    /// The user's choice ([`Station::key`]).
    pub chosen: Option<(&'static str, i32)>,
}

/// How a beacon got its name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum How {
    /// Its identifier was heard.
    Morse,
    /// The nearest to the receiver's position.
    Position,
    /// Its line and others' cross near them all.
    Together,
    /// The user said so.
    Chosen,
    /// Several could be: the user may choose.
    Choose,
    /// The receiver's copy of the beacon at this frequency, kHz.
    Copy(u32),
    /// Not in the table.
    #[default]
    Unknown,
}

impl How {
    pub fn word(self) -> &'static str {
        match self {
            How::Morse => "morse",
            How::Position => "position",
            How::Together => "together",
            How::Chosen => "chosen",
            How::Choose => "choose",
            How::Copy(_) => "copy",
            How::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Named {
    pub how: How,
    pub station: Option<Station>,
    /// Every beacon of the frequency.
    pub possible: Vec<Station>,
}

/// Who the beacons of the list are.
pub fn name(heard: &[Heard], receiver: Option<(f64, f64)>) -> Vec<Named> {
    name_from(heard, receiver, |i| at(heard[i].khz))
}

/// As [`name`], the beacons of the frequency of each given by `table`.
pub fn name_from(heard: &[Heard], receiver: Option<(f64, f64)>, table: impl Fn(usize) -> Vec<Station>) -> Vec<Named> {
    let mut out: Vec<Named> = (0..heard.len()).map(|i| Named { how: How::Unknown, station: None, possible: table(i) }).collect();
    for (i, h) in heard.iter().enumerate() {
        if let Some(k) = copy_of(h, heard) {
            out[i].how = How::Copy(k);
            continue;
        }
        let n = &mut out[i];
        if n.possible.is_empty() {
            continue;
        }
        n.how = How::Choose;
        let near = |s: &Station| receiver.map_or(f64::INFINITY, |r| distance(unit(r.0, r.1), unit(s.lat, s.lon)));
        let nearest = |v: &mut dyn Iterator<Item = &Station>| v.min_by(|a, b| near(a).total_cmp(&near(b))).copied();
        if let Some(id) = &h.ident {
            let same = n.possible.iter().filter(|s| s.ident == id).count();
            if same == 1 || (same > 1 && receiver.is_some()) {
                n.station = nearest(&mut n.possible.iter().filter(|s| s.ident == id));
                n.how = How::Morse;
                continue;
            }
            if same == 0 {
                // An identifier the table does not have: none of these,
                // unless the user knows better.
                n.how = How::Unknown;
            }
        }
        if let Some(s) = h.chosen.and_then(|c| n.possible.iter().find(|s| s.key() == c)) {
            (n.how, n.station) = (How::Chosen, Some(*s));
            continue;
        }
        if h.ident.is_some() {
            continue;
        }
        if let Some(s) = nearest(&mut n.possible.iter()).filter(|s| near(s) <= NEAR_KM) {
            (n.how, n.station) = (How::Position, Some(s));
        }
    }
    // A beacon named so helps to name the others.
    while together(heard, &mut out) {}
    out
}

/// The frequency of the beacon this one is a copy of: exactly a sampling
/// rate away, same bearing and sub-carrier, stronger.
fn copy_of(h: &Heard, all: &[Heard]) -> Option<u32> {
    let (b, sub) = (h.bearing?, h.sub_hz?);
    all.iter()
        .filter(|o| o.cn0 > h.cn0 && h.rate > 0.0 && (f64::from(o.khz.abs_diff(h.khz)) * 1e3 - h.rate).abs() < 1.0)
        .find(|o| o.bearing.is_some_and(|x| turn(x, b).abs() <= COPY_DEG) && o.sub_hz.is_some_and(|x| (x - sub).abs() <= COPY_SUB_HZ))
        .map(|o| o.khz)
}

type V3 = [f64; 3];

fn unit(lat: f64, lon: f64) -> V3 {
    let ((sa, ca), (so, co)) = (lat.to_radians().sin_cos(), lon.to_radians().sin_cos());
    [ca * co, ca * so, sa]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn distance(a: V3, b: V3) -> f64 {
    let c = cross(a, b);
    dot(c, c).sqrt().atan2(dot(a, b)) * EARTH_KM
}

/// A station's line: where it starts, which way, the plane it is in.
struct Line {
    row: usize,
    station: Station,
    from: V3,
    way: V3,
    plane: V3,
}

impl Line {
    fn new(row: usize, station: Station, magnetic: f64) -> Line {
        let from = unit(station.lat, station.lon);
        let ((sa, ca), (so, co)) = (station.lat.to_radians().sin_cos(), station.lon.to_radians().sin_cos());
        let (s, c) = station.true_bearing(magnetic).to_radians().sin_cos();
        let (n, e) = ([-sa * co, -sa * so, ca], [-so, co, 0.0]);
        let way = [0, 1, 2].map(|i| c * n[i] + s * e[i]);
        Line { row, station, from, way, plane: cross(from, way) }
    }

    /// How far along the line the point is, km (negative: behind).
    fn along(&self, p: V3) -> f64 {
        dot(p, self.way).atan2(dot(p, self.from)) * EARTH_KM
    }

    /// The point is on the line, but for `deg` degrees.
    fn meets(&self, p: V3, deg: f64) -> Option<f64> {
        let d = self.along(p);
        let off = dot(p, self.plane).asin().abs() * EARTH_KM;
        ((0.0..CROSS_KM).contains(&d) && off <= (d * deg.to_radians()).max(2.0)).then_some(d)
    }
}

/// Where two lines cross: the point and the distance from the farther start.
fn crossing(a: &Line, b: &Line) -> Option<(V3, f64)> {
    if dot(a.from, b.from) < (2.0 * CROSS_KM / EARTH_KM).cos() {
        return None;
    }
    let x = cross(a.plane, b.plane);
    let l = dot(x, x).sqrt();
    if l < ANGLE_DEG.to_radians().sin() {
        return None;
    }
    let s = if dot(x, a.from) < 0.0 { -l } else { l };
    let p = x.map(|v| v / s);
    let (da, db) = (a.along(p), b.along(p));
    ((0.0..CROSS_KM).contains(&da) && (0.0..CROSS_KM).contains(&db)).then_some((p, da.max(db)))
}

/// The beacons still without a name, from the lines of all: the stations
/// that are near each other and near the point where their lines cross. True:
/// some were named.
fn together(heard: &[Heard], out: &mut [Named]) -> bool {
    let mut rows: Vec<usize> = (0..heard.len()).filter(|&i| heard[i].bearing.is_some() && !matches!(out[i].how, How::Copy(_) | How::Unknown)).collect();
    if rows.len() < 2 || rows.iter().all(|&i| out[i].station.is_some()) {
        return false;
    }
    rows.sort_by(|&a, &b| heard[b].cn0.total_cmp(&heard[a].cn0));
    rows.truncate(TOGETHER);
    let lines: Vec<Vec<Line>> = rows
        .iter()
        .map(|&i| {
            let own = out[i].station;
            let of = own.as_slice().iter().chain(out[i].possible.iter().filter(|_| own.is_none()));
            of.map(|s| Line::new(i, *s, heard[i].bearing.expect("filtered"))).collect()
        })
        .collect();
    // Every crossing of two lines, with what the other rows have to say.
    struct Set {
        at: V3,
        size: f64,
        who: Vec<(usize, Station)>,
    }
    let mut sets: Vec<Set> = Vec::new();
    for i in 0..lines.len() {
        for j in i + 1..lines.len() {
            for a in &lines[i] {
                for b in &lines[j] {
                    let Some((p, size)) = crossing(a, b) else { continue };
                    let mut set = Set { at: p, size, who: vec![(a.row, a.station), (b.row, b.station)] };
                    for (k, l) in lines.iter().enumerate() {
                        if k == i || k == j {
                            continue;
                        }
                        let best = l.iter().filter_map(|c| c.meets(p, 5.0).map(|d| (d, c))).min_by(|x, y| x.0.total_cmp(&y.0));
                        if let Some((d, c)) = best {
                            set.size = set.size.max(d);
                            set.who.push((c.row, c.station));
                        }
                    }
                    sets.push(set);
                }
            }
        }
    }
    // More rows first, then the smaller.
    sets.sort_by(|a, b| b.who.len().cmp(&a.who.len()).then(a.size.total_cmp(&b.size)));
    let Some(best) = sets.iter().find(|s| s.who.iter().any(|w| out[w.0].station.is_none())) else { return false };
    // Another set as good, with other stations or in another place.
    let other = |s: &Set| distance(s.at, best.at) > best.size.max(PAIR_KM) || s.who.iter().any(|w| best.who.iter().any(|b| b.0 == w.0 && b.1 != w.1));
    let rival = sets.iter().filter(|s| s.who.len() == best.who.len() && other(s)).map(|s| s.size).fold(f64::INFINITY, f64::min);
    // A station already known in the set leaves little to chance.
    let known = best.who.iter().any(|w| out[w.0].station.is_some());
    if (best.who.len() == 2 && !known && best.size > PAIR_KM) || rival < CLEARER * best.size {
        return false;
    }
    for (i, s) in best.who.clone() {
        if out[i].station.is_none() {
            (out[i].how, out[i].station) = (How::Together, Some(s));
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table() {
        let count = TEXT.lines().filter(|l| !l.starts_with('=')).count();
        assert_eq!(count, 3_651);
        assert!(TEXT.lines().filter(|l| !l.starts_with('=')).all(|l| parse(l).is_some_and(|s| s.lat.abs() <= 90.0 && s.lon.abs() <= 180.0 && s.variation.abs() < 90.0)));
        assert!(at(113_700).len() > 20 && at(113_701).is_empty() && at(108_000).iter().all(|s| !s.ident.is_empty()));
        // An angle on the map: magnetic plus variation, round the circle.
        let s = Station { ident: "AAA", name: "", country: "", lat: 0.0, lon: 0.0, variation: 3.5 };
        assert!((s.true_bearing(358.0) - 1.5).abs() < 1e-9);
    }

    fn named(h: &[Heard], receiver: Option<(f64, f64)>, table: impl Fn(u32) -> Vec<Station>) -> Vec<Named> {
        name_from(h, receiver, |i| table(h[i].khz))
    }

    /// Invented beacons on a sea of their own.
    fn table(khz: u32) -> Vec<Station> {
        let s = |ident, lat, lon| Station { ident, name: "Invented", country: "XX", lat, lon, variation: -2.0 };
        match khz {
            113_000 => vec![s("AAA", 0.5, -30.0), s("ABA", 20.0, -40.0), s("ACA", -30.0, 10.0)],
            114_000 => vec![s("BBB", 0.0, -29.4), s("BCB", 20.3, -10.0), s("BDB", -44.0, 60.0)],
            115_000 => vec![s("CCC", -0.4, -30.3), s("CDC", 50.0, -20.0)],
            116_000 => vec![s("DDD", 20.2, -39.6), s("DED", 0.3, -29.5)],
            _ => Vec::new(),
        }
    }

    /// As heard at a place: the magnetic bearing of the station from there.
    fn heard(khz: u32, ident: &str, at: (f64, f64)) -> Heard {
        let s = *table(khz).iter().find(|s| s.ident == ident).unwrap();
        // On the plane: near enough for 100 km at the equator.
        let (x, y) = ((at.1 - s.lon) * s.lat.to_radians().cos(), at.0 - s.lat);
        Heard { khz, bearing: Some((x.atan2(y).to_degrees() - s.variation).rem_euclid(360.0)), sub_hz: Some(9_960.0), cn0: 30.0, rate: 2e6, ..Default::default() }
    }

    fn idents(v: &[Named]) -> Vec<(&'static str, &'static str)> {
        v.iter().map(|n| (n.how.word(), n.station.map_or("", |s| s.ident))).collect()
    }

    const HERE: (f64, f64) = (0.1, -30.0);

    #[test]
    fn morse_wins() {
        let mut h = [heard(113_000, "AAA", HERE), heard(114_000, "BBB", HERE)];
        h[0].ident = Some("ACA".into());
        let v = named(&h, Some(HERE), table);
        assert_eq!(idents(&v), [("morse", "ACA"), ("position", "BBB")]);
        // Over the user's choice too.
        h[0].chosen = Some(table(113_000)[0].key());
        assert_eq!(idents(&named(&h, None, table))[0], ("morse", "ACA"));
        h[0].chosen = None;
        // One the table does not have: no name of another beacon.
        h[0].ident = Some("QQQ".into());
        let v = named(&h, Some(HERE), table);
        assert_eq!(idents(&v)[0], ("unknown", ""));
    }

    #[test]
    fn nearest_to_the_position() {
        let h = [heard(113_000, "ABA", (20.5, -40.0)), heard(115_000, "CCC", HERE)];
        let v = named(&h, Some((20.5, -40.0)), table);
        assert_eq!(idents(&v), [("position", "ABA"), ("choose", "")]);
        // Not in the table at all.
        assert_eq!(idents(&named(&[Heard { khz: 117_000, ..Default::default() }], Some(HERE), table)), [("unknown", "")]);
    }

    #[test]
    fn lines_that_cross_near_their_stations() {
        let h = [heard(113_000, "AAA", HERE), heard(114_000, "BBB", HERE)];
        assert_eq!(idents(&named(&h, None, table)), [("together", "AAA"), ("together", "BBB")]);
        // A third one agrees; a fourth without a bearing says nothing.
        let mut h = [h[0].clone(), h[1].clone(), heard(115_000, "CCC", HERE), heard(116_000, "DED", HERE)];
        h[3].bearing = None;
        assert_eq!(idents(&named(&h, None, table)), [("together", "AAA"), ("together", "BBB"), ("together", "CCC"), ("choose", "")]);
        // One alone could be any of its frequency.
        let v = named(&h[..1], None, table);
        assert_eq!((idents(&v)[0], v[0].possible.len()), (("choose", ""), 3));
    }

    #[test]
    fn ambiguous_stays_ambiguous() {
        // With twins of both elsewhere, two pairs do as well.
        let mut h = [heard(113_000, "AAA", HERE), heard(116_000, "DED", HERE)];
        assert_eq!(idents(&named(&h, None, table)), [("together", "AAA"), ("together", "DED")]);
        let twin = |khz: u32| table(khz).into_iter().chain(table(khz).into_iter().filter(|s| s.lat < 1.0 && s.lat > 0.0).map(|s| Station { ident: "TWI", lon: s.lon + 60.0, ..s })).collect::<Vec<_>>();
        assert_eq!(idents(&named(&h, None, twin)), [("choose", ""), ("choose", "")]);
        // The user says which one: the other follows.
        h[0].chosen = Some(table(113_000)[0].key());
        assert_eq!(idents(&named(&h, None, twin)), [("chosen", "AAA"), ("together", "DED")]);
        // Far from both stations two lines are too little.
        let far = (2.0, -28.5);
        let h = [heard(113_000, "AAA", far), heard(114_000, "BBB", far)];
        assert_eq!(idents(&named(&h, None, table)), [("choose", ""), ("choose", "")]);
    }

    #[test]
    fn a_copy_of_the_receiver() {
        let a = heard(113_000, "AAA", HERE);
        let mut b = Heard { khz: 115_000, bearing: Some(a.bearing.unwrap() + 3.0), cn0: 15.0, ..a.clone() };
        let v = named(&[b.clone(), a.clone()], None, table);
        assert_eq!((v[0].how, v[1].how), (How::Copy(113_000), How::Choose));
        // Another bearing, another rate, or the stronger of the two: itself.
        b.bearing = Some(a.bearing.unwrap() + 6.0);
        assert_eq!(named(&[b.clone(), a.clone()], None, table)[0].how, How::Choose);
        b.bearing = a.bearing;
        b.rate = 8e6;
        assert_eq!(named(&[b.clone(), a.clone()], None, table)[0].how, How::Choose);
    }
}
