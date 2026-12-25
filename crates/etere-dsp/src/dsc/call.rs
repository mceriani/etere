//! What the characters of a call mean, and its line in words (ITU-R M.493-16
//! annex 1, tables A1-3 and A1-4). A value outside its table is shown as its
//! number.

use super::mid::country;

/// Format specifiers.
pub const AREA: u8 = 102;
pub const DISTRESS: u8 = 112;
pub const GROUP: u8 = 114;
pub const ALL_SHIPS: u8 = 116;
pub const STATION: u8 = 120;
pub const AUTOMATIC: u8 = 123;
/// End characters: an answer is wanted, this is an answer, neither.
pub const ASKS: u8 = 117;
pub const ANSWERS: u8 = 122;
pub const ENDS: u8 = 127;
/// "No information".
const NONE: u8 = 126;

pub fn is_format(v: u8) -> bool {
    matches!(v, AREA | DISTRESS | GROUP | ALL_SHIPS | STATION | AUTOMATIC)
}

pub fn is_end(v: u8) -> bool {
    matches!(v, ASKS | ANSWERS | ENDS)
}

/// How a line is to stand out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Alert {
    #[default]
    None,
    Urgency,
    Distress,
}

/// The alert of a line, a panel text ("... kHz: DISTRESS ...") or a note
/// ("DISTRESS, ...") written here.
pub fn alert_of(text: &str) -> Alert {
    match text.split_once(" kHz: ").map_or(text, |x| x.1) {
        t if t.starts_with("DISTRESS") => Alert::Distress,
        t if t.starts_with("urgency") => Alert::Urgency,
        _ => Alert::None,
    }
}

/// "6312 kHz", "12577.5 kHz", "12685.55 kHz".
pub fn khz_text(hz: f64) -> String {
    let s = format!("{:.2}", hz / 1e3);
    format!("{} kHz", s.trim_end_matches('0').trim_end_matches('.'))
}

/// A station's ten digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Station([u8; 5]);

impl Station {
    fn read(s: &[u8]) -> Option<Station> {
        let d: [u8; 5] = s.get(..5)?.try_into().ok()?;
        d.iter().all(|&v| v <= 99).then_some(Station(d))
    }

    /// Kind of station, and the country's place in the number.
    fn kind(self) -> (&'static str, Option<usize>) {
        let n = self.digits();
        match n.as_bytes() {
            [b'0', b'0', ..] => ("coast station", Some(2)),
            [b'0', ..] => ("group", Some(1)),
            [b'1', b'1', b'1', ..] => ("search and rescue aircraft", Some(3)),
            [b'9', b'7', b'0', ..] => ("search and rescue transmitter", None),
            [b'9', b'7', b'2', ..] => ("man overboard device", None),
            [b'9', b'7', b'4', ..] => ("emergency beacon", None),
            _ => ("ship", Some(0)),
        }
    }

    fn digits(self) -> String {
        self.0.iter().map(|v| format!("{v:02}")).collect()
    }

    /// The nine digits; the tenth, one equipment of several on board, only
    /// when it is not 0.
    pub fn number(self) -> String {
        let d = self.digits();
        if d.ends_with('0') {
            d[..9].to_string()
        } else {
            format!("{}-{}", &d[..9], &d[9..])
        }
    }

    pub fn country(self) -> Option<&'static str> {
        let at = self.kind().1?;
        country(self.digits().get(at..at + 3)?.parse().ok()?)
    }

    /// "ship 235000111".
    pub fn name(self) -> String {
        format!("{} {}", self.kind().0, self.number())
    }

    /// "ship 235000111 (United Kingdom)".
    pub fn text(self) -> String {
        match self.country() {
            Some(c) => format!("{} ({c})", self.name()),
            None => self.name(),
        }
    }
}

fn digits(s: &[u8]) -> Option<String> {
    s.iter().all(|&v| v <= 99).then(|| s.iter().map(|v| format!("{v:02}")).collect())
}

fn num(s: &str) -> i32 {
    s.parse().unwrap_or(0)
}

/// Characters as numbers, for what is not understood.
fn numbers(s: &[u8]) -> String {
    s.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")
}

/// Latitude and longitude in degrees, north and east positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Position {
    pub lat: f64,
    pub lon: f64,
}

/// A position field: quadrant, two and two digits, three and two.
fn position(s: &[u8]) -> Option<Position> {
    let d = digits(s.get(..5)?)?;
    let v = |a: usize, b: usize| num(&d[a..b]) as f64;
    let (la, lm, lo, om) = (v(1, 3), v(3, 5), v(5, 8), v(8, 10));
    let (lat, lon) = (la + lm / 60.0, lo + om / 60.0);
    let q = num(&d[..1]);
    if q > 3 || lm >= 60.0 || om >= 60.0 || lat > 90.0 || lon > 180.0 {
        return None;
    }
    Some(Position { lat: if q & 2 == 0 { lat } else { -lat }, lon: if q & 1 == 0 { lon } else { -lon } })
}

/// A station on the map.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    /// "ship 235000111".
    pub station: String,
    pub at: Position,
    /// "DISTRESS, grounding, 13:42 UTC".
    pub note: String,
}

/// "43°30' N 9°15' W".
pub fn position_text(p: Position) -> String {
    let one = |v: f64, a: char, b: char| {
        let m = (v.abs() * 60.0).round() as i32;
        format!("{}°{:02}' {}", m / 60, m % 60, if v < 0.0 { b } else { a })
    };
    format!("{} {}", one(p.lat, 'N', 'S'), one(p.lon, 'E', 'W'))
}

/// "13:42 UTC"; four 8s: not known.
fn time(s: &[u8]) -> String {
    match s {
        [h @ 0..=23, m @ 0..=59] => format!("{h:02}:{m:02} UTC"),
        [88, 88] => "a time not given".into(),
        _ => format!("time field {}", numbers(s)),
    }
}

/// An area: its north-west corner, then degrees to the south and to the
/// east.
fn area(s: &[u8]) -> String {
    let Some(d) = digits(s) else { return format!("area {}", numbers(s)) };
    let q = num(&d[..1]);
    let (lat, lon, south, east) = (num(&d[1..3]), num(&d[3..6]), num(&d[6..8]), num(&d[8..10]));
    if q > 3 || lat > 90 || lon > 180 {
        return format!("area {}", numbers(s));
    }
    let (lat, lon) = (if q & 2 == 0 { lat } else { -lat }, if q & 1 == 0 { lon } else { -lon });
    let lat2 = (lat - south).max(-90);
    let lon2 = (lon + east + 180).rem_euclid(360) - 180;
    let one = |a: i32, o: i32| format!("{}° {} {}° {}", a.abs(), if a < 0 { 'S' } else { 'N' }, o.abs(), if o < 0 { 'W' } else { 'E' });
    format!("ships in the area from {} to {}", one(lat, lon), one(lat2, lon2))
}

fn category(v: u8) -> Option<&'static str> {
    Some(match v {
        100 => "routine",
        106 => "automatic connection",
        108 => "safety",
        110 => "urgency",
        112 => "DISTRESS",
        _ => return None,
    })
}

fn nature(v: u8) -> String {
    let s = match v {
        100 => "fire or explosion",
        101 => "flooding",
        102 => "collision",
        103 => "grounding",
        104 => "listing, in danger of capsizing",
        105 => "sinking",
        106 => "disabled and adrift",
        107 => "undesignated distress",
        108 => "abandoning ship",
        109 => "piracy or armed robbery attack",
        110 => "man overboard",
        112 => "emergency beacon",
        _ => return format!("nature of distress {v}"),
    };
    s.into()
}

/// First telecommand: what kind of communication (or, for the ones that name
/// the call, what the call is: see [`Call::action`]).
fn telecommand(v: u8) -> Option<&'static str> {
    Some(match v {
        100 => "VHF radiotelephony",
        101 => "duplex VHF radiotelephony",
        106 => "data",
        109 => "radiotelephony",
        113 => "radiotelex (FEC)",
        115 => "radiotelex (ARQ)",
        _ => return None,
    })
}

/// Second telecommand after "unable to comply".
fn reason(v: u8) -> Option<&'static str> {
    Some(match v {
        100 => "no reason given",
        101 => "congestion at the switching centre",
        102 => "busy",
        103 => "queue",
        104 => "station barred",
        105 => "no operator available",
        106 => "operator temporarily unavailable",
        107 => "equipment disabled",
        108 => "unable to use the proposed channel",
        109 => "unable to use the proposed mode",
        _ => return None,
    })
}

/// Second telecommand after any other.
fn remark(v: u8) -> Option<&'static str> {
    Some(match v {
        110 => "ships and aircraft of States not parties to an armed conflict",
        111 => "medical transports",
        112 => "public call office",
        113 => "facsimile or data",
        120 => "last attempt",
        121 => "1 more attempt to come",
        122 => "2 more attempts to come",
        123 => "3 more attempts to come",
        124 => "4 more attempts to come",
        125 => "5 more attempts to come",
        _ => return None,
    })
}

/// A frequency or channel element: three characters, four when its first
/// digit is 4.
fn channel(s: &[u8]) -> Option<String> {
    let d = digits(s)?;
    match (d.as_bytes()[0], s.len()) {
        (b'0'..=b'2', 3) => Some(khz_text(num(&d) as f64 * 100.0)),
        (b'4', 4) => Some(khz_text(num(&d[1..]) as f64 * 10.0)),
        (b'3', 3) => Some(format!("channel {}", num(&d[1..]))),
        (b'9', 3) => {
            let n = num(&d[3..]);
            match d.as_bytes()[2] {
                b'0' => Some(format!("VHF channel {n}")),
                b'1' => Some(format!("VHF channel {n} (ship frequency)")),
                b'2' => Some(format!("VHF channel {n} (coast frequency)")),
                _ => None,
            }
        }
        _ => None,
    }
}

/// What is said of a ship in distress.
struct Trouble {
    /// "DISTRESS, grounding, 13:42 UTC".
    note: String,
    /// "grounding, 43°30' N 9°15' W at 13:42 UTC, wants radiotelephony".
    text: String,
    position: Option<Position>,
}

/// `what` and the parts that say something.
fn place_note(what: &str, more: &str, when: &[u8]) -> String {
    let mut s = what.to_string();
    if !more.is_empty() {
        s += &format!(", {more}");
    }
    if when.first().is_some_and(|&h| h <= 23) {
        s += &format!(", {}", time(when));
    }
    s
}

/// Nature, position, time, how to go on: nine characters.
fn trouble(s: &[u8]) -> Trouble {
    let (field, when, how) = (&s[1..6], &s[6..8], s[8]);
    let position = position(field);
    let mut text = nature(s[0]);
    let note = place_note("DISTRESS", &text, when);
    if field == [99; 5] {
        text += ", position not known";
    } else {
        text += &match position {
            Some(p) => format!(", {} at {}", position_text(p), time(when)),
            None => format!(", position field {}, {}", numbers(field), time(when)),
        };
    }
    match telecommand(how) {
        Some(t) => text += &format!(", wants {t}"),
        None if how == NONE => {}
        None => text += &format!(", telecommand {how}"),
    }
    Trouble { note, text, position }
}

/// A call with a good error check.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    /// The channel, Hz.
    pub freq_hz: f64,
    /// From the format specifier (once) to the end character.
    pub symbols: Vec<u8>,
    pub from: Station,
    /// Carrier error, Hz, and strength over the noise in 500 Hz, dB.
    pub off_hz: f64,
    pub snr_db: f32,
    alert: Alert,
    /// "routine, request", "DISTRESS relay".
    what: String,
    /// "ship ... (...)", "all ships", or empty.
    to: String,
    /// The rest in words, or empty.
    rest: String,
    place: Option<Place>,
}

impl Call {
    /// None when the symbols cannot be a call: the format, or a sender that
    /// is not a number.
    pub fn new(freq_hz: f64, symbols: &[u8], off_hz: f64, snr_db: f32) -> Option<Call> {
        let (&format, body) = symbols.split_first()?;
        let (&end, body) = body.split_last()?;
        if !is_format(format) || !is_end(end) {
            return None;
        }
        let mut c = Call { freq_hz, symbols: symbols.to_vec(), from: Station([0; 5]), off_hz, snr_db, alert: Alert::None, what: String::new(), to: String::new(), rest: String::new(), place: None };
        if format == DISTRESS {
            c.from = Station::read(body)?;
            c.alert = Alert::Distress;
            c.what = "DISTRESS".into();
            c.rest = match &body[5..] {
                s if s.len() == 9 => {
                    let t = trouble(s);
                    c.place = t.position.map(|at| Place { station: c.from.name(), at, note: t.note });
                    t.text
                }
                s => other(s),
            };
            return Some(c);
        }
        let (address, body) = if format == ALL_SHIPS { (None, body) } else { (Some(body.get(..5)?), &body[5..]) };
        let address = address.map(|s| (s, Station::read(s)));
        c.to = match address {
            None => "all ships".into(),
            Some((s, _)) if format == AREA => area(s),
            Some((_, Some(n))) => n.text(),
            Some((s, None)) => format!("address {}", numbers(s)),
        };
        let (&cat, body) = body.split_first()?;
        c.from = Station::read(body)?;
        let body = &body[5..];
        c.alert = match cat {
            112 => Alert::Distress,
            110 => Alert::Urgency,
            _ => Alert::None,
        };
        let cat_text = category(cat).map_or_else(|| format!("category {cat}"), str::to_string);
        // About a ship in distress: which, and what it said.
        if let (112, [tele @ (110 | 112), rest @ ..]) = (cat, body) {
            if rest.len() == 14 {
                let ship = Station::read(rest);
                let t = trouble(&rest[5..]);
                let who = match (ship, &rest[..5]) {
                    (Some(s), _) => s.text(),
                    (None, [NONE, NONE, NONE, NONE, NONE]) => "ship not identified".into(),
                    (None, s) => format!("ship {}", numbers(s)),
                };
                let own = *tele == 110 && ship == Some(c.from);
                c.what = match (tele, end) {
                    (110, _) if own => "DISTRESS cancelled".into(),
                    (110, _) => "DISTRESS acknowledgement".into(),
                    (_, ANSWERS) => "DISTRESS relay acknowledgement".into(),
                    _ => "DISTRESS relay".into(),
                };
                c.rest = if own { t.text } else { format!("{who}: {}", t.text) };
                c.place = t.position.map(|at| Place { station: ship.map_or_else(|| "ship not identified".into(), Station::name), at, note: t.note });
                return Some(c);
            }
        }
        let called = address.and_then(|a| a.1);
        c.plain(format, end, &cat_text, called, body);
        Some(c)
    }

    /// Every other call: two telecommands, frequencies or a position, then a
    /// time or a telephone number.
    fn plain(&mut self, format: u8, end: u8, cat: &str, called: Option<Station>, body: &[u8]) {
        let [t1, t2, rest @ ..] = body else {
            self.what = format!("{cat}, {}", Self::action(NONE, end));
            self.rest = other(body);
            return;
        };
        self.what = format!("{cat}, {}", Self::action(*t1, end));
        let mut words: Vec<String> = Vec::new();
        match (telecommand(*t1), t1) {
            (Some(t), _) => words.push(t.into()),
            (None, 103 | 104 | 105 | 118 | 121 | &NONE) => {}
            (None, v) => words.push(format!("telecommand {v}")),
        }
        match (if *t1 == 104 { reason(*t2) } else { remark(*t2) }, t2) {
            (Some(t), _) => words.push(t.into()),
            (None, &NONE) => {}
            (None, v) => words.push(format!("second telecommand {v}")),
        }
        // The telephone number of the automatic service, at the end.
        let (rest, phone) = if format == AUTOMATIC { split_phone(rest) } else { (rest, None) };
        words.extend(self.middle(*t1, end, called, rest));
        words.extend(phone.map(|p| format!("telephone number {p}")));
        self.rest = words.join(", ");
    }

    fn action(t1: u8, end: u8) -> &'static str {
        match (t1, end) {
            (118, ANSWERS) => "test acknowledgement",
            (118, _) => "test",
            (121, ANSWERS) => "position acknowledgement",
            (121, _) => "position request",
            (103, ANSWERS) => "polling acknowledgement",
            (103, _) => "polling",
            (104, _) => "unable to comply",
            (105, ANSWERS) => "end of call acknowledgement",
            (105, _) => "end of call",
            (_, ASKS) => "request",
            (_, ANSWERS) => "acknowledgement",
            _ => "call",
        }
    }

    /// The characters between the telecommands and the end.
    fn middle(&mut self, t1: u8, end: u8, called: Option<Station>, s: &[u8]) -> Vec<String> {
        if s.iter().all(|&v| v == NONE) {
            return Vec::new();
        }
        // The answer to a position request: position, 126, time.
        if let (121, ANSWERS, [pos @ .., NONE, h, m]) = (t1, end, s) {
            if let (5, Some(p)) = (pos.len(), position(pos)) {
                self.place = Some(Place { station: self.from.name(), at: p, note: place_note(&self.what, "", &[*h, *m]) });
                return vec![format!("{} at {}", position_text(p), time(&[*h, *m]))];
            }
        }
        if let [55, pos @ ..] = s {
            if let (5, Some(p)) = (pos.len(), position(pos)) {
                self.place = Some(Place { station: self.from.name(), at: p, note: self.what.clone() });
                return vec![format!("position {}", position_text(p))];
            }
        }
        // The first element is what the called station (in an answer: the
        // answering one) receives on, the second what it transmits on.
        // A length of 6 or 8: two elements; 3 or 4 (automatic VHF): one.
        let n = match s.len() {
            3 | 4 => s.len(),
            6 | 8 => s.len() / 2,
            _ => return vec![other(s)],
        };
        let one = |e: &[u8]| if e.iter().all(|&v| v == NONE) { Some(None) } else { channel(e).map(Some) };
        // Elements of three characters in a field of four end with 126.
        let (Some(rx), Some(tx)) = (one(&s[..n]), if s.len() == n { Some(None) } else { one(&s[n..]) }) else { return vec![other(s)] };
        let whose = if end == ANSWERS { Some(self.from) } else { called };
        let other_one = if end == ANSWERS { called } else { Some(self.from) };
        let (who, many) = match whose.map(|w| w.kind().0) {
            None | Some("group") => ("ships", true),
            k if k == other_one.map(|o| o.kind().0) => (if end == ANSWERS { "answering station" } else { "called station" }, false),
            Some(k) => (k, false),
        };
        let v = |a: &str| if many { a.to_string() } else { format!("{a}s") };
        vec![match (rx, tx) {
            (Some(a), Some(b)) if a == b => format!("on {a}"),
            (Some(a), Some(b)) => format!("{who} {} {a}, {} {b}", v("receive"), v("transmit")),
            (Some(a), None) => format!("{who} {} {a}", v("receive")),
            (None, Some(b)) => format!("{who} {} {b}", v("transmit")),
            (None, None) => return Vec::new(),
        }]
    }

    /// The layout is one of the known ones: nothing is left as "other
    /// fields".
    pub fn known(&self) -> bool {
        !self.rest.contains(OTHER)
    }

    pub fn alert(&self) -> Alert {
        self.alert
    }

    /// The ship this call puts on the map.
    pub fn place(&self) -> Option<&Place> {
        self.place.as_ref()
    }

    pub fn to(&self) -> &str {
        &self.to
    }

    /// The text beside sender and addressee, "6312 kHz: safety, test".
    pub fn content(&self) -> String {
        let sep = if self.rest.is_empty() { "" } else { ": " };
        format!("{}: {}{sep}{}", khz_text(self.freq_hz), self.what, self.rest)
    }

    /// The whole line.
    pub fn text(&self) -> String {
        let mut s = format!("DSC {}: {} from {}", khz_text(self.freq_hz), self.what, self.from.text());
        if !self.to.is_empty() {
            s += &format!(" to {}", self.to);
        }
        if !self.rest.is_empty() {
            s += &format!(": {}", self.rest);
        }
        s
    }
}

const OTHER: &str = "other fields ";

fn other(s: &[u8]) -> String {
    if s.is_empty() {
        String::new()
    } else {
        format!("{OTHER}{}", numbers(s))
    }
}

/// The telephone number at the end: 105 (odd) or 106 (even), then its
/// digits in pairs, a 0 before an odd count.
fn split_phone(s: &[u8]) -> (&[u8], Option<String>) {
    let Some(k) = s.iter().rposition(|&v| v == 105 || v == 106) else { return (s, None) };
    match digits(&s[k + 1..]) {
        Some(d) if !d.is_empty() && (s[k] == 106 || d.starts_with('0')) => (&s[..k], Some(d[(s[k] == 105) as usize..].to_string())),
        _ => (s, None),
    }
}
