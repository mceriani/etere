//! What a station says of itself, from groups given to the decoder as if
//! received (invented stations).

use super::tables::{clock_time, country, pty_name, MJD_1970};
use super::*;

const PI_IT: u16 = 0x5ABC;

/// A decoder receiving whole groups: 104 bits each.
struct Rx {
    d: RdsDecoder,
}

impl Rx {
    fn new() -> Rx {
        let mut r = Rx { d: RdsDecoder::new(250_000.0).unwrap() };
        r.d.pi = Some(PI_IT);
        r.d.pi_cand = Some(PI_IT);
        r
    }

    /// Blocks B, C, D; `lost`: one bit each (1 = C, 2 = D, 4 = B).
    fn group(&mut self, b: u16, c: u16, d: u16, lost: u8) {
        self.d.bits += 104;
        self.d.samples += (250_000.0 * 104.0 / 1187.5) as u64;
        self.d.group = [PI_IT, b, c, d];
        self.d.valid = [true, lost & 4 == 0, lost & 1 == 0, lost & 2 == 0];
        self.d.c_prime = false;
        self.d.group_done();
    }

    fn state(&self) -> RdsState {
        self.d.state()
    }
}

fn two(s: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([s[2 * i], s[2 * i + 1]])
}

#[test]
fn flags_country_and_type_name() {
    let mut r = Rx::new();
    let b = |ty: u16, low: u16| ty << 12 | 1 << 10 | 10 << 5 | low;
    // Once is not enough for anything.
    r.group(b(0, 1 << 4 | 1 << 2 | 3), 0xE0CD, 0x2020, 0);
    let s = r.state();
    assert_eq!((s.pty, s.traffic, s.announcement, s.stereo), (0, None, false, None));
    r.group(b(0, 1 << 4 | 1 << 2 | 3), 0xE0CD, 0x2020, 0);
    r.group(b(1, 0), 0x80E0, 0, 0);
    // Variant 1 of group 1A is not the country.
    r.group(b(1, 0), 0x90E1, 0, 0);
    r.group(b(1, 0), 0x90E1, 0, 0);
    assert_eq!(r.state().country, None);
    r.group(b(1, 0), 0x80E0, 0, 0);
    for _ in 0..2 {
        for k in 0..2 {
            r.group(b(10, k), two(b"TOP HITS", 2 * k as usize), two(b"TOP HITS", 2 * k as usize + 1), 0);
        }
    }
    let s = r.state();
    assert_eq!(pty_name(s.pty), Some("Pop Music"));
    assert_eq!((s.traffic, s.announcement, s.stereo, s.country, s.type_name.as_str()), (Some(true), true, Some(true), Some("Italy"), "TOP HITS"));
    // Another name of the type: the old one goes at once.
    r.group(b(10, 1 << 4), 0x4141, 0x4141, 0);
    assert_eq!(r.state().type_name, "");
    // Another station: everything goes.
    for _ in 0..2 {
        r.d.group = [0x5111, 0, 0, 0];
        r.d.valid = [true, false, false, false];
        r.d.group_done();
    }
    let s = r.state();
    assert_eq!((s.pty, s.traffic, s.stereo, s.country), (0, None, None, None));
}

#[test]
fn tables() {
    assert_eq!((pty_name(0), pty_name(1), pty_name(31), pty_name(32)), (None, Some("News"), Some("Alarm"), None));
    assert_eq!(country(0xE0, 0x5000), Some("Italy"));
    assert_eq!(country(0xE1, 0xF000), Some("France"));
    assert_eq!(country(0xE4, 0x9123), Some("Slovenia"));
    assert_eq!((country(0xE4, 0x3123), country(0xE0, 0x0123), country(0xA0, 0x5000), country(0xE5, 0x5000)), (None, None, None, None));
    // 2026-12-24 15:01 UTC, one hour ahead; the example of a western zone.
    let words = |mjd: i64, h: i64, m: i64, off: i64, west: i64| ((mjd >> 15) as u16, (mjd << 1 | h >> 4) as u16, ((h & 15) << 12 | m << 6 | west << 5 | off) as u16);
    let day = 61_398;
    let (b, c, d) = words(day, 15, 1, 2, 0);
    let t = clock_time(b, c, d).unwrap();
    assert_eq!(t, ((day - MJD_1970) * 1440 + 901, 2));
    let mut k = StationClock { utc_min: t.0, offset_half_h: t.1, age_s: 59.0 };
    assert_eq!(k.label(), "2026-12-24 16:01");
    k.age_s = 8.0 * 3600.0;
    assert_eq!(k.label(), "2026-12-25 00:01");
    let (b, c, d) = words(day, 1, 30, 7, 1);
    let t = clock_time(b, c, d).unwrap();
    assert_eq!(StationClock { utc_min: t.0, offset_half_h: t.1, age_s: 0.0 }.label(), "2026-12-23 22:00");
    // None: all zero, hour 24, minute 60, a day before 2000.
    assert_eq!(clock_time(0, 0, 0), None);
    for (mjd, h, m) in [(day, 24, 0), (day, 0, 60), (50_000, 1, 1)] {
        let (b, c, d) = words(mjd, h, m, 0, 0);
        assert_eq!(clock_time(b, c, d), None);
    }
}

use super::tables::StationClock;

#[test]
fn clock_goes_on_without_new_states() {
    let mut r = Rx::new();
    let send = |r: &mut Rx, min: u16| {
        let mjd = 61_398u32;
        r.group(4 << 12 | (mjd >> 15) as u16, (mjd << 1) as u16, 10 << 12 | min << 6 | 2, 0);
    };
    // One group with a lost block says nothing.
    r.group(4 << 12 | 1, (61_398u32 << 1) as u16, 10 << 12, 1);
    assert_eq!(r.d.clock(), None);
    send(&mut r, 30);
    let gen = r.d.generation();
    assert_eq!(r.d.clock().unwrap().label(), "2026-12-24 11:30");
    // A station that repeats it all through the minute: the clock goes on.
    for i in 1..=2000u32 {
        // 0.0876 s a group.
        let min = (i as f64 * 104.0 / 1187.5 / 60.0) as u16;
        if i % 20 == 0 {
            send(&mut r, 30 + min);
        } else {
            r.group(4 << 12, 0, 0, 7);
        }
    }
    let k = r.d.clock().unwrap();
    assert_eq!(k.label(), "2026-12-24 11:32");
    let base = (61_398 - MJD_1970) as f64 * 86_400.0 + 11.0 * 3600.0 + 32.0 * 60.0 + 55.0;
    assert_eq!((k.minutes_ahead_of(base), k.minutes_ahead_of(base + 420.0)), (0, -7));
    // The flags of the groups apart, the clock makes no new state.
    assert!(r.d.generation() - gen <= 2, "{}", r.d.generation() - gen);
}

/// A station with songs: text and tags as it sends them.
#[derive(Clone, Copy)]
struct Song {
    artist: &'static str,
    title: &'static str,
}

const SONGS: [Song; 3] = [
    Song { artist: "Example Artist", title: "Example Song" },
    Song { artist: "Example Quartet", title: "Another Song Here" },
    Song { artist: "Second Band", title: "Night" },
];

struct Station {
    /// When the text and the tags change, in groups, for each song.
    text_at: [u32; 3],
    tags_at: [u32; 3],
    /// The station changes the A/B flag, the item toggle.
    flag: bool,
    toggle: bool,
}

impl Station {
    fn group(&self, n: u32) -> (u16, u16, u16) {
        let on = |at: &[u32; 3]| at.iter().rposition(|&a| a <= n).unwrap_or(0);
        match n % 10 {
            0 | 2 | 4 | 6 | 8 => {
                let k = on(&self.text_at);
                let s = SONGS[k];
                let mut t = format!("Now: {} - {}\r", s.artist, s.title).into_bytes();
                // The same length for all: nothing of the text before stays.
                t.resize(48, b' ');
                let i = (n / 2) as usize % (t.len() / 4);
                (2 << 12 | u16::from(self.flag && k % 2 == 1) << 4 | i as u16, two(&t, 2 * i), two(&t, 2 * i + 1))
            }
            1 if n % 50 == 1 => (3 << 12 | 11 << 1, 0, rtplus::AID),
            3 | 7 => {
                let k = on(&self.tags_at);
                let s = SONGS[k];
                let (l1, s2, l2) = (s.artist.len() as u16 - 1, 8 + s.artist.len() as u16, s.title.len() as u16 - 1);
                (11 << 12 | u16::from(self.toggle && k % 2 == 1) << 4 | 1 << 3, 4 << 13 | 5 << 7 | l1 << 1, 1 << 11 | s2 << 5 | l2)
            }
            _ => (8 << 12, 0x1234, 0x5678),
        }
    }
}

/// Runs a station; returns the pairs shown in order. Never a wrong one.
fn play(st: &Station, seed: u32, loss: u32, groups: u32) -> Vec<(String, String)> {
    let mut r = Rx::new();
    let (mut x, mut seen) = (seed.wrapping_mul(2_654_435_761) | 1, Vec::new());
    let mut gen = 0;
    for n in 0..groups {
        let (b, c, d) = st.group(n + seed * 13);
        let mut lost = 0;
        for k in 0..3 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            lost |= u8::from(x % 100 < loss) << k;
        }
        r.group(b, c, d, lost);
        if r.d.generation() != gen {
            gen = r.d.generation();
            let a = r.state().on_air;
            let now = (a.title, a.artist);
            if seen.last() != Some(&now) {
                assert!(
                    now == Default::default() || SONGS.iter().any(|s| (s.title, s.artist) == (now.0.as_str(), now.1.as_str())),
                    "mixed: {now:?} at group {n}, seed {seed}, loss {loss}, text {:?} tags {:?} flag {} toggle {}",
                    st.text_at,
                    st.tags_at,
                    st.flag,
                    st.toggle
                );
                seen.push(now);
            }
        }
    }
    seen
}

/// Text and tags change in either order, with or without the flags, with
/// losses: every song is shown, never one mixed with another.
#[test]
fn titles_never_mix_two_songs() {
    // Groups last 0.0876 s: songs of 70 s.
    for (flag, toggle) in [(true, true), (false, true), (true, false), (false, false)] {
        for delay in [-80i32, -20, -3, 0, 3, 20, 80] {
            let at = |d: i32| [0u32, 800, 1600].map(|a| if a == 0 { 0 } else { (a as i32 + d) as u32 });
            let st = Station { text_at: at(0), tags_at: at(delay), flag, toggle };
            for (seed, loss) in (0..12).flat_map(|s| [(s, 0), (s, 15), (s, 35)]) {
                let seen = play(&st, seed, loss, 2600);
                let titles: Vec<&str> = seen.iter().map(|s| s.0.as_str()).filter(|t| !t.is_empty()).collect();
                let want: Vec<&str> = SONGS.iter().map(|s| s.title).collect();
                if loss <= 15 {
                    assert_eq!(titles, want, "seed {seed} loss {loss} delay {delay} flag {flag} toggle {toggle}");
                }
            }
        }
    }
}

#[test]
fn tags_outside_the_text_and_nothing_running() {
    let mut r = Rx::new();
    let text = b"Short text\r ";
    let tags = |run: u16, s1: u16, s2: u16| (12 << 12 | run << 3, 4 << 13 | s1 << 7 | 4 << 1, 1 << 11 | s2 << 5 | 3);
    r.group(3 << 12 | 12 << 1, 0, rtplus::AID, 0);
    let round = |r: &mut Rx, t: (u16, u16, u16)| {
        for _ in 0..4 {
            for i in 0..3 {
                r.group(2 << 12 | i as u16, two(text, 2 * i), two(text, 2 * i + 1), 0);
            }
            r.group(t.0, t.1, t.2, 0);
        }
    };
    round(&mut r, tags(1, 40, 60));
    assert_eq!(r.state().on_air, OnAir::default());
    // The artist outside, the title (4 characters from 6) inside.
    let mut r2 = Rx::new();
    r2.group(3 << 12 | 12 << 1, 0, rtplus::AID, 0);
    round(&mut r2, tags(1, 8, 6));
    let a = r2.state().on_air;
    assert_eq!((a.title.as_str(), a.artist.as_str()), ("text", ""));
    // Nothing running: it goes.
    round(&mut r2, tags(0, 8, 6));
    assert_eq!(r2.state().on_air, OnAir::default());
    // No tags for a minute: they go.
    let mut r3 = Rx::new();
    r3.group(3 << 12 | 12 << 1, 0, rtplus::AID, 0);
    round(&mut r3, tags(1, 8, 6));
    assert_eq!(r3.state().on_air.title, "text");
    for _ in 0..700 {
        r3.group(8 << 12, 0, 0, 0);
    }
    assert_eq!(r3.state().on_air, OnAir::default());
}

/// Any groups: no panic.
#[test]
fn any_groups() {
    let mut r = Rx::new();
    r.d.set_frequency(98.1e6);
    let mut x = 88_172_645_463_325_252u64;
    for i in 0..300_000u32 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let b = if i % 50 == 0 { 3 << 12 | 11 << 1 } else { x as u16 };
        let d = if i % 50 == 0 { rtplus::AID } else { (x >> 16) as u16 };
        r.group(b, (x >> 32) as u16, d, (x >> 48) as u8 & if i % 3 == 0 { 7 } else { 0 });
        if i % 100 == 0 {
            r.state();
        }
    }
}
