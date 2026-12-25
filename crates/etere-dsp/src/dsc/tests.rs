//! Tests on invented calls ([`super::synth`]).

use super::call::Call;
use super::rx::code;
use super::synth::{add, fade, noise, pairs, samples, station, Sent};
use super::*;
use crate::nx::synth::Rng;

const DIAL: f64 = 6_310_300.0;

/// Runs a receiver (input 12 kHz) over calls (start, channel Hz, carrier
/// error Hz, dB in 500 Hz, call); returns (time, channel, symbols).
fn run(dial_hz: f64, calls: &[(f64, f64, f64, f64, Sent)], with_noise: bool, spread: Option<f64>, seed: u64) -> (Vec<(f64, f64, Vec<u8>)>, DataStats) {
    let rate = 12_000.0;
    let end = calls.iter().map(|c| c.0 + c.4.seconds()).fold(0.0, f64::max) + 0.5;
    let mut x = vec![Complex32::new(0.0, 0.0); (end * rate) as usize];
    let mut rng = Rng(seed);
    for (t, f, off, db, c) in calls {
        add(&mut x, rate, *t, &c.bits(), f - dial_hz + off, 10f64.powf(db / 20.0), 20.0);
    }
    if let Some(s) = spread {
        fade(&mut x, rate, s, &mut rng);
    }
    if with_noise {
        noise(&mut x, rate, &mut rng);
    }
    let mut r = DscReceiver::new(rate, dial_hz, false);
    let mut ev = Vec::new();
    x.chunks(700).for_each(|c| r.process(c, &mut ev));
    r.finish(&mut ev);
    (got(&ev), r.stats())
}

fn got(ev: &[DataEvent]) -> Vec<(f64, f64, Vec<u8>)> {
    ev.iter().filter_map(|e| if let Message::Dsc(c) = &e.message { Some((e.time, c.freq_hz, c.symbols.clone())) } else { None }).collect()
}

fn line(symbols: &[u8]) -> String {
    Call::new(6_312_000.0, symbols, 0.0, 0.0).expect("a call").text()
}

#[test]
fn characters_of_the_table() {
    // Table A1-1: Y is 1.
    for (v, want) in [(0, "BBBBBBBYYY"), (1, "YBBBBBBYYB"), (42, "BYBYBYBYBB"), (103, "YYYBBYYBYB"), (117, "YBYBYYYBYB"), (125, "YBYYYYYBBY"), (127, "YYYYYYYBBB")] {
        let s: String = code(v).iter().map(|&b| if b { 'Y' } else { 'B' }).collect();
        assert_eq!(s, want, "{v}");
    }
}

#[test]
fn channels_around_the_dial() {
    let k = |dial: f64| channels(dial * 1e3, false).iter().map(|f| f / 1e3).collect::<Vec<_>>();
    assert_eq!(k(6310.3), [6312.0, 6312.5, 6313.0, 6313.5]);
    assert_eq!(k(6312.0), [6312.0, 6312.5, 6313.0, 6313.5]);
    assert_eq!(k(2185.8), [2187.5]);
    assert_eq!(k(12_575.3), [12_577.0, 12_577.5, 12_578.0, 12_578.5]);
    // The rule for Automatic: 0.3 kHz below to 3 kHz above.
    assert!(dial(6_309_000.0) && dial(6_313_800.0) && !dial(6_308_900.0) && !dial(6_313_900.0) && !dial(6_306_000.0));
    // Elsewhere one channel, 1.7 kHz above the dial (below in LSB).
    assert_eq!(k(7000.0), [7001.7]);
    assert_eq!(channels(7.0e6, true), [6_998_300.0]);
    assert!(PUBLISHED.is_sorted());
}

#[test]
fn stations() {
    let t = |s: &str| {
        let mut b = vec![120u8];
        b.extend(station(s));
        b.push(108);
        b.extend(station("235000111"));
        b.extend([118, 126, 126, 126, 126, 126, 126, 126, 117]);
        Call::new(0.0, &b, 0.0, 0.0).unwrap().to().to_string()
    };
    assert_eq!(t("247000444"), "ship 247000444 (Italy)");
    assert_eq!(t("004400222"), "coast station 004400222 (South Korea)");
    assert_eq!(t("023500000"), "group 023500000 (United Kingdom)");
    assert_eq!(t("111232001"), "search and rescue aircraft 111232001 (United Kingdom)");
    assert_eq!(t("972000001"), "man overboard device 972000001");
    assert_eq!(t("199000001"), "ship 199000001");
    assert_eq!(super::mid::country(775), Some("Venezuela"));
    assert_eq!((super::mid::country(217), super::mid::country(999)), (None, None));
}

#[test]
fn words_of_every_kind_of_call() {
    let s = samples();
    let want = [
        "DSC 6312 kHz: DISTRESS from ship 235000111 (United Kingdom): grounding, 43°30' N 9°15' W at 13:42 UTC, wants radiotelephony",
        "DSC 6312 kHz: DISTRESS acknowledgement from coast station 004400222 (South Korea) to all ships: ship 235000111 (United Kingdom): grounding, 43°30' N 9°15' W at 13:42 UTC, wants radiotelephony",
        "DSC 6312 kHz: urgency, call from coast station 004400222 (South Korea) to ships in the area from 45° N 9° W to 40° N 4° W: radiotelephony, on 6215 kHz",
        "DSC 6312 kHz: safety, test from ship 636000333 (Liberia) to ship 235000111 (United Kingdom)",
        "DSC 6312 kHz: safety, test acknowledgement from ship 235000111 (United Kingdom) to ship 636000333 (Liberia)",
        "DSC 6312 kHz: routine, request from ship 247000444 (Italy) to coast station 004400222 (South Korea): radiotelephony, coast station receives 8255 kHz, transmits 8779 kHz",
        "DSC 6312 kHz: safety, position acknowledgement from ship 247000444 (Italy) to coast station 004400222 (South Korea): 33°45' S 151°30' E at 06:15 UTC",
        "DSC 6312 kHz: routine, request from ship 247000444 (Italy) to coast station 004400222 (South Korea): radiotelex (ARQ), on 12685.5 kHz",
        "DSC 6312 kHz: routine, request from ship 247000444 (Italy) to coast station 004400222 (South Korea): radiotelephony, coast station receives 8255 kHz, transmits 8779 kHz, telephone number 0012345",
    ];
    assert_eq!(s.len(), want.len());
    for (s, w) in s.iter().zip(want) {
        assert_eq!(line(s), w);
        let c = Call::new(6_312_000.0, s, 0.0, 0.0).unwrap();
        assert!(c.known());
        // The alert found in the texts is the call's own.
        assert_eq!((alert_of(&c.text()), alert_of(&c.content())), (c.alert(), c.alert()));
    }
    // On the map: the ship in distress, whoever speaks of it.
    let note = |k: usize| Call::new(0.0, &s[k], 0.0, 0.0).unwrap().place().map(|p| (p.station.clone(), p.note.clone()));
    assert_eq!(note(0), Some(("ship 235000111".into(), "DISTRESS, grounding, 13:42 UTC".into())));
    assert_eq!((note(1), note(3)), (note(0), None));
    assert_eq!(note(6), Some(("ship 247000444".into(), "safety, position acknowledgement, 06:15 UTC".into())));
    assert_eq!(alert_of(&note(0).unwrap().1), Alert::Distress);
    assert_eq!(alert_of(&line(&s[0])), Alert::Distress);
    assert_eq!(alert_of(&line(&s[2])), Alert::Urgency);
    assert_eq!(alert_of(&line(&s[3])), Alert::None);
}

#[test]
fn words_of_the_answer_and_of_odd_fields() {
    let (a, b) = (station("004400222"), station("247000444"));
    let j = |parts: &[&[u8]]| line(&parts.concat());
    // In an answer the first frequency is the answering station's receiver.
    assert!(j(&[&[120], &b, &[100], &a, &[109, 126, 8, 25, 50, 8, 77, 90, 122]]).ends_with("radiotelephony, coast station receives 8255 kHz, transmits 8779 kHz"));
    assert!(j(&[&[120], &b, &[100], &b, &[109, 126, 8, 25, 50, 126, 126, 126, 117]]).ends_with("radiotelephony, called station receives 8255 kHz"));
    assert!(j(&[&[120], &b, &[100], &a, &[104, 102, 126, 126, 126, 126, 126, 126, 122]]).ends_with("(Italy): busy"));
    // Self-cancel; a ship not known; no position, no time.
    assert!(j(&[&[116, 112], &b, &[110], &b, &[103], &[99; 5], &[88, 88, 109, 127]]).starts_with("DSC 6312 kHz: DISTRESS cancelled from ship 247000444 (Italy) to all ships: grounding, position not known"));
    assert!(j(&[&[116, 112], &b, &[112], &[126; 5], &[111], &pairs("9999999998"), &[88, 88, 109, 127]]).contains("DISTRESS relay from ship 247000444 (Italy) to all ships: ship not identified: nature of distress 111, position field 99 99 99 99 98, a time not given"));
    // Values outside their tables are numbers.
    assert!(j(&[&[120], &b, &[101], &a, &[119, 118, 70, 25, 50, 8, 77, 90, 117]]).contains("category 101, request from coast station 004400222 (South Korea) to ship 247000444 (Italy): telecommand 119, second telecommand 118, other fields 70 25 50 8 77 90"));
    let c = Call::new(0.0, &[&[120][..], &b, &[100], &a, &[109, 126, 1, 2, 117]].concat(), 0.0, 0.0).unwrap();
    assert!(!c.known() && c.text().ends_with("other fields 1 2"));
    // Not a call: format, sender, end.
    assert!(Call::new(0.0, &[&[119][..], &b, &[100], &a, &[117]].concat(), 0.0, 0.0).is_none());
    assert!(Call::new(0.0, &[&[120][..], &b, &[100], &[1, 2, 100, 3, 4], &[109, 126, 117]].concat(), 0.0, 0.0).is_none());
    assert!(Call::new(0.0, &[120, 1, 117], 0.0, 0.0).is_none());
    // Any symbols at all: words, never a panic.
    let mut rng = Rng(5);
    for _ in 0..20_000 {
        let n = 1 + rng.next_u64() as usize % 36;
        let mut s: Vec<u8> = (0..n).map(|_| (rng.next_u64() >> 20) as u8 & 127).collect();
        s[0] = [102, 112, 114, 116, 120, 123][n % 6];
        s[n - 1] = [117, 122, 127][n % 3];
        if rng.uniform() < 0.8 {
            s.iter_mut().skip(1).take(12).for_each(|v| *v %= 100);
        }
        if let Some(c) = Call::new(6e6, &s, 0.0, 0.0) {
            c.text();
        }
    }
}

#[test]
fn several_channels_at_once() {
    let s = samples();
    let mut calls = Vec::new();
    for (k, f) in [6312.0, 6312.5, 6313.0, 6313.5].into_iter().enumerate() {
        // The outer channels weaker, the carriers off by up to 75 Hz.
        calls.push((0.3 + 0.37 * k as f64, f * 1e3, [-75.0, 75.0, 0.0, -40.0][k], [6.0, 25.0, 15.0, 8.0][k], Sent::new(&s[k])));
        let mut short = Sent::new(&s[k + 4]);
        short.dots = 20;
        calls.push((11.0 + 0.37 * k as f64, f * 1e3, 30.0, 10.0, short));
    }
    let (got, st) = run(DIAL, &calls, true, None, 1);
    assert_eq!((got.len(), st.valid), (calls.len(), calls.len() as u64));
    for (t, f, _, _, c) in &calls {
        let g = got.iter().find(|g| g.2 == c.symbols).expect("read");
        assert_eq!(g.1, *f);
        assert!((g.0 - (t + c.dots as f64 / 100.0)).abs() < 0.01, "{} {}", g.0, t);
    }
}

#[test]
fn a_spoiled_character_or_a_cut_call_gives_nothing() {
    let s = samples();
    let mut calls = Vec::new();
    for (k, at) in [(0, 5), (1, 9), (5, 14), (6, 20), (8, 1)] {
        let mut c = Sent::new(&s[k]);
        c.spoiled = Some(at);
        calls.push((0.3 + 11.0 * calls.len() as f64, 6312e3, 0.0, 20.0, c));
    }
    let (got, st) = run(DIAL, &calls, true, None, 2);
    assert_eq!((got.len(), st.valid, st.failed), (0, 0, 5));
}

/// What follows a distress call (an expansion sequence) is not a call, and
/// the next call is read.
#[test]
fn an_expansion_sequence_is_skipped() {
    let s = samples();
    let mut c = Sent::new(&s[0]);
    c.more = [100, 101, 23, 45, 67, 117, 104, 12, 112, 112].iter().flat_map(|&v| [v, v]).collect();
    let t = c.seconds();
    let (got, st) = run(DIAL, &[(0.3, 6312e3, 0.0, 20.0, c), (0.4 + t, 6312e3, 0.0, 20.0, Sent::new(&s[3]))], true, None, 3);
    assert_eq!(got.iter().map(|g| &g.2).collect::<Vec<_>>(), [&s[0], &s[3]]);
    assert_eq!(st.failed, 0);
}

/// Distress calls one after the other, without the alternating bits.
#[test]
fn calls_in_a_row() {
    let s = samples();
    let mut t = 0.3;
    let mut calls = Vec::new();
    for k in 0..5 {
        let mut c = Sent::new(&s[0]);
        c.dots = if k == 0 { 200 } else { 0 };
        let len = c.seconds();
        calls.push((t, 6312e3, 20.0, 6.0, c));
        t += len;
    }
    for seed in 0..4 {
        let (got, st) = run(DIAL, &calls, true, None, 30 + seed);
        assert_eq!((got.len(), st.failed), (5, 0));
        assert!(got.iter().all(|g| g.2 == s[0]));
    }
}

/// A very strong call is not read on the channel beside; a carrier beyond
/// the reach is not this channel's.
#[test]
fn only_on_its_own_channel() {
    let c = Sent::new(&samples()[3]);
    for off in [-80.0, 0.0, 80.0] {
        let (got, _) = run(DIAL, &[(0.3, 6312.5e3, off, 70.0, c.clone())], true, None, 4);
        assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), [6312.5e3], "{off}");
    }
    // 6311.5 and 6314 kHz are nobody's.
    for f in [6311.5e3, 6314.0e3, 6312.25e3] {
        assert!(run(DIAL, &[(0.3, f, 0.0, 40.0, c.clone())], true, None, 5).0.is_empty(), "{f}");
    }
}

/// Moving the dial inside the group does not lose the call being received.
#[test]
fn a_small_retune_keeps_the_call() {
    let rate = 12_000.0;
    let c = Sent::new(&samples()[5]);
    let mut r = DscReceiver::new(rate, DIAL, false);
    let mut ev = Vec::new();
    let mut x = vec![Complex32::new(0.0, 0.0); (rate * (c.seconds() + 1.0)) as usize];
    add(&mut x, rate, 0.2, &c.bits(), 0.0, 1.0, 0.0);
    // The same signal seen from two dials.
    let half = x.len() / 2;
    for (part, dial) in [(&x[..half], DIAL), (&x[half..], DIAL + 1000.0)] {
        r.retune(dial);
        let (mut phase, mut y) = (0.0, Vec::new());
        shift(part, &mut phase, -(6312e3 - dial) / rate, &mut y);
        y.chunks(500).for_each(|c| r.receive(c, &mut ev));
    }
    assert_eq!(got(&ev).len(), 1);
}

#[test]
fn weak_and_fading() {
    let s = samples();
    let many = |db: f64, spread: Option<f64>, seed: u64| {
        let calls: Vec<_> = (0..12).map(|k| (0.3 + 11.0 * k as f64, 6312e3, 5.0 * k as f64 - 30.0, db, Sent::new(&s[k % s.len()]))).collect();
        let (got, _) = run(DIAL, &calls, true, spread, seed);
        let right = got.iter().filter(|g| calls.iter().any(|c| c.4.symbols == g.2)).count();
        (right, got.len() - right)
    };
    let (a, b, c) = (many(0.0, None, 6), many(-2.0, None, 7), many(12.0, Some(0.5), 8));
    assert_eq!((a, b.1, c.1), ((12, 0), 0, 0));
    assert!(b.0 >= 9 && c.0 >= 10, "{b:?} {c:?}");
}

/// A carrier that moves after the phasing sequence: every 0 then looks like
/// 64 as a whole, and two such errors pass the check. Right or nothing.
#[test]
fn a_moving_carrier_gives_no_wrong_call() {
    let rate = 12_000.0;
    for (k, c) in samples().iter().enumerate() {
        for step in [-6.0, -4.0, -3.0, -2.0, 2.0, 3.0, 4.0, 6.0] {
            let sent = Sent::new(c);
            let mut x = vec![Complex32::new(0.0, 0.0); (rate * (sent.seconds() + 0.6)) as usize];
            add(&mut x, rate, 0.1, &sent.bits(), 1700.0, 4.0, 0.0);
            let mut phase = 0.0;
            let mut y = Vec::new();
            shift(&x[(3.6 * rate) as usize..], &mut phase, step / rate, &mut y);
            x.truncate((3.6 * rate) as usize);
            x.extend(y);
            noise(&mut x, rate, &mut Rng(20 + k as u64));
            let mut r = DscReceiver::new(rate, DIAL, false);
            let mut ev = Vec::new();
            r.process(&x, &mut ev);
            r.finish(&mut ev);
            assert_eq!(got(&ev).iter().map(|g| &g.2).collect::<Vec<_>>(), [c], "{step} Hz");
        }
    }
}

#[test]
fn noise_and_other_keying_give_no_call() {
    let rate = 12_000.0;
    let mut rng = Rng(9);
    let mut r = DscReceiver::new(rate, DIAL, false);
    let mut ev = Vec::new();
    for k in 0..60 {
        let mut x = vec![Complex32::new(0.0, 0.0); 120_000];
        if k % 2 == 1 {
            // Random bits, alternating bits, a carrier, at the right rate.
            let bits: Vec<bool> = (0..900).map(|n| if k % 6 == 1 { rng.uniform() < 0.5 } else { k % 6 == 3 || n % 2 == 0 }).collect();
            add(&mut x, rate, 0.5, &bits, 1700.0, 10.0, 0.0);
        }
        noise(&mut x, rate, &mut rng);
        r.receive(&x, &mut ev);
    }
    r.finish(&mut ev);
    assert_eq!((ev.len(), r.stats()), (0, DataStats::default()));
}

/// A steady carrier 250 Hz from the channel, 9 dB stronger than the call.
#[test]
fn carrier_beside_the_call() {
    let s = samples();
    let rate = 12_000.0;
    for (n, want) in s.iter().enumerate().take(4) {
        let c = Sent::new(want);
        let mut x = vec![Complex32::new(0.0, 0.0); ((c.seconds() + 1.0) * rate) as usize];
        add(&mut x, rate, 0.3, &c.bits(), 6312e3 - DIAL, 10f64.powf(6.0 / 20.0), 0.0);
        let amp = 10f64.powf(15.0 / 20.0);
        for (k, v) in x.iter_mut().enumerate() {
            let (b, a) = (2.0 * PI * ((6312e3 - DIAL + 250.0) * k as f64 / rate).fract()).sin_cos();
            *v += Complex32::new((amp * a) as f32, (amp * b) as f32);
        }
        noise(&mut x, rate, &mut Rng(900 + n as u64));
        let mut r = DscReceiver::new(rate, DIAL, false);
        let mut ev = Vec::new();
        r.process(&x, &mut ev);
        r.finish(&mut ev);
        assert!(got(&ev).iter().any(|g| g.1 == 6312e3 && g.2 == *want), "call {n}");
    }
}

/// The table of the documentation: calls read right and wrong per level
/// (`cargo test --release dsc_table -- --ignored --nocapture`).
#[test]
#[ignore]
fn dsc_table() {
    let s = samples();
    let mut levels: Vec<(Option<f64>, f64)> = [0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0].map(|db| (None, db)).into();
    levels.extend([12.0, 9.0, 6.0, 3.0].map(|db| (Some(0.5), db)));
    levels.extend([12.0, 6.0].map(|db| (Some(1.0), db)));
    let row = |(spread, db): (Option<f64>, f64)| {
        let (mut right, mut wrong, mut sent) = (0, 0, 0);
        for seed in 0..50 {
            let calls: Vec<_> = (0..12).map(|k| (0.3 + 11.0 * k as f64, 6312e3, 60.0 * (k as f64 / 6.0 - 1.0), db, Sent::new(&s[k % s.len()]))).collect();
            let (got, _) = run(DIAL, &calls, true, spread, 100 + seed);
            let ok = got.iter().filter(|g| calls.iter().any(|c| c.4.symbols == g.2 && (c.0 + 2.0 - g.0).abs() < 0.1)).count();
            (right, wrong, sent) = (right + ok, wrong + got.len() - ok, sent + calls.len());
        }
        format!("{} {db:+.0} dB in 500 Hz: {right} of {sent}, wrong {wrong}", spread.map_or("steady".into(), |s| format!("fading {s} Hz")))
    };
    // Six levels at a time.
    for six in levels.chunks(6) {
        std::thread::scope(|t| {
            let rows: Vec<_> = six.iter().map(|&l| t.spawn(move || row(l))).collect();
            rows.into_iter().for_each(|r| println!("{}", r.join().unwrap()));
        });
    }
}
