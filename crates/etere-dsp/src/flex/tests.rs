use super::rx::{Mode, MODES};
use super::synth::*;
use super::*;
use crate::pocsag::{tests as pocsag, PocsagDecoder};

const PLAIN: Air = Air { fs: CHANNEL_RATE, offset_hz: 0.0, inverted: false, ppm: 0.0, snr_db: None, seed: 1 };
const FAST: Mode = Mode { rate: 3200, levels: 4 };

fn run_with(d: &mut dyn DataDecoder, x: &[Complex32]) -> Vec<DataEvent> {
    let mut ev = Vec::new();
    for c in x.chunks(2999) {
        d.process(c, &mut ev);
    }
    d.finish(&mut ev);
    ev
}

fn run(x: &[Complex32]) -> Vec<DataEvent> {
    run_with(&mut FlexDecoder::new(CHANNEL_RATE), x)
}

fn failures(ev: &[DataEvent]) -> Vec<&str> {
    ev.iter().filter(|e| !e.is_valid()).map(|e| e.text.as_str()).collect()
}

/// A message of every kind on short and long addresses, in one phase.
fn mixed() -> Vec<(u64, Item)> {
    vec![
        (1_234_567, whole("HELLO FROM ETERE")),
        (200_000_001, whole("LONG ADDRESS")),
        (4_321, numeric("0123456789", 3)),
        (1_200_000_005, numeric("555-0199 [2]", 7)),
        (3_300_000_007, short("12345678")),
        (77, short("911")),
        (78, held(2, 1 | 5 << 2, 0)),
        (200_000_002, held(2, 2 | (3 | 61 << 3) << 2, 0)),
        (79, held(1, (40 | 3 << 7) << 3, 0)),
        (80, binary(&[1, 2, 10, 11, 0, 7])),
        (81, secure(9)),
    ]
}

fn check_mixed(p: &[(u64, Body, bool)]) {
    let want = [
        (1_234_567, Body::Text("HELLO FROM ETERE".into())),
        (200_000_001, Body::Text("LONG ADDRESS".into())),
        (4_321, Body::Numeric("0123456789".into())),
        (1_200_000_005, Body::Numeric("555-0199 [2]".into())),
        (3_300_000_007, Body::Numeric("12345678".into())),
        (77, Body::Numeric("911".into())),
        (78, Body::Tone { source: 5, number: None }),
        (200_000_002, Body::Tone { source: 3, number: Some(61) }),
        (79, Body::Instruction { kind: 0, value: 40 | 3 << 7 }),
        (80, Body::Binary { bits: 24, hex: "12AB07".into() }),
        (81, Body::Secure { words: 3 }),
    ];
    assert_eq!(p.len(), want.len(), "{p:#?}");
    for (p, w) in p.iter().zip(want) {
        assert_eq!((p.0, &p.1, p.2), (w.0, &w.1, false));
    }
}

fn texts(mode: Mode, k: u64) -> Vec<Vec<u32>> {
    mode.phases().iter().map(|&p| phase(&[], &[(1000 + 10 * k + p as u64, whole(&format!("FRAME {k} PHASE {p} ABCDEFGHIJKLMNOPQRSTUVWXYZ")))])).collect()
}

#[test]
fn every_speed_and_kind() {
    for (_, mode) in MODES {
        let mut p = texts(mode, 0);
        p[0] = phase(&[], &mixed());
        let ev = run(&modulate(&PLAIN, &[(0.2, frame(mode, 7, 40, false, &p))]));
        let got = pages(&ev);
        assert_eq!(got.len(), 11 + mode.phases().len() - 1, "{mode:?} {ev:#?}");
        check_mixed(&got[..11]);
        for (g, &p) in got[11..].iter().zip(&mode.phases()[1..]) {
            assert_eq!((g.0, &g.1), (1000 + p as u64, &Body::Text(format!("FRAME 0 PHASE {p} ABCDEFGHIJKLMNOPQRSTUVWXYZ"))));
        }
        assert!(failures(&ev).is_empty(), "{ev:#?}");
        assert!((ev[0].time - 0.2).abs() < 0.0005, "{}", ev[0].time);
    }
}

#[test]
fn offset_clock_and_spectrum_reversed() {
    for (inverted, offset_hz, ppm) in [(false, 3000.0, 40.0), (true, -3000.0, -40.0)] {
        for (_, mode) in MODES {
            let fr: Vec<_> = (0..2).map(|k| (0.2 + 1.875 * k as f64, frame(mode, 0, k, false, &texts(mode, k as u64)))).collect();
            let ev = run(&modulate(&Air { offset_hz, inverted, ppm, ..PLAIN }, &fr));
            assert_eq!(pages(&ev).len(), 2 * mode.phases().len(), "{mode:?} {offset_hz} {ev:#?}");
        }
    }
}

#[test]
fn noise_never_gives_a_wrong_page() {
    for (snr, least) in [(12.0, 24), (7.0, 12), (4.0, 0)] {
        let mut good = 0;
        for seed in 0..6 {
            let x = modulate(&Air { snr_db: Some(snr), seed: 77 + seed, ..PLAIN }, &[(0.2, frame(FAST, 0, 9, false, &texts(FAST, seed)))]);
            for (n, body, incomplete) in pages(&run(&x)) {
                let p = n - 1000 - 10 * seed;
                assert_eq!((body, incomplete), (Body::Text(format!("FRAME {seed} PHASE {p} ABCDEFGHIJKLMNOPQRSTUVWXYZ")), false));
                good += 1;
            }
        }
        assert!(good >= least, "{snr} dB: {good}");
    }
}

#[test]
fn text_in_fragments_across_frames() {
    let s = "ONE PIECE, ANOTHER PIECE, THE LAST PIECE";
    let g = signature(s);
    let f = [text(&s[..11], 3, true, 17, g), text(&s[11..26], 0, true, 17, g), text(&s[26..], 1, false, 17, g)];
    let send = |v: &[usize]| {
        let one = |k: usize| {
            let mut p = vec![vec![]; 4];
            p[0] = phase(&[], &[(4321, f[k].clone())]);
            frame(FAST, 1, k as u32, false, &p)
        };
        let fr: Vec<_> = v.iter().enumerate().map(|(i, &k)| (0.2 + 1.875 * i as f64, one(k))).collect();
        run(&modulate(&PLAIN, &fr))
    };
    let ev = send(&[0, 1, 2]);
    assert_eq!(pages(&ev), [(4321, Body::Text(s.into()), false)]);
    assert_eq!(ev[0].text, format!("FLEX pager 4321 (text, 6400 bit/s): \"{s}\""));
    let ev = send(&[0, 2]);
    assert_eq!(pages(&ev), [(4321, Body::Text("ONE PIECE, [...]THE LAST PIECE".into()), true)]);
    assert!(ev[0].text.contains("(text, 6400 bit/s, incomplete): "), "{}", ev[0].text);
}

#[test]
fn network_line_only_when_it_changes() {
    // 24 December 2026, 15:30:22.5; identifier 300, zone 7; then GMT+1.
    let first = [(0, 300 << 5 | 7), (1, 12 << 10 | 24 << 5), (2, 3 << 11 | 30 << 5 | 15)];
    let zone = [(5, 4 | 1 << 4 | 1 << 9)];
    let slow = MODES[0].1;
    let fr: Vec<_> = [&first[..], &first, &zone, &zone].iter().enumerate().map(|(k, i)| (0.2 + 1.875 * k as f64, frame(slow, 0, k as u32, false, &[phase(i, &[])]))).collect();
    let ev = run(&modulate(&PLAIN, &fr));
    let lines: Vec<&str> = ev.iter().map(|e| e.text.as_str()).collect();
    assert_eq!(
        lines,
        [
            "FLEX network: local identifier 300, coverage zone 7 · 24 December 2026, 15:30:22",
            "FLEX network: local identifier 300, coverage zone 7 · 24 December 2026, 15:30:22 · GMT+01:00"
        ]
    );
}

#[test]
fn year_is_the_latest_not_in_the_future() {
    let n = Network { date: Some((20, 3, 1)), ..Default::default() };
    assert_eq!(n.line(2026), "1 March 2014");
    let n = Network { date: Some((1, 1, 1)), ..Default::default() };
    assert_eq!((n.line(2026), n.line(2025)), ("1 January 2027".into(), "1 January 1995".into()));
}

#[test]
fn repeated_frames_are_announced_once_and_not_read() {
    let fr: Vec<_> = (0..3).map(|k| (0.2 + 1.875 * k as f64, frame(FAST, 0, k, true, &texts(FAST, 0)))).collect();
    let ev = run(&modulate(&PLAIN, &fr));
    assert_eq!(ev.len(), 1, "{ev:#?}");
    assert!(matches!(ev[0].message, Message::Flex(FlexMessage::Repeats)));
}

/// A frame of good synchronisation and random bits.
#[test]
fn random_blocks_give_no_page() {
    let mut rng = crate::data::testutil::Rng(99);
    for _ in 0..20 {
        let mut f = frame(FAST, 0, 1, false, &vec![vec![]; 4]);
        for s in &mut f[224..] {
            s.0 = [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0][(rng.next_u32() >> 8 & 3) as usize];
        }
        assert!(pages(&run(&modulate(&PLAIN, &[(0.2, f)]))).is_empty());
    }
}

/// A transmission cut short: what came whole is read.
#[test]
fn shortened_frame() {
    let mut f = frame(FAST, 0, 1, false, &texts(FAST, 0));
    f.truncate(224 + 3 * 512);
    assert_eq!(pages(&run(&modulate(&PLAIN, &[(0.2, f)]))).len(), 4);
}

/// Together on one front end: each system read by its own receiver, no
/// burst of one reported by the other.
#[test]
fn beside_pocsag() {
    let msgs = [(1_234_567, 0, pocsag::Content::Numeric("0331 234-567")), (200_013, 3, pocsag::Content::Alpha("Etere test: alarm 12"))];
    let mut x = modulate(&PLAIN, &(0..3).map(|k| (0.2 + 1.875 * k as f64, frame(FAST, 0, k, false, &texts(FAST, k as u64)))).collect::<Vec<_>>());
    let after = x.len();
    let air = pocsag::Air { fs: CHANNEL_RATE, baud: 1200, offset_hz: 0.0, ppm: 0.0, ebn0_db: None, seed: 1 };
    x.extend(pocsag::modulate(&air, &pocsag::codewords(&msgs, &[])));
    let mut d = PocsagDecoder::with_flex(CHANNEL_RATE);
    let ev = run_with(&mut d, &x);
    assert!(failures(&ev).is_empty(), "{ev:#?}");
    assert_eq!(pages(&ev).len(), 12);
    let p: Vec<_> = ev.iter().filter(|e| e.system == DataSystem::Pocsag).collect();
    assert_eq!(p.len(), 2, "{ev:#?}");
    assert_eq!((d.stats().valid, d.flex_stats().map(|s| s.valid)), (2, Some(12)));
    // Alone, POCSAG's decoder gives the same events for its part.
    let alone = run_with(&mut PocsagDecoder::new(CHANNEL_RATE), &x[after..]);
    assert_eq!(alone.iter().map(|e| &e.text).collect::<Vec<_>>(), p.iter().map(|e| &e.text).collect::<Vec<_>>());
}

#[test]
fn noise_alone_gives_nothing() {
    let mut rng = crate::data::testutil::Rng(5);
    let x: Vec<Complex32> = (0..(CHANNEL_RATE as usize * 20)).map(|_| Complex32::new(rng.gauss() as f32, rng.gauss() as f32)).collect();
    assert!(run(&x).iter().all(|e| !e.is_valid()));
}

/// The time not fed counts for the pieces of a message.
#[test]
fn idle_time_closes_an_open_message() {
    let one = frame(MODES[0].1, 0, 5, false, &[phase(&[], &[(4321, text("ONE PIECE", 3, true, 1, 0))])]);
    let mut d = FlexDecoder::new(CHANNEL_RATE);
    let mut ev = Vec::new();
    d.process(&modulate(&PLAIN, &[(0.2, one)]), &mut ev);
    for _ in 0..237 {
        d.idle(1.0, &mut ev);
    }
    assert!(ev.is_empty(), "{ev:#?}");
    for _ in 0..3 {
        d.idle(1.0, &mut ev);
    }
    assert_eq!(pages(&ev), [(4321, Body::Text("ONE PIECE".into()), true)]);
}
