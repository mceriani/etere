//! Mode S: the extra contents (squitter types 19 difference, 20-22, 28, 29,
//! 31, surveillance and flight status, DF20/21 message fields) and Mode A/C
//! replies (detector on synthetic signals, dwells against the Mode S table).
//! Addresses, names and codes are invented.

use etere_dsp::adsb::frame::{crc24, RawFrame};
use etere_dsp::adsb::modeac::{gillham_code, AcReply};
use etere_dsp::adsb::synth::{self, Placed};
use etere_dsp::adsb::{AdsbConfig, AdsbDecoder, Mb};

const ADDR: u32 = 0x4D2A01;

fn hex(h: &str) -> RawFrame {
    RawFrame::from_hex(h).expect("hex")
}

/// Sets `n` bits at 1-based bit `k` of a 56-bit field.
fn put(m: &mut u64, k: u32, n: u32, v: u64) {
    *m |= (v & ((1u64 << n) - 1)) << (56 - (k - 1) - n);
}

fn field(fields: &[(u32, u32, u64)]) -> u64 {
    let mut m = 0;
    for &(k, n, v) in fields {
        put(&mut m, k, n, v);
    }
    m
}

/// DF17 of `addr` with the message field `me`.
fn df17(addr: u32, me: u64) -> RawFrame {
    let mut b = [0u8; 14];
    b[0] = (17 << 3) | 5;
    b[1] = (addr >> 16) as u8;
    b[2] = (addr >> 8) as u8;
    b[3] = addr as u8;
    for i in 0..7 {
        b[4 + i] = (me >> (48 - 8 * i)) as u8;
    }
    let p = crc24(&b[..11]);
    b[11] = (p >> 16) as u8;
    b[12] = (p >> 8) as u8;
    b[13] = p as u8;
    RawFrame::new(&b).unwrap()
}

/// DF11 all-call of `addr` (makes the address known).
fn df11(addr: u32) -> RawFrame {
    let mut b = [(11u8 << 3) | 5, (addr >> 16) as u8, (addr >> 8) as u8, addr as u8, 0, 0, 0];
    let p = crc24(&b[..4]);
    b[4] = (p >> 16) as u8;
    b[5] = (p >> 8) as u8;
    b[6] = p as u8;
    RawFrame::new(&b).unwrap()
}

/// DF4/5 (56 bits) or DF20/21 (112 bits, with `mb`) of `addr`, flight
/// status `fs`, the 13-bit altitude or identity field `ac`.
fn reply(df: u8, fs: u8, ac: u32, mb: u64, addr: u32) -> RawFrame {
    let long = df >= 16;
    let n = if long { 14 } else { 7 };
    let mut b = [0u8; 14];
    b[0] = (df << 3) | fs;
    b[2] = (ac >> 8) as u8 & 0x1F;
    b[3] = ac as u8;
    if long {
        for i in 0..7 {
            b[4 + i] = (mb >> (48 - 8 * i)) as u8;
        }
    }
    let p = crc24(&b[..n - 3]) ^ addr;
    b[n - 3] = (p >> 16) as u8;
    b[n - 2] = (p >> 8) as u8;
    b[n - 1] = p as u8;
    RawFrame::new(&b[..n]).unwrap()
}

/// 13-bit altitude code (M = 0, Q = 1) of a multiple of 25 ft.
fn ac13(ft: i32) -> u32 {
    let n = ((ft + 1000) / 25) as u32;
    ((n >> 5) << 7) | (((n >> 4) & 1) << 5) | 0x10 | (n & 0xF)
}

/// 13-bit identity field of a squawk (0oABCD).
fn id13(q: u16) -> u32 {
    let d = |s: u16, w: u16| ((q >> s) & w != 0) as u32;
    // C1 A1 C2 A2 C4 A4 X B1 D1 B2 D2 B4 D4
    [d(3, 1), d(9, 1), d(3, 2), d(9, 2), d(3, 4), d(9, 4), 0, d(6, 1), d(0, 1), d(6, 2), d(0, 2), d(6, 4), d(0, 4)].iter().fold(0, |v, &b| (v << 1) | b)
}

/// Airborne position (type 11) at `ft` with surveillance status `ss`.
fn position(addr: u32, ft: i32, ss: u64) -> RawFrame {
    let n = ((ft + 1000) / 25) as u64;
    let a12 = ((n >> 4) << 5) | 0x10 | (n & 0xF);
    df17(addr, field(&[(1, 5, 11), (6, 2, ss), (9, 12, a12), (23, 17, 1000), (40, 17, 2000)]))
}

/// Ground velocity (type 19/1): east `ve` and north `vn` kt, GNSS - baro `diff` ft.
fn velocity(addr: u32, ve: i64, vn: i64, diff: i64) -> RawFrame {
    let d = if diff == 0 { 0 } else { diff.unsigned_abs() / 25 + 1 };
    df17(
        addr,
        field(&[(1, 5, 19), (6, 3, 1), (14, 1, (ve < 0) as u64), (15, 10, ve.unsigned_abs() + 1), (25, 1, (vn < 0) as u64), (26, 10, vn.unsigned_abs() + 1), (38, 9, 1), (49, 1, (diff < 0) as u64), (50, 7, d)]),
    )
}

fn decoder() -> AdsbDecoder {
    let mut d = AdsbDecoder::new(AdsbConfig::new(20e6, 0.0));
    assert!(d.feed_frame(&df11(ADDR), 0.0).is_some());
    d
}

fn plane(d: &AdsbDecoder) -> &etere_dsp::adsb::Aircraft {
    d.aircraft().find(|a| a.address == ADDR).unwrap()
}

#[test]
fn squitter_gnss_height_and_surveillance_status() {
    let mut d = decoder();
    // The invented test frames: type 20, 3048 m, ident (SS 3).
    let f = hex("8D4D2A03A6BE8233341929AE1134");
    assert!(d.feed_frame(&f, 1.0).is_some());
    let a = d.aircraft().find(|a| a.address == 0x4D2A03).unwrap();
    assert_eq!(a.altitude_ft, None);
    let x = a.extra(1.0);
    assert_eq!(x.gnss_alt_ft, Some(10000));
    assert_eq!(x.ident, Some(true));
    // SS 3 (ident) says nothing about the alert.
    assert_eq!(x.alert, None);
    // Surveillance status on a barometric position: 1 permanent alert, 2
    // temporary alert, 3 ident (the alert stays as last said).
    for (ss, alert, ident) in [(0, false, false), (1, true, false), (2, true, false), (3, true, true), (0, false, false)] {
        d.feed_frame(&position(ADDR, 12000, ss), 2.0).unwrap();
        let x = plane(&d).extra(2.0);
        assert_eq!((x.alert, x.ident), (Some(alert), Some(ident)), "SS {ss}");
    }
}

#[test]
fn squitter_gnss_difference() {
    let mut d = decoder();
    d.feed_frame(&position(ADDR, 36000, 0), 1.0).unwrap();
    d.feed_frame(&velocity(ADDR, 300, 300, 450), 1.5).unwrap();
    assert_eq!(plane(&d).extra(2.0).gnss_alt_ft, Some(36450));
    d.feed_frame(&velocity(ADDR, 300, 300, -150), 2.0).unwrap();
    assert_eq!(plane(&d).extra(2.0).gnss_alt_ft, Some(35850));
    // Forgotten 30 s after it was last heard.
    assert!(plane(&d).extra(31.0).gnss_alt_ft.is_some());
    assert_eq!(plane(&d).extra(32.5).gnss_alt_ft, None);
}

#[test]
fn squitter_status_target_state_operational() {
    let mut d = decoder();
    // Type 28/1: emergency 0, squawk 2345; type 29: 36000 ft MCP, 1013.6 hPa,
    // 52°, NACp 10, SIL 3, autopilot VNAV LNAV, TCAS; type 31/0: version 2.
    for (i, h) in ["8D4D2A01E10339000000000C45F2", "8D4D2A01EA466864955F8CF0AB7E", "8D4D2A01F8200000004AB813361D"].iter().enumerate() {
        assert!(d.feed_frame(&hex(h), 1.0 + i as f64).is_some(), "{h}");
    }
    let a = plane(&d);
    assert_eq!(a.squawk, Some(0o2345));
    let x = a.extra(4.0);
    assert_eq!(x.emergency, Some(0));
    assert_eq!(x.sel_alt_ft, Some(36000));
    assert!(!x.sel_alt_fms);
    assert!((x.baro_hpa.unwrap() - 1013.6).abs() < 0.01);
    assert!((x.sel_hdg_deg.unwrap() - 52.03).abs() < 0.01);
    assert_eq!(x.modes.unwrap().keys(), "autopilot,vnav,lnav");
    assert_eq!(x.tcas, Some(true));
    assert_eq!((x.nacp, x.sil, x.version), (Some(10), Some(3), Some(2)));
    // Type 28 with an emergency (2 = medical) and its own squawk.
    let me = field(&[(1, 5, 28), (6, 3, 1), (9, 3, 2), (12, 13, id13(0o1234) as u64)]);
    d.feed_frame(&df17(ADDR, me), 5.0).unwrap();
    assert_eq!(plane(&d).extra(5.0).emergency, Some(2));
    assert_eq!(plane(&d).squawk, Some(0o1234));
}

#[test]
fn flight_status_values() {
    let mut d = decoder();
    // (FS, alert, ident, ground)
    let cases = [(0, false, false, Some(false)), (1, false, false, Some(true)), (2, true, false, Some(false)), (3, true, false, Some(true)), (4, true, true, None), (5, false, true, None)];
    for (fs, alert, ident, ground) in cases {
        // A ground value first, so that "unchanged" can be seen.
        d.feed_frame(&reply(4, 0, ac13(5000), 0, ADDR), 1.0).unwrap();
        d.feed_frame(&reply(5, fs, id13(0o7000), 0, ADDR), 1.0).unwrap();
        let x = plane(&d).extra(1.0);
        assert_eq!((x.alert, x.ident), (Some(alert), Some(ident)), "FS {fs}");
        assert_eq!(x.ground, Some(ground.unwrap_or(false)), "FS {fs}");
    }
    // DF0: VS bit 6 on the ground, RI 3 or 4 = collision avoidance.
    let mut m = [0u8; 7];
    m[0] = 0x04; // DF0, VS (bit 6) = 1
    m[1] = 0x02; // RI (bits 14-17) = 0100
    m[2] = ((ac13(5000) >> 8) & 0x1F) as u8;
    m[3] = ac13(5000) as u8;
    let p = crc24(&m[..4]) ^ ADDR;
    m[4] = (p >> 16) as u8;
    m[5] = (p >> 8) as u8;
    m[6] = p as u8;
    d.feed_frame(&RawFrame::new(&m).unwrap(), 2.0).unwrap();
    let x = plane(&d).extra(2.0);
    assert_eq!(x.ground, Some(true));
    assert_eq!(x.acas, Some(true));
}

fn mb_trk(gs: u64, track: u64) -> u64 {
    field(&[(1, 1, 1), (2, 10, 60), (12, 1, 1), (13, 11, track), (24, 1, 1), (25, 10, gs), (46, 1, 1), (47, 10, gs)])
}

fn mb_hdg(ias: u64, mach: u64) -> u64 {
    field(&[(1, 1, 1), (2, 11, 671), (13, 1, 1), (14, 10, ias), (24, 1, 1), (25, 10, mach), (35, 1, 1), (36, 10, (-22i64) as u64)])
}

fn mb_name(n: &str) -> u64 {
    let mut m = field(&[(1, 8, 0x20)]);
    for (i, ch) in format!("{n:<8}").bytes().enumerate() {
        let v = match ch {
            b'A'..=b'Z' => (ch - b'A' + 1) as u64,
            b'0'..=b'9' => (ch - b'0' + 48) as u64,
            _ => 32,
        };
        put(&mut m, 9 + 6 * i as u32, 6, v);
    }
    m
}

#[test]
fn commb_two_agreeing_and_forgetting() {
    let mut d = decoder();
    let f = |mb: u64| reply(20, 0, ac13(12000), mb, ADDR);
    // One "5,0": counted, not shown.
    let r = d.feed_frame(&f(mb_trk(125, 683)), 1.0).unwrap();
    assert!(matches!(r.commb, Some(Mb::TrackTurn(_))));
    assert_eq!(plane(&d).speed_track(1.0), (None, None, false));
    // A second that disagrees (ground speed 50 kt apart): still nothing.
    d.feed_frame(&f(mb_trk(150, 683)), 2.0).unwrap();
    assert_eq!(plane(&d).speed_track(2.0).0, None);
    // One that agrees with the last: shown.
    d.feed_frame(&f(mb_trk(152, 683)), 3.0).unwrap();
    let (v, t, src) = plane(&d).speed_track(3.0);
    assert_eq!(v, Some(304.0));
    assert!((t.unwrap() - 120.06).abs() < 0.01 && src);
    assert_eq!(plane(&d).extra(3.0).commb_counts, [0, 3, 0, 0, 0]);
    // Forgotten 30 s after.
    assert_eq!(plane(&d).speed_track(33.5).0, None);
    // Two agreeing messages more than 30 s apart do not confirm.
    let mut d = decoder();
    d.feed_frame(&f(mb_hdg(205, 96)), 1.0).unwrap();
    d.feed_frame(&f(mb_hdg(205, 96)), 40.0).unwrap();
    assert_eq!(plane(&d).extra(40.0).ias_kt, None);
    d.feed_frame(&f(mb_hdg(206, 96)), 41.0).unwrap();
    let x = plane(&d).extra(41.0);
    assert_eq!(x.ias_kt, Some(206.0));
    assert_eq!(x.baro_rate_fpm, Some(-704));
    // The barometric rate of "6,0" is the vertical rate without ADS-B.
    assert_eq!(plane(&d).vertical_rate(41.0), (Some(-704), true));
}

#[test]
fn commb_speed_only_without_adsb_velocity() {
    let mut d = decoder();
    // ADS-B velocity 300 kt east-north-east... (east 255, north 158: 300 kt, 58°).
    d.feed_frame(&velocity(ADDR, 255, 158, 0), 0.5).unwrap();
    let f = |mb: u64| reply(20, 0, ac13(12000), mb, ADDR);
    // "5,0" at 300 kt, track 58°: within the cross-check; two agreeing.
    let trk = (58.0f64 / 90.0 * 512.0).round() as u64;
    d.feed_frame(&f(mb_trk(150, trk)), 1.0).unwrap();
    d.feed_frame(&f(mb_trk(150, trk)), 2.0).unwrap();
    let (v, _, src) = plane(&d).speed_track(2.0);
    assert!(!src, "ADS-B velocity heard in the last 30 s");
    assert!((v.unwrap() - 299.7).abs() < 1.0);
    // A "5,0" that disagrees with the ADS-B velocity is not recognised.
    let r = d.feed_frame(&f(mb_trk(100, trk)), 3.0).unwrap();
    assert_eq!(r.commb, Some(Mb::NotRecognised));
    // 31 s after the last ADS-B velocity the replies fill the table (a new
    // pair, the ADS-B one being too old for the cross-check).
    d.feed_frame(&f(mb_trk(100, trk)), 31.0).unwrap();
    d.feed_frame(&f(mb_trk(100, trk)), 32.0).unwrap();
    let (v, t, src) = plane(&d).speed_track(32.0);
    assert_eq!(v, Some(200.0));
    assert!((t.unwrap() - 58.008).abs() < 0.01 && src);
}

#[test]
fn commb_name_and_squitter_wins() {
    let mut d = decoder();
    d.feed_frame(&reply(21, 0, id13(0o7000), mb_name("TEST202"), ADDR), 1.0).unwrap();
    assert_eq!(plane(&d).name(1.0), Some(("TEST202".into(), true)));
    assert!(plane(&d).extra(1.0).name_from_replies);
    assert_eq!(plane(&d).extra(1.0).commb_counts, [0, 0, 0, 1, 0]);
    // The identification squitter wins.
    d.feed_frame(&hex("8D4D2A01235054D4C70C603FF6FD"), 2.0).unwrap();
    assert_eq!(plane(&d).name(2.0), Some(("TEST101".into(), false)));
    assert!(!plane(&d).extra(2.0).name_from_replies);
}

/// Replies of a dwell at `t` (4 ms apart) for [`AdsbDecoder::feed_ac`].
fn dwell(t: f64, values: &[(u16, usize, bool)], db: f32) -> Vec<AcReply> {
    let mut v = Vec::new();
    for &(code, n, ident) in values {
        for _ in 0..n {
            v.push(AcReply { time: t + 0.004 * v.len() as f64, code, ident, level_db: db });
        }
    }
    v
}

#[test]
fn modeac_against_the_mode_s_table() {
    // An aircraft with code 2345 at 36000 ft, level 0 dB (frames fed directly).
    let mut d = decoder();
    d.feed_frame(&reply(5, 0, id13(0o2345), 0, ADDR), 0.5).unwrap();
    d.feed_frame(&reply(4, 0, ac13(36000), 0, ADDR), 0.6).unwrap();
    // By code (no altitude replies): dropped.
    d.feed_ac(&dwell(1.0, &[(0o2345, 3, false)], 20.0), 1.5);
    assert_eq!(d.stats().ac.dropped, 1);
    // By altitude: code 1234 differs, so not that aircraft: a candidate.
    d.feed_ac(&dwell(2.0, &[(0o7000, 3, false), (gillham_code(36000), 3, false)], 20.0), 2.5);
    assert_eq!(d.stats().ac.dropped, 1);
    assert_eq!(d.ac_rows().len(), 1);
    // Code and altitude both agree (36000 within 150 ft + 100 ft/s): dropped.
    d.feed_ac(&dwell(3.0, &[(0o2345, 3, false), (gillham_code(36100), 3, false)], 20.0), 3.5);
    assert_eq!(d.stats().ac.dropped, 2);
    // Same code, altitude 2300 ft: another aircraft (the code alone never hides it).
    d.feed_ac(&dwell(4.0, &[(0o2345, 3, false), (gillham_code(2300), 3, false)], 20.0), 4.5);
    assert_eq!(d.stats().ac.dropped, 2);
    assert_eq!(d.ac_rows().len(), 2);
    // Empty altitude replies against an aircraft with an altitude: differs.
    d.feed_ac(&dwell(5.0, &[(0o2345, 3, false), (0, 3, false)], 20.0), 5.5);
    assert_eq!(d.stats().ac.dropped, 2);
    // By altitude alone (an aircraft without a code yet).
    let mut d = decoder();
    d.feed_frame(&reply(4, 0, ac13(12000), 0, ADDR), 0.5).unwrap();
    d.feed_ac(&dwell(1.0, &[(0o7000, 3, false), (gillham_code(12000), 3, false)], 20.0), 1.5);
    assert_eq!(d.stats().ac.dropped, 1, "same altitude, no code to compare");
    // The code of one aircraft with the altitude of another (two Mode S
    // aircraft answering in the same dwell): dropped, never a row.
    let mut d = decoder();
    d.feed_frame(&reply(5, 0, id13(0o2345), 0, ADDR), 0.5).unwrap();
    d.feed_frame(&reply(4, 0, ac13(21000), 0, ADDR), 0.6).unwrap();
    assert!(d.feed_frame(&df11(ADDR + 1), 0.65).is_some());
    d.feed_frame(&reply(5, 0, id13(0o4567), 0, ADDR + 1), 0.7).unwrap();
    d.feed_frame(&reply(4, 0, ac13(7600), 0, ADDR + 1), 0.8).unwrap();
    d.feed_ac(&dwell(1.0, &[(0o2345, 3, false), (gillham_code(7600), 3, false)], 20.0), 1.5);
    assert_eq!((d.stats().ac.dropped, d.ac_rows().len()), (1, 0), "code of one, altitude of the other");
    // The shared code with an altitude nobody has is still another aircraft.
    d.feed_ac(&dwell(2.0, &[(0o2345, 3, false), (gillham_code(2300), 3, false)], 20.0), 2.5);
    assert_eq!((d.stats().ac.dropped, d.ac_rows().len()), (1, 1));
    // Held back: nothing to compare, the aircraft's frames at the same level.
    let mut d = decoder();
    d.feed_ac(&dwell(1.0, &[(0o7000, 3, false)], 2.0), 1.5);
    assert_eq!((d.stats().ac.held, d.ac_rows().len()), (1, 0));
    d.feed_ac(&dwell(2.0, &[(0o7000, 3, false)], 12.0), 2.5);
    assert_eq!((d.stats().ac.held, d.ac_rows().len()), (1, 1), "10 dB apart: free");
    // Second dwell shows the row; ident from two code replies with the pulse.
    d.feed_ac(&dwell(4.0, &[(0o7000, 3, true)], 12.0), 4.5);
    let r = &d.ac_rows()[0];
    assert!(r.shown && r.ident);
    assert_eq!(r.replies, 6);
}

/// A detector case: name, the pulses, the reply expected (code, ident).
type Case = (&'static str, synth::Pulses, Option<(u16, bool)>);

/// Decodes `iq` at `rate` and returns the clean Mode A/C replies.
fn ac_replies(rate: f64, iq: &[i8]) -> Vec<AcReply> {
    let mut d = AdsbDecoder::new(AdsbConfig::new(rate, 0.0));
    d.keep_replies = true;
    let mut out = Vec::new();
    d.process_iq(iq, &mut out);
    d.flush(&mut out);
    d.replies.clone()
}

#[test]
fn modeac_detector_clean_and_rejections() {
    for rate in [8e6, 20e6] {
        let amp = 0.3;
        let noise = synth::noise_for_snr(amp, rate, 25.0);
        // Each case: the pulses, and whether a reply must come out.
        let base = |t: f64| synth::ac_reply(t, 0o7000, true, amp, 3e3, 0.5);
        let mut cases: Vec<Case> = vec![
            ("clean 7000 with ident", base(1e-3), Some((0o7000, true))),
            ("clean 2300 ft", synth::ac_reply(1e-3, gillham_code(2300), false, amp, -400e3, 1.0), Some((gillham_code(2300), false))),
            ("clean 7700 at +900 kHz", synth::ac_reply(1e-3, 0o7700, false, amp, 900e3, 2.0), Some((0o7700, false))),
        ];
        let mut bad_f2 = base(1e-3);
        bad_f2.pulses.retain(|p| p.0 != 20.3);
        bad_f2.pulses.push((20.3, amp * 0.4));
        cases.push(("bad F2", bad_f2, None));
        let mut x_on = base(1e-3);
        x_on.pulses.push((7.0 * 1.45, amp));
        cases.push(("X on", x_on, None));
        let mut between = base(1e-3);
        between.pulses.push((2.2, amp));
        cases.push(("pulse between positions", between, None));
        let mut before = base(1e-3);
        before.pulses.push((-2.0, amp));
        cases.push(("not quiet before", before, None));
        let mut after = base(1e-3);
        after.pulses.push((22.0, amp));
        cases.push(("not quiet after", after, None));
        for (name, p, want) in cases {
            let iq = synth::generate_with_pulses(rate, (3e-3 * rate) as usize, &[], std::slice::from_ref(&p), noise, 7);
            let got = ac_replies(rate, &iq);
            match want {
                Some((code, ident)) => {
                    assert_eq!(got.len(), 1, "{rate} {name}: {got:?}");
                    assert_eq!((got[0].code, got[0].ident), (code, ident), "{rate} {name}");
                    // Time of F1 within 0.2 µs, level about 25 dB (the
                    // front end's edge takes up to 4 dB at 900 kHz off).
                    assert!((got[0].time - 1e-3).abs() < 0.2e-6, "{rate} {name}: {}", got[0].time);
                    assert!((20.5..27.5).contains(&got[0].level_db), "{rate} {name}: {} dB", got[0].level_db);
                }
                None => assert!(got.is_empty(), "{rate} {name}: {got:?}"),
            }
        }
        // Touching a Mode S frame: F1 3.5 µs after a DF17 ends (the quiet
        // stretch before F1 is clean); 10 µs after it is accepted.
        let mut rng = synth::Rng(5);
        let fr = synth::random_df17(&mut rng);
        for (gap_us, want) in [(3.5, 0), (10.0, 1)] {
            let ms = Placed { frame: fr, start: 1e-3, amplitude: amp, offset_hz: 0.0, phase: 0.0 };
            let t = 1e-3 + (120.0 + gap_us) * 1e-6;
            let iq = synth::generate_with_pulses(rate, (3e-3 * rate) as usize, &[ms], &[base(t)], noise, 9);
            let mut d = AdsbDecoder::new(AdsbConfig::new(rate, 0.0));
            d.keep_replies = true;
            let mut out = Vec::new();
            d.process_iq(&iq, &mut out);
            d.flush(&mut out);
            assert_eq!(out.len(), 1, "{rate}: the Mode S frame is decoded");
            assert_eq!(d.replies.len(), want, "{rate}: reply {gap_us} µs after a Mode S frame");
        }
    }
    // Below 8 MS/s nothing is attempted.
    let d = AdsbDecoder::new(AdsbConfig::new(4e6, 0.0));
    assert!(!d.mode_ac());
}
