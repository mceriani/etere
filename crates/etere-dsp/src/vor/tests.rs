use super::synth::{beacon, Beacon, Noise};
use super::*;

const FS: f64 = 33_333.333;

/// The beacons one after the other, `seconds` each.
fn run(list: &[(Beacon, f64)], seed: u64) -> Vec<Status> {
    let (mut d, mut out, mut noise, mut t) = (VorDecoder::new(FS), Vec::new(), Noise::new(seed), 0.0);
    for (b, s) in list {
        for x in beacon(b, FS, t, *s, &mut noise).chunks(5_000) {
            d.process(x, &mut out);
        }
        t += s;
    }
    out
}

fn last(v: &[Status]) -> &Status {
    v.last().expect("seconds")
}

#[test]
fn channels_of_the_beacons() {
    for (mhz, is) in [(108.0, true), (108.05, true), (108.1, false), (108.15, false), (111.85, true), (111.95, false), (112.05, true), (113.7, true), (117.95, true), (118.0, false), (107.95, false)] {
        assert_eq!(channel(mhz * 1e6 + 3e3, 5e3).is_some(), is, "{mhz}");
    }
    assert_eq!(channel(113.707e6, 5e3), None);
    assert_eq!(channel(113.6963e6, 5e3), Some(113.7e6));
}

#[test]
fn bearing_and_name_of_a_strong_beacon() {
    for (bearing, sub_hz, offset_hz) in [(0.3, 9_960.0, -780.0), (123.4, 10_055.0, 1_900.0), (271.0, 9_865.0, 15.0)] {
        let v = run(&[(Beacon { bearing, sub_hz, offset_hz, cn0: 50.0, ident: "LON", ..Default::default() }, 26.0)], 3);
        let first = v.iter().find(|s| s.state == State::Bearing).expect("a bearing");
        assert!(first.time_s <= 6.0, "{first:?}");
        let s = last(&v);
        assert!(turn(s.bearing.unwrap(), bearing).abs() < 0.7 && s.accuracy.unwrap() < 1.05, "{s:?}");
        assert!((s.sub_hz.unwrap() - sub_hz).abs() < 0.05 && (s.offset_hz.unwrap() - offset_hz).abs() < 0.5 && (s.cn0.unwrap() - 50.0).abs() < 0.5, "{s:?}");
        assert!((s.depth.unwrap() - 30.0).abs() < 1.5, "{s:?}");
        assert_eq!(s.ident.as_deref(), Some("LON"));
    }
}

/// The modulation of an old station: its 30 Hz off by half a percent.
#[test]
fn modulation_not_quite_30_hz() {
    let v = run(&[(Beacon { bearing: 77.0, rate: 29.85, ..Default::default() }, 30.0)], 4);
    assert!(turn(last(&v).bearing.expect("a bearing"), 77.0).abs() < 1.5, "{:?}", last(&v));
}

#[test]
fn too_weak_is_said() {
    let v = run(&[(Beacon { bearing: 200.0, cn0: 15.0, ..Default::default() }, 40.0)], 5);
    assert!(v.iter().all(|s| s.bearing.is_none()) && last(&v).state == State::Weak, "{:?}", last(&v));
    // Noise alone, then a bare carrier.
    let v = run(&[(Beacon { cn0: -30.0, ..Default::default() }, 30.0), (Beacon { cn0: 35.0, am: 0.0, sub: 0.0, ..Default::default() }, 15.0)], 6);
    assert!(v[..29].iter().all(|s| s.state == State::None) && last(&v).state == State::Carrier, "{v:?}");
}

#[test]
fn both_modulations_are_needed() {
    for (am, sub) in [(0.3, 0.0), (0.0, 0.3)] {
        let v = run(&[(Beacon { am, sub, cn0: 45.0, ..Default::default() }, 15.0)], 7);
        assert!(v.iter().all(|s| s.bearing.is_none()) && last(&v).state == State::Weak, "{:?}", last(&v));
    }
}

/// Another station after a pause; the same carrier with another bearing
/// (a reflection): nothing for a while, never something between the two.
#[test]
fn changes_start_again() {
    let b = |bearing| Beacon { bearing, cn0: 42.0, ..Default::default() };
    let v = run(&[(b(75.0), 20.0), (Beacon { cn0: -30.0, ..b(0.0) }, 8.0), (b(201.0), 15.0)], 8);
    assert!(v.iter().filter_map(|s| s.bearing).all(|x| turn(x, 75.0).abs().min(turn(x, 201.0).abs()) < 4.0));
    assert!(turn(last(&v).bearing.expect("the second one"), 201.0).abs() < 1.5);
    let v = run(&[(b(75.0), 20.0), (b(115.0), 30.0)], 9);
    assert!(v.iter().filter_map(|s| s.bearing).all(|x| turn(x, 75.0).abs() < 4.0), "{v:?}");
    assert!(v[30..].iter().all(|s| s.bearing.is_none() && s.state == State::Weak));
}

/// A weak beacon that an aircraft reflects for half a minute: the bearing of
/// the reflection is not shown, or no longer once it is over.
#[test]
fn a_flash_is_not_believed() {
    let direct = Beacon { bearing: 30.0, cn0: 13.0, ..Default::default() };
    let flash = Beacon { bearing: 52.0, cn0: 25.0, offset_hz: -784.0, ..Default::default() };
    let v = run(&[(direct.clone(), 25.0), (flash.clone(), 30.0), (direct.clone(), 25.0)], 11);
    assert!(v.iter().all(|s| s.bearing.is_none()) && v[50].flash && v[50].state == State::Weak, "{v:?}");
    let v = run(&[(flash, 35.0), (direct, 40.0)], 12);
    assert!(v[34].bearing.is_some() && v[38..50].iter().any(|s| s.flash) && v[38..].iter().all(|s| s.bearing.is_none()), "{:?}", &v[33..52]);
}

/// Samples lost: the phases of both modulations jump, the bearing does not.
#[test]
fn lost_samples_do_not_matter() {
    let (mut d, mut out, mut noise) = (VorDecoder::new(FS), Vec::new(), Noise::new(10));
    let b = Beacon { bearing: 310.0, cn0: 38.0, ..Default::default() };
    for (t, s) in [(0.0, 20.4), (31.0137, 12.0), (50.0011, 20.0)] {
        d.process(&beacon(&b, FS, t, s, &mut noise), &mut out);
    }
    assert!(out.iter().filter_map(|s| s.bearing).all(|x| turn(x, 310.0).abs() < 5.0));
    let s = last(&out);
    assert!(turn(s.bearing.expect("a bearing"), 310.0).abs() < 2.0 && s.seconds >= 17 && s.sub_hz.is_some(), "{s:?}");
}

/// The accuracy is honest: over many weak beacons the error is within twice
/// it about 95 times in 100. A few minutes: run it by name.
#[test]
#[ignore = "statistics"]
fn accuracy_is_honest() {
    let mut noise = Noise::new(99);
    for cn0 in [18.0, 21.0, 24.0, 28.0, 32.0, 38.0] {
        let (mut within, mut n, mut firsts, mut first_ok, mut e2, mut a2, mut shown) = (0, 0, 0, 0, 0.0, 0.0, 0.0);
        for k in 0..60u64 {
            let bearing = (noise.pair().0 * 1e3).rem_euclid(360.0);
            let v = run(&[(Beacon { bearing, cn0, sub_hz: 9_900.0 + k as f64 * 2.0, ..Default::default() }, 60.0)], 1_000 + k);
            let e = |s: &Status| (turn(s.bearing.unwrap(), bearing).abs(), s.accuracy.unwrap());
            if let Some(s) = v.iter().find(|s| s.bearing.is_some()) {
                firsts += 1;
                shown += s.time_s;
                first_ok += (e(s).0 <= 2.0 * e(s).1) as u32;
            }
            for s in v.iter().filter(|s| s.bearing.is_some() && (s.time_s as u64).is_multiple_of(20)) {
                let (x, a) = e(s);
                n += 1;
                within += (x <= 2.0 * a) as u32;
                (e2, a2) = (e2 + x * x, a2 + a * a);
            }
        }
        println!("{cn0} dBHz: bearing in {firsts} of 60, first after {:.0} s, first within twice {first_ok}; later {within} of {n}, rms error {:.2}, rms accuracy {:.2}", shown / firsts.max(1) as f64, (e2 / n.max(1) as f64).sqrt(), (a2 / n.max(1) as f64).sqrt());
    }
}
