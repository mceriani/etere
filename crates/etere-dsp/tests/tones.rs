//! Selective tone detectors on synthetic transmissions (made-up numbers).

use etere_dsp::tones::dcs::DcsCode;
use etere_dsp::tones::detector::{ToneDetector, ToneEvent};
use etere_dsp::tones::synth::{transmit, Part, Tx};
use etere_dsp::tones::tables::{SelcallStandard, CTCSS};
use etere_dsp::tones::voice::VoiceEvent;
use num_complex::Complex32;

const RATE: f64 = 50_000.0;

fn run(x: &[Complex32], block: usize) -> Vec<ToneEvent> {
    let mut d = ToneDetector::new(RATE);
    let mut ev = Vec::new();
    for c in x.chunks(block.max(1)) {
        d.process(c, &mut ev);
    }
    d.finish(&mut ev);
    ev
}

fn tx(carrier_s: f64, seed: u64) -> Tx {
    let mut t = Tx::new(RATE, carrier_s);
    t.seed = seed;
    t.snr_db = Some(25.0);
    t.offset_hz = 600.0;
    t
}

#[test]
fn ctcss_tones_with_speech() {
    for (i, ti) in [0usize, 7, 20, 33, 50].into_iter().enumerate() {
        let hz = CTCSS[ti].hz as f64;
        let x = transmit(&tx(3.0, 10 + i as u64), &[Part::Ctcss { hz, dev: 200.0, reverse_s: 0.15 }, Part::Speech { peak_dev: 2500.0 }]);
        let ev = run(&x, 4096);
        let c: Vec<_> = ev.iter().filter_map(|e| if let ToneEvent::Ctcss(c) = e { Some(c) } else { None }).collect();
        assert_eq!(c.len(), 1, "{hz}: {ev:?}");
        assert_eq!(c[0].tone, ti);
        assert!((c[0].measured_hz as f64 - hz).abs() < 0.1, "{c:?}");
        assert!(c[0].reverse_burst, "{c:?}");
        assert_eq!(ev.len(), 1, "{ev:?}");
    }
}

#[test]
fn selcall_standards_and_repeat_tone() {
    let cases = [(SelcallStandard::Eea, 0.040, "12E45", "12245"), (SelcallStandard::Ccir1, 0.100, "9E870", "99870"), (SelcallStandard::Zvei1, 0.070, "31E3E", "31133")];
    for (k, (s, p, raw, digits)) in cases.into_iter().enumerate() {
        let x = transmit(&tx(1.5, 30 + k as u64), &[Part::Selcall { standard: s, symbols: raw.into(), start_s: 0.3, period_s: p, dev: 1500.0 }]);
        let ev = run(&x, 4096);
        assert_eq!(ev.len(), 1, "{ev:?}");
        let ToneEvent::Voice(VoiceEvent::Selcall(c)) = &ev[0] else { panic!("{ev:?}") };
        assert_eq!(c.standard, s);
        assert_eq!(c.digits, digits);
        assert!((c.period_ms - (p * 1000.0) as f32).abs() < 4.0, "{c:?}");
    }
}

#[test]
fn dtmf_all_keys() {
    let keys = "123A456B789C*0#D";
    let x = transmit(&tx(2.2, 41), &[Part::Dtmf { keys: keys.into(), start_s: 0.2, on_s: 0.05, off_s: 0.05, dev: 1000.0 }]);
    let ev = run(&x, 4096);
    assert_eq!(ev.len(), 1, "{ev:?}");
    let ToneEvent::Voice(VoiceEvent::Dtmf(d)) = &ev[0] else { panic!("{ev:?}") };
    assert_eq!(d.digits, keys);
}

#[test]
fn dtmf_short_tone_rejected() {
    let x = transmit(&tx(1.0, 42), &[Part::Dtmf { keys: "5".into(), start_s: 0.3, on_s: 0.020, off_s: 0.05, dev: 1000.0 }]);
    assert!(run(&x, 4096).is_empty());
}

#[test]
fn burst_1750_and_ccir_eight_is_not_a_burst() {
    for dur in [0.3, 1.0] {
        let x = transmit(&tx(dur + 0.6, 50), &[Part::Tone { hz: 1750.0, start_s: 0.2, dur_s: dur, dev: 2500.0 }]);
        let ev = run(&x, 4096);
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(matches!(&ev[0], ToneEvent::Voice(VoiceEvent::Burst(_))), "{ev:?}");
    }
    let x = transmit(&tx(1.2, 51), &[Part::Selcall { standard: SelcallStandard::Ccir1, symbols: "8E808".into(), start_s: 0.3, period_s: 0.1, dev: 1500.0 }]);
    let ev = run(&x, 4096);
    assert!(ev.iter().all(|e| !matches!(e, ToneEvent::Voice(VoiceEvent::Burst(_)))), "{ev:?}");
}

#[test]
fn dcs_normal_inverted_and_turn_off() {
    for (k, (code, inv)) in [(0o023u16, false), (0o023, true), (0o754, false), (0o411, true)].into_iter().enumerate() {
        let x = transmit(&tx(2.5, 60 + k as u64), &[Part::Dcs { code, inverted: inv, dev: 600.0, turn_off_s: 0.2 }, Part::Speech { peak_dev: 2500.0 }]);
        let ev = run(&x, 4096);
        assert_eq!(ev.len(), 1, "{ev:?}");
        let ToneEvent::Dcs(d) = &ev[0] else { panic!("{ev:?}") };
        assert!(d.class.contains(DcsCode { code, inverted: inv }), "{code:o} {inv}: {}", d.class.label());
        assert!(d.turn_off, "{d:?}");
    }
}

#[test]
fn ctcss_118_8_does_not_read_as_dcs() {
    let x = transmit(&tx(4.0, 70), &[Part::Ctcss { hz: 118.8, dev: 300.0, reverse_s: 0.0 }]);
    let ev = run(&x, 4096);
    assert!(ev.iter().all(|e| matches!(e, ToneEvent::Ctcss(_))), "{ev:?}");
}

#[test]
fn digital_comb_and_noise_give_nothing() {
    let x = transmit(&tx(4.0, 80), &[Part::Comb { base: 50.0 / 3.0, ks: (4..=15).collect(), dev: 120.0 }]);
    assert!(run(&x, 4096).is_empty());
    let mut t = Tx::new(RATE, 0.0);
    t.lead_s = 20.0;
    t.tail_s = 0.0;
    t.snr_db = Some(12.0);
    t.seed = 81;
    assert!(run(&transmit(&t, &[]), 4096).is_empty());
}

#[test]
fn events_do_not_depend_on_block_size() {
    let mut x = transmit(&tx(2.5, 90), &[Part::Ctcss { hz: 127.3, dev: 250.0, reverse_s: 0.15 }, Part::Speech { peak_dev: 2500.0 }]);
    x.extend(transmit(&tx(1.2, 91), &[Part::Selcall { standard: SelcallStandard::Eea, symbols: "5E321".into(), start_s: 0.2, period_s: 0.04, dev: 1500.0 }]));
    x.extend(transmit(&tx(1.3, 92), &[Part::Dtmf { keys: "47*".into(), start_s: 0.2, on_s: 0.05, off_s: 0.05, dev: 1000.0 }]));
    x.extend(transmit(&tx(1.0, 93), &[Part::Tone { hz: 1750.0, start_s: 0.2, dur_s: 0.4, dev: 2500.0 }]));
    x.extend(transmit(&tx(2.0, 94), &[Part::Dcs { code: 0o155, inverted: false, dev: 600.0, turn_off_s: 0.0 }]));
    let whole = run(&x, x.len());
    assert_eq!(whole.len(), 5, "{whole:?}");
    for b in [1, 37, 4096] {
        assert_eq!(run(&x, b), whole, "block {b}");
    }
}
