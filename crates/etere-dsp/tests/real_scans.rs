//! Replays of real scan dumps recorded on the board (`etere --scan-test ...
//! --scan-dump`). The dumps live in `catture/` (not in the repository): each
//! test is skipped when its file is missing.

use etere_dsp::scan::{Artefact, EntryClass, NoiseStructureCriteria, Scanner};
use etere_dsp::scandump::{decode, replay};
use etere_dsp::SignalKind;

fn load(name: &str, raster: f64, max_emission: f64) -> Option<Scanner> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../catture").join(name);
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!("skipped: {} not found", path.display());
        return None;
    };
    let (h, recs) = decode(&bytes).expect("dump");
    let mut cfg = h.config();
    // The dumps were recorded before the application passed these.
    cfg.max_emission_hz = Some(max_emission);
    cfg.channel_raster_hz = Some(raster);
    Some(replay(cfg, &recs))
}

fn no_wide_emission(sc: &Scanner, max_emission: f64) {
    let nc = NoiseStructureCriteria::default();
    for e in sc.log().entries() {
        if e.class(Some(max_emission), &nc) == EntryClass::Emission {
            // One FFT bin of measurement slack (610 Hz at 20 MS/s, 32768 points)
            // on each side.
            assert!(e.width_hz <= max_emission + 2_500.0, "emission {:.4} MHz is {:.1} kHz wide", e.centre_hz / 1e6, e.width_hz / 1e3);
        }
    }
}

#[test]
fn tetra_380_400_neighbours_separate_and_nothing_too_wide() {
    let Some(sc) = load("scan_380_400.dump", 25_000.0, 25_000.0) else { return };
    let log = sc.log();
    let a = log.entry_at(390.997e6).expect("390.997");
    let b = log.entry_at(391.072e6).expect("391.072");
    assert_ne!(a.id, b.id);
    for e in [a, b] {
        assert!(e.width_hz <= 26_000.0, "{e:?}");
        assert_eq!(e.identification.map(|i| i.kind), Some(SignalKind::Tetra), "{e:?}");
    }
    no_wide_emission(&sc, 25_000.0);
    assert!(log.comb().is_none(), "no comb in the TETRA band: {:?}", log.comb());
}

#[test]
fn airband_126_750_own_entry_comb_flagged_nothing_too_wide() {
    let Some(sc) = load("scan_118_137.dump", 25_000.0 / 3.0, 25_000.0) else { return };
    let log = sc.log();
    let e = log.entry_at(126.7494e6).expect("126.750");
    assert!(e.width_hz <= 25_000.0, "{e:?}");
    assert!(e.artefact().is_none(), "{e:?}");
    no_wide_emission(&sc, 25_000.0);
    let (f0, n) = log.comb().expect("comb");
    assert!((f0 - 2.3123e6).abs() < 2_000.0 && n >= 5, "comb {f0} x {n}");
    // The persistent entry at each harmonic seen on the board is a member
    // (occasional fragments of a wandering member are left as they are).
    for f in [120.233e6, 122.543e6, 129.473e6, 131.782e6, 134.099e6] {
        let e = log
            .entries()
            .iter()
            .filter(|e| (e.centre_hz - f).abs() < 30_000.0 && e.seen_fraction() >= 0.6)
            .max_by_key(|e| e.observations)
            .expect("member");
        assert!(matches!(e.artefact(), Some(Artefact::Comb { .. })), "{:.4} MHz: {e:?}", f / 1e6);
    }
    // 121.169 MHz is not on the comb (52.40 x f0).
    let e = log.entry_at(121.169e6).expect("121.169");
    assert!(!matches!(e.artefact(), Some(Artefact::Comb { .. })), "{e:?}");
}

/// The scanner's own cost per pass (5 chunks of 32768 bins: detection, log,
/// cross-tuning bookkeeping, end of pass) on a real 200-pass airband dump.
/// Measured 9-12 ms per pass in release; a sweep at 20 MS/s takes ~440 ms,
/// so a regression of the size seen on the board (+280 ms per pass) fails
/// this at once. Generous bound: tests may share the CPU.
#[test]
fn airband_replay_cost_per_pass() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../catture/scan5_118_137.dump");
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!("skipped: {} not found", path.display());
        return;
    };
    let (h, recs) = decode(&bytes).expect("dump");
    let t = std::time::Instant::now();
    let sc = replay(h.config(), &recs);
    let ms = t.elapsed().as_secs_f64() * 1e3 / sc.passes_completed().max(1) as f64;
    println!("{ms:.1} ms per pass over {} passes", sc.passes_completed());
    assert!(sc.passes_completed() >= 100);
    assert!(ms < 60.0, "{ms:.1} ms per pass");
}
