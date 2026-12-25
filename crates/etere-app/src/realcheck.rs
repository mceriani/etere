//! Checks on the real recordings in `catture/` (not in the repository: each
//! test is skipped when its file is missing). The recordings are replayed
//! through the receiver chain the DSP thread uses (receiver, spectrum at
//! 30 frames/s, activity tracker, width measurement gated by the tracker) as
//! fast as possible, and compared with the ground truth of the overs.

use std::io::Read;
use std::path::PathBuf;

use etere_dsp::{Mode, Receiver, Spectrum, Window};

use crate::activity::{Activity, Tracker};

fn catture(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../catture").join(name);
    p.is_file().then_some(p)
}

fn meta(p: &std::path::Path) -> (u64, u32, Option<u64>) {
    let text = std::fs::read_to_string(p.with_extension("meta")).unwrap();
    let mut c = 0;
    let mut r = 0;
    let mut v = None;
    for l in text.lines() {
        if let Some((k, x)) = l.split_once('=') {
            match k {
                "centre_hz" => c = x.trim().parse().unwrap(),
                "rate" => r = x.trim().parse().unwrap(),
                "vfo_hz" => v = x.trim().parse::<f64>().ok().map(|f| f.round() as u64),
                _ => {}
            }
        }
    }
    (c, r, v)
}

/// Ground truth: (start, end) of each over, seconds from the file's start.
pub fn read_truth(path: &std::path::Path) -> Vec<(f64, f64)> {
    crate::engine::Truth::parse(&std::fs::read_to_string(path).unwrap_or_default())
}

/// What one replay saw.
pub struct Replay {
    /// (file time s, snapshot) at every slot.
    pub snaps: Vec<(f64, Activity)>,
    pub width: Option<etere_dsp::WidthEstimate>,
    /// Largest width figure (non-provisional) seen during the run: what the
    /// follower ("widen only") would end at.
    pub widest_hz: Option<f32>,
    pub widths: Vec<(f64, f32, f32)>,
    /// FM: deviation of every window the width measurement counted, Hz.
    pub windows: Vec<f32>,
}

/// Replays `secs` seconds of `name` at the VFO `vfo_hz` (the recording's
/// own if `None`), mode `mode` and width `bw`.
pub fn replay(path: &std::path::Path, vfo_hz: Option<f64>, mode: Mode, bw: f32, secs: f64) -> Replay {
    let (centre, rate, vfo) = meta(path);
    let vfo = vfo_hz.unwrap_or(vfo.unwrap_or(centre) as f64);
    let mut rx = Receiver::new(rate);
    rx.set_mode(mode);
    rx.set_bandwidth(bw);
    rx.set_offset(vfo - centre as f64);
    rx.set_width_tracking(crate::autologic::width_kind(mode));
    let mut sp = Spectrum::new(8192, Window::BlackmanHarris);
    let mut frame = Vec::new();
    let mut scratch = Vec::new();
    let mut tr = Tracker::new();
    let mut f = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path).unwrap());
    let block = crate::source::block_bytes(rate);
    let mut buf = vec![0u8; block];
    let mut audio = Vec::new();
    let mut t = 0.0f64;
    let frame_every = rate as f64 / 30.0;
    let mut since_frame = frame_every;
    let mut out = Replay { snaps: Vec::new(), width: None, widest_hz: None, widths: Vec::new(), windows: Vec::new() };
    let off = vfo - centre as f64;
    let mut last_w = 0.0;
    while t < secs {
        if f.read_exact(&mut buf).is_err() {
            break;
        }
        // SAFETY: i8 and u8 have the same layout.
        let iq: &[i8] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const i8, buf.len()) };
        rx.set_width_gate(tr.station_on());
        audio.clear();
        rx.process(iq, &mut audio);
        let n = (iq.len() / 2) as f64;
        let dt = n / rate as f64;
        since_frame += n;
        if since_frame >= frame_every {
            since_frame -= frame_every;
            sp.compute(&iq[..2 * 8192], &mut frame);
            if let Some(c) = crate::snr::channel_measure(&frame, rate as f64, off - bw as f64 / 2.0, off + bw as f64 / 2.0, &mut scratch) {
                tr.frame(c.channel_dbfs, c.noise_dbfs, 1.0 / 30.0);
                let nbw = if matches!(mode, Mode::Usb | Mode::Lsb) { bw as f64 - 100.0 } else { bw as f64 };
                tr.noise_reference(crate::activity::noise_in_channel_dbfs(c.noise_dbfs, rate as f64 / frame.len() as f64, nbw), 1.0 / 30.0);
            }
        }
        if tr.block(rx.signal_level_dbfs(), dt) {
            out.snaps.push((t + dt, tr.snapshot()));
        }
        t += dt;
        if t - last_w >= 0.25 {
            last_w = t;
            if let Some(e) = rx.width_estimate() {
                if !e.provisional {
                    if let Some(r) = e.required_hz {
                        out.widths.push((t, r, e.peak_deviation_hz.unwrap_or(f32::NAN)));
                        out.widest_hz = Some(out.widest_hz.map_or(r, |w: f32| w.max(r)));
                    }
                }
            }
        }
    }
    out.width = rx.width_estimate();
    if let Some(w) = rx.width_measurement() {
        out.windows = w.window_deviations().to_vec();
    }
    out
}

/// Tracker against the truth: per over the detection delay (None: missed),
/// and seconds of activity in the stretches with no over (300 ms after each
/// over end and `OFF_S` excluded).
pub fn score(r: &Replay, truth: &[(f64, f64)]) -> (Vec<Option<f64>>, f64, f64) {
    let mut delays = Vec::new();
    for &(s, e) in truth {
        let d = r.snaps.iter().find(|(t, a)| *t >= s && *t <= e + 0.1 && a.active).map(|(t, a)| (t - a.active_for_s as f64 - s).max(0.0));
        delays.push(d);
    }
    let last = truth.iter().map(|x| x.1).fold(0.0, f64::max);
    let in_over = |t: f64| truth.iter().any(|&(s, e)| t >= s - 0.05 && t <= e + crate::activity::OFF_S + 0.3);
    let mut false_s = 0.0;
    let mut silence = 0.0;
    for (t, a) in &r.snaps {
        if !in_over(*t) {
            if *t > last + 1.0 {
                silence += crate::activity::SLOT_S;
            }
            if a.active {
                false_s += crate::activity::SLOT_S;
            }
        }
    }
    (delays, false_s, silence)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_prova(snr: &str) -> Option<String> {
        run_file(&format!("prova_442_snr{snr}"), &format!("snr{snr}"))
    }

    fn run_file(stem: &str, snr: &str) -> Option<String> {
        let p = catture(&format!("{stem}.iq"))?;
        let truth = read_truth(&p.with_extension("overs.txt"));
        let r = replay(&p, None, Mode::Nfm, 12_500.0, 100.0);
        let (delays, false_s, silence) = score(&r, &truth);
        // Overs shorter than the tracker's ON_S + a slot cannot be seen (the
        // truth's last "over" is 48 ms, cut by the end of the injection).
        let missed = delays.iter().zip(&truth).filter(|(d, o)| d.is_none() && o.1 - o.0 >= 0.4).count();
        let ds: Vec<f64> = delays.iter().flatten().copied().collect();
        let mean = ds.iter().sum::<f64>() / ds.len().max(1) as f64;
        let max = ds.iter().copied().fold(0.0, f64::max);
        let last = r.snaps.last().map(|x| x.1).unwrap_or_default();
        let w = r.width.unwrap_or_default();
        let line = format!(
            "{snr}: overs {} missed {missed}, delay mean {:.0} ms max {:.0} ms, false activity {false_s:.1} s (of which in the final silence: {silence:.1} s observed), noise median {:.1} p90 {:.1} ({:.1} s), station median {:.1} p10 {:.1}, S/R while active {:.1} dB; width now {:?} (dev {:?}, {:.1} s, provisional {}), widest {:?}",
            truth.len(),
            mean * 1e3,
            max * 1e3,
            last.noise_median_dbfs,
            last.noise_p90_dbfs,
            last.noise_s,
            last.station_median_dbfs,
            last.station_p10_dbfs,
            last.snr_active_db,
            w.required_hz,
            w.peak_deviation_hz,
            w.modulated_s,
            w.provisional,
            r.widest_hz
        );
        eprintln!("{line}");
        let first: Vec<String> = r.widths.iter().step_by(8).map(|(t, w, d)| format!("{t:.0}s {w:.0}/{d:.0}")).collect();
        eprintln!("  widths: {}", first.join(" "));
        let wins: Vec<String> = r.windows.iter().map(|d| format!("{d:.0}")).collect();
        eprintln!("  windows: {}", wins.join(" "));
        assert_eq!(missed, 0, "{line}");
        // (strong signals: the 0.5 s OFF time can run past the 0.3 s allowed
        // after an over end, ~20 ms per over at 22 dB)
        assert!(false_s < 1.0, "{line}");
        assert!(max < 0.6, "{line}");
        if let Some(wd) = r.widest_hz {
            assert!((11_000.0..=14_000.0).contains(&wd), "{line}");
        }
        Some(line)
    }

    #[test]
    fn prova_442_snr06() {
        run_prova("06");
    }
    #[test]
    fn prova_442_snr10() {
        run_prova("10");
    }
    #[test]
    fn prova_442_snr16() {
        run_prova("16");
    }
    #[test]
    fn prova_442_snr22() {
        run_prova("22");
    }

    // The same overs modulated with speech: the files that count for the
    // width measurement.
    #[test]
    fn voce_nfm_snr06() {
        run_file("voce_nfm_snr06", "voce06");
    }
    #[test]
    fn voce_nfm_snr10() {
        run_file("voce_nfm_snr10", "voce10");
    }
    #[test]
    fn voce_nfm_snr16() {
        run_file("voce_nfm_snr16", "voce16");
    }
    #[test]
    fn voce_nfm_snr22() {
        run_file("voce_nfm_snr22", "voce22");
    }

    /// The same station weaker is never measured wider.
    #[test]
    fn width_not_wider_when_weaker() {
        for stem in ["prova_442_snr", "voce_nfm_snr"] {
            not_wider(stem);
        }
    }

    fn not_wider(stem: &str) {
        let mut prev: Option<f32> = None;
        for snr in ["22", "16", "10", "06"] {
            let Some(p) = catture(&format!("{stem}{snr}.iq")) else { return };
            let w = replay(&p, None, Mode::Nfm, 12_500.0, 100.0).widest_hz;
            eprintln!("{stem}{snr}: widest {w:?}");
            if let (Some(a), Some(b)) = (prev, w) {
                assert!(b <= a, "snr{snr}: {b} wider than the stronger file's {a}");
            }
            prev = w.or(prev);
        }
    }

    /// The noise-only recordings: no activity at all.
    #[test]
    fn noise_only() {
        for name in ["auto_442634.iq", "auto_161674.iq"] {
            let Some(p) = catture(name) else { continue };
            let r = replay(&p, None, Mode::Nfm, 12_500.0, 100.0);
            let act: f64 = r.snaps.iter().filter(|(_, a)| a.active).count() as f64 * crate::activity::SLOT_S;
            let last = r.snaps.last().map(|x| x.1).unwrap_or_default();
            eprintln!("{name}: active {act:.1} s, onsets {}, noise median {:.1} p90 {:.1} ({:.1} s), floor {:.1}", last.onsets, last.noise_median_dbfs, last.noise_p90_dbfs, last.noise_s, last.floor_dbfs);
            assert_eq!(last.onsets, 0, "{name}");
        }
    }

    /// Noise reference against the detector's level on noise alone: the
    /// noise-only recordings, the first 2 s (before the first over) and the
    /// last 30 s (after the last one) of the speech recordings. Median of
    /// level - reference per stretch, dB.
    #[test]
    fn noise_reference_agrees_with_the_level() {
        let cases: [(&str, Mode, f32, f64, f64); 8] = [
            ("voce_am_cnr10.iq", Mode::Am, 8_330.0, 31.0, 40.0),
            ("auto_442634.iq", Mode::Nfm, 12_500.0, 2.0, 100.0),
            ("auto_161674.iq", Mode::Nfm, 12_500.0, 2.0, 100.0),
            ("voce_nfm_snr16.iq", Mode::Nfm, 12_500.0, 0.5, 1.9),
            ("voce_nfm_snr16.iq", Mode::Nfm, 12_500.0, 71.0, 100.0),
            ("voce_nfm_snr06.iq", Mode::Nfm, 12_500.0, 71.0, 100.0),
            ("voce_am_cnr10.iq", Mode::Am, 8_330.0, 0.5, 1.9),
            ("a_122100_c121850_8M.iq", Mode::Am, 8_330.0, 2.0, 40.0),
        ];
        let mut worst = 0.0f32;
        for (name, mode, bw, a, b) in cases {
            let Some(p) = catture(name) else { continue };
            let r = replay(&p, None, mode, bw, b);
            let mut d: Vec<f32> = r
                .snaps
                .iter()
                .filter(|(t, s)| *t >= a && *t <= b && s.noise_ref_dbfs.is_finite() && s.level_dbfs.is_finite())
                .map(|(_, s)| s.level_dbfs - s.noise_ref_dbfs)
                .collect();
            d.sort_by(f32::total_cmp);
            if d.is_empty() {
                continue;
            }
            let q = |p: f64| d[((d.len() - 1) as f64 * p).round() as usize];
            let act = r.snaps.iter().filter(|(t, s)| *t >= a && *t <= b && s.active).count() as f64 * crate::activity::SLOT_S;
            eprintln!(
                "{name} {a:.1}-{b:.1} s ({mode:?} {bw:.0} Hz): level - reference median {:+.2} dB (p10 {:+.2}, p90 {:+.2}, {} slots), active {act:.1} s",
                q(0.5),
                q(0.1),
                q(0.9),
                d.len()
            );
            worst = worst.max(q(0.5).abs());
        }
        // The recordings differ by ~2.3 dB among themselves (the noise is
        // not flat across the band): the calibration sits in the middle.
        assert!(worst <= 1.5, "level and noise reference differ by {worst:.2} dB");
    }

    /// Stations that never stop (one over the whole recording): the tracker
    /// sees them as active and the history's noise is flagged as a station
    /// (over the reference by `OCCUPIED_DB`).
    #[test]
    fn continuous_stations_are_active() {
        for (name, mode, bw, secs) in [
            ("cont_nfm_snrm3.iq", Mode::Nfm, 12_500.0f32, 60.0),
            ("cont_nfm_snrm1.iq", Mode::Nfm, 12_500.0, 60.0),
            ("cont_am_cnrm3.iq", Mode::Am, 8_330.0, 40.0),
            ("cont_nfm_snr04.iq", Mode::Nfm, 12_500.0, 60.0),
            ("cont_nfm_snr06.iq", Mode::Nfm, 12_500.0, 60.0),
            ("cont_nfm_snr10.iq", Mode::Nfm, 12_500.0, 60.0),
            ("cont_am_cnr04.iq", Mode::Am, 8_330.0, 40.0),
            ("cont_am_cnr06.iq", Mode::Am, 8_330.0, 40.0),
            ("cont_am_cnr10.iq", Mode::Am, 8_330.0, 40.0),
        ] {
            let Some(p) = catture(name) else { continue };
            let r = replay(&p, None, mode, bw, secs);
            let after = |t: f64| r.snaps.iter().filter(move |(x, _)| *x >= t);
            let n = after(3.0).count().max(1) as f64;
            let act = after(3.0).filter(|(_, s)| s.active).count() as f64 / n;
            let last = r.snaps.last().map(|x| x.1).unwrap_or_default();
            eprintln!(
                "{name}: active {:.0} % after 3 s, level {:.1} reference {:.1} ({:+.1} dB), floor {:.1}, noise median {:.1} ({:.1} s), station p10 {:.1}",
                act * 100.0,
                last.level_dbfs,
                last.noise_ref_dbfs,
                last.level_dbfs - last.noise_ref_dbfs,
                last.floor_dbfs,
                last.noise_median_dbfs,
                last.noise_s,
                last.station_p10_dbfs
            );
            // The extra weak files (generator -3 / -1 dB) are reported only.
            if !name.contains("snrm") && !name.contains("cnrm") {
                assert!(act >= 0.95, "{name}: active {:.0} %", act * 100.0);
            }
        }
    }
}
