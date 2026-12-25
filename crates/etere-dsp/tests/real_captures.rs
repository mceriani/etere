//! Replays of real HackRF captures (`etere --capture-iq`, `--scan-dump`).
//! The captures live in `catture/` at the workspace root and are not in the
//! repository: every test here skips (passes, with a note) when its file is
//! missing.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use etere_dsp::classify::{Classifier, ClassifierState, SignalKind};
use etere_dsp::Mode;

fn catture(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../catture").join(name);
    if p.exists() {
        Some(p)
    } else {
        println!("SKIP: {} not found", p.display());
        None
    }
}

struct Capture {
    path: PathBuf,
    centre_hz: f64,
    rate: u32,
}

fn capture(name: &str) -> Option<Capture> {
    let path = catture(name)?;
    let meta = std::fs::read_to_string(path.with_extension("meta")).ok()?;
    let get = |k: &str| meta.lines().find_map(|l| l.strip_prefix(&format!("{k}="))).map(|v| v.to_string());
    Some(Capture { centre_hz: get("centre_hz")?.parse().ok()?, rate: get("rate")?.parse().ok()?, path })
}

/// Streams `secs` seconds from `from_s` in 256 KiB blocks; `f` gets the block
/// and the signal time of its start, and returns false to stop.
fn stream(c: &Capture, from_s: f64, secs: f64, mut f: impl FnMut(&[i8], f64) -> bool) {
    let mut file = std::fs::File::open(&c.path).unwrap();
    file.seek(SeekFrom::Start((from_s * c.rate as f64) as u64 * 2)).unwrap();
    let total = (secs * c.rate as f64 * 2.0) as u64;
    let mut buf = vec![0u8; 262_144];
    let mut done = 0u64;
    while done < total {
        let want = 262_144.min((total - done) as usize);
        let n = file.read(&mut buf[..want]).unwrap();
        if n == 0 {
            break;
        }
        let iq: Vec<i8> = buf[..n & !1].iter().map(|&b| b as i8).collect();
        let t = from_s + done as f64 / 2.0 / c.rate as f64;
        done += n as u64;
        if !f(&iq, t) {
            break;
        }
    }
}

/// Runs the streaming classifier; returns (collection cycles, Done time and kind).
fn run(c: &Capture, vfo: f64, width: f64, from_s: f64, secs: f64) -> (u32, Option<(f64, SignalKind)>) {
    let mut cl = Classifier::new(c.rate, vfo - c.centre_hz, Some(Mode::Am));
    cl.set_channel_width(width);
    let (mut cycles, mut was) = (0, false);
    let mut done = None;
    stream(c, from_s, secs, |iq, t| {
        let st = cl.push(iq);
        let coll = matches!(st, ClassifierState::Collecting { .. });
        if coll && !was {
            cycles += 1;
        }
        was = coll;
        if let ClassifierState::Done(r) = st {
            done = Some((t + iq.len() as f64 / 2.0 / c.rate as f64, r.kind));
            return false;
        }
        true
    });
    (cycles, done)
}

/// Item 1 (board, 122.1 MHz, nobody transmitting, 60 s): at most one
/// collection cycle, no result.
#[test]
fn empty_channel_122_1_settles() {
    let Some(c) = capture("a_122100_c121850_8M.iq") else { return };
    let (cycles, done) = run(&c, 122_100_000.0, 8_330.0, 0.0, 60.0);
    println!("122.1 MHz, 60 s: {cycles} collection cycles, result {done:?}");
    assert!(cycles <= 1, "{cycles} collection cycles");
    assert!(done.is_none(), "finished on an empty channel: {done:?}");
}

/// Item 1 (board, real ATC traffic): Done(Am) within ~1.5 s of the carrier
/// onset (onsets measured from the channel level of the same capture).
#[test]
fn real_transmissions_are_classified_am() {
    let Some(c) = capture("b_c124400_8M.iq") else { return };
    for (vfo, from, onset) in [(126_300_000.0, 70.0, 73.81), (126_300_000.0, 20.0, 25.02), (125_625_000.0, 27.0, 31.51)] {
        let (cycles, done) = run(&c, vfo, 8_330.0, from, 14.0);
        println!("{:.3} MHz from {from} s (onset {onset} s): {cycles} cycles, result {done:?}", vfo / 1e6);
        let (t, kind) = done.expect("no result");
        assert_eq!(kind, SignalKind::Am);
        assert!(t - onset <= 1.6, "result {:.2} s after the onset", t - onset);
    }
}

/// Round 6: the classifier on real transmissions made weaker (same converter
/// noise, lower channel S/N: `synth::weaken_to_snr`). At any S/N, a wrong
/// kind with confidence >= 0.5 at most ~1 % of the verdicts, and never with
/// confidence >= 0.9 (the app's bar for an implausible kind): where the
/// evidence is not enough the verdict is Unknown. Streaming and quick (0.5 s)
/// classifier, VFO on the signal and off by 1.5 and 3 kHz.
#[test]
fn weak_real_signals_never_flip_kind() {
    use etere_dsp::synth::{measure_channel, weaken_to_snr};
    type Src = (&'static str, f64, SignalKind, f64, &'static [(f64, f64)]);
    let sources: [Src; 4] = [
        ("d_173761_c173500_8M.iq", 173.761_316e6, SignalKind::Nfm, 12_500.0, &[(0.5, 0.5), (5.0, 5.0), (12.7, 12.7), (16.5, 16.5)]),
        // Round 9: clear NFM speech in the busy 170-175 MHz capture.
        ("e_c172500_8M.iq", 172.7173e6, SignalKind::Nfm, 12_500.0, &[(47.5, 48.0), (49.0, 49.5)]),
        ("b_c124400_8M.iq", 126.3e6, SignalKind::Am, 8_330.0, &[(72.8, 73.9), (79.4, 80.5)]),
        ("b_c124400_8M.iq", 125.625e6, SignalKind::Am, 8_330.0, &[(30.5, 31.6)]),
    ];
    let (mut total, mut wrong, mut sure_wrong) = (0usize, 0usize, Vec::new());
    for (name, vfo, expect, chan, windows) in sources {
        let Some(c) = capture(name) else { continue };
        let base = vfo - c.centre_hz;
        for &(t0, ts) in windows {
            for quick in [false, true] {
                let start = if quick { ts } else { t0 };
                let secs = if quick { 0.6 } else { 2.6 };
                let mut x = Vec::new();
                stream(&c, start, secs, |b, _| {
                    x.extend_from_slice(b);
                    true
                });
                let from = (((ts - start) * c.rate as f64) as usize * 2).min(x.len() - 140_000);
                let m = measure_channel(&x[from..], c.rate as f64, base, chan);
                for snr in [3.0, 5.0, 7.0, 9.0, 13.0] {
                    for off in [0.0, -1_500.0, 3_000.0] {
                        let (y, _) = weaken_to_snr(&x, &m, chan, snr, (t0 * 10.0) as u64 + snr as u64 * 7 + off as u64);
                        let mut cl = if quick { Classifier::quick(c.rate, base + off, None, 0.5) } else { Classifier::new(c.rate, base + off, None) };
                        let r = y.chunks(262_144).find_map(|b| match cl.push(b) {
                            ClassifierState::Done(r) => Some(r),
                            _ => None,
                        });
                        total += 1;
                        if let Some(r) = r {
                            let bad = r.kind != expect && r.kind.mode().is_some();
                            if bad && r.confidence >= 0.5 {
                                wrong += 1;
                            }
                            if bad && r.confidence >= 0.9 {
                                sure_wrong.push(format!("{name} {vfo} t {start} snr {snr} off {off} quick {quick}: {:?} {:.2}", r.kind, r.confidence));
                            }
                        }
                    }
                }
            }
        }
    }
    if total == 0 {
        return;
    }
    println!("{total} verdicts, {wrong} confident wrong kinds");
    assert!(sure_wrong.is_empty(), "{sure_wrong:#?}");
    assert!(wrong as f64 <= 0.01 * total as f64 + 1.0, "{wrong} of {total}");
}

/// Width changed in the middle of real speech: no click (largest step within
/// 20 ms of a change at most twice the largest in the surrounding second);
/// NFM loudness independent of the width (< 0.3 dB between 10 and 14.5 kHz);
/// AM within 0.5 dB between 6 and 10 kHz (the AGC follows the carrier; a
/// wider filter only adds noise in the audio band).
#[test]
fn width_steps_on_real_speech() {
    use etere_dsp::{Mode, Receiver, AUDIO_RATE};
    type Case = (&'static str, f64, Mode, f64, f64, f32, &'static [(f64, f32)], f32);
    let cases: [Case; 2] = [
        ("d_173761_c173500_8M.iq", 173.761_316e6, Mode::Nfm, 11.2, 4.5, 10_000.0, &[(1.0, 12_000.0), (2.5, 14_500.0), (3.5, 10_000.0)], 0.3),
        ("b_c124400_8M.iq", 126.3e6, Mode::Am, 73.9, 3.6, 6_000.0, &[(1.2, 8_330.0), (2.4, 10_000.0)], 0.5),
    ];
    for (name, vfo, mode, from, secs, w0, steps, max_db) in cases {
        let Some(c) = capture(name) else { continue };
        let render = |steps: &[(f64, f32)], w0: f32| {
            let mut rx = Receiver::new(c.rate);
            rx.set_mode(mode);
            rx.set_offset(vfo - c.centre_hz);
            rx.set_bandwidth(w0);
            let (mut audio, mut marks, mut next) = (Vec::new(), Vec::new(), 0);
            let mut x = Vec::new();
            stream(&c, from, secs, |b, _| {
                x.extend_from_slice(b);
                true
            });
            for (k, b) in x.chunks(8_192).enumerate() {
                let t = (k * 4_096) as f64 / c.rate as f64;
                while next < steps.len() && t >= steps[next].0 {
                    rx.set_bandwidth(steps[next].1);
                    marks.push(audio.len());
                    next += 1;
                }
                rx.process(b, &mut audio);
            }
            (audio, marks)
        };
        let (a, marks) = render(steps, w0);
        let sr = AUDIO_RATE as usize;
        let step = |f: usize, t: usize| (f.max(1)..t.min(a.len())).map(|i| (a[i] - a[i - 1]).abs()).fold(0f32, f32::max);
        for &i in &marks {
            let at = step(i, i + sr / 50);
            let around = step(i.saturating_sub(sr / 2), i).max(step(i + sr / 50, i + sr / 2));
            println!("{name}: change at {:.2} s: {at:.4} vs {around:.4}", i as f64 / sr as f64);
            assert!(at <= 2.0 * around, "{name}: click {at} vs {around}");
        }
        // Speech level: 300-3000 Hz (one-pole high-pass, two one-pole
        // low-passes): above 3 kHz there is only the noise a wider filter
        // legitimately lets through.
        let lvl = |w: f32| {
            let (a, _) = render(&[], w);
            let (hp, lp) = ((-2.0 * std::f32::consts::PI * 300.0 / 48_000.0).exp(), 1.0 - (-2.0 * std::f32::consts::PI * 3_000.0 / 48_000.0).exp());
            let (mut x1, mut y1, mut l1, mut l2) = (0f32, 0f32, 0f32, 0f32);
            let b: Vec<f32> = a
                .iter()
                .map(|&x| {
                    y1 = hp * (y1 + x - x1);
                    x1 = x;
                    l1 += lp * (y1 - l1);
                    l2 += lp * (l1 - l2);
                    l2
                })
                .collect();
            let t = &b[sr / 2..];
            10.0 * (t.iter().map(|v| v * v).sum::<f32>() / t.len() as f32).log10()
        };
        let widths: Vec<f32> = std::iter::once(w0).chain(steps.iter().map(|s| s.1)).collect();
        let l: Vec<f32> = widths.iter().map(|&w| lvl(w)).collect();
        let spread = l.iter().cloned().fold(f32::MIN, f32::max) - l.iter().cloned().fold(f32::MAX, f32::min);
        println!("{name}: levels {l:?} dB over widths {widths:?}");
        assert!(spread < max_db, "{name}: level spread {spread:.2} dB");
    }
}

/// Runs streaming classifiers at several VFOs over one stretch of a capture
/// (read once, two threads), restarting each after every verdict; returns
/// every verdict per VFO with its signal time.
fn all_verdicts(c: &Capture, vfos: &[f64], width: f64, hint: Option<Mode>, from_s: f64, secs: f64) -> Vec<Vec<(f64, etere_dsp::classify::Classification)>> {
    let halves: Vec<&[f64]> = vfos.chunks(vfos.len().div_ceil(2).max(1)).collect();
    std::thread::scope(|sc| {
        let hs: Vec<_> = halves
            .iter()
            .map(|group| {
                sc.spawn(move || {
                    let make = |v: f64| {
                        let mut cl = Classifier::new(c.rate, v - c.centre_hz, hint);
                        cl.set_channel_width(width);
                        cl
                    };
                    let mut cls: Vec<Classifier> = group.iter().map(|&v| make(v)).collect();
                    let mut out = vec![Vec::new(); group.len()];
                    stream(c, from_s, secs, |iq, t| {
                        for (i, cl) in cls.iter_mut().enumerate() {
                            if let ClassifierState::Done(r) = cl.push(iq) {
                                out[i].push((t, r));
                                *cl = make(group[i]);
                            }
                        }
                        true
                    });
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// Round 9 (board, 170-175 MHz, NFM band, 90 s at 12:38 with the band
/// busy): at the stations of the scan and at the VFOs where Auto chose AM,
/// the classifier never says AM or SSB; a keyed carrier with its
/// sub-audible tone, a bare carrier whose envelope varies, a line of a tone
/// comb are not AM. Only the emission at the VFO is classified: a centre
/// never moves the VFO by more than half a 12.5 kHz channel (neighbours
/// 172.6114 / 172.6239 and 173.4119 / 173.4235 transmit together). Clear
/// speech (172.7173 MHz, 22 dB) is NFM.
#[test]
fn nfm_band_capture_is_never_am() {
    let Some(c) = capture("e_c172500_8M.iq") else { return };
    let vfos = [
        170.0110, 170.0360, 170.0861, 170.0995, 170.4739, 171.8994, 171.9366, 171.9739, 172.0496, 172.2488, 172.2736, 172.2989, 172.6114, 172.6239,
        172.6987, 172.7173, 172.7612, 172.8113, 172.8241, 172.8738, 173.1860, 173.4119, 173.4235, 173.4613, 173.5239, 173.5303, 173.6115, 173.6237,
        173.8739, 173.8977,
    ];
    let vfos: Vec<f64> = vfos.iter().map(|f| f * 1e6).collect();
    let all = all_verdicts(&c, &vfos, 12_500.0, Some(Mode::Nfm), 0.0, 90.0);
    let mut bad = Vec::new();
    for (v, rs) in vfos.iter().zip(&all) {
        for (t, r) in rs {
            println!("{:.4} t {t:5.1}: {:?} conf {:.2} centre {:?}", v / 1e6, r.kind, r.confidence, r.centre_offset_hz.map(|c| c.round()));
            if matches!(r.kind, SignalKind::Am | SignalKind::Usb | SignalKind::Lsb) {
                bad.push(format!("{:.4} t {t:.1}: {:?} {:.2}", v / 1e6, r.kind, r.confidence));
            }
            if r.centre_offset_hz.is_some_and(|c| c.abs() > 6_250.0) {
                bad.push(format!("{:.4} t {t:.1}: centre {:?}", v / 1e6, r.centre_offset_hz));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
    let speech = &all[vfos.iter().position(|&v| (v - 172.7173e6).abs() < 1.0).unwrap()];
    let nfm = speech.iter().filter(|(_, r)| r.kind == SignalKind::Nfm).count();
    assert!(nfm * 10 >= speech.len() * 9 && !speech.is_empty(), "172.7173: {nfm} NFM of {}", speech.len());
}

/// Round 9: with the VFO on an empty channel beside a transmitting station
/// (board capture d: 173.761 MHz speaking, 173.7488 and 173.7738 MHz empty),
/// Auto never retunes a whole channel onto the neighbour: no verdict there.
#[test]
fn empty_channel_beside_a_station_has_no_verdict() {
    let Some(c) = capture("d_173761_c173500_8M.iq") else { return };
    let vfos = [173.7488e6, 173.7738e6];
    let all = all_verdicts(&c, &vfos, 12_500.0, Some(Mode::Nfm), 0.0, 20.0);
    for (v, rs) in vfos.iter().zip(&all) {
        for (t, r) in rs {
            println!("{:.4} t {t:5.1}: {:?} conf {:.2} centre {:?}", v / 1e6, r.kind, r.confidence, r.centre_offset_hz);
            assert!(r.centre_offset_hz.is_none_or(|c| c.abs() <= 6_250.0), "{:.4}: {r:?}", v / 1e6);
        }
    }
}

/// Round 9-bis: where the band says AM (plausible set with Am, as the app
/// passes it for the airband), weak AM voice is AM again; with no set (or
/// an NFM set) the strict round-9 evidence applies and the same weakened
/// windows are never AM nor any other analog kind with confidence.
#[test]
fn weak_airband_am_is_am_where_the_band_says_so() {
    use etere_dsp::synth::{measure_channel, weaken_to_snr};
    let Some(c) = capture("b_c124400_8M.iq") else { return };
    let base = 126.3e6 - c.centre_hz;
    let (t0, ts) = (72.8, 73.9);
    let mut x = Vec::new();
    stream(&c, t0, 2.6, |b, _| {
        x.extend_from_slice(b);
        true
    });
    let from = ((ts - t0) * c.rate as f64) as usize * 2;
    let m = measure_channel(&x[from..], c.rate as f64, base, 8_330.0);
    let (mut am_band, mut am_strict, mut n) = (0, 0, 0);
    for snr in [7.0, 9.0, 11.0, 13.0] {
        let (y, _) = weaken_to_snr(&x, &m, 8_330.0, snr, snr as u64 + 3);
        for set in [true, false] {
            let mut cl = Classifier::new(c.rate, base, Some(Mode::Am));
            if set {
                cl.set_plausible(&[SignalKind::Am, SignalKind::Digital, SignalKind::Carrier]);
            }
            let r = y.chunks(262_144).find_map(|b| match cl.push(b) {
                ClassifierState::Done(r) => Some(r),
                _ => None,
            });
            println!("snr {snr} set {set}: {:?}", r.map(|r| (r.kind, r.confidence)));
            if let Some(r) = r {
                if set && r.kind == SignalKind::Am {
                    am_band += 1;
                }
                if !set && r.kind == SignalKind::Am {
                    am_strict += 1;
                }
                assert!(!(r.kind.mode().is_some() && r.kind != SignalKind::Am && r.confidence >= 0.5), "{r:?}");
            }
        }
        n += 1;
    }
    assert_eq!(am_band, n, "airband set: AM in every weakened window");
    assert_eq!(am_strict, 0, "no set: weak AM is not claimed");
}
