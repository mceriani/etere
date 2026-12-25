//! Classifier verdicts on a weak narrow FM signal (speech, 1.5 kHz
//! deviation: strong residual carrier) for different input rates, VFO
//! offsets from the hardware centre, with and without strong wide DAB-like
//! neighbours a few hundred kHz to MHz above, and with a start that follows
//! an amplifier switch (a burst of stronger noise and signal, as the stale
//! blocks of the trial before the classifier starts).
//!
//! `classify_geometry [--snr 6,10,20] [--seeds 3]`

use etere_dsp::synth::{generate_mixture, Audio, DigitalKind, DigitalSpec, Modulation, ModulatedSpec, Part};
use etere_dsp::{Classifier, ClassifierState, SignalKind};
use std::collections::BTreeMap;

fn run(rate: f64, vfo: f64, snr_db: f64, dab: bool, amp_burst: bool, quick: bool, seed: u64) -> Option<(SignalKind, f32)> {
    let sigma = 2.0 / 128.0;
    let noise_chan = 2.0 * sigma * sigma * 12_500.0 / rate;
    let p = noise_chan * 10f64.powf(snr_db / 10.0);
    let mut parts = vec![Part::Modulated(ModulatedSpec {
        sample_rate: rate,
        offset_hz: vfo,
        power: p,
        modulation: Modulation::Fm { deviation_hz: 1_500.0 },
        audio: Audio::Speech,
        noise_rms: 0.0,
        seed,
    })];
    if dab {
        // DAB blocks at 174.928 / 176.640 MHz with the channel at 173.761:
        // +1.167 and +2.879 MHz; ~1.5 MHz wide, ~35 dB over the noise per Hz.
        for (k, df) in [1_167_000.0, 2_879_000.0].into_iter().enumerate() {
            let f = vfo + df;
            if f.abs() < 0.45 * rate {
                parts.push(Part::Digital(DigitalSpec {
                    sample_rate: rate,
                    offset_hz: f,
                    power: 2.0 * sigma * sigma * 1.5e6 / rate * 10f64.powf(3.5),
                    kind: DigitalKind::Qpsk,
                    symbol_rate: 1.2e6,
                    rolloff: 0.25,
                    noise_rms: 0.0,
                    seed: seed + 11 + k as u64,
                }));
            }
        }
    }
    let secs = if quick { 0.6 } else { 2.5 };
    let n = (secs * rate) as usize;
    let mut iq = generate_mixture(rate, &parts, sigma, seed, n);
    if amp_burst {
        // First 60 ms with ~11 dB more gain (amplifier still on in the blocks
        // already queued), clipped as the converter would.
        let m = (0.06 * rate) as usize * 2;
        for v in &mut iq[..m] {
            *v = ((*v as f64) * 3.5).round().clamp(-127.0, 127.0) as i8;
        }
    }
    let mut c = if quick { Classifier::quick(rate as u32, vfo, None, 0.5) } else { Classifier::new(rate as u32, vfo, None) };
    for b in iq.chunks(262_144) {
        if let ClassifierState::Done(r) = c.push(b) {
            return Some((r.kind, r.confidence));
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let snrs: Vec<f64> = args.iter().position(|a| a == "--snr").map(|i| args[i + 1].split(',').map(|v| v.parse().unwrap()).collect()).unwrap_or(vec![6.0, 10.0, 20.0]);
    let seeds: u64 = args.iter().position(|a| a == "--seeds").map(|i| args[i + 1].parse().unwrap()).unwrap_or(3);
    let rates = [8e6, 10e6, 12.5e6, 15e6, 20e6];
    let vfos: [f64; 5] = [-250_000.0, -1_388_684.0, 1_000_000.0, -3_000_000.0, 4_000_000.0];
    for &quick in &[false, true] {
        for &(dab, burst) in &[(false, false), (true, false), (false, true)] {
            for &snr in &snrs {
                let mut t: BTreeMap<String, usize> = BTreeMap::new();
                let mut total = 0;
                let mut bad = Vec::new();
                let jobs: Vec<(f64, f64, u64)> = rates
                    .iter()
                    .flat_map(|&r| vfos.iter().filter(move |&&v| v.abs() < 0.4 * r).flat_map(move |&v| (0..seeds).map(move |s| (r, v, s))))
                    .collect();
                type Res = ((f64, f64, u64), Option<(SignalKind, f32)>);
                let res: Vec<Res> = std::thread::scope(|sc| {
                    let hs: Vec<_> = jobs.chunks(jobs.len().div_ceil(2)).map(|ch| sc.spawn(move || ch.iter().map(|&(r, v, s)| ((r, v, s), run(r, v, snr, dab, burst, quick, 100 + s))).collect::<Vec<_>>())).collect();
                    hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
                });
                for ((r, v, s), x) in res {
                    let l = match x {
                        None => "-".to_string(),
                        Some((k, c)) => {
                            let wrong = !matches!(k, SignalKind::Nfm | SignalKind::Unknown | SignalKind::NoSignal | SignalKind::Carrier);
                            if wrong && c >= 0.5 {
                                bad.push(format!("{:.1}MS/s vfo {:+.0} seed {s}: {k:?} {c:.2}", r / 1e6, v));
                            }
                            format!("{k:?}{}", if wrong && c >= 0.9 { "!!" } else if wrong && c >= 0.5 { "!" } else { "" })
                        }
                    };
                    *t.entry(l).or_default() += 1;
                    total += 1;
                }
                let line: Vec<String> = t.iter().map(|(k, v)| format!("{k} {:.0}%", 100.0 * *v as f64 / total as f64)).collect();
                println!(
                    "{} dab {dab} amp-burst {burst} snr {snr:>2}: {}",
                    if quick { "quick " } else { "stream" },
                    line.join(", ")
                );
                for b in bad {
                    println!("      {b}");
                }
            }
        }
    }
}
