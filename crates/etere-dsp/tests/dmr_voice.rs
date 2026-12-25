//! DMR voice in the scan's identification: a snapshot proves a voice sync
//! (burst A, its superframe's EMBs reading the colour code) only on voice;
//! data and signalling alone never give it. Synthetic bursts always run; the
//! reference recording is used when it is on this machine.

use etere_dsp::fsk4::Fsk4Detector;
use etere_dsp::ident::{Ident, Snap, Tally, DMR_VOICE_FLAG};
use etere_dsp::snapshot::{Snapshotter, Target};
use etere_dsp::synth::{generate_fsk4, power_for_snr, Fsk4Frames, Fsk4Spec};
use etere_dsp::{Complex32, Ddc, Mode};

const FS: f64 = 500_000.0;
const NOISE: f64 = 0.03;

fn window(frames: Fsk4Frames, start: usize, secs: f64, snr: f64, seed: u64) -> Vec<Complex32> {
    let mut s = Fsk4Spec::new(FS, 0.0, power_for_snr(NOISE, FS, 12_500.0, snr), frames, seed);
    s.start_symbol = start;
    s.noise_rms = NOISE;
    let iq = generate_fsk4(&s, (FS * secs) as usize);
    iq.chunks(2).map(|p| Complex32::new(p[0] as f32 / 128.0, p[1] as f32 / 128.0)).collect()
}

fn target() -> Target {
    Target { id: 0, freq_hz: 0.0, width_hz: 12_500.0, hint: Some(Mode::Nfm), channel_hz: 12_500.0, plausible: vec![] }
}

/// A voice superframe (repeater with idle data on the other slot, or a
/// mobile) proves voice, with the colour code; the snapshot carries the flag.
#[test]
fn voice_superframes_give_voice() {
    let mut det = Fsk4Detector::new(FS);
    let mut snap = Snapshotter::new(20_000_000);
    assert_eq!(snap.output_rate(), FS);
    for (frames, cc) in [(Fsk4Frames::DmrBs { cc: 7 }, 7u8), (Fsk4Frames::DmrMs { cc: 3 }, 3)] {
        for k in 0..6 {
            // 0.4 s: more than one 360 ms superframe, wherever it starts.
            let x = window(frames, 1 + k * 211, 0.4, 25.0, 11 + k as u64);
            let d = det.detect(&x).expect("DMR found");
            assert_eq!(d.colour_code, Some(cc), "{frames:?} {k}");
            assert!(d.voice, "{frames:?} {k}: {d:?}");
            let o = snap.analyse_baseband(&x, &target());
            assert_eq!(o.snap.ident, Ident::Dmr, "{frames:?} {k}");
            assert_ne!(o.snap.extra & DMR_VOICE_FLAG, 0, "{frames:?} {k}");
            assert_eq!(o.snap.extra & 0x1F, cc as u16 + 1);
        }
    }
}

/// Data and signalling bursts only: never voice, in either spectral sense,
/// at any S/N, while the colour code is still read.
#[test]
fn data_bursts_never_give_voice() {
    let mut det = Fsk4Detector::new(FS);
    let mut snap = Snapshotter::new(20_000_000);
    let mut found = 0;
    for snr in [12.0, 18.0, 30.0] {
        for k in 0..20 {
            let x = window(Fsk4Frames::DmrBsData { cc: 5 }, k * 97, 0.25, snr, 100 + k as u64);
            for x in [x.clone(), x.iter().map(|z| z.conj()).collect::<Vec<_>>()] {
                if let Some(d) = det.detect(&x) {
                    found += 1;
                    assert!(!d.voice, "{snr} dB {k}: {d:?}");
                }
                let o = snap.analyse_baseband(&x, &target());
                assert_eq!(o.snap.extra & DMR_VOICE_FLAG, 0, "{snr} dB {k}: {:?}", o.snap);
            }
        }
    }
    assert!(found >= 60, "DMR found in {found} windows of 120");
}

/// The row keeps "voice" once seen, whatever its later observations; the
/// colour code shown is unchanged by the flag.
#[test]
fn a_row_keeps_voice() {
    let dmr = |extra| Snap { ident: Ident::Dmr, confidence: 95, extra };
    let mut t = Tally::default();
    t.add(dmr(13));
    assert!(!t.dmr_voice());
    t.add(dmr(13 | DMR_VOICE_FLAG));
    assert!(t.dmr_voice());
    for _ in 0..10 {
        t.add(dmr(13));
        t.add(Snap { ident: Ident::None, confidence: 0, extra: 0 });
    }
    assert!(t.dmr_voice());
    assert_eq!(t.settled().map(|s| s.extra & 0x1F), Some(13));
    // Merged with a tally that never saw voice (and has more results).
    let mut other = Tally::default();
    for _ in 0..20 {
        other.add(dmr(13));
    }
    let mut m = t;
    m.merge(&other);
    assert!(m.dmr_voice());
    other.merge(&t);
    assert!(other.dmr_voice());
    // Data only: no voice; the representative extra has no flag.
    let mut d = Tally::default();
    d.add(dmr(4));
    d.add(dmr(4));
    assert!(!d.dmr_voice());
    let mut v = Tally::default();
    v.add(dmr(4 | DMR_VOICE_FLAG));
    v.add(dmr(4));
    assert_eq!(v.settled().map(|s| s.extra), Some(4));
}

/// The reference recording (2 MS/s, centre 172.8 MHz), when present:
/// 0.25 s windows on the voice channel during its calls give voice; the
/// data channel never does, nor the voice channel's data-only stretch.
#[test]
fn reference_recording() {
    use std::io::{Read, Seek, SeekFrom};
    const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/vhf_172.8_2M.iq");
    let Ok(mut f) = std::fs::File::open(PATH) else {
        eprintln!("{PATH} missing: test skipped");
        return;
    };
    let rate = 2e6;
    let mut snap = Snapshotter::new(20_000_000);
    let out = snap.output_rate();
    let mut read = |vfo_mhz: f64, t: f64, secs: f64| -> Vec<Complex32> {
        f.seek(SeekFrom::Start((t * rate) as u64 * 2)).unwrap();
        let mut b = vec![0u8; (secs * rate) as usize * 2];
        f.read_exact(&mut b).unwrap();
        let iq: Vec<i8> = b.into_iter().map(|v| v as i8).collect();
        let mut ddc = Ddc::new(rate, out, vfo_mhz * 1e6 - 172.8e6);
        assert_eq!(ddc.output_rate(), out);
        let mut x = Vec::new();
        ddc.process(&iq, &mut x);
        x
    };
    let mut classify = |x: &[Complex32]| snap.analyse_baseband(x, &target()).snap;
    // Voice calls on 172.71759 (decoded voice at 0.1-7.7, 9.4-13.0,
    // 14.6-18.6 s): every 0.5 s.
    let (mut voice, mut dmr) = (0, 0);
    for &(a, b) in &[(0.5, 7.5), (9.6, 12.8), (14.8, 18.4)] {
        let mut t = a;
        while t < b {
            let s = classify(&read(172.71759, t, 0.25));
            if s.ident == Ident::Dmr {
                dmr += 1;
                if s.extra & DMR_VOICE_FLAG != 0 {
                    voice += 1;
                    assert_eq!(s.extra & 0x1F, 13, "CC 12");
                }
            }
            t += 0.5;
        }
    }
    eprintln!("calls at 172.71759: DMR in {dmr} windows, voice in {voice}");
    assert!(voice * 2 >= dmr && dmr >= 20, "voice {voice} of {dmr}");
    // Data and signalling only: the voice channel at 22-29 s, and the data
    // channel 172.69836 over the whole recording.
    let mut dmr_data = 0;
    let mut t = 22.0;
    while t < 29.0 {
        let s = classify(&read(172.71759, t, 0.25));
        dmr_data += (s.ident == Ident::Dmr) as u32;
        assert_eq!(s.extra & DMR_VOICE_FLAG, 0, "172.71759 a {t} s: {s:?}");
        t += 0.25;
    }
    let mut t = 0.0;
    while t < 239.5 {
        let s = classify(&read(172.69836, t, 0.25));
        dmr_data += (s.ident == Ident::Dmr) as u32;
        assert_eq!(s.extra & DMR_VOICE_FLAG, 0, "172.69836 a {t} s: {s:?}");
        t += 0.25;
    }
    eprintln!("data only: DMR in {dmr_data} windows, never voice");
    assert!(dmr_data > 0);
}
