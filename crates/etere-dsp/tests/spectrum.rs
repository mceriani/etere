use etere_dsp::spectrum::{reduce_max, Spectrum, Window};
use etere_dsp::synth::{generate, Modulation, SignalSpec};

fn tone(fs: f64, f: f64, amp: f64, n: usize) -> Vec<i8> {
    generate(
        &SignalSpec {
            sample_rate: fs,
            offset_hz: f,
            amplitude: amp,
            modulation: Modulation::None,
            noise_rms: 0.0,
            ..SignalSpec::default()
        },
        n,
    )
}

#[test]
fn peak_in_right_bin_and_full_scale_reads_0_dbfs() {
    let fs = 10_000_000.0;
    for size in [1024usize, 4096, 65536] {
        for window in [Window::Hann, Window::BlackmanHarris] {
            for k in [-300i64, 17, 400, -(size as i64) / 2 + 3, size as i64 / 2 - 5] {
                let f = k as f64 * fs / size as f64;
                let iq = tone(fs, f, 127.0 / 128.0, size);
                let mut sp = Spectrum::new(size, window);
                let mut out = Vec::new();
                sp.compute(&iq, &mut out);
                assert_eq!(out.len(), size);
                let (imax, vmax) = out
                    .iter()
                    .enumerate()
                    .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
                let expect = (size as i64 / 2 + k) as usize;
                assert_eq!(imax, expect, "size {size} {window:?} k {k}");
                let full = 20.0 * (127.0f32 / 128.0).log10();
                assert!((vmax - full).abs() < 0.1, "size {size} {window:?}: peak {vmax} dBFS");
            }
        }
    }
}

#[test]
fn half_scale_tone_reads_minus_6_dbfs() {
    let fs = 2_000_000.0;
    let size = 8192;
    let iq = tone(fs, 64.0 * fs / size as f64, 0.5, size);
    let mut sp = Spectrum::new(size, Window::BlackmanHarris);
    let mut out = Vec::new();
    sp.compute(&iq, &mut out);
    let peak = out.iter().copied().fold(f32::MIN, f32::max);
    assert!((peak + 6.02).abs() < 0.1, "{peak}");
}

#[test]
fn mean_removal_suppresses_dc() {
    let size = 4096;
    // Constant DC offset of +20, -12 counts plus a weak tone.
    let mut iq = tone(1e6, 100.0 * 1e6 / size as f64, 0.1, size);
    for p in iq.as_chunks_mut::<2>().0 {
        p[0] = p[0].saturating_add(20);
        p[1] = p[1].saturating_sub(12);
    }
    let mut sp = Spectrum::new(size, Window::Hann);
    let mut out = Vec::new();
    sp.compute(&iq, &mut out);
    let dc = out[size / 2];
    let tone_db = out[size / 2 + 100];
    assert!(tone_db > -21.0, "{tone_db}");
    assert!(dc < tone_db - 60.0, "dc {dc}, tone {tone_db}");
}

#[test]
fn size_is_clamped_to_power_of_two() {
    let mut sp = Spectrum::new(100, Window::Hann);
    assert_eq!(sp.size(), 1024);
    sp.set_size(5000);
    assert_eq!(sp.size(), 8192);
    sp.set_size(1 << 20);
    assert_eq!(sp.size(), 65536);
}

#[test]
fn reduce_max_keeps_peaks() {
    let mut bins = vec![-100.0f32; 4096];
    bins[1234] = -10.0;
    let mut cols = vec![0.0f32; 1000];
    reduce_max(&bins, &mut cols);
    let c = cols.iter().position(|&v| v == -10.0).unwrap();
    assert_eq!(c, 1234 * 1000 / 4096);
    assert_eq!(cols.iter().filter(|&&v| v == -10.0).count(), 1);
    // More columns than bins: every column maps to a bin.
    let bins = [1.0f32, 2.0, 3.0];
    let mut cols = [0.0f32; 7];
    reduce_max(&bins, &mut cols);
    assert_eq!(cols, [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
}
