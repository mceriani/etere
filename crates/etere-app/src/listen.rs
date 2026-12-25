//! Listening test analysis (pure): finds the transmissions in a recording
//! from the RF signal-to-noise series, and measures each one's audio:
//! signal-to-noise (speech level vs the pauses while the carrier is up),
//! clipped samples and AGC pumping. Also the WAV writer.

/// Carrier considered up above this RF SNR (dB), down below `DOWN_DB`.
pub const UP_DB: f32 = 8.0;
pub const DOWN_DB: f32 = 4.0;
/// Shorter carriers are ignored (clicks, scanner bursts).
pub const MIN_DURATION_S: f64 = 0.5;
/// Audio analysis window.
const WIN_S: f64 = 0.05;
/// |sample| at or above this counts as clipped.
pub const CLIP_LEVEL: f32 = 0.99;
/// AGC "pumping": the level right after the carrier comes up overshoots
/// the transmission's typical level by more than this, or the level of the
/// pauses drifts by more than this between the first and the last third.
pub const PUMP_DB: f32 = 6.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Transmission {
    pub start_s: f64,
    pub duration_s: f64,
    /// Median RF SNR while up, dB.
    pub rf_snr_db: f32,
    /// Speech level (90th percentile of 50 ms RMS) over the pauses (10th
    /// percentile) while the carrier is up, dB.
    pub audio_snr_db: f32,
    pub clipped_fraction: f64,
    pub pumping: bool,
    /// Why pumping was reported (or not), for the log.
    pub pumping_detail: String,
}

/// Finds transmissions in an RF SNR series `(t_s, snr_db)` (sorted, NaN =
/// no reading) and analyses the audio `audio` (48 kHz, t = 0 at sample 0).
pub fn analyse(series: &[(f64, f32)], audio: &[f32], rate: f64) -> Vec<Transmission> {
    let mut out = Vec::new();
    let mut up: Option<(f64, Vec<f32>)> = None;
    let mut last_t = 0.0;
    for &(t, s) in series {
        last_t = t;
        let s_ok = s.is_finite();
        match &mut up {
            None if s_ok && s >= UP_DB => up = Some((t, vec![s])),
            Some((_, v)) if s_ok && s >= DOWN_DB => v.push(s),
            Some((t0, v)) => {
                let (t0, v) = (*t0, std::mem::take(v));
                up = None;
                if t - t0 >= MIN_DURATION_S {
                    out.push(measure(t0, t, &v, audio, rate));
                }
            }
            None => {}
        }
    }
    if let Some((t0, v)) = up {
        if last_t - t0 >= MIN_DURATION_S {
            out.push(measure(t0, last_t, &v, audio, rate));
        }
    }
    out
}

fn percentile(v: &mut [f32], p: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn db(x: f32) -> f32 {
    20.0 * x.max(1e-9).log10()
}

fn measure(t0: f64, t1: f64, rf: &[f32], audio: &[f32], rate: f64) -> Transmission {
    let mut rfv = rf.to_vec();
    let rf_snr = percentile(&mut rfv, 0.5);
    let a = ((t0 * rate) as usize).min(audio.len());
    let b = ((t1 * rate) as usize).min(audio.len());
    let seg = &audio[a..b];
    let w = (WIN_S * rate) as usize;
    let rms: Vec<f32> = seg.chunks(w).filter(|c| c.len() == w).map(|c| (c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32).sqrt()).collect();
    let clipped = seg.iter().filter(|x| x.abs() >= CLIP_LEVEL).count() as f64 / seg.len().max(1) as f64;
    let (audio_snr, pumping, detail) = if rms.len() < 6 {
        (f32::NAN, false, "too short for the analysis".to_string())
    } else {
        let mut v = rms.clone();
        let hi = percentile(&mut v, 0.9);
        let lo = percentile(&mut v, 0.1);
        let med = percentile(&mut v, 0.5);
        // Onset overshoot: first 150 ms vs the median level.
        let onset = rms[..3].iter().copied().fold(0.0f32, f32::max);
        let overshoot = db(onset) - db(med);
        // Pause level drift between the first and last third.
        let third = rms.len() / 3;
        let mut first = rms[..third.max(2)].to_vec();
        let mut last = rms[rms.len() - third.max(2)..].to_vec();
        let drift = db(percentile(&mut last, 0.1)) - db(percentile(&mut first, 0.1));
        let pump = overshoot > PUMP_DB || drift.abs() > PUMP_DB;
        (db(hi) - db(lo), pump, format!("initial overshoot {overshoot:+.1} dB, pause drift {drift:+.1} dB"))
    };
    Transmission { start_s: t0, duration_s: t1 - t0, rf_snr_db: rf_snr, audio_snr_db: audio_snr, clipped_fraction: clipped, pumping, pumping_detail: detail }
}

/// 48 kHz mono 16-bit PCM WAV.
pub fn wav_bytes(samples: &[f32], rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut v = Vec::with_capacity(44 + samples.len() * 2);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data_len).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    v.extend_from_slice(&1u16.to_le_bytes()); // PCM
    v.extend_from_slice(&1u16.to_le_bytes()); // mono
    v.extend_from_slice(&rate.to_le_bytes());
    v.extend_from_slice(&(rate * 2).to_le_bytes()); // byte rate
    v.extend_from_slice(&2u16.to_le_bytes()); // block align
    v.extend_from_slice(&16u16.to_le_bytes()); // bits
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let x = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header() {
        let w = wav_bytes(&[0.0, 1.0, -1.0], 48_000);
        assert_eq!(&w[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(w[4..8].try_into().unwrap()), 36 + 6);
        assert_eq!(&w[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(w[24..28].try_into().unwrap()), 48_000);
        assert_eq!(u32::from_le_bytes(w[40..44].try_into().unwrap()), 6);
        assert_eq!(i16::from_le_bytes([w[46], w[47]]), 32767);
        assert_eq!(i16::from_le_bytes([w[48], w[49]]), -32767);
        assert_eq!(w.len(), 50);
    }

    #[test]
    fn finds_transmissions_and_measures_audio() {
        let rate = 48_000.0;
        // 10 s: carrier up 2-6 s (speech bursts 0.3 s on / 0.2 s off at 0.3
        // RMS, pauses at 0.01), noise elsewhere.
        let mut audio = vec![0.05f32; 10 * 48_000];
        for (i, a) in audio.iter_mut().enumerate() {
            let t = i as f64 / rate;
            if (2.0..6.0).contains(&t) {
                let ph = (t - 2.0) % 0.5;
                let s = (2.0 * std::f64::consts::PI * 500.0 * t).sin() as f32;
                *a = if ph < 0.3 { 0.42 * s } else { 0.014 * s };
            }
        }
        let series: Vec<(f64, f32)> = (0..200).map(|k| {
            let t = k as f64 * 0.05;
            (t, if (2.0..6.0).contains(&t) { 25.0 } else { 0.0 })
        }).collect();
        let tx = analyse(&series, &audio, rate);
        assert_eq!(tx.len(), 1);
        let x = &tx[0];
        assert!((x.start_s - 2.0).abs() < 0.06 && (x.duration_s - 4.0).abs() < 0.11, "{x:?}");
        assert_eq!(x.rf_snr_db, 25.0);
        assert!((x.audio_snr_db - 29.5).abs() < 1.5, "{}", x.audio_snr_db);
        assert_eq!(x.clipped_fraction, 0.0);
        assert!(!x.pumping, "{}", x.pumping_detail);
        // A short blip is ignored; NaN readings break nothing.
        let series = vec![(0.0, 20.0), (0.2, 20.0), (0.3, 0.0), (0.4, f32::NAN)];
        assert!(analyse(&series, &audio, rate).is_empty());
    }
}
