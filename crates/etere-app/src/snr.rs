//! Signal-to-noise readout: power in the listened channel over the noise
//! estimated from the spectrum just beside it. Pure; the DSP thread calls it
//! on every display frame and smooths the result.

/// Gap between the channel edge and the noise windows, as a fraction of the
/// channel width (at least `MIN_GUARD_HZ`): keeps the channel's own skirts
/// out of the noise estimate.
const GUARD_FRACTION: f64 = 0.25;
const MIN_GUARD_HZ: f64 = 2_000.0;
/// Each noise window is as wide as the channel, at least this.
const MIN_NOISE_WINDOW_HZ: f64 = 25_000.0;
/// Noise windows are this many channel widths wide (median over many bins
/// is robust to a carrier or two beside the channel).
const NOISE_WINDOW_WIDTHS: f64 = 3.0;
/// Readings are not reported below this (the channel holds no more than the
/// noise; the UI shows it as "≤ 0 dB").
pub const MIN_SNR_DB: f32 = -3.0;

/// Channel SNR in dB from one spectrum frame (dBFS per bin, ascending,
/// centre at N/2), for a channel `[lo, hi]` Hz relative to the hardware
/// centre. Noise = median of the bins in two windows beside the channel
/// (median: a neighbouring signal in one window does not raise it much).
/// Returns `None` when the windows fall outside the spectrum.
#[cfg(test)]
pub fn channel_snr_db(db: &[f32], rate: f64, lo_hz: f64, hi_hz: f64, scratch: &mut Vec<f32>) -> Option<f32> {
    channel_measure(db, rate, lo_hz, hi_hz, scratch).map(|c| c.snr_db.max(MIN_SNR_DB))
}

/// The listened channel in one averaged spectrum: mean power per bin inside
/// it and of the noise beside it (see `channel_snr_db`), dBFS per bin, and
/// the signal-to-noise ratio (not limited below).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelReading {
    pub channel_dbfs: f32,
    pub noise_dbfs: f32,
    pub snr_db: f32,
}

pub fn channel_measure(db: &[f32], rate: f64, lo_hz: f64, hi_hz: f64, scratch: &mut Vec<f32>) -> Option<ChannelReading> {
    let n = db.len();
    if n < 16 || hi_hz <= lo_hz {
        return None;
    }
    let bin = rate / n as f64;
    let idx = |f: f64| (n as f64 / 2.0 + f / bin).round() as isize;
    let width = hi_hz - lo_hz;
    let guard = (width * GUARD_FRACTION).max(MIN_GUARD_HZ);
    let win = (width * NOISE_WINDOW_WIDTHS).max(MIN_NOISE_WINDOW_HZ);
    let ranges = [(lo_hz - guard - win, lo_hz - guard), (hi_hz + guard, hi_hz + guard + win)];
    scratch.clear();
    for (a, b) in ranges {
        let (a, b) = (idx(a), idx(b));
        if a < 0 || b >= n as isize {
            return None;
        }
        scratch.extend_from_slice(&db[a as usize..=b as usize]);
    }
    if scratch.len() < 4 {
        return None;
    }
    let mid = scratch.len() / 2;
    let (_, m, _) = scratch.select_nth_unstable_by(mid, f32::total_cmp);
    // Median of a periodogram bin (chi-square, 2 dof) is ln 2 of its mean.
    let noise = 10f64.powf(*m as f64 / 10.0) / std::f64::consts::LN_2;
    let (ca, cb) = (idx(lo_hz).max(0) as usize, (idx(hi_hz).max(0) as usize).min(n - 1));
    if cb < ca {
        return None;
    }
    let mean: f64 = db[ca..=cb].iter().map(|&d| 10f64.powf(d as f64 / 10.0)).sum::<f64>() / (cb - ca + 1) as f64;
    // (S + N) / N per bin -> S / N over the channel.
    let ratio = (mean / noise - 1.0).max(1e-3);
    Some(ChannelReading {
        channel_dbfs: (10.0 * mean.log10()) as f32,
        noise_dbfs: (10.0 * noise.log10()) as f32,
        snr_db: (10.0 * ratio.log10()) as f32,
    })
}
/// Exponential smoothing in dB with a time constant of `tau_s`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Smoother {
    value: Option<f32>,
}

impl Smoother {
    pub fn update(&mut self, x: f32, dt_s: f32, tau_s: f32) -> f32 {
        let v = match self.value {
            Some(v) => v + (x - v) * (dt_s / tau_s).min(1.0),
            None => x,
        };
        self.value = Some(v);
        v
    }

    pub fn reset(&mut self) {
        self.value = None;
    }

    #[cfg(test)]
    pub fn get(&self) -> Option<f32> {
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::synth::{generate_modulated, Audio, ModulatedSpec, Modulation};
    use etere_dsp::{Spectrum, Window};

    #[test]
    fn measures_a_known_snr() {
        // NFM at 20 dB SNR in 12.5 kHz, 2 MS/s, 200 kHz off centre.
        let fs = 2e6;
        let noise = 0.02;
        let bw = 12_500.0;
        let p = etere_dsp::synth::power_for_snr(noise, fs, bw, 20.0);
        let spec = ModulatedSpec {
            sample_rate: fs,
            offset_hz: 200e3,
            power: p,
            modulation: Modulation::Fm { deviation_hz: 2_500.0 },
            audio: Audio::Speech,
            noise_rms: noise,
            seed: 3,
        };
        let iq = generate_modulated(&spec, 1 << 18);
        let mut sp = Spectrum::new(8192, Window::BlackmanHarris);
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        let mut sm = Smoother::default();
        for f in iq.as_chunks::<16_384>().0 {
            sp.compute(f, &mut out);
            if let Some(s) = channel_snr_db(&out, fs, 200e3 - bw / 2.0, 200e3 + bw / 2.0, &mut scratch) {
                sm.update(s, 0.033, 0.5);
            }
        }
        let s = sm.get().unwrap();
        assert!((s - 20.0).abs() < 2.5, "{s}");
        // Noise only: around 0 dB or below.
        let iq = etere_dsp::synth::generate(&etere_dsp::synth::SignalSpec { sample_rate: fs, noise_rms: noise, ..Default::default() }, 1 << 16);
        sp.compute(&iq[..2 * 8192], &mut out);
        let s = channel_snr_db(&out, fs, 200e3 - bw / 2.0, 200e3 + bw / 2.0, &mut scratch).unwrap();
        assert!(s < 3.0, "{s}");
        // Out of the spectrum: no reading.
        assert!(channel_snr_db(&out, fs, 990e3, 999e3, &mut scratch).is_none());
    }

    #[test]
    fn smoother() {
        let mut s = Smoother::default();
        assert_eq!(s.update(10.0, 0.1, 1.0), 10.0);
        assert!((s.update(20.0, 0.1, 1.0) - 11.0).abs() < 1e-6);
        s.reset();
        assert!(s.get().is_none());
    }
}
