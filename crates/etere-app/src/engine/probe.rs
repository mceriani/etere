//! A measurement window on the incoming IQ, shared by Auto's gain search,
//! the scan's per-tuning gain search and the RF amplifier trial: after a
//! settle time, accumulate the ADC meter and an average of `frames` FFT
//! frames (linear power), then report the AC peak/RMS, clipping, the median
//! floor and the converter noise in LSB (`Spectrum::noise_sigma_lsb`, with
//! the same analyzer and the same number of averaged frames).

use etere_dsp::{AdcMeter, AdcReading, Spectrum, Window};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeResult {
    pub reading: AdcReading,
    /// Median of the averaged spectrum, dBFS per bin.
    pub floor_dbfs: f32,
    /// Converter noise, LSB RMS per component.
    pub noise_lsb: f32,
}

/// Transfers that may be in flight when a command is sent (the driver keeps
/// 8; one more for the block being handed over).
pub const IN_FLIGHT_BLOCKS: u64 = 9;
/// Settling after a command, on top of the in-flight data: the PLL and the
/// gain stages settle in well under a millisecond; this is generous.
pub const COMMAND_SETTLE_S: f64 = 0.030;
/// Real time that must pass after a command before a block is used.
pub const MIN_SETTLE: std::time::Duration = std::time::Duration::from_millis(60);

pub struct Probe {
    spectrum: Spectrum,
    frames: u32,
    got: u32,
    acc: Vec<f64>,
    /// Averaged spectrum of the last completed window, dBFS per bin.
    db: Vec<f32>,
    frame: Vec<f32>,
    scratch: Vec<f32>,
    meter: AdcMeter,
    settle_until: u64,
    armed: bool,
    /// Use one block out of stride (bounds the cost at high sample rates:
    /// the frames need not be contiguous).
    stride: u32,
    blocks: u32,
    /// Blocks handed over before this instant are ignored too.
    not_before: Option<std::time::Instant>,
}

impl Probe {
    pub fn new(fft: usize, frames: u32) -> Probe {
        Probe::with_stride(fft, frames, 1)
    }

    pub fn with_stride(fft: usize, frames: u32, stride: u32) -> Probe {
        let spectrum = Spectrum::new(fft, Window::BlackmanHarris);
        let n = spectrum.size();
        Probe {
            spectrum,
            frames: frames.max(1),
            got: 0,
            acc: vec![0.0; n],
            db: vec![0.0; n],
            frame: Vec::with_capacity(n),
            scratch: Vec::with_capacity(n),
            meter: AdcMeter::new(),
            settle_until: 0,
            armed: false,
            stride: stride.max(1),
            blocks: 0,
            not_before: None,
        }
    }

    /// Starts a new window: samples before `settle_until` are ignored.
    pub fn arm(&mut self, settle_until: u64) {
        self.settle_until = settle_until;
        self.got = 0;
        self.acc.fill(0.0);
        self.meter.reset();
        self.armed = true;
        self.blocks = 0;
        self.not_before = None;
    }

    /// Starts a window after a tuning, gain or amplifier command, for a
    /// stream of `rate` samples/s in transfers of `block_bytes`. The caller
    /// has already discarded the queued blocks (`Source::drain`); what is
    /// still in flight in USB transfers (up to `IN_FLIGHT_BLOCKS`) predates
    /// the command, so that many blocks plus the settling time are skipped,
    /// counted in samples of `now` (the index after the current block), and
    /// nothing handed over before `MIN_SETTLE` of real time is used either.
    pub fn arm_after_command(&mut self, now: u64, rate: u32, block_bytes: usize) {
        let skip = IN_FLIGHT_BLOCKS * (block_bytes as u64 / 2) + (COMMAND_SETTLE_S * rate as f64) as u64;
        self.arm(now + skip);
        self.not_before = Some(std::time::Instant::now() + MIN_SETTLE);
    }

    /// Averaged spectrum of the last completed window (dBFS per bin,
    /// ascending, centre at index N/2).
    pub fn spectrum_db(&self) -> &[f32] {
        &self.db
    }

    /// The block starting at sample `start` would be used by [`Self::feed`]
    /// (armed, settled; the stride is not considered: stride-1 probes only).
    pub fn takes(&self, start: u64) -> bool {
        self.armed && start >= self.settle_until && self.not_before.is_none_or(|t| std::time::Instant::now() >= t)
    }

    /// Feeds a block whose first sample has index `start`. Returns the
    /// result when the window is complete (and disarms).
    pub fn feed(&mut self, iq: &[i8], start: u64) -> Option<ProbeResult> {
        if !self.armed || start < self.settle_until {
            return None;
        }
        if self.not_before.is_some_and(|t| std::time::Instant::now() < t) {
            return None;
        }
        self.blocks += 1;
        if !(self.blocks - 1).is_multiple_of(self.stride) {
            return None;
        }
        let n = self.spectrum.size();
        let need = (self.frames - self.got) as usize;
        let mut used = 0;
        for f in iq.chunks_exact(2 * n).take(need) {
            self.spectrum.compute(f, &mut self.frame);
            for (a, &d) in self.acc.iter_mut().zip(&self.frame) {
                *a += 10f64.powf(d as f64 / 10.0);
            }
            used += f.len();
            self.got += 1;
        }
        // The ADC meter sees exactly the samples used for the spectrum.
        self.meter.process(&iq[..used]);
        if self.got < self.frames {
            return None;
        }
        let k = self.frames as f64;
        for (d, &a) in self.db.iter_mut().zip(&self.acc) {
            *d = (10.0 * (a / k).max(1e-20).log10()) as f32;
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.db);
        let mid = self.scratch.len() / 2;
        let (_, m, _) = self.scratch.select_nth_unstable_by(mid, f32::total_cmp);
        let floor = *m;
        self.armed = false;
        Some(ProbeResult {
            reading: self.meter.reading(),
            floor_dbfs: floor,
            noise_lsb: self.spectrum.noise_sigma_lsb(floor, self.frames),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::synth::{generate, SignalSpec};

    #[test]
    fn noise_in_lsb_matches_the_generator() {
        // 2 LSB RMS per component of white noise plus a carrier.
        let fs = 8e6;
        let iq = generate(&SignalSpec { sample_rate: fs, offset_hz: 1e6, amplitude: 0.1, noise_rms: 2.0 / 128.0, ..SignalSpec::default() }, 200_000);
        let mut p = Probe::new(8192, 8);
        p.arm(0);
        let r = p.feed(&iq, 0).expect("complete");
        assert!((r.noise_lsb - 2.0).abs() < 0.3, "{}", r.noise_lsb);
        assert_eq!(r.reading.clip_fraction, 0.0);
        assert!(!p.armed);
    }

    #[test]
    fn settle_and_multi_block() {
        let fs = 8e6;
        let iq = generate(&SignalSpec { sample_rate: fs, noise_rms: 0.02, ..SignalSpec::default() }, 100_000);
        let mut p = Probe::new(4096, 8);
        p.arm(50_000);
        assert!(p.feed(&iq[..40_000], 0).is_none(), "before settle");
        // 4 frames per 32768-byte block: two blocks complete the window.
        assert!(p.feed(&iq[..32_768], 50_000).is_none());
        assert!(p.feed(&iq[32_768..65_536], 66_384).is_some());
    }
}
