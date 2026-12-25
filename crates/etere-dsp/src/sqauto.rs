//! Automatic level squelch threshold (AM, USB, LSB, WFM): the noise power
//! that falls in the channel, estimated from the spectrum beside the
//! channel (never from the channel itself, so it is right while a station
//! transmits there), plus a margin.
//!
//! The estimate is a low percentile of the display spectrum's bins over a
//! region several channels wide on both sides of the channel: neighbouring
//! stations occupy a minority of those bins and do not move it. It is
//! smoothed in dB and follows a step of the noise (gain change) within a
//! few frames; it starts afresh after a change of frequency, width or mode.

/// Gap between the channel edge and the noise region, as a fraction of the
/// channel width, at least `MIN_GUARD_BINS` bins (the window's main lobe:
/// a strong station in the channel must not leak into the region).
const GUARD_FRACTION: f64 = 0.5;
const MIN_GUARD_BINS: f64 = 6.0;
/// Each side of the region is this many channel widths wide, at least
/// `MIN_REGION_HZ` and `MIN_REGION_BINS` bins.
const REGION_WIDTHS: f64 = 3.0;
const MIN_REGION_HZ: f64 = 25_000.0;
const MIN_REGION_BINS: f64 = 24.0;
/// The region stays inside this fraction of the spectrum (the HackRF's
/// baseband filter rolls off towards the band edges: noise reads low there)
/// and away from the centre bins (the spectrum removes the frame mean).
const USABLE_FRACTION: f64 = 0.4;
const CENTRE_BINS: isize = 4;
/// Fewer bins than this: no estimate from this frame.
const MIN_BINS: usize = 24;
/// Percentile of the region's bins taken as the noise. One periodogram bin
/// of noise is exponentially distributed: its p-quantile is -ln(1-p) times
/// its mean (25 %: -5.41 dB).
const PERCENTILE: f64 = 0.25;
/// Blackman-Harris noise bandwidth, bins (the spectrum's window).
const WINDOW_ENBW_BINS: f64 = 2.0;
/// Measured calibration, dB: the channel level the demodulator reads on
/// noise alone minus this estimate without it.
pub const CALIBRATION_DB: f32 = 0.0;
/// Smoothing of the estimate (dB domain), s.
const SMOOTH_TAU_S: f64 = 0.25;
/// The raw estimate this far from the smoothed one, on the same side, in
/// `JUMP_FRAMES` consecutive frames: a step of the noise (gain change),
/// taken at once (the median of those frames). Single frames scatter by a
/// few dB with coarse bins (a 0.5 ms snapshot can miss impulsive noise the
/// channel level sees): a looser rule snapped onto such outliers.
const JUMP_DB: f32 = 6.0;
const JUMP_FRAMES: usize = 4;

/// Noise in the channel from the spectrum beside it.
pub struct ChannelNoise {
    scratch: Vec<f32>,
    smooth: Option<f32>,
    /// Consecutive raw values beyond `JUMP_DB` on one side.
    jump: [f32; JUMP_FRAMES],
    jumps: usize,
    /// Steps taken at once (diagnostics).
    pub snaps: u32,
}

impl Default for ChannelNoise {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelNoise {
    pub fn new() -> Self {
        ChannelNoise { scratch: Vec::new(), smooth: None, jump: [0.0; JUMP_FRAMES], jumps: 0, snaps: 0 }
    }

    /// Forgets the estimate (another frequency, width or mode).
    pub fn reset(&mut self) {
        self.smooth = None;
        self.jumps = 0;
    }

    /// The smoothed estimate, dBFS of noise in the channel.
    pub fn value(&self) -> Option<f32> {
        self.smooth
    }

    /// The noise in a channel `[lo_hz, hi_hz]` (relative to the hardware
    /// centre) of noise bandwidth `nbw_hz`, from one spectrum frame (dBFS per
    /// bin, ascending, centre at N/2, as `Spectrum::compute` gives it) at
    /// input rate `rate`: dBFS as the demodulator's channel level reads it,
    /// before smoothing. `None` when too little of the spectrum is usable.
    pub fn raw(&mut self, db: &[f32], rate: f64, lo_hz: f64, hi_hz: f64, nbw_hz: f64) -> Option<f32> {
        let n = db.len();
        if n < 64 || hi_hz <= lo_hz || rate <= 0.0 {
            return None;
        }
        let bin = rate / n as f64;
        let width = hi_hz - lo_hz;
        let guard = (width * GUARD_FRACTION).max(MIN_GUARD_BINS * bin);
        let region = (width * REGION_WIDTHS).max(MIN_REGION_HZ).max(MIN_REGION_BINS * bin);
        let edge = USABLE_FRACTION * rate;
        let idx = |f: f64| (n as f64 / 2.0 + f / bin).round() as isize;
        let half = (n / 2) as isize;
        if self.scratch.capacity() < n {
            // Once per FFT size, never per frame.
            self.scratch.reserve(n - self.scratch.len());
        }
        self.scratch.clear();
        for (a, b) in [(lo_hz - guard - region, lo_hz - guard), (hi_hz + guard, hi_hz + guard + region)] {
            let (a, b) = (idx(a.max(-edge)), idx(b.min(edge)));
            if b < a {
                continue;
            }
            for i in a.max(0)..=b.min(n as isize - 1) {
                if (i - half).abs() > CENTRE_BINS {
                    self.scratch.push(db[i as usize]);
                }
            }
        }
        if self.scratch.len() < MIN_BINS {
            return None;
        }
        let k = ((self.scratch.len() as f64 * PERCENTILE) as usize).min(self.scratch.len() - 1);
        let (_, q, _) = self.scratch.select_nth_unstable_by(k, f32::total_cmp);
        let mean_bin = *q as f64 - 10.0 * (-(1.0 - PERCENTILE).ln()).log10();
        let per_hz = mean_bin - 10.0 * (WINDOW_ENBW_BINS * bin).log10();
        Some((per_hz + 10.0 * nbw_hz.max(1.0).log10()) as f32 + CALIBRATION_DB)
    }

    /// Feeds one frame (see `raw`), `dt_s` after the previous one; returns
    /// the smoothed estimate.
    pub fn frame(&mut self, db: &[f32], rate: f64, lo_hz: f64, hi_hz: f64, nbw_hz: f64, dt_s: f64) -> Option<f32> {
        if let Some(r) = self.raw(db, rate, lo_hz, hi_hz, nbw_hz) {
            self.smooth = Some(match self.smooth {
                None => r,
                Some(s) => {
                    let side = |v: f32| (v - s).abs() > JUMP_DB && (v > s) == (r > s);
                    if side(r) && (self.jumps == 0 || side(self.jump[0])) {
                        self.jump[self.jumps] = r;
                        self.jumps += 1;
                    } else {
                        self.jumps = 0;
                    }
                    if self.jumps == JUMP_FRAMES {
                        self.jumps = 0;
                        self.snaps += 1;
                        self.jump.sort_by(f32::total_cmp);
                        (self.jump[JUMP_FRAMES / 2 - 1] + self.jump[JUMP_FRAMES / 2]) / 2.0
                    } else {
                        let a = (1.0 - (-dt_s.max(0.0) / SMOOTH_TAU_S).exp()) as f32;
                        s + a * (r - s)
                    }
                }
            });
        }
        self.smooth
    }
}

/// Threshold over the estimated channel noise, dB, by mode (from
/// measurements on recordings).
pub fn margin_db(mode: crate::Mode) -> f32 {
    use crate::Mode;
    match mode {
        Mode::Am | Mode::Usb | Mode::Lsb | Mode::Nfm => 5.0,
        Mode::Wfm => 4.0,
    }
}

/// Hysteresis of the automatic threshold, dB: it closes 3 dB over the
/// estimated noise (AM, SSB). With 3 dB (closing at +2) a channel whose
/// noise reads ~1 dB over the estimate (beside a strong station) kept
/// noise peaks over the closing level and closed up to 0.7 s late.
pub const HYSTERESIS_DB: f32 = 2.0;

/// Hang time of the automatic squelch, s, by mode: SSB has no carrier, the
/// level falls in every pause between words.
pub fn hang_s(mode: crate::Mode) -> f64 {
    use crate::Mode;
    match mode {
        Mode::Usb | Mode::Lsb => 0.8,
        _ => 0.2,
    }
}

/// Noise bandwidth of the channel filter for a width setting, Hz (SSB: the
/// passband starts at 100 Hz).
pub fn noise_bandwidth_hz(mode: crate::Mode, bandwidth: f64) -> f64 {
    use crate::Mode;
    match mode {
        Mode::Usb | Mode::Lsb => bandwidth - 100.0,
        _ => bandwidth,
    }
}

/// The channel `[lo, hi]` relative to the hardware centre for a VFO offset.
pub fn channel_edges(mode: crate::Mode, offset: f64, bandwidth: f64) -> (f64, f64) {
    use crate::Mode;
    match mode {
        Mode::Usb => (offset, offset + bandwidth),
        Mode::Lsb => (offset - bandwidth, offset),
        _ => (offset - bandwidth / 2.0, offset + bandwidth / 2.0),
    }
}

/// A threshold no level reaches: the automatic squelch stays closed until
/// the first estimate.
pub const CLOSED_DBFS: f32 = 60.0;
