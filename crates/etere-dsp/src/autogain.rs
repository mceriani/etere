//! Automatic LNA/VGA selection as a pure state machine.
//!
//! The application applies the gains the machine asks for, waits for fresh
//! samples, measures and feeds the measurement back:
//!
//! ```text
//! let mut ag = AutoGain::new();
//! let mut g = ag.first();                       // always LNA 0, VGA 0
//! loop {
//!     apply(g);
//!     // reading: AdcMeter over the new samples; floor: median of a Spectrum
//!     // frame (or of an average of `k` frames) of the same samples.
//!     let m = Measurement::new(&reading, spectrum.noise_sigma_lsb(floor, k));
//!     match ag.feed(m) { Step::Try(next) => g = next, Step::Done(o) => break o }
//! }
//! ```
//!
//! # Criterion: dither the converter
//!
//! The HackRF digitizes with 8 bits. The gain is right when the *noise* that
//! reaches the ADC is a couple of LSB RMS per component: then the quantizer
//! is properly dithered (weak signals are converted linearly and the
//! quantization error is the textbook 1/12 LSB^2, white), and the remaining
//! range above the noise is kept for strong signals.
//!
//! * Target: sigma = [`NOISE_TARGET_LSB`] = 2 LSB per component, accepted
//!   between [`NOISE_MIN_LSB`] = 1.4 and [`NOISE_MAX_LSB`] = 3.0 LSB.
//!   Quantization adds 1/12 LSB^2 to sigma^2, an SNR loss of
//!   10*log10(1 + 1/(12*sigma^2)): 0.09 dB at 2 LSB, 0.18 dB at 1.4 LSB,
//!   0.04 dB at 3 LSB (and 3 dB at 0.29 LSB, below which the quantizer stops
//!   toggling and the loss is no longer even defined: weak signals vanish).
//!   The tolerance is wider than one VGA step (2 dB) so a setting exists, and
//!   going above 3 LSB only spends headroom (each 6 dB costs 1 bit of range).
//! * The noise is measured from the spectrum floor (median), not from the
//!   total AC power, which strong signals would dominate.
//!   [`crate::spectrum::Spectrum::noise_sigma_lsb`] converts the floor.
//! * Below ~0.5 LSB the measurement describes a stuck quantizer (the board
//!   reads 0.02-0.15 LSB at minimum gain), not the analog noise, so the gain is
//!   raised in bounded jumps ([`BLIND_JUMP_DB`]) until it can be trusted.
//! * Peak rule, which always wins: the AC peak must stay below -6 dBFS and no
//!   component may sit at the rails. Gain increases are planned to keep the
//!   predicted AC peak at or below -9 dBFS. On an overload the gain is cut,
//!   VGA first, then LNA, and never raised to that total again.
//! * LNA before VGA: increases go to the LNA in 8 dB steps while at least
//!   5 dB is still needed, the rest to the VGA in 2 dB steps.
//! * DC never enters a decision: the HackRF's DC offset (3-5 LSB) sits on the
//!   ADC at every gain; headroom uses the AC peak, clipping the rail count.
//!
//! Strong signals: if one is present, the peak rule stops the gain before the
//! noise reaches the target ([`Reason::PeakLimited`]). The strong signal then
//! dithers the quantizer itself (it spans many codes), so the quantizer is
//! not stuck; the price is that the analog noise is below the quantization
//! noise, reported as [`Outcome::quantization_loss_db`]. If neither the noise
//! nor any signal moves the quantizer, [`Outcome::under_dithered`] is set.
//!
//! The machine ends on a measured safe setting, after at most [`MAX_STEPS`]
//! measurements. It never requests the RF amplifier on or off.

use crate::level::AdcReading;

pub const LNA_MAX: u8 = 40;
pub const LNA_STEP: u8 = 8;
pub const VGA_MAX: u8 = 62;
pub const VGA_STEP: u8 = 2;
/// AC peak that must not be exceeded at the end.
pub const PEAK_LIMIT_DBFS: f32 = -6.0;
/// AC peak aimed at when raising gain (3 dB margin).
pub const PEAK_TARGET_DBFS: f32 = -9.0;
/// Noise at the ADC aimed at, LSB RMS per component.
pub const NOISE_TARGET_LSB: f32 = 2.0;
pub const NOISE_MIN_LSB: f32 = 1.4;
pub const NOISE_MAX_LSB: f32 = 3.0;
/// Below this the noise measurement describes a stuck quantizer.
pub const NOISE_TRUST_LSB: f32 = 0.5;
/// Largest increase planned from an untrustworthy (stuck) measurement.
pub const BLIND_JUMP_DB: f32 = 24.0;
/// Upper bound on measurements (each costs the app ~150-200 ms).
pub const MAX_STEPS: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gains {
    pub lna: u8,
    pub vga: u8,
}

impl Gains {
    pub const MIN: Gains = Gains { lna: 0, vga: 0 };

    pub fn total(self) -> u8 {
        self.lna + self.vga
    }
}

/// One measurement taken at the gains last requested.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measurement {
    /// Raw peak including DC (`AdcReading::peak_dbfs`). Reported only.
    pub peak_dbfs: f32,
    /// Fraction of components at the rails (`AdcReading::clip_fraction`).
    pub clip_fraction: f32,
    /// Peak of the AC part (`AdcReading::ac_peak_dbfs`): the headroom figure.
    pub ac_peak_dbfs: f32,
    /// AC RMS (`AdcReading::ac_rms_dbfs`): tells whether signals dither the quantizer.
    pub ac_rms_dbfs: f32,
    /// Noise at the ADC, LSB RMS per component, from the spectrum floor
    /// (`Spectrum::noise_sigma_lsb`).
    pub noise_lsb: f32,
}

impl Measurement {
    pub fn new(r: &AdcReading, noise_lsb: f32) -> Self {
        Measurement {
            peak_dbfs: r.peak_dbfs,
            clip_fraction: r.clip_fraction,
            ac_peak_dbfs: r.ac_peak_dbfs,
            ac_rms_dbfs: r.ac_rms_dbfs,
            noise_lsb,
        }
    }
}

/// What ended the search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reason {
    /// The noise at the ADC is within the dither target (1.4-3 LSB).
    DitherReached,
    /// The AC peak headroom (or an earlier overload) stopped the gain before
    /// the noise reached the target. See `quantization_loss_db`.
    PeakLimited,
    /// LNA 40 / VGA 62 reached and the noise is still below the target.
    MaxGain,
    /// The noise is above the target even at LNA 0 / VGA 0 (very strong
    /// noise or interference at the input); left at minimum.
    NoiseAtMinimum,
    /// Clipping or AC peak above -6 dBFS even at LNA 0 / VGA 0: left at
    /// minimum. The machine never touches the RF amplifier, but if the user
    /// switched it on by hand this is when the UI should advise switching it
    /// off (otherwise an attenuator or a narrower baseband filter).
    OverloadAtMinimum,
    /// Step budget exhausted; the result is the best safe setting measured.
    StepLimit,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub gains: Gains,
    pub reason: Reason,
    /// Measurements consumed.
    pub steps: u32,
    /// Noise at the ADC at `gains`, LSB RMS per component (as measured).
    pub noise_lsb: f32,
    /// SNR lost to quantization for weak signals at `gains`:
    /// 10*log10(1 + 1/(12*sigma^2)).
    pub quantization_loss_db: f32,
    /// Neither the noise (< 0.5 LSB) nor the signals (AC RMS < 1 LSB) move the
    /// quantizer: weak signals are not converted linearly.
    pub under_dithered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Apply these gains, measure, call `feed` again.
    Try(Gains),
    /// Finished: apply these gains (measured as safe, except for
    /// `OverloadAtMinimum`, where nothing is safe).
    Done(Outcome),
}

#[derive(Clone, Debug)]
pub struct AutoGain {
    current: Gains,
    steps: u32,
    /// Best safe measurement so far: gains, |log error|, measurement.
    best: Option<(Gains, f32, Measurement)>,
    /// Highest total gain that may still be tried (lowered after an overload).
    ceiling: u8,
    /// Lowest total gain known to give too much noise.
    too_noisy: u8,
    done: Option<Outcome>,
}

impl Default for AutoGain {
    fn default() -> Self {
        Self::new()
    }
}

fn ceil_step(db: f32, step: u8) -> u8 {
    if db.is_nan() || db <= 0.0 {
        0
    } else {
        ((db / step as f32).ceil().min(255.0) as u8).saturating_mul(step)
    }
}

/// Quantization SNR loss for weak signals at noise `sigma` LSB.
pub fn quantization_loss_db(sigma_lsb: f32) -> f32 {
    let s = sigma_lsb.max(0.05);
    10.0 * (1.0 + 1.0 / (12.0 * s * s)).log10()
}

fn lsb_from_dbfs(complex_power_dbfs: f32) -> f32 {
    // Complex power relative to 128^2 -> per-component RMS in LSB.
    (10f32.powf(complex_power_dbfs / 10.0) * 128.0 * 128.0 / 2.0).sqrt()
}

impl AutoGain {
    pub fn new() -> Self {
        AutoGain {
            current: Gains::MIN,
            steps: 0,
            best: None,
            ceiling: LNA_MAX + VGA_MAX,
            too_noisy: u8::MAX,
            done: None,
        }
    }

    /// Starts from `seed` instead of the minimum: for a scan, pass the gains
    /// that worked on the neighbouring tuning. Converges in 1-2 measurements
    /// when the seed is close; on an overload it backs off as usual.
    /// `OverloadAtMinimum` is still only reported for LNA 0 / VGA 0.
    pub fn starting_at(seed: Gains) -> Self {
        let g = Gains { lna: (seed.lna / LNA_STEP * LNA_STEP).min(LNA_MAX), vga: (seed.vga / VGA_STEP * VGA_STEP).min(VGA_MAX) };
        AutoGain { current: g, ..Self::new() }
    }

    /// Gains to apply before the first measurement (the minimum, or the seed).
    pub fn first(&self) -> Gains {
        self.current
    }

    /// Gains the next measurement must be taken at.
    pub fn current(&self) -> Gains {
        self.current
    }

    pub fn outcome(&self) -> Option<Outcome> {
        self.done
    }

    fn finish(&mut self, gains: Gains, reason: Reason, m: Option<Measurement>) -> Step {
        let sigma = m.map(|m| m.noise_lsb).filter(|v| v.is_finite()).unwrap_or(0.0);
        let ac_rms = m.map(|m| lsb_from_dbfs(m.ac_rms_dbfs)).unwrap_or(0.0);
        let o = Outcome {
            gains,
            reason,
            steps: self.steps,
            noise_lsb: sigma,
            quantization_loss_db: quantization_loss_db(sigma),
            under_dithered: sigma < NOISE_TRUST_LSB && ac_rms < 1.0,
        };
        self.current = gains;
        self.done = Some(o);
        Step::Done(o)
    }

    fn finish_best(&mut self, reason: Reason) -> Step {
        match self.best {
            Some((g, _, m)) => self.finish(g, reason, Some(m)),
            None => self.finish(Gains::MIN, Reason::OverloadAtMinimum, None),
        }
    }

    fn try_gains(&mut self, g: Gains) -> Step {
        self.current = g;
        Step::Try(g)
    }

    /// Raises `cur` by about `need` dB: LNA first (8 dB steps while >= 5 dB
    /// is still needed), then VGA (2 dB steps while >= 1 dB is needed), within
    /// the ceiling, below the known too-noisy total, and with the predicted
    /// AC peak at or below the target.
    fn raise(&self, cur: Gains, need: f32, ac_peak: f32) -> Gains {
        let mut g = cur;
        let ok = |g: Gains| {
            let d = (g.total() - cur.total()) as f32;
            g.total() <= self.ceiling && g.total() < self.too_noisy && ac_peak + d <= PEAK_TARGET_DBFS
        };
        let used = |g: Gains| (g.total() - cur.total()) as f32;
        while g.lna + LNA_STEP <= LNA_MAX && need - used(g) >= 5.0 && ok(Gains { lna: g.lna + LNA_STEP, ..g }) {
            g.lna += LNA_STEP;
        }
        while g.vga + VGA_STEP <= VGA_MAX && need - used(g) >= 1.0 && ok(Gains { vga: g.vga + VGA_STEP, ..g }) {
            g.vga += VGA_STEP;
        }
        g
    }

    /// Lowers `cur` by at least `cut` dB, VGA first, then LNA.
    fn lower(cur: Gains, cut: u8) -> Gains {
        let mut g = cur;
        let from_vga = cut.min(g.vga);
        g.vga -= from_vga;
        let rest = cut - from_vga;
        if rest > 0 {
            g.lna = g.lna.saturating_sub(ceil_step(rest as f32, LNA_STEP));
        }
        g
    }

    /// Feeds the measurement taken at [`AutoGain::current`]. After `Done`,
    /// further calls return the same outcome.
    pub fn feed(&mut self, m: Measurement) -> Step {
        if let Some(o) = self.done {
            return Step::Done(o);
        }
        self.steps += 1;
        let cur = self.current;
        // Unknown figures are treated as the unsafe case.
        let ac_peak = if m.ac_peak_dbfs.is_finite() { m.ac_peak_dbfs } else { 0.0 };
        let clipping = m.clip_fraction.is_nan() || m.clip_fraction > 0.0;
        let overload = clipping || ac_peak > PEAK_LIMIT_DBFS;
        let sigma = if m.noise_lsb.is_finite() { m.noise_lsb.max(0.0) } else { 0.0 };

        if overload {
            if cur == Gains::MIN {
                return self.finish(Gains::MIN, Reason::OverloadAtMinimum, Some(m));
            }
            self.ceiling = self.ceiling.min(cur.total().saturating_sub(1));
            let excess = if clipping { (ac_peak - PEAK_TARGET_DBFS).max(10.0) } else { ac_peak - PEAK_TARGET_DBFS };
            let g = Self::lower(cur, ceil_step(excess, VGA_STEP).max(VGA_STEP));
            if self.steps >= MAX_STEPS {
                return self.finish_best(Reason::StepLimit);
            }
            return self.try_gains(g);
        }

        // Safe measurement: remember the best one (closest to the target).
        let err = (sigma.max(0.01) / NOISE_TARGET_LSB).ln().abs();
        if self.best.is_none_or(|(_, e, _)| err < e) {
            self.best = Some((cur, err, m));
        }
        if (NOISE_MIN_LSB..=NOISE_MAX_LSB).contains(&sigma) {
            return self.finish(cur, Reason::DitherReached, Some(m));
        }
        if sigma > NOISE_MAX_LSB {
            if cur == Gains::MIN {
                return self.finish(cur, Reason::NoiseAtMinimum, Some(m));
            }
            self.too_noisy = self.too_noisy.min(cur.total());
            let cut = ceil_step(20.0 * (sigma / NOISE_TARGET_LSB).log10(), VGA_STEP).max(VGA_STEP);
            let g = Self::lower(cur, cut);
            if self.steps >= MAX_STEPS {
                return self.finish_best(Reason::StepLimit);
            }
            return self.try_gains(g);
        }
        // Too little noise: raise.
        let need = 20.0 * (NOISE_TARGET_LSB / sigma.max(0.01)).log10();
        let need = if sigma < NOISE_TRUST_LSB { need.min(BLIND_JUMP_DB) } else { need };
        let g = self.raise(cur, need, ac_peak);
        if g == cur {
            let reason = if cur.lna == LNA_MAX && cur.vga == VGA_MAX {
                Reason::MaxGain
            } else {
                // Blocked by the peak target, an earlier overload, or the
                // too-noisy bracket.
                if cur.total() + VGA_STEP >= self.too_noisy {
                    // Bracketed between too little and too much noise: keep
                    // the measured setting closest to the target.
                    let in_band = self.best.is_some_and(|(_, _, b)| (NOISE_MIN_LSB..=NOISE_MAX_LSB).contains(&b.noise_lsb));
                    return self.finish_best(if in_band { Reason::DitherReached } else { Reason::StepLimit });
                }
                Reason::PeakLimited
            };
            return self.finish(cur, reason, Some(m));
        }
        if self.steps >= MAX_STEPS {
            return self.finish_best(Reason::StepLimit);
        }
        self.try_gains(g)
    }
}
