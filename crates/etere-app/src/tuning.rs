//! VFO vs hardware centre frequency.
//!
//! The VFO (what the user listens to) moves freely inside the received band;
//! the hardware centre is retuned only when the channel would fall outside the
//! usable part of the band or onto the DC spike at the centre.

/// Specified range of the HackRF One (shown in the UI; outside it the
/// reception is poor or absent, but the user may still tune there).
pub const DEVICE_MIN_HZ: f64 = 1_000_000.0;
pub const DEVICE_MAX_HZ: f64 = 6_000_000_000.0;
/// Range the driver accepts for the centre frequency.
pub const MIN_HZ: f64 = 0.0;
pub const MAX_HZ: f64 = 7_250_000_000.0;

/// True if `hz` is inside the specified range of the board.
pub fn in_device_range(hz: f64) -> bool {
    (DEVICE_MIN_HZ..=DEVICE_MAX_HZ).contains(&hz)
}

/// Moves `hz` by `steps` tuning steps on the step grid: the result is always
/// `n * step` for an integer `n` (so 8.33 kHz = 25 kHz / 3 never drifts).
/// `steps == 0` just snaps.
pub fn step_from(hz: f64, step: f64, steps: i64) -> f64 {
    if step <= 0.0 {
        return hz;
    }
    // Small tolerance so that values already on the grid (but carrying
    // floating-point noise) keep their index.
    let n = (hz / step + 1e-9).round() as i64 + steps;
    (n as f64 * step).clamp(MIN_HZ, MAX_HZ)
}
/// Preferred distance of the VFO from the hardware centre after a retune.
pub const LO_SHIFT_HZ: f64 = 250_000.0;
/// Fraction of the band considered usable (the HackRF baseband filter rolls off
/// towards the edges).
const USABLE: f64 = 0.9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    pub vfo: f64,
    pub center: f64,
}

impl Tuning {
    /// Half-width of the region around the centre kept free of the channel.
    pub fn dc_guard(rate: f64, half_bw: f64) -> f64 {
        half_bw + (rate * 0.002).max(15_000.0)
    }

    /// Largest usable |VFO - centre|.
    pub fn edge(rate: f64, half_bw: f64) -> f64 {
        rate * 0.5 * USABLE - half_bw
    }

    /// True if the VFO can be received with the current centre.
    pub fn vfo_ok(&self, rate: f64, half_bw: f64) -> bool {
        let off = (self.vfo - self.center).abs();
        off >= Self::dc_guard(rate, half_bw) && off <= Self::edge(rate, half_bw)
    }

    /// Moves the VFO to `hz` (clamped to the receiver range). Returns true if
    /// the hardware centre had to move.
    pub fn set_vfo(&mut self, hz: f64, rate: f64, half_bw: f64) -> bool {
        self.vfo = hz.clamp(MIN_HZ, MAX_HZ);
        self.fix_center(rate, half_bw)
    }

    /// Re-checks the centre against the VFO (e.g. after a sample rate or
    /// bandwidth change). Returns true if the centre moved.
    pub fn fix_center(&mut self, rate: f64, half_bw: f64) -> bool {
        if self.vfo_ok(rate, half_bw) {
            return false;
        }
        let guard = Self::dc_guard(rate, half_bw);
        let edge = Self::edge(rate, half_bw).max(guard);
        let shift = LO_SHIFT_HZ.max(guard + 10_000.0).min(edge);
        // Keep the VFO on the side of the centre it was on (so stepping
        // through the band keeps going the same way), above it by default.
        let side = if self.vfo < self.center { -1.0 } else { 1.0 };
        self.center = (self.vfo - side * shift).clamp(MIN_HZ, MAX_HZ).round();
        true
    }

    /// Recordings: the centre can only be one of `centres` (the recorded
    /// ones at this rate). Keeps the current centre if it covers `hz`, else
    /// takes the recorded centre nearest to `hz`; the VFO is clamped inside
    /// that band. Returns true if the centre moved.
    pub fn set_vfo_fixed(&mut self, hz: f64, rate: f64, half_bw: f64, centres: &[f64]) -> bool {
        let edge = Self::edge(rate, half_bw).max(0.0);
        let covers = |c: f64| (hz - c).abs() <= edge;
        let keep = centres.contains(&self.center) && covers(self.center);
        let old = self.center;
        if !keep {
            if let Some(&c) = centres.iter().min_by(|a, b| (*a - hz).abs().total_cmp(&(*b - hz).abs())) {
                self.center = c;
            }
        }
        self.vfo = hz.clamp(self.center - edge, self.center + edge).clamp(MIN_HZ, MAX_HZ);
        self.center != old
    }

    pub fn offset(&self) -> f64 {
        self.vfo - self.center
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inside_band_does_not_retune() {
        let mut t = Tuning { vfo: 100e6, center: 99.75e6 };
        assert!(!t.set_vfo(100.5e6, 10e6, 90e3));
        assert_eq!(t.center, 99.75e6);
    }

    #[test]
    fn dc_and_edges_retune() {
        let mut t = Tuning { vfo: 100e6, center: 99.75e6 };
        assert!(t.set_vfo(99.751e6, 10e6, 6e3));
        assert!(t.vfo_ok(10e6, 6e3));
        assert!(t.set_vfo(120e6, 10e6, 6e3));
        assert!(t.vfo_ok(10e6, 6e3));
        assert_eq!(t.offset(), LO_SHIFT_HZ);
        // Going down past the lower edge keeps the VFO below the centre.
        let mut t = Tuning { vfo: 100e6, center: 100.25e6 };
        assert!(t.set_vfo(90e6, 2e6, 6e3));
        assert!(t.offset() < 0.0);
        assert!(t.vfo_ok(2e6, 6e3));
    }

    #[test]
    fn step_grid_without_drift() {
        let step = 25_000.0 / 3.0;
        let start = 118_000_000.0; // = 14160 * 8333.33...
        let mut f = start;
        for i in 1..=20_000i64 {
            f = step_from(f, step, 1);
            let exact = (14_160 + i) as f64 * 25_000.0 / 3.0;
            assert!((f - exact).abs() < 1e-3, "step {i}: {f} vs {exact}");
        }
        for _ in 0..20_000 {
            f = step_from(f, step, -1);
        }
        assert!((f - start).abs() < 1e-3, "{f}");
        // Shift = 10 steps; snapping an off-grid value first.
        assert_eq!(step_from(100_012_345.0, 25_000.0, 0), 100_000_000.0);
        assert_eq!(step_from(100_012_345.0, 25_000.0, 10), 100_250_000.0);
        assert_eq!(step_from(100_000_000.0, 10_000.0, -10), 99_900_000.0);
        // 136.975 MHz is on the 8.33 grid (channel 16437).
        let g = step_from(136_975_000.0, step, 0);
        assert!((g - 136_975_000.0).abs() < 1e-3);
    }

    #[test]
    fn out_of_range_is_allowed_but_flagged() {
        let mut t = Tuning { vfo: 100e6, center: 99.75e6 };
        t.set_vfo(6.5e9, 8e6, 6e3);
        assert_eq!(t.vfo, 6.5e9);
        assert!(!in_device_range(t.vfo));
        assert!(t.center <= MAX_HZ);
        assert!(in_device_range(145e6));
    }

    #[test]
    fn recorded_centres_only() {
        let centres = [100e6, 120e6];
        let mut t = Tuning { vfo: 100.25e6, center: 100e6 };
        // Inside the band: no retune, even on the DC spike.
        assert!(!t.set_vfo_fixed(100.0e6, 2e6, 6e3, &centres));
        assert_eq!(t.vfo, 100.0e6);
        // Outside every band: clamped to the nearest recorded one.
        assert!(!t.set_vfo_fixed(105e6, 2e6, 6e3, &centres));
        assert_eq!(t.center, 100e6);
        assert!((t.vfo - (100e6 + Tuning::edge(2e6, 6e3))).abs() < 1e-6);
        // Covered by another recording: its centre.
        assert!(t.set_vfo_fixed(119.5e6, 2e6, 6e3, &centres));
        assert_eq!((t.center, t.vfo), (120e6, 119.5e6));
    }

    #[test]
    fn wide_channel_at_low_rate() {
        let mut t = Tuning { vfo: 100e6, center: 100e6 };
        t.fix_center(2e6, 90e3);
        assert!(t.vfo_ok(2e6, 90e3));
    }
}
