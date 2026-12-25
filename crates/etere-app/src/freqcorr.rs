//! Frequency correction of the board's reference oscillator, in ppm.
//!
//! Convention (as in the rtl-sdr programs): a positive value means the
//! board's oscillator is fast, so signals read low. When the program wants a
//! centre frequency `f`, the hardware is asked for `f / (1 + ppm * 1e-6)`.
//! The correction is applied in one place, where the real board is tuned
//! (`source::hw`), so everything above it (VFO, scan, labels, favourites)
//! works in true frequency.
//!
//! For tests the simulator can model a board with an oscillator error
//! (`--sim-ppm`); it then tunes through the same formula as the hardware.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;

/// Largest correction accepted, ppm.
pub const MAX_PPM: f32 = 100.0;

/// Correction in use (f32 bits; 0 bits = 0.0 ppm).
static PPM: AtomicU32 = AtomicU32::new(0);
/// `--ppm`: overrides the saved setting for the run.
static CLI_PPM: OnceLock<f32> = OnceLock::new();
/// `--sim-ppm`: oscillator error of the simulated board (f32 bits).
static SIM_PPM: AtomicU32 = AtomicU32::new(0);
static SIM_ON: AtomicBool = AtomicBool::new(false);

/// A finite value clamped to +-`MAX_PPM` (anything else: 0).
pub fn clamp(ppm: f32) -> f32 {
    if ppm.is_finite() {
        ppm.clamp(-MAX_PPM, MAX_PPM)
    } else {
        0.0
    }
}

/// Sets the correction in use (clamped).
pub fn set_ppm(ppm: f32) {
    PPM.store(clamp(ppm).to_bits(), Ordering::Relaxed);
}

pub fn ppm() -> f32 {
    f32::from_bits(PPM.load(Ordering::Relaxed))
}

/// The `--ppm` value, if given.
pub fn cli_override() -> Option<f32> {
    CLI_PPM.get().copied()
}

/// The frequency to ask the hardware for, to receive `hz` with the given
/// correction (rounded to Hz).
pub fn hw_hz_for(hz: u64, ppm: f32) -> u64 {
    let p = clamp(ppm) as f64;
    (hz as f64 / (1.0 + p * 1e-6)).round() as u64
}

/// [`hw_hz_for`] with the correction in use.
pub fn hw_hz(hz: u64) -> u64 {
    hw_hz_for(hz, ppm())
}

/// Simulator: the true frequency at the centre of the band when the program
/// tunes to `hz`. Without `--sim-ppm` exactly `hz` (no correction either).
/// With it, the board is asked for `hw_hz(hz)` (the same formula as the
/// hardware) and its fast oscillator lands `sim_ppm` higher.
pub fn sim_centre(hz: u64) -> f64 {
    if !SIM_ON.load(Ordering::Relaxed) {
        return hz as f64;
    }
    let sim = f32::from_bits(SIM_PPM.load(Ordering::Relaxed)) as f64;
    hw_hz(hz) as f64 * (1.0 + sim * 1e-6)
}

/// Command-line options of this module (`--ppm`, `--sim-ppm`); returns
/// false if `arg` is not one of them.
pub fn parse_arg(arg: &str, value: &mut dyn FnMut(&str) -> Result<String, String>) -> Result<bool, String> {
    if arg != "--ppm" && arg != "--sim-ppm" {
        return Ok(false);
    }
    let v = value(arg)?;
    let p: f32 = v
        .replace(',', ".")
        .parse()
        .ok()
        .filter(|p: &f32| p.is_finite() && p.abs() <= MAX_PPM)
        .ok_or(format!("{arg}: invalid value (from -100 to 100 ppm): {v}"))?;
    if arg == "--ppm" {
        let _ = CLI_PPM.set(p);
        set_ppm(p);
    } else {
        SIM_PPM.store(p.to_bits(), Ordering::Relaxed);
        SIM_ON.store(true, Ordering::Relaxed);
    }
    Ok(true)
}

/// Start of every run: the correction is `--ppm` if given, otherwise (only
/// with the board) the saved setting; the window sets it again from its
/// settings. The settings file is only read here.
pub fn init(hardware: bool) {
    match cli_override() {
        Some(p) => set_ppm(p),
        None if hardware => set_ppm(crate::config::load().freq_correction_ppm),
        None => set_ppm(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formula_and_clamp() {
        let h = hw_hz_for(391_000_000, 6.6);
        assert!((h as i64 - 390_997_419).abs() <= 1, "{h}");
        assert_eq!(hw_hz_for(391_000_000, 0.0), 391_000_000);
        assert_eq!(hw_hz_for(100_000_000, 0.0), 100_000_000);
        // Clamped at +-100 ppm.
        assert_eq!(clamp(250.0), 100.0);
        assert_eq!(clamp(-250.0), -100.0);
        assert_eq!(clamp(f32::NAN), 0.0);
        assert_eq!(hw_hz_for(391_000_000, 1000.0), hw_hz_for(391_000_000, 100.0));
        assert_eq!(hw_hz_for(391_000_000, 100.0), (391e6 / 1.0001f64).round() as u64);
        // A board 6.6 ppm fast, asked for the corrected frequency, lands on
        // the true one within a hertz.
        let landed = h as f64 * (1.0 + 6.6f32 as f64 * 1e-6);
        assert!((landed - 391e6).abs() < 1.0, "{landed}");
    }
}
