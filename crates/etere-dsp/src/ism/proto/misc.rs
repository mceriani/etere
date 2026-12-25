//! Recognised only: unmodulated carriers and LoRa-type chirps.

use super::{Input, Outcome};

pub const CARRIER: &str = "carrier";
pub const LORA: &str = "LoRa type chirp";

/// An unmodulated carrier: one pulse, the frequency steady within 1 kHz,
/// at least 10 dB over the noise, not cut by the burst length limit.
pub fn carrier(inp: &Input, o: &mut Outcome) {
    let a = inp.a;
    if inp.truncated || a.level_db < 10.0 || a.freq_sd_hz > 1000.0 || a.on_s < 0.5e-3 {
        return;
    }
    let f = vec![("duration", format!("{:.1} ms", a.on_s * 1e3))];
    o.messages.push(inp.message(CARRIER, false, "-".into(), f, format!("steady frequency (±{:.0} Hz)", a.freq_sd_hz)));
}

/// Chirps: sweeping at least 50 kHz, lasting at least 4 chirps, with at
/// least 6 wraps the chirp duration apart (5 regular distances).
pub fn lora(inp: &Input, o: &mut Outcome) {
    let a = inp.a;
    if a.chirp_bw_hz < 50e3 || a.chirp_s <= 0.0 || a.on_s < 4.0 * a.chirp_s as f64 {
        return;
    }
    // A run of chirps (the preamble: 6 or more wraps at regular distance),
    // and a spreading factor LoRa uses (6..12).
    let sf = ((a.chirp_s as f64 * a.chirp_bw_hz as f64).log2()).round();
    if a.chirps < 5 || !(6.0..=12.0).contains(&sf) {
        return;
    }
    let f = vec![
        ("band", format!("{:.0} kHz", a.chirp_bw_hz / 1e3)),
        ("chirp duration", format!("{:.2} ms", a.chirp_s * 1e3)),
        ("estimated SF", format!("{sf:.0}")),
    ];
    o.messages.push(inp.message(LORA, true, "-".into(), f, format!("continuous chirps for {:.1} ms, {} at regular spacing", a.on_s * 1e3, a.chirps + 1)));
}
