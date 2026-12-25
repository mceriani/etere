//! Number formatting (decimal point) and frequency parsing.

/// `1234.5` with `decimals` digits, decimal point.
pub fn num(v: f64, decimals: usize) -> String {
    format!("{v:.decimals$}")
}

/// For exported CSV files only: decimal comma (the user opens them in a
/// spreadsheet set to Italian).
pub fn num_csv(v: f64, decimals: usize) -> String {
    format!("{v:.decimals$}").replace('.', ",")
}

/// Hz as MHz with the given decimals: "145.500".
pub fn mhz(hz: f64, decimals: usize) -> String {
    num(hz / 1e6, decimals)
}

/// Hz as MHz, trailing zeros trimmed to at least 3 decimals: "145.5125 MHz".
pub fn mhz_auto(hz: f64) -> String {
    let mut s = format!("{:.6}", hz / 1e6);
    while s.ends_with('0') && s.len() - s.find('.').unwrap_or(0) > 4 {
        s.pop();
    }
    format!("{s} MHz")
}

/// Bandwidth / offset in friendly units: "12.5 kHz", "800 Hz", "2 MHz".
pub fn hz_short(hz: f64) -> String {
    let a = hz.abs();
    let (v, unit) = if a >= 1e6 {
        (hz / 1e6, "MHz")
    } else if a >= 1e3 {
        (hz / 1e3, "kHz")
    } else {
        (hz, "Hz")
    };
    let s = if (v - v.round()).abs() < 1e-9 { num(v, 0) } else if (v * 10.0 - (v * 10.0).round()).abs() < 1e-6 { num(v, 1) } else { num(v, 2) };
    format!("{s} {unit}")
}

pub fn sample_rate(hz: u32) -> String {
    format!("{} MS/s", hz_short(hz as f64).trim_end_matches(" MHz"))
}

/// Parses a typed frequency. Accepts "145,5", "145.5", "145.500.000",
/// "145500 k", "1,2 G", "433.92M", "145500000". Without a unit, numbers
/// below 10 000 are MHz, larger ones Hz.
pub fn parse_freq(text: &str) -> Option<f64> {
    let mut t: String = text.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_lowercase();
    if let Some(s) = t.strip_suffix("hz") {
        t = s.to_string();
    }
    let mult = match t.chars().last()? {
        'g' => Some(1e9),
        'm' => Some(1e6),
        'k' => Some(1e3),
        _ => None,
    };
    if mult.is_some() {
        t.pop();
    }
    let dots = t.matches('.').count();
    let commas = t.matches(',').count();
    if dots > 1 || (dots >= 1 && commas == 1) {
        t = t.replace('.', "");
    }
    let t = t.replace(',', ".");
    let v: f64 = t.parse().ok()?;
    if !v.is_finite() || v < 0.0 {
        return None;
    }
    Some(match mult {
        Some(m) => v * m,
        None if v < 10_000.0 => v * 1e6,
        None => v,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse() {
        assert_eq!(parse_freq("145,5"), Some(145.5e6));
        assert_eq!(parse_freq("145.5"), Some(145.5e6));
        assert_eq!(parse_freq("145.500.000"), Some(145.5e6));
        assert_eq!(parse_freq("145500 k"), Some(145.5e6));
        assert_eq!(parse_freq("1,2 GHz"), Some(1.2e9));
        assert_eq!(parse_freq("433.92M"), Some(433.92e6));
        assert_eq!(parse_freq("145500000"), Some(145.5e6));
        assert_eq!(parse_freq("1.234,5 k"), Some(1_234_500.0));
        assert_eq!(parse_freq("abc"), None);
    }

    #[test]
    fn formats() {
        assert_eq!(mhz_auto(145_512_500.0), "145.5125 MHz");
        assert_eq!(mhz_auto(100e6), "100.000 MHz");
        assert_eq!(hz_short(12_500.0), "12.5 kHz");
        assert_eq!(hz_short(800.0), "800 Hz");
        assert_eq!(hz_short(25_000.0 / 3.0), "8.33 kHz");
        assert_eq!(hz_short(1_750_000.0), "1.75 MHz");
        assert_eq!(sample_rate(12_500_000), "12.5 MS/s");
        assert_eq!(sample_rate(2_000_000), "2 MS/s");
    }
}
