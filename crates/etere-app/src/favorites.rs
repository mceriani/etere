//! Favourites (`preferiti.json` next to the settings).
//!
//! A favourite deliberately has no AMP field: recalling one never switches
//! the RF amplifier on.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::config::{self, Settings};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Favorite {
    pub name: String,
    pub vfo_hz: f64,
    pub mode: String,
    pub bandwidth_hz: f32,
    pub squelch_on: bool,
    pub squelch_db: f32,
    pub lna_db: u8,
    pub vga_db: u8,
    pub sample_rate: u32,
    /// 0 = automatic.
    pub bb_filter_hz: u32,
    pub step_hz: f64,
    /// Whether the RF amplifier was on when the favourite was saved. Only a
    /// reminder: recalling a favourite never switches the amplifier on.
    pub amp_was_on: bool,
    /// "Ignorato dalla Sorveglianza": never watched (still tunable by a
    /// click). Missing in older files: not ignored.
    pub watch_ignored: bool,
}

impl Default for Favorite {
    fn default() -> Self {
        Favorite::from_settings(String::new(), &Settings::default(), false)
    }
}

impl Favorite {
    pub fn from_settings(name: String, s: &Settings, amp_was_on: bool) -> Favorite {
        Favorite {
            name,
            vfo_hz: s.vfo_hz,
            mode: s.mode.clone(),
            bandwidth_hz: s.bandwidth(),
            squelch_on: s.squelch_on,
            squelch_db: s.squelch_db,
            lna_db: s.lna_db,
            vga_db: s.vga_db,
            sample_rate: s.sample_rate,
            bb_filter_hz: s.bb_filter_hz,
            step_hz: s.step_hz,
            amp_was_on,
            watch_ignored: false,
        }
    }

    /// Clamps the fields like the settings loader does.
    fn sanitize(&mut self) {
        let mut s = Settings {
            vfo_hz: self.vfo_hz,
            center_hz: self.vfo_hz,
            mode: self.mode.clone(),
            squelch_on: self.squelch_on,
            squelch_db: self.squelch_db,
            lna_db: self.lna_db,
            vga_db: self.vga_db,
            sample_rate: self.sample_rate,
            bb_filter_hz: self.bb_filter_hz,
            step_hz: self.step_hz,
            ..Settings::default()
        };
        let idx = config::mode_index(s.mode());
        s.bandwidths[idx] = self.bandwidth_hz;
        s.sanitize();
        let name = clean_name(&self.name);
        let ignored = self.watch_ignored;
        *self = Favorite::from_settings(name, &s, self.amp_was_on);
        self.watch_ignored = ignored;
        if self.name.is_empty() {
            self.name = default_name(self.vfo_hz);
        }
    }
}

/// Default label: the formatted frequency, "145.500 MHz" (more decimals
/// only when needed, e.g. "118.008333 MHz").
pub fn default_name(vfo_hz: f64) -> String {
    crate::ui::fmt_mhz_auto(vfo_hz)
}

/// Free-text label: any characters (accents, spaces), trimmed, control
/// characters removed, at most 80 characters.
pub fn clean_name(s: &str) -> String {
    let spaced: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    spaced.trim().chars().take(80).collect::<String>().trim_end().to_string()
}

#[derive(Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Favorites {
    pub list: Vec<Favorite>,
}

impl Favorites {
    pub fn from_json(text: &str) -> Option<Favorites> {
        let mut f: Favorites = serde_json::from_str(text).ok()?;
        for x in &mut f.list {
            x.sanitize();
        }
        Some(f)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

/// The favourites file. `preferiti.json` is its old name: read when the
/// new file is missing, never written, renamed or removed.
fn path() -> Option<PathBuf> {
    config::config_dir().map(|d| d.join(FILE))
}

pub const FILE: &str = "favourites.json";
pub const OLD_FILE: &str = "preferiti.json";

pub fn load() -> Favorites {
    config::config_dir()
        .map(|d| config::read_path(&d, FILE, OLD_FILE))
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| Favorites::from_json(&t))
        .unwrap_or_default()
}

pub fn save(f: &Favorites) -> Result<(), String> {
    let p = path().ok_or("configuration folder not found")?;
    config::write_atomic(&p, &f.to_json()).map_err(|e| format!("cannot save the favourites: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::STEP_8_33;

    #[test]
    fn json_roundtrip() {
        let s = Settings {
            vfo_hz: 118_008_333.333_333_33,
            mode: "AM".into(),
            squelch_on: true,
            squelch_db: -70.0,
            lna_db: 24,
            vga_db: 30,
            sample_rate: 8_000_000,
            bb_filter_hz: 1_750_000,
            step_hz: STEP_8_33,
            ..Settings::default()
        };
        let favs = Favorites {
            list: vec![
                Favorite::from_settings("Aeroporto Bresso".into(), &s, true),
                Favorite::from_settings("Milano informazioni, «prova» è à ò".into(), &Settings::default(), false),
            ],
        };
        let back = Favorites::from_json(&favs.to_json()).unwrap();
        assert_eq!(back, favs);
        assert_eq!(back.list[0].bandwidth_hz, s.bandwidths[2]);
        assert_eq!(back.list[0].step_hz, STEP_8_33);
        assert!(back.list[0].amp_was_on);
        assert!(!back.list[1].amp_was_on);
        assert_eq!(back.list[1].name, "Milano informazioni, «prova» è à ò");
    }

    #[test]
    fn watch_ignored_roundtrip() {
        let mut a = Favorite::from_settings("Raffiche".into(), &Settings { vfo_hz: 173_523_700.0, ..Settings::default() }, false);
        a.watch_ignored = true;
        let b = Favorite::from_settings("Altro".into(), &Settings::default(), false);
        let favs = Favorites { list: vec![a, b] };
        let text = favs.to_json();
        assert!(text.contains("\"watch_ignored\": true"), "{text}");
        let back = Favorites::from_json(&text).unwrap();
        assert_eq!(back, favs);
        assert!(back.list[0].watch_ignored);
        assert!(!back.list[1].watch_ignored);
    }

    #[test]
    fn names() {
        assert_eq!(clean_name("  Milano\tinformazioni \n"), "Milano informazioni");
        assert_eq!(clean_name("Città di Castello"), "Città di Castello");
        assert_eq!(clean_name(&"x".repeat(200)).chars().count(), 80);
        assert_eq!(default_name(145_500_000.0), "145.500 MHz");
        assert_eq!(default_name(118_008_333.333), "118.008333 MHz");
    }

    #[test]
    fn old_or_partial_entries_are_sanitized() {
        let text = r#"{"list":[{"name":"","vfo_hz":145500000.0,"mode":"NFM","sample_rate":2000000,"bb_filter_hz":9000000,"lna_db":41}]}"#;
        let f = Favorites::from_json(text).unwrap();
        let x = &f.list[0];
        assert_eq!(x.sample_rate, 8_000_000);
        assert_eq!(x.bb_filter_hz, 0);
        assert_eq!(x.lna_db, 40);
        assert_eq!(x.name, "145.500 MHz");
        assert!(!x.amp_was_on, "missing flag reads as off");
        assert!(!x.watch_ignored, "missing flag reads as not ignored");
        assert!(Favorites::from_json("not json").is_none());
    }
}
