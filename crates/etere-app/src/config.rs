//! Persistent settings (JSON in the user's config directory).

use etere_dsp::{DenoiseMethod, Mode};

use crate::engine::digital::DigitalSetting;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Sample rates accepted anywhere (simulation and command line), Hz.
pub const SAMPLE_RATES: [u32; 7] = [
    2_000_000, 4_000_000, 8_000_000, 10_000_000, 12_500_000, 16_000_000, 20_000_000,
];
/// Sample rates offered with the real board: the HackRF documentation advises
/// against less than 8 MS/s (the analog filter does not go below 1.75 MHz,
/// so lower rates alias neighbouring signals in).
pub const HW_SAMPLE_RATES: [u32; 5] = [8_000_000, 10_000_000, 12_500_000, 16_000_000, 20_000_000];
pub const HW_MIN_RATE: u32 = 8_000_000;
/// Noise reduction choices: key (settings, `--denoise`), label, method.
pub const DENOISE: [(&str, &str, Option<DenoiseMethod>); 5] = [
    ("spenta", "Off", None),
    ("leggera", "Spectral light", Some(DenoiseMethod::Spectral(0.0))),
    ("media", "Spectral medium", Some(DenoiseMethod::Spectral(0.5))),
    ("forte", "Spectral strong", Some(DenoiseMethod::Spectral(1.0))),
    ("neurale", "Neural", Some(DenoiseMethod::Neural)),
];

/// The `DENOISE` key closest to a method (a spectral strength to the
/// nearest of the three).
pub fn denoise_key(m: Option<DenoiseMethod>) -> &'static str {
    match m {
        None => DENOISE[0].0,
        Some(DenoiseMethod::Neural) => DENOISE[4].0,
        Some(DenoiseMethod::Spectral(s)) if s < 0.25 => DENOISE[1].0,
        Some(DenoiseMethod::Spectral(s)) if s < 0.75 => DENOISE[2].0,
        Some(DenoiseMethod::Spectral(_)) => DENOISE[3].0,
    }
}

/// The method of a `DENOISE` key: `None` if unknown, `Some(None)` = off.
pub fn denoise_method(key: &str) -> Option<Option<DenoiseMethod>> {
    DENOISE.iter().find(|d| d.0.eq_ignore_ascii_case(key)).map(|d| d.2)
}

/// Smallest window (points) at which every text, table and control fits
/// without truncation, overlap or mid-phrase wrapping (verified with
/// screenshots at 1280x800, 1600x900 and 1920x1080).
pub const MIN_WINDOW: [f32; 2] = [1280.0, 760.0];
/// Left panel: controls with sliders long enough to use comfortably.
pub const SIDE_PANEL_MIN: f32 = 300.0;
pub const SIDE_PANEL_MAX: f32 = 440.0;
pub const SIDE_PANEL_DEFAULT: f32 = 320.0;
/// Right panel: the scan table needs ~360 px (type column flexible).
pub const RIGHT_PANEL_MIN: f32 = 360.0;
pub const RIGHT_PANEL_MAX: f32 = 600.0;
pub const RIGHT_PANEL_DEFAULT: f32 = 380.0;
/// Body of the "Digitale" panel under the waterfall, points (the plots
/// above keep at least `PLOTS_MIN_H`).
pub const DIGITAL_PANEL_MIN: f32 = 140.0;
pub const DIGITAL_PANEL_MAX: f32 = 700.0;
pub const DIGITAL_PANEL_DEFAULT: f32 = 220.0;
pub const PLOTS_MIN_H: f32 = 240.0;

/// A latitude / longitude pair in range.
pub fn valid_position(lat: f64, lon: f64) -> bool {
    lat.is_finite() && lon.is_finite() && (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon)
}

/// Version of the panel layout; older saved widths are migrated.
pub const LAYOUT_VERSION: u32 = 2;
pub const FFT_SIZES: [usize; 7] = [1024, 2048, 4096, 8192, 16384, 32768, 65536];
/// 8.33 kHz is exactly 25 kHz / 3 (aeronautical channel spacing).
pub const STEP_8_33: f64 = 25_000.0 / 3.0;
pub const TUNING_STEPS: [f64; 10] = [
    10.0, 100.0, 1_000.0, 5_000.0, 6_250.0, STEP_8_33, 10_000.0, 12_500.0, 25_000.0, 100_000.0,
];
/// Baseband filter values of the MAX2837 (same list as the driver).
pub use etere_hackrf::protocol::BASEBAND_FILTER_BANDWIDTHS as BASEBAND_FILTERS;

/// Filters selectable at a sample rate: those <= 0.75 x rate.
pub fn filters_for_rate(rate: u32) -> impl Iterator<Item = u32> {
    BASEBAND_FILTERS.into_iter().filter(move |&f| f as u64 * 4 <= rate as u64 * 3)
}

/// The tuning step from the list closest to `v` (tolerates float noise from JSON).
pub fn canonical_step(v: f64) -> Option<f64> {
    TUNING_STEPS.into_iter().find(|&s| (s - v).abs() < 1e-6 * s.max(1.0))
}

pub fn mode_name(m: Mode) -> &'static str {
    match m {
        Mode::Wfm => "WFM",
        Mode::Nfm => "NFM",
        Mode::Am => "AM",
        Mode::Usb => "USB",
        Mode::Lsb => "LSB",
    }
}

pub fn mode_from_name(s: &str) -> Option<Mode> {
    Mode::ALL.into_iter().find(|&m| mode_name(m) == s)
}

pub fn mode_index(m: Mode) -> usize {
    Mode::ALL.iter().position(|&x| x == m).unwrap_or(1)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// Tuned (VFO) frequency, Hz.
    pub vfo_hz: f64,
    /// Hardware centre frequency, Hz.
    pub center_hz: f64,
    pub mode: String,
    /// Channel bandwidth per mode, in `Mode::ALL` order, Hz.
    pub bandwidths: [f32; 5],
    pub squelch_on: bool,
    pub squelch_db: f32,
    /// Squelch "automatico" (true: the noise squelch in NFM, a threshold
    /// that follows the noise beside the channel in the other modes) or
    /// "manuale" (the threshold `squelch_db`). The former `squelch_type`
    /// field of older files is ignored.
    pub squelch_auto: bool,
    /// 0..=1 (perceptual; squared before use).
    pub volume: f32,
    /// Speech noise reduction: a key of `DENOISE` ("spenta" = off).
    pub denoise: String,
    /// NFM voice de-emphasis; FM click (phase slip) canceller.
    pub nfm_deemphasis: bool,
    pub fm_declick: bool,
    pub lna_db: u8,
    pub vga_db: u8,
    pub sample_rate: u32,
    /// Baseband filter, Hz; 0 = automatic (widest allowed <= 0.75 x rate).
    pub bb_filter_hz: u32,
    pub fft_size: usize,
    /// Spectrum frames per second.
    pub fps: u32,
    /// Spectrum averaging, 0 (none) ..= 0.95 (heavy).
    pub averaging: f32,
    pub db_min: f32,
    pub db_max: f32,
    pub step_hz: f64,
    /// Visible span of the plot, Hz (0 = whole band).
    pub view_span_hz: f64,
    // Window layout.
    pub window_w: f32,
    pub window_h: f32,
    pub side_panel_w: f32,
    /// Fraction of the plot height given to the spectrum (rest: waterfall).
    pub spectrum_frac: f32,
    /// Right-hand panel (favourites / scan).
    pub right_panel_open: bool,
    pub right_panel_w: f32,
    /// 0 = Preferiti, 1 = Scansione, 2 = Digitale.
    pub right_tab: u8,
    /// Side panel sections unfolded (source, demodulation, audio, gain, display).
    pub sections_open: [bool; 5],
    /// Auto and the scan may try the RF amplifier (user option, off by default).
    pub amp_auto_allowed: bool,
    /// Sorveglianza: opening threshold over the local noise (dB) and hold (s).
    pub watch_open_db: f32,
    pub watch_hold_s: f32,
    /// Layout version of the saved panel widths (missing in old files: 0).
    #[serde(default)]
    pub layout_version: u32,
    /// Oscillator correction of the board, ppm (positive: the board reads
    /// low); see `crate::freqcorr`.
    pub freq_correction_ppm: f32,
    /// Folder of the audio recordings (created on first use).
    pub recordings_dir: String,
    /// Digital decoding of the tuned channel: "Automatico", "Spento",
    /// "DMR", "TETRA".
    pub digital: String,
    /// "Digitale" panel under the waterfall: body open (only the user opens
    /// or closes it) and the body's height, points.
    pub digital_panel_open: bool,
    pub digital_panel_h: f32,
    /// Receiver position typed by the user, decimal degrees (distances and
    /// the centre of the map). Kept on this PC only; never logged.
    pub receiver_lat: Option<f64>,
    pub receiver_lon: Option<f64>,
    /// "Cartina": the base map under the radar-style maps (one setting
    /// for all of them); off by default.
    pub base_map: bool,
    /// TETRA voice timeslot ("Intervallo" in the Digitale tab): 0 = auto,
    /// 1-4 = that timeslot only. For the program, not per frequency.
    pub tetra_slot: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            vfo_hz: 100_000_000.0,
            center_hz: 99_750_000.0,
            mode: "WFM".into(),
            bandwidths: Mode::ALL.map(|m| m.default_bandwidth()),
            squelch_on: false,
            squelch_db: -60.0,
            squelch_auto: true,
            volume: 0.6,
            denoise: DENOISE[0].0.to_string(),
            nfm_deemphasis: true,
            fm_declick: true,
            lna_db: 16,
            vga_db: 20,
            sample_rate: 8_000_000,
            bb_filter_hz: 0,
            fft_size: 8192,
            fps: 30,
            averaging: 0.5,
            db_min: -100.0,
            db_max: -20.0,
            step_hz: 100_000.0,
            view_span_hz: 0.0,
            window_w: 1600.0,
            window_h: 900.0,
            side_panel_w: SIDE_PANEL_DEFAULT,
            spectrum_frac: 0.42,
            right_panel_open: true,
            right_panel_w: RIGHT_PANEL_DEFAULT,
            right_tab: 0,
            sections_open: [true, true, true, true, false],
            amp_auto_allowed: false,
            watch_open_db: 8.0,
            watch_hold_s: 3.0,
            layout_version: LAYOUT_VERSION,
            freq_correction_ppm: 0.0,
            recordings_dir: default_recordings_dir(),
            digital: DigitalSetting::Auto.key().to_string(),
            digital_panel_open: false,
            digital_panel_h: DIGITAL_PANEL_DEFAULT,
            receiver_lat: None,
            receiver_lon: None,
            base_map: false,
            tetra_slot: 0,
        }
    }
}

impl Settings {
    pub fn mode(&self) -> Mode {
        mode_from_name(&self.mode).unwrap_or(Mode::Nfm)
    }

    pub fn digital(&self) -> DigitalSetting {
        DigitalSetting::from_key(&self.digital).unwrap_or_default()
    }

    pub fn bandwidth(&self) -> f32 {
        self.bandwidths[mode_index(self.mode())]
    }

    /// Clamps every field to a sane range (the file may have been edited by hand).
    pub fn sanitize(&mut self) {
        let d = Settings::default();
        // Older versions offered 2 and 4 MS/s: migrate them (and anything
        // unknown) to the 8 MS/s minimum advised for the board.
        if !HW_SAMPLE_RATES.contains(&self.sample_rate) {
            self.sample_rate = HW_MIN_RATE;
        }
        self.bb_filter_hz = sanitize_filter(self.bb_filter_hz, self.sample_rate);
        if !FFT_SIZES.contains(&self.fft_size) {
            self.fft_size = d.fft_size;
        }
        if mode_from_name(&self.mode).is_none() {
            self.mode = d.mode.clone();
        }
        use crate::tuning::{MAX_HZ, MIN_HZ};
        if !self.vfo_hz.is_finite() || !(MIN_HZ..=MAX_HZ).contains(&self.vfo_hz) {
            self.vfo_hz = d.vfo_hz;
        }
        if !self.center_hz.is_finite() || !(MIN_HZ..=MAX_HZ).contains(&self.center_hz) {
            self.center_hz = self.vfo_hz - 250e3;
        }
        for (b, m) in self.bandwidths.iter_mut().zip(Mode::ALL) {
            if !b.is_finite() || *b <= 0.0 {
                *b = m.default_bandwidth();
            }
        }
        self.squelch_db = self.squelch_db.clamp(-130.0, 0.0);
        self.volume = self.volume.clamp(0.0, 1.0);
        if denoise_method(&self.denoise).is_none() {
            self.denoise = d.denoise;
        }
        self.lna_db = (self.lna_db.min(40) / 8) * 8;
        self.vga_db = (self.vga_db.min(62) / 2) * 2;
        self.fps = self.fps.clamp(10, 60);
        let w = etere_dsp::watch::Config { open_db: self.watch_open_db, hold_s: self.watch_hold_s as f64 }.clamped();
        (self.watch_open_db, self.watch_hold_s) = (w.open_db, w.hold_s as f32);
        self.averaging = self.averaging.clamp(0.0, 0.95);
        self.db_max = self.db_max.clamp(-100.0, 20.0);
        self.db_min = self.db_min.clamp(-160.0, self.db_max - 10.0);
        self.step_hz = canonical_step(self.step_hz).unwrap_or(d.step_hz);
        // Widths saved by the first layout (left ~270, right ~500) are
        // replaced by the new defaults once; later the user's widths stay.
        if self.layout_version < LAYOUT_VERSION {
            self.side_panel_w = SIDE_PANEL_DEFAULT;
            self.right_panel_w = RIGHT_PANEL_DEFAULT;
            self.layout_version = LAYOUT_VERSION;
        }
        self.right_panel_w = self.right_panel_w.clamp(RIGHT_PANEL_MIN, RIGHT_PANEL_MAX);
        self.right_tab = self.right_tab.min(2);
        if self.tetra_slot > 4 {
            self.tetra_slot = 0;
        }
        if DigitalSetting::from_key(&self.digital).is_none() {
            self.digital = d.digital.clone();
        }
        if !self.view_span_hz.is_finite() || self.view_span_hz < 0.0 {
            self.view_span_hz = 0.0;
        }
        self.window_w = self.window_w.clamp(MIN_WINDOW[0], 7680.0);
        self.window_h = self.window_h.clamp(MIN_WINDOW[1], 4320.0);
        self.side_panel_w = self.side_panel_w.clamp(SIDE_PANEL_MIN, SIDE_PANEL_MAX);
        self.spectrum_frac = self.spectrum_frac.clamp(0.15, 0.85);
        if !self.digital_panel_h.is_finite() {
            self.digital_panel_h = DIGITAL_PANEL_DEFAULT;
        }
        self.digital_panel_h = self.digital_panel_h.clamp(DIGITAL_PANEL_MIN, DIGITAL_PANEL_MAX);
        if !matches!((self.receiver_lat, self.receiver_lon), (Some(a), Some(o)) if valid_position(a, o)) {
            (self.receiver_lat, self.receiver_lon) = (None, None);
        }
        self.freq_correction_ppm = crate::freqcorr::clamp(self.freq_correction_ppm);
        if self.recordings_dir.trim().is_empty() {
            self.recordings_dir = default_recordings_dir();
        }
    }
}

/// `<Documents>/Etere/recordings` (or next to the settings if there is
/// no Documents folder); see [`recordings_dir_in`].
pub fn default_recordings_dir() -> String {
    recordings_dir_in(&dirs::document_dir().or_else(dirs::config_dir).unwrap_or_default().join("Etere")).display().to_string()
}

/// The recordings folder of the versions with the Italian interface.
const OLD_RECORDINGS: &str = "registrazioni";

/// The recordings folder inside `base`: `recordings` for a new
/// installation; the old `registrazioni` while it exists and `recordings`
/// does not (the user's recordings stay where they are).
pub fn recordings_dir_in(base: &std::path::Path) -> PathBuf {
    let (new, old) = (base.join("recordings"), base.join(OLD_RECORDINGS));
    if old.is_dir() && !new.exists() {
        old
    } else {
        new
    }
}

/// A manual filter must be one of the allowed values and <= 0.75 x rate;
/// otherwise automatic (0).
pub fn sanitize_filter(hz: u32, rate: u32) -> u32 {
    if hz != 0 && filters_for_rate(rate).any(|f| f == hz) {
        hz
    } else {
        0
    }
}

pub fn config_dir() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("Etere"))
}

/// The settings file. `impostazioni.json` is its old name: read when the
/// new file is missing, never written, renamed or removed.
fn path() -> Option<PathBuf> {
    config_dir().map(|d| d.join(SETTINGS_FILE))
}

pub const SETTINGS_FILE: &str = "settings.json";
pub const OLD_SETTINGS_FILE: &str = "impostazioni.json";

/// The file to read in `dir`: `new` if it exists, else `old` if that
/// exists (a configuration from before the English names), else `new`.
pub fn read_path(dir: &std::path::Path, new: &str, old: &str) -> PathBuf {
    let n = dir.join(new);
    let o = dir.join(old);
    if !n.exists() && o.exists() {
        o
    } else {
        n
    }
}

/// Writes `text` to `p` atomically (temp file + rename).
pub fn write_atomic(p: &std::path::Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = p.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, p)
}

/// Loads the settings, falling back to defaults on any problem.
pub fn load() -> Settings {
    let mut s = config_dir()
        .map(|d| read_path(&d, SETTINGS_FILE, OLD_SETTINGS_FILE))
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str::<Settings>(&t).ok())
        .unwrap_or_default();
    s.sanitize();
    s
}

/// Writes the settings atomically (temp file + rename). Errors are ignored:
/// losing a settings write is not worth bothering the user about.
pub fn save(s: &Settings) {
    let Some(p) = path() else { return };
    let Ok(text) = serde_json::to_string_pretty(s) else { return };
    let _ = write_atomic(&p, &text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_sanitize() {
        let mut s = Settings { sample_rate: 3, lna_db: 39, vga_db: 63, ..Settings::default() };
        s.sanitize();
        assert_eq!(s.sample_rate, 8_000_000);
        assert_eq!(s.lna_db, 32);
        assert_eq!(s.vga_db, 62);
        let t = serde_json::to_string(&s).unwrap();
        let back: Settings = serde_json::from_str(&t).unwrap();
        assert_eq!(back, s);
        // Missing fields fall back to defaults.
        let partial: Settings = serde_json::from_str(r#"{"mode":"AM"}"#).unwrap();
        assert_eq!(partial.mode(), Mode::Am);
        assert_eq!(partial.fft_size, Settings::default().fft_size);
    }

    /// Sorveglianza's threshold and hold are saved with the settings, are
    /// clamped to their ranges and default for files without them.
    #[test]
    fn watch_settings_persist() {
        let mut s = Settings { watch_open_db: 12.5, watch_hold_s: 5.0, ..Settings::default() };
        s.sanitize();
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!((back.watch_open_db, back.watch_hold_s), (12.5, 5.0));
        let mut wild = Settings { watch_open_db: 99.0, watch_hold_s: -1.0, ..Settings::default() };
        wild.sanitize();
        assert_eq!((wild.watch_open_db, wild.watch_hold_s), (20.0, 0.0));
        let old: Settings = serde_json::from_str(r#"{"mode":"AM"}"#).unwrap();
        assert_eq!((old.watch_open_db, old.watch_hold_s), (8.0, 3.0));
    }

    /// The TETRA timeslot choice is saved; files without it, or with a
    /// value out of range, read "auto" (0).
    #[test]
    fn tetra_slot_persists() {
        let mut s = Settings { tetra_slot: 2, ..Settings::default() };
        s.sanitize();
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back.tetra_slot, 2);
        let old: Settings = serde_json::from_str(r#"{"mode":"AM"}"#).unwrap();
        assert_eq!(old.tetra_slot, 0);
        let mut wild: Settings = serde_json::from_str(r#"{"tetra_slot":9}"#).unwrap();
        wild.sanitize();
        assert_eq!(wild.tetra_slot, 0);
    }

    /// The squelch is automatic by default, for new and existing users; a
    /// file of the previous version (with `squelch_type`) loads, keeps the
    /// on/off checkbox and its threshold; the choice is saved.
    #[test]
    fn squelch_auto_default_and_old_files() {
        assert!(Settings::default().squelch_auto);
        assert!(!Settings::default().squelch_on);
        for (on, kind) in [(true, "livello"), (false, "livello"), (true, "fruscio"), (false, "boh")] {
            let t = format!(r#"{{"mode":"NFM","squelch_on":{on},"squelch_db":-70.0,"squelch_type":"{kind}"}}"#);
            let mut old: Settings = serde_json::from_str(&t).unwrap();
            old.sanitize();
            assert!(old.squelch_auto, "{t}");
            assert_eq!(old.squelch_on, on, "{t}");
            assert_eq!(old.squelch_db, -70.0);
        }
        let s = Settings { squelch_auto: false, squelch_on: true, ..Settings::default() };
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert!(!back.squelch_auto);
        assert!(back.squelch_on);
        assert!(!serde_json::to_string(&s).unwrap().contains("squelch_type"));
    }

    #[test]
    fn migrates_low_rates_and_bad_filters() {
        // A file written by the previous version (no filter field, 2 MS/s).
        let old = r#"{"vfo_hz":145500000.0,"center_hz":145250000.0,"mode":"NFM","sample_rate":2000000,"step_hz":12500.0}"#;
        let mut s: Settings = serde_json::from_str(old).unwrap();
        s.sanitize();
        assert_eq!(s.sample_rate, 8_000_000);
        assert_eq!(s.bb_filter_hz, 0);
        assert_eq!(s.vfo_hz, 145.5e6);
        for r in [4_000_000, 3_000_000] {
            let mut s = Settings { sample_rate: r, ..Settings::default() };
            s.sanitize();
            assert_eq!(s.sample_rate, 8_000_000);
        }
        // Manual filter kept if allowed, dropped to automatic otherwise.
        let mut s = Settings { sample_rate: 8_000_000, bb_filter_hz: 1_750_000, ..Settings::default() };
        s.sanitize();
        assert_eq!(s.bb_filter_hz, 1_750_000);
        let mut s = Settings { sample_rate: 8_000_000, bb_filter_hz: 7_000_000, ..Settings::default() };
        s.sanitize();
        assert_eq!(s.bb_filter_hz, 0, "7 MHz > 0.75 x 8 MS/s");
        let mut s = Settings { bb_filter_hz: 1_234_567, ..Settings::default() };
        s.sanitize();
        assert_eq!(s.bb_filter_hz, 0);
        assert_eq!(filters_for_rate(8_000_000).last(), Some(6_000_000));
        assert_eq!(filters_for_rate(20_000_000).last(), Some(15_000_000));
    }

    #[test]
    fn migrates_old_panel_widths_once() {
        // First layout: left 270, right 500, no layout version.
        let mut s: Settings = serde_json::from_str(r#"{"side_panel_w":270.0,"right_panel_w":500.0}"#).unwrap();
        assert_eq!(s.layout_version, 0);
        s.sanitize();
        assert_eq!((s.side_panel_w, s.right_panel_w), (SIDE_PANEL_DEFAULT, RIGHT_PANEL_DEFAULT));
        // Widths the user chose afterwards stay.
        let mut t: Settings = serde_json::from_str(&serde_json::to_string(&Settings { side_panel_w: 350.0, right_panel_w: 420.0, ..s }).unwrap()).unwrap();
        t.sanitize();
        assert_eq!((t.side_panel_w, t.right_panel_w), (350.0, 420.0));
    }

    #[test]
    fn old_file_without_new_fields_loads() {
        // Written by the previous version: no ppm, no recordings folder.
        let old = r#"{"vfo_hz":391000000.0,"center_hz":390750000.0,"mode":"NFM","sample_rate":8000000,"sections_open":[true,true,true,true,false],"layout_version":2}"#;
        let mut s: Settings = serde_json::from_str(old).unwrap();
        s.sanitize();
        assert_eq!(s.freq_correction_ppm, 0.0);
        assert_eq!(s.recordings_dir, default_recordings_dir());
        assert!(s.recordings_dir.ends_with("recordings") || s.recordings_dir.ends_with(OLD_RECORDINGS));
        assert_eq!(s.vfo_hz, 391e6);
        // Out of range values are clamped.
        let mut s: Settings = serde_json::from_str(r#"{"freq_correction_ppm":500.0,"recordings_dir":""}"#).unwrap();
        s.sanitize();
        assert_eq!(s.freq_correction_ppm, 100.0);
        assert_eq!(s.recordings_dir, default_recordings_dir());
    }

    #[test]
    fn step_8_33_survives_json() {
        let s = Settings { step_hz: STEP_8_33, ..Settings::default() };
        let mut back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        back.sanitize();
        assert_eq!(back.step_hz, STEP_8_33);
        let mut rounded: Settings = serde_json::from_str(r#"{"step_hz":8333.3333333}"#).unwrap();
        rounded.sanitize();
        assert_eq!(rounded.step_hz, STEP_8_33);
    }

    /// The English file names: the old file is read only when the new one is
    /// missing; with both, the new one wins.
    #[test]
    fn read_path_prefers_the_new_name() {
        let dir = std::env::temp_dir().join(format!("etere_read_path_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_path(&dir, SETTINGS_FILE, OLD_SETTINGS_FILE), dir.join(SETTINGS_FILE), "neither: the new name");
        std::fs::write(dir.join(OLD_SETTINGS_FILE), "{}").unwrap();
        assert_eq!(read_path(&dir, SETTINGS_FILE, OLD_SETTINGS_FILE), dir.join(OLD_SETTINGS_FILE), "only the old one");
        std::fs::write(dir.join(SETTINGS_FILE), "{}").unwrap();
        assert_eq!(read_path(&dir, SETTINGS_FILE, OLD_SETTINGS_FILE), dir.join(SETTINGS_FILE), "both: the new one");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// New installation: `recordings`; an existing `registrazioni` alone is
    /// kept; with both, `recordings`. A stored folder is never changed.
    #[test]
    fn recordings_folder_default() {
        let base = std::env::temp_dir().join(format!("etere_rec_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        assert_eq!(recordings_dir_in(&base), base.join("recordings"));
        std::fs::create_dir(base.join(OLD_RECORDINGS)).unwrap();
        assert_eq!(recordings_dir_in(&base), base.join(OLD_RECORDINGS));
        std::fs::create_dir(base.join("recordings")).unwrap();
        assert_eq!(recordings_dir_in(&base), base.join("recordings"));
        std::fs::remove_dir_all(&base).unwrap();
        let mut s: Settings = serde_json::from_str(r#"{"recordings_dir":"D:\\mine\\rec"}"#).unwrap();
        s.sanitize();
        assert_eq!(s.recordings_dir, "D:\\mine\\rec");
    }
}
