//! Recording button (audio section) and the "Registrazioni" section: folder,
//! free space, the latest recordings with playback. The folder is scanned
//! only when a recording stops, when the section is opened or the folder
//! changes, never per frame.

use std::path::{Path, PathBuf};
use std::time::Duration;

use eframe::egui::{self, RichText, Ui};

use super::{fmt, theme, EtereApp};
use crate::recorder;

/// Recordings listed.
const LIST_MAX: usize = 30;

pub struct RecEntry {
    path: PathBuf,
    /// "07/12 03:15:02", "145.5000 MHz", "NFM" (or the file name).
    when: String,
    freq: String,
    mode: String,
    seconds: f64,
}

#[derive(Default)]
pub struct RecUi {
    rec: Option<recorder::Recording>,
    list: Vec<RecEntry>,
    free_gb: Option<f64>,
    /// The list must be read again before it is shown.
    stale: bool,
    was_open: bool,
    playing: Option<PathBuf>,
    message: Option<String>,
}

/// m:ss
fn mss(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

/// Splits `AAAA-MM-GG_HHMMSS_<MHz>_<mode>[_n].wav`.
fn parse_name(name: &str) -> Option<(String, String, String)> {
    let stem = name.strip_suffix(".wav")?;
    let mut it = stem.split('_');
    let date = it.next()?;
    let time = it.next()?;
    let mhz: f64 = it.next()?.parse().ok()?;
    let mode = it.next()?.to_string();
    let d: Vec<&str> = date.split('-').collect();
    if d.len() != 3 || time.len() != 6 {
        return None;
    }
    Some((format!("{}/{} {}:{}:{}", d[2], d[1], &time[0..2], &time[2..4], &time[4..6]), fmt::mhz(mhz * 1e6, 4) + " MHz", mode))
}

/// The newest `LIST_MAX` WAV files of `dir`, newest first.
fn scan_dir(dir: &Path) -> Vec<RecEntry> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<(std::time::SystemTime, PathBuf, u64)> = rd
        .filter_map(|e| {
            let e = e.ok()?;
            let p = e.path();
            if !p.extension().is_some_and(|x| x.eq_ignore_ascii_case("wav")) {
                return None;
            }
            let m = e.metadata().ok()?;
            Some((m.modified().unwrap_or(std::time::UNIX_EPOCH), p, m.len()))
        })
        .collect();
    v.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    v.truncate(LIST_MAX);
    v.into_iter()
        .map(|(_, path, len)| {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let (when, freq, mode) = parse_name(&name).unwrap_or((name, String::new(), String::new()));
            RecEntry { path, when, freq, mode, seconds: recorder::seconds_from_size(len) }
        })
        .collect()
}

/// Free space on the disk holding `dir` (or its nearest existing parent), GB.
#[cfg(windows)]
fn free_gb(dir: &Path) -> Option<f64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let mut p = dir;
    while !p.exists() {
        p = p.parent()?;
    }
    let wide: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut free: u64 = 0;
    // SAFETY: a NUL-terminated path; the call writes only the counters it is given.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then(|| free as f64 / 1e9)
}

#[cfg(not(windows))]
fn free_gb(_dir: &Path) -> Option<f64> {
    None
}

impl EtereApp {
    fn rec_dir(&self) -> PathBuf {
        PathBuf::from(self.settings.recordings_dir.trim())
    }

    /// Every frame: the recording ends with the reception, the playback
    /// state follows the player; a slow repaint keeps the timer moving.
    pub(super) fn poll_recording(&mut self, ctx: &egui::Context) {
        if self.rec.rec.is_some() && !self.running() {
            self.stop_recording();
        }
        if self.rec.playing.is_some() && (!recorder::playing() || !self.running()) {
            recorder::stop_playback();
            self.rec.playing = None;
        }
        if self.rec.rec.is_some() || self.rec.playing.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }

    fn stop_recording(&mut self) {
        if let Some(r) = self.rec.rec.take() {
            let fin = r.stop();
            self.rec.message = Some(match (&fin.error, fin.kept) {
                (Some(e), _) => format!("Write error: {e}"),
                (None, false) => "No audio recorded (squelch always closed): no file.".into(),
                (None, true) if fin.dropped > 0 => format!("Recorded {} ({} lost blocks).", mss(fin.seconds()), fin.dropped),
                (None, true) => format!("Recorded {}.", mss(fin.seconds())),
            });
            self.rec.stale = true;
        }
    }

    /// "Registra" / "Ferma (m:ss)" (plain words: the window font has no such symbols), next to the audio controls.
    pub(super) fn record_button(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            match &self.rec.rec {
                Some(r) => {
                    let text = RichText::new(format!("Stop ({})", mss(r.elapsed().as_secs_f64()))).color(theme::ERROR).strong();
                    if ui.button(text).on_hover_text(r.path().display().to_string()).clicked() {
                        self.stop_recording();
                    }
                }
                None => {
                    let b = ui
                        .add_enabled(self.running(), egui::Button::new(RichText::new("Record").color(theme::ERROR)))
                        .on_hover_text("Saves the audio you hear in a WAV file (without the silences with the squelch closed)")
                        .on_disabled_hover_text("Start reception to record");
                    if b.clicked() {
                        match recorder::start(&self.rec_dir(), self.tuning.vfo, self.mode()) {
                            Ok(r) => {
                                self.rec.rec = Some(r);
                                self.rec.message = None;
                            }
                            Err(e) => self.rec.message = Some(e),
                        }
                    }
                }
            }
            if let Some(m) = &self.rec.message {
                ui.label(RichText::new(m).size(11.5).weak());
            }
        });
    }

    /// The collapsible "Registrazioni" section (its open state is egui's,
    /// not part of the saved layout).
    pub(super) fn recordings_section(&mut self, ui: &mut Ui) {
        let r = egui::CollapsingHeader::new(RichText::new("Recordings").strong().color(theme::ACCENT))
            .id_salt("Recordings")
            .default_open(false)
            .show(ui, |ui| self.recordings_body(ui));
        let open = r.body_returned.is_some();
        if open && !self.rec.was_open {
            self.rec.stale = true;
        }
        self.rec.was_open = open;
    }

    fn recordings_body(&mut self, ui: &mut Ui) {
        if self.rec.stale {
            self.rec.stale = false;
            let dir = self.rec_dir();
            self.rec.list = scan_dir(&dir);
            self.rec.free_gb = free_gb(&dir);
        }
        ui.horizontal(|ui| {
            ui.label("Folder").on_hover_text("Where the recordings are saved");
            let w = (ui.available_width() - 100.0).max(60.0);
            let r = ui.add(egui::TextEdit::singleline(&mut self.settings.recordings_dir).desired_width(w));
            if r.lost_focus() {
                if self.settings.recordings_dir.trim().is_empty() {
                    self.settings.recordings_dir = crate::config::default_recordings_dir();
                }
                self.rec.stale = true;
            }
            if ui.button("Open folder").clicked() {
                let dir = self.rec_dir();
                match std::fs::create_dir_all(&dir) {
                    Ok(()) => {
                        let _ = std::process::Command::new("explorer").arg(&dir).spawn();
                    }
                    Err(e) => self.rec.message = Some(format!("folder not usable: {e}")),
                }
            }
        });
        if let Some(gb) = self.rec.free_gb {
            ui.label(RichText::new(format!("Free disk space: {} GB", fmt::num(gb, 1))).size(11.5).weak());
        }
        if self.rec.list.is_empty() {
            ui.label(RichText::new("No recordings").weak());
            return;
        }
        let running = self.running();
        let mut action: Option<Option<PathBuf>> = None;
        egui::Grid::new("recordings").num_columns(5).spacing([8.0, 3.0]).striped(true).show(ui, |ui| {
            for e in &self.rec.list {
                let this = self.rec.playing.as_deref() == Some(e.path.as_path());
                if this {
                    if ui.small_button(RichText::new("Stop").color(theme::ERROR)).on_hover_text("Stop listening").clicked() {
                        action = Some(None);
                    }
                } else if ui
                    .add_enabled(running, egui::Button::new("Listen").small())
                    .on_hover_text("Listen (replaces the live audio while it plays)")
                    .on_disabled_hover_text("Start reception to listen: playback uses its audio output")
                    .clicked()
                {
                    action = Some(Some(e.path.clone()));
                }
                ui.label(RichText::new(&e.when).size(12.0));
                ui.label(RichText::new(&e.freq).size(12.0));
                ui.label(RichText::new(&e.mode).size(12.0));
                ui.label(RichText::new(mss(e.seconds)).size(12.0));
                ui.end_row();
            }
        });
        match action {
            Some(Some(p)) => match recorder::play(&p) {
                Ok(()) => self.rec.playing = Some(p),
                Err(e) => {
                    self.rec.playing = None;
                    self.rec.message = Some(e);
                }
            },
            Some(None) => {
                recorder::stop_playback();
                self.rec.playing = None;
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_times() {
        let (w, f, m) = parse_name("2026-12-07_031502_145.5000_NFM.wav").unwrap();
        assert_eq!((w.as_str(), f.as_str(), m.as_str()), ("07/12 03:15:02", "145.5000 MHz", "NFM"));
        assert!(parse_name("other.wav").is_none());
        assert_eq!(mss(83.4), "1:23");
        assert_eq!(mss(0.2), "0:00");
    }
}
