//! Sorveglianza in the favourites tab: the toggle, its status, "Salta",
//! the two settings and the compact list of the watched channels. The watch
//! itself runs on the DSP thread (`engine::watch`); here the window only
//! follows its jumps (frequency, mode and width shown) without sending any
//! tuning command back.

use eframe::egui::{self, RichText, Ui};

use super::{fmt, theme, EtereApp};
use crate::config;
use crate::engine::watch::{WatchCmd, WatchTarget};
use crate::engine::Command;

#[derive(Default)]
pub struct WatchUi {
    /// `--watch-on` (screenshot runs): switch on once reception runs.
    pub pending_on: bool,
    seen_jump: u64,
    /// Local time of the latest transmission heard, per watched channel
    /// (stream time it refers to, "HH:MM:SS").
    heard_at: Vec<(Option<f64>, String)>,
}

impl EtereApp {
    /// Favourites inside the usable part of the band received now.
    fn watch_targets(&self) -> Vec<WatchTarget> {
        let (centre, rate) = (self.tuning.center, self.rate());
        self.favorites
            .list
            .iter()
            .filter(|f| etere_dsp::watch::in_band(f.vfo_hz, centre, rate))
            .map(|f| WatchTarget {
                name: f.name.clone(),
                freq_hz: f.vfo_hz,
                mode: config::mode_from_name(&f.mode).unwrap_or(etere_dsp::Mode::Nfm),
                bandwidth_hz: f.bandwidth_hz,
                ignored: f.watch_ignored,
            })
            .collect()
    }

    /// "Ignora" / "Sorveglia di nuovo" for the favourites at `freq_hz`:
    /// saved with them and, when the watch is on, applied at once.
    pub(super) fn set_watch_ignored(&mut self, freq_hz: f64, ignored: bool) {
        let mut changed = false;
        for f in self.favorites.list.iter_mut().filter(|f| (f.vfo_hz - freq_hz).abs() < 1.0) {
            changed |= f.watch_ignored != ignored;
            f.watch_ignored = ignored;
        }
        if changed {
            self.save_favorites();
        }
        self.send(Command::Watch(WatchCmd::Ignore(freq_hz, ignored)));
    }

    /// Switches Sorveglianza on, on the favourites inside the band.
    fn watch_on(&mut self, targets: Vec<WatchTarget>) {
        let Some(e) = &self.engine else { return };
        self.watch_ui.heard_at.clear();
        e.shared.watch.lock().unwrap_or_else(|p| p.into_inner()).request = targets;
        self.send(Command::Watch(WatchCmd::Config(self.settings.watch_open_db, self.settings.watch_hold_s)));
        self.send(Command::Watch(WatchCmd::On));
    }

    /// Follows the engine's jumps: the shown frequency, mode and width.
    pub(super) fn poll_watch(&mut self) {
        if self.watch_ui.pending_on && self.running() && !self.auto.running() && !self.scan.running() {
            self.watch_ui.pending_on = false;
            let t = self.watch_targets();
            self.watch_on(t);
        }
        let Some(e) = &self.engine else { return };
        let (seq, jump, on) = {
            let r = e.shared.watch.lock().unwrap_or_else(|p| p.into_inner());
            (r.jump_seq, r.jump, r.on)
        };
        if seq == self.watch_ui.seen_jump {
            if on {
                // The listening time shown moves with the stream.
                self.ctx.request_repaint_after(std::time::Duration::from_millis(500));
            }
            return;
        }
        self.watch_ui.seen_jump = seq;
        let Some((hz, mode, bw)) = jump else { return };
        // The engine already moved: only the window's copy follows.
        self.settings.mode = config::mode_name(mode).to_string();
        self.settings.bandwidths[config::mode_index(mode)] = bw;
        self.tuning.vfo = hz;
        self.settings.vfo_hz = hz;
        self.plot.ensure_visible(self.tuning.vfo, self.tuning.center, self.rate());
        // Like the user's retune: what follows a channel change (Auto's
        // management of the squelch threshold ends) happens here, but the
        // jump is not logged as the user's change.
        let now = self.controls();
        let was = std::mem::replace(&mut self.ctl_snap, now);
        if now.vfo != was.vfo || now.mode != was.mode || now.bw != was.bw {
            self.end_auto_squelch("Watch jump");
        }
    }

    pub(super) fn watch_box(&mut self, ui: &mut Ui) {
        let rep = self.engine.as_ref().map(|e| {
            let r = e.shared.watch.lock().unwrap_or_else(|p| p.into_inner());
            (r.on, r.channels.clone(), r.counters.clone(), r.skipped.clone(), r.listening, r.now_t - r.since_t, r.off_reason.clone(), r.now_t)
        });
        let (on, chans, counters, skipped, listening, listen_s, off_reason, now_t) =
            rep.unwrap_or((false, Vec::new(), Vec::new(), Vec::new(), None, 0.0, None, 0.0));
        let busy = self.auto.running() || self.scan.running();
        let targets = if on { Vec::new() } else { self.watch_targets() };
        let ignored_now = if on { chans.iter().filter(|c| c.ignored).count() } else { targets.iter().filter(|c| c.ignored).count() };
        let watched_now = if on { chans.len() } else { targets.len() } - ignored_now;
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let label = RichText::new("Watch").strong();
            let button = egui::Button::new(if on { label.color(egui::Color32::BLACK) } else { label }).selected(on);
            let button = if on { button.fill(theme::ACCENT) } else { button };
            let enabled = on || (self.running() && !busy && watched_now > 0);
            let mut r = ui.add_enabled(enabled, button);
            r = if busy && !on {
                r.on_disabled_hover_text("Not available during Auto or the scan")
            } else if !self.running() {
                r.on_disabled_hover_text("Start reception first")
            } else {
                r.on_hover_text(
                    "Watches the favourites that fall in the received band: when one starts transmitting \
                     listening moves there (frequency, mode, width). It changes neither gains nor amplifier. \
                     A new tuning switches it off.",
                )
            };
            if r.clicked() {
                if on {
                    self.send(Command::Watch(WatchCmd::Off));
                } else {
                    self.watch_on(targets.clone());
                }
            }
            if on && ui.add_enabled(listening.is_some(), egui::Button::new("Skip")).on_hover_text("Excludes this channel while Watch stays on").clicked() {
                self.send(Command::Watch(WatchCmd::Skip));
            }
            let held = listening.and_then(|k| chans.get(k)).map(|c| c.freq_hz);
            if on
                && ui
                    .add_enabled(held.is_some(), egui::Button::new("Ignore"))
                    .on_hover_text(
                        "Leaves this channel at once and never returns to it, next times too: \
                         the favourite stays marked «ignored». To undo: the favourite's «…» menu, «Watch again».",
                    )
                    .clicked()
            {
                if let Some(hz) = held {
                    self.set_watch_ignored(hz, true);
                }
            }
        });
        // Status line.
        let status = if on {
            match listening.and_then(|k| chans.get(k)) {
                Some(c) => {
                    let s = listen_s.max(0.0) as u64;
                    RichText::new(format!("listening: {} MHz · {} · for {}:{:02}", fmt::mhz(c.freq_hz, 4), c.name, s / 60, s % 60)).color(theme::OK)
                }
                None => RichText::new(format!("waiting: {}", watch_counts(watched_now, ignored_now))),
            }
        } else if !self.running() {
            RichText::new("reception stopped").weak()
        } else if targets.is_empty() {
            RichText::new("no favourites in the received band").weak()
        } else {
            match &off_reason {
                Some(r) => RichText::new(format!("off: {r}")).weak(),
                None => RichText::new(format!("in the received band: {}", watch_counts(watched_now, ignored_now))).weak(),
            }
        };
        ui.label(status);
        ui.horizontal(|ui| {
            ui.label("Threshold");
            let r1 = ui
                .add(egui::DragValue::new(&mut self.settings.watch_open_db).range(4.0..=20.0).speed(0.1).fixed_decimals(1).suffix(" dB"))
                .on_hover_text("Level over the noise near the channel that counts as a transmission");
            ui.label("Hold");
            let r2 = ui
                .add(egui::DragValue::new(&mut self.settings.watch_hold_s).range(0.0..=10.0).speed(0.1).fixed_decimals(1).suffix(" s"))
                .on_hover_text("After the end of a transmission it stays on the channel for this time before going back to waiting");
            if r1.changed() || r2.changed() {
                // DragValue steps of 0.5.
                self.settings.watch_open_db = (self.settings.watch_open_db * 2.0).round() / 2.0;
                self.settings.watch_hold_s = (self.settings.watch_hold_s * 2.0).round() / 2.0;
                self.send(Command::Watch(WatchCmd::Config(self.settings.watch_open_db, self.settings.watch_hold_s)));
            }
        });
        if !on {
            return;
        }
        // Local time of the latest transmission heard, per channel.
        self.watch_ui.heard_at.resize(chans.len(), (None, String::new()));
        for (k, c) in counters.iter().enumerate() {
            if let Some(slot) = self.watch_ui.heard_at.get_mut(k) {
                if c.last_heard_t != slot.0 {
                    let ago = c.last_heard_t.map_or(0.0, |t| (now_t - t).max(0.0));
                    *slot = (c.last_heard_t, local_hms(ago));
                }
            }
        }
        egui::ScrollArea::vertical().id_salt("watch_list").max_height(160.0).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            for (k, c) in chans.iter().enumerate() {
                let ct = counters.get(k).copied().unwrap_or_default();
                let skip = skipped.get(k).copied().unwrap_or(false) || c.ignored;
                let heard = if c.ignored {
                    "ignored".to_string()
                } else if skip {
                    "skipped".to_string()
                } else if ct.heard == 0 {
                    "never heard".to_string()
                } else {
                    format!(
                        "heard {} {}, last {}",
                        ct.heard,
                        if ct.heard == 1 { "time" } else { "times" },
                        self.watch_ui.heard_at.get(k).map_or("", |s| s.1.as_str())
                    )
                };
                let text = format!("{} · {} MHz · {heard}", c.name, fmt::mhz(c.freq_hz, 4));
                let t = RichText::new(text).size(11.5);
                let t = if listening == Some(k) {
                    t.color(theme::OK).strong()
                } else if skip {
                    t.weak().strikethrough()
                } else {
                    t
                };
                ui.add(egui::Label::new(t).truncate());
            }
        });
        ui.separator();
    }
}

/// "3 sorvegliati, 1 ignorato" (the ignored part only when there are some).
pub(super) fn watch_counts(watched: usize, ignored: usize) -> String {
    let w = format!("{watched} watched");
    match ignored {
        0 => w,
        1 => format!("{w}, 1 ignored"),
        n => format!("{w}, {n} ignored"),
    }
}

/// Local wall-clock time `ago_s` seconds ago, "HH:MM:SS".
fn local_hms(ago_s: f64) -> String {
    #[cfg(windows)]
    let secs_of_day = {
        use windows_sys::Win32::Foundation::SYSTEMTIME;
        use windows_sys::Win32::System::SystemInformation::GetLocalTime;
        let mut t = SYSTEMTIME { wYear: 0, wMonth: 0, wDayOfWeek: 0, wDay: 0, wHour: 0, wMinute: 0, wSecond: 0, wMilliseconds: 0 };
        // SAFETY: GetLocalTime only writes the SYSTEMTIME it is given.
        unsafe { GetLocalTime(&mut t) };
        t.wHour as f64 * 3600.0 + t.wMinute as f64 * 60.0 + t.wSecond as f64 + t.wMilliseconds as f64 / 1000.0
    };
    #[cfg(not(windows))]
    let secs_of_day = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()).rem_euclid(86_400.0);
    let s = (secs_of_day - ago_s).rem_euclid(86_400.0) as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}
