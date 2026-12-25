//! Side panel: source, demodulation (with Auto), audio, gains, spectrum
//! display. Sections fold; their state is saved. Explanations live in
//! hover texts so the default layout fits an 800 px tall window.

use eframe::egui::{self, RichText, Slider, Ui};
use etere_dsp::Mode;

use super::{fmt, theme, EtereApp};
use crate::autologic::AutoView;
use crate::config::{self, mode_index, FFT_SIZES, TUNING_STEPS};
use crate::engine::Command;
use crate::source::SourceKind;

/// Approximate channel rate the DSP uses for a mode (for the bandwidth range).
fn channel_rate(m: Mode) -> f64 {
    if m.is_wide() {
        250_000.0
    } else {
        48_000.0
    }
}

/// Width of the label column and of the value box of the slider rows.
const LABEL_W: f32 = 100.0;
/// Value box plus the gap before it (a little more than "180.0 kHz" needs,
/// so a row never asks the resizable panel for more width).
const VALUE_W: f32 = 86.0;

/// Value box without a unit ("-130"), plus the gap before it.
const NARROW_VALUE_W: f32 = 60.0;
/// Hover texts of the automatic squelch (NFM, other modes) and of the choice.
const NOISE_SQUELCH_HOVER: &str = "Automatic: opens when a carrier silences the channel's hiss, with no threshold to set and no dependence on the gain";
const AUTO_LEVEL_HOVER: &str = "Automatic: the threshold is the noise measured in the spectrum beside the channel plus a margin, and follows frequency, width and gain by itself";
const SQUELCH_CHOICE_HOVER: &str = "Automatic: the squelch adjusts itself. Manual: threshold in dBFS with the slider";

/// The fixed-width label column of a row.
fn label_cell(ui: &mut Ui, label: &str, hover: &str) {
    ui.allocate_ui_with_layout(egui::vec2(LABEL_W, 20.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_width(LABEL_W);
        ui.label(label).on_hover_text(hover);
    });
}

/// A slider row: fixed-width label, slider filling the rest, value box.
fn labeled(ui: &mut Ui, label: &str, hover: &str, add: impl FnOnce(&mut Ui) -> egui::Response) -> egui::Response {
    ui.horizontal(|ui| {
        label_cell(ui, label, hover);
        ui.spacing_mut().slider_width = (ui.available_width() - VALUE_W).max(40.0);
        add(ui)
    })
    .inner
}

pub const SEC_SOURCE: usize = 0;
pub const SEC_DEMOD: usize = 1;
pub const SEC_AUDIO: usize = 2;
pub const SEC_GAIN: usize = 3;
pub const SEC_DISPLAY: usize = 4;

impl EtereApp {
    pub(super) fn side_panel(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 5.0;
            // A small indent under the section titles leaves the width to the controls.
            ui.spacing_mut().indent = 10.0;
            self.section(ui, SEC_SOURCE, "Source", Self::source_section);
            self.section(ui, SEC_DEMOD, "Demodulation", Self::demod_section);
            self.section(ui, SEC_AUDIO, "Audio", Self::audio_section);
            self.section(ui, SEC_GAIN, "Gain", Self::gain_section);
            self.section(ui, SEC_DISPLAY, "Spectrum and waterfall", Self::display_section);
            self.recordings_section(ui);
            ui.add_space(6.0);
        });
    }

    fn section(&mut self, ui: &mut Ui, idx: usize, title: &str, body: fn(&mut Self, &mut Ui)) {
        let open = self.settings.sections_open[idx];
        let r = egui::CollapsingHeader::new(RichText::new(title).strong().color(theme::ACCENT))
            .id_salt(title)
            .open(Some(open))
            .show(ui, |ui| body(self, ui));
        if r.header_response.clicked() {
            self.settings.sections_open[idx] = !open;
        }
    }

    fn source_section(&mut self, ui: &mut Ui) {
        let running = self.running();
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal(|ui| {
                let mut kind = self.source_kind;
                ui.radio_value(&mut kind, SourceKind::HackRf, "HackRF One");
                ui.radio_value(&mut kind, SourceKind::Simulator, "Simulation");
                if crate::source::file::catalog().is_some() {
                    ui.radio_value(&mut kind, SourceKind::File, "Recording");
                }
                self.set_source_kind(kind);
            });
        });
        let scanning = self.scan.running();
        ui.add_enabled_ui(!scanning, |ui| {
            ui.horizontal(|ui| {
                label_cell(ui, "Sample rate", "Samples per second of the HackRF: higher, more band visible");
                let cur = self.settings.sample_rate;
                let mut sel = cur;
                egui::ComboBox::from_id_salt("rate")
                    .selected_text(fmt::sample_rate(cur))
                    .show_ui(ui, |ui| {
                        for &r in self.rate_choices() {
                            ui.selectable_value(&mut sel, r, fmt::sample_rate(r));
                        }
                    })
                    .response
                    .on_hover_text(
                        "With the HackRF the minimum is 8 MS/s: below it, out-of-band signals fold back by aliasing.",
                    );
                if sel != cur {
                    self.cancel_auto("sample rate changed");
                    self.set_sample_rate(sel);
                }
            });
            ui.horizontal(|ui| {
                label_cell(ui, "Filter", "Analogue filter before the converter");
                let cur = self.settings.bb_filter_hz;
                let mut sel = cur;
                let auto = etere_hackrf::protocol::baseband_filter_for_sample_rate(self.settings.sample_rate);
                let label = |hz: u32| {
                    if hz == 0 {
                        format!("Automatic ({})", fmt::hz_short(auto as f64))
                    } else {
                        fmt::hz_short(hz as f64)
                    }
                };
                egui::ComboBox::from_id_salt("bbfilter")
                    .selected_text(label(cur))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut sel, 0, label(0));
                        for f in config::filters_for_rate(self.settings.sample_rate) {
                            ui.selectable_value(&mut sel, f, label(f));
                        }
                    })
                    .response
                    .on_hover_text(
                        "Baseband filter (analogue, before the converter). Narrower keeps out \
                         strong nearby signals when listening to one channel only (e.g. 8 MS/s with 1.75 MHz).",
                    );
                if sel != cur {
                    self.set_filter(sel);
                }
            });
        });
        ui.horizontal(|ui| {
            let tip = "Positive if the board reads low (real station at 391.0000 MHz seen at 390.9974 = +6.6 ppm)";
            ui.label("Frequency correction").on_hover_text(tip);
            let mut ppm = self.settings.freq_correction_ppm;
            let r = ui.add(
                egui::DragValue::new(&mut ppm)
                    .speed(0.1)
                    .range(-crate::freqcorr::MAX_PPM..=crate::freqcorr::MAX_PPM)
                    .fixed_decimals(1)
                    .suffix(" ppm"),
            );
            if r.on_hover_text(tip).changed() {
                self.set_freq_correction(ppm);
            }
        });
    }

    /// The frequency correction control (and the scan's "Apply
    /// correzione"): steps of 0.1 ppm, clamped; the board is retuned at once.
    pub(super) fn set_freq_correction(&mut self, ppm: f32) {
        self.settings.freq_correction_ppm = crate::freqcorr::clamp((ppm * 10.0).round() / 10.0);
        crate::freqcorr::set_ppm(self.settings.freq_correction_ppm);
        self.send(Command::Center(self.tuning.center as u64));
    }

    fn demod_section(&mut self, ui: &mut Ui) {
        let cur = self.mode();
        ui.horizontal(|ui| {
            for m in Mode::ALL {
                if ui.selectable_label(m == cur, config::mode_name(m)).clicked() && m != cur {
                    self.cancel_auto("mode changed by hand");
                    self.set_mode(m);
                }
            }
        });
        self.auto_controls(ui);
        let m = self.mode();
        let (lo, hi) = m.bandwidth_range(channel_rate(m));
        let idx = mode_index(m);
        let mut khz = self.settings.bandwidths[idx] / 1000.0;
        let r = labeled(ui, "Width", "Width of the channel", |ui| ui.add(
            Slider::new(&mut khz, lo / 1000.0..=hi / 1000.0)
                .suffix(" kHz")
                .fixed_decimals(1)
                .step_by(if hi > 50_000.0 { 5.0 } else { 0.5 }),
        ));
        if r.changed() {
            // The user's own width wins over the follower.
            self.stop_width_follow();
            self.settings.bandwidths[idx] = (khz * 1000.0).clamp(lo, hi);
            self.send(Command::Bandwidth(self.settings.bandwidths[idx]));
            self.fix_tuning();
        }
        ui.horizontal(|ui| {
            label_cell(ui, "Step", "Tuning step");
            egui::ComboBox::from_id_salt("step")
                .selected_text(fmt::hz_short(self.settings.step_hz))
                .show_ui(ui, |ui| {
                    for s in TUNING_STEPS {
                        ui.selectable_value(&mut self.settings.step_hz, s, fmt::hz_short(s));
                    }
                })
                .response
                .on_hover_text("Left/right arrows: one step (hold to scroll), with Shift ten.");
        });
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(LABEL_W, 20.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.set_min_width(LABEL_W);
                if ui.checkbox(&mut self.settings.squelch_on, "Squelch").changed() {
                    self.squelch_touched();
                    self.send(Command::Squelch(self.squelch()));
                }
            });
            // Automatic (every mode) or manual threshold.
            let auto = self.settings.squelch_auto;
            let mut a = auto;
            egui::ComboBox::from_id_salt("squelch_auto")
                .width(56.0)
                .selected_text(if auto { "auto" } else { "manual" })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut a, true, "automatic").on_hover_text(if self.mode() == Mode::Nfm { NOISE_SQUELCH_HOVER } else { AUTO_LEVEL_HOVER });
                    ui.selectable_value(&mut a, false, "manual").on_hover_text("Opens when the channel level exceeds the threshold chosen with the slider");
                })
                .response
                .on_hover_text(SQUELCH_CHOICE_HOVER);
            if a != auto {
                self.settings.squelch_auto = a;
                self.squelch_touched();
                self.send(Command::SquelchAuto(a));
            }
            ui.add_enabled_ui(self.settings.squelch_on, |ui| {
                if self.settings.squelch_auto {
                    // Read-only: what the squelch listens to now.
                    let (text, hover) = if self.mode() == Mode::Nfm {
                        ("on hiss".to_string(), NOISE_SQUELCH_HOVER)
                    } else {
                        let t = self.engine.as_ref().map_or(f32::NAN, |e| e.shared.stats.squelch_auto_dbfs.get());
                        (if t.is_finite() { format!("{} dBFS", fmt::num(t.round() as f64, 0)) } else { "measuring".to_string() }, AUTO_LEVEL_HOVER)
                    };
                    ui.label(RichText::new(text).weak()).on_hover_text(hover);
                    return;
                }
                // The row is shared with the choice: the value box drops its
                // unit (said in the hover text) to leave the slider room.
                ui.spacing_mut().slider_width = (ui.available_width() - NARROW_VALUE_W).max(40.0);
                let r = ui.add(Slider::new(&mut self.settings.squelch_db, -130.0..=0.0).fixed_decimals(0)).on_hover_text("Squelch threshold, dBFS");
                if r.changed() {
                    self.squelch_touched();
                    self.send(Command::Squelch(self.squelch()));
                }
            });
        });
    }

    fn audio_section(&mut self, ui: &mut Ui) {
        let mut pct = self.settings.volume * 100.0;
        if labeled(ui, "Volume", "Audio volume", |ui| ui.add(Slider::new(&mut pct, 0.0..=100.0).suffix(" %").fixed_decimals(0))).changed() {
            self.settings.volume = pct / 100.0;
            if let Some(e) = &self.engine {
                e.set_volume(self.volume_gain());
            }
        }
        self.record_button(ui);
        // Kept but inert in WFM (music): the DSP thread holds it off there.
        let wfm = self.mode() == Mode::Wfm;
        let hover = if wfm {
            "No effect in WFM (music)"
        } else {
            "Removes the hiss between words. Spectral: light, medium or strong. Neural (RNNoise): firmer,              sometimes makes the voice metallic. Try them on the station and keep the one that sounds best."
        };
        ui.add_enabled_ui(!wfm, |ui| {
            ui.horizontal(|ui| {
                label_cell(ui, "Noise red.", hover);
                let mut sel = self.settings.denoise.clone();
                let label = |k: &str| config::DENOISE.iter().find(|d| d.0 == k).map_or("?", |d| d.1);
                egui::ComboBox::from_id_salt("denoise")
                    .selected_text(label(&sel))
                    .show_ui(ui, |ui| {
                        for d in config::DENOISE {
                            ui.selectable_value(&mut sel, d.0.to_string(), d.1);
                        }
                    })
                    .response
                    .on_hover_text(hover)
                    .on_disabled_hover_text(hover);
                if sel != self.settings.denoise {
                    self.settings.denoise = sel;
                    self.send(Command::Denoise(self.denoise()));
                }
            });
        });
        // NFM only (WFM has its own de-emphasis; AM and SSB have no clicks).
        let nfm = self.mode() == Mode::Nfm;
        let off = "NFM only";
        let mut changed = false;
        ui.add_enabled_ui(nfm, |ui| {
            let h = "Brings FM voice back to its tone (radios transmit the treble raised) and removes much of the high hiss.                      Turn off only if a station sounds muffled.";
            changed |= ui.checkbox(&mut self.settings.nfm_deemphasis, "De-emphasis (FM voice)").on_hover_text(h).on_disabled_hover_text(off).changed();
            let h = "Removes the clicks of a weak FM signal (phase jumps of the noise); with a good signal it changes nothing.";
            changed |= ui.checkbox(&mut self.settings.fm_declick, "Declick (weak FM)").on_hover_text(h).on_disabled_hover_text(off).changed();
        });
        if changed {
            self.send(Command::FmAudio(self.settings.nfm_deemphasis, self.settings.fm_declick));
        }
    }

    fn gain_section(&mut self, ui: &mut Ui) {
        // Auto owns the gains while it searches.
        let auto_gains = matches!(self.auto.view, AutoView::Gains { .. });
        ui.add_enabled_ui(!auto_gains, |ui| {
            let mut lna = self.settings.lna_db as f32;
            if labeled(ui, "LNA", "LNA gain (IF), 0-40 dB in steps of 8", |ui| ui.add(Slider::new(&mut lna, 0.0..=40.0).step_by(8.0).suffix(" dB"))).changed() {
                self.settings.lna_db = lna as u8;
                self.send(Command::Lna(self.settings.lna_db));
                self.gains_touched();
            }
            let mut vga = self.settings.vga_db as f32;
            if labeled(ui, "VGA", "VGA gain (baseband), 0-62 dB in steps of 2", |ui| ui.add(Slider::new(&mut vga, 0.0..=62.0).step_by(2.0).suffix(" dB"))).changed() {
                self.settings.vga_db = vga as u8;
                self.send(Command::Vga(self.settings.vga_db));
                self.gains_touched();
            }
        });
        let was = self.amp;
        let warn = "Strong signals (nearby antennas, transmitters) can damage the amplifier: \
                    keep it off when not needed. Auto and the scan never switch it on.";
        ui.checkbox(&mut self.amp, "RF amplifier (AMP)").on_hover_text(warn);
        if self.amp != was {
            self.send(Command::Amp(self.amp));
            self.amp_reminder = false;
            self.gains_touched();
        }
        let color = if self.amp { theme::WARN } else { theme::AXIS_TEXT };
        ui.label(RichText::new("Strong signals can damage it").size(11.5).color(color)).on_hover_text(warn);
        ui.checkbox(&mut self.settings.amp_auto_allowed, "Auto/scan try the AMP").on_hover_text(
            "Off by default. When on, Auto and the scan try the amplifier after a safety \
             check (no strong signal near the -5 dBm limit) and leave it on only \
             where it improves the signal-to-noise ratio by at least 2 dB. At the end of the scan or of \
             a cancelled Auto it goes back as it was.",
        );
        if self.amp_reminder {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("This favourite was saved with the amplifier on.")
                        .size(11.5)
                        .color(theme::ACCENT),
                );
                if ui.small_button("Ok").clicked() {
                    self.amp_reminder = false;
                }
            });
        }
    }

    fn display_section(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            label_cell(ui, "FFT", "Points of the spectrum transform");
            let cur = self.settings.fft_size;
            let mut sel = cur;
            egui::ComboBox::from_id_salt("fft")
                .selected_text(format!("{cur} points"))
                .show_ui(ui, |ui| {
                    for n in FFT_SIZES {
                        ui.selectable_value(&mut sel, n, format!("{n} points"));
                    }
                });
            if sel != cur {
                self.settings.fft_size = sel;
                self.send(Command::FftSize(sel));
            }
            let res = self.rate() / self.settings.fft_size as f64;
            ui.label(RichText::new(fmt::hz_short(res.round())).size(11.5).weak()).on_hover_text("Spectrum resolution");
        });
        let mut avg = self.settings.averaging * 100.0;
        if labeled(ui, "Average", "Spectrum averaging", |ui| ui.add(Slider::new(&mut avg, 0.0..=95.0).suffix(" %").fixed_decimals(0))).changed() {
            self.settings.averaging = avg / 100.0;
        }
        let mut fps = self.settings.fps as f32;
        if labeled(ui, "Updates/s", "Spectrum updates per second", |ui| ui.add(Slider::new(&mut fps, 10.0..=60.0).step_by(5.0))).changed() {
            self.settings.fps = fps as u32;
            self.send(Command::Fps(self.settings.fps));
        }
        let max = self.settings.db_max;
        labeled(ui, "dB min", "Bottom of the scale", |ui| ui.add(Slider::new(&mut self.settings.db_min, -160.0..=(max - 10.0)).fixed_decimals(0)));
        let min = self.settings.db_min;
        labeled(ui, "dB max", "Top of the scale", |ui| ui.add(Slider::new(&mut self.settings.db_max, (min + 10.0)..=20.0).fixed_decimals(0)));
        ui.horizontal(|ui| {
            let can = self.plot.floor_and_peak();
            if ui
                .add_enabled(can.is_some(), egui::Button::new("Fit scale"))
                .on_hover_text("Sets the dB scale on the noise and on the strongest signal")
                .clicked()
            {
                if let Some((floor, peak)) = can {
                    self.settings.db_min = ((floor - 10.0) / 5.0).floor() * 5.0;
                    self.settings.db_max = (((peak + 5.0) / 5.0).ceil() * 5.0).max(self.settings.db_min + 20.0);
                }
            }
            if ui.button("Full view").on_hover_text("Shows the whole received band").clicked() {
                self.plot.view_span = self.rate();
                self.plot.clamp_view(self.tuning.center, self.rate());
            }
        });
    }
}
