//! Radiosondes and selective tones in the "Digitale" panel (no panel of
//! their own; the tuned frequency only).
//!
//! Radiosonde: the header says "Radiosonda" with the altitude (metres) and,
//! once computed from verified calibration pieces, temperature and
//! humidity; the body (opened only by the user) lists the values of the
//! last frame on the left and draws the balloon's track on the map of the
//! aircraft view on the right. "Esporta" writes one CSV line per frame.
//!
//! Tones: on an FM voice channel the header says "Voce FM" with the CTCSS
//! tone or DCS code of the transmission in progress and the calls (5 tones,
//! DTMF, 1750 Hz) of the last ten seconds; without tones it stays as before.

use eframe::egui::{self, text::LayoutJob, Color32, FontId, Layout, RichText, TextFormat, Ui};

use super::digipanel::Head;
use super::trackmap::{MapObj, MapStyle};
use super::{fmt, geo, theme, EtereApp};
use crate::engine::digital::DigitalReport;
use crate::engine::items::unix_now;
use crate::engine::sonde::{self, SondeHead, SondeRow};

/// Points of the track drawn at most (the rows are thinned evenly).
const TRACK_POINTS: usize = 600;

/// The window's copy of the radiosonde frames.
#[derive(Default)]
pub struct SondeUi {
    rows: Vec<SondeRow>,
    /// The engine's log they were copied from: its address, epoch and seq.
    engine_id: usize,
    epoch: u64,
    seq: u64,
    /// The track drawn (thinned), built for this many rows.
    track: Vec<(f64, f64)>,
    track_rows: usize,
}

/// "Radiosonda" header, or None without a sonde.
pub(super) fn sonde_head(r: &DigitalReport, ui: &Ui) -> Option<Head> {
    let h = r.sonde.as_ref()?;
    let font = FontId::proportional(14.0);
    let mut job = LayoutJob::default();
    let mut plain = Vec::new();
    let main = h.main_text();
    job.append(&main, 0.0, TextFormat { font_id: font.clone(), color: ui.visuals().text_color(), ..Default::default() });
    plain.push(main);
    let ptu = h.ptu_text();
    // Narrow header: the altitude alone and the values without words.
    let mut short = LayoutJob::default();
    short.append(&h.fix.map(|f| sonde::alt_text(f.alt_m)).unwrap_or_else(|| plain[0].clone()), 0.0, TextFormat { font_id: font.clone(), color: ui.visuals().text_color(), ..Default::default() });
    if !ptu.is_empty() {
        job.append(&ptu, 14.0, TextFormat { font_id: font.clone(), color: theme::OK, ..Default::default() });
        short.append(&ptu.replace("humidity ", "RH "), 10.0, TextFormat { font_id: font, color: theme::OK, ..Default::default() });
        plain.push(ptu);
    }
    Some(Head::Badge { name: "Radiosonde", fill: Color32::from_rgb(125, 95, 25), job, plain, short: Some(short) })
}

/// "FM voice" header with the tones of the channel, or None without any.
pub(super) fn tones_head(r: &DigitalReport, ui: &Ui) -> Option<Head> {
    let now = unix_now();
    if !r.tones.shown(now) {
        return None;
    }
    let font = FontId::proportional(14.0);
    let mut job = LayoutJob::default();
    let mut plain = Vec::new();
    let tones = r.tones.tone_parts().join(" · ");
    if !tones.is_empty() {
        job.append(&tones, 0.0, TextFormat { font_id: font.clone(), color: ui.visuals().text_color(), ..Default::default() });
        plain.push(tones);
    }
    let notes = r.tones.note_parts(now, true).join(" · ");
    if !notes.is_empty() {
        job.append(&notes, if plain.is_empty() { 0.0 } else { 14.0 }, TextFormat { font_id: font, color: theme::OK, ..Default::default() });
        plain.push(notes);
    }
    Some(Head::Badge { name: "FM voice", fill: Color32::from_rgb(40, 110, 50), job, plain, short: None })
}

/// "45.3000° N  9.1000° E".
pub fn position_text(lat: f64, lon: f64) -> String {
    format!("{}° {}  {}° {}", fmt::num(lat.abs(), 4), if lat < 0.0 { "S" } else { "N" }, fmt::num(lon.abs(), 4), if lon < 0.0 { "W" } else { "E" })
}

/// "85 km/h towards south-east (123°)".
pub fn movement_text(speed_kmh: f64, heading: f64) -> String {
    let d = (heading.round() as i64).rem_euclid(360);
    format!("{} km/h towards {} ({d}°)", sonde::thousands(speed_kmh.round() as i64), geo::compass_words(d as f64))
}

/// "38 km towards south-east (124°)" from the receiver to the sonde.
pub fn from_you_text(rx: (f64, f64), lat: f64, lon: f64) -> String {
    let d = geo::distance_km(rx.0, rx.1, lat, lon);
    let b = (geo::bearing_deg(rx.0, rx.1, lat, lon).round() as i64).rem_euclid(360);
    format!("{} km towards {} ({b}°)", fmt::num(d, if d < 10.0 { 1 } else { 0 }), geo::compass_words(b as f64))
}

/// "104 read · the last 1 s ago".
pub fn packets_text(frames: u64, age_s: f64) -> String {
    let age = age_s.max(0.0).floor() as u64;
    let age = if age < 60 { format!("{age} s ago") } else { format!("{} min ago", age / 60) };
    format!("{frames} read · the last {age}")
}

/// The panel's values of the last frame: (name, value, weak).
pub fn values(h: &SondeHead, rx: Option<(f64, f64)>, now: f64) -> Vec<(&'static str, String, bool)> {
    let wait = |what: &str| format!("waiting for calibration ({} of 51 parts; {what})", h.calib);
    let dash = || ("—".to_string(), true);
    let mut v = Vec::new();
    let (q, w) = match h.fix {
        Some(f) => (format!("{} · {}", sonde::alt_text(f.alt_m), sonde::climb_text(f.climb_ms)), false),
        None => dash(),
    };
    v.push(("Altitude", q, w));
    v.push(match h.temp_c {
        Some(t) => ("Temperature", sonde::temp_text(t), false),
        None => ("Temperature", wait("about 5 s"), true),
    });
    v.push(match h.hum_pct {
        Some(x) => ("Humidity", sonde::hum_text(x), false),
        None => ("Humidity", wait("about a minute"), true),
    });
    let (m, w) = h.fix.map_or_else(dash, |f| (movement_text(f.speed_kmh, f.heading_deg), false));
    v.push(("Movement", m, w));
    let (p, w) = h.fix.map_or_else(dash, |f| (position_text(f.lat, f.lon), false));
    v.push(("Position", p, w));
    if let (Some(rx), Some(f)) = (rx, h.fix) {
        v.push(("From you", from_you_text(rx, f.lat, f.lon), false));
    }
    let (s, w) = h.fix.map_or_else(dash, |f| (f.sats.to_string(), false));
    v.push(("GPS satellites", s, w));
    let (b, w) = h.battery_v.map_or_else(dash, |b| (format!("{} V", fmt::num(b as f64, 1)), false));
    v.push(("Battery", b, w));
    v.push(("Packets", packets_text(h.frames, now - h.last_unix), false));
    v
}

impl EtereApp {
    /// The sonde of the tuned frequency, from the report copy of this frame.
    pub(super) fn sonde_shown(&self) -> Option<&SondeHead> {
        self.right.digital.as_ref().and_then(|r| r.sonde.as_ref())
    }

    /// Every frame: the new rows of the engine's log (none while unchanged).
    pub(super) fn poll_sonde(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = &e.shared.digital;
        let id = std::sync::Arc::as_ptr(sh) as usize;
        let s = &mut self.sonde;
        let log = sh.sonde.lock().unwrap_or_else(|p| p.into_inner());
        if id == s.engine_id && log.seq == s.seq {
            return;
        }
        if id != s.engine_id || log.epoch != s.epoch || log.rows.len() < s.rows.len() {
            s.rows.clear();
            s.track.clear();
            s.track_rows = 0;
        }
        let have = s.rows.len();
        s.rows.extend_from_slice(&log.rows[have.min(log.rows.len())..]);
        // The log drops its oldest rows at its cap: keep the same length.
        if s.rows.len() > log.rows.len() {
            let cut = s.rows.len() - log.rows.len();
            s.rows.drain(..cut);
        }
        (s.engine_id, s.epoch, s.seq) = (id, log.epoch, log.seq);
    }

    /// The track (thinned to [`TRACK_POINTS`]), rebuilt when rows arrived.
    fn sonde_track(&mut self) -> &[(f64, f64)] {
        let s = &mut self.sonde;
        if s.track_rows != s.rows.len() {
            let pts: Vec<(f64, f64)> = s.rows.iter().filter_map(|r| r.fix.map(|f| (f.lat, f.lon))).collect();
            let k = pts.len().div_ceil(TRACK_POINTS).max(1);
            s.track = pts.iter().step_by(k).copied().collect();
            if let Some(&last) = pts.last() {
                if s.track.last() != Some(&last) {
                    s.track.push(last);
                }
            }
            s.track_rows = s.rows.len();
        }
        &s.track
    }

    /// "Svuota": the frames and values of the sonde go (the next frame
    /// starts them again).
    pub(super) fn sonde_clear(&mut self) {
        if let Some(e) = &self.engine {
            e.shared.digital.clear_sonde();
        }
        let n = self.sonde.rows.len();
        self.digi.clear_log.push(format!("radiosonde: {n} frames removed"));
        self.sonde.rows.clear();
        self.sonde.track.clear();
        self.sonde.track_rows = 0;
        if let Some(r) = self.right.digital.as_mut() {
            r.sonde = None;
        }
    }

    /// The body: the last frame's values on the left, the map on the right.
    pub(super) fn sonde_body(&mut self, ui: &mut Ui) {
        let Some(h) = self.sonde_shown().cloned() else { return };
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let avail = ui.available_size();
        let side = avail.y.min(avail.x * 0.42).max(80.0);
        ui.horizontal_top(|ui| {
            let left_w = (avail.x - side - 4.0 - 2.0 * ui.spacing().item_spacing.x).max(120.0);
            ui.allocate_ui_with_layout(egui::vec2(left_w, avail.y), Layout::top_down(egui::Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left_w, avail.y));
                if self.digi.pos_edit.is_some() {
                    self.position_line(ui);
                }
                egui::ScrollArea::vertical().id_salt("radiosonde_values").auto_shrink([false, false]).show(ui, |ui| {
                    egui::Grid::new("radiosonde_grid").num_columns(2).spacing([18.0, 1.0]).show(ui, |ui| {
                        for (name, value, weak) in values(&h, rx, unix_now()) {
                            ui.label(RichText::new(name).size(13.0).color(theme::AXIS_TEXT));
                            let t = RichText::new(value).size(13.0);
                            ui.add(egui::Label::new(if weak { t.color(theme::AXIS_TEXT) } else { t }).truncate());
                            ui.end_row();
                        }
                    });
                });
            });
            ui.add_space(4.0);
            let track = self.sonde_track().to_vec();
            let (pos, trail) = match track.split_last() {
                Some((p, t)) => (Some(*p), t),
                None => (None, &[][..]),
            };
            let name = h.fix.map(|f| sonde::alt_text(f.alt_m)).unwrap_or_default();
            let objs = [MapObj { id: 1, name, pos, trail, track_deg: None, line_deg: None }];
            let tip = |_: usize| {
                let mut t = format!("Radiosonde {}", h.identity());
                if let Some(f) = h.fix {
                    t.push_str(&format!("\naltitude {} · {}\n{}", sonde::alt_text(f.alt_m), sonde::climb_text(f.climb_ms), position_text(f.lat, f.lon)));
                    if let Some(rx) = rx {
                        t.push_str(&format!("\n{} from you", from_you_text(rx, f.lat, f.lon)));
                    }
                }
                t.push_str(&format!("\ntrack of {} points", trail.len() + 1));
                t
            };
            let style = MapStyle { fit_all: true, rx_label: true, beacons: false, map_needs_rx: false, empty: "no position received", centred_on: ", centred on the track (receiver position not set)" };
            self.track_map(ui, side, &objs, Some(1), &style, &tip);
        });
    }

    /// "Esporta": one CSV line per frame (`;`, decimal comma, UTF-8 with
    /// BOM), in the folder of the other exports.
    pub(super) fn sonde_export(&mut self) {
        let dir = if self.automated {
            match &self.digi.export_dir {
                Some(d) => d.clone(),
                None => {
                    self.digi.note = Some(("automatic test: no file (needs --export-dir)".into(), false));
                    return;
                }
            }
        } else {
            dirs::document_dir().unwrap_or_else(std::env::temp_dir).join("Etere")
        };
        let (y, mo, d, h, mi, _) = crate::recorder::local_time();
        let base = format!("radiosonde_{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}");
        let mut path = dir.join(format!("{base}.csv"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.csv"));
            k += 1;
        }
        let serial = self.sonde_shown().map(|h| h.serial.clone()).unwrap_or_default();
        let csv = sonde::export_csv(&serial, &self.sonde.rows);
        let r = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, csv));
        self.digi.note = Some(match r {
            Ok(()) => (format!("CSV saved in {} ({} frames)", path.display(), self.sonde.rows.len()), true),
            Err(e) => (format!("CSV not saved: {e}"), false),
        });
    }

    /// Test runs: the panel's radiosonde values as displayed, and the track.
    pub(super) fn sonde_test_report(&self) -> String {
        let Some(h) = self.sonde_shown() else { return "radiosonde: none".into() };
        let rx = self.settings.receiver_lat.zip(self.settings.receiver_lon);
        let vals: Vec<String> = values(h, rx, unix_now()).into_iter().map(|(n, v, _)| format!("{n}: {v}")).collect();
        let last = self.sonde.rows.iter().rev().find_map(|r| r.fix.map(|f| (r.frame_no, f)));
        format!(
            "radiosonde: identity {}; last frame {}; values in the body: {}; track {} frames with position of {} in memory (drawn {} points){}",
            h.identity(),
            h.frame_no.map_or("-".into(), |n| n.to_string()),
            vals.join(" | "),
            self.sonde.rows.iter().filter(|r| r.fix.is_some()).count(),
            self.sonde.rows.len(),
            self.sonde.track.len(),
            match last {
                Some((n, f)) => format!("; last position (frame {}): lat {:.5} lon {:.5} altitude {:.0} m", n.map_or("-".into(), |n| n.to_string()), f.lat, f.lon, f.alt_m),
                None => String::new(),
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sonde::Fix;

    #[test]
    fn panel_values() {
        assert_eq!(position_text(45.3, 9.1), "45.3000° N  9.1000° E");
        assert_eq!(position_text(-33.5, -70.25), "33.5000° S  70.2500° W");
        assert_eq!(movement_text(85.2, 123.4), "85 km/h towards south-east (123°)");
        assert_eq!(packets_text(104, 1.7), "104 read · the last 1 s ago");
        let h = SondeHead {
            serial: "T1234567".into(),
            frames: 104,
            last_unix: 100.0,
            fix: Some(Fix { lat: 45.3, lon: 9.1, alt_m: 15_936.0, climb_ms: 6.5, speed_kmh: 85.0, heading_deg: 123.0, sats: 12 }),
            temp_c: Some(-63.6),
            hum_pct: None,
            battery_v: Some(2.6),
            calib: 20,
            ..Default::default()
        };
        let v = values(&h, None, 101.0);
        let names: Vec<&str> = v.iter().map(|x| x.0).collect();
        assert_eq!(names, ["Altitude", "Temperature", "Humidity", "Movement", "Position", "GPS satellites", "Battery", "Packets"]);
        assert_eq!(v[0].1, "15 936 m · climbing at 6.5 m/s");
        assert_eq!(v[1].1, "-63.6 °C");
        assert!(v[2].2 && v[2].1.starts_with("waiting for calibration (20 of 51"));
        assert_eq!(v[7].1, "104 read · the last 1 s ago");
        // With the receiver's position: "From you" after "Position".
        let v = values(&h, Some((45.4642, 9.19)), 101.0);
        assert_eq!(v[5].0, "From you");
        assert_eq!(v[5].1, "20 km towards south (201°)");
    }
}
