//! RS41 radiosondes on the tuned frequency (automatic mode, 400-406 MHz):
//! the worker's side (the receiver on the digital channel, the audio mute,
//! the event line) and what the window shows (header values, the frames for
//! the track and the export).
//!
//! The receiver ([`etere_dsp::sonde::Rs41Receiver`]) takes the channel the
//! digital worker already gets (about 72 kS/s centred on the VFO; it accepts
//! 20-200 kS/s). Its AFC follows a carrier within +-8 kHz of the channel's
//! centre; a frame belongs to the tuned frequency when the AFC places its
//! carrier within [`SAME_HZ`] of the VFO. Frames further off are counted
//! and dropped (a neighbour heard through the channel's edge).

use etere_dsp::sonde::{Rs41Receiver, SondeFrame};
use etere_dsp::Complex32;

use super::digital::{DigitalEvent, DigitalSetting, DigitalShared, EVENTS_KEEP};

/// The radiosonde band.
pub const BAND_LO_HZ: f64 = 400.0e6;
pub const BAND_HI_HZ: f64 = 406.0e6;
/// A frame belongs to the tuned frequency when its carrier (the receiver's
/// AFC estimate) is within this of the VFO, Hz.
pub const SAME_HZ: f64 = 5_000.0;
/// An RS41 frame: 320 bytes at 4800 Bd, s.
pub const FRAME_LEN_S: f64 = 320.0 * 8.0 / 4800.0;
/// The analogue audio (the sonde's buzz) stays muted this long after the
/// end of the last valid frame, s: longer than the other systems' release
/// so that a few frames lost in a fade do not bring the buzz back.
pub const MUTE_HOLD_S: f64 = 5.0;
/// Frames kept for the track and the export (6 hours at one per second).
pub const ROWS_KEEP: usize = 21_600;
/// The climb rate shown is the slope of the altitude over the packets of
/// this last stretch of packet time, s...
pub const CLIMB_WINDOW_S: f64 = 10.0;
/// ...when it holds at least this many packets (otherwise the packet's own
/// value).
pub const CLIMB_MIN_PACKETS: usize = 4;

/// The tuned frequency is in the radiosonde band.
pub fn in_band(tuned_hz: f64) -> bool {
    (BAND_LO_HZ..=BAND_HI_HZ).contains(&tuned_hz)
}

/// The sonde receiver runs on the tuned frequency: automatic mode, in the band.
pub fn active(setting: DigitalSetting, tuned_hz: f64) -> bool {
    setting == DigitalSetting::Auto && in_band(tuned_hz)
}

/// GPS fix of a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fix {
    pub lat: f64,
    pub lon: f64,
    pub alt_m: f64,
    /// Climb rate shown, m/s: smoothed over the last packets (see
    /// [`ClimbSmoother`]); the packet's own value is `SondeRow::climb_raw_ms`.
    pub climb_ms: f64,
    pub speed_kmh: f64,
    pub heading_deg: f64,
    pub sats: u8,
}

/// One decoded frame, as kept for the track and the export.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SondeRow {
    /// Local time of day of the decoding, "HH:MM:SS".
    pub clock: String,
    /// Stream time of the frame's start, s.
    pub t_s: f64,
    pub frame_no: Option<u16>,
    pub fix: Option<Fix>,
    pub temp_c: Option<f64>,
    pub hum_pct: Option<f64>,
    pub battery_v: Option<f32>,
    /// Calibration pieces collected so far (of 51).
    pub calib: usize,
    /// The climb rate the packet itself carries, m/s (the export's
    /// `salita_m_s`; `fix.climb_ms` is the smoothed one).
    pub climb_raw_ms: Option<f64>,
}

impl SondeRow {
    fn from_frame(f: &SondeFrame, clock: String, t_s: f64) -> SondeRow {
        let d = &f.decoded;
        SondeRow {
            clock,
            t_s,
            frame_no: d.status.as_ref().map(|s| s.frame_no),
            fix: d.position.as_ref().map(|p| Fix {
                lat: p.lat_deg,
                lon: p.lon_deg,
                alt_m: p.alt_m,
                climb_ms: p.climb_ms,
                speed_kmh: p.speed_kmh,
                heading_deg: p.heading_deg,
                sats: p.sats,
            }),
            temp_c: f.ptu.as_ref().and_then(|p| p.temp_c),
            hum_pct: f.ptu.as_ref().and_then(|p| p.humidity_pct),
            battery_v: d.status.as_ref().map(|s| s.battery_v),
            calib: f.calib_count,
            climb_raw_ms: d.position.as_ref().map(|p| p.climb_ms),
        }
    }
}

/// The climb rate shown: least-squares slope of the altitude against packet
/// time over the packets of the last [`CLIMB_WINDOW_S`]; with fewer than
/// [`CLIMB_MIN_PACKETS`] there, the packet's own value. Each packet's value
/// is the GPS vertical speed of that instant and jumps by several m/s from
/// one packet to the next on a swinging sonde.
#[derive(Debug, Default)]
pub struct ClimbSmoother {
    /// (packet time s, altitude m) of the window.
    pts: std::collections::VecDeque<(f64, f64)>,
}

impl ClimbSmoother {
    pub fn clear(&mut self) {
        self.pts.clear();
    }

    /// A packet at time `t` (s) and altitude `alt` (m) with its own climb
    /// rate `raw` (m/s): the value to show, m/s.
    pub fn push(&mut self, t: f64, alt: f64, raw: f64) -> f64 {
        // Time going backwards (a recording that started again): a new window.
        if self.pts.back().is_some_and(|&(t0, _)| t < t0) {
            self.pts.clear();
        }
        self.pts.push_back((t, alt));
        while self.pts.front().is_some_and(|&(t0, _)| t - t0 > CLIMB_WINDOW_S) {
            self.pts.pop_front();
        }
        if self.pts.len() < CLIMB_MIN_PACKETS {
            return raw;
        }
        let n = self.pts.len() as f64;
        let (tm, am) = self.pts.iter().fold((0.0, 0.0), |(a, b), &(t, h)| (a + t / n, b + h / n));
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for &(t, h) in &self.pts {
            sxy += (t - tm) * (h - am);
            sxx += (t - tm) * (t - tm);
        }
        if sxx < 1e-6 {
            raw
        } else {
            sxy / sxx
        }
    }
}

/// The sonde of the tuned frequency, for the header, the panel's values and
/// the right-hand tab: each value from the latest frame that carried it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SondeHead {
    pub serial: String,
    /// Frames since the channel was tuned (or since "Svuota").
    pub frames: u64,
    pub last_clock: String,
    /// Wall clock of the last frame (s since 1970): "l'ultimo 1 s fa".
    pub last_unix: f64,
    pub frame_no: Option<u16>,
    pub fix: Option<Fix>,
    pub temp_c: Option<f64>,
    pub hum_pct: Option<f64>,
    pub battery_v: Option<f32>,
    pub calib: usize,
}

impl SondeHead {
    fn update(&mut self, r: &SondeRow, unix_s: f64) {
        self.frames += 1;
        self.last_clock.clone_from(&r.clock);
        self.last_unix = unix_s;
        self.frame_no = r.frame_no.or(self.frame_no);
        self.fix = r.fix.or(self.fix);
        self.temp_c = r.temp_c.or(self.temp_c);
        self.hum_pct = r.hum_pct.or(self.hum_pct);
        self.battery_v = r.battery_v.or(self.battery_v);
        self.calib = r.calib;
    }

    /// "RS41 · altitude 15 936 m"; before the first position "RS41 · serial T1234567".
    pub fn main_text(&self) -> String {
        match &self.fix {
            Some(f) => format!("RS41 · altitude {}", alt_text(f.alt_m)),
            None if !self.serial.is_empty() => format!("RS41 · serial {}", self.serial),
            None => "RS41".to_string(),
        }
    }

    /// "-63.6 °C · humidity 3.8 %" (each only once computed from verified
    /// calibration pieces).
    pub fn ptu_text(&self) -> String {
        let mut p = Vec::new();
        if let Some(t) = self.temp_c {
            p.push(temp_text(t));
        }
        if let Some(h) = self.hum_pct {
            p.push(format!("humidity {}", hum_text(h)));
        }
        p.join(" · ")
    }

    /// "RS41 · serial T1234567".
    pub fn identity(&self) -> String {
        if self.serial.is_empty() {
            "RS41".to_string()
        } else {
            format!("RS41 · serial {}", self.serial)
        }
    }
}

/// The frames of the tuned frequency (shared by the worker and the window).
#[derive(Debug, Default)]
pub struct SondeLog {
    /// Bumped on every change.
    pub seq: u64,
    /// Bumped when the rows are emptied (new channel, "Svuota").
    pub epoch: u64,
    pub rows: Vec<SondeRow>,
}

impl SondeLog {
    pub fn clear(&mut self) {
        self.rows.clear();
        self.epoch += 1;
        self.seq += 1;
    }
}

/// Decimal point (screen and printed lines).
pub fn num(v: f64, decimals: usize) -> String {
    format!("{v:.decimals$}")
}

/// Numbers in the exported CSV files keep the decimal comma (the user opens
/// them in a spreadsheet set to Italian).
pub fn num_csv(v: f64, decimals: usize) -> String {
    format!("{v:.decimals$}").replace('.', ",")
}

/// `15936` -> "15 936".
pub fn thousands(v: i64) -> String {
    let digits = v.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + 4);
    if v < 0 {
        out.push('-');
    }
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// "15 936 m".
pub fn alt_text(m: f64) -> String {
    format!("{} m", thousands(m.round() as i64))
}

/// "-63.6 °C".
pub fn temp_text(c: f64) -> String {
    format!("{} °C", num(c, 1))
}

/// "3.8 %".
pub fn hum_text(h: f64) -> String {
    format!("{} %", num(h, 1))
}

/// "climbing at 6.5 m/s", "descending at 4.0 m/s", "level altitude".
pub fn climb_text(ms: f64) -> String {
    if ms >= 0.05 {
        format!("climbing at {} m/s", num(ms, 1))
    } else if ms <= -0.05 {
        format!("descending at {} m/s", num(-ms, 1))
    } else {
        "level altitude".to_string()
    }
}

/// "104 packets, the last at 00:47:02" for the event line.
fn line_text(head: &str, n: u64, clock: &str, alt: Option<f64>) -> String {
    let alt = alt.map(|a| format!(", altitude {}", alt_text(a))).unwrap_or_default();
    if n == 1 {
        format!("{head} 1 packet, at {clock}{alt}")
    } else {
        format!("{head} {n} packets, the last at {clock}{alt}")
    }
}

/// "Esporta": one line per frame (`;`, decimal comma, UTF-8 with BOM).
pub fn export_csv(serial: &str, rows: &[SondeRow]) -> String {
    let mut out = String::from("\u{feff}time;serial;frame;latitude;longitude;altitude_m;climb_m_s;speed_kmh;heading_degrees;temperature_C;humidity_pct;satellites;battery_V;mean_climb_10s_m_s\r\n");
    let o = |v: Option<f64>, d: usize| v.map(|x| num_csv(x, d)).unwrap_or_default();
    for r in rows {
        let f = r.fix;
        out.push_str(&format!(
            "{};{};{};{};{};{};{};{};{};{};{};{};{};{}\r\n",
            r.clock,
            serial,
            r.frame_no.map(|n| n.to_string()).unwrap_or_default(),
            o(f.map(|f| f.lat), 6),
            o(f.map(|f| f.lon), 6),
            o(f.map(|f| f.alt_m), 1),
            o(r.climb_raw_ms.or(f.map(|f| f.climb_ms)), 1),
            o(f.map(|f| f.speed_kmh), 1),
            o(f.map(|f| f.heading_deg), 0),
            o(r.temp_c, 1),
            o(r.hum_pct, 1),
            f.map(|f| f.sats.to_string()).unwrap_or_default(),
            o(r.battery_v.map(|v| v as f64), 1),
            o(f.map(|f| f.climb_ms), 1),
        ));
    }
    out
}

/// The sonde receiver of one channel (worker side).
pub(super) struct SondePart {
    pub gen: u64,
    rx: Rs41Receiver,
    frames: Vec<SondeFrame>,
    /// Channel samples fed so far.
    fed: u64,
    chan_rate: f64,
    /// Stream time of the channel's first sample, s (test output).
    t0: f64,
    tuned_hz: f64,
    serial: String,
    /// The event line of this sonde: its fixed head and the frames counted.
    line: Option<(String, u64)>,
    climb: ClimbSmoother,
}

impl SondePart {
    pub fn new(gen: u64, chan_rate: f64, t0: f64, tuned_hz: f64) -> SondePart {
        SondePart { gen, rx: Rs41Receiver::new(chan_rate), frames: Vec::with_capacity(4), fed: 0, chan_rate, t0, tuned_hz, serial: String::new(), line: None, climb: ClimbSmoother::default() }
    }

    /// One channel block (`first`: its first input sample). Frames of the
    /// tuned frequency mute the analogue audio until one second after the
    /// next frame was due, and are published.
    pub fn block(&mut self, buf: &[Complex32], first: u64, input_rate: f64, tuned_hz: f64, shared: &DigitalShared) {
        let t_start = self.fed as f64 / self.chan_rate;
        self.rx.process(buf, &mut self.frames);
        self.fed += buf.len() as u64;
        self.tuned_hz = tuned_hz;
        if self.frames.is_empty() {
            return;
        }
        let frames = std::mem::take(&mut self.frames);
        for f in &frames {
            if f.carrier_hz.abs() > SAME_HZ {
                shared.lock().sonde_off_frequency += 1;
                continue;
            }
            // The frame's start as an input sample; the audio stays muted
            // MUTE_HOLD_S after the frame's end (the mark is followed by
            // RECOGNISED_S).
            let s = first as f64 + (f.time_s - t_start) * input_rate;
            let until = (s + (FRAME_LEN_S + MUTE_HOLD_S - super::digital::RECOGNISED_S) * input_rate).max(0.0) as u64;
            shared.mark_valid_until(until, self.gen);
            self.publish(f, shared);
        }
        self.frames = frames;
        self.frames.clear();
    }

    fn publish(&mut self, f: &SondeFrame, shared: &DigitalShared) {
        let (clock, unix) = (super::digital::clock(), super::items::unix_now());
        let t_s = self.t0 + f.time_s;
        let mut row = SondeRow::from_frame(f, clock.clone(), t_s);
        if let Some(st) = &f.decoded.status {
            if st.serial != self.serial {
                // Another sonde on the same frequency: a new line.
                self.serial = st.serial.clone();
                self.line = None;
                self.climb.clear();
            }
        }
        if let Some(x) = row.fix.as_mut() {
            x.climb_ms = self.climb.push(t_s, x.alt_m, x.climb_ms);
        }
        if let Some(v) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            let mut g = f.clone();
            g.time_s = t_s;
            v.push(format!("[sonde] {}", crate::sondetest::fmt_frame(&g, self.tuned_hz / 1e6)));
            if let (Some(x), Some(raw)) = (row.fix, row.climb_raw_ms) {
                v.push(format!("[sonde-climb] {t_s:8.2} s  altitude {:.1} m  packet climb {raw:+.1} m/s  shown {:+.2} m/s", x.alt_m, x.climb_ms));
            }
        }
        {
            let mut log = shared.sonde.lock().unwrap_or_else(|p| p.into_inner());
            if log.rows.len() >= ROWS_KEEP {
                log.rows.remove(0);
            }
            log.rows.push(row.clone());
            log.seq += 1;
        }
        let mut rep = shared.lock();
        rep.sonde_frames_total += 1;
        let h = rep.sonde.get_or_insert_with(SondeHead::default);
        if !self.serial.is_empty() && h.serial != self.serial {
            *h = SondeHead { serial: self.serial.clone(), ..SondeHead::default() };
        }
        h.update(&row, unix);
        let alt = h.fix.map(|x| x.alt_m);
        let serial = if self.serial.is_empty() { "not read yet".to_string() } else { self.serial.clone() };
        let head = format!("Radiosonde RS41 (serial {serial}):");
        let n = match &mut self.line {
            Some((h0, n)) if *h0 == head => {
                *n += 1;
                *n
            }
            _ => {
                self.line = Some((head.clone(), 1));
                1
            }
        };
        let text = line_text(&head, n, &clock, alt);
        match rep.events.iter_mut().rev().find(|e| e.text.starts_with(&head)).filter(|_| n > 1) {
            Some(e) => {
                e.text = text;
                rep.sonde_updates += 1;
            }
            None => {
                if rep.events.len() >= EVENTS_KEEP {
                    rep.events.pop_front();
                }
                rep.events.push_back(DigitalEvent { clock, t: t_s, text });
                rep.events_total += 1;
            }
        }
        rep.seq += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts() {
        assert_eq!(alt_text(15_936.4), "15 936 m");
        assert_eq!(alt_text(812.0), "812 m");
        assert_eq!(temp_text(-63.64), "-63.6 °C");
        assert_eq!(hum_text(3.77), "3.8 %");
        assert_eq!(climb_text(6.49), "climbing at 6.5 m/s");
        assert_eq!(climb_text(-4.0), "descending at 4.0 m/s");
        assert_eq!(climb_text(0.01), "level altitude");
        assert_eq!(line_text("Radiosonde RS41 (serial T1234567):", 104, "00:47:02", Some(15_936.0)), "Radiosonde RS41 (serial T1234567): 104 packets, the last at 00:47:02, altitude 15 936 m");
        assert_eq!(line_text("Radiosonde RS41 (serial T1234567):", 1, "00:45:01", None), "Radiosonde RS41 (serial T1234567): 1 packet, at 00:45:01");
        let mut h = SondeHead { serial: "T1234567".into(), ..Default::default() };
        assert_eq!(h.main_text(), "RS41 · serial T1234567");
        assert_eq!(h.ptu_text(), "");
        let r = SondeRow { fix: Some(Fix { alt_m: 15_936.0, ..Default::default() }), temp_c: Some(-63.6), ..Default::default() };
        h.update(&r, 0.0);
        assert_eq!(h.main_text(), "RS41 · altitude 15 936 m");
        assert_eq!(h.ptu_text(), "-63.6 °C");
        // A later frame without the position keeps the last one.
        h.update(&SondeRow { hum_pct: Some(3.8), ..Default::default() }, 1.0);
        assert_eq!(h.main_text(), "RS41 · altitude 15 936 m");
        assert_eq!(h.ptu_text(), "-63.6 °C · humidity 3.8 %");
        assert_eq!(h.frames, 2);
    }

    #[test]
    fn csv_one_line_per_frame() {
        let rows = vec![
            SondeRow { clock: "00:00:01".into(), frame_no: Some(10), fix: Some(Fix { lat: 45.3, lon: 9.1, alt_m: 1000.0, climb_ms: 5.0, speed_kmh: 20.0, heading_deg: 90.0, sats: 9 }), temp_c: Some(-1.0), hum_pct: None, battery_v: Some(2.6), calib: 3, t_s: 0.0, climb_raw_ms: Some(7.25) },
            SondeRow { clock: "00:00:02".into(), frame_no: Some(11), ..Default::default() },
        ];
        let c = export_csv("T1234567", &rows);
        let lines: Vec<&str> = c.trim_end().split("\r\n").collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].ends_with(";battery_V;mean_climb_10s_m_s"), "{}", lines[0]);
        // The packet's own climb rate in its column, the smoothed one last.
        assert_eq!(lines[1], "00:00:01;T1234567;10;45,300000;9,100000;1000,0;7,2;20,0;90;-1,0;;9;2,6;5,0");
        assert_eq!(lines[2], "00:00:02;T1234567;11;;;;;;;;;;;");
    }

    /// Deterministic noise in -1..1.
    fn noise(i: u64) -> f64 {
        let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5DEE_CE66D;
        x ^= x >> 29;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 32;
        (x % 2001) as f64 / 1000.0 - 1.0
    }

    #[test]
    fn climb_constant_with_noise() {
        // 5.8 m/s, packets every second; the packets' own values jump by
        // +-4 m/s, the altitude by +-3 m.
        let mut c = ClimbSmoother::default();
        for i in 0..120u64 {
            let t = 100.0 + i as f64;
            let raw = 5.8 + 4.0 * noise(i);
            let v = c.push(t, 2_000.0 + 5.8 * (t - 100.0) + 3.0 * noise(1000 + i), raw);
            if i < 3 {
                // Fewer than four packets: the packet's own value.
                assert_eq!(v, raw);
            } else if i >= 10 {
                assert!((v - 5.8).abs() < 0.7, "{i}: {v}");
            }
        }
    }

    #[test]
    fn climb_through_apogee() {
        // The balloon bursts at t = 60 s: +6 m/s, then -15 m/s. The shown
        // value changes sign within the window and is the falling slope once
        // the window holds only the fall.
        let mut c = ClimbSmoother::default();
        let alt = |t: f64| if t <= 60.0 { 30_000.0 + 6.0 * t } else { 30_360.0 - 15.0 * (t - 60.0) };
        let mut seen_neg = None;
        for i in 0..100u64 {
            let t = i as f64;
            let raw = if t <= 60.0 { 6.0 } else { -15.0 };
            let v = c.push(t, alt(t), raw);
            if (10..=60).contains(&i) {
                assert!((v - 6.0).abs() < 1e-6, "{i}: {v}");
            }
            if v < 0.0 && seen_neg.is_none() {
                seen_neg = Some(i);
            }
            if i >= 71 {
                assert!((v + 15.0).abs() < 1e-6, "{i}: {v}");
            }
        }
        let n = seen_neg.expect("never descending");
        assert!((61..=67).contains(&n), "descending shown from {n} s");
    }

    #[test]
    fn climb_with_gaps() {
        let mut c = ClimbSmoother::default();
        // Three packets, then 30 s lost: the window has only the new packet,
        // so its own value is shown until four packets are within 10 s.
        for i in 0..3 {
            c.push(i as f64, 1_000.0 + 5.0 * i as f64, 5.0);
        }
        assert_eq!(c.push(33.0, 1_165.0, 9.0), 9.0);
        assert_eq!(c.push(35.0, 1_175.0, 2.0), 2.0);
        assert_eq!(c.push(40.0, 1_200.0, 1.0), 1.0);
        let v = c.push(42.0, 1_210.0, 8.0);
        assert!((v - 5.0).abs() < 1e-9, "{v}");
        // Packets 9 s apart: two in the window at most.
        let mut c = ClimbSmoother::default();
        for i in 0..10 {
            assert_eq!(c.push(9.0 * i as f64, 100.0 * i as f64, 3.0), 3.0);
        }
        // Time going backwards (the recording started again): a new window.
        let mut c = ClimbSmoother::default();
        for i in 0..8 {
            c.push(100.0 + i as f64, 5_000.0 + 6.0 * i as f64, 6.0);
        }
        assert_eq!(c.push(1.0, 700.0, 4.5), 4.5);
    }
}
