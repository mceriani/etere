//! FT8, FT4, WSPR, PSK31, telegraphy (CW) and teleprinter (RTTY) on the
//! tuned frequency: the digital worker's side and what the window shows.
//!
//! FT4 and WSPR ([`etere_dsp::ft4`], [`etere_dsp::wspr`]) take FT8's slice;
//! PSK31 ([`etere_dsp::psk31`]) the teleprinter's 4000 Hz slice of the
//! listening band.
//!
//! FT8 ([`etere_dsp::ft8`]) gets its own slice from the DSP thread: a
//! second DDC on the raw IQ, 5000 Hz centred 1500 Hz above the dial, the
//! same as `--ft8-test` (see `DigitalLink::feed`). Telegraphy and
//! teleprinter ([`etere_dsp::cw`], [`etere_dsp::rtty`]) take the channel the
//! digital worker already gets (about 72-84 kS/s centred on the VFO): a
//! small front end mixes the SSB passband's centre down to 0 Hz, decimates
//! and resamples it to exactly 8000 Hz (telegraphy), then halves it to 4000
//! Hz (teleprinter, the rate of `--rtty-test`). Nothing here touches the
//! audio.
//!
//! When they run ([`active`]): in automatic mode, in USB within
//! [`FT8_NEAR_HZ`] of a standard FT8, FT4, WSPR or PSK31 dial frequency that
//! one alone, otherwise telegraphy and teleprinter in USB or LSB; the
//! settings "FT8", "FT4", "WSPR", "PSK31", "Telegrafia", "Telescrivente"
//! force one of them in any mode.
//!
//! FT8 slots are timed by the clock of the samples: the PC clock live, the
//! recording's own time from a file (`Source::file_position_unix`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use etere_dsp::cw::CwDecoder;
use etere_dsp::ft4::{Ft4Decode, Ft4Receiver};
use etere_dsp::ft8::{Ft8Decode, Ft8Receiver};
use etere_dsp::psk31::Psk31Decoder;
use etere_dsp::wspr::{WsprDecode, WsprReceiver};
use etere_dsp::rtty::{RttyDecoder, Status};
use etere_dsp::{Complex32, Decim, Mode, Resampler};

use super::digital::{DigitalEvent, DigitalSetting, DigitalShared, EVENTS_KEEP};
use super::sonde::{num, num_csv, thousands};

/// Standard FT8 dial frequencies (USB), Hz.
pub const FT8_DIALS_HZ: [f64; 15] = [
    1.840e6, 3.573e6, 5.357e6, 7.074e6, 10.136e6, 14.074e6, 18.100e6, 21.074e6, 24.915e6, 28.074e6, 50.313e6, 50.323e6, 70.154e6, 144.174e6, 432.174e6,
];
/// FT8 runs automatically within this of a standard dial, Hz (also FT4,
/// WSPR, PSK31).
pub const FT8_NEAR_HZ: f64 = 300.0;
/// FT4 dial frequencies (USB), Hz (published tables, checked 2026-12-21).
pub const FT4_DIALS_HZ: [f64; 11] = [3.575e6, 5.360e6, 7.0475e6, 10.140e6, 14.080e6, 18.104e6, 21.140e6, 24.919e6, 28.180e6, 50.318e6, 144.170e6];
/// WSPR dial frequencies (USB), Hz.
pub const WSPR_DIALS_HZ: [f64; 15] = [0.4742e6, 1.8366e6, 3.5686e6, 5.2872e6, 5.3647e6, 7.0386e6, 10.1387e6, 14.0956e6, 18.1046e6, 21.0946e6, 24.9246e6, 28.1246e6, 50.293e6, 70.091e6, 144.489e6];
/// PSK31 frequencies (USB), Hz.
pub const PSK_DIALS_HZ: [f64; 10] = [1.838e6, 3.580e6, 7.040e6, 10.142e6, 14.070e6, 18.097e6, 21.080e6, 24.920e6, 28.120e6, 50.290e6];
/// WSPR spots kept (panel and export).
pub const WSPR_KEEP: usize = 500;
/// FT8 slice: rate and audio frequency of its centre (as `--ft8-test`).
pub const FT8_RATE: f64 = 5_000.0;
pub const FT8_CENTRE_AUDIO: f64 = 1_500.0;
/// Telegraphy slice rate: twice the 4000 Hz of `--cw-test` (the same 15.6
/// Hz search bins and 2 kHz channel ticks), so that the search window
/// covers the whole SSB passband (the slice must hold the window plus 850
/// Hz).
pub const CW_RATE: f64 = 8_000.0;
/// Teleprinter slice rate (as `--rtty-test`), decimated from the CW slice.
pub const RTTY_RATE: f64 = 4_000.0;
/// The teleprinter's tones are searched within this of the passband's
/// centre, Hz (as `--rtty-test`): a wider search on a crowded band keeps the
/// acquisition re-measuring pairs of carriers, at several % of a core.
pub const RTTY_TUNE_HZ: f64 = 300.0;
/// Telegraphy and teleprinter work on the channel in batches of this much
/// (s) rather than on every block of ~17 ms: each call starts with its
/// tables and buffers out of the cache, and the calls cost twice the
/// arithmetic. The decoders give the same text however the input is split;
/// the text comes at most this much later.
pub const TEXT_BATCH_S: f64 = 0.1;
/// FT8 messages kept (panel and export).
pub const FT8_KEEP: usize = 500;
/// Text lines kept per decoder.
pub const LINES_KEEP: usize = 500;
/// Telegraphy and teleprinter: the one recognised first keeps the panel
/// until it has been silent this long, s.
pub const HOLD_S: f64 = 30.0;
/// A new text line after a pause this long (s) or this many characters.
pub const LINE_PAUSE_S: f64 = 3.0;
pub const LINE_CHARS: usize = 60;
/// A line longer than this is cut even inside a word.
const LINE_HARD: usize = 72;
/// The sample clock and the FT8 receiver's count disagree by more than
/// this (a recording that wrapped, samples lost): the receiver restarts.
const RESYNC_S: f64 = 0.5;
/// Messages whose time offsets give the clock line.
const CLOCK_MSGS: usize = 30;

/// Which of the three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfKind {
    Ft8,
    Ft4,
    Wspr,
    Psk31,
    Cw,
    Rtty,
}

impl HfKind {
    pub fn name(self) -> &'static str {
        match self {
            HfKind::Ft8 => "FT8",
            HfKind::Ft4 => "FT4",
            HfKind::Wspr => "WSPR",
            HfKind::Psk31 => "PSK31",
            HfKind::Cw => "Morse (CW)",
            HfKind::Rtty => "RTTY",
        }
    }
}

/// The decoders that run on a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Active {
    pub ft8: bool,
    pub cw: bool,
    pub rtty: bool,
    pub ft4: bool,
    pub wspr: bool,
    pub psk: bool,
}

impl Active {
    pub fn any(self) -> bool {
        self.ft8 || self.cw || self.rtty || self.ft4 || self.wspr || self.psk
    }

    /// FT8's slice is needed (FT8, FT4, WSPR).
    pub fn slice(self) -> bool {
        self.ft8 || self.ft4 || self.wspr
    }
}

/// The tuned frequency is within [`FT8_NEAR_HZ`] of a standard FT8 dial.
pub fn ft8_dial(tuned_hz: f64) -> bool {
    near(&FT8_DIALS_HZ, tuned_hz)
}

/// The tuned frequency is near a dial of FT8, FT4, WSPR or PSK31, where
/// Automatic runs that decoder.
pub fn mode_dial(tuned_hz: f64) -> bool {
    [&FT8_DIALS_HZ[..], &FT4_DIALS_HZ[..], &WSPR_DIALS_HZ[..], &PSK_DIALS_HZ[..]].iter().any(|d| near(d, tuned_hz))
}

fn near(dials: &[f64], tuned_hz: f64) -> bool {
    dials.iter().any(|d| (tuned_hz - d).abs() <= FT8_NEAR_HZ)
}

/// What runs for this setting, mode and tuned frequency (see the module
/// documentation).
pub fn active(setting: DigitalSetting, mode: Mode, tuned_hz: f64) -> Active {
    let ssb = matches!(mode, Mode::Usb | Mode::Lsb);
    match setting {
        DigitalSetting::Ft8 => Active { ft8: true, ..Active::default() },
        DigitalSetting::Cw => Active { cw: true, ..Active::default() },
        DigitalSetting::Rtty => Active { rtty: true, ..Active::default() },
        DigitalSetting::Ft4 => Active { ft4: true, ..Active::default() },
        DigitalSetting::Wspr => Active { wspr: true, ..Active::default() },
        DigitalSetting::Psk31 => Active { psk: true, ..Active::default() },
        DigitalSetting::Auto if mode == Mode::Usb && ft8_dial(tuned_hz) => Active { ft8: true, ..Active::default() },
        DigitalSetting::Auto if mode == Mode::Usb && near(&FT4_DIALS_HZ, tuned_hz) => Active { ft4: true, ..Active::default() },
        DigitalSetting::Auto if mode == Mode::Usb && near(&WSPR_DIALS_HZ, tuned_hz) => Active { wspr: true, ..Active::default() },
        DigitalSetting::Auto if mode == Mode::Usb && near(&PSK_DIALS_HZ, tuned_hz) => Active { psk: true, ..Active::default() },
        // The weather fax, HFDL and DSC alone on their frequencies.
        DigitalSetting::Auto if mode == Mode::Usb && (super::fax::dial(tuned_hz) || super::hfdl::dial(tuned_hz) || super::dsc::dial(tuned_hz)) => Active::default(),
        DigitalSetting::Auto if ssb => Active { cw: true, rtty: true, ..Active::default() },
        _ => Active::default(),
    }
}

/// The part of the spectrum listened to, relative to the tuned frequency:
/// (centre, half width), Hz. USB above the dial, LSB below, the other
/// modes around it.
pub fn passband(mode: Mode, bw: f64) -> (f64, f64) {
    match mode {
        Mode::Usb => (bw / 2.0, bw / 2.0),
        Mode::Lsb => (-bw / 2.0, bw / 2.0),
        _ => (0.0, bw / 2.0),
    }
}

/// One FT8 message as kept for the panel and the export.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ft8Row {
    /// UTC start of the slot (unix s).
    pub slot_unix: i64,
    pub snr_db: f64,
    pub dt_s: f64,
    /// Audio frequency above the dial, Hz.
    pub freq_hz: f64,
    pub text: String,
    /// The library decoded it into text (otherwise "tipo non decodificato").
    pub decoded: bool,
    /// Sender and its locator, when the message carries them.
    pub call: Option<String>,
    pub locator: Option<String>,
    pub cq: bool,
}

/// One text line of telegraphy, teleprinter or PSK31.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextLine {
    /// Local time of the line's first character, "HH:MM:SS".
    pub clock: String,
    pub text: String,
    /// PSK31: audio frequency of the signal (Hz from the dial); 0 otherwise.
    pub audio_hz: f64,
}

/// One WSPR spot as kept for the panel and the export.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WsprRow {
    /// UTC start of the 2-minute slot (unix s).
    pub slot_unix: i64,
    pub snr_db: f64,
    pub dt_s: f64,
    /// Audio frequency of the centre of the four tones (Hz from the dial).
    pub audio_hz: f64,
    /// Dial + audio, Hz.
    pub freq_hz: f64,
    /// Hz per minute.
    pub drift: f64,
    pub call: String,
    pub locator: String,
    pub dbm: u8,
}

/// What the decoders produced on the tuned frequency (shared by the worker
/// and the window).
#[derive(Debug, Default)]
pub struct HfLog {
    /// Bumped on every change.
    pub seq: u64,
    /// Bumped by "Svuota" (the worker resets its counts).
    pub cleared: u64,
    pub ft8: VecDeque<Ft8Row>,
    pub cw: VecDeque<TextLine>,
    pub rtty: VecDeque<TextLine>,
    /// The last line of each is still being written.
    pub cw_open: bool,
    pub rtty_open: bool,
    /// FT4 messages (as FT8's), WSPR spots, PSK31 lines.
    pub ft4: VecDeque<Ft8Row>,
    pub wspr: VecDeque<WsprRow>,
    pub psk: VecDeque<TextLine>,
    pub psk_open: bool,
}

impl HfLog {
    pub fn clear(&mut self) {
        self.ft8.clear();
        self.cw.clear();
        self.rtty.clear();
        self.cw_open = false;
        self.rtty_open = false;
        self.ft4.clear();
        self.wspr.clear();
        self.psk.clear();
        self.psk_open = false;
        self.seq += 1;
    }
}

/// Costs and memory (test output).
#[derive(Debug, Default)]
pub struct HfStats {
    pub ft8_slots: AtomicU64,
    pub ft8_slot_ns_sum: AtomicU64,
    pub ft8_slot_ns_max: AtomicU64,
    /// Heap of the decoders (and their front ends), bytes; the largest seen.
    pub mem_ft8: AtomicU64,
    pub mem_cw: AtomicU64,
    pub mem_rtty: AtomicU64,
    /// Worker time of the telegraphy / teleprinter parts, ns: front end,
    /// telegraphy decoder, teleprinter (decimation and decoder).
    pub ns_front: AtomicU64,
    pub ns_cw: AtomicU64,
    pub ns_rtty: AtomicU64,
    /// FT4 and WSPR as FT8 (slots, time per slot); all their worker time;
    /// PSK31's decoder time.
    pub ft4_slots: AtomicU64,
    pub ft4_slot_ns_sum: AtomicU64,
    pub ft4_slot_ns_max: AtomicU64,
    pub wspr_slots: AtomicU64,
    pub wspr_slot_ns_sum: AtomicU64,
    pub wspr_slot_ns_max: AtomicU64,
    pub ns_ft4: AtomicU64,
    pub ns_wspr: AtomicU64,
    pub ns_psk: AtomicU64,
    pub mem_ft4: AtomicU64,
    pub mem_wspr: AtomicU64,
    pub mem_psk: AtomicU64,
    /// WSPR decodes not shown (types 2 and 3, badly formed) and refused by
    /// the re-encoding check.
    pub wspr_other: AtomicU64,
    pub wspr_refused: AtomicU64,
}

/// The header values (part of the digital report).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HfView {
    /// What runs on the channel now.
    pub running: Active,
    /// What the panel shows (None: nothing recognised).
    pub shown: Option<HfKind>,
    /// Tuned frequency, Hz.
    pub tuned_hz: f64,
    pub ft8_messages: u64,
    pub ft8_undecoded: u64,
    pub ft8_stations: usize,
    /// Median time offset of the last messages, s (the PC clock against
    /// the stations).
    pub ft8_clock_s: Option<f64>,
    pub cw_wpm: f32,
    pub cw_snr_db: f32,
    pub cw_chars: u64,
    pub cw_lines: u64,
    pub rtty_baud: f64,
    pub rtty_shift: f64,
    /// The teleprinter is recognised but too weak to read.
    pub rtty_weak: bool,
    pub rtty_chars: u64,
    pub rtty_lines: u64,
    pub ft4_messages: u64,
    pub ft4_undecoded: u64,
    pub ft4_stations: usize,
    pub wspr_spots: u64,
    pub wspr_stations: usize,
    pub psk_chars: u64,
    pub psk_lines: u64,
    /// Audio frequency of the PSK31 signal followed (Hz), 0 if none.
    pub psk_audio_hz: f64,
}

/// "45.45" for 45.45 Bd, "50" for 50 Bd, "speed not measurable" for 0.
pub fn baud_text(b: f64) -> String {
    if b <= 0.0 {
        "speed not measurable".into()
    } else if (b - b.round()).abs() < 0.005 {
        format!("{} Bd", b.round())
    } else {
        format!("{} Bd", num(b, 2))
    }
}

/// "−0.02 s" (typographic minus).
pub fn signed_s(v: f64) -> String {
    let t = num(v.abs(), 2);
    if v < -0.005 {
        format!("\u{2212}{t} s")
    } else if v > 0.005 {
        format!("+{t} s")
    } else {
        format!("{} s", num(0.0, 2))
    }
}

impl HfView {
    /// The header's text of the kind shown: "14.074 MHz · 9 messages · 5
    /// stations", "28 words per minute · signal 12 dB", "45.45 Bd ·
    /// offset 170 Hz".
    pub fn head_parts(&self) -> Vec<String> {
        let pl = |n: u64, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
        match self.shown {
            None => Vec::new(),
            Some(HfKind::Ft8) => vec![
                format!("{} MHz", num(self.tuned_hz / 1e6, 3)),
                pl(self.ft8_messages, "message", "messages"),
                pl(self.ft8_stations as u64, "station", "stations"),
            ],
            Some(HfKind::Ft4) => vec![
                format!("{} MHz", num(self.tuned_hz / 1e6, 4)),
                pl(self.ft4_messages, "message", "messages"),
                pl(self.ft4_stations as u64, "station", "stations"),
            ],
            Some(HfKind::Wspr) => vec![
                format!("{} MHz", num(self.tuned_hz / 1e6, 4)),
                pl(self.wspr_spots, "spot", "spots"),
                pl(self.wspr_stations as u64, "station", "stations"),
            ],
            Some(HfKind::Psk31) => {
                let mut p = Vec::new();
                if self.psk_audio_hz > 0.0 {
                    p.push(format!("signal at {} Hz", self.psk_audio_hz.round()));
                }
                p.push(pl(self.psk_chars, "character", "characters"));
                p
            }
            Some(HfKind::Cw) => {
                let mut p = Vec::new();
                if self.cw_wpm.is_finite() && self.cw_wpm > 0.0 {
                    p.push(format!("{} words per minute", self.cw_wpm.round()));
                }
                if self.cw_snr_db.is_finite() {
                    p.push(format!("signal {} dB", self.cw_snr_db.round()));
                }
                p
            }
            Some(HfKind::Rtty) => {
                // The speed once measured.
                let mut p: Vec<String> = (self.rtty_baud > 0.0).then(|| baud_text(self.rtty_baud)).into_iter().collect();
                p.push(format!("offset {} Hz", self.rtty_shift.round()));
                if self.rtty_weak {
                    p.push("too weak to read".into());
                }
                p
            }
        }
    }

    /// "PC clock: −0.02 s against the stations" (FT8, once a
    /// message was decoded).
    pub fn clock_text(&self) -> Option<String> {
        self.ft8_clock_s.map(|v| format!("PC clock: {} against the stations", signed_s(v)))
    }

    /// "Clear": the counts start again.
    pub fn reset_counts(&mut self) {
        (self.ft8_messages, self.ft8_undecoded, self.ft8_stations, self.ft8_clock_s) = (0, 0, 0, None);
        (self.cw_chars, self.cw_lines, self.rtty_chars, self.rtty_lines) = (0, 0, 0, 0);
        (self.ft4_messages, self.ft4_undecoded, self.ft4_stations) = (0, 0, 0);
        (self.wspr_spots, self.wspr_stations, self.psk_chars, self.psk_lines) = (0, 0, 0, 0);
    }
}

/// Maidenhead square of four characters ("JN45"); "RR73" is a reply.
pub fn is_locator(t: &str) -> bool {
    let b = t.as_bytes();
    t != "RR73" && b.len() == 4 && (b'A'..=b'R').contains(&b[0]) && (b'A'..=b'R').contains(&b[1]) && b[2].is_ascii_digit() && b[3].is_ascii_digit()
}

/// Centre of a four-character locator square: (latitude, longitude).
pub fn locator_centre(t: &str) -> Option<(f64, f64)> {
    if !is_locator(t) {
        return None;
    }
    let b = t.as_bytes();
    let lon = (b[0] - b'A') as f64 * 20.0 - 180.0 + (b[2] - b'0') as f64 * 2.0 + 1.0;
    let lat = (b[1] - b'A') as f64 * 10.0 - 90.0 + (b[3] - b'0') as f64 + 0.5;
    Some((lat, lon))
}

/// A token that can be a call sign: letters and digits (and '/'), at
/// least one of each, not a locator.
fn call_like(t: &str) -> bool {
    let t = t.trim_start_matches('<').trim_end_matches('>');
    (3..=11).contains(&t.len())
        && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '/')
        && t.chars().any(|c| c.is_ascii_digit())
        && t.chars().any(|c| c.is_ascii_alphabetic())
        && !is_locator(t)
}

/// Sender, locator and "CQ" of a message's text: "CQ [DX] CALL [LOC]",
/// "CALL1 CALL2 [R] [LOC | report | RRR | RR73 | 73]" (the sender is the
/// second call), "DE CALL", "QRZ CALL". Hashed calls not yet known
/// ("<...>") are no sender.
pub fn parse_message(text: &str) -> (Option<String>, Option<String>, bool) {
    let tok: Vec<&str> = text.split_whitespace().collect();
    if tok.is_empty() {
        return (None, None, false);
    }
    let cq = tok[0] == "CQ";
    let sender = if matches!(tok[0], "CQ" | "DE" | "QRZ") {
        tok[1..].iter().find(|t| call_like(t)).copied()
    } else if tok.len() >= 2 && (call_like(tok[0]) || tok[0].starts_with('<')) {
        tok.get(1).copied().filter(|t| call_like(t))
    } else {
        None
    };
    let sender = sender.map(|s| s.trim_start_matches('<').trim_end_matches('>').to_string());
    let loc = tok.last().filter(|t| tok.len() >= 2 && is_locator(t) && sender.is_some()).map(|t| t.to_string());
    (sender, loc, cq)
}

/// "102945" style time of day (UTC) of a unix second, "10:29:45".
pub fn utc_clock(unix: i64) -> String {
    let s = unix.rem_euclid(86_400);
    format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}

/// Distance in km from the receiver to a locator's centre, as "1 240 km".
pub fn distance_text(km: f64) -> String {
    if km < 10.0 {
        format!("{} km", num(km, 1))
    } else {
        format!("{} km", thousands(km.round() as i64))
    }
}

/// "Esporta" of FT8: one line per message (`;`, decimal comma, UTF-8 with BOM).
pub fn ft8_csv(rows: &[Ft8Row], rx: Option<(f64, f64)>) -> String {
    let mut out = String::from("\u{feff}time_utc;dB;time_offset_s;audio_frequency_Hz;message;locator;distance_km\r\n");
    for r in rows {
        let text = if r.decoded { r.text.clone() } else { "type not decoded".into() };
        let loc = r.locator.clone().unwrap_or_default();
        let dist = match (rx, r.locator.as_deref().and_then(locator_centre)) {
            (Some(a), Some(b)) => num_csv(crate::ui::geo::distance_km(a.0, a.1, b.0, b.1), 0),
            _ => String::new(),
        };
        out.push_str(&format!(
            "{};{};{};{};{};{};{}\r\n",
            utc_clock(r.slot_unix),
            num_csv(r.snr_db, 0),
            num_csv(r.dt_s, 2),
            num_csv(r.freq_hz, 1),
            csv_field(&text),
            loc,
            dist
        ));
    }
    out
}

/// "Export" of WSPR: one line per spot.
pub fn wspr_csv(rows: &[WsprRow], rx: Option<(f64, f64)>) -> String {
    let mut out = String::from("\u{feff}time_utc;dB;time_offset_s;frequency_MHz;drift_Hz_per_min;call;locator;power_dBm;power_W;distance_km\r\n");
    for r in rows {
        let dist = match (rx, locator_centre(&r.locator)) {
            (Some(a), Some(b)) => num_csv(crate::ui::geo::distance_km(a.0, a.1, b.0, b.1), 0),
            _ => String::new(),
        };
        out.push_str(&format!(
            "{};{};{};{};{};{};{};{};{};{}\r\n",
            &utc_clock(r.slot_unix)[..5],
            num_csv(r.snr_db, 0),
            num_csv(r.dt_s, 1),
            num_csv(r.freq_hz / 1e6, 6),
            num_csv(r.drift, 1),
            r.call,
            r.locator,
            r.dbm,
            num_csv(10f64.powf(r.dbm as f64 / 10.0) / 1000.0, 3),
            dist
        ));
    }
    out
}

/// "Esporta" of telegraphy / teleprinter: one line per text line.
pub fn text_csv(lines: &[TextLine]) -> String {
    let mut out = String::from("\u{feff}time;text\r\n");
    for l in lines {
        out.push_str(&format!("{};{}\r\n", l.clock, csv_field(&l.text)));
    }
    out
}

pub(super) fn csv_field(s: &str) -> String {
    if s.contains([';', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Mixer + integer decimation + exact-rate resampling of the channel.
struct Front {
    rot: (f64, f64),
    step: (f64, f64),
    renorm: u32,
    decim: Decim,
    /// Real and imaginary parts with one table (`Resampler::process_iq`).
    re: Resampler,
    mixed: Vec<Complex32>,
    dec: Vec<Complex32>,
}

impl Front {
    /// The channel at `chan_rate` with `shift_hz` brought to 0 Hz, out at
    /// exactly `rate`.
    fn new(chan_rate: f64, shift_hz: f64, rate: f64) -> Front {
        let decim = Decim::new(chan_rate, 2.0 * rate);
        let r = decim.output_rate();
        let w = -2.0 * std::f64::consts::PI * shift_hz / chan_rate;
        Front {
            rot: (1.0, 0.0),
            step: (w.cos(), w.sin()),
            renorm: 0,
            decim,
            re: Resampler::new(r, rate, 0.44 * rate),
            mixed: Vec::with_capacity(8192),
            dec: Vec::with_capacity(2048),
        }
    }

    fn heap_bytes(&self) -> usize {
        (self.mixed.capacity() + self.dec.capacity()) * 8 + 2 * 4 * (self.re.taps() + 4096) + 4 * self.re.taps() * 257
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<Complex32>) {
        self.mixed.clear();
        let (sr, si) = self.step;
        let (mut cr, mut ci) = self.rot;
        for &s in x {
            self.mixed.push(Complex32::new((s.re as f64 * cr - s.im as f64 * ci) as f32, (s.re as f64 * ci + s.im as f64 * cr) as f32));
            let nr = cr * sr - ci * si;
            ci = cr * si + ci * sr;
            cr = nr;
            self.renorm += 1;
            if self.renorm == 1024 {
                self.renorm = 0;
                let m = (cr * cr + ci * ci).sqrt();
                cr /= m;
                ci /= m;
            }
        }
        self.rot = (cr, ci);
        self.dec.clear();
        self.decim.process(&self.mixed, &mut self.dec);
        self.re.process_iq(&self.dec, out);
    }
}

/// Text lines of one decoder (worker side): the line open and when its
/// last character came.
#[derive(Default)]
struct LineMaker {
    open: bool,
    last_t: f64,
    chars: u64,
    lines: u64,
}

impl LineMaker {
    /// Adds the text decoded at channel time `t` to `lines`; closed lines
    /// go to `closed` (test output).
    fn add(&mut self, text: &str, t: f64, clock: &str, lines: &mut VecDeque<TextLine>, closed: &mut Vec<String>) {
        self.add_at(text, t, clock, 0.0, lines, closed);
    }

    fn add_at(&mut self, text: &str, t: f64, clock: &str, audio_hz: f64, lines: &mut VecDeque<TextLine>, closed: &mut Vec<String>) {
        for c in text.chars() {
            if c == '\r' {
                continue;
            }
            if self.open && (c == '\n' || t - self.last_t > LINE_PAUSE_S) {
                self.close(lines, closed);
            }
            if c == '\n' {
                continue;
            }
            if self.open {
                let len = lines.back().map_or(0, |l| l.text.chars().count());
                if (len >= LINE_CHARS && c == ' ') || len >= LINE_HARD {
                    self.close(lines, closed);
                }
            }
            if !self.open {
                if c.is_whitespace() {
                    continue;
                }
                if lines.len() >= LINES_KEEP {
                    lines.pop_front();
                }
                lines.push_back(TextLine { clock: clock.to_string(), text: String::new(), audio_hz });
                self.open = true;
                self.lines += 1;
            }
            if let Some(l) = lines.back_mut() {
                l.text.push(c);
            }
            if !c.is_whitespace() {
                self.chars += 1;
            }
            self.last_t = t;
        }
    }

    fn close(&mut self, lines: &mut VecDeque<TextLine>, closed: &mut Vec<String>) {
        self.open = false;
        if let Some(l) = lines.back_mut() {
            let t = l.text.trim_end().to_string();
            l.text = t;
            closed.push(format!("{} {}", l.clock, l.text));
        }
    }
}

/// FT8 on one channel (its slice comes from the DSP thread).
struct Ft8Run {
    rx: Ft8Receiver,
    rate: f64,
    /// Sample clock of the first slice sample fed, unix s.
    first_unix: f64,
    fed: u64,
    out: Vec<Ft8Decode>,
}

impl Ft8Run {
    fn new(rate: f64, unix: f64) -> Ft8Run {
        Ft8Run { rx: Ft8Receiver::new(rate, unix, FT8_CENTRE_AUDIO), rate, first_unix: unix, fed: 0, out: Vec::with_capacity(16) }
    }
}

/// FT4 on one channel (FT8's slice).
struct Ft4Run {
    rx: Ft4Receiver,
    rate: f64,
    first_unix: f64,
    fed: u64,
    out: Vec<Ft4Decode>,
}

impl Ft4Run {
    fn new(rate: f64, unix: f64) -> Ft4Run {
        Ft4Run { rx: Ft4Receiver::new(rate, unix, FT8_CENTRE_AUDIO), rate, first_unix: unix, fed: 0, out: Vec::with_capacity(16) }
    }
}

/// WSPR on one channel (FT8's slice).
struct WsprRun {
    rx: WsprReceiver,
    rate: f64,
    first_unix: f64,
    fed: u64,
    out: Vec<WsprDecode>,
}

impl WsprRun {
    fn new(rate: f64, unix: f64) -> WsprRun {
        WsprRun { rx: WsprReceiver::new(rate, unix, FT8_CENTRE_AUDIO), rate, first_unix: unix, fed: 0, out: Vec::with_capacity(16) }
    }
}

/// Telegraphy, teleprinter and PSK31 on one channel (one front end).
struct TextRun {
    /// Channel samples waiting for the next batch.
    pending: Vec<Complex32>,
    front: Front,
    slice: Vec<Complex32>,
    cw: Option<CwDecoder>,
    rtty: Option<(Decim, RttyDecoder, Vec<Complex32>)>,
    psk: Option<(Decim, Psk31Decoder, Vec<Complex32>)>,
    text: String,
}

/// One FT8 / FT4 / WSPR station of the channel (the right-hand tab's line).
struct Station {
    kind: HfKind,
    call: String,
    locator: Option<String>,
    messages: u64,
}

/// The three decoders of one channel (worker side).
pub(super) struct HfPart {
    pub gen: u64,
    chan_rate: f64,
    /// What the part was built for: tuned frequency (Hz, rounded), mode,
    /// bandwidth (Hz, rounded), the decoders.
    key: (i64, Mode, i64, Active),
    /// Channel time of this part, s.
    t: f64,
    ft8: Option<Ft8Run>,
    ft4: Option<Ft4Run>,
    wspr: Option<WsprRun>,
    text: Option<TextRun>,
    cw_lines: LineMaker,
    rtty_lines: LineMaker,
    psk_lines: LineMaker,
    /// Centre of the listening band (Hz from the dial): PSK31's audio.
    band_centre: f64,
    cw_seen: f64,
    rtty_seen: f64,
    rtty_status: Option<(bool, f64, f64)>,
    stations: Vec<Station>,
    dts: VecDeque<f64>,
    cleared: u64,
    view: HfView,
}

/// What the worker knows of the block.
pub(super) struct HfIn<'a> {
    pub tuned_hz: f64,
    pub mode: Mode,
    pub bw: f64,
    /// Sample clock of the block's first sample, unix s.
    pub unix: f64,
    pub active: Active,
    /// FT8 slice of the block (5000 Hz centred [`FT8_CENTRE_AUDIO`] above
    /// the dial, straight from the raw IQ) and its rate.
    pub ft8: &'a [Complex32],
    pub ft8_rate: f64,
    /// An SSTV picture is being received: telegraphy and teleprinter text
    /// is not taken.
    pub sstv_busy: bool,
}

impl HfPart {
    pub fn new(gen: u64, chan_rate: f64, b: &HfIn, shared: &DigitalShared) -> HfPart {
        let (centre, half) = passband(b.mode, b.bw);
        let text = (b.active.cw || b.active.rtty || b.active.psk).then(|| TextRun {
            pending: Vec::with_capacity((chan_rate * TEXT_BATCH_S) as usize + 8192),
            front: Front::new(chan_rate, centre, CW_RATE),
            slice: Vec::with_capacity(1024),
            cw: b.active.cw.then(|| CwDecoder::new(CW_RATE, 0.0, half.clamp(50.0, 2_500.0))),
            rtty: b.active.rtty.then(|| (Decim::new(CW_RATE, RTTY_RATE), RttyDecoder::new(RTTY_RATE, 0.0, RTTY_TUNE_HZ.min(half), false), Vec::with_capacity(512))),
            psk: b.active.psk.then(|| (Decim::new(CW_RATE, RTTY_RATE), Psk31Decoder::new(RTTY_RATE, half.clamp(50.0, 1_700.0)), Vec::with_capacity(512))),
            text: String::new(),
        });
        let shown = if b.active.ft8 {
            Some(HfKind::Ft8)
        } else if b.active.ft4 {
            Some(HfKind::Ft4)
        } else if b.active.wspr {
            Some(HfKind::Wspr)
        } else if b.active.psk {
            Some(HfKind::Psk31)
        } else {
            None
        };
        let view = HfView { running: b.active, tuned_hz: b.tuned_hz, shown, cw_wpm: f32::NAN, cw_snr_db: f32::NAN, ..HfView::default() };
        let cleared = {
            let mut log = shared.hf.lock().unwrap_or_else(|p| p.into_inner());
            log.clear();
            log.cleared
        };
        {
            let mut r = shared.lock();
            r.hf = view.clone();
            r.seq += 1;
        }
        HfPart {
            gen,
            chan_rate,
            key: Self::key_of(b),
            t: 0.0,
            ft8: b.active.ft8.then(|| Ft8Run::new(b.ft8_rate, b.unix)),
            ft4: b.active.ft4.then(|| Ft4Run::new(b.ft8_rate, b.unix)),
            wspr: b.active.wspr.then(|| WsprRun::new(b.ft8_rate, b.unix)),
            text,
            cw_lines: LineMaker::default(),
            rtty_lines: LineMaker::default(),
            psk_lines: LineMaker::default(),
            band_centre: centre,
            cw_seen: f64::NEG_INFINITY,
            rtty_seen: f64::NEG_INFINITY,
            rtty_status: None,
            stations: Vec::new(),
            dts: VecDeque::with_capacity(CLOCK_MSGS),
            cleared,
            view,
        }
    }

    fn key_of(b: &HfIn) -> (i64, Mode, i64, Active) {
        (b.tuned_hz.round() as i64, b.mode, b.bw.round() as i64, b.active)
    }

    /// FT8, telegraphy or teleprinter has something in the panel.
    pub fn shows(&self) -> bool {
        self.view.shown.is_some()
    }

    /// The part no longer fits the block (retune, mode, width, setting).
    pub fn stale(&self, gen: u64, b: &HfIn) -> bool {
        self.gen != gen || self.key != Self::key_of(b)
    }

    /// One channel block.
    pub fn block(&mut self, buf: &[Complex32], b: &HfIn, shared: &DigitalShared) {
        let dur = buf.len() as f64 / self.chan_rate;
        let mut changed = false;
        // "Svuota" in the window: the counts start again.
        let cleared = shared.hf.lock().unwrap_or_else(|p| p.into_inner()).cleared;
        if cleared != self.cleared {
            self.cleared = cleared;
            self.stations.clear();
            self.dts.clear();
            self.view.reset_counts();
            self.cw_lines = LineMaker::default();
            self.rtty_lines = LineMaker::default();
            self.psk_lines = LineMaker::default();
            changed = true;
        }
        if self.ft8.is_some() {
            changed |= self.ft8_block(b, shared);
        }
        if self.ft4.is_some() {
            changed |= self.ft4_block(b, shared);
        }
        if self.wspr.is_some() {
            changed |= self.wspr_block(b, shared);
        }
        if let Some(x) = self.text.as_mut() {
            x.pending.extend_from_slice(buf);
            if x.pending.len() as f64 >= TEXT_BATCH_S * self.chan_rate {
                let pending = std::mem::take(&mut x.pending);
                changed |= self.text_block(&pending, self.t + dur, b.sstv_busy, shared);
                if let Some(x) = self.text.as_mut() {
                    x.pending = pending;
                    x.pending.clear();
                }
            }
        }
        self.t += dur;
        if changed {
            let mut r = shared.lock();
            r.hf = self.view.clone();
            r.seq += 1;
        }
    }

    fn ft8_block(&mut self, b: &HfIn, shared: &DigitalShared) -> bool {
        let f = self.ft8.as_mut().expect("checked by the caller");
        let expect = f.first_unix + f.fed as f64 / f.rate;
        if (b.unix - expect).abs() > RESYNC_S || b.ft8_rate != f.rate {
            // A recording that started again, or samples lost: the slots
            // are counted again from this block.
            *f = Ft8Run::new(b.ft8_rate, b.unix);
        }
        let before = f.rx.slots_done();
        let t0 = Instant::now();
        f.rx.process(b.ft8, &mut f.out);
        f.fed += b.ft8.len() as u64;
        let slots = f.rx.slots_done() - before;
        let st = &shared.hf_stats;
        if slots > 0 {
            let ns = t0.elapsed().as_nanos() as u64 / slots as u64;
            st.ft8_slots.fetch_add(slots as u64, Ordering::Relaxed);
            st.ft8_slot_ns_sum.fetch_add(ns * slots as u64, Ordering::Relaxed);
            st.ft8_slot_ns_max.fetch_max(ns, Ordering::Relaxed);
            st.mem_ft8.fetch_max(f.rx.memory_bytes() as u64, Ordering::Relaxed);
        }
        if f.out.is_empty() {
            return false;
        }
        let mut out = std::mem::take(&mut f.out);
        out.sort_by(|a, b| a.slot_unix.cmp(&b.slot_unix).then(a.freq_hz.total_cmp(&b.freq_hz)));
        self.publish_ft8(&out, shared);
        out.clear();
        if let Some(f) = self.ft8.as_mut() {
            f.out = out;
        }
        true
    }

    fn ft4_block(&mut self, b: &HfIn, shared: &DigitalShared) -> bool {
        let f = self.ft4.as_mut().expect("checked by the caller");
        let expect = f.first_unix + f.fed as f64 / f.rate;
        if (b.unix - expect).abs() > RESYNC_S || b.ft8_rate != f.rate {
            *f = Ft4Run::new(b.ft8_rate, b.unix);
        }
        let before = f.rx.slots_done();
        let t0 = Instant::now();
        f.rx.process(b.ft8, &mut f.out);
        f.fed += b.ft8.len() as u64;
        let slots = f.rx.slots_done() - before;
        let st = &shared.hf_stats;
        let ns_all = t0.elapsed().as_nanos() as u64;
        st.ns_ft4.fetch_add(ns_all, Ordering::Relaxed);
        if slots > 0 {
            let ns = ns_all / slots as u64;
            st.ft4_slots.fetch_add(slots as u64, Ordering::Relaxed);
            st.ft4_slot_ns_sum.fetch_add(ns * slots as u64, Ordering::Relaxed);
            st.ft4_slot_ns_max.fetch_max(ns, Ordering::Relaxed);
            st.mem_ft4.fetch_max(f.rx.memory_bytes() as u64, Ordering::Relaxed);
        }
        if f.out.is_empty() {
            return false;
        }
        let mut out = std::mem::take(&mut f.out);
        out.sort_by(|a, b| a.slot_unix.cmp(&b.slot_unix).then(a.freq_hz.total_cmp(&b.freq_hz)));
        // The same rows as FT8's.
        let as8: Vec<Ft8Decode> = out
            .iter()
            .map(|d| Ft8Decode { slot_unix: d.slot_unix, snr_db: d.snr_db, dt_s: d.dt_s, freq_hz: d.freq_hz, payload: d.payload, message: d.message.clone(), sync: d.sync, iterations: d.iterations, metric: d.metric, hard_sync: d.hard_sync })
            .collect();
        self.publish(HfKind::Ft4, &as8, shared);
        out.clear();
        if let Some(f) = self.ft4.as_mut() {
            f.out = out;
        }
        true
    }

    fn wspr_block(&mut self, b: &HfIn, shared: &DigitalShared) -> bool {
        let f = self.wspr.as_mut().expect("checked by the caller");
        let expect = f.first_unix + f.fed as f64 / f.rate;
        if (b.unix - expect).abs() > RESYNC_S || b.ft8_rate != f.rate {
            *f = WsprRun::new(b.ft8_rate, b.unix);
        }
        let before = f.rx.slots_done();
        let t0 = Instant::now();
        f.rx.process(b.ft8, &mut f.out);
        f.fed += b.ft8.len() as u64;
        let slots = f.rx.slots_done() - before;
        let st = &shared.hf_stats;
        let ns_all = t0.elapsed().as_nanos() as u64;
        st.ns_wspr.fetch_add(ns_all, Ordering::Relaxed);
        if slots > 0 {
            let ns = ns_all / slots as u64;
            st.wspr_slots.fetch_add(slots as u64, Ordering::Relaxed);
            st.wspr_slot_ns_sum.fetch_add(ns * slots as u64, Ordering::Relaxed);
            st.wspr_slot_ns_max.fetch_max(ns, Ordering::Relaxed);
            st.mem_wspr.fetch_max(f.rx.memory_bytes() as u64, Ordering::Relaxed);
            st.wspr_other.store(f.rx.other_total, Ordering::Relaxed);
            st.wspr_refused.store(f.rx.refused_total, Ordering::Relaxed);
        }
        if f.out.is_empty() {
            return false;
        }
        let mut out = std::mem::take(&mut f.out);
        out.sort_by(|a, b| a.slot_unix.cmp(&b.slot_unix).then(a.freq_hz.total_cmp(&b.freq_hz)));
        self.publish_wspr(&out, b.tuned_hz, shared);
        out.clear();
        if let Some(f) = self.wspr.as_mut() {
            f.out = out;
        }
        true
    }

    fn publish_wspr(&mut self, out: &[WsprDecode], tuned_hz: f64, shared: &DigitalShared) {
        let rx = *shared.rx_pos.lock().unwrap_or_else(|p| p.into_inner());
        let mut lines = Vec::new();
        let mut rows = Vec::with_capacity(out.len());
        for d in out {
            let r = WsprRow {
                slot_unix: d.slot_unix,
                snr_db: d.snr_db,
                dt_s: d.dt_s,
                audio_hz: d.freq_hz,
                freq_hz: tuned_hz + d.freq_hz,
                drift: d.drift_hz_min,
                call: d.call.clone(),
                locator: d.locator.clone(),
                dbm: d.dbm,
            };
            lines.push(format!("[wspr] {}", wspr_line(&r)));
            rows.push(r);
            self.view.wspr_spots += 1;
        }
        if let Some(l) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            l.append(&mut lines);
        }
        {
            let mut log = shared.hf.lock().unwrap_or_else(|p| p.into_inner());
            for r in &rows {
                if log.wspr.len() >= WSPR_KEEP {
                    log.wspr.pop_front();
                }
                log.wspr.push_back(r.clone());
            }
            log.seq += 1;
        }
        let mut rep = shared.lock();
        for r in &rows {
            let i = self.station(HfKind::Wspr, &r.call);
            let s = &mut self.stations[i];
            s.messages += 1;
            s.locator = Some(r.locator.clone());
            let key = format!("WSPR {}", s.call);
            let mut head = format!("{key}, {}, {} dBm ({})", r.locator, r.dbm, etere_dsp::wspr::watts_text(r.dbm));
            if let (Some(a), Some(b)) = (rx, locator_centre(&r.locator)) {
                head.push_str(&format!(", {}", distance_text(crate::ui::geo::distance_km(a.0, a.1, b.0, b.1))));
            }
            let when = &utc_clock(r.slot_unix)[..5];
            let text = if s.messages == 1 { format!("{head}: 1 spot, at {when}") } else { format!("{head}: {} spots, the last at {when}", s.messages) };
            put_event(&mut rep, &key, text, s.messages > 1, self.t);
        }
        self.view.wspr_stations = self.stations.iter().filter(|s| s.kind == HfKind::Wspr).count();
        rep.seq += 1;
    }

    /// Index of the station (added if new).
    fn station(&mut self, kind: HfKind, call: &str) -> usize {
        match self.stations.iter().position(|s| s.kind == kind && s.call == call) {
            Some(i) => i,
            None => {
                self.stations.push(Station { kind, call: call.to_string(), locator: None, messages: 0 });
                self.stations.len() - 1
            }
        }
    }

    fn publish_ft8(&mut self, out: &[Ft8Decode], shared: &DigitalShared) {
        self.publish(HfKind::Ft8, out, shared);
    }

    /// FT8 or FT4 messages into the panel, the counts and the right-hand tab.
    fn publish(&mut self, kind: HfKind, out: &[Ft8Decode], shared: &DigitalShared) {
        let rx = *shared.rx_pos.lock().unwrap_or_else(|p| p.into_inner());
        let mut lines = Vec::new();
        let mut rows = Vec::with_capacity(out.len());
        let ft4 = kind == HfKind::Ft4;
        for d in out {
            lines.push(format!("[{}] {}", if ft4 { "ft4" } else { "ft8" }, crate::ft8test::fmt_decode(d)));
            let decoded = d.message.decoded;
            let (call, locator, cq) = if decoded { parse_message(&d.message.text) } else { (None, None, false) };
            rows.push(Ft8Row { slot_unix: d.slot_unix, snr_db: d.snr_db, dt_s: d.dt_s, freq_hz: d.freq_hz, text: d.message.text.clone(), decoded, call, locator, cq });
            if ft4 {
                self.view.ft4_messages += 1;
            } else {
                self.view.ft8_messages += 1;
            }
            if !decoded {
                if ft4 {
                    self.view.ft4_undecoded += 1;
                } else {
                    self.view.ft8_undecoded += 1;
                }
                continue;
            }
            if self.dts.len() >= CLOCK_MSGS {
                self.dts.pop_front();
            }
            self.dts.push_back(d.dt_s);
        }
        let mut v: Vec<f64> = self.dts.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        self.view.ft8_clock_s = v.get(v.len() / 2).copied();
        if let Some(l) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            l.append(&mut lines);
        }
        {
            let mut log = shared.hf.lock().unwrap_or_else(|p| p.into_inner());
            let list = if ft4 { &mut log.ft4 } else { &mut log.ft8 };
            for r in &rows {
                if list.len() >= FT8_KEEP {
                    list.pop_front();
                }
                list.push_back(r.clone());
            }
            log.seq += 1;
        }
        // One line per station in the right-hand tab, updated in place.
        let mut rep = shared.lock();
        for r in rows.iter().filter(|r| r.decoded) {
            let Some(call) = &r.call else { continue };
            let i = self.station(kind, call);
            let s = &mut self.stations[i];
            s.messages += 1;
            if r.locator.is_some() {
                s.locator.clone_from(&r.locator);
            }
            let key = format!("{} {}", kind.name(), s.call);
            let mut head = key.clone();
            if let Some(l) = &s.locator {
                head.push_str(&format!(", {l}"));
                if let (Some(a), Some(b)) = (rx, locator_centre(l)) {
                    head.push_str(&format!(", {}", distance_text(crate::ui::geo::distance_km(a.0, a.1, b.0, b.1))));
                }
            }
            let when = utc_clock(r.slot_unix);
            let text = if s.messages == 1 { format!("{head}: 1 message, at {when}") } else { format!("{head}: {} messages, the last at {when}", s.messages) };
            put_event(&mut rep, &key, text, s.messages > 1, self.t);
        }
        let n = self.stations.iter().filter(|s| s.kind == kind).count();
        if ft4 {
            self.view.ft4_stations = n;
        } else {
            self.view.ft8_stations = n;
        }
        rep.seq += 1;
    }

    /// A batch of channel samples ending at channel time `now` (s).
    fn text_block(&mut self, buf: &[Complex32], now: f64, sstv_busy: bool, shared: &DigitalShared) -> bool {
        let x = self.text.as_mut().expect("checked by the caller");
        let t0 = Instant::now();
        x.slice.clear();
        x.front.process(buf, &mut x.slice);
        let t1 = Instant::now();
        shared.hf_stats.ns_front.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        let mut changed = false;
        let mut closed: Vec<String> = Vec::new();
        let clock = super::digital::clock();
        // Telegraphy.
        let mut cw_new = false;
        if let Some(cw) = x.cw.as_mut() {
            x.text.clear();
            cw.process(&x.slice, &mut x.text);
            if sstv_busy {
                x.text.clear();
            }
            if x.text.chars().any(|c| !c.is_whitespace()) || (self.cw_lines.open && !x.text.is_empty()) {
                cw_new = true;
                let mut log = shared.hf.lock().unwrap_or_else(|p| p.into_inner());
                let mut cl = Vec::new();
                self.cw_lines.add(&x.text, now, &clock, &mut log.cw, &mut cl);
                log.cw_open = self.cw_lines.open;
                log.seq += 1;
                closed.extend(cl.into_iter().map(|l| format!("[cw] {l}")));
                if x.text.chars().any(|c| !c.is_whitespace()) {
                    self.cw_seen = now;
                }
            }
            // The header's values change only with the characters shown.
            if let Some(s) = (!x.text.is_empty()).then(|| cw.current()).flatten().filter(|s| s.chars > 0) {
                let (w, n) = (s.wpm_shown, s.snr_shown);
                let same = |a: f32, b: f32| a.round() == b.round() || (a.is_nan() && b.is_nan());
                if !same(w, self.view.cw_wpm) || !same(n, self.view.cw_snr_db) {
                    (self.view.cw_wpm, self.view.cw_snr_db) = (w, n);
                    changed = true;
                }
            }
            shared.hf_stats.ns_cw.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
            shared.hf_stats.mem_cw.fetch_max((cw.heap_bytes() + x.front.heap_bytes() + buf.len() * 8) as u64, Ordering::Relaxed);
        }
        // Teleprinter, on the same slice decimated to its rate.
        let mut rtty_new = false;
        if let Some((dec, rtty, s4)) = x.rtty.as_mut() {
            let t2 = Instant::now();
            s4.clear();
            dec.process(&x.slice, s4);
            x.text.clear();
            rtty.process(s4, &mut x.text);
            if sstv_busy {
                x.text.clear();
            }
            let st = rtty.status();
            let now_status = match st {
                Status::Nothing => None,
                Status::TooWeak(a) => Some((true, a.baud, a.family())),
                Status::Reading(a) => Some((false, a.baud, a.family())),
            };
            // The teleprinter claims the panel with text only (a measurement
            // too weak to read, two keyed carriers 170 Hz apart, is not news);
            // the header follows the library's status.
            if now_status != self.rtty_status {
                if let Some((weak, baud, shift)) = now_status {
                    (self.view.rtty_weak, self.view.rtty_shift) = (weak, shift);
                    if baud > 0.0 {
                        self.view.rtty_baud = baud;
                    }
                }
                self.rtty_status = now_status;
                changed = true;
            }
            if !x.text.is_empty() {
                rtty_new = x.text.chars().any(|c| !c.is_whitespace());
                if rtty_new {
                    self.rtty_seen = now;
                }
                let mut log = shared.hf.lock().unwrap_or_else(|p| p.into_inner());
                let mut cl = Vec::new();
                self.rtty_lines.add(&x.text, now, &clock, &mut log.rtty, &mut cl);
                log.rtty_open = self.rtty_lines.open;
                log.seq += 1;
                closed.extend(cl.into_iter().map(|l| format!("[rtty] {l}")));
            }
            shared.hf_stats.ns_rtty.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
            shared.hf_stats.mem_rtty.fetch_max(rtty.heap_bytes() as u64, Ordering::Relaxed);
        }
        // PSK31, on the same slice decimated to 4000 Hz.
        let mut psk_new = false;
        if let Some((dec, psk, s4)) = x.psk.as_mut() {
            let t2 = Instant::now();
            s4.clear();
            dec.process(&x.slice, s4);
            x.text.clear();
            psk.process(s4, &mut x.text);
            if sstv_busy {
                x.text.clear();
            }
            let audio = psk.status().map_or(0.0, |s| (self.band_centre + s.offset_hz).abs());
            if (audio - self.view.psk_audio_hz).abs() >= 0.5 && (audio == 0.0 || psk.status().is_some_and(|s| s.locked)) {
                self.view.psk_audio_hz = audio;
                changed = true;
            }
            if !x.text.is_empty() || (self.psk_lines.open && now - self.psk_lines.last_t > LINE_PAUSE_S) {
                psk_new = x.text.chars().any(|c| !c.is_whitespace());
                let mut log = shared.hf.lock().unwrap_or_else(|p| p.into_inner());
                let mut cl = Vec::new();
                if x.text.is_empty() {
                    self.psk_lines.close(&mut log.psk, &mut cl);
                } else {
                    self.psk_lines.add_at(&x.text, now, &clock, audio, &mut log.psk, &mut cl);
                }
                log.psk_open = self.psk_lines.open;
                log.seq += 1;
                closed.extend(cl.into_iter().map(|l| format!("[psk31] {l}")));
            }
            shared.hf_stats.ns_psk.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
            shared.hf_stats.mem_psk.fetch_max(psk.heap_bytes() as u64, Ordering::Relaxed);
        }
        if !closed.is_empty() {
            if let Some(l) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                l.append(&mut closed);
            }
        }
        // Who keeps the panel: the one recognised first, until it has been
        // silent for HOLD_S while the other one is there.
        let recent = |seen: f64| now - seen <= HOLD_S;
        let shown = match self.view.shown {
            Some(HfKind::Psk31) => Some(HfKind::Psk31),
            None if recent(self.cw_seen) && self.cw_seen >= self.rtty_seen => Some(HfKind::Cw),
            None if recent(self.rtty_seen) => Some(HfKind::Rtty),
            None if recent(self.cw_seen) => Some(HfKind::Cw),
            Some(HfKind::Cw) if !recent(self.cw_seen) && recent(self.rtty_seen) => Some(HfKind::Rtty),
            Some(HfKind::Rtty) if !recent(self.rtty_seen) && recent(self.cw_seen) => Some(HfKind::Cw),
            s => s,
        };
        if shown != self.view.shown {
            self.view.shown = shown;
            changed = true;
        }
        if cw_new || rtty_new || psk_new {
            self.view.cw_chars = self.cw_lines.chars;
            self.view.cw_lines = self.cw_lines.lines;
            self.view.rtty_chars = self.rtty_lines.chars;
            self.view.rtty_lines = self.rtty_lines.lines;
            self.view.psk_chars = self.psk_lines.chars;
            self.view.psk_lines = self.psk_lines.lines;
            self.event_lines(cw_new, rtty_new, psk_new, &clock, shared);
            changed = true;
        }
        changed
    }

    /// "Morse (CW), 28 words per minute: 120 characters, the last at
    /// 10:34:15" (one line, updated in place); the same for the teleprinter.
    fn event_lines(&self, cw: bool, rtty: bool, psk: bool, clock: &str, shared: &DigitalShared) {
        let mut rep = shared.lock();
        let mut put = |key: &str, head: String, n: u64| {
            let text = format!("{head}: {n} {}, the last at {clock}", if n == 1 { "character" } else { "characters" });
            match rep.events.iter_mut().rev().find(|e| e.text.starts_with(key)) {
                Some(e) => e.text = text,
                None => {
                    if rep.events.len() >= EVENTS_KEEP {
                        rep.events.pop_front();
                    }
                    rep.events.push_back(DigitalEvent { clock: clock.to_string(), t: self.t, text });
                    rep.events_total += 1;
                }
            }
        };
        if cw {
            let w = self.view.cw_wpm;
            let head = if w.is_finite() && w > 0.0 { format!("Morse (CW), {} words per minute", w.round()) } else { "Morse (CW)".to_string() };
            put("Morse (CW)", head, self.view.cw_chars);
        }
        if rtty {
            put("RTTY", format!("RTTY, {}", baud_text(self.view.rtty_baud)), self.view.rtty_chars);
        }
        if psk {
            put("PSK31", format!("PSK31 at {} Hz", self.view.psk_audio_hz.round()), self.view.psk_chars);
        }
        rep.seq += 1;
    }
}


/// One line of the right-hand tab per station, updated in place (`key`
/// starts the line; `update`: the station was there already).
pub(super) fn put_event(rep: &mut super::digital::DigitalReport, key: &str, text: String, update: bool, t: f64) {
    let same = |e: &DigitalEvent| e.text.starts_with(&format!("{key},")) || e.text.starts_with(&format!("{key}:"));
    match rep.events.iter_mut().rev().find(|e| same(e)).filter(|_| update) {
        Some(e) => {
            e.text = text;
            e.clock = super::digital::clock();
        }
        None => {
            if rep.events.len() >= EVENTS_KEEP {
                rep.events.pop_front();
            }
            rep.events.push_back(DigitalEvent { clock: super::digital::clock(), t, text });
            rep.events_total += 1;
        }
    }
}

/// A WSPR spot as one line of the test output.
pub fn wspr_line(r: &WsprRow) -> String {
    format!(
        "{} {:>4.0} {:>5.1} {:>11.6} {:>+5.1} {} {} {} dBm ({})",
        &utc_clock(r.slot_unix)[..5],
        r.snr_db,
        r.dt_s,
        r.freq_hz / 1e6,
        r.drift,
        r.call,
        r.locator,
        r.dbm,
        etere_dsp::wspr::watts_text(r.dbm)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn when_they_run() {
        let a = |s, m, f| active(s, m, f);
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 14.074e6), Active { ft8: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 14.0743e6), Active { ft8: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 14.0744e6), Active { cw: true, rtty: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Lsb, 7.074e6), Active { cw: true, rtty: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Nfm, 14.074e6), Active::default());
        assert_eq!(a(DigitalSetting::Auto, Mode::Am, 7.0e6), Active::default());
        assert_eq!(a(DigitalSetting::Ft8, Mode::Usb, 14.0744e6), Active { ft8: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Cw, Mode::Usb, 14.074e6), Active { cw: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Rtty, Mode::Nfm, 145.0e6), Active { rtty: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Dmr, Mode::Usb, 14.074e6), Active::default());
        assert!(ft8_dial(432.174e6) && ft8_dial(50.3232e6) && !ft8_dial(50.318e6));
        // FT4, WSPR and PSK31 on their frequencies, in USB only.
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 14.0803e6), Active { ft4: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 50.318e6), Active { ft4: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 14.0956e6), Active { wspr: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 0.4742e6), Active { wspr: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 14.0697e6), Active { psk: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Usb, 14.0962e6), Active { cw: true, rtty: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Auto, Mode::Lsb, 14.070e6), Active { cw: true, rtty: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Psk31, Mode::Lsb, 7.040e6), Active { psk: true, ..Default::default() });
        assert_eq!(a(DigitalSetting::Wspr, Mode::Usb, 7.0e6), Active { wspr: true, ..Default::default() });
        assert!(Active { wspr: true, ..Default::default() }.slice() && !Active { psk: true, ..Default::default() }.slice());
        assert_eq!(passband(Mode::Usb, 2800.0), (1400.0, 1400.0));
        assert_eq!(passband(Mode::Lsb, 2800.0), (-1400.0, 1400.0));
    }

    #[test]
    fn messages_and_locators() {
        assert_eq!(parse_message("CQ Q7DX KN22"), (Some("Q7DX".into()), Some("KN22".into()), true));
        assert_eq!(parse_message("CQ DX Q7DX KN22"), (Some("Q7DX".into()), Some("KN22".into()), true));
        assert_eq!(parse_message("CQ 290 Q7DX"), (Some("Q7DX".into()), None, true));
        assert_eq!(parse_message("Q4AB Q9ZZ RR73"), (Some("Q9ZZ".into()), None, false));
        assert_eq!(parse_message("Q4AB Q9ZZ R JO64"), (Some("Q9ZZ".into()), Some("JO64".into()), false));
        assert_eq!(parse_message("Q5LA Q8SN R-02"), (Some("Q8SN".into()), None, false));
        assert_eq!(parse_message("<...> Q1ABC RR73"), (Some("Q1ABC".into()), None, false));
        assert_eq!(parse_message("Q1ABC <...> 73"), (None, None, false));
        assert_eq!(parse_message("TNX FER QSO"), (None, None, false));
        assert!(is_locator("JN45") && !is_locator("RR73") && !is_locator("ZZ11"));
        let (lat, lon) = locator_centre("JN45").unwrap();
        assert!((lat - 45.5).abs() < 1e-9 && (lon - 9.0).abs() < 1e-9);
        assert_eq!(utc_clock(1_797_157_845), "10:30:45");
        assert_eq!(distance_text(1240.4), "1 240 km");
        assert_eq!(signed_s(-0.02), "\u{2212}0.02 s");
        assert_eq!(baud_text(45.45), "45.45 Bd");
        assert_eq!(baud_text(50.0), "50 Bd");
    }

    #[test]
    fn lines_break_on_pause_and_length() {
        let mut m = LineMaker::default();
        let mut lines = VecDeque::new();
        let mut closed = Vec::new();
        m.add("CQ TEST Q1ABC ", 1.0, "10:00:01", &mut lines, &mut closed);
        m.add("Q1ABC", 2.0, "10:00:02", &mut lines, &mut closed);
        assert_eq!(lines.len(), 1);
        // A pause of more than 3 s: a new line with its own time.
        m.add(" TU", 6.0, "10:00:06", &mut lines, &mut closed);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "CQ TEST Q1ABC Q1ABC");
        assert_eq!(lines[1], TextLine { clock: "10:00:06".into(), text: "TU".into(), ..Default::default() });
        assert_eq!(closed, ["10:00:01 CQ TEST Q1ABC Q1ABC"]);
        // 60 characters: the line ends at the next space.
        let long = "ABCDE ".repeat(12);
        m.add(&long, 7.0, "10:00:07", &mut lines, &mut closed);
        assert!(lines.iter().all(|l| l.text.chars().count() <= LINE_CHARS + 6), "{lines:?}");
        // Teleprinter line feeds end lines too.
        let mut m = LineMaker::default();
        let mut lines = VecDeque::new();
        m.add("RYRY\r\nCQ CQ\n", 1.0, "10:00:01", &mut lines, &mut closed);
        assert_eq!(lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(), ["RYRY", "CQ CQ"]);
        assert_eq!(m.chars, 8);
    }

    #[test]
    fn csv_exports() {
        let rows = vec![
            Ft8Row { slot_unix: 1_797_157_845, snr_db: -6.2, dt_s: -0.02, freq_hz: 1634.1, text: "CQ Q7DX KN22".into(), decoded: true, call: Some("Q7DX".into()), locator: Some("KN22".into()), cq: true },
            Ft8Row { slot_unix: 1_797_157_860, snr_db: -16.0, dt_s: 0.3, freq_hz: 738.0, text: "type not decoded (i3=0 n3=1) 00".into(), decoded: false, ..Default::default() },
        ];
        let c = ft8_csv(&rows, Some((45.4642, 9.19)));
        let l: Vec<&str> = c.trim_end().split("\r\n").collect();
        assert_eq!(l[0], "\u{feff}time_utc;dB;time_offset_s;audio_frequency_Hz;message;locator;distance_km");
        assert!(l[1].starts_with("10:30:45;-6;-0,02;1634,1;CQ Q7DX KN22;KN22;"), "{}", l[1]);
        assert_eq!(l[2], "10:31:00;-16;0,30;738,0;type not decoded;;");
        let t = text_csv(&[TextLine { clock: "10:34:02".into(), text: "CQ TEST; Q1ABC".into(), ..Default::default() }]);
        assert_eq!(t, "\u{feff}time;text\r\n10:34:02;\"CQ TEST; Q1ABC\"\r\n");
    }

    #[test]
    fn front_keeps_a_tone_at_the_exact_rate() {
        // 83 333 Hz channel, tone 1900 Hz above the dial; the FT8 slice is
        // centred 1500 Hz above it: the tone comes out at +400 Hz, 5000 Hz.
        let fs = 2e6 / 24.0;
        let mut f = Front::new(fs, FT8_CENTRE_AUDIO, FT8_RATE);
        let n = (fs * 2.0) as usize;
        let x: Vec<Complex32> = (0..n).map(|i| Complex32::from_polar(0.3, (2.0 * std::f64::consts::PI * 1900.0 * i as f64 / fs) as f32)).collect();
        let mut y = Vec::new();
        for c in x.chunks(5555) {
            f.process(c, &mut y);
        }
        assert!((y.len() as f64 - 2.0 * FT8_RATE).abs() < 200.0, "{}", y.len());
        let y = &y[500..];
        let mut acc = Complex32::new(0.0, 0.0);
        for w in y.windows(2) {
            acc += w[1] * w[0].conj();
        }
        let hz = acc.arg() as f64 * FT8_RATE / (2.0 * std::f64::consts::PI);
        assert!((hz - 400.0).abs() < 1.0, "{hz}");
        let mag = y.iter().map(|c| c.norm()).sum::<f32>() / y.len() as f32;
        assert!((mag - 0.3).abs() < 0.01, "{mag}");
    }
}
