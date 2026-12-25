//! Digital decoding of the tuned channel during normal listening (DMR,
//! TETRA, NXDN 4800 in automatic mode, and the data systems APRS, VDL2,
//! ACARS, POCSAG, FLEX): the DSP thread's side ([`DigitalLink`]) and the worker
//! thread.
//!
//! The DSP thread runs a small DDC of its own on the raw IQ blocks (the
//! channel at [`etere_dsp::digital::WORK_RATE`]) and hands the channel
//! samples to the worker through a bounded queue of recycled buffers: when
//! no buffer is free or the queue is full the block is dropped and counted;
//! the DSP thread never waits. The worker runs
//! [`etere_dsp::digital::DigitalDecoder`], publishes what it decodes for the
//! window ([`DigitalReport`]) and, for DMR voice in clear (feature
//! `vocoder`), the voice at 48 kHz through a lock-free ring.
//!
//! Audio rule (applied by the DSP thread on the 48 kHz audio): while no
//! digital carrier was proven in the last [`RECOGNISED_S`] the analogue
//! audio is left exactly as it is; once proven it fades out (20 ms) and the
//! decoded voice, if any, is played through a small jitter buffer.
//! Encrypted traffic is never played: the decoders drop it. The data
//! systems never touch the audio (bursty traffic: the user decides what to
//! hear); they run on the same channel samples, chosen by
//! [`auto_data_systems`] in automatic mode or forced by the setting.
//!
//! Small devices on the tuned frequency (433.05-434.79 and 868-870 MHz, in
//! automatic mode only): there the DSP thread's DDC makes a slice of about
//! 250 kS/s instead ([`etere_dsp::ism::tuned::SLICE_RATE`]); the worker
//! decimates it to the channel the decoders above need ([`Decim`]) and runs
//! the burst detector and the ISM decoders on the slice
//! ([`etere_dsp::ism::tuned::Tuned`]). Elsewhere nothing of this runs.
//!
//! Meters at 169 MHz (Wireless M-Bus mode N, 169.400-169.475 MHz, in
//! automatic mode only): the worker runs the narrow receiver of the VFO's
//! channel ([`etere_dsp::ism::nmode::NReceiver::one_channel`]) on the
//! digital channel as it is; its frames are shown like the other sensors.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use etere_dsp::data::{self, DataDecoder, DataEvent, DataSystem};
use etere_dsp::digital::{Counts, DigitalDecoder, Output, System, TetraEvent, Want, WORK_RATE};
use etere_dsp::dmr::{Event as DmrEv, Privacy};
use etere_dsp::nx::nxdn::{CallInfo, CallType, EndReason, Event as NxEv, Message as NxMsg, Nxdn, NxdnEvent, Withheld};
use etere_dsp::nx::{NxFrontEnd, SymbolStream};
use etere_dsp::ism::nmode;
use etere_dsp::ism::tuned::{self as ism_tuned, Tuned};
use etere_dsp::{digitext, Complex32, Ddc, Decim};

#[cfg(feature = "vocoder")]
use crate::audio::AUDIO_RATE;

/// "Digitale" setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DigitalSetting {
    #[default]
    Auto,
    Off,
    Dmr,
    Tetra,
    Dstar,
    Ysf,
    Dpmr,
    P25,
    Aprs,
    Vdl2,
    Acars,
    Pocsag,
    Flex,
    Tlm,
    Ais,
    Packet9600,
    Dsc,
    Ft8,
    Cw,
    Rtty,
    Sstv,
    Fax,
    Hfdl,
    Lora,
    Vor,
    Meteor,
    Ft4,
    Wspr,
    Psk31,
}

impl DigitalSetting {
    pub const ALL: [DigitalSetting; 29] = [
        DigitalSetting::Auto,
        DigitalSetting::Off,
        DigitalSetting::Dmr,
        DigitalSetting::Tetra,
        DigitalSetting::Dstar,
        DigitalSetting::Ysf,
        DigitalSetting::Dpmr,
        DigitalSetting::P25,
        DigitalSetting::Aprs,
        DigitalSetting::Vdl2,
        DigitalSetting::Acars,
        DigitalSetting::Pocsag,
        DigitalSetting::Flex,
        DigitalSetting::Tlm,
        DigitalSetting::Ais,
        DigitalSetting::Packet9600,
        DigitalSetting::Dsc,
        DigitalSetting::Ft8,
        DigitalSetting::Ft4,
        DigitalSetting::Wspr,
        DigitalSetting::Psk31,
        DigitalSetting::Cw,
        DigitalSetting::Rtty,
        DigitalSetting::Sstv,
        DigitalSetting::Fax,
        DigitalSetting::Hfdl,
        DigitalSetting::Lora,
        DigitalSetting::Vor,
        DigitalSetting::Meteor,
    ];

    /// Value in the settings file (unchanged since the Italian interface:
    /// the window and the printed lines use [`DigitalSetting::label`]).
    pub fn key(self) -> &'static str {
        match self {
            DigitalSetting::Auto => "Automatico",
            DigitalSetting::Off => "Spento",
            DigitalSetting::Dmr => "DMR",
            DigitalSetting::Tetra => "TETRA",
            DigitalSetting::Dstar => "D-STAR",
            DigitalSetting::Ysf => "YSF",
            DigitalSetting::Dpmr => "dPMR",
            DigitalSetting::P25 => "P25",
            DigitalSetting::Aprs => "APRS",
            DigitalSetting::Vdl2 => "VDL2",
            DigitalSetting::Acars => "ACARS",
            DigitalSetting::Pocsag => "POCSAG",
            DigitalSetting::Flex => "FLEX",
            DigitalSetting::Tlm => "Telemisura 300 Bd",
            DigitalSetting::Ais => "AIS (navi)",
            DigitalSetting::Packet9600 => "Packet 9600",
            DigitalSetting::Dsc => "DSC (ships)",
            DigitalSetting::Ft8 => "FT8",
            DigitalSetting::Cw => "Telegrafia",
            DigitalSetting::Rtty => "Telescrivente",
            DigitalSetting::Sstv => "SSTV",
            DigitalSetting::Fax => "Weather fax",
            DigitalSetting::Hfdl => "HFDL",
            DigitalSetting::Lora => "LoRa",
            DigitalSetting::Vor => "VOR",
            DigitalSetting::Meteor => "Meteor",
            DigitalSetting::Ft4 => "FT4",
            DigitalSetting::Wspr => "WSPR",
            DigitalSetting::Psk31 => "PSK31",
        }
    }

    pub fn from_key(s: &str) -> Option<DigitalSetting> {
        DigitalSetting::ALL.into_iter().find(|d| d.key().eq_ignore_ascii_case(s))
    }

    /// Name in the window and in the printed lines.
    pub fn label(self) -> &'static str {
        match self {
            DigitalSetting::Auto => "Automatic",
            DigitalSetting::Off => "Off",
            DigitalSetting::Dmr => "DMR",
            DigitalSetting::Tetra => "TETRA",
            DigitalSetting::Dstar => "D-STAR",
            DigitalSetting::Ysf => "YSF",
            DigitalSetting::Dpmr => "dPMR",
            DigitalSetting::P25 => "P25",
            DigitalSetting::Aprs => "APRS",
            DigitalSetting::Vdl2 => "VDL2",
            DigitalSetting::Acars => "ACARS",
            DigitalSetting::Pocsag => "POCSAG",
            DigitalSetting::Flex => "FLEX",
            DigitalSetting::Tlm => "Telemetry 300 Bd",
            DigitalSetting::Ais => "AIS (ships)",
            DigitalSetting::Packet9600 => "Packet 9600",
            DigitalSetting::Dsc => "DSC (ships)",
            DigitalSetting::Ft8 => "FT8",
            DigitalSetting::Cw => "Morse (CW)",
            DigitalSetting::Rtty => "RTTY",
            DigitalSetting::Sstv => "SSTV",
            DigitalSetting::Fax => "Weather fax",
            DigitalSetting::Hfdl => "HFDL",
            DigitalSetting::Lora => "LoRa",
            DigitalSetting::Vor => "VOR",
            DigitalSetting::Meteor => "Meteor",
            DigitalSetting::Ft4 => "FT4",
            DigitalSetting::Wspr => "WSPR",
            DigitalSetting::Psk31 => "PSK31",
        }
    }

    #[cfg(test)]
    pub fn from_label(s: &str) -> Option<DigitalSetting> {
        DigitalSetting::ALL.into_iter().find(|d| d.label().eq_ignore_ascii_case(s))
    }

    /// `--digital auto|off|dmr|tetra|dstar|ysf|dpmr|p25|aprs|vdl2|acars|pocsag|flex|telemetry|ais|dsc|ft8|ft4|wspr|psk31|cw|rtty|sstv|fax|hfdl|lora|vor|meteor`
    /// (also the Italian values of the earlier versions: automatico, spento,
    /// telemisura, telegrafia, telescrivente).
    pub fn from_cli(s: &str) -> Option<DigitalSetting> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "automatico" => Some(DigitalSetting::Auto),
            "off" | "spento" => Some(DigitalSetting::Off),
            "dmr" => Some(DigitalSetting::Dmr),
            "tetra" => Some(DigitalSetting::Tetra),
            "dstar" | "d-star" => Some(DigitalSetting::Dstar),
            "ysf" | "fusion" => Some(DigitalSetting::Ysf),
            "dpmr" => Some(DigitalSetting::Dpmr),
            "p25" => Some(DigitalSetting::P25),
            "aprs" => Some(DigitalSetting::Aprs),
            "vdl2" => Some(DigitalSetting::Vdl2),
            "acars" => Some(DigitalSetting::Acars),
            "pocsag" => Some(DigitalSetting::Pocsag),
            "flex" => Some(DigitalSetting::Flex),
            "tlm" | "telemetry" | "telemisura" => Some(DigitalSetting::Tlm),
            "ais" => Some(DigitalSetting::Ais),
            "packet9600" => Some(DigitalSetting::Packet9600),
            "dsc" => Some(DigitalSetting::Dsc),
            "ft8" => Some(DigitalSetting::Ft8),
            "ft4" => Some(DigitalSetting::Ft4),
            "wspr" => Some(DigitalSetting::Wspr),
            "psk31" | "psk" => Some(DigitalSetting::Psk31),
            "cw" | "telegrafia" => Some(DigitalSetting::Cw),
            "rtty" | "telescrivente" => Some(DigitalSetting::Rtty),
            "sstv" => Some(DigitalSetting::Sstv),
            "fax" => Some(DigitalSetting::Fax),
            "hfdl" => Some(DigitalSetting::Hfdl),
            "lora" => Some(DigitalSetting::Lora),
            "vor" => Some(DigitalSetting::Vor),
            "meteor" => Some(DigitalSetting::Meteor),
            _ => None,
        }
    }

    /// The DMR / TETRA decoder wanted (none when off or a data system is
    /// forced).
    pub fn want(self) -> Option<Want> {
        match self {
            DigitalSetting::Auto => Some(Want::Auto),
            DigitalSetting::Dmr => Some(Want::Dmr),
            DigitalSetting::Tetra => Some(Want::Tetra),
            _ => None,
        }
    }

    /// The data system forced by the setting.
    pub fn forced_data(self) -> Option<DataSystem> {
        match self {
            DigitalSetting::Aprs => Some(DataSystem::Aprs),
            DigitalSetting::Vdl2 => Some(DataSystem::Vdl2),
            DigitalSetting::Acars => Some(DataSystem::Acars),
            DigitalSetting::Pocsag => Some(DataSystem::Pocsag),
            DigitalSetting::Flex => Some(DataSystem::Flex),
            DigitalSetting::Tlm => Some(DataSystem::Tlm),
            DigitalSetting::Ais => Some(DataSystem::Ais),
            DigitalSetting::Packet9600 => Some(DataSystem::Packet9600),
            DigitalSetting::Dsc => Some(DataSystem::Dsc),
            _ => None,
        }
    }

    /// The data decoders that run on a channel tuned to `tuned_hz`.
    pub fn data_systems(self, tuned_hz: f64) -> &'static [DataSystem] {
        match self {
            DigitalSetting::Auto => auto_data_systems(tuned_hz),
            DigitalSetting::Aprs => &[DataSystem::Aprs],
            DigitalSetting::Vdl2 => &[DataSystem::Vdl2],
            DigitalSetting::Acars => &[DataSystem::Acars],
            DigitalSetting::Pocsag => &[DataSystem::Pocsag],
            DigitalSetting::Flex => &[DataSystem::Flex],
            DigitalSetting::Tlm => &[DataSystem::Tlm],
            DigitalSetting::Ais => &[DataSystem::Ais],
            DigitalSetting::Packet9600 => &[DataSystem::Packet9600],
            DigitalSetting::Dsc => &[DataSystem::Dsc],
            DigitalSetting::Off | DigitalSetting::Dmr | DigitalSetting::Tetra | DigitalSetting::Dstar | DigitalSetting::Ysf | DigitalSetting::Dpmr | DigitalSetting::P25 | DigitalSetting::Ft8 | DigitalSetting::Cw | DigitalSetting::Rtty | DigitalSetting::Sstv | DigitalSetting::Fax | DigitalSetting::Hfdl | DigitalSetting::Lora | DigitalSetting::Vor | DigitalSetting::Meteor | DigitalSetting::Ft4 | DigitalSetting::Wspr | DigitalSetting::Psk31 => &[],
        }
    }
}

/// Automatic mode: the data decoders worth running on the tuned frequency
/// (centre + offset, the one listened to). APRS and the 9600 bit/s packets
/// of the amateur satellites on 144-146 and 430-440 MHz, ACARS on the VHF airband (with VDL2 on its top 300 kHz),
/// POCSAG and FLEX (one front end for both) anywhere else from 25 to 1000 MHz, except on the two AIS channels
/// (+-12.5 kHz), where only AIS runs.
pub fn auto_data_systems(tuned_hz: f64) -> &'static [DataSystem] {
    let mhz = tuned_hz / 1e6;
    if etere_dsp::ais::on_channel(tuned_hz) {
        &[DataSystem::Ais]
    } else if (144.0..=146.0).contains(&mhz) || (430.0..=440.0).contains(&mhz) {
        &[DataSystem::Aprs, DataSystem::Packet9600]
    } else if (136.7..=137.0).contains(&mhz) {
        &[DataSystem::Acars, DataSystem::Vdl2]
    } else if (118.0..=137.0).contains(&mhz) {
        &[DataSystem::Acars]
    } else if (25.0..=1000.0).contains(&mhz) {
        &[DataSystem::Pocsag, DataSystem::Flex]
    } else {
        &[]
    }
}

/// D-STAR is decoded on the channel: forced, or in automatic mode on the
/// amateur bands where it is used (144-146, 430-440, 1240-1300 MHz) and in
/// NFM only. Elsewhere nothing of it runs.
pub fn dstar_active(setting: DigitalSetting, mode: etere_dsp::Mode, tuned_hz: f64) -> bool {
    setting == DigitalSetting::Dstar || (setting == DigitalSetting::Auto && mode == etere_dsp::Mode::Nfm && etere_dsp::dstar::in_band(tuned_hz))
}

/// YSF is decoded on the channel: forced, or in automatic mode where
/// D-STAR is (the same amateur bands, NFM only). Elsewhere nothing of it
/// runs.
pub fn ysf_active(setting: DigitalSetting, mode: etere_dsp::Mode, tuned_hz: f64) -> bool {
    setting == DigitalSetting::Ysf || (setting == DigitalSetting::Auto && mode == etere_dsp::Mode::Nfm && etere_dsp::ysf::in_band(tuned_hz))
}

/// YSF stays the system shown this long after its transmission ended.
const YS_SHOWN_S: f64 = 2.0;

/// dPMR is decoded on the channel: forced, or in automatic mode wherever
/// NXDN is (the same modulation: one front end and one symbol stream for
/// both).
pub fn dpmr_active(setting: DigitalSetting) -> bool {
    matches!(setting, DigitalSetting::Dpmr | DigitalSetting::Auto)
}

/// dPMR stays the system shown this long after its transmission ended.
const DP_SHOWN_S: f64 = 2.0;

/// D-STAR stays the system shown this long after its transmission ended.
const DS_SHOWN_S: f64 = 2.0;
/// The call state of D-STAR: the voice (AMBE 2020) is not decoded.
pub const DS_VOICE_STATE: &str = "voice not played (AMBE codec not supported)";

/// A data message of a system counts for "Sistema" this long (channel time).
pub const DATA_SHOWN_S: f64 = 60.0;

/// A digital carrier counts as recognised this long after its last valid
/// sync (analogue audio muted).
pub const RECOGNISED_S: f64 = 1.0;
/// Events kept for the window.
pub const EVENTS_KEEP: usize = 300;
/// The same log line within this long of its showing is shown once, s.
pub const REPEAT_S: f64 = 2.0;

/// The log's rule for repeated lines (DMR, TETRA, NXDN signalling; the
/// same in `--dmr-test`): a line identical to one shown less than
/// [`REPEAT_S`] ago is hidden and counted. The count is told, as
/// "<line> (×6 in 2 s)" (occurrences in the 2 s from the earlier showing,
/// that one included), with the next showing of the same text; if a
/// different line comes first, the count is told by a line of its own just
/// before it. Lines already shown are never rewritten.
#[derive(Debug, Default)]
pub struct RepeatFilter {
    /// Text, time shown, occurrences since (the shown one included).
    recent: Vec<(String, f64, u32)>,
}

impl RepeatFilter {
    /// "embedded LC not decoded (×6 in 2 s)".
    pub fn counted(text: &str, n: u32) -> String {
        if n > 1 {
            format!("{text} (×{n} in 2 s)")
        } else {
            text.to_string()
        }
    }

    /// A line at time `t` (s): appends to `out` what to show now (nothing
    /// if hidden).
    pub fn admit(&mut self, t: f64, line: &str, out: &mut Vec<String>) {
        let mut same_closed = None;
        let mut i = 0;
        while i < self.recent.len() {
            let (text, t0, n) = &self.recent[i];
            if t - *t0 < REPEAT_S {
                i += 1;
                continue;
            }
            if text == line {
                same_closed = Some(*n);
            } else if *n > 1 {
                out.push(Self::counted(text, *n));
            }
            self.recent.remove(i);
        }
        if let Some(e) = self.recent.iter_mut().find(|e| e.0 == line) {
            e.2 += 1;
            return;
        }
        out.push(Self::counted(line, same_closed.unwrap_or(1)));
        self.recent.push((line.to_string(), t, 1));
    }

    /// The counts still untold (end of a test run).
    pub fn finish(&mut self, out: &mut Vec<String>) {
        for (text, _, n) in self.recent.drain(..) {
            if n > 1 {
                out.push(Self::counted(&text, n));
            }
        }
    }
}
/// Channel buffers in circulation (queue length); ~0.5 s of blocks.
const POOL: usize = 16;
/// Decoders on an empty channel (see [`ChanGate`]): the channel counts as
/// occupied when its "edge ratio" falls this far under noise alone...
const GATE_DROP_DB: f32 = 1.0;
/// ...and stays so this long after the last occupied block; the blocks of
/// this long before an onset are decoded too (preambles, the burst's start).
const GATE_HANG_S: f64 = 0.5;
const GATE_PREROLL_S: f64 = 0.15;
/// Channel samples a buffer is created for (grows once if a block needs more).
const BUF_CAP: usize = 8_192;
/// Fade of the analogue audio when a digital carrier is recognised: 20 ms.
const DIG_FADE_STEP: f32 = 1.0 / 960.0;
/// Voice jitter buffer at 48 kHz: playback starts at 150 ms of voice, the
/// excess over 600 ms is skipped (latency kept bounded).
const PREBUFFER: usize = 7_200;
const MAX_FILL: usize = 28_800;
/// Voice ring capacity: 1 s.
const VOICE_CAP: usize = 48_000;
/// Voice fade in / out at start and underrun: 5 ms.
const VOICE_RAMP: f32 = 1.0 / 240.0;
/// Offset moves above this restart the decoders (a new channel); smaller
/// ones (centring) only move the DDC.
const RETUNE_HZ: f64 = 3_000.0;
/// DMR hint (see [`HintGate`]): at a squelch opening the analogue audio
/// waits this long for a DMR sync before it is released.
pub const HINT_WAIT_S: f64 = 0.120;
/// Arriving on a remembered DMR frequency in the middle of a transmission:
/// voice bursts carry a sync once per superframe (6 x 60 ms = 360 ms), so
/// the first sync can come up to 360 ms after the arrival (plus the
/// decoder's lock); the audio waits this long before it is released.
pub const HINT_ARRIVAL_WAIT_S: f64 = 0.450;
/// After a squelch closing the analogue audio stays as it is this long (the
/// squelch's own fade and the resampler's delay) before the gate mutes the
/// channel again; a reopening within it continues the same transmission.
pub const HINT_TAIL_S: f64 = 0.060;
/// On a channel where NXDN was recognised the hint's wait at a squelch
/// opening is this long: the NXDN decoder proves a transmission only after
/// a frame and its look-ahead (measured on the local
/// repeater), later than DMR's first sync.
pub const NX_HINT_WAIT_S: f64 = 0.300;
/// NXDN stays the system shown this long after its last good frame.
const NX_SHOWN_S: f64 = 2.0;
/// After a repeater's idle transmission the header keeps "ripetitore a
/// riposo · ultimo segnale N s fa" this long (two 90 s periods and margin),
/// unless anything else is recognised or the channel changes.
pub const NX_IDLE_KEEP_S: f64 = 200.0;

/// "last signal 39 s ago", "last signal 2 min ago".
pub fn nx_age_text(age_s: f64) -> String {
    let s = age_s.max(0.0).floor() as u64;
    if s < 60 {
        format!("last signal {s} s ago")
    } else {
        format!("last signal {} min ago", s / 60)
    }
}
/// The work-rate channel is decimated by this for the NXDN decoder
/// (72 kHz -> 24 kHz, 10 samples per symbol).
const NX_DECIM: usize = 3;
/// Ramp of the hint gate: 5 ms at 48 kHz.
pub const HINT_RAMP: f32 = 1.0 / 240.0;
/// A rise of the channel level by this much while waiting restarts the
/// wait (once per opening).
pub const HINT_JUMP_DB: f32 = 10.0;

/// Counts of one data decoder of the current channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataCount {
    pub system: DataSystem,
    /// Messages with a valid checksum.
    pub valid: u64,
    /// Bursts that gave nothing valid.
    pub failed: u64,
}

fn plural(n: u64, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// One line of the event list.
#[derive(Clone, Debug, PartialEq)]
pub struct DigitalEvent {
    /// Local time of day, "HH:MM:SS".
    pub clock: String,
    /// Channel time since the decoder started, s.
    pub t: f64,
    pub text: String,
}

/// What the window shows, written by the worker.
#[derive(Clone, Debug, Default)]
pub struct DigitalReport {
    pub setting: DigitalSetting,
    /// The decoder runs (setting on, not WFM, not scanning).
    pub running: bool,
    pub system: Option<System>,
    /// "colour code 9 (BS)" / "rete 222-35 · colour code 5".
    pub identity: String,
    /// Current call ("group 1201 from 23456 · slot 1"), empty if none.
    pub call: String,
    /// "in chiaro" / "cifrato" / "non decodificato" (DMR), or the
    /// signalling state (TETRA).
    pub call_state: String,
    pub events: VecDeque<DigitalEvent>,
    /// Events ever added (the list keeps the last [`EVENTS_KEEP`]).
    pub events_total: u64,
    pub counts: Counts,
    /// DMR voice in clear heard but not played (no vocoder in this build).
    pub voice_not_played: bool,
    /// The data decoders running on this channel, with their counts.
    pub data: Vec<DataCount>,
    /// The data system with a valid message in the last [`DATA_SHOWN_S`]
    /// of channel time (the latest one if more).
    pub data_shown: Option<DataSystem>,
    /// TETRA voice in clear (feature `tetra-voice`).
    #[cfg(feature = "tetra-voice")]
    pub tetra_voice: super::tetra_voice::View,
    /// NXDN is the system on the channel now (`system` is `None`):
    /// `identity` ("RAN 7"), `call` and `call_state` are NXDN's.
    pub nxdn: bool,
    /// NXDN counts of this channel.
    pub nx: NxCounts,
    /// D-STAR is the system on the channel now (`system` is `None`):
    /// `identity` (repeaters), `call` (who to whom) and `call_state` are
    /// D-STAR's.
    pub dstar: bool,
    /// The D-STAR decoder runs on this channel, and the transmissions it
    /// found.
    pub dstar_search: bool,
    pub dstar_count: u64,
    /// YSF is the system on the channel now (`system` is `None`):
    /// `identity` (mode, route), `call` (who to whom) and `call_state` are
    /// YSF's.
    pub ysf: bool,
    /// The YSF decoder runs on this channel, and the transmissions it found.
    pub ysf_search: bool,
    pub ysf_count: u64,
    /// dPMR is the system on the channel now (`system` is `None`):
    /// `identity` (mode or header type, channel), `call` (who to whom) and
    /// `call_state` are dPMR's.
    pub dpmr: bool,
    /// The dPMR decoder runs on this channel, and the transmissions it
    /// found.
    pub dpmr_search: bool,
    pub dpmr_count: u64,
    /// P25 is the system on the channel now (`system` is `None`):
    /// `identity` (NAC, or the control channel's system), `call` (who to
    /// whom) and `call_state` are P25's.
    pub p25: bool,
    /// P25 is searched on this channel; the transmissions and the control
    /// messages found.
    pub p25_search: bool,
    pub p25_count: (u64, u64),
    /// The small device last decoded on the tuned frequency (433 / 868 MHz
    /// bands): "termometro Oregon · canale 2 · 21,4 °C"; empty if none
    /// since the channel was tuned.
    pub sensor: String,
    /// Sensor event lines updated in place (tests print each update).
    pub sensor_updates: u64,
    /// The radiosonde of the tuned frequency (400-406 MHz, see
    /// [`super::sonde`]); None before its first frame, after a retune or
    /// "Svuota".
    pub sonde: Option<super::sonde::SondeHead>,
    /// Radiosonde frames published on this channel, frames dropped as off
    /// the tuned frequency, event line updates (test output).
    pub sonde_frames_total: u64,
    pub sonde_off_frequency: u64,
    pub sonde_updates: u64,
    /// Selective tones of the tuned FM channel (see [`super::tones`]).
    pub tones: super::tones::ToneView,
    /// FT8, telegraphy, teleprinter of the tuned frequency (see [`super::hfdigi`]).
    pub hf: super::hfdigi::HfView,
    /// SSTV pictures of the tuned frequency (see [`super::sstv`]).
    pub sstv: super::sstv::SstvView,
    /// Weather faxes of the tuned frequency (see [`super::fax`]).
    pub fax: super::fax::FaxView,
    /// HFDL on the channels near the tuned one (see [`super::hfdl`]).
    pub hfdl: super::hfdl::HfdlView,
    /// LoRa on the channels near the tuned one (see [`super::lora`]).
    pub lora: super::lora::LoraView,
    /// The radio beacon on the tuned frequency (see [`super::vor`]).
    pub vor: super::vor::VorView,
    pub seq: u64,
}

/// NXDN counts of the current channel (automatic mode).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NxCounts {
    /// Idle transmissions of a repeater (IDLE then TX_REL, no call).
    pub idle: u64,
    /// Channel time of the last idle transmission's end, s.
    pub idle_last_t: f64,
    pub calls: u64,
    /// Voice frames heard, passed to the vocoder, and withheld (declared
    /// encrypted; no valid VCALL yet).
    pub voice_frames: u64,
    pub voice_delivered: u64,
    pub withheld_encrypted: u64,
    pub withheld_undeclared: u64,
}

impl DigitalReport {
    pub fn data_count(&self, s: DataSystem) -> Option<&DataCount> {
        self.data.iter().find(|c| c.system == s)
    }

    /// "5 valid messages, 2 not decoded" for a data system.
    pub fn data_identity(&self, s: DataSystem) -> String {
        let c = self.data_count(s).copied().unwrap_or(DataCount { system: s, valid: 0, failed: 0 });
        format!("{}, {}", plural(c.valid, "valid message", "valid messages"), plural(c.failed, "not decoded", "not decoded"))
    }

    /// One short line for the status bar.
    pub fn status_line(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        match self.system {
            Some(System::Dmr) => parts.push("DMR".into()),
            Some(System::Tetra) => parts.push("TETRA".into()),
            None if self.nxdn => parts.push("NXDN".into()),
            None if self.dpmr => {
                // "dPMR · from 7654321 to 1234567 · voice · channel 1 group B".
                let p: Vec<&str> = ["dPMR", self.call.as_str(), self.identity.as_str(), self.call_state.as_str()].into_iter().filter(|s| !s.is_empty()).collect();
                return p.join(" · ");
            }
            None if self.p25 => return super::p25::status_line(&self.identity, &self.call, &self.call_state),
            None if self.ysf => {
                // "YSF · from QX1ABC to ALL · mode DN · direct".
                let p: Vec<&str> = ["YSF", self.call.as_str(), self.identity.as_str(), self.call_state.as_str()].into_iter().filter(|s| !s.is_empty()).collect();
                return p.join(" · ");
            }
            None if self.dstar => {
                // "D-STAR · da QX1ABC a CQCQCQ · ripetitore A, verso B · voce ...".
                let p: Vec<&str> = ["D-STAR", self.call.as_str(), self.identity.as_str(), self.call_state.as_str()].into_iter().filter(|s| !s.is_empty()).collect();
                return p.join(" · ");
            }
            None => {
                if let Some(k) = self.hf.shown {
                    return format!("{} · {}", k.name(), self.hf.head_parts().join(" · "));
                }
                if self.hfdl.running && self.hfdl.bursts > 0 {
                    return format!("HFDL · {}", plural(self.hfdl.bursts, "transmission", "transmissions"));
                }
                if self.vor.running {
                    return format!("VOR · {}", super::vor::state_text(&self.vor));
                }
                if let Some(h) = &self.sonde {
                    let ptu = h.ptu_text();
                    return if ptu.is_empty() { format!("Radiosonde · {}", h.main_text()) } else { format!("Radiosonde · {} · {ptu}", h.main_text()) };
                }
                return match self.data_shown {
                    Some(s) => format!("{} · {}", s.name(), plural(self.data_count(s).map_or(0, |c| c.valid), "message", "messages")),
                    None if !self.sensor.is_empty() => format!("Sensor · {}", self.sensor),
                    None if self.lora.packets > 0 => format!("LoRa · {}", plural(self.lora.packets, "packet", "packets")),
                    None if self.tones.shown(super::items::unix_now()) => {
                        let mut p = self.tones.tone_parts();
                        p.extend(self.tones.note_parts(super::items::unix_now(), false));
                        format!("FM voice · {}", p.join(" · "))
                    }
                    None => String::new(),
                };
            }
        }
        if !self.identity.is_empty() {
            parts.push(self.identity.replace("colour code", "CC").replace(" (BS)", "").replace(" (MS)", "").replace(" (direct)", ""));
        }
        if !self.call.is_empty() {
            parts.push(self.call.clone());
            if !self.call_state.is_empty() {
                parts.push(self.call_state.clone());
            }
        }
        #[cfg(feature = "tetra-voice")]
        if self.system == Some(System::Tetra) {
            if let Some(v) = self.tetra_voice.status() {
                parts.push(v);
            }
        }
        parts.join(" · ")
    }
}

/// What was recognised on a frequency (see [`FreqMemory`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recognised {
    Dmr,
    Tetra,
    Nxdn,
}

/// Slots of the [`FreqMemory`] (the oldest is overwritten when full).
const MEMORY_SLOTS: usize = 128;

/// The frequencies on which DMR or TETRA was recognised while the program
/// is open: tuning back there (Sorveglianza, a favourite, a scan row, the
/// arrow keys, a typed frequency) applies the hint from the first sample.
/// Lock-free and allocation-free (read and written on the DSP thread).
pub struct FreqMemory {
    /// `(Hz rounded) << 3 | nxdn_seen << 2 | kind` (kind: 1 DMR, 2 TETRA,
    /// 3 NXDN; `nxdn_seen`: NXDN was recognised there at some time, even if
    /// DMR was the latest); 0 = empty.
    slots: [AtomicU64; MEMORY_SLOTS],
    next: AtomicUsize,
}

impl FreqMemory {
    pub fn new() -> FreqMemory {
        FreqMemory { slots: std::array::from_fn(|_| AtomicU64::new(0)), next: AtomicUsize::new(0) }
    }

    fn decode(v: u64) -> Option<(f64, Recognised, bool)> {
        let kind = match v & 3 {
            1 => Recognised::Dmr,
            2 => Recognised::Tetra,
            3 => Recognised::Nxdn,
            _ => return None,
        };
        Some(((v >> 3) as f64, kind, v & 4 != 0))
    }

    /// The nearest entry within [`RETUNE_HZ`] of `hz`: the latest kind and
    /// whether NXDN was ever recognised there.
    fn entry(&self, hz: f64) -> Option<(Recognised, bool)> {
        let mut best: Option<(f64, Recognised, bool)> = None;
        for s in &self.slots {
            if let Some((f, k, nx)) = Self::decode(s.load(Ordering::Relaxed)) {
                let d = (f - hz).abs();
                if d <= RETUNE_HZ && best.is_none_or(|(b, _, _)| d < b) {
                    best = Some((d, k, nx));
                }
            }
        }
        best.map(|b| (b.1, b.2))
    }

    /// What was recognised within [`RETUNE_HZ`] of `hz` (the nearest; the
    /// latest kind there).
    pub fn find(&self, hz: f64) -> Option<Recognised> {
        self.entry(hz).map(|e| e.0)
    }

    /// NXDN was recognised near `hz` at some time in this run.
    pub fn nxdn_seen(&self, hz: f64) -> bool {
        self.entry(hz).is_some_and(|e| e.1)
    }

    /// "DMR", "NXDN (NXDN already seen)", "nothing" (test output).
    pub fn describe(&self, hz: f64) -> String {
        match self.entry(hz) {
            None => "nothing".to_string(),
            Some((k, nx)) => {
                let k = match k {
                    Recognised::Dmr => "DMR",
                    Recognised::Tetra => "TETRA",
                    Recognised::Nxdn => "NXDN",
                };
                format!("last {k}{}", if nx { ", NXDN already seen" } else { "" })
            }
        }
    }

    /// Remembers `kind` at `hz`, replacing an entry within [`RETUNE_HZ`].
    pub fn remember(&self, hz: f64, kind: Recognised) {
        if !(hz.is_finite() && hz > 0.0) {
            return;
        }
        let v = ((hz.round() as u64) << 3)
            | match kind {
                Recognised::Dmr => 1,
                Recognised::Tetra => 2,
                Recognised::Nxdn => 3 | 4,
            };
        let same = self.slots.iter().find(|s| Self::decode(s.load(Ordering::Relaxed)).is_some_and(|(f, _, _)| (f - hz).abs() <= RETUNE_HZ));
        match same {
            Some(s) => {
                let nx = s.load(Ordering::Relaxed) & 4;
                s.store(v | nx, Ordering::Relaxed);
            }
            None => {
                let k = self.next.fetch_add(1, Ordering::Relaxed) % MEMORY_SLOTS;
                self.slots[k].store(v, Ordering::Relaxed);
            }
        }
    }
}

impl Default for FreqMemory {
    fn default() -> Self {
        Self::new()
    }
}

/// The memory of the whole program run (every engine started by the window).
pub fn session_memory() -> Arc<FreqMemory> {
    static M: std::sync::OnceLock<Arc<FreqMemory>> = std::sync::OnceLock::new();
    M.get_or_init(|| Arc::new(FreqMemory::new())).clone()
}

/// Shared by the DSP thread, the worker and the window.
pub struct DigitalShared {
    pub report: Mutex<DigitalReport>,
    /// Channel blocks dropped because the worker was behind.
    pub dropped: AtomicU64,
    /// Worker time spent decoding, ns.
    pub busy_ns: AtomicU64,
    /// Channel time not decoded because the channel was empty, us.
    pub gated_us: AtomicU64,
    /// Every block decoded, the channel gate ignored (tests; from
    /// [`NO_CHAN_GATE`] when created).
    pub no_chan_gate: AtomicBool,
    /// Configuration generation (bumped by the DSP thread on every reset).
    gen: AtomicU64,
    /// Input sample of the last valid sync, and its generation.
    last_valid: AtomicU64,
    last_valid_gen: AtomicU64,
    /// Set by the DSP thread: the analogue audio is muted for a digital
    /// carrier now.
    pub recognised: AtomicBool,
    /// Decoded voice is being played now.
    pub voice_playing: AtomicBool,
    /// Generation in which the decoder proved DMR (u64::MAX: none).
    dmr_gen: AtomicU64,
    /// Generation in which the NXDN decoder acquired a transmission.
    nx_gen: AtomicU64,
    /// The DMR hint holds the analogue audio muted now (waiting for a DMR
    /// sync, or a DMR transmission in progress): the window says so.
    pub hint_muted: AtomicBool,
    /// Audio samples the DMR hint's gate has handled (every other sample
    /// left it untouched).
    pub hint_touched: AtomicU64,
    /// Audio samples the digital stage has handled (muted, faded or
    /// replaced); every other sample left the DSP chain untouched.
    pub touched: AtomicU64,
    /// TETRA voice and the pause of the analogue audio on a TETRA carrier
    /// (feature `tetra-voice`).
    #[cfg(feature = "tetra-voice")]
    pub tetra: super::tetra_voice::TetraShared,
    /// Decoded messages and positions for the window's "Digitale" panel.
    pub items: super::items::ItemQueue,
    /// Where DMR / TETRA was recognised (see [`FreqMemory`]).
    pub memory: Arc<FreqMemory>,
    /// The radiosonde frames of the tuned frequency (track and export).
    pub sonde: Mutex<super::sonde::SondeLog>,
    /// FT8 messages and telegraphy / teleprinter lines of the tuned
    /// frequency, their decoders' costs, and the receiver's position (set
    /// by the window; FT8 distances; never logged).
    pub hf: Mutex<super::hfdigi::HfLog>,
    pub hf_stats: super::hfdigi::HfStats,
    /// SSTV pictures of the tuned frequency, their decoder's costs, and
    /// (test runs, `--sstv-out`) where finished pictures are written.
    pub sstv: Mutex<super::sstv::SstvLog>,
    pub sstv_stats: super::sstv::SstvStats,
    /// Weather faxes likewise (their files go to `sstv_out` too).
    pub fax: Mutex<super::fax::FaxLog>,
    pub fax_stats: super::fax::FaxStats,
    /// HFDL messages of the channels near the tuned one.
    pub hfdl: super::hfdl::HfdlShared,
    /// LoRa packets of the channels near the tuned one.
    pub lora: super::lora::LoraShared,
    /// The radio beacons heard: they say where the receiver is, so never
    /// logged nor saved.
    pub vor: super::vor::VorShared,
    pub sstv_out: Mutex<Option<std::path::PathBuf>>,
    pub rx_pos: Mutex<Option<(f64, f64)>>,
    /// Test runs (`--listen-test`): one line per radiosonde frame and per
    /// tone event, as `--sonde-test` and `--tone-test` print them.
    pub test_log: Mutex<Option<Vec<String>>>,
    /// Test runs: the analogue audio muted / released by the digital stage
    /// (stream time of the block, s).
    pub mute_log: Mutex<Option<Vec<(f64, bool)>>>,
}

impl DigitalShared {
    /// With a memory of its own (tests).
    pub fn new() -> DigitalShared {
        Self::with_memory(Arc::new(FreqMemory::new()))
    }

    pub fn with_memory(memory: Arc<FreqMemory>) -> DigitalShared {
        DigitalShared {
            report: Mutex::new(DigitalReport::default()),
            dropped: AtomicU64::new(0),
            touched: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            gated_us: AtomicU64::new(0),
            no_chan_gate: AtomicBool::new(NO_CHAN_GATE.load(Ordering::Relaxed)),
            gen: AtomicU64::new(0),
            last_valid: AtomicU64::new(u64::MAX),
            last_valid_gen: AtomicU64::new(u64::MAX),
            recognised: AtomicBool::new(false),
            voice_playing: AtomicBool::new(false),
            dmr_gen: AtomicU64::new(u64::MAX),
            nx_gen: AtomicU64::new(u64::MAX),
            hint_muted: AtomicBool::new(false),
            hint_touched: AtomicU64::new(0),
            #[cfg(feature = "tetra-voice")]
            tetra: super::tetra_voice::TetraShared::new(),
            items: Default::default(),
            memory,
            sonde: Default::default(),
            hf: Default::default(),
            hf_stats: Default::default(),
            sstv: Default::default(),
            sstv_stats: Default::default(),
            fax: Default::default(),
            fax_stats: Default::default(),
            hfdl: Default::default(),
            lora: Default::default(),
            vor: Default::default(),
            sstv_out: Mutex::new(None),
            rx_pos: Mutex::new(None),
            test_log: Mutex::new(None),
            mute_log: Mutex::new(None),
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, DigitalReport> {
        self.report.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn report(&self) -> DigitalReport {
        self.lock().clone()
    }

    /// The analogue audio stays muted for a digital signal up to input
    /// sample `s` (plus [`RECOGNISED_S`]); a later mark already set wins.
    pub(super) fn mark_valid_until(&self, s: u64, gen: u64) {
        let cur = self.last_valid.load(Ordering::Relaxed);
        if self.last_valid_gen.load(Ordering::Relaxed) == gen && cur != u64::MAX && cur >= s {
            return;
        }
        self.last_valid.store(s, Ordering::Relaxed);
        self.last_valid_gen.store(gen, Ordering::Relaxed);
    }

    /// "Svuota" of the radiosonde view: its frames and values go (the
    /// next frame starts them again).
    pub fn clear_sonde(&self) {
        self.sonde.lock().unwrap_or_else(|p| p.into_inner()).clear();
        let mut r = self.lock();
        r.sonde = None;
        r.seq += 1;
    }

    /// "Svuota" of the FT8 / telegraphy / teleprinter view: messages,
    /// lines and counts go (the decoders go on).
    /// "Clear" of the SSTV panel: the finished pictures go (the one in
    /// progress goes on).
    pub fn clear_sstv(&self) {
        let mut l = self.sstv.lock().unwrap_or_else(|p| p.into_inner());
        l.done.clear();
        l.cleared += 1;
        l.seq += 1;
        drop(l);
        let mut l = self.fax.lock().unwrap_or_else(|p| p.into_inner());
        l.done.clear();
        l.cleared += 1;
        l.seq += 1;
    }

    pub fn clear_hf(&self) {
        {
            let mut l = self.hf.lock().unwrap_or_else(|p| p.into_inner());
            l.clear();
            l.cleared += 1;
        }
        let mut r = self.lock();
        r.hf.reset_counts();
        r.seq += 1;
    }

    /// Empties the event list ("Svuota").
    pub fn clear_events(&self) {
        let mut r = self.lock();
        r.events.clear();
        r.seq += 1;
    }
}

impl Default for DigitalShared {
    fn default() -> Self {
        Self::new()
    }
}

struct Block {
    gen: u64,
    setting: DigitalSetting,
    /// Tuned frequency (centre + offset), Hz.
    tuned_hz: f64,
    chan_rate: f64,
    input_rate: f64,
    /// Input sample index of the block's first sample, and its length.
    first: u64,
    n: u64,
    buf: Vec<Complex32>,
    /// Shared front end: `buf` is the slice around the tuned frequency
    /// (rate `chan_rate`) and this is where the receiver's DC spike sits in
    /// it (Hz); the worker decimates it to the decoders' channel.
    slice_dc_hz: Option<f64>,
    /// Where the receiver's DC spike sits relative to the tuned frequency
    /// in the channel, Hz (the SSTV gate takes it off).
    dc_hz: f64,
    /// The small devices are decoded from the slice (in the bands; not when
    /// the shared front end is only forced by a test run).
    ism: bool,
    /// The radiosonde receiver runs on the channel (see [`super::sonde::active`]).
    sonde: bool,
    /// The tone detectors may run (see [`super::tones::active`]), and the
    /// squelch was open during the block.
    tones: bool,
    sq_open: bool,
    /// FT8, telegraphy, teleprinter (see [`super::hfdigi::active`]) and
    /// what they need: mode, bandwidth, sample clock of the first sample.
    hf: super::hfdigi::Active,
    /// SSTV runs on the channel (see [`super::sstv::active`]).
    sstv: bool,
    /// The weather fax runs on the channel (see [`super::fax::active`]).
    fax: bool,
    /// HFDL: the slice with its channels (see [`super::hfdl::active`]).
    hfdl: Option<super::hfdl::Slice>,
    /// LoRa, likewise (see [`super::lora::active`]).
    lora: Option<super::lora::Slice>,
    /// The channel is a radio beacon's (see [`super::vor::active`]).
    vor: bool,
    /// DSC has the frequency (see [`super::dsc::active`]).
    dsc: bool,
    mode: etere_dsp::Mode,
    bw: f64,
    unix: f64,
    /// FT8: the slice (see [`DigitalLink::ft8_ddc`]) and its rate.
    ft8: Vec<Complex32>,
    ft8_rate: f64,
}

/// Test runs (`--listen-test --shared-front`): the shared front end of the
/// small devices on every frequency, to prove the other decoders through it.
pub static FORCE_SHARED_FRONT: AtomicBool = AtomicBool::new(false);

/// The small devices are looked for on the tuned frequency: automatic mode,
/// inside 433.05-434.79 or 868-870 MHz.
pub fn ism_tuned_active(setting: DigitalSetting, tuned_hz: f64) -> bool {
    setting == DigitalSetting::Auto && ism_tuned::in_band(tuned_hz)
}

/// The meters of Wireless M-Bus mode N are read on the tuned frequency:
/// automatic mode, VFO inside 169.400-169.475 MHz.
pub fn meters_tuned_active(setting: DigitalSetting, tuned_hz: f64) -> bool {
    setting == DigitalSetting::Auto && nmode::in_band(tuned_hz)
}

/// The DSP thread's side.
pub struct DigitalLink {
    shared: Arc<DigitalShared>,
    setting: DigitalSetting,
    tx: Option<SyncSender<Block>>,
    back: Receiver<Vec<Complex32>>,
    spare: Vec<Vec<Complex32>>,
    ddc: Option<Ddc>,
    /// The DDC makes the small devices' slice (see [`ism_tuned_active`],
    /// or forced by [`FORCE_SHARED_FRONT`]), and they are decoded from it.
    slice: bool,
    ism: bool,
    /// The mode is NFM and the squelch was open in the block being fed (set
    /// by the DSP thread before [`DigitalLink::feed`]).
    nfm: bool,
    sq_open: bool,
    /// Mode, bandwidth (Hz) and sample clock (unix s) of the next block
    /// (set by the DSP thread before [`DigitalLink::feed`]).
    mode: etere_dsp::Mode,
    bw: f64,
    unix: f64,
    /// FT8 slice straight from the raw IQ, as `--ft8-test` takes it (5000
    /// Hz centred 1500 Hz above the dial: the decoder gives the same
    /// messages as there), with what it was built for (input rate, centre,
    /// offset in Hz).
    ft8_ddc: Option<(Ddc, (u32, u64, i64))>,
    /// HFDL's slice, likewise from the raw IQ.
    hfdl: super::hfdl::Slicer,
    /// LoRa's slice, likewise.
    lora: super::lora::Slicer,
    input_rate: u32,
    centre: u64,
    offset: f64,
    /// The satellite follower's shift in the channel, Hz.
    follow: f64,
    gen: u64,
    voice: rtrb::Consumer<f32>,
    playing: bool,
    voice_gain: f32,
    last_voice: f32,
    dig_fade: f32,
    scratch: Vec<f32>,
    /// DMR hint: the tuned frequency (centre + offset, Hz) it was given
    /// for; cleared by a retune away from it or by the setting "Spento".
    hint_hz: Option<f64>,
    gate: HintGate,
    /// Generation already written to the [`FreqMemory`] (DMR, NXDN, TETRA).
    remembered_dmr: u64,
    remembered_nx: u64,
    /// NXDN was recognised on the channel tuned now (this generation, or
    /// remembered): the hint waits [`NX_HINT_WAIT_S`].
    nx_channel: bool,
    #[cfg(feature = "tetra-voice")]
    remembered_tetra: u64,
    /// TETRA hint (feature `tetra-voice`): the tuned frequency it was given
    /// for, and the input sample from which it counts.
    #[cfg(feature = "tetra-voice")]
    tetra_hint_hz: Option<f64>,
    #[cfg(feature = "tetra-voice")]
    tetra_hint_from: Option<u64>,
}

/// The squelch during one audio block, for the hint gate.
#[derive(Clone, Copy, Debug)]
pub struct SquelchBlock<'a> {
    /// The squelch is on (manual or automatic).
    pub on: bool,
    /// Open at the start of the block.
    pub open_at_start: bool,
    /// Transitions in the block: input sample, open.
    pub events: &'a [(u64, bool)],
    /// Channel level at the end of the block, dBFS.
    pub level_db: f32,
}

impl DigitalLink {
    /// Spawns the worker (it waits on its queue: no work while off).
    pub fn new(shared: Arc<DigitalShared>) -> DigitalLink {
        let (tx, rx) = sync_channel::<Block>(POOL);
        let (back_tx, back) = sync_channel::<Vec<Complex32>>(POOL + 2);
        let (prod, voice) = rtrb::RingBuffer::new(VOICE_CAP);
        let sh = shared.clone();
        let spawned = std::thread::Builder::new().name("etere-digital".into()).spawn(move || worker(rx, back_tx, prod, sh));
        let tx = spawned.is_ok().then_some(tx);
        DigitalLink {
            shared,
            setting: DigitalSetting::Off,
            tx,
            back,
            spare: (0..POOL).map(|_| Vec::with_capacity(BUF_CAP)).collect(),
            ddc: None,
            slice: false,
            ism: false,
            nfm: false,
            sq_open: false,
            mode: etere_dsp::Mode::Nfm,
            bw: 0.0,
            unix: 0.0,
            ft8_ddc: None,
            hfdl: Default::default(),
            lora: Default::default(),
            input_rate: 0,
            centre: 0,
            offset: 0.0,
            follow: 0.0,
            gen: 0,
            voice,
            playing: false,
            voice_gain: 0.0,
            last_voice: 0.0,
            dig_fade: 0.0,
            scratch: Vec::with_capacity(1 << 16),
            hint_hz: None,
            gate: HintGate::new(),
            remembered_dmr: u64::MAX,
            remembered_nx: u64::MAX,
            nx_channel: false,
            #[cfg(feature = "tetra-voice")]
            remembered_tetra: u64::MAX,
            #[cfg(feature = "tetra-voice")]
            tetra_hint_hz: None,
            #[cfg(feature = "tetra-voice")]
            tetra_hint_from: None,
        }
    }

    /// The listening state of the next block: NFM, and the squelch open
    /// (or off) during it. The tone detectors run only then.
    pub fn set_listen(&mut self, nfm: bool, sq_open: bool) {
        self.nfm = nfm;
        self.sq_open = sq_open;
    }

    /// Mode, bandwidth (Hz) and the sample clock of the next block's first
    /// sample (unix s: the PC clock live, the recording's own time from a
    /// file); FT8, telegraphy and teleprinter use them.
    pub fn set_band(&mut self, mode: etere_dsp::Mode, bw: f64, unix: f64) {
        self.mode = mode;
        self.bw = bw;
        self.unix = unix;
    }

    pub fn set_setting(&mut self, s: DigitalSetting) {
        if s == DigitalSetting::Off {
            self.hint_hz = None;
            #[cfg(feature = "tetra-voice")]
            {
                self.tetra_hint_hz = None;
                self.tetra_hint_from = None;
            }
        }
        if s != self.setting {
            self.setting = s;
            self.ddc = None;
            self.lock_setting();
        }
    }

    /// DMR hint for the channel tuned now (`tuned_hz` = centre + offset):
    /// the user tuned it from a DMR row of the scan (or `--dmr-hint`).
    pub fn set_dmr_hint(&mut self, tuned_hz: f64) {
        self.hint_hz = Some(tuned_hz);
    }

    /// TETRA hint for the channel tuned now (`tuned_hz` = centre + offset):
    /// the user tuned it from a TETRA row of the scan. The analogue audio
    /// is paused from the next block for [`super::tetra_voice::PAUSE_HOLD_S`],
    /// and as long as TETRA is recognised there.
    #[cfg(feature = "tetra-voice")]
    pub fn set_tetra_hint(&mut self, tuned_hz: f64) {
        self.tetra_hint_hz = Some(tuned_hz);
        self.tetra_hint_from = None;
    }

    /// The analogue audio of the block starting at input sample `first` is
    /// paused for a TETRA carrier: within [`super::tetra_voice::PAUSE_HOLD_S`]
    /// of the last valid TETRA sync of this channel or of the TETRA hint
    /// (only where the TETRA decoder runs: Automatico or TETRA).
    #[cfg(feature = "tetra-voice")]
    fn tetra_hold(&self, first: u64) -> bool {
        if self.ddc.is_none() || !matches!(self.setting, DigitalSetting::Auto | DigitalSetting::Tetra) {
            return false;
        }
        let t = &self.shared.tetra;
        let valid = (t.valid_gen.load(Ordering::Relaxed) == self.gen).then(|| t.valid.load(Ordering::Relaxed)).filter(|&v| v != u64::MAX);
        let hint = self.tetra_hint_from.filter(|_| self.tetra_hint_hz.is_some());
        let Some(anchor) = [valid, hint].into_iter().flatten().max() else { return false };
        first < anchor.saturating_add((super::tetra_voice::PAUSE_HOLD_S * self.input_rate as f64) as u64)
    }

    /// The DMR hint holds for the channel being decoded: given for it,
    /// DMR proven on it, or the setting forced to DMR. Only where the DMR
    /// decoder runs (Automatico or DMR, not WFM, no scan).
    fn hint_active(&self) -> bool {
        self.ddc.is_some() && (self.setting == DigitalSetting::Dmr || (self.setting == DigitalSetting::Auto && self.hint_hz.is_some()))
    }

    /// DMR or NXDN was proven on the channel in this generation.
    fn hinted_proven(&self) -> bool {
        let sh = &self.shared;
        sh.dmr_gen.load(Ordering::Relaxed) == self.gen || sh.nx_gen.load(Ordering::Relaxed) == self.gen
    }

    /// The input sample of the last valid DMR sync (or good NXDN frame) of
    /// this generation.
    fn dmr_sync(&self) -> Option<u64> {
        let sh = &self.shared;
        if !self.hinted_proven() || sh.last_valid_gen.load(Ordering::Relaxed) != self.gen {
            return None;
        }
        Some(sh.last_valid.load(Ordering::Relaxed)).filter(|&v| v != u64::MAX)
    }

    /// Applies the DMR hint to the block's analogue audio (before the
    /// decoded voice is added, see [`HintGate`]). `first`, `n`: the block's
    /// first input sample and its length. Without the hint the audio is
    /// left untouched.
    pub fn apply_hint(&mut self, audio: &mut [f32], first: u64, n: u64, sq: SquelchBlock<'_>) {
        let active = sq.on && self.hint_active();
        if !active && self.gate.is_idle() {
            return;
        }
        self.shared.hint_touched.fetch_add(audio.len() as u64, Ordering::Relaxed);
        let rate = self.input_rate as f64;
        let hold = (RECOGNISED_S * rate) as u64;
        let sync = self.dmr_sync();
        self.gate.process(audio, first, n, rate, active, sq, sync, hold);
        self.shared.hint_muted.store(self.gate.muting(), Ordering::Relaxed);
    }

    fn lock_setting(&self) {
        let mut r = self.shared.lock();
        r.setting = self.setting;
        r.seq += 1;
    }

    /// Stops the decoders (setting off, WFM, scan): the next enabled block
    /// starts them afresh.
    fn disable(&mut self) {
        if self.ddc.is_some() {
            self.ddc = None;
            self.ft8_ddc = None;
            self.hfdl.stop();
            self.lora.stop();
            self.new_gen();
            let mut r = self.shared.lock();
            *r = DigitalReport { setting: self.setting, events: std::mem::take(&mut r.events), events_total: r.events_total, ..DigitalReport::default() };
            r.seq += 1;
            drop(r);
            self.shared.sonde.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.shared.hf.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.shared.hfdl.stop();
            self.shared.lora.stop();
        }
    }

    fn new_gen(&mut self) {
        self.gen += 1;
        self.shared.gen.store(self.gen, Ordering::Relaxed);
        self.shared.last_valid.store(u64::MAX, Ordering::Relaxed);
    }

    /// One raw IQ block of the DSP thread. `enabled`: the mode is not WFM
    /// and no scan runs.
    /// `follow`: the satellite follower's shift (Hz): the channel is at
    /// `offset + follow`, everything else stays on the dial (`offset`).
    #[allow(clippy::too_many_arguments)]
    pub fn feed(&mut self, iq: &[i8], first: u64, rate: u32, centre: u64, offset: f64, follow: f64, enabled: bool) {
        let setting = self.setting;
        if setting == DigitalSetting::Off || !enabled || self.tx.is_none() {
            self.disable();
            return;
        }
        let moved = (offset - self.offset).abs();
        let ism = ism_tuned_active(setting, centre as f64 + offset);
        let slice = ism || FORCE_SHARED_FRONT.load(Ordering::Relaxed);
        let new_channel = self.ddc.is_none() || rate != self.input_rate || centre != self.centre || moved > RETUNE_HZ || slice != self.slice;
        if new_channel {
            // Outside the bands: the channel straight from the raw IQ.
            self.follow = follow;
            let at = offset + follow;
            self.ddc = Some(if slice { Ddc::new(rate as f64, ism_tuned::SLICE_RATE, at) } else { Ddc::new(rate as f64, WORK_RATE, at) });
            self.slice = slice;
            self.ism = ism;
            self.input_rate = rate;
            self.centre = centre;
            self.offset = offset;
            self.new_gen();
            let mut r = self.shared.lock();
            r.running = true;
            r.system = None;
            r.identity.clear();
            r.call.clear();
            r.call_state.clear();
            r.voice_not_played = false;
            r.data.clear();
            r.data_shown = None;
            r.nxdn = false;
            r.nx = NxCounts::default();
            r.dstar = false;
            r.dstar_search = false;
            r.dstar_count = 0;
            r.ysf = false;
            r.ysf_search = false;
            r.ysf_count = 0;
            r.dpmr = false;
            r.dpmr_search = false;
            r.dpmr_count = 0;
            r.p25 = false;
            r.p25_search = false;
            r.p25_count = (0, 0);
            r.sensor.clear();
            r.sonde = None;
            r.tones = Default::default();
            r.hf = Default::default();
            r.seq += 1;
            drop(r);
            self.shared.sonde.lock().unwrap_or_else(|p| p.into_inner()).clear();
            self.shared.hf.lock().unwrap_or_else(|p| p.into_inner()).clear();
        } else if moved > 0.5 || (follow - self.follow).abs() > 0.5 || (follow == 0.0 && self.follow != 0.0) {
            self.offset = offset;
            self.follow = follow;
            if let Some(d) = self.ddc.as_mut() {
                d.set_offset(offset + follow);
            }
        }
        // The DMR hint belongs to the frequency it was given for (small
        // centring moves follow it); DMR proven here gives it too.
        let tuned = centre as f64 + offset;
        if let Some(h) = self.hint_hz {
            self.hint_hz = ((tuned - h).abs() <= RETUNE_HZ).then_some(tuned);
        }
        if self.hint_hz.is_none() && self.hinted_proven() {
            self.hint_hz = Some(tuned);
        }
        // Remembered for this program run: arriving on a frequency where DMR,
        // NXDN or TETRA was recognised applies the hint from the first sample
        // (the DMR hint serves NXDN too: a 4FSK carrier, muted the same way).
        let remembered = if new_channel { self.shared.memory.find(tuned) } else { None };
        // The NXDN wait applies wherever NXDN was ever proven in this run,
        // also when DMR was recognised there since (the same repeater site
        // carries both).
        if new_channel {
            self.nx_channel = self.shared.memory.nxdn_seen(tuned);
        }
        if matches!(remembered, Some(Recognised::Dmr | Recognised::Nxdn)) && self.hint_hz.is_none() {
            self.hint_hz = Some(tuned);
            self.gate.arrive();
        }
        if self.shared.dmr_gen.load(Ordering::Relaxed) == self.gen && self.remembered_dmr != self.gen {
            self.remembered_dmr = self.gen;
            self.shared.memory.remember(tuned, Recognised::Dmr);
        }
        if self.shared.nx_gen.load(Ordering::Relaxed) == self.gen && self.remembered_nx != self.gen {
            self.remembered_nx = self.gen;
            self.nx_channel = true;
            self.shared.memory.remember(tuned, Recognised::Nxdn);
        }
        self.gate.wait_s = if self.nx_channel { NX_HINT_WAIT_S } else { HINT_WAIT_S };
        #[cfg(feature = "tetra-voice")]
        {
            if remembered == Some(Recognised::Tetra) && self.tetra_hint_hz.is_none() && matches!(setting, DigitalSetting::Auto | DigitalSetting::Tetra) {
                self.tetra_hint_hz = Some(tuned);
                self.tetra_hint_from = None;
            }
            if self.shared.tetra.valid_gen.load(Ordering::Relaxed) == self.gen && self.remembered_tetra != self.gen {
                self.remembered_tetra = self.gen;
                self.shared.memory.remember(tuned, Recognised::Tetra);
            }
        }
        // The TETRA hint, likewise; it counts from the first block after it.
        #[cfg(feature = "tetra-voice")]
        if let Some(h) = self.tetra_hint_hz {
            if (tuned - h).abs() <= RETUNE_HZ {
                self.tetra_hint_hz = Some(tuned);
                self.tetra_hint_from.get_or_insert(first);
            } else {
                self.tetra_hint_hz = None;
                self.tetra_hint_from = None;
            }
        }
        while let Ok(b) = self.back.try_recv() {
            self.spare.push(b);
        }
        let Some(mut buf) = self.spare.pop() else {
            self.shared.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        buf.clear();
        let ddc = self.ddc.as_mut().expect("set above");
        ddc.process(iq, &mut buf);
        let hf = super::hfdigi::active(setting, self.mode, tuned);
        let mut ft8 = Vec::new();
        let mut ft8_rate = 0.0;
        if hf.slice() {
            let off = offset + super::hfdigi::FT8_CENTRE_AUDIO;
            let key = (rate, centre, off.round() as i64);
            if self.ft8_ddc.as_ref().is_none_or(|d| d.1 != key) {
                self.ft8_ddc = Some((Ddc::new(rate as f64, super::hfdigi::FT8_RATE, off), key));
            }
            let (d, _) = self.ft8_ddc.as_mut().expect("set above");
            ft8.reserve(iq.len() / 2 / 300 + 64);
            d.process(iq, &mut ft8);
            ft8_rate = d.output_rate();
        } else {
            self.ft8_ddc = None;
        }
        let hfdl = if super::hfdl::active(setting, self.mode, tuned) {
            Some(self.hfdl.feed(iq, rate, centre, tuned, &self.shared.hfdl))
        } else {
            self.hfdl.stop();
            None
        };
        let lora = if super::lora::active(setting, self.mode, tuned) {
            Some(self.lora.feed(iq, rate, centre, tuned, &self.shared.lora))
        } else {
            self.lora.stop();
            None
        };
        let ddc = self.ddc.as_ref().expect("set above");
        let block = Block {
            gen: self.gen,
            setting,
            tuned_hz: centre as f64 + self.offset,
            chan_rate: ddc.output_rate(),
            input_rate: rate as f64,
            first,
            n: (iq.len() / 2) as u64,
            buf,
            slice_dc_hz: self.slice.then_some(-self.offset - self.follow),
            dc_hz: -self.offset - self.follow,
            ism: self.ism,
            sonde: super::sonde::active(setting, tuned),
            tones: super::tones::active(setting, self.nfm, tuned),
            sq_open: self.sq_open,
            hf,
            sstv: super::sstv::active(setting, self.mode, tuned),
            fax: super::fax::active(setting, self.mode, tuned),
            hfdl,
            lora,
            vor: super::vor::active(setting, self.mode, tuned),
            dsc: super::dsc::active(setting, self.mode, tuned),
            mode: self.mode,
            bw: self.bw,
            unix: self.unix,
            ft8,
            ft8_rate,
        };
        if let Some(tx) = &self.tx {
            match tx.try_send(block) {
                Ok(()) => {}
                Err(TrySendError::Full(b)) => {
                    self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                    self.spare.push(b.buf);
                }
                Err(TrySendError::Disconnected(b)) => {
                    self.spare.push(b.buf);
                    self.tx = None;
                }
            }
        }
    }

    /// Whether the analogue audio of the block starting at input sample
    /// `first` is to be muted.
    fn recognised(&self, first: u64) -> bool {
        if self.ddc.is_none() || self.shared.last_valid_gen.load(Ordering::Relaxed) != self.gen {
            return false;
        }
        let v = self.shared.last_valid.load(Ordering::Relaxed);
        v != u64::MAX && first < v.saturating_add((RECOGNISED_S * self.input_rate as f64) as u64)
    }

    /// Applies the audio rule to the block's 48 kHz audio; returns whether
    /// decoded voice was played in it. Leaves `audio` untouched while
    /// nothing digital is recognised (and nothing is fading).
    pub fn apply_audio(&mut self, audio: &mut [f32], first: u64) -> bool {
        let rec = self.recognised(first);
        // On a TETRA carrier the analogue audio (only hiss) stays paused
        // between the syncs, with the squelch open or closed.
        #[cfg(feature = "tetra-voice")]
        let rec = {
            let hold = self.tetra_hold(first);
            self.shared.tetra.paused.store(hold, Ordering::Relaxed);
            rec || hold
        };
        if rec != self.shared.recognised.swap(rec, Ordering::Relaxed) && self.input_rate > 0 {
            if let Some(l) = self.shared.mute_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                l.push((first as f64 / self.input_rate as f64, rec));
            }
        }
        let avail = self.voice.slots();
        if !rec && self.dig_fade == 0.0 && !self.playing {
            return false;
        }
        self.shared.touched.fetch_add(audio.len() as u64, Ordering::Relaxed);
        if avail > MAX_FILL {
            // Too far behind: skip to the target latency.
            let skip = avail - PREBUFFER;
            if let Ok(c) = self.voice.read_chunk(skip) {
                c.commit_all();
            }
        }
        let avail = self.voice.slots();
        // TETRA voice: the worker schedules the stretch itself (a lead of
        // silence), the buffer plays as soon as it holds a little.
        #[cfg(feature = "tetra-voice")]
        let pre = match self.shared.tetra.prebuffer.load(Ordering::Relaxed) {
            0 => PREBUFFER,
            p => p,
        };
        #[cfg(not(feature = "tetra-voice"))]
        let pre = PREBUFFER;
        if !self.playing && avail >= pre {
            self.playing = true;
            self.voice_gain = 0.0;
        }
        let n = audio.len();
        self.scratch.clear();
        self.scratch.resize(n, 0.0);
        let mut played = false;
        if self.playing {
            let (got, _) = self.voice.pop_partial_slice(&mut self.scratch);
            let got = got.len();
            for v in &mut self.scratch[..got] {
                self.voice_gain = (self.voice_gain + VOICE_RAMP).min(1.0);
                *v *= self.voice_gain;
            }
            if got > 0 {
                self.last_voice = self.scratch[got - 1];
                played = true;
            }
            if got < n {
                // Underrun: the last sample fades to silence, then waits for
                // the buffer to fill again.
                let mut g = 1.0f32;
                for v in &mut self.scratch[got..] {
                    g = (g - VOICE_RAMP).max(0.0);
                    *v = self.last_voice * g;
                }
                self.last_voice = 0.0;
                self.playing = false;
            }
        }
        let target = if rec { 1.0 } else { 0.0 };
        for (a, v) in audio.iter_mut().zip(&self.scratch) {
            // Snap within one step: summed f32 steps never land exactly on 0 or 1.
            self.dig_fade = if (target - self.dig_fade).abs() <= DIG_FADE_STEP * 1.5 {
                target
            } else if target > self.dig_fade {
                self.dig_fade + DIG_FADE_STEP
            } else {
                self.dig_fade - DIG_FADE_STEP
            };
            *a = *a * (1.0 - self.dig_fade) + v;
        }
        self.shared.voice_playing.store(played, Ordering::Relaxed);
        played
    }
}

/// State of the [`HintGate`]. Positions are input samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    /// No hint: the audio is not touched (once the gain is back at 1).
    Off,
    /// Squelch closed: muted, ready for the next opening.
    Armed,
    /// Squelch opened at `open_at`: muted until a DMR sync or `until`.
    Waiting { open_at: u64, until: u64 },
    /// A DMR transmission: muted while the squelch stays open, and for
    /// [`RECOGNISED_S`] after the last sync once it has closed (the gaps
    /// between bursts of the same transmission).
    Dmr,
    /// No DMR sync within the wait: the analogue audio plays for the rest
    /// of this transmission.
    Released,
    /// Squelch closed after a released transmission: unchanged until
    /// `until` (its own fade), then armed.
    Tail { until: u64 },
}

/// The analogue audio on a channel with the DMR hint (a row
/// of the scan was chosen): at a squelch opening it stays muted while the
/// decoder looks for a DMR sync, at most [`HINT_WAIT_S`]; with DMR found it
/// stays muted while the transmission lasts (the squelch open, also where
/// no sync is read; data bursts and the gaps between bursts included: a
/// closed squelch within [`RECOGNISED_S`] of the last sync), and
/// the decoded voice alone is heard; without, it is released for the rest
/// of the transmission. The wait starts again, once, when the channel
/// level rises by [`HINT_JUMP_DB`] during it: a stronger signal has
/// arrived (measured on `vhf_172.8_2M.iq` at 37.58 s: the squelch opens on
/// a weak non-DMR signal, the repeater comes up 24 dB stronger 110 ms
/// later and its first valid sync follows 43 ms after that). A gain per
/// sample with a 5 ms ramp; segments are cut at the squelch transitions
/// and at the timers, so the per-sample work is one multiply (none at
/// unit gain).
#[derive(Clone, Copy, Debug)]
pub struct HintGate {
    state: Gate,
    gain: f32,
    sq_open: bool,
    /// Waiting: the channel level of the opening's block (NaN: not read
    /// yet; infinite: the wait was restarted already).
    wait_ref_db: f32,
    /// Arrived on a frequency where DMR was recognised before: the next
    /// block starts muted, as an opening if the squelch is open already.
    arrival: bool,
    /// After an arrival: no wait for a sync ends before this input sample
    /// (the squelch, reset by the retune, usually opens just after it).
    arrival_until: u64,
    /// The wait at an opening, s: [`HINT_WAIT_S`], or [`NX_HINT_WAIT_S`] on
    /// a channel where NXDN was recognised.
    pub wait_s: f64,
}

impl HintGate {
    pub fn new() -> HintGate {
        HintGate { state: Gate::Off, gain: 1.0, sq_open: false, wait_ref_db: f32::NAN, arrival: false, arrival_until: 0, wait_s: HINT_WAIT_S }
    }

    /// The tuning arrived on a frequency where DMR was recognised before
    /// (see [`FreqMemory`]): the next block decides afresh, muted from its
    /// first sample (no ramp: the channel has just changed), and an open
    /// squelch counts as an opening (wait for a sync, then release).
    pub fn arrive(&mut self) {
        self.arrival = true;
    }

    /// Inactive and at unit gain: the audio is not touched.
    pub fn is_idle(&self) -> bool {
        self.state == Gate::Off && self.gain == 1.0
    }

    /// The analogue audio is held muted for DMR now.
    pub fn muting(&self) -> bool {
        matches!(self.state, Gate::Waiting { .. } | Gate::Dmr)
    }

    fn target(&self) -> f32 {
        match self.state {
            Gate::Armed | Gate::Waiting { .. } | Gate::Dmr => 0.0,
            Gate::Off | Gate::Released | Gate::Tail { .. } => 1.0,
        }
    }

    /// One block of audio covering input samples `first .. first + n` at
    /// input rate `rate`. `active`: the hint holds; `sync`: input sample of
    /// the last valid DMR sync; `hold`: how long a sync keeps the
    /// transmission DMR, input samples.
    #[allow(clippy::too_many_arguments)]
    pub fn process(&mut self, audio: &mut [f32], first: u64, n: u64, rate: f64, active: bool, sq: SquelchBlock<'_>, sync: Option<u64>, hold: u64) {
        let recent = |at: u64| sync.is_some_and(|v| at < v.saturating_add(hold));
        let wait = (self.wait_s * rate) as u64;
        if !active {
            self.state = Gate::Off;
            self.arrival = false;
            self.arrival_until = 0;
        } else if self.arrival {
            // Arrived on a channel known as DMR: muted from the first sample.
            self.arrival = false;
            self.arrival_until = first + (HINT_ARRIVAL_WAIT_S * rate) as u64;
            self.sq_open = sq.open_at_start;
            self.gain = 0.0;
            self.wait_ref_db = f32::NAN;
            self.state = if !sq.open_at_start {
                Gate::Armed
            } else if recent(first) {
                Gate::Dmr
            } else {
                Gate::Waiting { open_at: first, until: self.arrival_until }
            };
        } else if self.state == Gate::Off {
            // Given now: a transmission in progress is not cut.
            self.sq_open = sq.open_at_start;
            self.state = if !sq.open_at_start {
                Gate::Armed
            } else if recent(first) {
                Gate::Dmr
            } else {
                Gate::Released
            };
        } else {
            self.sq_open = sq.open_at_start;
        }
        // Waiting: the level at the opening (first block), then a rise of
        // HINT_JUMP_DB restarts the wait from this block, once.
        let level_db = sq.level_db;
        if let Gate::Waiting { open_at, .. } = self.state {
            if self.wait_ref_db.is_nan() {
                self.wait_ref_db = level_db;
            } else if level_db > self.wait_ref_db + HINT_JUMP_DB && self.wait_ref_db.is_finite() {
                self.wait_ref_db = f32::INFINITY;
                self.state = Gate::Waiting { open_at, until: (first + wait).max(self.arrival_until) };
            }
        }
        let tail = (HINT_TAIL_S * rate) as u64;
        let end = first + n;
        let len = audio.len();
        let idx = |p: u64| -> usize {
            if n == 0 {
                return len;
            }
            (((p.clamp(first, end) - first) as f64 * len as f64 / n as f64).round() as usize).min(len)
        };
        let mut pos = first;
        let mut j = 0usize;
        let mut k = 0usize;
        loop {
            // Transitions due at `pos`.
            match self.state {
                Gate::Waiting { open_at, until } => {
                    if recent(open_at) {
                        self.state = Gate::Dmr;
                    } else if pos >= until {
                        self.state = Gate::Released;
                    }
                }
                // The transmission is over once the squelch is closed and no
                // sync came for a while (a gap between bursts reopens it).
                Gate::Dmr if !self.sq_open && !recent(pos) => self.state = Gate::Armed,
                Gate::Tail { until } if pos >= until => self.state = Gate::Armed,
                _ => {}
            }
            let timer = match self.state {
                Gate::Waiting { until, .. } | Gate::Tail { until } => Some(until),
                _ => None,
            };
            let ev = sq.events.get(k).map(|e| e.0.clamp(pos, end));
            let next = [timer.filter(|&t| t > pos), ev].into_iter().flatten().fold(end, u64::min);
            let jn = idx(next).max(j);
            self.run(&mut audio[j..jn]);
            j = jn;
            pos = next;
            if ev == Some(next) {
                let open = sq.events[k].1;
                k += 1;
                self.sq_open = open;
                self.state = match (self.state, open) {
                    (Gate::Armed, true) => {
                        self.wait_ref_db = f32::NAN;
                        Gate::Waiting { open_at: pos, until: (pos + wait).max(self.arrival_until) }
                    }
                    (Gate::Tail { .. }, true) => Gate::Released,
                    (Gate::Released, false) => Gate::Tail { until: pos + tail },
                    // Closed before any decision: muted to the end.
                    (Gate::Waiting { .. }, false) => Gate::Armed,
                    (s, _) => s,
                };
                continue;
            }
            if next >= end {
                break;
            }
        }
        if j < len {
            self.run(&mut audio[j..]);
        }
    }

    /// Applies the gain towards the state's target to `a`.
    fn run(&mut self, a: &mut [f32]) {
        let target = self.target();
        if self.gain == target {
            if target == 0.0 {
                a.fill(0.0);
            }
            return;
        }
        for v in a {
            self.gain = if target > self.gain { (self.gain + HINT_RAMP).min(target) } else { (self.gain - HINT_RAMP).max(target) };
            *v *= self.gain;
        }
    }
}

impl Default for HintGate {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DigitalLink {
    fn drop(&mut self) {
        // The worker ends when its queue closes.
        self.tx.take();
    }
}

// ------------------------------------------------------------------ worker

pub(super) fn clock() -> String {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::SYSTEMTIME;
        use windows_sys::Win32::System::SystemInformation::GetLocalTime;
        let mut t = SYSTEMTIME { wYear: 0, wMonth: 0, wDayOfWeek: 0, wDay: 0, wHour: 0, wMinute: 0, wSecond: 0, wMilliseconds: 0 };
        // SAFETY: GetLocalTime only writes the SYSTEMTIME it is given.
        unsafe { GetLocalTime(&mut t) };
        format!("{:02}:{:02}:{:02}", t.wHour, t.wMinute, t.wSecond)
    }
    #[cfg(not(windows))]
    {
        let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        format!("{:02}:{:02}:{:02}", s / 3600 % 24, s / 60 % 60, s % 60)
    }
}

/// AMBE+2 frames -> 48 kHz voice (feature `vocoder`).
#[cfg(feature = "vocoder")]
pub(super) struct Voice {
    voc: blip25_vocoder::vocoder::Vocoder,
    up: etere_dsp::Resampler,
    pcm: Vec<f32>,
    out: Vec<f32>,
    /// Loudness of the decoded voice (see `voicelevel`).
    level: super::voicelevel::VoiceLevel,
}

#[cfg(feature = "vocoder")]
impl Voice {
    fn new() -> Voice {
        Voice::with_rate(blip25_vocoder::vocoder::Rate::HalfRate3600x2450)
    }

    /// The full-rate codec (P25).
    pub(super) fn full_rate() -> Voice {
        Voice::with_rate(blip25_vocoder::vocoder::Rate::FullRate7200x4400)
    }

    fn with_rate(rate: blip25_vocoder::vocoder::Rate) -> Voice {
        Voice {
            voc: blip25_vocoder::vocoder::Vocoder::new(rate),
            up: etere_dsp::Resampler::new(8_000.0, AUDIO_RATE as f64, 3_800.0),
            pcm: Vec::with_capacity(160),
            out: Vec::with_capacity(1_024),
            level: super::voicelevel::VoiceLevel::new(),
        }
    }

    /// One AMBE frame heard at channel time `time` (s).
    fn frame(&mut self, f: &etere_dsp::dmr::AmbeFrame, time: f64, ring: &mut rtrb::Producer<f32>) {
        use blip25_vocoder::vocoder::FrameStatus;
        self.info(&f.vectors(), FrameStatus::new(f.errors(), false), time, ring);
    }

    /// One frame given by its info vectors and status (YSF).
    fn info(&mut self, vectors: &[u16; 4], status: blip25_vocoder::vocoder::FrameStatus, time: f64, ring: &mut rtrb::Producer<f32>) {
        self.pcm.clear();
        match self.voc.decode_info(vectors, status) {
            Ok(s) => self.pcm.extend(s.iter().map(|&x| x as f32 / 32768.0)),
            Err(_) => self.pcm.resize(160, 0.0),
        }
        self.play(time, ring);
    }

    /// One full-rate frame as received (P25; `None`: lost).
    pub(super) fn full(&mut self, frame: Option<&etere_dsp::p25::decoder::VoiceFrame>, time: f64, ring: &mut rtrb::Producer<f32>) {
        let pcm = crate::p25test::decode(&mut self.voc, frame);
        self.pcm.clear();
        self.pcm.extend(pcm.iter().map(|&x| x as f32 / 32768.0));
        self.play(time, ring);
    }

    /// A new transmission: the codec from its initial state, after `lead`
    /// samples of silence.
    pub(super) fn restart(&mut self, lead: usize, ring: &mut rtrb::Producer<f32>) {
        self.voc.reset();
        self.out.clear();
        self.out.resize(lead, 0.0);
        let _ = ring.push_partial_slice(&self.out);
    }

    /// The 20 ms in `pcm` at 48 kHz into the ring.
    fn play(&mut self, time: f64, ring: &mut rtrb::Producer<f32>) {
        self.out.clear();
        self.up.process(&self.pcm, &mut self.out);
        self.level.process(&self.pcm, &mut self.out, time);
        let _ = ring.push_partial_slice(&self.out);
    }
}

/// One data decoder of the current channel.
struct DataPart {
    system: DataSystem,
    /// None: fed elsewhere (the 300 Bd telemetry in automatic mode runs
    /// with the tone detectors, see [`super::tones`]; FLEX beside POCSAG
    /// inside its decoder; DSC, see [`super::dsc`]), counts in `ext`.
    dec: Option<Box<dyn DataDecoder>>,
    /// Counts (valid, failed) of a decoder fed elsewhere.
    ext: (u64, u64),
    /// Channel time of the last valid message.
    last_valid: Option<f64>,
    /// Counts last published.
    shown: (u64, u64),
}

/// The worker's state for one generation.
struct Run {
    gen: u64,
    setting: DigitalSetting,
    /// HFDL, VOR or DSC has the frequency: none of the decoders here runs.
    alone: bool,
    /// DMR / TETRA (none when off or a data system is forced).
    dec: Option<DigitalDecoder>,
    out: Vec<Output>,
    data: Vec<DataPart>,
    data_ev: Vec<DataEvent>,
    /// Undecoded bursts are listed (a data system is forced).
    list_failed: bool,
    data_shown: Option<DataSystem>,
    /// Channel time fed so far, s.
    t: f64,
    /// The frequency the channel is tuned to (centre + offset), Hz.
    tuned_hz: f64,
    /// Contents decoded in this block, pushed with the log lines.
    items: Vec<(&'static str, super::items::ItemKind)>,
    /// The DMR slot whose voice is played (one call at a time).
    voice_slot: Option<Option<u8>>,
    /// Calls in progress per DMR slot (index 0 = unknown slot, 1, 2).
    dmr_calls: [Option<(String, String)>; 3],
    /// Per DMR slot: the source radio of the latest call and the talker
    /// alias it sent (names the GPS positions of that transmission).
    dmr_src: [Option<u32>; 3],
    dmr_alias: [Option<String>; 3],
    recent: RepeatFilter,
    #[cfg(feature = "vocoder")]
    voice: Option<Voice>,
    /// TETRA voice (feature `tetra-voice`; where the TETRA decoder runs).
    #[cfg(feature = "tetra-voice")]
    tetra: Option<super::tetra_voice::Worker>,
    #[cfg(feature = "tetra-voice")]
    tetra_lines: Vec<(f64, String)>,
    /// Channel time fed to the DMR / TETRA decoder and to the data decoders
    /// (less than `t` by the empty stretches not fed), s.
    dec_fed: f64,
    data_fed: f64,
    /// The DMR / TETRA counts last published (a repeated PDU, whose line is
    /// not shown again, still counts).
    counts_shown: Counts,
    /// NXDN 4800 (automatic mode only).
    nx: Option<NxPart>,
    /// D-STAR (see [`dstar_active`]).
    ds: Option<DsPart>,
    /// YSF (see [`ysf_active`]).
    ys: Option<YsPart>,
    /// P25 (see [`super::p25::active`]).
    p25: Option<super::p25::P25Part>,
}

/// The YSF decoder of the current channel and what it shows.
struct YsPart {
    dec: etere_dsp::ysf::YsfDecoder,
    ev: Vec<etere_dsp::ysf::YsfEvent>,
    /// Channel time fed to the decoder, s.
    fed: f64,
    alive: Option<f64>,
    /// A transmission is followed; its last valid FICH and call sign data;
    /// channel time of the end of the last one.
    active: bool,
    fich: Option<etere_dsp::ysf::Fich>,
    csd: etere_dsp::ysf::Csd,
    ended: Option<f64>,
    count: u64,
    /// Identity event text last shown in the transmission.
    last_id: String,
    /// What was last published: (shown, identity, call, state).
    published: (bool, String, String, String),
}

impl YsPart {
    fn new(chan_rate: f64) -> YsPart {
        YsPart {
            dec: etere_dsp::ysf::YsfDecoder::new(chan_rate),
            ev: Vec::with_capacity(16),
            fed: 0.0,
            alive: None,
            active: false,
            fich: None,
            csd: Default::default(),
            ended: None,
            count: 0,
            last_id: String::new(),
            published: (false, String::new(), String::new(), String::new()),
        }
    }

    /// (shown, identity, call, state) at channel time `now`: identity =
    /// mode and route, call = who to whom.
    fn view(&mut self, now: f64) -> (bool, String, String, String) {
        if !self.active && self.ended.is_some_and(|e| now - e > YS_SHOWN_S) {
            self.ended = None;
            self.fich = None;
            self.csd = Default::default();
        }
        if !self.active && self.ended.is_none() {
            return (false, String::new(), String::new(), String::new());
        }
        let Some(f) = self.fich else { return (false, String::new(), String::new(), String::new()) };
        let call = match self.csd.call_text() {
            c if c.is_empty() => "identity not received yet".to_string(),
            c => c,
        };
        let state = match f.dt {
            // The voice is played: nothing to say (YSF has no encryption).
            etere_dsp::ysf::DT_VD2 if cfg!(feature = "vocoder") => String::new(),
            dt => crate::ysftest::voice_state(dt).to_string(),
        };
        (true, crate::ysftest::mode_parts(&f, &self.csd).join(" · "), call, state)
    }
}

/// The D-STAR decoder of the current channel and what it shows.
struct DsPart {
    dec: etere_dsp::dstar::DstarDecoder,
    ev: Vec<etere_dsp::dstar::DstarEvent>,
    /// Channel time fed to the decoder, s.
    fed: f64,
    alive: Option<f64>,
    /// A transmission is followed; its header (when read); channel time of
    /// the end of the last one.
    active: bool,
    header: Option<etere_dsp::dstar::Header>,
    ended: Option<f64>,
    count: u64,
    /// The header last published: (shown, identity, call).
    published: (bool, String, String),
}

impl DsPart {
    fn new(chan_rate: f64) -> DsPart {
        DsPart { dec: etere_dsp::dstar::DstarDecoder::new(chan_rate), ev: Vec::with_capacity(8), fed: 0.0, alive: None, active: false, header: None, ended: None, count: 0, published: (false, String::new(), String::new()) }
    }

    /// (shown, identity, call) at channel time `now`.
    fn view(&mut self, now: f64) -> (bool, String, String) {
        if !self.active && self.ended.is_some_and(|e| now - e > DS_SHOWN_S) {
            self.ended = None;
            self.header = None;
        }
        if !self.active && self.ended.is_none() {
            return (false, String::new(), String::new());
        }
        match &self.header {
            Some(h) => (true, h.route_text().unwrap_or_default(), h.call_text()),
            None => (true, String::new(), "identity not received yet".to_string()),
        }
    }
}

/// The NXDN and dPMR decoders of the current channel (one front end and
/// one symbol stream for both) and what NXDN shows.
struct NxPart {
    fe: NxFrontEnd,
    /// The matched-filtered frequency both decoders read.
    s: SymbolStream,
    /// NXDN (automatic mode only).
    dec: Option<Nxdn>,
    /// dPMR (see [`dpmr_active`]).
    dp: Option<DpPart>,
    fm: Vec<f32>,
    ev: Vec<NxdnEvent>,
    /// Channel time fed to the decoder, s.
    fed: f64,
    /// What the header shows.
    head: NxHead,
    ran: Option<u8>,
    /// The transmission in progress carried IDLE / a data call header.
    idle_seen: bool,
    data_seen: bool,
    /// The idle line of the event list (its fixed start) and its count.
    idle_line: Option<(String, u64)>,
    counts: NxCounts,
    /// The view changed since it was last published.
    dirty: bool,
    /// The header last published: (shown, call, state), and the counts.
    published: (bool, String, String),
    counts_published: NxCounts,
}

/// The NXDN header of the channel (channel times, s): shown during a
/// transmission and [`NX_SHOWN_S`] after its last good frame; after an
/// idle transmission "ripetitore a riposo · ultimo segnale N s fa" for
/// [`NX_IDLE_KEEP_S`], ended at once when another system is recognised.
#[derive(Clone, Debug, Default)]
struct NxHead {
    shown: bool,
    last_good: f64,
    /// The call ("group 55 from 1201", "repeater idle") and its state
    /// ("in chiaro", "cifrato (dichiarato)", ...).
    call: String,
    state: String,
    /// End of the last idle transmission while its text is kept.
    idle_kept: Option<f64>,
}

impl NxHead {
    fn good_frame(&mut self, now: f64) {
        self.last_good = now;
        self.shown = true;
    }

    fn idle_end(&mut self, now: f64) {
        self.call.clear();
        self.state.clear();
        self.idle_kept = Some(now);
    }

    /// DMR, TETRA or a data system took the channel.
    fn other_system(&mut self) {
        self.idle_kept = None;
    }

    /// (shown, call, state) at `now`, after the expiries.
    fn view(&mut self, now: f64) -> (bool, String, String) {
        if self.shown && now - self.last_good > NX_SHOWN_S {
            self.shown = false;
            self.call.clear();
            self.state.clear();
        }
        if self.idle_kept.is_some_and(|k| now - k > NX_IDLE_KEEP_S) {
            self.idle_kept = None;
        }
        let live_call = self.shown && !(self.call.is_empty() && self.state.is_empty());
        match self.idle_kept {
            Some(k) if !live_call => (true, "repeater idle".to_string(), nx_age_text(now - k)),
            _ if self.shown => (true, self.call.clone(), self.state.clone()),
            _ => (false, String::new(), String::new()),
        }
    }
}

impl NxPart {
    fn new(chan_rate: f64, nxdn: bool, dpmr: bool) -> NxPart {
        let fe = NxFrontEnd::decimating(chan_rate, NX_DECIM);
        let s = SymbolStream::new(fe.rate());
        let dec = nxdn.then(|| Nxdn::new(fe.rate()));
        let dp = dpmr.then(|| DpPart::new(s.sps()));
        NxPart {
            fe,
            s,
            dec,
            dp,
            fm: Vec::with_capacity(BUF_CAP / NX_DECIM + 16),
            ev: Vec::with_capacity(32),
            fed: 0.0,
            head: NxHead::default(),
            ran: None,
            idle_seen: false,
            data_seen: false,
            idle_line: None,
            counts: NxCounts::default(),
            dirty: false,
            published: (false, String::new(), String::new()),
            counts_published: NxCounts::default(),
        }
    }

    /// A frame grid is held by either decoder.
    fn locked(&self) -> bool {
        self.dec.as_ref().is_some_and(|d| d.locked()) || self.dp.as_ref().is_some_and(|d| d.core.locked())
    }
}

/// The dPMR decoder of the current channel and what it shows.
struct DpPart {
    core: etere_dsp::dpmr::DpmrCore,
    ev: Vec<etere_dsp::dpmr::DpmrEvent>,
    alive: Option<f64>,
    /// A transmission is followed; what is known of it; the voice proven
    /// (last frame's verdict); channel time of the end of the last one.
    active: bool,
    info: etere_dsp::dpmr::decoder::TxInfo,
    proven: bool,
    ended: Option<f64>,
    count: u64,
    /// The slow-data text last shown in the transmission.
    last_text: String,
    /// What was last published: (shown, identity, call, state).
    published: (bool, String, String, String),
}

impl DpPart {
    fn new(sps: f64) -> DpPart {
        DpPart {
            core: etere_dsp::dpmr::DpmrCore::new(sps),
            ev: Vec::with_capacity(32),
            alive: None,
            active: false,
            info: Default::default(),
            proven: false,
            ended: None,
            count: 0,
            last_text: String::new(),
            published: (false, String::new(), String::new(), String::new()),
        }
    }

    /// (shown, identity, call, state) at channel time `now`: identity =
    /// mode (or header type) and channel, call = who to whom.
    fn view(&mut self, now: f64) -> (bool, String, String, String) {
        if !self.active && self.ended.is_some_and(|e| now - e > DP_SHOWN_S) {
            self.ended = None;
        }
        if !self.active && self.ended.is_none() {
            return (false, String::new(), String::new(), String::new());
        }
        let i = &self.info;
        (true, crate::dpmrtest::mode_parts(i, false).join(" · "), crate::dpmrtest::who(i), crate::dpmrtest::voice_state(i, self.proven).to_string())
    }
}

/// One channel block kept for the pre-roll.
struct Kept {
    buf: Vec<Complex32>,
    first: u64,
    n: u64,
    /// The DMR / TETRA decoder had it already (a system was active).
    dec_fed: bool,
    /// The NXDN decoder had it already (a transmission was being followed).
    nx_fed: bool,
    /// The D-STAR decoder had it already.
    ds_fed: bool,
    /// The YSF decoder had it already.
    ys_fed: bool,
}

/// Test runs (`--listen-test --no-chan-gate`): the decoders are fed every
/// block, as in version 26.
pub static NO_CHAN_GATE: AtomicBool = AtomicBool::new(false);

/// The narrow statistic's low-pass: passband, start of the stopband,
/// attenuation, and the output rate it decimates to (at least).
const NARROW_PASS_HZ: f64 = 10_000.0;
const NARROW_STOP_HZ: f64 = 16_000.0;
const NARROW_ATTEN_DB: f64 = 60.0;
const NARROW_OUT_HZ: f64 = 24_000.0;
/// Averaging of the narrow statistic (its blocks are short: about 450
/// samples at 2 MS/s).
const NARROW_TAU_S: f64 = 0.05;
/// The narrow statistic counts as occupied this far under noise alone.
const NARROW_DROP_DB: f32 = 0.5;

/// The channel through a decimating low-pass (outputs computed only at the
/// decimated instants): the neighbours 16 kHz and more away are removed.
struct Narrow {
    taps: Vec<f32>,
    dec: usize,
    /// The last `taps - 1` samples, then the current block.
    hist: Vec<Complex32>,
    /// Index in `hist` of the last sample of the next output.
    next: usize,
    last: Complex32,
}

impl Narrow {
    fn new(chan_rate: f64) -> Narrow {
        let n = etere_dsp::fir::kaiser_taps(NARROW_ATTEN_DB, (NARROW_STOP_HZ - NARROW_PASS_HZ) / chan_rate);
        let taps = etere_dsp::fir::lowpass(0.5 * (NARROW_PASS_HZ + NARROW_STOP_HZ) / chan_rate, n, NARROW_ATTEN_DB);
        let dec = ((chan_rate / NARROW_OUT_HZ).floor() as usize).max(1);
        Narrow { hist: Vec::with_capacity(n + 4096), next: n - 1, taps, dec, last: Complex32::new(0.0, 0.0) }
    }

    fn reset(&mut self) {
        self.hist.clear();
        self.next = self.taps.len() - 1;
        self.last = Complex32::new(0.0, 0.0);
    }

    /// One block: the sums of the edge ratio over the filtered samples
    /// (difference power, power, outputs).
    fn sums(&mut self, buf: &[Complex32]) -> (f32, f32, usize) {
        self.hist.extend_from_slice(buf);
        let n = self.taps.len();
        let (mut d, mut p, mut k) = (0.0f32, 0.0f32, 0usize);
        while self.next < self.hist.len() {
            let w = &self.hist[self.next + 1 - n..=self.next];
            let mut acc = Complex32::new(0.0, 0.0);
            for (h, z) in self.taps.iter().zip(w) {
                acc += *z * *h;
            }
            p += acc.norm_sqr();
            d += (acc - self.last).norm_sqr();
            self.last = acc;
            k += 1;
            self.next += self.dec;
        }
        let cut = self.hist.len().saturating_sub(n - 1);
        self.hist.drain(..cut);
        self.next -= cut;
        (d, p, k)
    }
}

/// Whether anything is on the channel, from the channel samples alone: the
/// power of the sample-to-sample difference over the power ("edge ratio").
/// Noise fills the whole band and the ratio is high; a signal at baseband
/// within the channel adds power with little difference, so the ratio
/// drops. Two statistics, occupied when either is under its threshold:
/// - wide: on the whole channel block (about +-30 kHz); a strong neighbour
///   18-36 kHz away raises it (its own ratio is above the noise's) and
///   hides the tuned signal;
/// - narrow: after a low-pass to +-10 kHz (stopband from 16 kHz), averaged
///   over [`NARROW_TAU_S`]: the neighbours are gone.
///
/// The ratios of noise alone are measured once per input rate and front
/// end on synthetic noise through a front end like the DSP thread's (the
/// DDC, or the shared slice and its decimator) and the same low-pass, on a
/// thread of its own (the worker must not be late on the first blocks);
/// until they are known every block is decoded.
struct ChanGate {
    input_rate: f64,
    /// The channel comes through the shared front end (slice, decimator).
    slice: bool,
    /// Noise-alone ratios times their drops (0: not known yet).
    below: f32,
    below_narrow: f32,
    /// The measurement in progress (two f32, wide in the high half; 0 until done).
    cal: Arc<AtomicU64>,
    prev: Complex32,
    narrow: Option<Narrow>,
    /// Averages per narrow sample of the difference power and the power.
    nd: f64,
    np: f64,
    on_left: f64,
    on: bool,
    kept: VecDeque<Kept>,
    kept_s: f64,
    free: Vec<Vec<Complex32>>,
}

impl ChanGate {
    fn new() -> ChanGate {
        ChanGate {
            input_rate: 0.0,
            slice: false,
            below: 0.0,
            below_narrow: 0.0,
            cal: Arc::new(AtomicU64::new(0)),
            prev: Complex32::new(0.0, 0.0),
            narrow: None,
            nd: 0.0,
            np: 0.0,
            on_left: 0.0,
            on: false,
            kept: VecDeque::with_capacity(16),
            kept_s: 0.0,
            free: Vec::new(),
        }
    }

    /// A new channel: nothing kept, nothing averaged.
    fn reset(&mut self) {
        while let Some(k) = self.kept.pop_front() {
            self.free.push(k.buf);
        }
        self.kept_s = 0.0;
        self.on_left = 0.0;
        self.prev = Complex32::new(0.0, 0.0);
        self.nd = 0.0;
        self.np = 0.0;
        if let Some(n) = self.narrow.as_mut() {
            n.reset();
        }
    }

    /// The edge ratio of a block (`prev`: the sample before it).
    fn ratio(buf: &[Complex32], prev: Complex32) -> f32 {
        let (mut p, mut d) = (0.0f32, 0.0f32);
        let mut last = prev;
        for &z in buf {
            p += z.norm_sqr();
            d += (z - last).norm_sqr();
            last = z;
        }
        if p > 0.0 { d / p } else { f32::INFINITY }
    }

    /// The wide and narrow edge ratios of noise alone through the same
    /// front end as the channel's: a DDC from `input_rate` to the work rate,
    /// or (`slice`) the shared front end, a DDC to the slice rate and a
    /// [`Decim`] to the work rate (synthetic complex noise, 8-bit like the
    /// board's). The two give different channel rates at most input rates
    /// (12.5 MS/s: 72.7 against 86.8 kS/s), and the ratios of noise depend
    /// on the rate.
    fn noise_ratio(input_rate: f64, slice: bool) -> (f32, f32) {
        let mut ddc = Ddc::new(input_rate, if slice { ism_tuned::SLICE_RATE } else { WORK_RATE }, 0.0);
        let mut decim = slice.then(|| Decim::new(ddc.output_rate(), WORK_RATE));
        let chan_rate = decim.as_ref().map_or(ddc.output_rate(), Decim::output_rate);
        let mut narrow = Narrow::new(chan_rate);
        let mut mid = Vec::new();
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut gauss = move || {
            let mut u = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (a, b) = (u(), u());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        };
        // About 2^15 channel samples (2^13 narrow ones): about 0.1 dB of
        // spread; on its own thread.
        let chunk = 65_536usize;
        let total = ((32_768.0 * input_rate / chan_rate) as usize).max(3 * chunk);
        let mut iq = vec![0i8; 2 * chunk];
        let mut out = Vec::new();
        let (mut p, mut d, mut prev, mut seen) = (0.0f64, 0.0f64, Complex32::new(0.0, 0.0), 0usize);
        let (mut pn, mut dn) = (0.0f64, 0.0f64);
        let mut done = 0usize;
        while done < total {
            for v in iq.iter_mut() {
                *v = (gauss() * 20.0).round().clamp(-127.0, 127.0) as i8;
            }
            out.clear();
            match decim.as_mut() {
                Some(dm) => {
                    mid.clear();
                    ddc.process(&iq, &mut mid);
                    dm.process(&mid, &mut out);
                }
                None => ddc.process(&iq, &mut out),
            }
            let warm = seen > 1024;
            for &z in &out {
                if seen > 256 {
                    p += z.norm_sqr() as f64;
                    d += (z - prev).norm_sqr() as f64;
                }
                prev = z;
                seen += 1;
            }
            let (a, b, _) = narrow.sums(&out);
            if warm {
                dn += a as f64;
                pn += b as f64;
            }
            done += chunk;
        }
        let w = if p > 0.0 { (d / p) as f32 } else { 2.0 };
        let n = if pn > 0.0 { (dn / pn) as f32 } else { 2.0 };
        (w, n)
    }

    /// One block (`dur` s at `chan_rate`, through the shared front end if
    /// `slice`): whether the decoders run on it.
    fn update(&mut self, buf: &[Complex32], input_rate: f64, chan_rate: f64, slice: bool, dur: f64) -> bool {
        if input_rate != self.input_rate || slice != self.slice {
            self.input_rate = input_rate;
            self.slice = slice;
            self.below = 0.0;
            self.below_narrow = 0.0;
            self.narrow = Some(Narrow::new(chan_rate));
            self.reset();
            // A new slot: a measurement still running for another rate
            // writes into the old one.
            self.cal = Arc::new(AtomicU64::new(0));
            let cal = self.cal.clone();
            let measure = move || {
                let (w, n) = Self::noise_ratio(input_rate, slice);
                let w = w * 10f32.powf(-GATE_DROP_DB / 10.0);
                let n = n * 10f32.powf(-NARROW_DROP_DB / 10.0);
                cal.store(((w.to_bits() as u64) << 32) | n.to_bits() as u64, Ordering::Relaxed);
            };
            if let Err(e) = std::thread::Builder::new().name("digital-threshold".into()).spawn(measure.clone()) {
                // No thread: measured here.
                drop(e);
                measure();
            }
        }
        if self.below == 0.0 {
            let v = self.cal.load(Ordering::Relaxed);
            self.below = f32::from_bits((v >> 32) as u32);
            self.below_narrow = f32::from_bits(v as u32);
        }
        let r = Self::ratio(buf, self.prev);
        if let Some(&z) = buf.last() {
            self.prev = z;
        }
        // The narrow statistic, averaged.
        let rn = match self.narrow.as_mut() {
            Some(nw) => {
                let (d, p, k) = nw.sums(buf);
                if k > 0 {
                    let (d, p) = (d as f64 / k as f64, p as f64 / k as f64);
                    if self.np == 0.0 {
                        (self.nd, self.np) = (d, p);
                    } else {
                        let a = 1.0 - (-dur / NARROW_TAU_S).exp();
                        self.nd += a * (d - self.nd);
                        self.np += a * (p - self.np);
                    }
                }
                if self.np > 0.0 { (self.nd / self.np) as f32 } else { f32::INFINITY }
            }
            None => f32::INFINITY,
        };
        if self.below == 0.0 {
            // Not measured yet: decoded.
            self.on = true;
            return true;
        }
        if r < self.below || rn < self.below_narrow {
            self.on_left = GATE_HANG_S;
        } else {
            self.on_left -= dur;
        }
        self.on = self.on_left > 0.0;
        self.on
    }

    /// Keeps a copy of a block not decoded (or decoded by the DMR / TETRA
    /// decoder only) for the pre-roll, at most [`GATE_PREROLL_S`].
    fn keep(&mut self, buf: &[Complex32], first: u64, n: u64, dur: f64, (dec_fed, nx_fed, ds_fed, ys_fed): (bool, bool, bool, bool)) {
        let mut b = self.free.pop().unwrap_or_default();
        b.clear();
        b.extend_from_slice(buf);
        self.kept.push_back(Kept { buf: b, first, n, dec_fed, nx_fed, ds_fed, ys_fed });
        self.kept_s += dur;
        while self.kept_s > GATE_PREROLL_S + 1e-9 {
            let Some(k) = self.kept.pop_front() else { break };
            self.kept_s -= dur_of(&k.buf, dur, buf.len());
            self.free.push(k.buf);
        }
        if self.kept.is_empty() {
            self.kept_s = 0.0;
        }
    }
}

/// Duration of a kept block, from the current block's length and duration.
fn dur_of(b: &[Complex32], dur: f64, len: usize) -> f64 {
    if len == 0 { 0.0 } else { dur * b.len() as f64 / len as f64 }
}

/// The DMR / TETRA decoder on one block.
/// `(first, n)`: the block's input samples.
fn feed_dec(r: &mut Run, shared: &DigitalShared, buf: &[Complex32], (first, n): (u64, u64), input_rate: f64, chan_rate: f64, gen: u64) {
    let Some(dec) = r.dec.as_mut() else { return };
    let t_start = dec.time();
    let before = dec.last_valid();
    dec.process(buf, &mut r.out);
    r.dec_fed += buf.len() as f64 / chan_rate;
    if let Some(v) = dec.last_valid().filter(|v| Some(*v) != before) {
        // Channel time -> input sample (blocks dropped before this one
        // shift it by their length: the mute lasts a little longer).
        let s = if v >= t_start { first as f64 + (v - t_start) * input_rate } else { first as f64 - (t_start - v) * input_rate };
        let s = s.clamp(0.0, (first + n) as f64) as u64;
        shared.last_valid.store(s, Ordering::Relaxed);
        shared.last_valid_gen.store(gen, Ordering::Relaxed);
        #[cfg(feature = "tetra-voice")]
        if dec.active() == Some(System::Tetra) {
            shared.tetra.valid.store(s, Ordering::Relaxed);
            shared.tetra.valid_gen.store(gen, Ordering::Relaxed);
        }
    }
    if dec.active() == Some(System::Dmr) && shared.dmr_gen.load(Ordering::Relaxed) != gen {
        shared.dmr_gen.store(gen, Ordering::Relaxed);
    }
}

/// The NXDN decoder on one block: a good frame (sync found on the grid,
/// valid LICH) counts as a valid sync for the audio rule and the hint.
fn feed_nx(r: &mut Run, shared: &DigitalShared, buf: &[Complex32], (first, n): (u64, u64), input_rate: f64, chan_rate: f64, gen: u64) {
    let Some(p) = r.nx.as_mut() else { return };
    let t_start = p.fed;
    p.fm.clear();
    p.fe.process(buf, &mut p.fm, None);
    p.s.push(&p.fm);
    let from = p.ev.len();
    let mut keep = usize::MAX;
    if let Some(d) = p.dec.as_mut() {
        keep = d.run_on(&mut p.s, &mut p.ev);
    }
    if let Some(d) = p.dp.as_mut() {
        d.core.run(&p.s, &mut d.ev);
        keep = keep.min(d.core.keep_from());
        // A valid header, CCH or end frame counts as a valid sync for the
        // audio rule (the analogue audio is muted).
        let v = d.core.last_alive();
        if v != d.alive {
            d.alive = v;
            if let Some(v) = v {
                let s = first as f64 + (v - t_start) * input_rate;
                let s = s.clamp(0.0, (first + n) as f64) as u64;
                shared.last_valid.store(s, Ordering::Relaxed);
                shared.last_valid_gen.store(gen, Ordering::Relaxed);
            }
        }
    }
    p.s.discard_before(keep);
    p.fed += buf.len() as f64 / chan_rate;
    let last = p.ev[from..].iter().rev().find_map(|e| match &e.event {
        NxEv::Frame(f) if f.found && f.plausible && f.lich.is_some() => Some(e.time),
        _ => None,
    });
    if let Some(v) = last {
        let s = first as f64 + (v - t_start) * input_rate;
        let s = s.clamp(0.0, (first + n) as f64) as u64;
        shared.last_valid.store(s, Ordering::Relaxed);
        shared.last_valid_gen.store(gen, Ordering::Relaxed);
        if shared.nx_gen.load(Ordering::Relaxed) != gen {
            shared.nx_gen.store(gen, Ordering::Relaxed);
        }
    }
}

/// The D-STAR decoder on one block: a valid header or sync pattern counts
/// as a valid sync for the audio rule (the analogue audio is muted; the
/// voice is not decoded).
fn feed_ds(r: &mut Run, shared: &DigitalShared, buf: &[Complex32], (first, n): (u64, u64), input_rate: f64, chan_rate: f64, gen: u64) {
    let Some(p) = r.ds.as_mut() else { return };
    let t_start = p.fed;
    p.dec.process(buf, &mut p.ev);
    p.fed += buf.len() as f64 / chan_rate;
    let v = p.dec.last_alive();
    if v != p.alive {
        p.alive = v;
        if let Some(v) = v {
            let s = first as f64 + (v - t_start) * input_rate;
            let s = s.clamp(0.0, (first + n) as f64) as u64;
            shared.last_valid.store(s, Ordering::Relaxed);
            shared.last_valid_gen.store(gen, Ordering::Relaxed);
        }
    }
}

/// The YSF decoder on one block: a frame with a valid FICH counts as a
/// valid sync for the audio rule.
fn feed_ys(r: &mut Run, shared: &DigitalShared, buf: &[Complex32], (first, n): (u64, u64), input_rate: f64, chan_rate: f64, gen: u64) {
    let Some(p) = r.ys.as_mut() else { return };
    let t_start = p.fed;
    p.dec.process(buf, &mut p.ev);
    p.fed += buf.len() as f64 / chan_rate;
    let v = p.dec.last_alive();
    if v != p.alive {
        p.alive = v;
        if let Some(v) = v {
            let s = first as f64 + (v - t_start) * input_rate;
            let s = s.clamp(0.0, (first + n) as f64) as u64;
            shared.last_valid.store(s, Ordering::Relaxed);
            shared.last_valid_gen.store(gen, Ordering::Relaxed);
        }
    }
}

/// The P25 decoder on one block, after [`feed_dec`]: on the samples of
/// DMR's front end where DMR is searched.
fn feed_p25(r: &mut Run, shared: &DigitalShared, buf: &[Complex32], (first, n): (u64, u64), input_rate: f64, chan_rate: f64, gen: u64) {
    let Some(p) = r.p25.as_mut() else { return };
    if let Some(v) = p.feed(buf, r.dec.as_ref().map(|d| d.frequency()), chan_rate) {
        let s = (first as f64 + v * input_rate).clamp(0.0, (first + n) as f64) as u64;
        shared.last_valid.store(s, Ordering::Relaxed);
        shared.last_valid_gen.store(gen, Ordering::Relaxed);
    }
}

impl DataPart {
    /// `with`: the systems of the channel.
    fn new(system: DataSystem, with: &[DataSystem], chan_rate: f64) -> DataPart {
        let both = with.contains(&DataSystem::Pocsag) && with.contains(&DataSystem::Flex);
        let dec = match system {
            DataSystem::Pocsag if both => Some(data::pagers(chan_rate)),
            DataSystem::Flex if both => None,
            DataSystem::Dsc => None,
            _ => Some(data::decoder(system, chan_rate)),
        };
        DataPart { system, dec, ext: (0, 0), last_valid: None, shown: (0, 0) }
    }

    /// (valid, failed).
    fn counts(&self) -> (u64, u64) {
        match &self.dec {
            Some(d) => {
                let st = d.stats();
                (st.valid, st.failed)
            }
            None => self.ext,
        }
    }
}

/// The data decoders on one block.
fn feed_data(r: &mut Run, buf: &[Complex32], chan_rate: f64) {
    for p in &mut r.data {
        if let Some(d) = p.dec.as_mut() {
            d.process(buf, &mut r.data_ev);
        }
    }
    flex_counts(r);
    r.data_fed += buf.len() as f64 / chan_rate;
}

/// `seconds` of empty channel, not fed to the data decoders.
fn idle_data(r: &mut Run, seconds: f64) {
    for p in &mut r.data {
        if let Some(d) = p.dec.as_mut() {
            d.idle(seconds, &mut r.data_ev);
        }
    }
    flex_counts(r);
}

/// The counts of the FLEX receiver inside the POCSAG decoder.
fn flex_counts(r: &mut Run) {
    if let Some(s) = r.data.iter().find_map(|p| p.dec.as_ref()?.flex_stats()) {
        if let Some(p) = r.data.iter_mut().find(|p| p.system == DataSystem::Flex) {
            p.ext = (s.valid, s.failed);
        }
    }
}

fn worker(rx: Receiver<Block>, back: SyncSender<Vec<Complex32>>, mut ring: rtrb::Producer<f32>, shared: Arc<DigitalShared>) {
    let mut run: Option<Run> = None;
    let mut gate = ChanGate::new();
    let mut ism: Option<IsmPart> = None;
    let mut meters: Option<MeterPart> = None;
    let mut sonde: Option<super::sonde::SondePart> = None;
    let mut tones: Option<super::tones::TonePart> = None;
    let mut hf: Option<super::hfdigi::HfPart> = None;
    let mut sstv: Option<super::sstv::SstvPart> = None;
    let mut fax: Option<super::fax::FaxPart> = None;
    let mut hfdl: Option<super::hfdl::HfdlPart> = None;
    let mut lora: Option<super::lora::LoraPart> = None;
    let mut vor: Option<super::vor::VorPart> = None;
    let mut dsc: Option<super::dsc::DscPart> = None;
    // Stream time of the current generation's first sample, s.
    let mut gen_t0 = (u64::MAX, 0.0f64);
    while let Ok(mut b) = rx.recv() {
        let t0 = Instant::now();
        if b.gen != shared.gen.load(Ordering::Relaxed) {
            // Stale block (retune, setting changed): dropped, but for
            // HFDL and LoRa, whose slice goes on through a retune in its
            // group.
            if let (Some(s), Some(p)) = (&b.hfdl, hfdl.as_mut()) {
                p.block(s, b.unix, &shared);
            }
            if let (Some(s), Some(p)) = (&b.lora, lora.as_mut()) {
                p.block(s, b.unix, &shared);
            }
            let _ = back.try_send(b.buf);
            continue;
        }
        // Shared front end: the small devices' decoders take the slice, the
        // others the channel decimated from it (in place of the slice).
        match b.slice_dc_hz {
            Some(dc) => {
                if ism.as_ref().is_none_or(|p| p.gen != b.gen) {
                    ism = Some(IsmPart::new(b.gen, b.chan_rate, b.tuned_hz, dc));
                }
                let p = ism.as_mut().expect("set above");
                if b.ism {
                    p.tuned.retune(b.tuned_hz, dc);
                    p.out.tuned_hz = b.tuned_hz;
                    p.tuned.process(&b.buf, &mut p.out.msgs, None);
                }
                p.chan.clear();
                p.decim.process(&b.buf, &mut p.chan);
                std::mem::swap(&mut b.buf, &mut p.chan);
                b.chan_rate = p.decim.output_rate();
            }
            None => ism = None,
        }
        // Meters at 169 MHz: the VFO's channel, from the digital channel
        // (centred on the VFO); rebuilt when the VFO moves.
        if b.slice_dc_hz.is_none() && meters_tuned_active(b.setting, b.tuned_hz) {
            if meters.as_ref().is_none_or(|p| p.gen != b.gen || p.out.tuned_hz != b.tuned_hz) {
                meters = Some(MeterPart::new(b.gen, b.chan_rate, b.tuned_hz));
            }
            let p = meters.as_mut().expect("set above");
            p.rx.process(&b.buf, &mut p.out.msgs);
        } else {
            meters = None;
        }
        // HFDL, VOR and DSC alone on their channels: no voice system is in
        // USB or AM there.
        let alone = b.hfdl.is_some() || b.vor || b.dsc;
        let want = b.setting.want().filter(|_| !alone);
        if run.as_ref().is_none_or(|r| r.gen != b.gen || r.setting != b.setting || r.alone != alone) {
            let systems = match (b.vor, b.dsc) {
                (true, _) => &[],
                (_, true) => DigitalSetting::Dsc.data_systems(b.tuned_hz),
                _ => b.setting.data_systems(b.tuned_hz),
            };
            {
                let mut rep = shared.lock();
                rep.data = systems.iter().map(|&system| DataCount { system, valid: 0, failed: 0 }).collect();
                rep.data_shown = None;
                rep.dpmr_search = !alone && dpmr_active(b.setting);
                rep.seq += 1;
            }
            run = Some(Run {
                gen: b.gen,
                setting: b.setting,
                alone,
                dec: want.map(|w| DigitalDecoder::new(b.chan_rate, w)),
                out: Vec::with_capacity(64),
                data: systems.iter().map(|&s| DataPart::new(s, systems, b.chan_rate)).collect(),
                data_ev: Vec::with_capacity(16),
                list_failed: b.setting.forced_data().is_some(),
                data_shown: None,
                t: 0.0,
                tuned_hz: b.tuned_hz,
                items: Vec::with_capacity(8),
                voice_slot: None,
                dmr_calls: Default::default(),
                dmr_src: Default::default(),
                dmr_alias: Default::default(),
                recent: RepeatFilter::default(),
                #[cfg(feature = "vocoder")]
                voice: None,
                #[cfg(feature = "tetra-voice")]
                tetra: matches!(want, Some(Want::Auto | Want::Tetra)).then(super::tetra_voice::Worker::new),
                #[cfg(feature = "tetra-voice")]
                tetra_lines: Vec::with_capacity(8),
                dec_fed: 0.0,
                data_fed: 0.0,
                counts_shown: Counts::default(),
                nx: (!alone && (b.setting == DigitalSetting::Auto || dpmr_active(b.setting))).then(|| NxPart::new(b.chan_rate, b.setting == DigitalSetting::Auto, dpmr_active(b.setting))),
                ds: None,
                ys: None,
                p25: None,
            });
            // A new channel: nothing kept from the old one.
            gate.reset();
            #[cfg(feature = "tetra-voice")]
            if let (Some(r), true) = (run.as_mut(), matches!(want, Some(Want::Auto | Want::Tetra))) {
                if let Some(d) = r.dec.as_mut() {
                    d.enable_tetra_voice();
                }
                let mut rep = shared.lock();
                rep.tetra_voice = r.tetra.as_ref().map(|t| t.view().clone()).unwrap_or_default();
                rep.seq += 1;
            }
        }
        let r = run.as_mut().expect("set above");
        r.tuned_hz = b.tuned_hz;
        // D-STAR: only where it is used (or forced); started and stopped
        // with the mode.
        let want_ds = dstar_active(b.setting, b.mode, b.tuned_hz);
        if want_ds != r.ds.is_some() {
            r.ds = want_ds.then(|| DsPart::new(b.chan_rate));
            let mut rep = shared.lock();
            rep.dstar_search = want_ds;
            if !want_ds && rep.dstar {
                rep.dstar = false;
                rep.identity.clear();
                rep.call.clear();
                rep.call_state.clear();
            }
            rep.seq += 1;
        }
        // YSF: the same rule.
        let want_ys = ysf_active(b.setting, b.mode, b.tuned_hz);
        if want_ys != r.ys.is_some() {
            r.ys = want_ys.then(|| YsPart::new(b.chan_rate));
            let mut rep = shared.lock();
            rep.ysf_search = want_ys;
            if !want_ys && rep.ysf {
                rep.ysf = false;
                rep.identity.clear();
                rep.call.clear();
                rep.call_state.clear();
            }
            rep.seq += 1;
        }
        // P25: with DMR, in NFM.
        let want_p25 = !alone && super::p25::active(b.setting, b.mode);
        if want_p25 != r.p25.is_some() {
            r.p25 = want_p25.then(|| super::p25::P25Part::new(b.chan_rate));
            let mut rep = shared.lock();
            rep.p25_search = want_p25;
            if !want_p25 && rep.p25 {
                rep.p25 = false;
                rep.identity.clear();
                rep.call.clear();
                rep.call_state.clear();
            }
            rep.seq += 1;
        }
        // Decoders only on an occupied channel (with a pre-roll); a DMR /
        // TETRA carrier already found is decoded on every block.
        let dur = b.buf.len() as f64 / b.chan_rate;
        let was_on = gate.on;
        let on = !alone && (gate.update(&b.buf, b.input_rate, b.chan_rate, b.slice_dc_hz.is_some(), dur) || shared.no_chan_gate.load(Ordering::Relaxed));
        // P25 takes its samples from the DMR decoder: fed together.
        let live = r.dec.as_ref().is_some_and(|d| d.active().is_some()) || r.p25.as_ref().is_some_and(|p| p.locked());
        let nx_live = r.nx.as_ref().is_some_and(|p| p.locked());
        let ds_live = r.ds.as_ref().is_some_and(|p| p.dec.locked());
        let ys_live = r.ys.as_ref().is_some_and(|p| p.dec.locked());
        if on && !was_on {
            while let Some(k) = gate.kept.pop_front() {
                if !k.dec_fed {
                    feed_dec(r, &shared, &k.buf, (k.first, k.n), b.input_rate, b.chan_rate, b.gen);
                    feed_p25(r, &shared, &k.buf, (k.first, k.n), b.input_rate, b.chan_rate, b.gen);
                }
                if !k.nx_fed {
                    feed_nx(r, &shared, &k.buf, (k.first, k.n), b.input_rate, b.chan_rate, b.gen);
                }
                if !k.ds_fed {
                    feed_ds(r, &shared, &k.buf, (k.first, k.n), b.input_rate, b.chan_rate, b.gen);
                }
                if !k.ys_fed {
                    feed_ys(r, &shared, &k.buf, (k.first, k.n), b.input_rate, b.chan_rate, b.gen);
                }
                feed_data(r, &k.buf, b.chan_rate);
                gate.free.push(k.buf);
            }
            gate.kept_s = 0.0;
        }
        let dec_now = on || live;
        if dec_now {
            feed_dec(r, &shared, &b.buf, (b.first, b.n), b.input_rate, b.chan_rate, b.gen);
            feed_p25(r, &shared, &b.buf, (b.first, b.n), b.input_rate, b.chan_rate, b.gen);
        }
        let nx_now = on || nx_live;
        if nx_now {
            feed_nx(r, &shared, &b.buf, (b.first, b.n), b.input_rate, b.chan_rate, b.gen);
        }
        let ds_now = on || ds_live;
        if ds_now {
            feed_ds(r, &shared, &b.buf, (b.first, b.n), b.input_rate, b.chan_rate, b.gen);
        }
        let ys_now = r.ys.is_some() && (on || ys_live);
        if ys_now {
            feed_ys(r, &shared, &b.buf, (b.first, b.n), b.input_rate, b.chan_rate, b.gen);
        }
        if on {
            feed_data(r, &b.buf, b.chan_rate);
        } else if !alone {
            idle_data(r, dur);
            gate.keep(&b.buf, b.first, b.n, dur, (dec_now, nx_now, ds_now, ys_now));
        }
        r.t += dur;
        // Decoder time -> channel time (the empty stretches not fed).
        let off = r.t - r.data_fed;
        for e in &mut r.data_ev {
            e.time += off;
        }
        if !on {
            shared.gated_us.fetch_add((dur * 1e6) as u64, Ordering::Relaxed);
        }
        // DSC (its channels in USB, or forced), in channel time already.
        if b.dsc {
            if dsc.as_ref().is_none_or(|p| p.stale(b.gen, b.chan_rate, b.mode)) {
                dsc = Some(super::dsc::DscPart::new(b.gen, b.chan_rate, b.mode, b.tuned_hz, r.t - dur));
            }
            if let (Some(p), Some(d)) = (dsc.as_mut(), r.data.iter_mut().find(|d| d.system == DataSystem::Dsc)) {
                d.ext = p.block(&b.buf, b.tuned_hz, &mut r.data_ev);
            }
        } else {
            dsc = None;
        }
        if gen_t0.0 != b.gen {
            gen_t0 = (b.gen, b.first as f64 / b.input_rate);
        }
        if !r.out.is_empty() {
            outputs(r, &shared, &mut ring);
        }
        #[cfg(feature = "tetra-voice")]
        tetra_block(r, &shared, &mut ring);
        if r.nx.is_some() {
            nx_outputs(r, &shared, &mut ring);
            dp_outputs(r, &shared, &mut ring);
        }
        if r.ds.is_some() {
            ds_outputs(r, &shared);
        }
        if r.ys.is_some() {
            ys_outputs(r, &shared, &mut ring);
        }
        if r.p25.is_some() {
            p25_outputs(r, &shared, &mut ring);
        }
        if !r.data.is_empty() {
            data_outputs(r, &shared, gen_t0.1);
        }
        if let Some(p) = ism.as_mut() {
            sensor_outputs(&mut p.out, &shared);
        }
        if let Some(p) = meters.as_mut() {
            sensor_outputs(&mut p.out, &shared);
        }
        // After the voice outputs: the sonde receiver and the tone detectors
        // never delay decoded voice.
        // Radiosondes (400-406 MHz): every block, the channel gate aside
        // (the sonde transmits 0.6 s of every second).
        if b.sonde {
            if sonde.as_ref().is_none_or(|p| p.gen != b.gen) {
                sonde = Some(super::sonde::SondePart::new(b.gen, b.chan_rate, gen_t0.1, b.tuned_hz));
            }
            if let Some(p) = sonde.as_mut() {
                p.block(&b.buf, b.first, b.input_rate, b.tuned_hz, &shared);
            }
        } else {
            sonde = None;
        }
        // Selective tones (NFM voice channels) while the squelch is open,
        // not while a digital system is recognised.
        if b.tones || tones.as_ref().is_some_and(|p| p.gen == b.gen) {
            if tones.as_ref().is_none_or(|p| p.gen != b.gen) {
                tones = Some(super::tones::TonePart::new(b.gen, b.chan_rate, gen_t0.1, b.tuned_hz));
            }
            let digital = r.dec.as_ref().is_some_and(|d| d.active().is_some()) || r.nx.as_ref().is_some_and(|p| p.locked()) || r.ds.as_ref().is_some_and(|p| p.dec.locked()) || r.ys.as_ref().is_some_and(|p| p.dec.locked()) || r.p25.as_ref().is_some_and(|p| p.locked());
            if let Some(p) = tones.as_mut() {
                p.block(&b.buf, r.t - dur, b.tones && !digital, b.sq_open, on, &shared);
                if p.tlm_changed() {
                    tlm_outputs(r, p, &shared, gen_t0.1);
                }
            }
            if !b.tones {
                tones = None;
            }
        } else {
            tones = None;
        }
        // SSTV pictures (USB / LSB / NFM, or forced): before FT8, telegraphy
        // and teleprinter, whose text is not taken while a picture arrives.
        if b.sstv {
            let other = hf.as_ref().is_some_and(|p| p.shows());
            let (stale, clears) = sstv.as_ref().map_or((true, false), |p| p.stale(b.chan_rate, b.mode, b.tuned_hz));
            if stale {
                if clears || sstv.is_none() {
                    super::sstv::clear_shared(&shared);
                }
                sstv = Some(super::sstv::SstvPart::new(b.chan_rate, b.mode, b.tuned_hz, &shared));
            }
            if let Some(p) = sstv.as_mut() {
                p.block(&b.buf, b.tuned_hz, b.dc_hz, other, &shared);
            }
        } else if sstv.take().is_some() {
            super::sstv::clear_shared(&shared);
        }
        // Weather fax (its own frequencies in USB, or forced).
        if b.fax {
            let (stale, clears) = fax.as_ref().map_or((true, true), |p| p.stale(b.chan_rate, b.mode, b.tuned_hz));
            if stale {
                if clears {
                    super::fax::clear_shared(&shared);
                }
                fax = Some(super::fax::FaxPart::new(b.chan_rate, b.mode, b.tuned_hz, &shared));
            }
            if let Some(p) = fax.as_mut() {
                p.block(&b.buf, b.tuned_hz, hf.as_ref().is_some_and(|p| p.shows()), &shared);
            }
        } else if fax.take().is_some() {
            super::fax::clear_shared(&shared);
        }
        // HFDL (its channels in USB, or forced).
        if let Some(s) = &b.hfdl {
            hfdl.get_or_insert_with(Default::default).block(s, b.unix, &shared);
        } else if hfdl.as_mut().is_some_and(|p| p.stop()) {
            super::hfdl::clear_shared(&shared);
        }
        // LoRa (433 and 868 MHz, or forced).
        if let Some(s) = &b.lora {
            lora.get_or_insert_with(Default::default).block(s, b.unix, &shared);
        } else if lora.as_mut().is_some_and(|p| p.stop()) {
            super::lora::clear_shared(&shared);
        }
        // VOR (its channels in AM, or forced).
        if b.vor {
            let x = super::vor::VorIn { gen: b.gen, samples: &b.buf, rate: b.chan_rate, first: b.first, n: b.n, input_rate: b.input_rate, tuned_hz: b.tuned_hz, unix: b.unix };
            vor.get_or_insert_with(Default::default).block(&x, &shared);
        } else if let Some(p) = vor.as_mut() {
            p.stop(&shared);
        }
        let sstv_busy = sstv.as_ref().is_some_and(|p| p.receiving());
        // FT8, telegraphy, teleprinter (USB / LSB, or forced), last: an FT8
        // slot's decoding never delays the outputs above.
        if b.hf.any() {
            let info = super::hfdigi::HfIn { tuned_hz: b.tuned_hz, mode: b.mode, bw: b.bw, unix: b.unix, active: b.hf, ft8: &b.ft8, ft8_rate: b.ft8_rate, sstv_busy };
            if hf.as_ref().is_none_or(|p| p.stale(b.gen, &info)) {
                hf = Some(super::hfdigi::HfPart::new(b.gen, b.chan_rate, &info, &shared));
            }
            if let Some(p) = hf.as_mut() {
                p.block(&b.buf, &info, &shared);
            }
        } else if hf.take().is_some() {
            shared.hf.lock().unwrap_or_else(|p| p.into_inner()).clear();
            let mut r = shared.lock();
            r.hf = Default::default();
            r.seq += 1;
        }
        let _ = back.try_send(b.buf);
        shared.busy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The small devices of the tuned frequency (worker side, one channel).
struct IsmPart {
    gen: u64,
    tuned: Tuned,
    decim: Decim,
    /// The decoders' channel, decimated from the slice.
    chan: Vec<Complex32>,
    out: SensorOut,
}

/// What the small devices of the tuned frequency give the window.
struct SensorOut {
    tuned_hz: f64,
    msgs: Vec<etere_dsp::ism::proto::Message>,
    /// One event line per device: its key (protocol, id, frequency), the
    /// line's head, messages so far.
    devices: Vec<(&'static str, String, f64, String, u64)>,
}

impl SensorOut {
    fn new(tuned_hz: f64) -> SensorOut {
        SensorOut { tuned_hz, msgs: Vec::with_capacity(8), devices: Vec::new() }
    }
}

/// The meters of mode N on the tuned frequency (worker side, one channel).
struct MeterPart {
    gen: u64,
    rx: nmode::NReceiver,
    out: SensorOut,
}

impl MeterPart {
    fn new(gen: u64, chan_rate: f64, tuned_hz: f64) -> MeterPart {
        MeterPart { gen, rx: nmode::NReceiver::one_channel(chan_rate, tuned_hz, nmode::nearest_channel(tuned_hz)), out: SensorOut::new(tuned_hz) }
    }
}

/// Devices whose centres are closer than this are one device (Hz).
const SENSOR_SAME_HZ: f64 = 15e3;

impl IsmPart {
    fn new(gen: u64, slice_rate: f64, tuned_hz: f64, dc_hz: f64) -> IsmPart {
        IsmPart {
            gen,
            tuned: Tuned::new(slice_rate, tuned_hz, dc_hz),
            decim: Decim::new(slice_rate, WORK_RATE),
            chan: Vec::with_capacity(BUF_CAP),
            out: SensorOut::new(tuned_hz),
        }
    }
}

/// Publishes the small devices' messages: the header, one item each, one
/// event line per device (updated in place, like the NXDN idle line).
/// Carriers and chirps carry no checksum: they are not devices here.
fn sensor_outputs(p: &mut SensorOut, shared: &DigitalShared) {
    use etere_dsp::ism::proto::misc;
    p.msgs.retain(|m| m.protocol != misc::CARRIER && m.protocol != misc::LORA);
    if p.msgs.is_empty() {
        return;
    }
    let (c, unix) = (clock(), super::items::unix_now());
    let mut rep = shared.lock();
    for m in p.msgs.drain(..) {
        let name = ism_tuned::device_name(&m);
        let data = ism_tuned::header_data(&m);
        rep.sensor = if data.is_empty() { name.clone() } else { format!("{name} · {data}") };
        let item = super::items::ItemKind::Message { from: name.clone(), to: String::new(), text: format!("{} ({})", ism_tuned::message_text(&m), ism_tuned::trust(&m)), note: "" };
        shared.items.push(super::items::DataItem { clock: c.clone(), unix_s: unix, freq_hz: p.tuned_hz, system: "Sensor", kind: item });
        let id = if ism_tuned::is_remote(m.protocol) || m.id == "-" { String::new() } else { m.id.clone() };
        let at = p.devices.iter().position(|d| d.0 == m.protocol && d.1 == id && (d.2 - m.freq_hz).abs() <= SENSOR_SAME_HZ);
        let (head, n) = match at {
            Some(i) => {
                let d = &mut p.devices[i];
                d.4 += 1;
                (d.3.clone(), d.4)
            }
            None => {
                let head = if id.is_empty() { format!("Sensor · {name}:") } else { format!("Sensor · {name} (id {id}):") };
                p.devices.push((m.protocol, id, m.freq_hz, head.clone(), 1));
                (head, 1)
            }
        };
        let text = if n == 1 { format!("{head} 1 message, at {c}") } else { format!("{head} {n} messages, the last at {c}") };
        match rep.events.iter_mut().rev().find(|e| e.text.starts_with(&head)).filter(|_| n > 1) {
            Some(e) => {
                e.text = text;
                rep.sensor_updates += 1;
            }
            // New device, or its line scrolled out or emptied ("Svuota").
            None => {
                if rep.events.len() >= EVENTS_KEEP {
                    rep.events.pop_front();
                }
                rep.events.push_back(DigitalEvent { clock: c.clone(), t: m.time, text });
                rep.events_total += 1;
            }
        }
    }
    rep.seq += 1;
}

fn slot_index(s: Option<u8>) -> usize {
    match s {
        Some(1) => 1,
        Some(2) => 2,
        _ => 0,
    }
}

fn outputs(r: &mut Run, shared: &DigitalShared, ring: &mut rtrb::Producer<f32>) {
    let mut lines: Vec<(f64, String)> = Vec::new();
    // Decoder time -> channel time (the empty stretches not fed).
    let dec_off = r.t - r.dec_fed;
    let mut changed = false;
    let mut found: Option<Option<System>> = None;
    let mut identity: Option<String> = None;
    let mut call: Option<(String, String)> = None;
    #[cfg_attr(feature = "vocoder", allow(unused_mut))]
    let mut voice_not_played = false;
    for o in r.out.drain(..) {
        match o {
            Output::Found(s) => {
                found = Some(Some(s));
                lines.push((r.t, match s {
                    System::Dmr => "recognised: DMR".to_string(),
                    System::Tetra => "recognised: TETRA".to_string(),
                }));
            }
            Output::Searching => {
                found = Some(None);
                #[cfg(feature = "tetra-voice")]
                if let Some(t) = r.tetra.as_mut() {
                    t.stop(&mut r.tetra_lines, r.t);
                }
                r.voice_slot = None;
                r.dmr_calls = Default::default();
                r.dmr_src = Default::default();
                r.dmr_alias = Default::default();
                call = Some((String::new(), String::new()));
                lines.push((r.t, "no sync for 2 s: searching".to_string()));
            }
            Output::Dmr(e) => {
                let k = slot_index(e.slot);
                match &e.event {
                    DmrEv::Carrier { colour_code, mode } => identity = Some(format!("colour code {colour_code} ({})", digitext::mode_name(*mode))),
                    DmrEv::Call(c) => {
                        let who = digitext::who(c).map_or("identity not received".to_string(), |(kind, src)| format!("{kind} from {src}"));
                        let state = if c.privacy == Privacy::Clear && !cfg!(feature = "vocoder") {
                            "clear voice (vocoder not built in)".to_string()
                        } else {
                            digitext::privacy_short(c.privacy).to_string()
                        };
                        r.dmr_calls[k] = Some((format!("{who}{}", e.slot.map(|s| format!(" · slot {s}")).unwrap_or_default()), state));
                        if let Some(lc) = c.lc {
                            if r.dmr_src[k] != Some(lc.source) {
                                r.dmr_src[k] = Some(lc.source);
                                r.dmr_alias[k] = None;
                            }
                        }
                        if c.privacy == Privacy::Clear && r.voice_slot.is_none() {
                            r.voice_slot = Some(e.slot);
                        }
                        changed = true;
                    }
                    DmrEv::CallEnd(_) => {
                        r.dmr_calls[k] = None;
                        if r.voice_slot == Some(e.slot) {
                            r.voice_slot = None;
                        }
                        changed = true;
                    }
                    DmrEv::Voice(f) => {
                        if r.voice_slot.is_none() {
                            r.voice_slot = Some(e.slot);
                        }
                        if r.voice_slot == Some(e.slot) {
                            #[cfg(feature = "vocoder")]
                            r.voice.get_or_insert_with(Voice::new).frame(f, e.time, ring);
                            #[cfg(not(feature = "vocoder"))]
                            {
                                let _ = (f, &ring);
                                voice_not_played = true;
                            }
                        }
                    }
                    DmrEv::Data { header, text: Some(s), .. } => {
                        let to = if header.group { format!("group {}", header.destination) } else { header.destination.to_string() };
                        r.items.push(("DMR", msg_item(header.source.to_string(), to, s.clone(), "")));
                    }
                    DmrEv::Data { header, payload, text: None } if !payload.is_empty() => {
                        let to = if header.group { format!("group {}", header.destination) } else { header.destination.to_string() };
                        let what = format!("DMR data, {} octets", payload.len());
                        r.items.push(("DMR", super::items::ItemKind::Data { from: header.source.to_string(), to, what, raw: super::items::hex_octets(payload, 48) }));
                    }
                    // The alias is not an item (it stays in the log): it
                    // names the positions of the radio that sent it.
                    DmrEv::TalkerAlias(s) => r.dmr_alias[k] = Some(s.trim().to_string()).filter(|s| !s.is_empty()),
                    DmrEv::Gps(g) => {
                        let station = match (r.dmr_src[k], &r.dmr_alias[k]) {
                            (Some(id), Some(a)) => format!("radio {id} · {a}"),
                            (Some(id), None) => format!("radio {id}"),
                            _ => format!("radio DMR{}", e.slot.map(|s| format!(" (slot {s})")).unwrap_or_default()),
                        };
                        r.items.push(("DMR", super::items::ItemKind::Position { station, lat: g.latitude, lon: g.longitude, note: String::new() }));
                    }
                    _ => {}
                }
                if let Some(t) = digitext::dmr_event_text(&e) {
                    lines.push((e.time + dec_off, t));
                }
            }
            Output::Tetra { time, event } => {
                let text = match &event {
                    TetraEvent::Network(id) => {
                        identity = Some(format!("network {}-{} · colour code {}", id.mcc, id.mnc, id.colour_code));
                        digitext::tetra_network_text(*id)
                    }
                    TetraEvent::Call(c) => {
                        let mut who = format!("call {} {}", c.id, digitext::comm_type_text(c.comm_type));
                        if let Some(a) = c.addressed {
                            who.push_str(&format!(" to {a}"));
                        }
                        if let Some(f) = c.calling {
                            who.push_str(&format!(" from {f}"));
                        }
                        let state = if c.disconnect_cause.is_some() {
                            "released".to_string()
                        } else if c.mac_mode != 0 {
                            "encrypted".to_string()
                        } else if cfg!(feature = "tetra-voice") {
                            // The voice: the TETRA voice line of the tab.
                            "clear signalling".to_string()
                        } else {
                            "clear signalling, voice not decoded".to_string()
                        };
                        call = Some((who, state));
                        digitext::tetra_call_short(c)
                    }
                    TetraEvent::Status { from, to, status } => {
                        r.items.push(("TETRA", msg_item(opt_id(*from), opt_id(*to), format!("status {status:#06x}"), "status")));
                        digitext::tetra_status_text(*from, *to, *status)
                    }
                    TetraEvent::Sds(m) => {
                        r.items.push(("TETRA", tetra_sds_item(m)));
                        digitext::tetra_sds_text(m)
                    }
                    TetraEvent::Encrypted(e) => digitext::tetra_encrypted_text(e),
                };
                lines.push((time + dec_off, text));
            }
        }
    }
    push_items(r, shared);
    // The same line within 2 s is shown once (repeated signalling); the
    // repeats hidden are told with the next line of that text, or before the
    // next different line (RepeatFilter).
    let now = r.t;
    if !lines.is_empty() {
        let mut shown = Vec::with_capacity(lines.len());
        let mut out = Vec::new();
        for (t, l) in lines.drain(..) {
            r.recent.admit(now, &l, &mut out);
            shown.extend(out.drain(..).map(|x| (t, x)));
        }
        lines = shown;
    }
    let counts = r.dec.as_ref().map(|d| d.counts()).unwrap_or_default();
    let counts_changed = counts != r.counts_shown;
    r.counts_shown = counts;
    if lines.is_empty() && !changed && !counts_changed && found.is_none() && identity.is_none() && call.is_none() && !voice_not_played {
        return;
    }
    let c = clock();
    let mut rep = shared.lock();
    if let Some(s) = found {
        rep.system = s;
        if s.is_none() {
            rep.identity.clear();
        } else if rep.nxdn || rep.dstar || rep.ysf || rep.dpmr || rep.p25 {
            // DMR / TETRA takes the header: the NXDN / D-STAR / YSF / dPMR / P25
            // texts go.
            rep.nxdn = false;
            rep.dstar = false;
            rep.ysf = false;
            rep.dpmr = false;
            rep.p25 = false;
            rep.call.clear();
            rep.call_state.clear();
        }
    }
    if let Some(i) = identity {
        rep.identity = i;
    }
    if changed && rep.system == Some(System::Dmr) {
        // The call shown: the one being played, otherwise any.
        let k = r.voice_slot.map(slot_index);
        let pick = k.and_then(|k| r.dmr_calls[k].clone()).or_else(|| r.dmr_calls.iter().flatten().next().cloned());
        let (a, b) = pick.unwrap_or_default();
        rep.call = a;
        rep.call_state = b;
    }
    if let Some((a, b)) = call {
        rep.call = a;
        rep.call_state = b;
    }
    if voice_not_played {
        rep.voice_not_played = true;
    }
    for (t, text) in lines {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
        rep.events_total += 1;
    }
    if r.dec.is_some() {
        rep.counts = counts;
    }
    rep.seq += 1;
}

/// TETRA voice of the block (feature `tetra-voice`): frames played, event
/// lines and the tab's view; the report is locked only when something
/// changed.
#[cfg(feature = "tetra-voice")]
fn tetra_block(r: &mut Run, shared: &DigitalShared, ring: &mut rtrb::Producer<f32>) {
    let (Some(t), Some(dec)) = (r.tetra.as_mut(), r.dec.as_mut()) else { return };
    let changed = t.block(dec, &shared.tetra, ring, &mut r.tetra_lines);
    if !changed && r.tetra_lines.is_empty() {
        return;
    }
    let c = if r.tetra_lines.is_empty() { String::new() } else { clock() };
    let mut rep = shared.lock();
    if changed {
        rep.tetra_voice.clone_from(t.view());
    }
    for (time, text) in r.tetra_lines.drain(..) {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t: time, text });
        rep.events_total += 1;
    }
    rep.seq += 1;
}

/// "group 55 from 1001" / "individual call to 55 from 1001".
fn nx_call_text(i: &CallInfo) -> String {
    let (s, d) = (i.call.source, i.call.destination);
    match i.call.call_type {
        CallType::Broadcast | CallType::Conference => format!("group {d} from {s}"),
        CallType::Individual => format!("individual call to {d} from {s}"),
        CallType::Interconnect | CallType::SpeedDial => format!("telephone call to {d} from {s}"),
        CallType::Unspecified | CallType::Reserved(_) => format!("call to {d} from {s}"),
    }
}

/// The call's state as declared: never more than the VCALL says.
fn nx_state_text(i: &CallInfo) -> String {
    if i.cipher.is_encrypted() {
        "encrypted (declared)".to_string()
    } else if cfg!(feature = "vocoder") {
        "clear".to_string()
    } else {
        "clear voice (vocoder not built in)".to_string()
    }
}

/// NXDN events of the block: header, event lines, voice. Idle
/// transmissions of a repeater (one every 90 s for hours) keep one line,
/// updated in place with the count and the time of the latest.
fn nx_outputs(r: &mut Run, shared: &DigitalShared, ring: &mut rtrb::Producer<f32>) {
    // DMR / TETRA on the channel: the kept idle text goes (it does not come
    // back after their own 2 s, only with the next idle transmission).
    let other_live = r.dec.as_ref().is_some_and(|d| d.active().is_some());
    let Some(p) = r.nx.as_mut() else { return };
    if other_live {
        p.head.other_system();
    }
    let off = r.t - p.fed;
    let mut lines: Vec<(f64, String)> = Vec::new();
    let mut idle_update: Option<(f64, String)> = None;
    #[cfg_attr(feature = "vocoder", allow(unused_mut))]
    let mut voice_not_played = false;
    let had = !p.ev.is_empty();
    let ran_text = |ran: Option<u8>| ran.map(|r| format!("RAN {r}")).unwrap_or_else(|| "RAN ?".to_string());
    for e in p.ev.drain(..) {
        let t = e.time + off;
        match e.event {
            NxEv::Frame(f) => {
                if f.found && f.plausible && f.lich.is_some() {
                    p.head.good_frame(r.t);
                }
            }
            NxEv::Message { ran, msg, .. } => {
                if ran.is_some() && ran != p.ran {
                    p.ran = ran;
                    p.dirty = true;
                }
                match msg {
                    NxMsg::Idle if p.head.call.is_empty() => {
                        p.idle_seen = true;
                        p.head.call = "repeater idle".to_string();
                        p.head.state.clear();
                        p.dirty = true;
                    }
                    NxMsg::Idle => p.idle_seen = true,
                    NxMsg::Other { msg_type: 0x09 | 0x0B, .. } if !p.data_seen => {
                        p.data_seen = true;
                        lines.push((t, format!("NXDN · {} · data call (not decoded)", ran_text(p.ran))));
                    }
                    _ => {}
                }
            }
            NxEv::CallStart { ran, info } => {
                if ran.is_some() {
                    p.ran = ran;
                }
                p.head.other_system();
                p.head.call = nx_call_text(&info);
                p.head.state = nx_state_text(&info);
                p.counts.calls += 1;
                p.dirty = true;
                lines.push((t, format!("NXDN · {} · call start: {} · {}", ran_text(p.ran), p.head.call, p.head.state)));
            }
            NxEv::Voice { frame, .. } => {
                p.counts.voice_frames += 1;
                p.counts.voice_delivered += 1;
                #[cfg(feature = "vocoder")]
                r.voice.get_or_insert_with(Voice::new).frame(&frame, t, ring);
                #[cfg(not(feature = "vocoder"))]
                {
                    let _ = (&frame, &ring);
                    voice_not_played = true;
                }
            }
            NxEv::VoiceWithheld { reason, .. } => {
                p.counts.voice_frames += 1;
                match reason {
                    Withheld::Encrypted => p.counts.withheld_encrypted += 1,
                    Withheld::Undeclared => {
                        p.counts.withheld_undeclared += 1;
                        if p.head.state.is_empty() || p.head.call == "repeater idle" {
                            // Voice before any valid VCALL: who and how are
                            // not known yet.
                            p.head.call = "voice call".to_string();
                            p.head.state = "waiting for the declaration".to_string();
                            p.dirty = true;
                        }
                    }
                }
            }
            NxEv::CallEnd { ran, info, reason, duration, voice, iv } => {
                let who = info.map(|i| nx_call_text(&i)).unwrap_or_else(|| "call not declared (no valid VCALL)".to_string());
                let state = match info {
                    Some(i) => nx_state_text(&i),
                    None => "waiting for the declaration".to_string(),
                };
                let why = match reason {
                    EndReason::Released => "release",
                    EndReason::SyncLost => "signal lost",
                    EndReason::NewCall => "new call",
                };
                lines.push((
                    t,
                    format!(
                        "NXDN · {} · call end: {who} · {state} · {why}, {:.1} s; voice {} frames, to the vocoder {}, held back {}{}",
                        ran_text(ran.or(p.ran)),
                        duration,
                        voice.frames,
                        voice.delivered,
                        voice.encrypted + voice.undeclared,
                        if iv { " · VCALL_IV received" } else { "" }
                    ),
                ));
                p.head.call.clear();
                p.head.state.clear();
                p.idle_seen = false;
                p.data_seen = false;
                p.dirty = true;
            }
            NxEv::Idle { ran, duration, .. } => {
                let ran = ran.or(p.ran);
                p.head.call.clear();
                p.head.state.clear();
                if p.idle_seen {
                    p.head.idle_end(r.t);
                    p.counts.idle += 1;
                    p.counts.idle_last_t = t;
                    let head = format!("NXDN · {} · repeater idle", ran_text(ran));
                    match p.idle_line.as_mut() {
                        Some((h, n)) if *h == head => {
                            *n += 1;
                            idle_update = Some((t, format!("{head}: {n} transmissions, the last at {} ({duration:.1} s)", clock())));
                        }
                        _ => {
                            p.idle_line = Some((head.clone(), 1));
                            lines.push((t, format!("{head} ({duration:.1} s)")));
                        }
                    }
                } else if !p.data_seen {
                    lines.push((t, format!("NXDN · {} · transmission without a voice call ({duration:.1} s)", ran_text(ran))));
                }
                p.idle_seen = false;
                p.data_seen = false;
            }
            NxEv::Lost => {}
        }
    }
    // NXDN is shown during its transmissions and NX_SHOWN_S after; after
    // an idle transmission its text is kept for NX_IDLE_KEEP_S.
    let view = p.head.view(r.t);
    let changed = view != p.published || (p.dirty && view.0);
    let publish = changed || (view.0 && had);
    if !publish && lines.is_empty() && idle_update.is_none() && !voice_not_played && p.counts == p.counts_published {
        return;
    }
    p.dirty = false;
    let c = clock();
    let mut rep = shared.lock();
    // Anything else recognised on the channel ends the kept idle text.
    let mut view = view;
    if p.head.idle_kept.is_some() && !p.head.shown && (rep.system.is_some() || rep.data_shown.is_some()) {
        p.head.other_system();
        view = (false, String::new(), String::new());
    }
    if view.0 && rep.system.is_none() {
        rep.nxdn = true;
        rep.dpmr = false;
        rep.p25 = false;
        rep.identity = ran_text(p.ran);
        rep.call.clone_from(&view.1);
        rep.call_state.clone_from(&view.2);
    } else if !view.0 && rep.nxdn {
        rep.nxdn = false;
        rep.identity.clear();
        rep.call.clear();
        rep.call_state.clear();
    }
    p.published = view;
    p.counts_published = p.counts;
    rep.nx = p.counts;
    if voice_not_played {
        rep.voice_not_played = true;
    }
    if let Some((t, text)) = idle_update {
        let head = p.idle_line.as_ref().map(|h| h.0.clone()).unwrap_or_default();
        match rep.events.iter_mut().rev().find(|e| e.text.starts_with(&head)) {
            Some(e) => e.text = text,
            // Scrolled out or emptied ("Svuota"): listed again.
            None => {
                lines.push((t, text));
            }
        }
    }
    for (t, text) in lines {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
        rep.events_total += 1;
    }
    rep.seq += 1;
}

/// dPMR events of the block: header rows, event lines, the slow-data text
/// as an item of the panel, the proven voice through the vocoder.
fn dp_outputs(r: &mut Run, shared: &DigitalShared, ring: &mut rtrb::Producer<f32>) {
    use etere_dsp::dpmr::DpmrEvent;
    let Some(p) = r.nx.as_mut() else { return };
    let off = r.t - p.fed;
    let Some(d) = p.dp.as_mut() else { return };
    let mut lines: Vec<(f64, String)> = Vec::new();
    #[cfg_attr(feature = "vocoder", allow(unused_mut))]
    let mut voice_not_played = false;
    for e in d.ev.drain(..) {
        let t = e.time() + off;
        match &e {
            DpmrEvent::Start { info, .. } => {
                d.active = true;
                d.info = *info;
                d.proven = false;
                d.ended = None;
                d.last_text.clear();
                d.count += 1;
            }
            DpmrEvent::Identity { info, .. } => d.info = *info,
            DpmrEvent::Slow { msg, .. } => {
                // A text only once per transmission while it repeats.
                let Some(text) = msg.text() else { continue };
                if text == d.last_text {
                    continue;
                }
                d.last_text.clone_from(&text);
                let g = d.info.group();
                let (from, to) = (d.info.own.map(|v| etere_dsp::dpmr::address_text(v, g)).unwrap_or_default(), d.info.called.map(|v| etere_dsp::dpmr::address_text(v, g)).unwrap_or_default());
                r.items.push(("dPMR", msg_item(from, to, text, "")));
            }
            DpmrEvent::Voice { frame, play, .. } => {
                d.proven = *play;
                if *play {
                    #[cfg(feature = "vocoder")]
                    r.voice.get_or_insert_with(Voice::new).frame(frame, t, ring);
                    #[cfg(not(feature = "vocoder"))]
                    {
                        let _ = (frame, &ring);
                        voice_not_played = true;
                    }
                }
            }
            DpmrEvent::End { .. } => {
                d.active = false;
                d.ended = Some(r.t);
            }
            DpmrEvent::Data { .. } => {}
        }
        if let Some(text) = crate::dpmrtest::event_text(&e) {
            lines.push((t, text));
        }
    }
    let view = d.view(r.t);
    let count = d.count;
    if lines.is_empty() && view == d.published && !voice_not_played && r.items.is_empty() {
        return;
    }
    d.published = view.clone();
    push_items(r, shared);
    let c = clock();
    let mut rep = shared.lock();
    rep.dpmr_count = count;
    if voice_not_played {
        rep.voice_not_played = true;
    }
    if view.0 && rep.system.is_none() {
        rep.nxdn = false;
        rep.dstar = false;
        rep.ysf = false;
        rep.p25 = false;
        rep.dpmr = true;
        rep.identity = view.1;
        rep.call = view.2;
        rep.call_state = view.3;
    } else if !view.0 && rep.dpmr {
        rep.dpmr = false;
        rep.identity.clear();
        rep.call.clear();
        rep.call_state.clear();
    }
    for (t, text) in lines {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
        rep.events_total += 1;
    }
    rep.seq += 1;
}

/// YSF events of the block: header rows, event lines, the voice of V/D
/// type 2 through the vocoder.
fn ys_outputs(r: &mut Run, shared: &DigitalShared, ring: &mut rtrb::Producer<f32>) {
    let Some(p) = r.ys.as_mut() else { return };
    use etere_dsp::ysf::YsfEvent;
    let off = r.t - p.fed;
    let mut lines: Vec<(f64, String)> = Vec::new();
    #[cfg_attr(feature = "vocoder", allow(unused_mut))]
    let mut voice_not_played = false;
    for e in p.ev.drain(..) {
        let t = e.time() + off;
        match &e {
            YsfEvent::Frame { fich: Some(f), .. } if p.active && f.fi != etere_dsp::ysf::FI_TEST => p.fich = Some(*f),
            YsfEvent::Start { fich, csd, .. } => {
                p.active = true;
                p.fich = Some(*fich);
                p.csd = *csd;
                p.last_id = crate::ysftest::identity_key(csd);
                p.ended = None;
                p.count += 1;
            }
            YsfEvent::Identity { csd, .. } => {
                // A line only when the text differs from the last one shown
                // in the transmission (a new field learned); the rows follow
                // every field.
                let key = crate::ysftest::identity_key(csd);
                if key != p.last_id {
                    lines.push((t, key.clone()));
                    p.last_id = key;
                }
                p.csd = *csd;
                continue;
            }
            YsfEvent::Voice { bits, disagreements, lost, .. } => {
                #[cfg(feature = "vocoder")]
                {
                    use blip25_vocoder::vocoder::FrameStatus;
                    let st = if *lost { FrameStatus::LOST } else { FrameStatus::new(*disagreements, false) };
                    r.voice.get_or_insert_with(Voice::new).info(&etere_dsp::ysf::vd2_vectors(*bits), st, t, ring);
                }
                #[cfg(not(feature = "vocoder"))]
                {
                    let _ = (bits, disagreements, lost, &ring);
                    voice_not_played = true;
                }
            }
            YsfEvent::End { .. } => {
                p.active = false;
                p.ended = Some(r.t);
            }
            _ => {}
        }
        if let Some(text) = crate::ysftest::event_text(&e) {
            lines.push((t, text));
        }
    }
    let view = p.view(r.t);
    let count = p.count;
    if lines.is_empty() && view == p.published && !voice_not_played {
        return;
    }
    p.published = view.clone();
    let c = clock();
    let mut rep = shared.lock();
    rep.ysf_count = count;
    if voice_not_played {
        rep.voice_not_played = true;
    }
    if view.0 && rep.system.is_none() {
        rep.nxdn = false;
        rep.dstar = false;
        rep.dpmr = false;
        rep.p25 = false;
        rep.ysf = true;
        rep.identity = view.1;
        rep.call = view.2;
        rep.call_state = view.3;
    } else if !view.0 && rep.ysf {
        rep.ysf = false;
        rep.identity.clear();
        rep.call.clear();
        rep.call_state.clear();
    }
    for (t, text) in lines {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
        rep.events_total += 1;
    }
    rep.seq += 1;
}

/// P25 events of the block: header rows, event lines, what the control
/// channel tells (the panel's items too), the clear voice.
#[cfg_attr(not(feature = "vocoder"), allow(unused_variables))]
fn p25_outputs(r: &mut Run, shared: &DigitalShared, ring: &mut rtrb::Producer<f32>) {
    let Some(p) = r.p25.as_mut() else { return };
    if p.idle() {
        return;
    }
    let news = p.news(
        r.t,
        #[cfg(feature = "vocoder")]
        ring,
    );
    let view = p.view(r.t);
    let count = p.counts();
    let state = (view.clone(), count.0, count.1);
    let mut lines = news.lines;
    let mut out = Vec::new();
    for (t, l) in news.repeated {
        r.recent.admit(r.t, &l, &mut out);
        lines.extend(out.drain(..).map(|x| (t, x)));
    }
    if lines.is_empty() && news.counted.is_empty() && state == p.published && !news.voice_not_played {
        return;
    }
    p.published = state;
    r.items.extend(news.items.into_iter().map(|k| ("P25", k)));
    push_items(r, shared);
    let c = clock();
    let mut rep = shared.lock();
    rep.p25_count = count;
    if news.voice_not_played {
        rep.voice_not_played = true;
    }
    if view.shown && rep.system.is_none() {
        rep.nxdn = false;
        rep.dstar = false;
        rep.ysf = false;
        rep.dpmr = false;
        rep.p25 = true;
        rep.identity = view.identity;
        rep.call = view.call;
        rep.call_state = view.state;
    } else if !view.shown && rep.p25 {
        rep.p25 = false;
        rep.identity.clear();
        rep.call.clear();
        rep.call_state.clear();
    }
    for (t, text) in lines {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
        rep.events_total += 1;
    }
    for (t, line, n) in news.counted {
        rep.events_total += super::p25::counted_line(&mut rep.events, &c, t, &line, n) as u64;
    }
    rep.seq += 1;
}

/// D-STAR events of the block: header rows, event lines, the text message
/// as an item of the panel.
fn ds_outputs(r: &mut Run, shared: &DigitalShared) {
    let Some(p) = r.ds.as_mut() else { return };
    use etere_dsp::dstar::DstarEvent;
    let off = r.t - p.fed;
    let mut lines: Vec<(f64, String)> = Vec::new();
    for e in p.ev.drain(..) {
        let t = e.time() + off;
        match &e {
            DstarEvent::Start { header, .. } => {
                p.active = true;
                p.header = *header;
                p.ended = None;
                p.count += 1;
            }
            DstarEvent::Identity { header, .. } => p.header = Some(*header),
            DstarEvent::Text { text, .. } => {
                let (from, to) = p.header.map(|h| (h.own_text().unwrap_or_default(), h.companion().unwrap_or_default())).unwrap_or_default();
                r.items.push(("D-STAR", msg_item(from, to, text.clone(), "")));
            }
            DstarEvent::End { .. } => {
                p.active = false;
                p.ended = Some(r.t);
            }
        }
        lines.push((t, crate::dstartest::event_text(&e)));
    }
    let view = p.view(r.t);
    let count = p.count;
    if lines.is_empty() && view == p.published && r.items.is_empty() {
        return;
    }
    p.published = view.clone();
    push_items(r, shared);
    let c = clock();
    let mut rep = shared.lock();
    rep.dstar_count = count;
    if view.0 && rep.system.is_none() {
        rep.nxdn = false;
        rep.dpmr = false;
        rep.p25 = false;
        rep.dstar = true;
        rep.identity = view.1;
        rep.call = view.2;
        rep.call_state = DS_VOICE_STATE.to_string();
    } else if !view.0 && rep.dstar {
        rep.dstar = false;
        rep.identity.clear();
        rep.call.clear();
        rep.call_state.clear();
    }
    for (t, text) in lines {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
        rep.events_total += 1;
    }
    rep.seq += 1;
}

/// Publishes the data decoders' messages and counts. Valid messages are
/// always listed; undecoded bursts only when the system is forced (they
/// are always counted). The report is locked only when something changed.
/// The 300 Bd telemetry (polled, a message every few seconds) keeps one
/// event line, updated in place. `t0`: stream time of the generation's
/// first sample, s (test output).
fn data_outputs(r: &mut Run, shared: &DigitalShared, t0: f64) {
    let mut lines: Vec<(f64, String)> = Vec::new();
    // The telemetry line: (channel time, address of the latest message).
    let mut tlm: Option<(f64, Option<String>)> = None;
    for e in r.data_ev.drain(..) {
        if e.system == DataSystem::Tlm {
            if let Some(v) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                v.push(format!("[telemetry {:8.3} s] {}{}", t0 + e.time, if e.is_valid() { "" } else { "  " }, data_line(&e)));
            }
            if e.is_valid() {
                if let Some(p) = r.data.iter_mut().find(|p| p.system == e.system) {
                    p.last_valid = Some(p.last_valid.map_or(e.time, |t| t.max(e.time)));
                }
                if let Some(k) = super::items::from_data(&e) {
                    r.items.push((e.system.name(), k));
                }
                let addr = match &e.message {
                    data::Message::Tlm(m) => Some(m.address_hex()),
                    _ => None,
                };
                tlm = Some((e.time, addr));
            } else if r.list_failed {
                tlm = Some((e.time, tlm.and_then(|t| t.1)));
            }
            continue;
        }
        if e.is_valid() {
            if let Some(p) = r.data.iter_mut().find(|p| p.system == e.system) {
                p.last_valid = Some(p.last_valid.map_or(e.time, |t| t.max(e.time)));
            }
            for k in super::items::from_data(&e).into_iter().chain(super::items::dsc_place(&e)) {
                r.items.push((e.system.name(), k));
            }
            // Test runs: the 9600 bit/s frames whole, for the scripts.
            if let (DataSystem::Packet9600, data::Message::Ax25(f)) = (e.system, &e.message) {
                if let Some(v) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                    v.push(format!("#p96;{:.3};{}", t0 + e.time, data::hex(&f.raw)));
                }
            }
            lines.push((e.time, data_line(&e)));
        } else if r.list_failed {
            lines.push((e.time, data_line(&e)));
        }
    }
    push_items(r, shared);
    // "Sistema": the system with the latest valid message, if recent.
    let shown = r
        .data
        .iter()
        .filter_map(|p| p.last_valid.filter(|t| r.t - t <= DATA_SHOWN_S).map(|t| (t, p.system)))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, s)| s);
    let mut counts_changed = false;
    for p in &mut r.data {
        let st = p.counts();
        if st != p.shown {
            p.shown = st;
            counts_changed = true;
        }
    }
    if lines.is_empty() && tlm.is_none() && !counts_changed && shown == r.data_shown {
        return;
    }
    r.data_shown = shown;
    let c = if lines.is_empty() && tlm.is_none() { String::new() } else { clock() };
    let mut rep = shared.lock();
    rep.data_shown = shown;
    for p in &r.data {
        let s = p.system;
        if let Some(dc) = rep.data.iter_mut().find(|d| d.system == s) {
            (dc.valid, dc.failed) = p.shown;
        }
    }
    for (t, text) in lines {
        if rep.events.len() >= EVENTS_KEEP {
            rep.events.pop_front();
        }
        rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
        rep.events_total += 1;
    }
    if let Some((t, addr)) = tlm {
        let (valid, failed) = r.data.iter().find(|p| p.system == DataSystem::Tlm).map_or((0, 0), |p| p.shown);
        let head = format!("{}:", DataSystem::Tlm.name());
        let mut text = format!("{head} {}", plural(valid, "message", "messages"));
        if r.list_failed && failed > 0 {
            text.push_str(&format!(", {}", plural(failed, "not decoded", "not decoded")));
        }
        text.push_str(&format!(", the last at {c}"));
        if let Some(a) = addr {
            text.push_str(&format!(" (address {a})"));
        }
        match rep.events.iter_mut().rev().find(|e| e.text.starts_with(&head)) {
            Some(e) => {
                e.text = text;
                e.clock.clone_from(&c);
            }
            // The first message, or its line scrolled out or emptied ("Svuota").
            None => {
                if rep.events.len() >= EVENTS_KEEP {
                    rep.events.pop_front();
                }
                rep.events.push_back(DigitalEvent { clock: c.clone(), t, text });
                rep.events_total += 1;
            }
        }
    }
    rep.seq += 1;
}

/// The 300 Bd telemetry heard with the tone detectors (automatic mode): its
/// messages join the data decoders' (the "Sistema" line, the counts, the
/// items, the event line). Nothing changes before the first valid message.
fn tlm_outputs(r: &mut Run, p: &mut super::tones::TonePart, shared: &DigitalShared, t0: f64) {
    let (valid, failed) = p.tlm_counts();
    if valid == 0 {
        p.tlm_out.clear();
        return;
    }
    if !r.data.iter().any(|d| d.system == DataSystem::Tlm) {
        r.data.push(DataPart { system: DataSystem::Tlm, dec: None, ext: (0, 0), last_valid: None, shown: (0, 0) });
        let mut rep = shared.lock();
        if !rep.data.iter().any(|d| d.system == DataSystem::Tlm) {
            rep.data.push(DataCount { system: DataSystem::Tlm, valid: 0, failed: 0 });
        }
    }
    if let Some(d) = r.data.iter_mut().find(|d| d.system == DataSystem::Tlm) {
        d.ext = (valid, failed);
    }
    r.data_ev.extend(p.tlm_out.drain(..).filter(|e| e.is_valid() || r.list_failed));
    data_outputs(r, shared, t0);
}

fn msg_item(from: String, to: String, text: String, note: &'static str) -> super::items::ItemKind {
    super::items::ItemKind::Message { from, to, text, note }
}

/// A TETRA short data message: a text (the quoted part), a LIP position,
/// or data that is not text (one row per sender in the window).
fn tetra_sds_item(m: &etere_dsp::tetra_pdu::Sds) -> super::items::ItemKind {
    use super::items::ItemKind;
    let (from, to) = (opt_id(m.from), opt_id(m.to));
    if m.content.starts_with("text") {
        let text = match (m.content.find(": \""), m.content.ends_with('"')) {
            (Some(i), true) if i + 3 < m.content.len() => m.content[i + 3..m.content.len() - 1].to_string(),
            _ => m.content.clone(),
        };
        return msg_item(from, to, text, "");
    }
    if m.content.starts_with("encrypted") {
        return msg_item(from, to, m.content.clone(), "");
    }
    if let Some(rest) = m.content.strip_prefix("LIP position: latitude ") {
        let mut it = rest.split(", longitude ");
        if let (Some(Ok(lat)), Some(Ok(lon))) = (it.next().map(|v| v.trim().parse::<f64>()), it.next().map(|v| v.trim().parse::<f64>())) {
            let station = if from.is_empty() { "radio TETRA".to_string() } else { format!("radio {from}") };
            return ItemKind::Position { station, lat, lon, note: String::new() };
        }
    }
    ItemKind::Data { from, to, what: m.content.clone(), raw: m.raw.clone() }
}

fn opt_id(v: Option<u32>) -> String {
    v.map(|v| v.to_string()).unwrap_or_default()
}

/// Publishes the items decoded in this block, with the tuned frequency and
/// the time; the system is the one that produced them.
fn push_items(r: &mut Run, shared: &DigitalShared) {
    if r.items.is_empty() {
        return;
    }
    let (clock, unix) = (clock(), super::items::unix_now());
    for (system, kind) in r.items.drain(..) {
        shared.items.push(super::items::DataItem { clock: clock.clone(), unix_s: unix, freq_hz: r.tuned_hz, system, kind });
    }
}

/// The event line of a data message: the decoder's text, prefixed with the
/// system name unless it already starts with it.
fn data_line(e: &DataEvent) -> String {
    let name = e.system.name();
    if e.text.starts_with(name) {
        e.text.clone()
    } else {
        format!("{name}: {}", e.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_lines_are_counted() {
        let mut f = RepeatFilter::default();
        let mut shown: Vec<(f64, String)> = Vec::new();
        let mut put = |f: &mut RepeatFilter, t: f64, l: &str| {
            let mut out = Vec::new();
            f.admit(t, l, &mut out);
            shown.extend(out.into_iter().map(|x| (t, x)));
        };
        // A failure on every superframe (0.36 s) for 5 s: shown at 0, 2.16
        // and 4.32 s, the last two with the six of the 2 s before.
        let lc = "embedded LC not decoded (bad CRC), slot 1";
        for i in 0..14 {
            put(&mut f, i as f64 * 0.36, lc);
        }
        // The call ends: the one hidden since 4.32 s is told before the
        // next different line.
        put(&mut f, 6.5, "call end, slot 1");
        // A line seen once is never counted.
        put(&mut f, 9.0, "call end, slot 1");
        put(&mut f, 9.5, "call end, slot 1");
        let mut out = Vec::new();
        f.finish(&mut out);
        shown.extend(out.into_iter().map(|x| (99.0, x)));
        let t: Vec<String> = shown.iter().map(|(t, l)| format!("{t:.2} {l}")).collect();
        assert_eq!(
            t,
            [
                "0.00 embedded LC not decoded (bad CRC), slot 1",
                "2.16 embedded LC not decoded (bad CRC), slot 1 (×6 in 2 s)",
                "4.32 embedded LC not decoded (bad CRC), slot 1 (×6 in 2 s)",
                "6.50 embedded LC not decoded (bad CRC), slot 1 (×2 in 2 s)",
                "6.50 call end, slot 1",
                "9.00 call end, slot 1",
                "99.00 call end, slot 1 (×2 in 2 s)",
            ]
        );
        // Two lines alternating, each hidden in its own 2 s.
        let mut f = RepeatFilter::default();
        let mut n = 0;
        for i in 0..10 {
            let mut out = Vec::new();
            f.admit(i as f64 * 0.5, if i % 2 == 0 { "A" } else { "B" }, &mut out);
            n += out.len();
        }
        // A at 0, B at 0.5, "A (×2 in 2 s)" at 2.0, "B (×2 in 2 s)" at 2.5
        // and the same again at 4.0 and 4.5.
        assert_eq!(n, 6);
    }

    #[test]
    fn tetra_sds_items_text_position_and_data() {
        use super::super::items::ItemKind;
        let sds = |content: &str, raw: &str| etere_dsp::tetra_pdu::Sds { kind: 4, from: Some(5012), to: Some(5001), protocol: Some(2), content: content.into(), raw: raw.into() };
        let k = tetra_sds_item(&sds("text (scheme 1): \"CIAO\"", "02 01"));
        assert_eq!(k, ItemKind::Message { from: "5012".into(), to: "5001".into(), text: "CIAO".into(), note: "" });
        let k = tetra_sds_item(&sds("LIP position: latitude 45.46420, longitude 9.19000", ""));
        assert!(matches!(k, ItemKind::Position { ref station, lat, lon, .. } if station == "radio 5012" && (lat - 45.4642).abs() < 1e-6 && (lon - 9.19).abs() < 1e-6));
        let k = tetra_sds_item(&sds("data, not text (scheme 1)", "02 01 13"));
        assert_eq!(k, ItemKind::Data { from: "5012".into(), to: "5001".into(), what: "data, not text (scheme 1)".into(), raw: "02 01 13".into() });
    }

    #[test]
    fn setting_names() {
        for s in DigitalSetting::ALL {
            assert_eq!(DigitalSetting::from_label(s.label()), Some(s));
            assert_eq!(DigitalSetting::from_key(s.key()), Some(s));
        }
        assert_eq!(DigitalSetting::from_cli("auto"), Some(DigitalSetting::Auto));
        assert_eq!(DigitalSetting::from_cli("OFF"), Some(DigitalSetting::Off));
        assert_eq!(DigitalSetting::from_cli("tetra"), Some(DigitalSetting::Tetra));
        assert_eq!(DigitalSetting::from_cli("flex"), Some(DigitalSetting::Flex));
        assert_eq!(DigitalSetting::from_cli("pager"), None);
        assert_eq!(DigitalSetting::from_cli("ACARS"), Some(DigitalSetting::Acars));
        assert_eq!(DigitalSetting::from_cli("pocsag"), Some(DigitalSetting::Pocsag));
        assert_eq!(DigitalSetting::from_label("VDL2"), Some(DigitalSetting::Vdl2));
        assert_eq!(DigitalSetting::from_cli("ais"), Some(DigitalSetting::Ais));
        assert_eq!(DigitalSetting::from_key("AIS (navi)"), Some(DigitalSetting::Ais));
        assert_eq!(DigitalSetting::from_label("AIS (ships)"), Some(DigitalSetting::Ais));
        assert_eq!(DigitalSetting::from_key("Automatico"), Some(DigitalSetting::Auto));
        for (new, old) in [("telemetry", "telemisura"), ("cw", "telegrafia"), ("rtty", "telescrivente"), ("off", "spento"), ("auto", "automatico")] {
            assert!(DigitalSetting::from_cli(new).is_some() && DigitalSetting::from_cli(new) == DigitalSetting::from_cli(old), "{new}");
        }
        assert_eq!(DigitalSetting::from_cli("dstar"), Some(DigitalSetting::Dstar));
        assert_eq!(DigitalSetting::from_label("D-STAR"), Some(DigitalSetting::Dstar));
        assert_eq!(DigitalSetting::Dstar.want(), None);
        assert!(DigitalSetting::Dstar.data_systems(438.5e6).is_empty());
        assert_eq!(DigitalSetting::from_cli("p25"), Some(DigitalSetting::P25));
        assert_eq!(DigitalSetting::from_label("P25"), Some(DigitalSetting::P25));
        assert_eq!(DigitalSetting::P25.want(), None);
        assert_eq!(DigitalSetting::from_cli("ysf"), Some(DigitalSetting::Ysf));
        assert_eq!(DigitalSetting::from_label("YSF"), Some(DigitalSetting::Ysf));
        assert_eq!(DigitalSetting::Ysf.want(), None);
        assert!(DigitalSetting::Ysf.data_systems(438.5e6).is_empty());
    }

    #[test]
    fn ysf_only_where_dstar_is() {
        use etere_dsp::Mode;
        let auto = DigitalSetting::Auto;
        for mhz in [143.9, 144.0, 145.6, 146.1, 430.0, 438.5, 446.0, 172.7, 1240.0, 1297.0, 1300.5] {
            for mode in [Mode::Nfm, Mode::Am] {
                assert_eq!(ysf_active(auto, mode, mhz * 1e6), dstar_active(auto, mode, mhz * 1e6), "{mhz}");
            }
            assert!(ysf_active(DigitalSetting::Ysf, Mode::Nfm, mhz * 1e6), "{mhz}");
            assert!(!ysf_active(DigitalSetting::Dstar, Mode::Nfm, mhz * 1e6), "{mhz}");
        }
    }

    #[test]
    fn dstar_only_on_the_amateur_bands_in_nfm() {
        use etere_dsp::Mode;
        let auto = DigitalSetting::Auto;
        for mhz in [144.0, 145.6, 430.0, 438.5, 1240.0, 1297.0] {
            assert!(dstar_active(auto, Mode::Nfm, mhz * 1e6), "{mhz}");
            assert!(!dstar_active(auto, Mode::Am, mhz * 1e6), "{mhz}");
            assert!(!dstar_active(DigitalSetting::Dmr, Mode::Nfm, mhz * 1e6), "{mhz}");
        }
        for mhz in [143.9, 146.1, 446.0, 172.7, 161.975, 1300.5] {
            assert!(!dstar_active(auto, Mode::Nfm, mhz * 1e6), "{mhz}");
            assert!(dstar_active(DigitalSetting::Dstar, Mode::Nfm, mhz * 1e6), "{mhz}");
        }
    }

    #[test]
    fn data_systems_by_frequency() {
        use DataSystem::*;
        let f = |mhz: f64| auto_data_systems(mhz * 1e6);
        assert_eq!(f(144.8), &[Aprs, Packet9600]);
        assert_eq!(f(144.0), &[Aprs, Packet9600]);
        assert_eq!(f(146.0), &[Aprs, Packet9600]);
        assert_eq!(f(432.5), &[Aprs, Packet9600]);
        assert_eq!(f(436.795), &[Aprs, Packet9600]);
        assert_eq!(f(429.9), &[Pocsag, Flex]);
        assert_eq!(DigitalSetting::Packet9600.data_systems(162.0e6), &[Packet9600]);
        assert_eq!(DigitalSetting::from_cli("packet9600"), Some(DigitalSetting::Packet9600));
        assert_eq!(DigitalSetting::from_key("Packet 9600"), Some(DigitalSetting::Packet9600));
        assert_eq!(DigitalSetting::Dsc.data_systems(6.3103e6), &[Dsc]);
        assert_eq!((DigitalSetting::from_cli("dsc"), DigitalSetting::from_label("DSC (ships)")), (Some(DigitalSetting::Dsc), Some(DigitalSetting::Dsc)));
        assert_eq!(f(131.725), &[Acars]);
        assert_eq!(f(118.0), &[Acars]);
        assert_eq!(f(136.69), &[Acars]);
        assert_eq!(f(136.975), &[Acars, Vdl2]);
        assert_eq!(f(137.0), &[Acars, Vdl2]);
        assert_eq!(f(137.1), &[Pocsag, Flex]);
        assert_eq!(f(162.525), &[Pocsag, Flex]);
        // AIS only on its two channels (+-12.5 kHz), instead of POCSAG.
        assert_eq!(f(161.975), &[Ais]);
        assert_eq!(f(162.025), &[Ais]);
        assert_eq!(f(161.9626), &[Ais]);
        assert_eq!(f(162.0374), &[Ais]);
        assert_eq!(f(161.962), &[Pocsag, Flex]);
        assert_eq!(f(162.038), &[Pocsag, Flex]);
        assert_eq!(DigitalSetting::Ais.data_systems(144.8e6), &[Ais]);
        assert_eq!(DigitalSetting::Flex.data_systems(466.075e6), &[Flex]);
        assert_eq!(DigitalSetting::Pocsag.data_systems(466.075e6), &[Pocsag]);
        assert_eq!(f(466.075), &[Pocsag, Flex]);
        assert_eq!(f(25.0), &[Pocsag, Flex]);
        assert_eq!(f(24.9), &[] as &[DataSystem]);
        assert_eq!(f(1000.1), &[] as &[DataSystem]);
        // Forced: only that decoder, on any frequency; DMR / TETRA only.
        assert_eq!(DigitalSetting::Acars.data_systems(1_200e6), &[Acars]);
        assert_eq!(DigitalSetting::Aprs.want(), None);
        assert_eq!(DigitalSetting::Dmr.data_systems(144.8e6), &[] as &[DataSystem]);
        assert_eq!(DigitalSetting::Off.data_systems(144.8e6), &[] as &[DataSystem]);
    }

    /// The channel rate of the shared DDC is inside every data decoder's
    /// accepted range, and its passband holds a 25 kHz VDL2 channel, for
    /// every sampling rate the device offers.
    #[test]
    fn channel_rate_fits_the_data_decoders() {
        for hz in crate::config::SAMPLE_RATES.into_iter().chain([15_000_000]) {
            let mhz = hz as f64 / 1e6;
            let d = Ddc::new(hz as f64, WORK_RATE, 0.0);
            let r = d.output_rate();
            assert!((50_000.0..=400_000.0).contains(&r) && r >= 24_000.0, "{mhz} MS/s -> {r}");
            // DDC passband +-0.4 * rate vs +-12.5 kHz.
            assert!(0.4 * r >= 12_500.0, "{mhz} MS/s -> {r}");
        }
    }

    #[test]
    fn untouched_audio_while_nothing_is_recognised() {
        let shared = Arc::new(DigitalShared::new());
        let mut link = DigitalLink::new(shared);
        link.set_setting(DigitalSetting::Auto);
        let iq: Vec<i8> = (0..20_000).map(|i| ((i * 7919) % 61) as i8 - 30).collect();
        let mut first = 0u64;
        for _ in 0..20 {
            link.feed(&iq, first, 2_000_000, 100_000_000, 25_000.0, 0.0, true);
            let mut a: Vec<f32> = (0..480).map(|i| (i as f32 * 0.01).sin()).collect();
            let b = a.clone();
            assert!(!link.apply_audio(&mut a, first));
            assert_eq!(a, b);
            first += 10_000;
        }
    }

    #[test]
    fn ism_tuned_activation() {
        assert!(ism_tuned_active(DigitalSetting::Auto, 433.92e6));
        assert!(ism_tuned_active(DigitalSetting::Auto, 868.3e6));
        assert!(!ism_tuned_active(DigitalSetting::Auto, 172.7e6));
        assert!(!ism_tuned_active(DigitalSetting::Auto, 435.0e6));
        assert!(!ism_tuned_active(DigitalSetting::Aprs, 433.92e6));
        assert!(!ism_tuned_active(DigitalSetting::Dmr, 868.3e6));
    }

    /// A synthetic Oregon v1 / CC1101-like frame through the real tuned
    /// path (DigitalLink at 8, 12.5 and 20 MS/s, the VFO on the device and
    /// 12 kHz off it): the header and one item.
    #[test]
    fn ism_tuned_decodes_synthetic_frames() {
        use etere_dsp::ism::{gen, synth};
        for rate in [8_000_000u32, 12_500_000, 20_000_000] {
            for (name, rf, off) in [("oregon1", 433.92e6, 0.0), ("oregon1", 433.92e6, 12e3), ("cc1101", 868.3e6, 0.0), ("cc1101", 868.3e6, -12e3)] {
                let shared = Arc::new(DigitalShared::new());
                let mut link = DigitalLink::new(shared.clone());
                link.set_setting(DigitalSetting::Auto);
                let mut rng = synth::Rng(77 + rate as u64);
                let f = gen::make(name, &mut rng).expect("generator");
                let noise = 4.0;
                // S/N in the occupied band, at least 20 kHz, as in the --ism-test tables.
                let amp = synth::amplitude_for(25.0, noise, f.bw_hz.max(20e3), rate as f64);
                let mut sc = synth::Scene::new(rate as f64, f.secs + 0.02);
                gen::place(&mut sc, &f, 0.01, 250e3, amp);
                let sig = sc.to_iq(noise, &mut rng);
                drop(sc);
                // The device sits 250 kHz above the hardware centre; the VFO
                // `off` away from it.
                let centre = (rf - 250e3) as u64;
                let offset = 250e3 - off;
                let block = 131_072usize;
                let lead = (1.0 * rate as f64) as usize; // past the 0.35 s gain set-up
                let tail = (0.3 * rate as f64) as usize;
                let mut first = 0u64;
                let mut pos = 0usize;
                let total = lead + sig.len() / 2 + tail;
                let mut iq = vec![0i8; 2 * block];
                while pos < total {
                    let n = block.min(total - pos);
                    for k in 0..n {
                        let i = pos + k;
                        let (a, b) = if i >= lead && i < lead + sig.len() / 2 {
                            (sig[2 * (i - lead)], sig[2 * (i - lead) + 1])
                        } else {
                            let (a, b) = rng.gauss();
                            ((a * noise).round() as i8, (b * noise).round() as i8)
                        };
                        iq[2 * k] = a;
                        iq[2 * k + 1] = b;
                    }
                    link.feed(&iq[..2 * n], first, rate, centre, offset, 0.0, true);
                    // Paced like a live stream: the worker keeps up.
                    for _ in 0..5_000 {
                        while let Ok(b) = link.back.try_recv() {
                            link.spare.push(b);
                        }
                        if link.spare.len() >= POOL - 1 {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    first += n as u64;
                    pos += n;
                }
                let want = if name == "oregon1" { "Oregon thermometer" } else { "data packets (CC1101)" };
                let mut got = String::new();
                for _ in 0..200 {
                    got = shared.report().sensor.clone();
                    if !got.is_empty() {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                assert_eq!(shared.dropped.load(Ordering::Relaxed), 0, "{name} at {rate}: blocks dropped");
                assert!(got.starts_with(want), "{name} at {rate} S/s, {off} Hz off: header {got:?}");
                let mut items = Vec::new();
                shared.items.since(0, &mut items);
                assert!(items.iter().any(|it| it.system == "Sensor"), "{name} at {rate}: no item");
                assert!(shared.report().events.iter().filter(|e| e.text.starts_with("Sensor · ")).count() == 1);
            }
        }
    }

    #[test]
    fn mute_fades_and_voice_plays() {
        let shared = Arc::new(DigitalShared::new());
        let mut link = DigitalLink::new(shared.clone());
        link.set_setting(DigitalSetting::Dmr);
        let iq = vec![0i8; 2_000];
        link.feed(&iq, 0, 2_000_000, 100_000_000, 0.0, 0.0, true);
        // Recognised at sample 0 of this generation.
        shared.last_valid.store(0, Ordering::Relaxed);
        shared.last_valid_gen.store(link.gen, Ordering::Relaxed);
        let mut a = vec![1.0f32; 2_000];
        link.apply_audio(&mut a, 0);
        assert!(a[0] > 0.99 && a[959] < 0.01 && a[1_999] == 0.0, "{} {} {}", a[0], a[959], a[1999]);
        // No click: steps of at most 1/960.
        assert!(a.windows(2).all(|w| (w[0] - w[1]).abs() <= 1.1 / 960.0));
        // Voice: nothing until the prebuffer is full, then continuous.
        let mut p = {
            let (p, c) = rtrb::RingBuffer::new(VOICE_CAP);
            link.voice = c;
            p
        };
        let tone: Vec<f32> = (0..PREBUFFER + 4_800).map(|i| 0.5 * (i as f32 * 0.05).sin()).collect();
        let _ = p.push_partial_slice(&tone[..PREBUFFER - 1]);
        let mut a = vec![0.3f32; 480];
        assert!(!link.apply_audio(&mut a, 1_000));
        assert!(a.iter().all(|v| *v == 0.0));
        let _ = p.push_partial_slice(&tone[PREBUFFER - 1..]);
        let mut out = Vec::new();
        for k in 0..30 {
            let mut a = vec![0.3f32; 480];
            link.apply_audio(&mut a, 2_000 + k);
            out.extend(a);
        }
        // Played from the start of the voice, ramped in, then the underrun
        // fades out: no step larger than the voice's own.
        assert!(out.windows(2).all(|w| (w[0] - w[1]).abs() < 0.03), "click");
        assert!((out[1_000] - tone[1_000]).abs() < 1e-6);
        assert_eq!(*out.last().unwrap(), 0.0);
        // After a second without a valid sync: the analogue audio is back.
        let mut a = vec![1.0f32; 2_000];
        link.apply_audio(&mut a, 2_000_000 + 1);
        assert!(a[1_999] > 0.99);
    }
    /// The hint follows the frequency it was given for: small centring
    /// moves keep it, a retune or the setting "Spento" clear it; a forced
    /// "DMR" holds it anywhere.
    #[test]
    fn hint_set_and_cleared() {
        let shared = Arc::new(DigitalShared::new());
        let mut link = DigitalLink::new(shared);
        link.set_setting(DigitalSetting::Auto);
        let iq = vec![0i8; 2_000];
        let centre = 100_000_000u64;
        link.feed(&iq, 0, 2_000_000, centre, 25_000.0, 0.0, true);
        assert!(!link.hint_active());
        link.set_dmr_hint(centre as f64 + 25_000.0);
        link.feed(&iq, 1_000, 2_000_000, centre, 25_000.0, 0.0, true);
        assert!(link.hint_active());
        // Centring: kept.
        link.feed(&iq, 2_000, 2_000_000, centre, 26_500.0, 0.0, true);
        assert!(link.hint_active());
        // Not decoding (WFM, scan): inactive but kept.
        link.feed(&iq, 3_000, 2_000_000, centre, 26_500.0, 0.0, false);
        assert!(!link.hint_active());
        link.feed(&iq, 4_000, 2_000_000, centre, 26_500.0, 0.0, true);
        assert!(link.hint_active());
        // Another channel: cleared, also when coming back.
        link.feed(&iq, 5_000, 2_000_000, centre, 50_000.0, 0.0, true);
        assert!(!link.hint_active());
        link.feed(&iq, 6_000, 2_000_000, centre, 26_500.0, 0.0, true);
        assert!(!link.hint_active());
        // "Spento" clears it.
        link.set_dmr_hint(centre as f64 + 26_500.0);
        link.set_setting(DigitalSetting::Off);
        link.set_setting(DigitalSetting::Auto);
        link.feed(&iq, 7_000, 2_000_000, centre, 26_500.0, 0.0, true);
        assert!(!link.hint_active());
        // Forced DMR: always.
        link.set_setting(DigitalSetting::Dmr);
        link.feed(&iq, 8_000, 2_000_000, centre, 300_000.0, 0.0, true);
        assert!(link.hint_active());
        // DMR proven on the channel gives the hint (kept in Automatico).
        link.set_setting(DigitalSetting::Auto);
        link.feed(&iq, 9_000, 2_000_000, centre, 300_000.0, 0.0, true);
        assert!(!link.hint_active());
        link.shared.dmr_gen.store(link.gen, Ordering::Relaxed);
        link.feed(&iq, 10_000, 2_000_000, centre, 300_000.0, 0.0, true);
        assert!(link.hint_active());
    }

    /// DMR recognised on a frequency is remembered: arriving there again
    /// (any way of tuning) applies the hint from the first sample, also
    /// with the squelch already open; other channels stay untouched.
    #[test]
    fn remembered_dmr_frequency_hints_from_the_first_sample() {
        let shared = Arc::new(DigitalShared::new());
        let mut link = DigitalLink::new(shared.clone());
        link.set_setting(DigitalSetting::Auto);
        let iq = vec![0i8; 2_000];
        let centre = 100_000_000u64;
        let sq_open = |level| SquelchBlock { on: true, open_at_start: true, events: &[], level_db: level };
        link.feed(&iq, 0, 2_000_000, centre, 25_000.0, 0.0, true);
        assert!(!link.hint_active());
        // DMR proven here.
        shared.dmr_gen.store(link.gen, Ordering::Relaxed);
        link.feed(&iq, 1_000, 2_000_000, centre, 25_000.0, 0.0, true);
        assert!(link.hint_active());
        assert_eq!(shared.memory.find(centre as f64 + 25_500.0), Some(Recognised::Dmr));
        // An analogue channel: not touched.
        link.feed(&iq, 2_000, 2_000_000, centre, 80_000.0, 0.0, true);
        assert!(!link.hint_active());
        for k in 0..20 {
            let mut a = vec![0.5f32; 48];
            link.apply_hint(&mut a, 2_000 + k * 1_000, 1_000, sq_open(-40.0));
            if k > 2 {
                assert!(a.iter().all(|&v| v == 0.5), "analogue channel touched");
            }
        }
        // Back (2 kHz off the remembered one): muted from the first sample.
        link.feed(&iq, 30_000, 2_000_000, centre, 27_000.0, 0.0, true);
        assert!(link.hint_active());
        let mut a = vec![0.5f32; 48];
        link.apply_hint(&mut a, 30_000, 1_000, sq_open(-40.0));
        assert!(a.iter().all(|&v| v == 0.0), "{a:?}");
        // No sync within the arrival's wait (a voice superframe and more):
        // released, as before.
        let mut out = Vec::new();
        for k in 1..1_000u64 {
            let mut a = vec![0.5f32; 48];
            link.apply_hint(&mut a, 30_000 + k * 1_000, 1_000, sq_open(-40.0));
            out.push(a[47]);
        }
        let wait_blocks = (HINT_ARRIVAL_WAIT_S * 2_000_000.0 / 1_000.0) as usize;
        assert!(out[..wait_blocks - 2].iter().all(|&v| v == 0.0));
        assert!(*out.last().unwrap() == 0.5, "not released");
        // Arriving with the squelch closed (reset by the retune), opening
        // 10 ms later: the wait still runs from the arrival, not 120 ms.
        link.feed(&iq, 2_000_000, 2_000_000, centre, 80_000.0, 0.0, true);
        link.feed(&iq, 2_001_000, 2_000_000, centre, 25_000.0, 0.0, true);
        let closed = SquelchBlock { on: true, open_at_start: false, events: &[], level_db: -90.0 };
        let mut out = Vec::new();
        for k in 1..1_000u64 {
            let mut a = vec![0.5f32; 48];
            let first = 2_001_000 + k * 1_000;
            let opening = [(first + 500, true)];
            let sq = match k {
                ..=19 => closed,
                20 => SquelchBlock { events: &opening, ..closed },
                _ => sq_open(-40.0),
            };
            link.apply_hint(&mut a, first, 1_000, sq);
            out.push(a[47]);
        }
        assert!(out[..wait_blocks - 2].iter().all(|&v| v == 0.0), "released before the arrival's wait");
        assert!(*out.last().unwrap() == 0.5, "not released");
        // A memory of its own per DigitalShared::new (tests); the window's
        // engines share the session's.
        assert_eq!(DigitalShared::new().memory.find(centre as f64 + 25_000.0), None);
    }

    /// The channel gate: noise alone never counts as occupied; a carrier
    /// 3 dB over the noise in a 12.5 kHz channel does from its first block
    /// and for as long as it lasts; the pre-roll keeps at most 150 ms.
    #[test]
    fn channel_gate_on_carrier_off_on_noise() {
        let rate = 2_000_000.0;
        let mut ddc = Ddc::new(rate, WORK_RATE, 0.0);
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut u = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let sigma = 12.0;
        // Carrier power for `snr` dB over the noise in 12.5 kHz.
        let amp = |snr: f64| (2.0 * sigma * sigma * 12_500.0 / rate * 10f64.powf(snr / 10.0)).sqrt();
        let n = 32_768usize;
        let mut gate = ChanGate::new();
        let mut ph = 0.0f64;
        let mut block = |carrier: Option<f64>, gate: &mut ChanGate| {
            let mut iq = Vec::with_capacity(2 * n);
            for _ in 0..n {
                let (a, b) = (u(), u());
                let r = (-2.0 * a.ln()).sqrt() * sigma;
                let (mut i, mut q) = (r * (2.0 * std::f64::consts::PI * b).cos(), r * (2.0 * std::f64::consts::PI * b).sin());
                if let Some(snr) = carrier {
                    ph += 2.0 * std::f64::consts::PI * 1_500.0 / rate;
                    i += amp(snr) * ph.cos();
                    q += amp(snr) * ph.sin();
                }
                iq.push(i.round().clamp(-127.0, 127.0) as i8);
                iq.push(q.round().clamp(-127.0, 127.0) as i8);
            }
            let mut out = Vec::new();
            ddc.process(&iq, &mut out);
            let dur = out.len() as f64 / ddc.output_rate();
            let on = gate.update(&out, rate, ddc.output_rate(), false, dur);
            if !on {
                gate.keep(&out, 0, n as u64, dur, (false, false, false, false));
            }
            on
        };
        // Until the noise ratio is measured every block counts as occupied.
        assert!(gate.update(&[], rate, WORK_RATE, false, 0.0));
        while gate.cal.load(Ordering::Relaxed) == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let noise_on = (0..120).filter(|_| block(None, &mut gate)).count();
        assert_eq!(noise_on, 0, "noise alone counted as occupied");
        assert!(gate.kept_s <= GATE_PREROLL_S + 0.02, "pre-roll {:.3} s", gate.kept_s);
        let carrier_on = (0..120).filter(|_| block(Some(3.0), &mut gate)).count();
        assert_eq!(carrier_on, 120, "carrier at 3 dB missed");
    }

    /// The channel gate behind the shared front end (slice, decimator) at
    /// 12.5 MS/s: the channel comes at 86.8 kS/s instead of the DDC's
    /// 72.7, the narrow statistic of noise is lower there, and a gate
    /// calibrated on the DDC counted noise as occupied. Calibrated on the
    /// same front end, noise alone stays closed and a 3 dB carrier opens it.
    #[test]
    fn channel_gate_behind_the_shared_front_end() {
        let rate = 12_500_000.0;
        let (wd, nd) = ChanGate::noise_ratio(rate, false);
        let (ws, ns) = ChanGate::noise_ratio(rate, true);
        eprintln!("noise ratios at 12.5 MS/s: DDC wide {wd:.4} narrow {nd:.4}; slice wide {ws:.4} narrow {ns:.4}");
        // The two front ends differ by more than the gate's drop.
        assert!(ns < nd * 10f32.powf(-NARROW_DROP_DB / 10.0), "narrow {ns} {nd} (wide {ws} {wd})");
        let mut slice = Ddc::new(rate, ism_tuned::SLICE_RATE, 0.0);
        let mut decim = Decim::new(slice.output_rate(), WORK_RATE);
        let chan_rate = decim.output_rate();
        let mut seed = 0x0DDC_0FFE_E123_4567u64;
        let mut u = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let sigma = 12.0;
        let amp = |snr: f64| (2.0 * sigma * sigma * 12_500.0 / rate * 10f64.powf(snr / 10.0)).sqrt();
        let n = 131_072usize;
        let mut ph = 0.0f64;
        let mut gate = ChanGate::new();
        let (mut mid, mut out) = (Vec::new(), Vec::new());
        let mut block = |carrier: Option<f64>, gate: &mut ChanGate| {
            let mut iq = Vec::with_capacity(2 * n);
            for _ in 0..n {
                let (a, b) = (u(), u());
                let r = (-2.0 * a.ln()).sqrt() * sigma;
                let (mut i, mut q) = (r * (2.0 * std::f64::consts::PI * b).cos(), r * (2.0 * std::f64::consts::PI * b).sin());
                if let Some(snr) = carrier {
                    ph += 2.0 * std::f64::consts::PI * 1_500.0 / rate;
                    i += amp(snr) * ph.cos();
                    q += amp(snr) * ph.sin();
                }
                iq.push(i.round().clamp(-127.0, 127.0) as i8);
                iq.push(q.round().clamp(-127.0, 127.0) as i8);
            }
            mid.clear();
            out.clear();
            slice.process(&iq, &mut mid);
            decim.process(&mid, &mut out);
            gate.update(&out, rate, chan_rate, true, out.len() as f64 / chan_rate)
        };
        assert!(gate.update(&[], rate, chan_rate, true, 0.0));
        while gate.cal.load(Ordering::Relaxed) == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // The first blocks fill the filters.
        for _ in 0..4 {
            block(None, &mut gate);
        }
        let noise_on = (0..60).filter(|_| block(None, &mut gate)).count();
        assert_eq!(noise_on, 0, "noise alone counted as occupied");
        let carrier_on = (0..60).filter(|_| block(Some(3.0), &mut gate)).count();
        assert_eq!(carrier_on, 60, "carrier at 3 dB missed");
    }

    /// The first transmission after a silence, through the real worker with
    /// the channel gate: a DMR mobile starting after 3 s of noise is decoded
    /// exactly as by a decoder that sees every sample (same voice frames and
    /// events), while the noise before it is not decoded.
    #[test]
    fn first_burst_after_silence_is_decoded() {
        use etere_dsp::synth::{generate_mixture, Fsk4Frames, Fsk4Spec, Part};
        let fs = 2_000_000.0;
        let off = 25_000.0;
        let noise = 0.08;
        let silence = vec![generate_mixture(fs, &[], noise, 3, 6_000_000)];
        // 20 dB over the noise in 12.5 kHz, 1.2 s, then noise again.
        let p = 100.0 * 2.0 * noise * noise * 12_500.0 / fs;
        let burst = generate_mixture(fs, &[Part::Fsk4(Fsk4Spec::new(fs, off, p, Fsk4Frames::DmrMs { cc: 3 }, 5))], noise, 4, 2_400_000);
        let tail = generate_mixture(fs, &[], noise, 6, 2_000_000);
        let iq: Vec<i8> = silence.into_iter().flatten().chain(burst).chain(tail).collect();
        // Reference: every sample to a decoder.
        let mut ddc = Ddc::new(fs, WORK_RATE, off);
        let mut ch = Vec::new();
        ddc.process(&iq, &mut ch);
        let mut dec = DigitalDecoder::new(ddc.output_rate(), Want::Auto);
        let mut out = Vec::new();
        for c in ch.chunks(1_000) {
            dec.process(c, &mut out);
        }
        let want = dec.counts();
        assert!(want.dmr_voice_frames > 0, "reference decoded nothing");
        // The worker, fed like the DSP thread does.
        let shared = Arc::new(DigitalShared::new());
        let mut link = DigitalLink::new(shared.clone());
        link.set_setting(DigitalSetting::Auto);
        let mut first = 0u64;
        for c in iq.chunks(32_768) {
            link.feed(c, first, fs as u32, 100_000_000, off, 0.0, true);
            first += c.len() as u64 / 2;
            // Real time (a block lasts 8.2 ms), as the DSP thread feeds it:
            // faster than that the worker may fall behind and drop blocks
            // when the other tests keep every core busy.
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        assert_eq!(shared.dropped.load(Ordering::Relaxed), 0);
        let rep = shared.report();
        assert_eq!(rep.counts.dmr_voice_frames, want.dmr_voice_frames, "voice frames");
        let gated = shared.gated_us.load(Ordering::Relaxed) as f64 / 1e6;
        // 3 s of noise before and 1 s after; the first blocks are decoded
        // while the noise ratio is being measured.
        assert!(gated > 2.5, "noise not gated: {gated:.2} s");
    }

    /// Test signals for the gate through the real worker.
    mod sig {
        use super::*;

        pub struct Rng(pub u64);
        impl Rng {
            pub fn u(&mut self) -> f64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            }
            pub fn gauss(&mut self) -> f64 {
                let (a, b) = (self.u(), self.u());
                (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
            }
        }

        fn crc_x25(b: &[u8]) -> u16 {
            let mut c = 0xFFFFu16;
            for &x in b {
                c ^= x as u16;
                for _ in 0..8 {
                    c = if c & 1 != 0 { (c >> 1) ^ 0x8408 } else { c >> 1 };
                }
            }
            !c
        }

        fn addr(call: &str, ssid: u8, last: bool) -> [u8; 7] {
            let mut a = [b' ' << 1; 7];
            for (i, c) in call.bytes().enumerate() {
                a[i] = c << 1;
            }
            a[6] = 0x60 | (ssid << 1) | last as u8;
            a
        }

        /// HDLC bits (flags, then the AX.25 UI frame with its FCS, stuffed).
        pub fn aprs_bits(info: &str, flags: usize) -> Vec<u8> {
            let mut f = Vec::new();
            f.extend(addr("APRS", 0, false));
            f.extend(addr("IU2ABC", 9, true));
            f.extend([0x03, 0xF0]);
            f.extend(info.bytes());
            let c = crc_x25(&f);
            f.extend([c as u8, (c >> 8) as u8]);
            let flag = |v: &mut Vec<u8>| v.extend((0..8).map(|i| (0x7Eu8 >> i) & 1));
            let mut bits = Vec::new();
            for _ in 0..flags {
                flag(&mut bits);
            }
            let mut ones = 0;
            for byte in f {
                for i in 0..8 {
                    let b = (byte >> i) & 1;
                    bits.push(b);
                    ones = if b == 1 { ones + 1 } else { 0 };
                    if ones == 5 {
                        bits.push(0);
                        ones = 0;
                    }
                }
            }
            for _ in 0..2 {
                flag(&mut bits);
            }
            bits
        }

        /// Adds AFSK 1200 (NRZI, 1200/2200 Hz, 3 kHz deviation) on an FM
        /// carrier of amplitude `amp` (counts) at `off` Hz, from sample `at`.
        pub fn add_afsk(x: &mut [f64], fs: f64, off: f64, amp: f64, bits: &[u8], at: usize) {
            let spb = fs / 1200.0;
            let (mut tone, mut ph, mut mark) = (0.0f64, 0.0f64, true);
            for (i, &b) in bits.iter().enumerate() {
                if b == 0 {
                    mark = !mark;
                }
                let f = if mark { 1200.0 } else { 2200.0 };
                for k in (i as f64 * spb) as usize..((i + 1) as f64 * spb) as usize {
                    if 2 * (at + k) + 1 >= x.len() {
                        return;
                    }
                    tone += 2.0 * std::f64::consts::PI * f / fs;
                    ph += 2.0 * std::f64::consts::PI * (off + 3000.0 * tone.sin()) / fs;
                    x[2 * (at + k)] += amp * ph.cos();
                    x[2 * (at + k) + 1] += amp * ph.sin();
                }
            }
        }

        /// Gaussian noise of `sigma` counts per component, `n` samples.
        pub fn noise(n: usize, sigma: f64, rng: &mut Rng) -> Vec<f64> {
            (0..2 * n).map(|_| sigma * rng.gauss()).collect()
        }

        /// Carrier amplitude (counts) for `snr` dB over noise of `sigma` in 12.5 kHz.
        pub fn amp(snr: f64, sigma: f64, fs: f64) -> f64 {
            (2.0 * sigma * sigma * 12_500.0 / fs * 10f64.powf(snr / 10.0)).sqrt()
        }

        pub fn to_i8(x: &[f64]) -> Vec<i8> {
            x.iter().map(|v| v.round().clamp(-127.0, 127.0) as i8).collect()
        }

        /// Feeds `iq` to a worker like the DSP thread does (blocks of
        /// `block` samples); returns the report and the seconds not decoded.
        pub fn run(iq: &[i8], fs: f64, off: f64, setting: DigitalSetting, gated: bool, block: usize) -> (DigitalReport, f64) {
            let shared = Arc::new(DigitalShared::new());
            shared.no_chan_gate.store(!gated, Ordering::Relaxed);
            let mut link = DigitalLink::new(shared.clone());
            link.set_setting(setting);
            // The noise ratios measured before the signal (repeatable runs).
            link.feed(&iq[..2 * block], 0, fs as u32, 100_000_000, off, 0.0, true);
            std::thread::sleep(std::time::Duration::from_millis(400));
            let mut first = block as u64;
            for c in iq[2 * block..].chunks(2 * block) {
                link.feed(c, first, fs as u32, 100_000_000, off, 0.0, true);
                first += c.len() as u64 / 2;
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            std::thread::sleep(std::time::Duration::from_millis(600));
            assert_eq!(shared.dropped.load(Ordering::Relaxed), 0, "blocks dropped");
            (shared.report(), shared.gated_us.load(Ordering::Relaxed) as f64 / 1e6)
        }

        pub fn aprs_valid(r: &DigitalReport) -> u64 {
            r.data.iter().filter(|d| d.system == DataSystem::Aprs).map(|d| d.valid).sum()
        }
    }

    /// Weak signals (APRS bursts after silence, DMR mobile): at the lowest
    /// S/N at which the ungated worker decodes, and 2 dB above, the gated
    /// one decodes the same.
    #[test]
    fn weak_signals_decoded_as_without_gate() {
        let fs = 2_000_000.0;
        let off = 25_000.0;
        let sigma = 10.0;
        let block = 32_768usize;
        // APRS: three bursts after 2 s of silence each.
        let aprs = |snr: f64| {
            let mut rng = sig::Rng(77);
            let len = (26.0 * fs) as usize;
            let mut x = sig::noise(len, sigma, &mut rng);
            for (k, at) in (0..10).map(|k| 1.3 + 2.4 * k as f64 + 0.37 * (k % 3) as f64).enumerate() {
                let bits = sig::aprs_bits(&format!("!4527.00N/00911.00E-Etere test {k}"), 20);
                sig::add_afsk(&mut x, fs, off, sig::amp(snr, sigma, fs), &bits, (at * fs) as usize);
            }
            sig::to_i8(&x)
        };
        let mut lowest = None;
        for snr in [6.0, 8.0, 10.0, 12.0] {
            let (r, _) = sig::run(&aprs(snr), fs, off, DigitalSetting::Aprs, false, block);
            if sig::aprs_valid(&r) > 0 {
                lowest = Some(snr);
                break;
            }
        }
        let lowest = lowest.expect("APRS never decoded");
        for snr in [lowest, lowest + 2.0] {
            let iq = aprs(snr);
            let (u, _) = sig::run(&iq, fs, off, DigitalSetting::Aprs, false, block);
            let (g, gated) = sig::run(&iq, fs, off, DigitalSetting::Aprs, true, block);
            println!("APRS {snr} dB: without gate {}, with gate {} (not decoded {gated:.1} s)", sig::aprs_valid(&u), sig::aprs_valid(&g));
            assert_eq!(sig::aprs_valid(&g), sig::aprs_valid(&u), "APRS {snr} dB");
            assert!(gated > 3.0, "APRS {snr} dB: gated {gated:.1} s");
        }
        // DMR mobile, 1.2 s after 3 s of noise.
        let dmr = |snr: f64| {
            use etere_dsp::synth::{generate_mixture, Fsk4Frames, Fsk4Spec, Part};
            let noise = 0.08;
            let p = 10f64.powf(snr / 10.0) * 2.0 * noise * noise * 12_500.0 / fs;
            let a = generate_mixture(fs, &[], noise, 3, 6_000_000);
            let b = generate_mixture(fs, &[Part::Fsk4(Fsk4Spec::new(fs, off, p, Fsk4Frames::DmrMs { cc: 3 }, 5))], noise, 4, 2_400_000);
            let c = generate_mixture(fs, &[], noise, 6, 2_000_000);
            a.into_iter().chain(b).chain(c).collect::<Vec<i8>>()
        };
        let mut lowest = None;
        for snr in [6.0, 8.0, 10.0, 12.0, 15.0] {
            let (r, _) = sig::run(&dmr(snr), fs, off, DigitalSetting::Auto, false, block);
            if r.counts.dmr_voice_frames > 0 {
                lowest = Some(snr);
                break;
            }
        }
        let lowest = lowest.expect("DMR never decoded");
        for snr in [lowest, lowest + 2.0] {
            let iq = dmr(snr);
            let (u, _) = sig::run(&iq, fs, off, DigitalSetting::Auto, false, block);
            let (g, gated) = sig::run(&iq, fs, off, DigitalSetting::Auto, true, block);
            println!("DMR {snr} dB: without gate {}, with gate {} frames (not decoded {gated:.1} s)", u.counts.dmr_voice_frames, g.counts.dmr_voice_frames);
            assert_eq!(g.counts.dmr_voice_frames, u.counts.dmr_voice_frames, "DMR {snr} dB");
            assert!(gated > 2.0, "DMR {snr} dB: gated {gated:.1} s");
        }
    }

    /// The pre-roll: an APRS burst with a one-flag preamble starting at 90 %
    /// of a block (10 dB): the block where it starts does not open the gate,
    /// the next one does; the burst is decoded only because the blocks
    /// before are replayed (with the pre-roll set to 0 it is lost:
    /// `preroll_scan`).
    #[test]
    fn preroll_replays_the_start_of_a_burst() {
        let fs = 2_000_000.0;
        let off = 25_000.0;
        let sigma = 10.0;
        let block = 32_768usize;
        let mut rng = sig::Rng(91);
        let mut x = sig::noise((3.0 * fs) as usize, sigma, &mut rng);
        let at = 60 * block + (block as f64 * 0.9) as usize;
        sig::add_afsk(&mut x, fs, off, sig::amp(10.0, sigma, fs), &sig::aprs_bits("!4527.00N/00911.00E-Etere preambolo", 1), at);
        let iq = sig::to_i8(&x);
        let (u, _) = sig::run(&iq, fs, off, DigitalSetting::Aprs, false, block);
        assert_eq!(sig::aprs_valid(&u), 1, "not decoded even without the gate");
        let (g, gated) = sig::run(&iq, fs, off, DigitalSetting::Aprs, true, block);
        assert!(gated > 0.8, "gated {gated:.1} s");
        assert_eq!(sig::aprs_valid(&g), 1, "burst lost with the gate");
    }

    /// Experiment (ignored): one APRS burst, by S/N, preamble flags and
    /// where in a block it starts; ungated against gated.
    #[test]
    #[ignore]
    fn preroll_scan() {
        let fs = 2_000_000.0;
        let off = 25_000.0;
        let sigma = 10.0;
        let block = 32_768usize;
        for snr in [8.0, 10.0, 14.0] {
            for flags in [1usize, 2] {
                for frac in [0.80, 0.90, 0.96] {
                    let mut rng = sig::Rng(91);
                    let mut x = sig::noise((3.0 * fs) as usize, sigma, &mut rng);
                    let at = 60 * block + (block as f64 * frac) as usize;
                    sig::add_afsk(&mut x, fs, off, sig::amp(snr, sigma, fs), &sig::aprs_bits("!4527.00N/00911.00E-Etere preambolo", flags), at);
                    let iq = sig::to_i8(&x);
                    let (u, _) = sig::run(&iq, fs, off, DigitalSetting::Aprs, false, block);
                    let (g, _) = sig::run(&iq, fs, off, DigitalSetting::Aprs, true, block);
                    println!("pre-roll trial {GATE_PREROLL_S} s: {snr} dB, {flags} flags, start at {frac} of the block: without gate {}, with gate {}", sig::aprs_valid(&u), sig::aprs_valid(&g));
                }
            }
        }
    }

    /// Measurement (ignored, slow): the share of time the gate decodes on
    /// noise alone (10 minutes at 2 MS/s, 5 at 4 MS/s), with the lowest
    /// values of the two statistics. Run with --ignored --nocapture.
    #[test]
    #[ignore]
    fn gate_open_fraction_on_noise() {
        for (fs, secs) in [(2_000_000.0, 600.0), (4_000_000.0, 300.0)] {
            let mut ddc = Ddc::new(fs, WORK_RATE, 0.0);
            let rate = ddc.output_rate();
            let mut gate = ChanGate::new();
            assert!(gate.update(&[], fs, rate, false, 0.0));
            while gate.cal.load(Ordering::Relaxed) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let v = gate.cal.load(Ordering::Relaxed);
            let (wb, nb) = (f32::from_bits((v >> 32) as u32), f32::from_bits(v as u32));
            let mut rng = sig::Rng(0xDEAD_BEEF_1234_5678);
            // A table of Gaussian values (8-bit noise of 20 counts), each
            // sample drawn from it at random: fast enough for minutes.
            let table: Vec<i8> = (0..1 << 16).map(|_| (20.0 * rng.gauss()).round().clamp(-127.0, 127.0) as i8).collect();
            let block = 65_536usize;
            let mut iq = vec![0i8; block];
            let mut st = 0x1234_5678_9ABC_DEF1u64;
            let mut ch = Vec::new();
            let (mut on, mut n, mut wmin, mut nmin) = (0usize, 0usize, f32::INFINITY, f32::INFINITY);
            let (mut wv, mut nv) = (Vec::new(), Vec::new());
            let mut done = 0.0;
            while done < secs {
                for v in iq.iter_mut() {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    *v = table[(st >> 48) as usize];
                }
                ch.clear();
                ddc.process(&iq, &mut ch);
                let dur = ch.len() as f64 / rate;
                let prev = gate.prev;
                if gate.update(&ch, fs, rate, false, dur) {
                    on += 1;
                }
                if done > 1.0 {
                    let (w, x) = (10.0 * (ChanGate::ratio(&ch, prev) / wb).log10(), 10.0 * ((gate.nd / gate.np) as f32 / nb).log10());
                    wmin = wmin.min(w);
                    nmin = nmin.min(x);
                    wv.push(w);
                    nv.push(x);
                }
                n += 1;
                done += block as f64 / 2.0 / fs;
            }
            wv.sort_by(|a, b| a.total_cmp(b));
            nv.sort_by(|a, b| a.total_cmp(b));
            println!(
                "noise {} MS/s, {secs} s: decoders on {:.3} % of the blocks; against the noise measured at start: wide median {:+.2} dB, minimum {:+.2}; narrow median {:+.2} dB, minimum {:+.2} (thresholds -{GATE_DROP_DB} and -{NARROW_DROP_DB} dB)",
                fs / 1e6,
                100.0 * on as f64 / n as f64,
                wv[wv.len() / 2] - GATE_DROP_DB,
                wmin - GATE_DROP_DB,
                nv[nv.len() / 2] - NARROW_DROP_DB,
                nmin - NARROW_DROP_DB
            );
        }
    }

    /// Measurement (ignored; needs the reference recordings): a real DMR
    /// and TETRA channel with white noise added, ungated decoder against the
    /// two statistics of the gate (dB under their noise-alone values, per
    /// block: median and 10th percentile) and the share of blocks the gate
    /// would decode. Run with --ignored --nocapture.
    #[test]
    #[ignore]
    fn gate_statistics_on_real_channels() {
        let cases = [
            (concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/vhf_172.8_2M.iq"), 2_000_000.0, -82_410.0, "DMR 172.71759"),
            (concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/uhf_462.0_4M.iq"), 4_000_000.0, -1_175_000.0, "TETRA 460.825"),
        ];
        for (file, fs, off, name) in cases {
            let Ok(raw) = std::fs::read(file) else {
                println!("{file}: missing");
                continue;
            };
            let secs = 30.0;
            let raw = &raw[..((secs * fs) as usize * 2).min(raw.len())];
            for add in [0.0f64, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 16.0, 22.0] {
                let mut seed = 0x9E37_79B9_7F4A_7C15u64;
                let mut gauss = move || {
                    let mut u = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
                    };
                    let (a, b) = (u(), u());
                    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
                };
                let mut ddc = Ddc::new(fs, WORK_RATE, off);
                let rate = ddc.output_rate();
                let mut gate = ChanGate::new();
                assert!(gate.update(&[], fs, rate, false, 0.0));
                while gate.cal.load(Ordering::Relaxed) == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let v = gate.cal.load(Ordering::Relaxed);
                let (w0, n0) = (f32::from_bits((v >> 32) as u32) * 10f32.powf(GATE_DROP_DB / 10.0), f32::from_bits(v as u32) * 10f32.powf(NARROW_DROP_DB / 10.0));
                let mut dec = DigitalDecoder::new(rate, Want::Auto);
                let mut out = Vec::new();
                let mut outputs = 0usize;
                let (mut wide, mut narrow, mut on) = (Vec::new(), Vec::new(), 0usize);
                let mut iq = vec![0i8; 65_536];
                let mut ch = Vec::new();
                for c in raw.chunks(65_536) {
                    for (o, &x) in iq.iter_mut().zip(c) {
                        *o = (x as i8 as f64 + add * gauss()).round().clamp(-127.0, 127.0) as i8;
                    }
                    ch.clear();
                    ddc.process(&iq[..c.len()], &mut ch);
                    let prev = gate.prev;
                    let dur = ch.len() as f64 / rate;
                    if gate.update(&ch, fs, rate, false, dur) {
                        on += 1;
                    }
                    wide.push(10.0 * (ChanGate::ratio(&ch, prev) / w0).log10());
                    narrow.push(10.0 * ((gate.nd / gate.np) as f32 / n0).log10());
                    dec.process(&ch, &mut out);
                    outputs += out.len();
                    out.clear();
                }
                let q = |v: &mut Vec<f32>, f: f64| {
                    v.sort_by(|a, b| a.total_cmp(b));
                    v[((v.len() - 1) as f64 * f) as usize]
                };
                let n = wide.len();
                println!(
                    "{name}, added noise {add:4.1}: decoder {:?}, outputs {outputs}, {:?} | wide median {:+.2} dB, 90% {:+.2} | narrow median {:+.2} dB, 90% {:+.2} | on {:.1} %",
                    dec.active(),
                    dec.counts(),
                    q(&mut wide, 0.5),
                    q(&mut wide, 0.9),
                    q(&mut narrow, 0.5),
                    q(&mut narrow, 0.9),
                    100.0 * on as f64 / n as f64
                );
            }
        }
    }

    /// The NXDN header: a call shows 2 s after its last frame; an idle
    /// transmission keeps its text with the age for 200 s; DMR in between
    /// ends it, and it does not come back until the next idle transmission.
    #[test]
    fn nxdn_header_rule() {
        let mut h = NxHead::default();
        let text = |v: (bool, String, String)| if v.0 { format!("{} · {}", v.1, v.2) } else { "-".to_string() };
        for k in 0..21 {
            h.good_frame(k as f64 * 0.08);
        }
        h.call = "repeater idle".into();
        assert_eq!(text(h.view(1.0)), "repeater idle · ");
        h.idle_end(1.7);
        assert_eq!(text(h.view(1.8)), "repeater idle · last signal 0 s ago");
        assert_eq!(text(h.view(40.7)), "repeater idle · last signal 39 s ago");
        assert_eq!(text(h.view(101.7)), "repeater idle · last signal 1 min ago");
        assert_eq!(text(h.view(201.6)), "repeater idle · last signal 3 min ago");
        assert_eq!(text(h.view(201.8)), "-");
        // Again, with DMR on the channel in between.
        h.good_frame(300.0);
        h.idle_end(301.7);
        assert_eq!(text(h.view(330.0)), "repeater idle · last signal 28 s ago");
        h.other_system();
        assert_eq!(text(h.view(331.0)), "-");
        assert_eq!(text(h.view(380.0)), "-");
        // A call: shown while it lasts and 2 s after, nothing kept.
        h.good_frame(390.0);
        h.call = "group 55 from 1001".into();
        h.state = "clear".into();
        h.good_frame(393.0);
        assert_eq!(text(h.view(394.9)), "group 55 from 1001 · clear");
        assert_eq!(text(h.view(395.1)), "-");
    }

    #[test]
    fn freq_memory_replaces_and_wraps() {
        let m = FreqMemory::new();
        m.remember(172_717_590.0, Recognised::Dmr);
        m.remember(172_718_500.0, Recognised::Tetra);
        assert_eq!(m.find(172_717_000.0), Some(Recognised::Tetra));
        assert_eq!(m.find(172_722_000.0), None);
        for k in 0..(MEMORY_SLOTS as u64 + 5) {
            m.remember(400_000_000.0 + k as f64 * 25_000.0, Recognised::Dmr);
        }
        assert_eq!(m.find(400_000_000.0 + (MEMORY_SLOTS as f64 + 4.0) * 25_000.0), Some(Recognised::Dmr));
        // NXDN once seen stays known when DMR is recognised there later.
        let m = FreqMemory::new();
        m.remember(172_761_200.0, Recognised::Dmr);
        assert!(!m.nxdn_seen(172_761_200.0));
        m.remember(172_761_250.0, Recognised::Nxdn);
        m.remember(172_761_200.0, Recognised::Dmr);
        assert_eq!(m.find(172_761_200.0), Some(Recognised::Dmr));
        assert!(m.nxdn_seen(172_761_000.0));
    }

    /// The analogue audio on a TETRA carrier: paused from the click on a
    /// TETRA row and while TETRA syncs come, with or without the squelch;
    /// released 2 s after the last sync, by a retune or by "Spento".
    #[cfg(feature = "tetra-voice")]
    #[test]
    fn tetra_pause_follows_the_carrier() {
        let shared = Arc::new(DigitalShared::new());
        let mut link = DigitalLink::new(shared.clone());
        link.set_setting(DigitalSetting::Auto);
        let rate = 2_000_000u64;
        let iq = vec![0i8; 2_000];
        let centre = 100_000_000u64;
        let audio = |link: &mut DigitalLink, first: u64| {
            let mut a = vec![1.0f32; 2_000];
            link.apply_audio(&mut a, first);
            (a[1_999], shared.tetra.paused.load(Ordering::Relaxed))
        };
        link.feed(&iq, 0, rate as u32, centre, 25_000.0, 0.0, true);
        assert_eq!(audio(&mut link, 0), (1.0, false));
        // Click on a TETRA row: paused from the next block.
        link.set_tetra_hint(centre as f64 + 25_000.0);
        link.feed(&iq, 1_000, rate as u32, centre, 25_000.0, 0.0, true);
        assert_eq!(audio(&mut link, 1_000), (0.0, true));
        // No TETRA for 2 s after the click: released.
        let t = 1_000 + 2 * rate + 10;
        link.feed(&iq, t, rate as u32, centre, 25_000.0, 0.0, true);
        assert!(!audio(&mut link, t).1);
        // A valid TETRA sync: paused again for 2 s after it.
        shared.tetra.valid.store(t, Ordering::Relaxed);
        shared.tetra.valid_gen.store(link.gen, Ordering::Relaxed);
        let u = t + rate;
        link.feed(&iq, u, rate as u32, centre, 25_000.0, 0.0, true);
        assert!(audio(&mut link, u).1);
        let u = t + 2 * rate + 1;
        link.feed(&iq, u, rate as u32, centre, 25_000.0, 0.0, true);
        assert!(!audio(&mut link, u).1);
        // A retune drops the click and the syncs of the old channel.
        link.set_tetra_hint(centre as f64 + 25_000.0);
        link.feed(&iq, u + 1_000, rate as u32, centre, 25_000.0, 0.0, true);
        assert!(audio(&mut link, u + 1_000).1);
        link.feed(&iq, u + 2_000, rate as u32, centre, 60_000.0, 0.0, true);
        assert!(!audio(&mut link, u + 2_000).1);
        // "Spento" clears it (on a channel where TETRA was never recognised:
        // where it was, the remembered frequency gives the pause again).
        link.feed(&iq, u + 3_000, rate as u32, centre, 40_000.0, 0.0, true);
        link.set_tetra_hint(centre as f64 + 40_000.0);
        link.set_setting(DigitalSetting::Off);
        link.set_setting(DigitalSetting::Auto);
        link.feed(&iq, u + 4_000, rate as u32, centre, 40_000.0, 0.0, true);
        assert!(!audio(&mut link, u + 4_000).1);
        // With "Spento" nothing remembered is applied: arriving on the
        // remembered 25 kHz gives no pause and leaves the audio as it is.
        link.set_setting(DigitalSetting::Off);
        link.feed(&iq, u + 4_200, rate as u32, centre, 25_000.0, 0.0, true);
        assert_eq!(audio(&mut link, u + 4_200), (1.0, false));
        link.feed(&iq, u + 4_300, rate as u32, centre, 40_000.0, 0.0, true);
        link.feed(&iq, u + 4_400, rate as u32, centre, 25_000.0, 0.0, true);
        assert_eq!(audio(&mut link, u + 4_400), (1.0, false));
        link.set_setting(DigitalSetting::Auto);
        link.feed(&iq, u + 4_450, rate as u32, centre, 40_000.0, 0.0, true);
        // TETRA recognised at 25 kHz: arriving there again pauses at once.
        link.feed(&iq, u + 4_500, rate as u32, centre, 25_000.0, 0.0, true);
        assert!(audio(&mut link, u + 4_500).1);
        // DMR forced: never.
        link.set_tetra_hint(centre as f64 + 25_000.0);
        link.set_setting(DigitalSetting::Dmr);
        link.feed(&iq, u + 5_000, rate as u32, centre, 25_000.0, 0.0, true);
        assert!(!audio(&mut link, u + 5_000).1);
    }

    /// Gate at a 1:1 timeline (input rate 48 kHz, one audio sample per
    /// input sample), blocks of 480.
    struct Run {
        gate: HintGate,
        pos: u64,
        out: Vec<f32>,
    }

    const R: f64 = 48_000.0;

    impl Run {
        fn new() -> Run {
            Run { gate: HintGate::new(), pos: 0, out: Vec::new() }
        }

        /// `blocks` blocks of constant audio 1.0; the squelch opens or
        /// closes at `ev` (absolute sample) if given.
        fn blocks(&mut self, blocks: usize, active: bool, open0: bool, ev: Option<(u64, bool)>, sync: Option<u64>, level: f32) {
            for _ in 0..blocks {
                let mut a = vec![1.0f32; 480];
                let e: Vec<(u64, bool)> = ev.filter(|e| (self.pos..self.pos + 480).contains(&e.0)).into_iter().collect();
                let open_at_start = match ev {
                    Some((p, o)) if p < self.pos => o,
                    _ => open0,
                };
                let sq = SquelchBlock { on: true, open_at_start, events: &e, level_db: level };
                self.gate.process(&mut a, self.pos, 480, R, active, sq, sync, R as u64);
                self.out.extend(a);
                self.pos += 480;
            }
        }
    }

    fn max_step(a: &[f32]) -> f32 {
        a.windows(2).map(|w| (w[0] - w[1]).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn untouched_without_hint() {
        let mut r = Run::new();
        r.blocks(20, false, true, Some((3_000, false)), None, -40.0);
        assert!(r.out.iter().all(|&v| v == 1.0));
        assert!(r.gate.is_idle());
    }

    /// Analogue station: muted from the opening for the wait, then back
    /// with the ramp; the closing's tail untouched; no step over the ramp.
    #[test]
    fn wait_expires_for_analogue() {
        let mut r = Run::new();
        r.blocks(4, true, false, None, None, -60.0);
        let open = 4_800u64;
        r.blocks(30, true, false, Some((open, true)), None, -40.0);
        let wait = (HINT_WAIT_S * R) as usize;
        let ramp = (1.0 / HINT_RAMP) as usize + 2;
        // (The gate engaged at the start: a ramp down over the silence.)
        assert!(r.out[ramp..open as usize + wait].iter().all(|&v| v == 0.0), "muted while waiting: {:?}", r.out[ramp..open as usize + wait].iter().position(|&v| v != 0.0));
        assert!(r.out[open as usize + wait + ramp + 2..].iter().all(|&v| v == 1.0), "released");
        assert!(max_step(&r.out) <= HINT_RAMP * 1.001, "step {}", max_step(&r.out));
        assert!(!r.gate.muting());
        // Closing: the audio stays as it is through the tail, then armed.
        let close = r.pos + 100;
        r.blocks(20, true, true, Some((close, false)), None, -60.0);
        let tail = (HINT_TAIL_S * R) as usize;
        let start = open as usize + wait + ramp + 2;
        let c = close as usize;
        assert!(r.out[start..c + tail].iter().all(|&v| v == 1.0));
        assert_eq!(*r.out.last().unwrap(), 0.0);
        assert!(max_step(&r.out) <= HINT_RAMP * 1.001);
    }

    /// DMR: a sync within the wait keeps the analogue audio muted through
    /// the transmission (squelch open, with or without syncs) and the gaps
    /// between bursts; once closed for a second after the last sync the
    /// gate is armed for the next opening.
    #[test]
    fn dmr_found_then_lost() {
        let mut r = Run::new();
        r.blocks(2, true, false, None, None, -60.0);
        let open = 1_000u64;
        r.blocks(3, true, false, Some((open, true)), None, -30.0);
        // Sync found 50 ms after the opening.
        let sync = open + 2_400;
        r.blocks(90, true, true, None, Some(sync), -30.0);
        let ramp = (1.0 / HINT_RAMP) as usize + 2;
        assert!(r.out[ramp..].iter().all(|&v| v == 0.0));
        assert!(r.gate.muting());
        // A squelch flutter does not change it.
        let at = r.pos + 10;
        r.blocks(2, true, true, Some((at, false)), Some(sync), -30.0);
        let at = r.pos + 10;
        r.blocks(2, true, false, Some((at, true)), Some(sync), -30.0);
        assert!(r.out[ramp..].iter().all(|&v| v == 0.0));
        // No sync for over a second, squelch still open: the same
        // transmission, still muted.
        r.blocks(20, true, true, None, Some(sync), -30.0);
        assert!(r.out[ramp..].iter().all(|&v| v == 0.0));
        assert_eq!(r.gate.state, Gate::Dmr);
        // Closed: armed; the next opening waits again.
        let at = r.pos + 10;
        r.blocks(2, true, true, Some((at, false)), Some(sync), -60.0);
        assert_eq!(r.gate.state, Gate::Armed);
        let at = r.pos + 10;
        r.blocks(2, true, false, Some((at, true)), Some(sync), -30.0);
        assert!(matches!(r.gate.state, Gate::Waiting { .. }));
        assert!(r.out[ramp..].iter().all(|&v| v == 0.0));
        // Lost with the squelch closed: armed (muted).
        let mut q = Run::new();
        q.blocks(1, true, false, None, None, -60.0);
        q.blocks(3, true, false, Some((600, true)), None, -30.0);
        q.blocks(5, true, true, None, Some(800), -30.0);
        let at = q.pos + 5;
        q.blocks(120, true, true, Some((at, false)), Some(800), -60.0);
        assert!(q.out[ramp..].iter().all(|&v| v == 0.0));
        assert_eq!(q.gate.state, Gate::Armed);
    }

    /// A much stronger signal during the wait restarts it (once).
    #[test]
    fn level_jump_restarts_the_wait() {
        let mut r = Run::new();
        r.blocks(1, true, false, None, None, -60.0);
        r.blocks(5, true, false, Some((500, true)), None, -55.0);
        // ~50 ms after the opening the level rises 24 dB: the wait starts
        // again from that block (2 880).
        r.blocks(5, true, true, None, None, -31.0);
        assert!(r.gate.muting());
        r.blocks(20, true, true, None, None, -31.0);
        assert!(r.out[242..2_880 + 5_760].iter().all(|&v| v == 0.0));
        assert!(!r.gate.muting());
        assert_eq!(*r.out.last().unwrap(), 1.0);
    }

    /// The hint given during a transmission does not cut it.
    #[test]
    fn hint_given_mid_transmission() {
        let mut r = Run::new();
        r.blocks(5, true, true, None, None, -30.0);
        assert!(r.out.iter().all(|&v| v == 1.0));
        let mut d = Run::new();
        d.blocks(5, true, true, None, Some(0), -30.0);
        assert_eq!(*d.out.last().unwrap(), 0.0);
        assert!(max_step(&d.out) <= HINT_RAMP * 1.001);
    }
}
