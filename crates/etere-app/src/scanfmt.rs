//! Scan results: labels (measured type, band, receiver artefacts, noise
//! structure), the default filter, sorting and CSV export. Pure.
//!
//! The type comes from the identification snapshots (see
//! `etere_dsp::ident`), or, inside a wide digital allocation (TV, DAB,
//! telephony), from the allocation; the band plan is otherwise shown
//! separately as the band's service, never dressed as a type.
//!
//! Vocabulary of the "tipo" column, short names that always fit: "voce
//! FM", "AM voice" (measured speech), "FM radio", "SSB voice" (listenable);
//! "FM modulation", "AM modulation" (analogue modulation in which no
//! speech has been measured); "DMR",
//! "dPMR/NXDN", "P25", "TETRA", "Telemetry 300 Bd", "radiosonde", "digital"; "steady carrier";
//! "disturbo USB" (in the receiver-artefact group); "TV digitale", "radio
//! DAB", "telefonia"; "da analizzare" (not caught yet); "unknown". The
//! detail (symbol rate, colour code, width, agreeing snapshots) goes to the
//! hover text and the CSV.
//!
//! State ("stato"): a row is shown confirmed only if it is present (the
//! log's rule; on live sources also found real by the re-observation at
//! another sample rate) AND its content has been recognised (see
//! [`content_recognised`]: listenable voice or broadcast, DMR, dPMR/NXDN, P25,
//! TETRA, telemetry, digital with a measured symbol rate). A present row whose content
//! is not recognised (carrier, "unknown", modulation without speech,
//! digital without a rate, not analysed yet) stays among the unconfirmed
//! rows as "presente, contenuto non riconosciuto". "to be verified" (live:
//! confirmed by the log's rule, re-observation pending) does not depend on
//! the content; neither does the choice of rows to re-observe
//! ([`group_by_log_rule`]).

use etere_dsp::ident::{Ident, Settled, FOUR_LEVEL_FLAG};
use etere_dsp::scan::{Artefact, Confidence, EntryClass, InternalCheck, NoiseStructureCriteria};
use etere_dsp::{LogEntry, Mode};

use crate::bandplan;

/// A settled carrier seen in at least this fraction of the looks is
/// "steady carrier"; a rarer one stays "unknown".
const STEADY_FRACTION: f64 = 0.5;
/// Exception to the wide-allocation group: narrow, this far above its
/// surroundings (dB) and settled on analogue voice.
const WIDE_EXCEPTION_MAX_HZ: f64 = 250_000.0;
const WIDE_EXCEPTION_MIN_SNR_DB: f32 = 15.0;

/// USB 2.0 high-speed microframe rate (USB 2.0 specification, 8.4.3.1:
/// 125 us microframes): a symbol line this precise on a narrow emission is
/// the USB link / PC riding on an internal spur, not a station.
const USB_MICROFRAME_HZ: f64 = 8_000.0;
const USB_RATE_TOLERANCE: f64 = 0.001;
const USB_MAX_WIDTH_HZ: f64 = 30_000.0;
/// Internal spurs sit on round frequencies (multiples of this step) in the
/// board's own frequency scale...
const SPUR_STEP_HZ: f64 = 500_000.0;
const SPUR_MAX_OFFSET_HZ: f64 = 5_000.0;
/// ...while a real station on a round channel shows this much LOW on this
/// HackRF (its reference is off, measured on the airband recordings): a
/// line more than half of it below the round frequency is not the spur.
const BOARD_LOW_PPM: f64 = 7.0;

/// Meteorological aids allocation (ITU Radio Regulations, 400.15-406 MHz):
/// a narrow digital emission at these symbol rates is a radiosonde.
const RADIOSONDE_LO_HZ: f64 = 400_150_000.0;
const RADIOSONDE_HI_HZ: f64 = 406_000_000.0;
const RADIOSONDE_MIN_RATE: f64 = 2_400.0 * 0.97;
const RADIOSONDE_MAX_RATE: f64 = 9_600.0 * 1.03;
const RADIOSONDE_MAX_WIDTH_HZ: f64 = 25_000.0;

/// The type of a telemetry row: the name the Digital tab gives it.
pub const TELEMETRY: &str = "Telemetry 300 Bd";

/// How a type is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// Something to listen to: the row is green.
    Listenable,
    Normal,
    /// Dimmed (steady carriers).
    Dim,
    /// Dimmed italic (not analysed yet).
    Pending,
}

/// The "tipo" of an entry: column text, look, mode to tune with (only for
/// listenable types) and a hover text (one sentence plus the evidence).
#[derive(Clone, Debug, PartialEq)]
pub struct TypeInfo {
    pub text: String,
    pub look: Look,
    pub mode: Option<Mode>,
    pub hover: String,
    /// Why there is nothing to listen to ("digital, 8000 symbols/s"), for
    /// the message shown when tuning a non-listenable row; empty otherwise.
    pub why_not: String,
    /// What was measured: symbol rate, colour code, width, agreeing
    /// snapshots (hover text and CSV).
    pub detail: String,
}

/// Symbol rate of a settled digital verdict, Hz (generic digital keeps
/// it in `extra`; four-level rates flagged).
fn settled_rate(st: Settled) -> Option<f64> {
    matches!(st.ident, Ident::Digital).then_some((st.extra & !FOUR_LEVEL_FLAG) as f64).filter(|&r| r > 0.0)
}

/// A precise 8000 Hz line on a narrow emission sitting on a round
/// frequency (not below it by the board's offset): USB interference.
pub fn usb_interference(e: &LogEntry) -> bool {
    let Some(st) = e.tally.settled() else { return false };
    let line = st.ident == Ident::Digital
        && st.extra & FOUR_LEVEL_FLAG == 0
        && settled_rate(st).is_some_and(|r| (r - USB_MICROFRAME_HZ).abs() <= USB_RATE_TOLERANCE * USB_MICROFRAME_HZ);
    let d = e.centre_hz - (e.centre_hz / SPUR_STEP_HZ).round() * SPUR_STEP_HZ;
    let on_round = d.abs() <= SPUR_MAX_OFFSET_HZ && d >= -0.5 * BOARD_LOW_PPM * 1e-6 * e.centre_hz;
    line && e.width_hz <= USB_MAX_WIDTH_HZ && on_round
}

fn radiosonde(e: &LogEntry, st: Settled) -> bool {
    st.ident == Ident::Digital
        && (RADIOSONDE_LO_HZ..=RADIOSONDE_HI_HZ).contains(&e.centre_hz)
        && e.width_hz <= RADIOSONDE_MAX_WIDTH_HZ
        && settled_rate(st).is_some_and(|r| (RADIOSONDE_MIN_RATE..=RADIOSONDE_MAX_RATE).contains(&r))
}

/// "18000 simboli/s · larghezza 20,1 kHz · 3 istantanee su 4 d'accordo".
fn detail(e: &LogEntry) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(st) = e.tally.settled() {
        if let Some(r) = settled_rate(st) {
            // To ten symbols per second: the last digit is the
            // transmitter's clock offset, not information.
            let r = if r >= 1_000.0 { (r / 10.0).round() * 10.0 } else { r.round() };
            parts.push(format!("{} symbols/s{}", r as u32, if st.extra & FOUR_LEVEL_FLAG != 0 { " (4-level FSK)" } else { "" }));
        }
        if st.ident == Ident::Tetra {
            parts.push("TETRA sync recognised".into());
            if let Some(n) = etere_dsp::tetra::network_from_code(st.extra) {
                parts.push(format!("network {}-{}", n.mcc, n.mnc));
                parts.push(format!("colour code {}", n.colour_code));
            }
        }
        if st.ident == Ident::Dmr && st.extra & 0x1F != 0 {
            parts.push(format!("colour code {}", (st.extra & 0x1F) - 1));
        }
        match st.ident {
            Ident::VoiceFm | Ident::VoiceAm => parts.push("speech detected".into()),
            Ident::ModulationFm | Ident::ModulationAm => parts.push(format!("no speech detected ({} s analysed)", num(e.tally.speech_seconds() as f64, 1))),
            Ident::Telemetry => parts.push("valid message received".into()),
            _ => {}
        }
        if e.tally.telemetry() && st.ident != Ident::Telemetry {
            parts.push("telemetry 300 Bd too".into());
        }
    }
    parts.push(format!("width {} kHz", num(e.width_hz / 1e3, 1)));
    if let Some(st) = e.tally.settled() {
        let agree = e.tally.snaps().iter().filter(|x| x.ident == st.ident).count();
        if agree > 0 {
            parts.push(format!("{agree} snapshot{} of {} in agreement", if agree == 1 { "" } else { "s" }, e.tally.snaps().len()));
        }
    }
    parts.join(" · ")
}

/// Short text of a settled verdict (column and log).
pub fn settled_text(st: Settled) -> String {
    match st.ident {
        Ident::VoiceFm => "FM voice".into(),
        Ident::VoiceAm => "AM voice".into(),
        Ident::BroadcastFm => "FM radio".into(),
        Ident::VoiceSsb => "SSB voice".into(),
        Ident::Dmr => match st.extra & 0x1F {
            0 => "DMR".into(),
            c => format!("DMR, CC {}", c - 1),
        },
        Ident::Dpmr | Ident::Nxdn => "dPMR/NXDN".into(),
        Ident::P25 => "P25".into(),
        Ident::Tetra => "TETRA".into(),
        Ident::Digital => match st.extra & !FOUR_LEVEL_FLAG {
            0 => "digital".into(),
            // Shown to ten symbols per second: the last digit is the
            // transmitter's clock offset, not information.
            r => format!("digital, {} symbols/s", if r >= 1_000 { (r as u32 + 5) / 10 * 10 } else { r as u32 }),
        },
        Ident::Telemetry => TELEMETRY.into(),
        Ident::Carrier => "steady carrier".into(),
        Ident::ModulationFm => "FM modulation".into(),
        Ident::ModulationAm => "AM modulation".into(),
        Ident::Unknown | Ident::None => "unknown".into(),
    }
}

fn ident_name(i: Ident) -> &'static str {
    match i {
        Ident::VoiceFm => "FM voice",
        Ident::VoiceAm => "AM voice",
        Ident::BroadcastFm => "FM radio",
        Ident::VoiceSsb => "SSB voice",
        Ident::Dmr => "DMR",
        Ident::Dpmr => "dPMR",
        Ident::Nxdn => "NXDN",
        Ident::P25 => "P25",
        Ident::Tetra => "TETRA",
        Ident::Digital => "digital",
        Ident::Telemetry => TELEMETRY,
        Ident::Carrier => "carrier",
        Ident::ModulationFm => "FM modulation",
        Ident::ModulationAm => "AM modulation",
        Ident::Unknown | Ident::None => "unknown",
    }
}

/// "3 istantanee: 2 voce FM, 1 sconosciuto; 1 senza segnale".
fn evidence(e: &LogEntry) -> String {
    let t = &e.tally;
    if t.results() == 0 && t.absent() == 0 {
        return "no snapshots so far".into();
    }
    let mut counts: Vec<(Ident, u32)> = Vec::new();
    for s in t.snaps() {
        match counts.iter_mut().find(|c| c.0 == s.ident) {
            Some(c) => c.1 += 1,
            None => counts.push((s.ident, 1)),
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    let list: Vec<String> = counts.iter().map(|(i, n)| format!("{n} {}", ident_name(*i))).collect();
    let mut out = format!("{} snapshot{}", t.results(), if t.results() == 1 { "" } else { "s" });
    if !list.is_empty() {
        out.push_str(": ");
        out.push_str(&list.join(", "));
    }
    if t.results() as usize > t.snaps().len() {
        out.push_str(" (the most recent)");
    }
    if t.absent() > 0 {
        out.push_str(&format!("; {} without signal", t.absent()));
    }
    out
}

/// Mode for a listenable verdict.
fn voice_mode(i: Ident, f: f64) -> Option<Mode> {
    match i {
        Ident::VoiceFm => Some(Mode::Nfm),
        Ident::VoiceAm => Some(Mode::Am),
        Ident::BroadcastFm => Some(Mode::Wfm),
        Ident::VoiceSsb => match bandplan::mode_hint(f) {
            Some(m @ (Mode::Lsb | Mode::Usb)) => Some(m),
            _ => Some(if f < 10e6 { Mode::Lsb } else { Mode::Usb }),
        },
        _ => None,
    }
}

/// Inside a wide digital allocation and not its exception: the allocation's
/// type ("TV digitale"...).
pub fn wide_allocation(e: &LogEntry) -> Option<&'static str> {
    let w = bandplan::wide_digital(e.centre_hz)?;
    let voice = e.tally.settled().is_some_and(|s| s.ident.listenable());
    let exception = voice && e.width_hz <= WIDE_EXCEPTION_MAX_HZ && e.snr_db >= WIDE_EXCEPTION_MIN_SNR_DB;
    (!exception).then_some(w)
}

/// Who the row says it is, for the list next to the type: a TETRA
/// carrier's network and cell ("222-55/10": MCC-MNC/colour code, read from
/// a block with a valid checksum), a DMR channel's colour code ("CC 3"),
/// followed by "voice" once a DMR voice sync was seen on the row in any of
/// its observations ("CC 3 voice"), with "clear" / "encrypted" only when
/// a voice call LC read with a valid checksum in the scan's own snapshots
/// declared it ("CC 3 voice clear"; both if both were declared). Rows of the same cell or system are
/// told apart at a glance. No "data" label: a short look can miss the
/// voice frames.
pub fn identity_short(e: &LogEntry) -> Option<String> {
    let st = e.tally.settled()?;
    match st.ident {
        Ident::Tetra => etere_dsp::tetra::network_from_code(st.extra).map(|n| format!("{}-{}/{}", n.mcc, n.mnc, n.colour_code)),
        Ident::Dmr => {
            let cc = (st.extra & 0x1F != 0).then(|| format!("CC {}", (st.extra & 0x1F) - 1));
            let privacy = match e.tally.dmr_privacy() {
                (true, true) => " clear and encrypted",
                (true, false) => " clear",
                (false, true) => " encrypted",
                (false, false) => "",
            };
            // A declared call is voice too, even without its voice sync seen.
            let voice = e.tally.dmr_voice() || !privacy.is_empty();
            match (cc, voice) {
                (Some(c), true) => Some(format!("{c} voice{privacy}")),
                (None, true) => Some(format!("voice{privacy}")),
                (c, false) => c,
            }
        }
        _ => None,
    }
}

/// The text of the type column, as the window shows it for a row that is
/// not a receiver artefact or noise (and as the CSV's `tipo`): the type
/// and the identity ("DMR CC 12 voce", "TETRA 222-35/33").
pub fn type_column(e: &LogEntry, ti: &TypeInfo) -> String {
    match identity_short(e) {
        Some(id) => format!("{} {id}", ti.text),
        None => ti.text.clone(),
    }
}

/// The name of a small device row ("termometro Oregon", "telecomando …A0").
pub fn device_name(d: &etere_dsp::Device) -> String {
    match d.remote_tail {
        _ if d.protocol == etere_dsp::Device::PULSES || d.protocol == etere_dsp::Device::LORA => d.protocol.to_string(),
        Some(t) => format!("remote control …{t:02X}"),
        None => etere_dsp::ism::tuned::name_for(d.protocol, "-"),
    }
}

/// The "tipo" of a small device row (never listenable).
fn device_info(e: &LogEntry, d: &etere_dsp::Device) -> TypeInfo {
    let name = device_name(d);
    if d.protocol == etere_dsp::Device::LORA {
        let detail = format!("{} valid headers in {} passes{}", d.frames, d.passes, if d.proven { ", a packet with a valid CRC" } else { "" });
        let hover = format!("LoRa packets: read by tuning it (Digital panel).\n{detail}");
        return TypeInfo { text: name.clone(), look: Look::Normal, mode: None, hover, why_not: format!("{name}: data, nothing to listen to"), detail };
    }
    let centres = match d.centre_mask {
        0b11 => "from two listening centres",
        _ => "from one listening centre only",
    };
    let detail = if d.protocol == etere_dsp::Device::PULSES {
        format!("bursts in {} passes, no format recognised", d.passes)
    } else {
        format!("{} valid frames in {} passes, {centres}", d.frames, d.passes)
    };
    let hover = match d.copy_of_hz {
        Some(f) => format!("Receiver copy of {}: same frames, at the same instant, weaker.", station_mhz(f)),
        None if d.confirmed() => format!("{name}: read in the scan's listening (433 / 868 MHz) with valid frames from two listening centres: a real device, not a receiver copy."),
        None => format!("{name}: read in the scan's listening (433 / 868 MHz); confirmed when the frames arrive from the other listening centre too."),
    };
    let _ = e;
    TypeInfo { text: name.clone(), look: Look::Normal, mode: None, hover: format!("{hover}\n{detail}"), why_not: format!("{name}: data, nothing to listen to"), detail }
}

/// The "tipo" of an entry (see the module documentation).
pub fn type_info(e: &LogEntry) -> TypeInfo {
    if let Some(d) = &e.device {
        return device_info(e, d);
    }
    let ev = evidence(e);
    let det = detail(e);
    let info = |text: &str, look: Look, mode: Option<Mode>, hover: String, why_not: String| TypeInfo {
        text: text.into(),
        look,
        mode,
        hover: format!("{hover}\n{det}\n{ev}"),
        why_not,
        detail: det.clone(),
    };
    if let Some(w) = wide_allocation(e) {
        let service = bandplan::service_name(e.centre_hz).unwrap_or(w);
        return info(w, Look::Normal, None, format!("Fragment of a wide digital transmission ({service}): nothing to listen to."), format!("{w}: nothing to listen to"));
    }
    let Some(st) = e.tally.settled() else {
        return info("to be analysed", Look::Pending, None, "Not recognised yet: a snapshot is needed while it transmits.".into(), String::new());
    };
    if usb_interference(e) {
        return info(
            "USB interference",
            Look::Dim,
            None,
            "Interference from the USB link / the PC (exact line at 8000 Hz) on an internal receiver artefact: not a signal at the antenna.".into(),
            "USB interference: nothing to listen to".into(),
        );
    }
    let rate = det.split(" · ").next().filter(|p| p.contains("symbols/s")).map(|p| format!(", {}", p.trim())).unwrap_or_default();
    match st.ident {
        i if i.listenable() => {
            let t = settled_text(st);
            info(&t, Look::Listenable, voice_mode(i, e.centre_hz), format!("Listenable: {t}."), String::new())
        }
        Ident::Tetra => info(
            "TETRA",
            Look::Normal,
            None,
            "TETRA: digital radio network; the clear signalling is read by tuning it (Digital tab), the voice is not played.".into(),
            "TETRA, digital network: nothing to listen to with Etere".into(),
        ),
        Ident::Dmr | Ident::Dpmr | Ident::Nxdn | Ident::P25 => {
            let t = match st.ident {
                Ident::Dmr => "DMR",
                Ident::P25 => "P25",
                _ => "dPMR/NXDN",
            };
            let cc = match st.extra & 0x1F {
                c if st.ident == Ident::Dmr && c != 0 => format!(", CC {}", c - 1),
                _ => String::new(),
            };
            let hover = match st.ident {
                Ident::Dmr if e.tally.dmr_voice() => "DMR: voice was seen on this channel; if it is clear it is heard by tuning it (Digital tab).",
                Ident::Dmr => "DMR: so far only data or signalling seen (voice may be there at moments not observed); they are read by tuning it (Digital tab).",
                Ident::P25 => "P25: clear voice is heard, and a control channel read, by tuning it (Digital tab).",
                _ => "Digital voice: Etere does not play it.",
            };
            info(t, Look::Normal, None, hover.into(), format!("{t}{cc}, digital voice: nothing to listen to"))
        }
        Ident::Telemetry => info(
            TELEMETRY,
            Look::Normal,
            None,
            "Telemetry at 300 baud: the messages are read by tuning it (Digital tab).".into(),
            format!("{TELEMETRY}: data, nothing to listen to"),
        ),
        Ident::Digital if radiosonde(e, st) => info(
            "radiosonde",
            Look::Normal,
            None,
            "Weather sonde: digital telemetry.".into(),
            format!("radiosonde{rate}: nothing to listen to"),
        ),
        Ident::Digital => info("digital", Look::Normal, None, "Digital transmission: Etere does not play it.".into(), format!("digital{rate}: nothing to listen to")),
        Ident::Carrier if e.seen_fraction() >= STEADY_FRACTION => info(
            "steady carrier",
            Look::Dim,
            None,
            "Always on, without voice: often interference from nearby devices.".into(),
            "steady carrier: nothing to listen to".into(),
        ),
        Ident::Carrier => info("unknown", Look::Normal, None, "Only a carrier, without voice in the snapshots and not always on.".into(), String::new()),
        Ident::ModulationFm | Ident::ModulationAm => {
            let t = settled_text(st);
            info(
                &t,
                Look::Normal,
                None,
                format!("{t}: no speech measured in the audio of the snapshots ({} s analysed).", num(e.tally.speech_seconds() as f64, 1)),
                format!("{t}, no speech detected"),
            )
        }
        _ => info("unknown", Look::Normal, None, "Analysed, it matches no known type.".into(), String::new()),
    }
}

/// Column text of the type and whether the entry has one (anything but
/// "da analizzare").
#[cfg(test)]
fn type_label(e: &LogEntry) -> (String, bool) {
    let t = type_info(e);
    let has = t.look != Look::Pending;
    (t.text, has)
}

/// Band-plan service at `f` ("band: Airband"), or empty.
pub fn band_label(f: f64) -> String {
    bandplan::lookup(f).map(|b| format!("band: {}", b.name)).unwrap_or_default()
}

/// Presentation class of an entry, with the band plan's widest plausible
/// emission at its frequency.
pub fn class(e: &LogEntry) -> EntryClass {
    e.class(bandplan::max_emission_hz(e.centre_hz), &NoiseStructureCriteria::default())
}

/// Text for a receiver artefact (Italian).
pub fn artefact_text(a: Artefact) -> String {
    match a {
        Artefact::SampleRateMultiple { multiple_hz } => {
            format!("receiver artefact: multiple of the sample rate ({} MHz)", num(multiple_hz / 1e6, 3))
        }
        Artefact::CentreRelative => "receiver artefact: moves with the tuning".into(),
        Artefact::Internal => "receiver artefact: verified at another sample rate".into(),
        Artefact::Image => "receiver artefact: image of a stronger signal".into(),
        Artefact::Comb { fundamental_hz, harmonic } => format!(
            "receiver artefact: harmonic {harmonic} of {} MHz (internal comb)",
            num(fundamental_hz / 1e6, 4)
        ),
    }
}

/// Text for noise structure (Italian).
pub const NOISE_TEXT: &str = "noise floor of the site or of the receiver: wide, weak rise, not a signal";

/// Frequency of a station as the copy texts show it: MHz with the
/// decimals it needs (107,9 / 107,95 / 125,0125).
fn station_mhz(hz: f64) -> String {
    let mhz = hz / 1e6;
    let d = (1..=4).find(|&d| ((mhz * 10f64.powi(d as i32)).round() - mhz * 10f64.powi(d as i32)).abs() < 0.05).unwrap_or(4);
    num(mhz, d)
}

/// The full sentence for a receiver artefact that is a known emission's
/// copy one sample rate away (see `LogEntry::copy_of_hz`).
pub fn copy_text(source_hz: f64, a: Artefact) -> String {
    format!("copy of the station at {} MHz, one sample rate away ({})", station_mhz(source_hz), artefact_text(a))
}

/// Why an entry is not shown as an emission (artefact or noise structure).
pub fn artefact_label(e: &LogEntry) -> Option<String> {
    if let Some(d) = &e.device {
        return d.copy_of_hz.map(|f| format!("copy {}", station_mhz(f)));
    }
    match class(e) {
        EntryClass::Artefact(a) => Some(match e.copy_of_hz {
            Some(f) => copy_text(f, a),
            None => artefact_text(a),
        }),
        EntryClass::NoiseStructure => Some(NOISE_TEXT.into()),
        EntryClass::Emission if usb_interference(e) => Some(USB_TEXT.into()),
        EntryClass::Emission => None,
    }
}

/// Text for USB interference.
pub const USB_TEXT: &str = "interference from the USB link / the PC: exact line at 8000 Hz on a round frequency of the receiver";

/// Type column of a row in the receiver-artefact group: "copy 107.9"
/// for a known emission's copy (see [`copy_text`]).
pub fn artefact_short(e: &LogEntry) -> String {
    if let Some(f) = e.device.and_then(|d| d.copy_of_hz) {
        format!("copy {}", station_mhz(f))
    } else if usb_interference(e) {
        "USB interference".into()
    } else if let (Some(f), EntryClass::Artefact(_)) = (e.copy_of_hz, class(e)) {
        format!("copy {}", station_mhz(f))
    } else {
        "interference".into()
    }
}

/// Confirmed by the log's own rule (sightings, cross-tuning corroboration).
pub fn is_confirmed(e: &LogEntry) -> bool {
    e.confidence() == Confidence::Confirmed
}

/// Live sources: a row the log calls confirmed is shown as confirmed only
/// once the re-observation at another sample rate and centre found it real
/// (a strong signal's alias sits at the same RF in every scan tuning, so
/// cross-tuning corroboration alone confirms it). Recordings: the log's rule.
fn confirmed_for_display(e: &LogEntry) -> bool {
    if let Some(d) = &e.device {
        return d.confirmed();
    }
    if e.verify_required {
        e.internal_check == InternalCheck::VerifiedReal
    } else {
        is_confirmed(e)
    }
}

/// Confirmed by the log's rule but not yet verified real (live sources):
/// shown among the unconfirmed rows as "to be verified", whatever its content.
pub fn awaiting_check(e: &LogEntry) -> bool {
    group_by_log_rule(e) == Group::Confirmed && e.verify_required && !confirmed_for_display(e) && !e.check_abandoned
}

/// State of a row whose re-observation was given up.
pub const UNVERIFIABLE: &str = "not verifiable";

/// Confirmed by the log's rule, but its re-observation was tried the
/// allowed number of times without a verdict (the row was not visible when
/// looked at again): among the unconfirmed rows, "not verifiable".
pub fn unverifiable(e: &LogEntry) -> bool {
    group_by_log_rule(e) == Group::Confirmed && e.verify_required && !confirmed_for_display(e) && e.check_abandoned
}

/// The row's content has been recognised: a listenable verdict (voice FM /
/// AM, broadcast FM, SSB), DMR, dPMR, NXDN, P25, TETRA, telemetry, or digital with a
/// measured symbol rate (radiosondes included). Not: no settled verdict,
/// unknown, carrier, modulation without measured speech, digital without a
/// rate.
pub fn content_recognised(e: &LogEntry) -> bool {
    if let Some(d) = &e.device {
        return d.protocol != etere_dsp::Device::PULSES;
    }
    let Some(st) = e.tally.settled() else { return false };
    match st.ident {
        i if i.listenable() => true,
        Ident::Dmr | Ident::Dpmr | Ident::Nxdn | Ident::P25 | Ident::Tetra | Ident::Telemetry => true,
        Ident::Digital => st.extra & !FOUR_LEVEL_FLAG != 0,
        _ => false,
    }
}

/// Present (log's rule, and verified real on live sources) but its content
/// not recognised: among the unconfirmed rows, "present, content not
/// recognised".
pub fn present_unrecognised(e: &LogEntry) -> bool {
    group_by_log_rule(e) == Group::Confirmed && confirmed_for_display(e) && !content_recognised(e)
}

/// State label of [`present_unrecognised`] rows.
pub const PRESENT_UNRECOGNISED: &str = "present, content not recognised";

/// The group the row would have under the log's rule alone: the scan's
/// candidates for the re-observation are the rows this calls confirmed.
pub fn group_by_log_rule(e: &LogEntry) -> Group {
    // Small devices: by content (valid frames from two listening centres);
    // a copy found by content is the receiver's.
    if let Some(d) = &e.device {
        return match d {
            d if d.copy_of_hz.is_some() => Group::Artefact,
            d if d.confirmed() => Group::Confirmed,
            _ => Group::Unconfirmed,
        };
    }
    match class(e) {
        EntryClass::Artefact(_) => Group::Artefact,
        EntryClass::NoiseStructure => Group::Noise,
        EntryClass::Emission if usb_interference(e) => Group::Artefact,
        EntryClass::Emission if wide_allocation(e).is_some() => Group::WideDigital,
        EntryClass::Emission if is_confirmed(e) => Group::Confirmed,
        EntryClass::Emission => Group::Unconfirmed,
    }
}

/// The groups of the result list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Confirmed,
    Unconfirmed,
    Noise,
    Artefact,
    /// Emissions inside a wide digital allocation (TV, DAB, telephony),
    /// see [`wide_allocation`].
    WideDigital,
}

pub fn group(e: &LogEntry) -> Group {
    if e.device.is_some() {
        return group_by_log_rule(e);
    }
    match group_by_log_rule(e) {
        Group::Confirmed if !confirmed_for_display(e) || !content_recognised(e) => Group::Unconfirmed,
        g => g,
    }
}

/// What the toggles reveal besides the confirmed emissions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Show {
    /// Present rows whose content is not recognised: a toggle of their own
    /// (they are there; what they carry is not known yet).
    pub unrecognised: bool,
    pub unconfirmed: bool,
    pub noise: bool,
    pub artefacts: bool,
    pub wide: bool,
}

/// Default list: confirmed emissions; the toggles add the other groups.
pub fn visible(e: &LogEntry, s: Show) -> bool {
    match group(e) {
        Group::Confirmed => true,
        Group::Unconfirmed if present_unrecognised(e) => s.unrecognised,
        Group::Unconfirmed => s.unconfirmed,
        Group::Noise => s.noise,
        Group::Artefact => s.artefacts,
        Group::WideDigital => s.wide,
    }
}

/// Short state for tables / CSV.
pub fn state_label(e: &LogEntry) -> &'static str {
    match group(e) {
        Group::Artefact => "interference",
        Group::Noise => "noise floor",
        Group::WideDigital => "wide digital transmission",
        Group::Confirmed if e.internal_check == InternalCheck::VerifiedReal => "confirmed (verified)",
        Group::Confirmed => "confirmed",
        Group::Unconfirmed if awaiting_check(e) => "to be verified",
        Group::Unconfirmed if unverifiable(e) => UNVERIFIABLE,
        Group::Unconfirmed if present_unrecognised(e) => PRESENT_UNRECOGNISED,
        Group::Unconfirmed => "not confirmed",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKey {
    Frequency,
    Level,
    Activity,
}

/// Sorts entries: by frequency ascending, by level over the noise
/// descending, or by activity (fraction of observations) descending.
pub fn sort_entries(v: &mut [LogEntry], key: SortKey) {
    match key {
        SortKey::Frequency => v.sort_by(|a, b| a.centre_hz.total_cmp(&b.centre_hz)),
        SortKey::Level => v.sort_by(|a, b| b.snr_db.total_cmp(&a.snr_db)),
        SortKey::Activity => v.sort_by(|a, b| {
            b.seen_fraction().total_cmp(&a.seen_fraction()).then(b.observations.cmp(&a.observations))
        }),
    }
}

fn num(v: f64, d: usize) -> String {
    format!("{v:.d$}")
}

/// Numbers in the exported CSV keep the decimal comma (the user opens it
/// in a spreadsheet set to Italian).
fn num_csv(v: f64, d: usize) -> String {
    format!("{v:.d$}").replace('.', ",")
}

fn csv_field(s: &str) -> String {
    if s.contains([';', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// CSV in the Italian spreadsheet convention: `;` separator, decimal comma,
/// UTF-8 with BOM so Excel shows the accents. `freq` gives each row's
/// measured frequency (current frame) and its channel, if it is on one
/// (`canale_MHz`, empty otherwise).
pub fn to_csv(entries: &[LogEntry], passes: u32, freq: impl Fn(&LogEntry) -> (f64, Option<f64>)) -> String {
    let mut out = String::from(
        "\u{feff}frequency_MHz;width_kHz;dB_over_noise;observations;occasions;passes;confirmed_by_other_tuning;contradicted_by_other_tuning;state;type;detail;band;artefact;channel_MHz\r\n",
    );
    for e in entries {
        let ti = type_info(e);
        let band = bandplan::service_name(e.centre_hz).unwrap_or("");
        let (hz, channel) = freq(e);
        out.push_str(&format!(
            "{};{};{};{};{};{};{};{};{};{};{};{};{};{}\r\n",
            num_csv(hz / 1e6, 6),
            num_csv(e.width_hz / 1e3, 1),
            num_csv(e.snr_db as f64, 1),
            e.observations,
            e.looked,
            passes,
            e.corroborated,
            e.contradicted,
            state_label(e),
            csv_field(&type_column(e, &ti)),
            csv_field(&ti.detail),
            csv_field(band),
            csv_field(&artefact_label(e).unwrap_or_default()),
            channel.map(|c| num_csv(c / 1e6, 6)).unwrap_or_default(),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::ident::Snap;
    use etere_dsp::scan::{Detection, SignalLog};

    fn det(f: f64, w: f64, snr: f32) -> Detection {
        Detection {
            centre_hz: f,
            lo_hz: f - w / 2.0,
            hi_hz: f + w / 2.0,
            width_hz: w,
            width_6db_hz: w * 0.9,
            peak_hz: f,
            peak_dbfs: snr - 90.0,
            snr_db: snr,
            floor_dbfs: -90.0,
            flatness_db: -1.0,
            truncated: false,
            image_suspect: false,
            pedestal: false,
        }
    }

    fn entries() -> Vec<LogEntry> {
        let mut log = SignalLog::new(5_000.0);
        // Seen twice: confirmed; identified as TETRA.
        log.add_seen(&det(390_012_500.0, 22_000.0, 30.0), 0, Some(0), 0, 40.0);
        log.add_seen(&det(390_012_500.0, 22_000.0, 29.0), 0, Some(1), 1, 40.0);
        // Seen once, marginal: unconfirmed.
        log.add_seen(&det(118_100_000.0, 6_000.0, 12.0), 0, Some(0), 2, 48.0);
        let id = log.entries()[0].id;
        log.add_snapshot(id, 390_012_500.0, Snap { ident: Ident::Tetra, confidence: 95, extra: 0 });
        let mut v = log.entries().to_vec();
        sort_entries(&mut v, SortKey::Frequency);
        v
    }

    #[test]
    fn labels_type_band_state() {
        let e = entries();
        let (air, tetra) = (&e[0], &e[1]);
        assert_eq!(type_label(tetra), ("TETRA".to_string(), true));
        assert!(type_info(tetra).hover.contains("the voice is not played"));
        // No band-plan guess dressed as a type.
        assert_eq!(type_label(air), ("to be analysed".to_string(), false));
        assert_eq!(type_info(air).look, Look::Pending);
        assert_eq!(band_label(air.centre_hz), "band: Airband");
        assert_eq!(band_label(10e9), "");
        let mut x = *air;
        x.tally.add(Snap { ident: Ident::None, confidence: 0, extra: 0 });
        assert_eq!(type_label(&x).0, "to be analysed", "nothing found is not a type");
        x.tally.add(Snap { ident: Ident::VoiceAm, confidence: 95, extra: 0 });
        let t = type_info(&x);
        assert_eq!((t.text.as_str(), t.look, t.mode), ("AM voice", Look::Listenable, Some(Mode::Am)));
        assert!(t.hover.contains("1 snapshot: 1 AM voice; 1 without signal"), "{}", t.hover);
        assert!(t.detail.contains("speech detected"), "{}", t.detail);
        // Modulation without measured speech: a normal row, not green.
        let mut f = *air;
        f.tally.add(Snap { ident: Ident::ModulationFm, confidence: 80, extra: 4 });
        f.tally.add(Snap { ident: Ident::ModulationFm, confidence: 80, extra: 9 });
        let t = type_info(&f);
        assert_eq!((t.text.as_str(), t.look, t.mode), ("FM modulation", Look::Normal, None));
        assert!(t.detail.contains("no speech detected (0.9 s analysed)"), "{}", t.detail);
        assert!(t.text.chars().count() <= 14);
        f.tally.add(Snap { ident: Ident::VoiceFm, confidence: 100, extra: 0 });
        let t = type_info(&f);
        assert_eq!((t.text.as_str(), t.look), ("FM voice", Look::Listenable));
        let mut a = *air;
        a.tally.add(Snap { ident: Ident::ModulationAm, confidence: 95, extra: 200 });
        let t = type_info(&a);
        assert_eq!((t.text.as_str(), t.look), ("AM modulation", Look::Normal));
        assert!(t.detail.contains("no speech detected (20.0 s analysed)"), "{}", t.detail);
        let mut d = *air;
        d.tally.add(Snap { ident: Ident::Digital, confidence: 60, extra: 8000 });
        d.tally.add(Snap { ident: Ident::Digital, confidence: 60, extra: 8010 });
        let t = type_info(&d);
        assert_eq!((t.text.as_str(), t.look, t.mode), ("digital", Look::Normal, None));
        assert_eq!(t.why_not, "digital, 8000 symbols/s: nothing to listen to");
        assert_eq!(t.detail, "8000 symbols/s · width 6.0 kHz · 2 snapshots of 2 in agreement");
        assert_eq!(group(&d), Group::Unconfirmed, "118.1 MHz is no round spur frequency");
        // The same 8000 Hz line on a round frequency: USB interference, in
        // the receiver-artefact group; 7 ppm low it would be a station.
        let mut u = d;
        u.centre_hz = 122_000_049.0;
        assert!(usb_interference(&u));
        assert_eq!((group(&u), artefact_short(&u).as_str(), type_info(&u).text.as_str()), (Group::Artefact, "USB interference", "USB interference"));
        assert!(!visible(&u, Show { unconfirmed: true, noise: true, wide: true, ..Show::default() }));
        u.centre_hz = 122_000_000.0 * (1.0 - 7e-6);
        assert!(!usb_interference(&u));
        // A 4800 symbols/s narrow emission in the radiosonde allocation.
        let mut r = d;
        r.centre_hz = 403_500_000.0;
        r.tally = Default::default();
        r.tally.add(Snap { ident: Ident::Digital, confidence: 60, extra: 4800 });
        r.tally.add(Snap { ident: Ident::Digital, confidence: 60, extra: 4802 });
        assert_eq!(type_info(&r).text, "radiosonde");
        assert!(type_info(&r).hover.contains("Weather sonde"));
        let mut c = *air;
        c.tally.add(Snap { ident: Ident::Carrier, confidence: 80, extra: 0 });
        c.tally.add(Snap { ident: Ident::Carrier, confidence: 80, extra: 0 });
        c.observations = 10;
        c.looked = 10;
        assert_eq!((type_info(&c).text.as_str(), type_info(&c).look), ("steady carrier", Look::Dim));
        c.observations = 2;
        assert_eq!(type_info(&c).text, "unknown");
        let mut m = *air;
        m.tally.add(Snap { ident: Ident::Dmr, confidence: 95, extra: 2 });
        assert_eq!(type_info(&m).text, "DMR");
        assert!(type_info(&m).detail.contains("colour code 1"));
        assert_eq!(type_info(&m).why_not, "DMR, CC 1, digital voice: nothing to listen to");
        // Every column text is short (the column never truncates).
        for t in [&type_info(&m), &type_info(&c), &type_info(&d), &type_info(&r), &type_info(air), &type_info(tetra)] {
            assert!(t.text.chars().count() <= 14, "{}", t.text);
        }
        assert_eq!(state_label(tetra), "confirmed");
        assert_eq!(state_label(air), "not confirmed");
        // Default filter and the toggles.
        let none = Show::default();
        assert!(visible(tetra, none));
        assert!(!visible(air, none));
        assert!(visible(air, Show { unconfirmed: true, ..none }));
        // A fragment of a TV multiplex: the wide group, labelled with it; a
        // narrow strong voice there is shown normally.
        let mut tv = *tetra;
        tv.centre_hz = 474_000_000.0;
        tv.tally = Default::default();
        assert_eq!(group(&tv), Group::WideDigital);
        assert_eq!(type_label(&tv).0, "digital TV");
        assert!(!visible(&tv, Show { unrecognised: true, unconfirmed: true, noise: true, artefacts: true, wide: false }) && visible(&tv, Show { wide: true, ..none }));
        tv.tally.add(Snap { ident: Ident::VoiceFm, confidence: 95, extra: 0 });
        assert_eq!(group(&tv), Group::Confirmed);
        assert_eq!(type_label(&tv).0, "FM voice");
        // A wide, low-contrast rise in the TETRA band is noise structure.
        let mut hump = *tetra;
        hump.identification = None;
        hump.width_hz = 150_000.0;
        hump.widest_hz = 150_000.0;
        hump.snr_db = 12.0;
        assert_eq!(group(&hump), Group::Noise);
        assert!(!visible(&hump, Show { unconfirmed: true, artefacts: true, ..none }));
        assert!(visible(&hump, Show { noise: true, ..none }));
        assert_eq!(state_label(&hump), "noise floor");
        assert!(artefact_label(&hump).unwrap().contains("noise floor"));
        let mut y = *tetra;
        y.internal_check = InternalCheck::Internal;
        assert!(!visible(&y, Show { unconfirmed: true, noise: true, ..none }) && visible(&y, Show { artefacts: true, ..none }));
        assert_eq!(state_label(&y), "interference");
        assert!(artefact_label(&y).unwrap().contains("verified at another sample rate"));
        assert_eq!(artefact_short(&y), "interference", "no source known: no copy text");
        // A copy of a known station one sample rate away: short form in the
        // type column, the full sentence in the hover (and the CSV).
        y.copy_of_hz = Some(125_012_500.0);
        assert_eq!(artefact_short(&y), "copy 125.0125");
        assert_eq!(
            artefact_label(&y).unwrap(),
            "copy of the station at 125.0125 MHz, one sample rate away (receiver artefact: verified at another sample rate)"
        );
        y.internal_check = InternalCheck::VerifiedReal;
        assert_eq!(state_label(&y), "confirmed (verified)");
    }

    /// Live sources: confirmed only once verified real; recordings: the
    /// log's rule.
    #[test]
    fn live_rule_needs_verification() {
        let e = entries();
        let (air, tetra) = (&e[0], &e[1]);
        assert_eq!(group(tetra), Group::Confirmed);
        let mut t = *tetra;
        t.verify_required = true;
        assert_eq!((group(&t), state_label(&t), awaiting_check(&t)), (Group::Unconfirmed, "to be verified", true));
        // Its re-observation given up: no longer awaiting, never confirmed.
        t.check_abandoned = true;
        assert_eq!((group(&t), state_label(&t), awaiting_check(&t), unverifiable(&t)), (Group::Unconfirmed, UNVERIFIABLE, false, true));
        t.check_abandoned = false;
        assert_eq!(group_by_log_rule(&t), Group::Confirmed);
        assert!(!visible(&t, Show::default()) && visible(&t, Show { unconfirmed: true, ..Show::default() }));
        t.internal_check = InternalCheck::VerifiedReal;
        assert_eq!((group(&t), state_label(&t)), (Group::Confirmed, "confirmed (verified)"));
        t.internal_check = InternalCheck::Internal;
        assert_eq!(group(&t), Group::Artefact);
        let mut a = *air;
        a.verify_required = true;
        assert_eq!((group(&a), state_label(&a), awaiting_check(&a)), (Group::Unconfirmed, "not confirmed", false));
    }

    /// Confirmed only if present AND the content is recognised; present rows
    /// with unrecognised content are "present, content not recognised".
    #[test]
    fn confirmed_needs_recognised_content() {
        let e = entries();
        let tetra = &e[1];
        let with = |snaps: &[Snap], f: f64| {
            let mut x = *tetra;
            x.centre_hz = f;
            x.tally = Default::default();
            for s in snaps {
                x.tally.add(*s);
            }
            x
        };
        let s = |ident: Ident, extra: u16| Snap { ident, confidence: 90, extra };
        let f0 = tetra.centre_hz;
        // (entry, content recognised)
        let cases: Vec<(&str, LogEntry, bool)> = vec![
            ("FM voice", with(&[s(Ident::VoiceFm, 0)], f0), true),
            ("AM voice", with(&[s(Ident::VoiceAm, 0)], f0), true),
            ("FM radio", with(&[s(Ident::BroadcastFm, 0)], f0), true),
            ("SSB voice", with(&[s(Ident::VoiceSsb, 0)], f0), true),
            ("DMR", with(&[s(Ident::Dmr, 2)], f0), true),
            ("dPMR", with(&[s(Ident::Dpmr, 0)], f0), true),
            ("NXDN", with(&[s(Ident::Nxdn, 0)], f0), true),
            ("TETRA", with(&[s(Ident::Tetra, 0)], f0), true),
            ("digital with symbols", with(&[s(Ident::Digital, 8000), s(Ident::Digital, 8010)], f0), true),
            ("4 levels", with(&[s(Ident::Digital, 4800 | FOUR_LEVEL_FLAG)], f0), true),
            ("radiosonde", with(&[s(Ident::Digital, 4800), s(Ident::Digital, 4802)], 403_500_000.0), true),
            ("no verdict", with(&[], f0), false),
            ("nothing", with(&[s(Ident::None, 0)], f0), false),
            ("unknown", with(&[s(Ident::Unknown, 0)], f0), false),
            ("carrier", with(&[s(Ident::Carrier, 0)], f0), false),
            ("FM modulation", with(&[s(Ident::ModulationFm, 40)], f0), false),
            ("AM modulation", with(&[s(Ident::ModulationAm, 200)], f0), false),
            ("digital without symbols", with(&[s(Ident::Digital, 0)], f0), false),
            ("4 levels without symbols", with(&[s(Ident::Digital, FOUR_LEVEL_FLAG)], f0), false),
            ("P25", with(&[s(Ident::P25, 0)], f0), true),
        ];
        assert_eq!(type_info(&cases[10].1).text, "radiosonde");
        for (name, x, rec) in cases {
            assert_eq!(group_by_log_rule(&x), Group::Confirmed, "{name}");
            assert_eq!(content_recognised(&x), rec, "{name}");
            // (a) A recording: the log's rule decides presence.
            assert!(!x.verify_required);
            let want = if rec { (Group::Confirmed, "confirmed") } else { (Group::Unconfirmed, PRESENT_UNRECOGNISED) };
            assert_eq!((group(&x), state_label(&x)), want, "{name}, recording");
            assert!(!awaiting_check(&x), "{name}");
            // (b) Live, verified real.
            let mut v = x;
            v.verify_required = true;
            v.internal_check = InternalCheck::VerifiedReal;
            let want = if rec { (Group::Confirmed, "confirmed (verified)") } else { (Group::Unconfirmed, PRESENT_UNRECOGNISED) };
            assert_eq!((group(&v), state_label(&v)), want, "{name}, live verified");
            assert_eq!(present_unrecognised(&v), !rec, "{name}");
            assert!(!awaiting_check(&v), "{name}");
            // Shown by a toggle of their own, not by default and not by
            // the "not confirmed" one.
            assert_eq!(visible(&v, Show::default()), rec, "{name}");
            assert_eq!(visible(&v, Show { unconfirmed: true, ..Show::default() }), rec, "{name}");
            assert!(visible(&v, Show { unrecognised: true, ..Show::default() }), "{name}");
            // Live, not verified yet: "to be verified" whatever the content;
            // still a candidate for the re-observation.
            let mut p = x;
            p.verify_required = true;
            assert_eq!((group(&p), state_label(&p), awaiting_check(&p)), (Group::Unconfirmed, "to be verified", true), "{name}");
            assert!(!present_unrecognised(&p));
            assert_eq!(group_by_log_rule(&p), Group::Confirmed, "{name}");
        }
        // A row the log's rule does not confirm stays "not confirmed".
        let mut one = with(&[s(Ident::Carrier, 0)], f0);
        one.observations = 1;
        let air = &e[0];
        let mut a = *air;
        a.tally = one.tally;
        assert_eq!(state_label(&a), "not confirmed");
    }

    #[test]
    fn sorting() {
        let mut e = entries();
        sort_entries(&mut e, SortKey::Frequency);
        assert!(e[0].centre_hz < e[1].centre_hz);
        sort_entries(&mut e, SortKey::Level);
        assert_eq!(e[0].snr_db, 30.0);
        sort_entries(&mut e, SortKey::Activity);
        assert_eq!(e[0].observations, 2);
    }

    #[test]
    fn csv_format() {
        let e = entries();
        let csv = to_csv(&e, 1, |x| (x.centre_hz, None));
        let lines: Vec<&str> = csv.lines().collect();
        assert!(lines[0].starts_with("\u{feff}frequency_MHz;"));
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[1], "118,100000;6,0;12,0;1;1;1;0;0;not confirmed;to be analysed;width 6.0 kHz;Airband;;");
        assert!(
            lines[2].starts_with("390,012500;22,0;30,0;2;2;1;0;0;confirmed;TETRA;TETRA sync recognised · width 22.0 kHz · 1 snapshot of 1 in agreement;TETRA (emergency services);"),
            "{}",
            lines[2]
        );
        assert_eq!(csv_field("a;b \"c\""), "\"a;b \"\"c\"\"\"");
    }

    /// A telemetry row: its name, not green, recognised content; with
    /// measured speech it stays a voice and the detail says it.
    #[test]
    fn telemetry_row() {
        let mut x = entries()[1];
        x.tally = Default::default();
        x.tally.add(Snap { ident: Ident::ModulationFm, confidence: 90, extra: 0 });
        x.tally.note_tlm_hint();
        assert_eq!((type_info(&x).text.as_str(), content_recognised(&x)), ("FM modulation", false), "a hint names nothing");
        x.tally.note_telemetry();
        let t = type_info(&x);
        assert_eq!((t.text.as_str(), t.look, t.mode), ("Telemetry 300 Bd", Look::Normal, None));
        assert_eq!(t.text, etere_dsp::data::DataSystem::Tlm.name());
        assert!(t.hover.starts_with("Telemetry at 300 baud: the messages are read by tuning it (Digital tab)."), "{}", t.hover);
        assert_eq!(t.detail, "valid message received · width 22.0 kHz");
        assert_eq!((group(&x), state_label(&x), identity_short(&x)), (Group::Confirmed, "confirmed", None));
        assert_eq!(settled_text(x.tally.settled().unwrap()), TELEMETRY);
        x.tally.add(Snap { ident: Ident::VoiceFm, confidence: 100, extra: 0 });
        let t = type_info(&x);
        assert_eq!((t.text.as_str(), t.look, t.mode), ("FM voice", Look::Listenable, Some(Mode::Nfm)));
        assert!(t.detail.starts_with("speech detected · telemetry 300 Bd too · "), "{}", t.detail);
        let mut d = entries()[1];
        d.tally = Default::default();
        d.tally.note_telemetry();
        d.tally.add(Snap { ident: Ident::Dmr, confidence: 95, extra: 6 });
        assert_eq!(type_column(&d, &type_info(&d)), "DMR CC 5");
        assert!(type_info(&d).detail.starts_with("colour code 5 · telemetry 300 Bd too · "), "{}", type_info(&d).detail);
    }

    /// "voice" on a DMR row once a voice sync was seen in any observation;
    /// the window's type column and the CSV's agree.
    #[test]
    fn dmr_voice_label() {
        use etere_dsp::ident::DMR_VOICE_FLAG;
        let mut m = entries()[1];
        m.tally = Default::default();
        let dmr = |extra| Snap { ident: Ident::Dmr, confidence: 95, extra };
        m.tally.add(dmr(13));
        let ti = type_info(&m);
        assert_eq!(identity_short(&m).as_deref(), Some("CC 12"));
        assert_eq!(type_column(&m, &ti), "DMR CC 12");
        assert!(ti.hover.contains("so far only data or signalling seen"), "{}", ti.hover);
        m.tally.add(dmr(13 | DMR_VOICE_FLAG));
        // Later data-only looks keep it.
        for _ in 0..8 {
            m.tally.add(dmr(13));
        }
        let ti = type_info(&m);
        assert_eq!(identity_short(&m).as_deref(), Some("CC 12 voice"));
        assert_eq!(type_column(&m, &ti), "DMR CC 12 voice");
        assert!(ti.hover.contains("voice was seen") && ti.hover.contains("Digital tab"), "{}", ti.hover);
        assert_eq!(ti.text, "DMR", "the click still tunes it as DMR");
        let csv = to_csv(&[m], 1, |x| (x.centre_hz, None));
        let row = csv.lines().nth(1).unwrap();
        assert_eq!(row.split(';').nth(9), Some(type_column(&m, &ti).as_str()), "{row}");
        // A row that only saw data: no "voice", and no "data" either.
        let mut d = m;
        d.tally = Default::default();
        d.tally.add(dmr(14));
        let ti = type_info(&d);
        let csv = to_csv(&[d], 1, |x| (x.centre_hz, None));
        assert_eq!(csv.lines().nth(1).unwrap().split(';').nth(9), Some("DMR CC 13"));
        assert_eq!(type_column(&d, &ti), "DMR CC 13");
        // "clear" / "encrypted" only from a checksum-valid voice LC (the
        // snapshot's flags), kept for good, both when both were declared.
        use etere_dsp::ident::{DMR_CLEAR_FLAG, DMR_ENCRYPTED_FLAG};
        let mut c = m;
        c.tally.add(dmr(13 | DMR_VOICE_FLAG | DMR_CLEAR_FLAG));
        c.tally.add(dmr(13));
        assert_eq!(type_column(&c, &type_info(&c)), "DMR CC 12 voice clear");
        let mut x = d;
        x.tally.add(dmr(14 | DMR_ENCRYPTED_FLAG));
        assert_eq!(type_column(&x, &type_info(&x)), "DMR CC 13 voice encrypted");
        assert_eq!(x.tally.settled().unwrap().extra & 0x1F, 14, "the flags are not part of the colour code");
        c.tally.add(dmr(13 | DMR_ENCRYPTED_FLAG));
        assert_eq!(type_column(&c, &type_info(&c)), "DMR CC 12 voice clear and encrypted");
    }
}
