//! Italian texts of the DMR and TETRA decoders' events, shared by the test
//! modes (`--dmr-test`, `--tetra-test`) and the window's "Digitale" tab.
//!
//! The wording follows the decoders' rules: "cifrato" only for what the
//! transmission declares in a checksum-valid field, otherwise "non
//! decodificato".

use crate::dmr::{CallInfo, CallSummary, CsbkKind, Declaration, DmrEvent, Dpf, Event, Failure, Field, LcOrigin, Mode, Privacy};
use crate::tetra::NetworkId;
use crate::tetra_pdu::{Call, EncryptedPdu, Sds};

pub fn mode_name(m: Mode) -> &'static str {
    match m {
        Mode::Bs => "BS",
        Mode::Ms => "MS",
        Mode::Direct => "direct",
    }
}

pub fn slot_text(s: Option<u8>) -> String {
    s.map(|n| format!(", slot {n}")).unwrap_or_default()
}

pub fn privacy_text(p: Privacy) -> String {
    match p {
        Privacy::Clear => "clear".into(),
        Privacy::Declared(Declaration::PiHeader { algorithm, key_id }) => format!("encrypted (declared: algorithm 0x{algorithm:02X}, key {key_id}): not decoded"),
        Privacy::Declared(Declaration::LcPrivacy(o)) => format!(
            "encrypted (declared in the {}): not decoded",
            match o {
                LcOrigin::Header => "header LC",
                LcOrigin::Terminator => "terminator LC",
                LcOrigin::Embedded => "embedded LC",
            }
        ),
        Privacy::EmbIndicator => "not decoded (protection indicator in the EMB, with no PI header or LC declaring it)".into(),
        Privacy::Unknown => "protection not declared yet".into(),
    }
}

/// One word for the state of a call: "in chiaro", "cifrato" (declared) or
/// "non decodificato" (anything else).
pub fn privacy_short(p: Privacy) -> &'static str {
    match p {
        Privacy::Clear => "clear",
        Privacy::Declared(_) => "encrypted",
        Privacy::EmbIndicator | Privacy::Unknown => "not decoded",
    }
}

/// ("group 1201" / "private to 7", source) of a call with a valid LC.
pub fn who(c: &CallInfo) -> Option<(String, String)> {
    let lc = c.lc?;
    let kind = if lc.is_group() { format!("group {}", lc.target) } else { format!("private to {}", lc.target) };
    Some((kind, lc.source.to_string()))
}

pub fn field_text(f: Field) -> &'static str {
    match f {
        Field::PiHeader => "PI header not decoded",
        Field::VoiceHeader => "header not decoded",
        Field::Terminator => "terminator not decoded",
        Field::Csbk => "CSBK not decoded",
        Field::DataHeader => "data header not decoded",
        Field::DataBlock => "data block not decoded",
        Field::DataPacket => "data packet not decoded",
        Field::EmbeddedLc => "embedded LC not decoded",
        Field::Rate1Data => "rate 1 data not decoded",
    }
}

pub fn failure_text(f: Failure) -> &'static str {
    match f {
        Failure::Fec => "too many errors",
        Failure::Crc => "bad CRC",
        Failure::Incomplete => "incomplete",
        Failure::Unsupported => "not handled",
    }
}

/// The end-of-call line.
pub fn call_end_text(s: &CallSummary, slot: &str) -> String {
    if s.frames == 0 {
        return format!("voice: no frames{slot}");
    }
    let why = match s.privacy {
        Privacy::Declared(_) => "encrypted",
        Privacy::EmbIndicator => "protected according to the EMB",
        _ => "without a valid LC saying whether they are clear",
    };
    let held = if s.withheld > 0 { format!(", {} not decoded ({why})", s.withheld) } else { String::new() };
    format!("voice: {} AMBE frames, {} without errors, corrected bits {}{held}{slot}", s.frames, s.frames_clean, s.corrected_bits)
}

/// The line of a DMR event; `None` for voice frames (they are audio).
pub fn dmr_event_text(e: &DmrEvent) -> Option<String> {
    let slot = slot_text(e.slot);
    Some(match &e.event {
        Event::Carrier { colour_code, mode } => format!("DMR: colour code {colour_code} ({}){slot}", mode_name(*mode)),
        Event::Call(c) => {
            let state = privacy_text(c.privacy);
            match (who(c), c.lc) {
                (Some((kind, src)), Some(lc)) => {
                    let mut extra = String::new();
                    if lc.emergency() {
                        extra.push_str(", emergency");
                    }
                    if lc.broadcast() {
                        extra.push_str(", broadcast");
                    }
                    if lc.fid != 0 {
                        extra.push_str(&format!(", FID {}", lc.fid));
                    }
                    format!("call: {kind} from {src}, {state}{extra}{slot}")
                }
                _ => format!("call: identity not received, {state}{slot}"),
            }
        }
        Event::CallEnd(s) => call_end_text(s, &slot),
        Event::UnverifiedCall { lc, readings, privacy } => {
            let kind = if lc.is_group() { format!("group {}", lc.target) } else { format!("private to {}", lc.target) };
            format!(
                "call: {kind} from {}, identity not verified (non-standard checksum, read the same {readings} times), {}{slot}",
                lc.source,
                privacy_text(*privacy)
            )
        }
        Event::Voice(_) => return None,
        Event::Pi(pi) => format!("PI header: algorithm 0x{:02X}, key {}, destination {}{slot}", pi.algorithm, pi.key_id, pi.destination),
        Event::Csbk(c) => {
            let s = match c.kind() {
                CsbkKind::Preamble { data, group, target, source, .. } => {
                    let what = if data { "data" } else { "CSBK" };
                    let to = if group { "group" } else { "individual" };
                    format!("CSBK: opcode 61 ({what} preamble, {to}), FID 0, from {source} to {target}")
                }
                CsbkKind::UnitVoiceRequest { target, source } => format!("CSBK: opcode 4 (private call request), FID 0, from {source} to {target}"),
                CsbkKind::UnitVoiceAnswer { target, source } => format!("CSBK: opcode 5 (private call answer), FID 0, from {source} to {target}"),
                CsbkKind::Nack { reason, target, source } => format!("CSBK: opcode 38 (refusal, reason {reason}), FID 0, from {source} to {target}"),
                CsbkKind::BsActivation { bs, source } => format!("CSBK: opcode 56 (repeater activation {bs}), FID 0, from {source}"),
                CsbkKind::ChannelTiming => "CSBK: opcode 7 (channel timing), FID 0".to_string(),
                CsbkKind::Other => format!("CSBK: opcode {}, FID {}", c.opcode, c.fid),
            };
            format!("{s}{slot}")
        }
        Event::OtherLc { lc, origin } => {
            let o = match origin {
                LcOrigin::Header => "header",
                LcOrigin::Terminator => "terminator",
                LcOrigin::Embedded => "embedded",
            };
            let p = if lc.protect { ", protected (not read)" } else { "" };
            format!("LC ({o}): FLCO {}, FID {}{p}{slot}", lc.flco, lc.fid)
        }
        Event::DataHeader(h) => {
            let kind = match h.dpf {
                Dpf::Udt => "UDT".to_string(),
                Dpf::Response => "response".to_string(),
                Dpf::Unconfirmed => "unconfirmed data".to_string(),
                Dpf::Confirmed => "confirmed data".to_string(),
                Dpf::ShortDefined => "defined short data".to_string(),
                Dpf::ShortRaw => "raw short data".to_string(),
                Dpf::Proprietary => "proprietary".to_string(),
                Dpf::Other(n) => format!("format {n}"),
            };
            let to = if h.group { "group " } else { "" };
            if matches!(h.dpf, Dpf::Proprietary | Dpf::Udt | Dpf::Other(_)) {
                format!("data header: {kind}, SAP {}{slot}", h.sap)
            } else {
                format!("data header: {kind}, SAP {}, from {} to {to}{}, blocks {}{slot}", h.sap, h.source, h.destination, h.blocks)
            }
        }
        Event::Data { header, payload, text } => {
            let to = if header.group { "group " } else { "" };
            match text {
                Some(s) => format!("text from {} to {to}{}: \"{}\"{slot}", header.source, header.destination, s.replace('"', "'")),
                None => format!("data from {} to {to}{}: {} bytes{slot}", header.source, header.destination, payload.len()),
            }
        }
        Event::TalkerAlias(s) => format!("alias: \"{s}\"{slot}"),
        Event::Gps(g) => format!("position: lat {:.5}, lon {:.5}, error {}{slot}", g.latitude, g.longitude, g.position_error),
        Event::ShortLc(v) => format!("CACH short LC: SLCO {}, data {:06X}", v >> 24, v & 0xFF_FFFF),
        Event::Undecoded { field, why } => format!("{} ({}){slot}", field_text(*field), failure_text(*why)),
    })
}

// ------------------------------------------------------------------ TETRA

pub fn yes(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

pub fn tetra_network_text(id: NetworkId) -> String {
    format!("TETRA: network {}-{}, colour code {}", id.mcc, id.mnc, id.colour_code)
}

pub fn comm_type_text(t: Option<u8>) -> &'static str {
    match t {
        Some(0) => "individual",
        Some(1) => "group",
        Some(2) => "acknowledged group",
        Some(3) => "broadcast",
        _ => "type not read",
    }
}

/// "in chiaro (modo 0)" / "cifrata (modo N)": the MAC-RESOURCE encryption
/// mode of the call's PDUs (CRC-valid blocks only).
pub fn tetra_mode_text(mac_mode: u8) -> String {
    if mac_mode == 0 {
        "clear (mode 0)".to_string()
    } else {
        format!("encrypted (mode {mac_mode})")
    }
}

/// The full line of a call, as `--tetra-test` prints it.
pub fn tetra_call_text(c: &Call) -> String {
    format!(
        "call {}: {}, D-SETUP MAC address {}, calling {}, talkers {:?}, usage marker {}, timeslots {}, PDU {}; signalling: {}; service encryption flag: {}; encryption control in D-TX-GRANTED: {}{}",
        c.id,
        comm_type_text(c.comm_type),
        c.addressed.map_or("-".into(), |v| v.to_string()),
        c.calling.map_or("-".into(), |v| v.to_string()),
        c.talkers,
        c.usage_marker.map_or("-".into(), |v| v.to_string()),
        c.timeslots.map_or("-".into(), |v| format!("{v:04b}")),
        c.pdus.join(" "),
        tetra_mode_text(c.mac_mode),
        c.service_encryption.map_or("not read", yes),
        c.tx_encryption.map_or("not read", yes),
        c.disconnect_cause.map(|d| format!("; release cause {d}")).unwrap_or_default()
    )
}

/// A short line of a call for the event list and the "current call" line.
pub fn tetra_call_short(c: &Call) -> String {
    let mut s = format!("call {} {}", c.id, comm_type_text(c.comm_type));
    if let Some(a) = c.addressed {
        s.push_str(&format!(" to {a}"));
    }
    if let Some(f) = c.calling {
        s.push_str(&format!(" from {f}"));
    }
    if !c.talkers.is_empty() {
        let t: Vec<String> = c.talkers.iter().map(|v| v.to_string()).collect();
        s.push_str(&format!(", talking {}", t.join(", ")));
    }
    if let Some(p) = c.pdus.last() {
        s.push_str(&format!(" ({p})"));
    }
    s.push_str(&format!("; signalling {}", tetra_mode_text(c.mac_mode)));
    if c.service_encryption == Some(true) {
        s.push_str("; service encryption flag: yes");
    }
    s
}

pub fn tetra_status_text(from: Option<u32>, to: Option<u32>, status: u16) -> String {
    format!("status {status:#06x} from {} to {}", from.map_or("-".into(), |v| v.to_string()), to.map_or("-".into(), |v| v.to_string()))
}

pub fn tetra_sds_text(m: &Sds) -> String {
    format!(
        "SDS type {} from {} to {}{}: {} [data: {}]",
        m.kind,
        m.from.map_or("-".into(), |v| v.to_string()),
        m.to.map_or("-".into(), |v| v.to_string()),
        m.protocol.map(|p| format!(" (protocol {p:#04x})")).unwrap_or_default(),
        m.content,
        m.raw
    )
}

/// A PDU the transmission declares encrypted (MAC-RESOURCE encryption mode
/// != 0 in a CRC-valid block): only its clear header.
pub fn tetra_encrypted_text(e: &EncryptedPdu) -> String {
    match e.address {
        Some(a) => format!(
            "encrypted PDU (mode {}, declared in the MAC-RESOURCE) for {} {}{}: not decoded",
            e.mode,
            a.kind_name(),
            a.value,
            a.usage_marker.map(|m| format!(", usage marker {m}")).unwrap_or_default()
        ),
        None => format!("encrypted PDU (mode {}, declared in the MAC-RESOURCE), address not read: not decoded", e.mode),
    }
}
