//! TETRA V+D downlink upper MAC, LLC, MLE and CMCE (ETSI EN 300 392-2
//! clauses 14, 18, 21, 22, 29), clear signalling only.
//!
//! Input: type-1 bits of signalling blocks whose CRC-16 was exact (from
//! [`crate::tetra_mac::LowerMac`]). Every field is read at the position the
//! standard gives; nothing is guessed. A PDU that does not parse is counted
//! as "non decodificato" with the reason.
//!
//! Encryption: a PDU is "encrypted" only when its MAC-RESOURCE header (read
//! from a block with an exact CRC) carries encryption mode != 0. Its TM-SDU
//! is then never interpreted: only the clear MAC header fields (address
//! type, address, usage marker) are kept. The cell's SYSINFO "air interface
//! encryption service" bit is reported as such and says nothing about one
//! call. There is no key handling and no decryption of any kind here.

use std::collections::BTreeMap;

/// Logical channel a block came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    /// Block 2 of a synchronisation burst.
    Bnch,
    /// Half-slot signalling block of a normal burst.
    SchHd,
    /// Full-slot signalling block.
    SchF,
    /// Stolen half slot of a traffic slot.
    Stch,
}

/// What the lower MAC needs back from a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockOutcome {
    /// MAC-RESOURCE length indication 111110: the second half slot is
    /// stolen too (signalling, not speech).
    pub second_half_stolen: bool,
}

// ---------------------------------------------------------------------------
// SYSINFO (clause 21.4.4.1, MAC-BROADCAST with broadcast type 00, and the
// D-MLE-SYSINFO in its TM-SDU, clause 18.4.2.2).

/// The SYSINFO fields that stay the same from one copy to the next (the
/// hyperframe number / cipher key identifier and the optional field, which
/// alternates between multiframes, are left out).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SysInfo {
    pub main_carrier: u16,
    pub band: u8,
    /// Offset code: 0 = 0, 1 = +6.25 kHz, 2 = -6.25 kHz, 3 = +12.5 kHz.
    pub offset: u8,
    pub duplex_spacing: u8,
    pub reverse_operation: bool,
    pub secondary_control_channels: u8,
    pub ms_txpwr_max: u8,
    pub rxlev_access_min: u8,
    pub access_parameter: u8,
    pub radio_downlink_timeout: u8,
    /// Hyperframe / cipher key flag: 0 = hyperframe number follows, 1 =
    /// common cipher key identifier follows.
    pub cck_flag: bool,
    pub location_area: u16,
    pub subscriber_class: u16,
    /// BS service details, 12 bits (clause 18.5.2).
    pub services: u16,
}

pub const SYSINFO_BITS: usize = 124;

impl SysInfo {
    /// Parses a MAC-BROADCAST SYSINFO PDU (124 bits from the PDU start).
    pub fn parse(b: &[u8]) -> Option<SysInfo> {
        if b.len() < SYSINFO_BITS || f(b, 0, 2) != 2 || f(b, 2, 2) != 0 {
            return None;
        }
        Some(SysInfo {
            main_carrier: f(b, 4, 12) as u16,
            band: f(b, 16, 4) as u8,
            offset: f(b, 20, 2) as u8,
            duplex_spacing: f(b, 22, 3) as u8,
            reverse_operation: b[25] == 1,
            secondary_control_channels: f(b, 26, 2) as u8,
            ms_txpwr_max: f(b, 28, 3) as u8,
            rxlev_access_min: f(b, 31, 4) as u8,
            access_parameter: f(b, 35, 4) as u8,
            radio_downlink_timeout: f(b, 39, 4) as u8,
            cck_flag: b[43] == 1,
            // 44..60 hyperframe number or CCK id, 60..62 optional field
            // flag, 62..82 optional field; then the TM-SDU (D-MLE-SYSINFO).
            location_area: f(b, 82, 14) as u16,
            subscriber_class: f(b, 96, 16) as u16,
            services: f(b, 112, 12) as u16,
        })
    }

    fn service(&self, i: u32) -> bool {
        self.services >> (11 - i) & 1 == 1
    }
    pub fn registration_mandatory(&self) -> bool {
        self.service(0)
    }
    pub fn voice_service(&self) -> bool {
        self.service(6)
    }
    pub fn circuit_data_service(&self) -> bool {
        self.service(7)
    }
    pub fn sndcp_service(&self) -> bool {
        self.service(9)
    }
    /// "Air interface encryption service": the cell declares the service.
    pub fn encryption_service(&self) -> bool {
        self.service(10)
    }

    pub fn offset_hz(&self) -> f64 {
        [0.0, 6_250.0, -6_250.0, 12_500.0][self.offset as usize & 3]
    }

    /// Downlink frequency of the main carrier (clause 21.5.2: band x 100 MHz
    /// + carrier x 25 kHz + offset), Hz.
    pub fn main_carrier_hz(&self) -> f64 {
        self.band as f64 * 100e6 + self.main_carrier as f64 * 25e3 + self.offset_hz()
    }
}

// ---------------------------------------------------------------------------

fn f(b: &[u8], from: usize, len: usize) -> u32 {
    b[from..from + len].iter().fold(0u32, |a, &x| (a << 1) | x as u32)
}

/// Sequential reader over type-1 bits.
struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

type R<T> = Result<T, &'static str>;

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Rd { b, p: 0 }
    }
    fn left(&self) -> usize {
        self.b.len() - self.p
    }
    fn get(&mut self, n: usize) -> R<u32> {
        if self.left() < n {
            return Err("truncated PDU");
        }
        let v = f(self.b, self.p, n);
        self.p += n;
        Ok(v)
    }
    fn flag(&mut self) -> R<bool> {
        Ok(self.get(1)? == 1)
    }
    /// Type-2 element: P-bit then the element when present.
    fn opt(&mut self, n: usize) -> R<Option<u32>> {
        if self.flag()? {
            Ok(Some(self.get(n)?))
        } else {
            Ok(None)
        }
    }
    fn rest(&self) -> &'a [u8] {
        &self.b[self.p..]
    }
}

/// Bits of a MAC PDU from its length indication (octets, header included,
/// clause 21.4.3.1); the last octet of a block that is not a whole number
/// of octets (SCH/HD 124 bits, SCH/F 268) may be partial.
fn pdu_len(li: u32, block: usize) -> Option<usize> {
    let n = 8 * li as usize;
    if li == 0 || n >= block + 8 {
        return None;
    }
    Some(n.min(block))
}

/// Length after removing fill bits (a 1 followed by zeros at the end).
fn strip_fill(b: &[u8]) -> R<usize> {
    b.iter().rposition(|&x| x == 1).ok_or("fill bits without a final 1")
}

/// Address of a MAC-RESOURCE (clause 21.4.3.1, address type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MacAddress {
    /// 1 SSI, 2 event label, 3 USSI, 4 SMI, 5 SSI + event label, 6 SSI +
    /// usage marker, 7 SMI + event label.
    pub kind: u8,
    /// SSI / USSI / SMI (24 bits), or the event label for kind 2.
    pub value: u32,
    pub event_label: Option<u16>,
    pub usage_marker: Option<u8>,
}

impl MacAddress {
    pub fn kind_name(&self) -> &'static str {
        match self.kind {
            1 => "SSI",
            2 => "event label",
            3 => "USSI",
            4 => "SMI",
            5 => "SSI + label",
            6 => "SSI + usage marker",
            _ => "SMI + label",
        }
    }
}

/// Channel allocation element (clause 21.5.2), basic part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChanAlloc {
    /// 0 replace, 1 additional, 2 quit and go, 3 replace + CSS channel.
    pub alloc_type: u8,
    /// Timeslots assigned, bit 3 = timeslot 1.
    pub timeslots: u8,
    /// 1 downlink only, 2 uplink only, 3 both (0 = augmented, not parsed).
    pub up_down: u8,
    pub carrier: u16,
    /// Extended carrier numbering: band, offset code, duplex spacing, reverse.
    pub extended: Option<(u8, u8, u8, bool)>,
}

fn chan_alloc(r: &mut Rd) -> R<ChanAlloc> {
    let alloc_type = r.get(2)? as u8;
    let timeslots = r.get(4)? as u8;
    let up_down = r.get(2)? as u8;
    let _clch = r.get(1)?;
    let _cell_change = r.get(1)?;
    let carrier = r.get(12)? as u16;
    let extended = if r.flag()? { Some((r.get(4)? as u8, r.get(2)? as u8, r.get(3)? as u8, r.flag()?)) } else { None };
    let monitoring = r.get(2)?;
    if monitoring == 0 {
        r.get(2)?;
    }
    if up_down == 0 {
        return Err("augmented channel allocation (not handled)");
    }
    Ok(ChanAlloc { alloc_type, timeslots, up_down, carrier, extended })
}

/// A PDU sent encrypted (MAC-RESOURCE encryption mode != 0): only its clear
/// header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncryptedPdu {
    pub mode: u8,
    pub address: Option<MacAddress>,
    pub timeslot: Option<u8>,
}

/// What a PDU declares about the encryption of a traffic channel (for the
/// traffic decoding, see `tetra_voice`): collected only when
/// [`UpperMac::declarations`] is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declaration {
    /// The usage marker it names (the traffic channel's assignment).
    pub marker: Option<u8>,
    /// The timeslot it was received on (1..=4) and whether on the stolen
    /// half of a traffic slot (the traffic channel's own signalling).
    pub slot: Option<u8>,
    pub stch: bool,
    pub kind: DeclKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclKind {
    /// A MAC-RESOURCE with encryption mode != 0.
    EncryptedPdu { mode: u8, address: Option<u32> },
    /// A call PDU with the basic service encryption flag (`service`) or
    /// the encryption control of D-TX-GRANTED.
    CallFlag { call: u16, encrypted: bool, service: bool, pdu: &'static str },
    /// D-RELEASE of a call.
    Release { call: u16 },
}

/// One call, as seen in the clear CMCE signalling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Call {
    pub id: u16,
    /// Communication type from the basic service information: 0 point to
    /// point (individual), 1 point to multipoint (group), 2 group with
    /// acknowledgement, 3 broadcast.
    pub comm_type: Option<u8>,
    /// Address of the MAC-RESOURCE carrying the D-SETUP (for a group call
    /// the GSSI).
    pub addressed: Option<u32>,
    pub calling: Option<u32>,
    /// Transmitting parties of D-TX-GRANTED.
    pub talkers: Vec<u32>,
    pub usage_marker: Option<u8>,
    /// Basic service "encryption flag" as transmitted in D-SETUP /
    /// D-CONNECT / D-CALL-PROCEEDING.
    pub service_encryption: Option<bool>,
    /// "Encryption control" of D-TX-GRANTED.
    pub tx_encryption: Option<bool>,
    /// The CMCE PDU that last carried one of the two encryption fields
    /// above (where a declaration of clear or encrypted came from).
    pub encryption_pdu: Option<&'static str>,
    /// Highest MAC encryption mode of the PDUs about this call.
    pub mac_mode: u8,
    /// CMCE PDU names seen, in order (repeats collapsed).
    pub pdus: Vec<&'static str>,
    pub disconnect_cause: Option<u8>,
    /// Timeslots of the channel allocation that came with it.
    pub timeslots: Option<u8>,
}

/// One SDS message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sds {
    /// Short data type 1..=4.
    pub kind: u8,
    pub from: Option<u32>,
    pub to: Option<u32>,
    pub protocol: Option<u8>,
    /// What it says, or why it is not decoded.
    pub content: String,
    /// The user-defined data as transmitted, hexadecimal (the last octet
    /// padded with zeros when the length is not a whole number of octets).
    pub raw: String,
}

/// Counters of one carrier.
#[derive(Clone, Debug, Default)]
pub struct PduStats {
    pub blocks: u64,
    pub mac_resource: u64,
    pub null_pdu: u64,
    pub mac_frag: u64,
    pub mac_end: u64,
    /// MAC-BROADCAST: SYSINFO, ACCESS-DEFINE, SYSINFO-DA, reserved.
    pub broadcast: [u64; 4],
    pub d_blck: u64,
    /// Non-null MAC-RESOURCE by encryption mode.
    pub mode: [u64; 4],
    /// MAC-FRAG / MAC-END continuing an encrypted MAC-RESOURCE.
    pub encrypted_continuation: u64,
    /// TM-SDUs given to the LLC (whole, or reassembled from fragments).
    pub tm_sdu: u64,
    /// Clear MAC-RESOURCE / MAC-END without a TM-SDU (only MAC elements:
    /// slot granting, channel allocation, power control).
    pub empty_sdu: u64,
    pub reassembled: u64,
    pub llc: [u64; 16],
    pub fcs_ok: u64,
    pub fcs_bad: u64,
    pub mle: [u64; 8],
    pub cmce: [u64; 32],
    pub sds: [u64; 4],
    pub not_decoded: BTreeMap<String, u64>,
}

pub const LLC_NAMES: [&str; 16] = [
    "BL-ADATA",
    "BL-DATA",
    "BL-UDATA",
    "BL-ACK",
    "BL-ADATA+FCS",
    "BL-DATA+FCS",
    "BL-UDATA+FCS",
    "BL-ACK+FCS",
    "AL-SETUP",
    "AL-DATA/AL-FINAL",
    "AL-UDATA/AL-UFINAL",
    "AL-ACK/AL-RNR",
    "AL-RECONNECT",
    "supplementary LLC",
    "layer 2 signalling",
    "AL-DISC",
];

pub const MLE_NAMES: [&str; 8] = ["reserved 0", "MM", "CMCE", "reserved 3", "SNDCP", "MLE", "TETRA management", "reserved 7"];

pub fn cmce_name(t: usize) -> &'static str {
    const N: [&str; 17] = [
        "D-ALERT",
        "D-CALL-PROCEEDING",
        "D-CONNECT",
        "D-CONNECT-ACKNOWLEDGE",
        "D-DISCONNECT",
        "D-INFO",
        "D-RELEASE",
        "D-SETUP",
        "D-STATUS",
        "D-TX-CEASED",
        "D-TX-CONTINUE",
        "D-TX-GRANTED",
        "D-TX-WAIT",
        "D-TX-INTERRUPT",
        "D-CALL-RESTORE",
        "D-SDS-DATA",
        "D-FACILITY",
    ];
    match t {
        0..=16 => N[t],
        31 => "CMCE FUNCTION NOT SUPPORTED",
        _ => "CMCE reserved",
    }
}

/// Context of the PDU being parsed (from its MAC header).
#[derive(Clone, Copy, Debug)]
struct Ctx {
    address: Option<MacAddress>,
    mode: u8,
    timeslots: Option<u8>,
}

/// A fragmented MAC-RESOURCE being reassembled.
struct Frag {
    bits: Vec<u8>,
    ctx: Ctx,
}

/// Longest TM-SDU kept while reassembling (bits).
const FRAG_MAX: usize = 8 * 1024;
/// Records kept (calls, SDS, encrypted PDUs, trace lines).
const KEEP: usize = 2_000;

/// Upper MAC and above for one carrier.
pub struct UpperMac {
    frag: [Option<Frag>; 5],
    pub stats: PduStats,
    /// Distinct SYSINFO contents with the number of copies.
    pub sysinfo: BTreeMap<SysInfo, u64>,
    pub calls: Vec<Call>,
    pub sds: Vec<Sds>,
    pub encrypted: Vec<EncryptedPdu>,
    /// D-STATUS: (calling party, addressed party, pre-coded status).
    pub status: Vec<(Option<u32>, Option<u32>, u16)>,
    /// The latest SYSINFO's "encryption service" (the cell offers air
    /// interface encryption); None before the first SYSINFO.
    pub cell_encryption: Option<bool>,
    /// Encryption declarations for the traffic decoding (None: not
    /// collected); the caller drains them.
    pub declarations: Option<Vec<Declaration>>,
    /// Per-PDU trace lines (when `trace` is set).
    pub trace: bool,
    pub log: Vec<String>,
    /// The block being parsed, as text (trace only).
    cur: String,
    /// Timeslot (0: unknown) and channel of the block being parsed.
    cur_slot: u8,
    cur_stch: bool,
}

impl Default for UpperMac {
    fn default() -> Self {
        Self::new()
    }
}

impl UpperMac {
    pub fn new() -> Self {
        UpperMac {
            frag: std::array::from_fn(|_| None),
            stats: PduStats::default(),
            sysinfo: BTreeMap::new(),
            calls: Vec::new(),
            sds: Vec::new(),
            encrypted: Vec::new(),
            status: Vec::new(),
            cell_encryption: None,
            declarations: None,
            trace: false,
            log: Vec::new(),
            cur: String::new(),
            cur_slot: 0,
            cur_stch: false,
        }
    }

    fn fail(&mut self, what: &str, why: &str) {
        *self.stats.not_decoded.entry(format!("{what}: {why}")).or_insert(0) += 1;
        let cur = std::mem::take(&mut self.cur);
        self.note(|| format!("{what}: not decoded ({why}); block {cur}"));
        self.cur = cur;
    }

    fn note(&mut self, s: impl FnOnce() -> String) {
        if self.trace && self.log.len() < 50 * KEEP {
            self.log.push(s());
        }
    }

    /// One signalling block with an exact CRC; `tn` its timeslot (1..=4)
    /// when the TDMA position is known.
    pub fn block(&mut self, b: &[u8], ch: Channel, tn: Option<u8>) -> BlockOutcome {
        self.stats.blocks += 1;
        if self.trace {
            self.cur = b.iter().map(|x| char::from(b'0' + x)).collect();
        }
        let mut out = BlockOutcome::default();
        let slot = tn.unwrap_or(0) as usize % 5;
        self.cur_slot = slot as u8;
        self.cur_stch = ch == Channel::Stch;
        let mut pos = 0usize;
        // PDU association: several MAC PDUs may share a block; the loop
        // ends at the end of the block, at a null PDU, at a PDU that runs to
        // the end and at one that does not parse.
        while b.len() - pos >= 16 || (pos == 0 && b.len() >= 4) {
            let rest = &b[pos..];
            let used = match f(rest, 0, 2) {
                0 => self.resource(rest, slot, &mut out),
                1 => {
                    if rest[2] == 0 {
                        self.frag_pdu(rest, slot)
                    } else {
                        self.end_pdu(rest, slot)
                    }
                }
                2 => {
                    self.broadcast(rest, ch);
                    None
                }
                _ => {
                    self.stats.d_blck += 1;
                    self.fail("MAC-D-BLCK / supplementary", "type not handled");
                    None
                }
            };
            match used {
                Some(n) if n > 0 && pos + n < b.len() => pos += n,
                _ => break,
            }
        }
        out
    }

    fn broadcast(&mut self, b: &[u8], ch: Channel) {
        let t = f(b, 2, 2) as usize;
        self.stats.broadcast[t] += 1;
        if t == 0 {
            match SysInfo::parse(b) {
                Some(s) => {
                    *self.sysinfo.entry(s).or_insert(0) += 1;
                    self.cell_encryption = Some(s.encryption_service());
                    self.note(|| format!("SYSINFO ({ch:?}): LA {} carrier {} band {}", s.location_area, s.main_carrier, s.band));
                }
                None => self.fail("SYSINFO", "block too short"),
            }
        }
    }

    /// MAC-RESOURCE (clause 21.4.3.1). Returns the bits used when the PDU
    /// has an explicit length, None when it ends the block.
    fn resource(&mut self, b: &[u8], slot: usize, out: &mut BlockOutcome) -> Option<usize> {
        let mut r = Rd::new(b);
        let hdr = (|| -> R<(bool, u8, u32, u8)> {
            r.get(2)?;
            let fill = r.flag()?;
            let _grant_position = r.get(1)?;
            let mode = r.get(2)? as u8;
            let _random_access = r.get(1)?;
            let li = r.get(6)?;
            let at = r.get(3)? as u8;
            Ok((fill, mode, li, at))
        })();
        let Ok((fill, mode, li, at)) = hdr else {
            self.fail("MAC-RESOURCE", "truncated PDU");
            return None;
        };
        if at == 0 {
            self.stats.null_pdu += 1;
            return None;
        }
        self.stats.mac_resource += 1;
        self.stats.mode[mode as usize] += 1;
        let addr = (|| -> R<MacAddress> {
            Ok(match at {
                2 => MacAddress { kind: 2, value: r.get(10)?, event_label: None, usage_marker: None },
                5 | 7 => {
                    let v = r.get(24)?;
                    MacAddress { kind: at, value: v, event_label: Some(r.get(10)? as u16), usage_marker: None }
                }
                6 => {
                    let v = r.get(24)?;
                    MacAddress { kind: 6, value: v, event_label: None, usage_marker: Some(r.get(6)? as u8) }
                }
                _ => MacAddress { kind: at, value: r.get(24)?, event_label: None, usage_marker: None },
            })
        })();
        if mode != 0 {
            // Encrypted: the header up to the address is read; what follows
            // it is not interpreted (only the length, to find the next PDU).
            let address = addr.ok();
            if self.encrypted.len() < KEEP {
                self.encrypted.push(EncryptedPdu { mode, address, timeslot: (slot != 0).then_some(slot as u8) });
            }
            let marker = address.and_then(|a| a.usage_marker);
            if marker.is_some() || self.cur_stch {
                self.declare(marker, DeclKind::EncryptedPdu { mode, address: address.map(|a| a.value) });
            }
            self.note(|| format!("MAC-RESOURCE encrypted: mode {mode}, address {:?}, length {li}", address.map(|a| (a.kind_name(), a.value, a.usage_marker))));
            let ctx = Ctx { address, mode, timeslots: None };
            return match li {
                0x3F => {
                    self.frag[slot] = Some(Frag { bits: Vec::new(), ctx });
                    None
                }
                0x3E => {
                    out.second_half_stolen = true;
                    None
                }
                n => pdu_len(n, b.len()),
            };
        }
        let body = (|| -> R<(MacAddress, Option<ChanAlloc>)> {
            let address = addr?;
            if r.flag()? {
                r.get(4)?; // power control element
            }
            if r.flag()? {
                r.get(8)?; // slot granting element
            }
            let ca = if r.flag()? { Some(chan_alloc(&mut r)?) } else { None };
            Ok((address, ca))
        })();
        let (address, ca) = match body {
            Ok(v) => v,
            Err(e) => {
                self.fail("MAC-RESOURCE", e);
                return None;
            }
        };
        let ctx = Ctx { address: Some(address), mode, timeslots: ca.map(|c| c.timeslots) };
        self.note(|| {
            format!(
                "MAC-RESOURCE: encryption mode {mode}, {} {}{}{}, length {li}",
                address.kind_name(),
                address.value,
                address.usage_marker.map(|u| format!(", usage marker {u}")).unwrap_or_default(),
                ca.map(|c| format!(", channel: timeslots {:04b} carrier {}", c.timeslots, c.carrier)).unwrap_or_default()
            )
        });
        // TM-SDU bounds.
        let start = r.p;
        let (end, used, frag_start) = match li {
            0 | 0x3B | 0x3C | 0x3D => {
                self.fail("MAC-RESOURCE", "reserved length indication");
                return None;
            }
            0x3E => {
                out.second_half_stolen = true;
                (b.len(), None, false)
            }
            0x3F => (b.len(), None, true),
            n => match pdu_len(n, b.len()) {
                Some(n) if n >= start => (n, Some(n), false),
                _ => {
                    self.fail("MAC-RESOURCE", "length inconsistent with the block");
                    return None;
                }
            },
        };
        let end = if fill {
            match strip_fill(&b[..end]) {
                Ok(e) if e >= start => e,
                _ => {
                    self.fail("MAC-RESOURCE", "inconsistent fill bits");
                    return used;
                }
            }
        } else {
            end
        };
        let sdu = &b[start..end];
        if frag_start {
            self.frag[slot] = Some(Frag { bits: sdu.to_vec(), ctx });
            return None;
        }
        self.frag[slot] = None;
        self.tm_sdu(sdu, ctx);
        used
    }

    /// MAC-FRAG (downlink, clause 21.4.3.2): the rest of the block.
    fn frag_pdu(&mut self, b: &[u8], slot: usize) -> Option<usize> {
        self.stats.mac_frag += 1;
        let fill = b[3] == 1;
        let end = if fill {
            match strip_fill(b) {
                Ok(e) if e >= 4 => e,
                _ => {
                    self.fail("MAC-FRAG", "inconsistent fill bits");
                    return None;
                }
            }
        } else {
            b.len()
        };
        match self.frag[slot].as_mut() {
            Some(fr) if fr.ctx.mode != 0 => self.stats.encrypted_continuation += 1,
            Some(fr) if fr.bits.len() + end - 4 <= FRAG_MAX => fr.bits.extend_from_slice(&b[4..end]),
            Some(_) => {
                self.frag[slot] = None;
                self.fail("MAC-FRAG", "fragmentation too long");
            }
            None => self.fail("MAC-FRAG", "fragment without an initial MAC-RESOURCE"),
        }
        None
    }

    /// MAC-END (downlink, clause 21.4.3.3).
    fn end_pdu(&mut self, b: &[u8], slot: usize) -> Option<usize> {
        self.stats.mac_end += 1;
        let mut r = Rd::new(b);
        let li = f(b, 5, 6.min(b.len().saturating_sub(5)));
        if self.frag[slot].as_ref().is_some_and(|fr| fr.ctx.mode != 0) {
            // End of an encrypted PDU: not interpreted.
            self.frag[slot] = None;
            self.stats.encrypted_continuation += 1;
            return pdu_len(li, b.len());
        }
        let parsed = (|| -> R<(bool, u32)> {
            r.get(3)?;
            let fill = r.flag()?;
            let _grant_position = r.get(1)?;
            let li = r.get(6)?;
            if r.flag()? {
                r.get(8)?;
            }
            if r.flag()? {
                chan_alloc(&mut r)?;
            }
            Ok((fill, li))
        })();
        let (fill, li) = match parsed {
            Ok(v) => v,
            Err(e) => {
                self.frag[slot] = None;
                self.fail("MAC-END", e);
                return None;
            }
        };
        let start = r.p;
        let n = if li == 0 || li >= 0x3B { None } else { pdu_len(li, b.len()) };
        let Some(n) = n.filter(|&n| n >= start) else {
            self.frag[slot] = None;
            self.fail("MAC-END", "length inconsistent with the block");
            return None;
        };
        let end = if fill {
            match strip_fill(&b[..n]) {
                Ok(e) if e >= start => e,
                _ => {
                    self.frag[slot] = None;
                    self.fail("MAC-END", "inconsistent fill bits");
                    return Some(n);
                }
            }
        } else {
            n
        };
        let Some(mut fr) = self.frag[slot].take() else {
            self.fail("MAC-END", "end without an initial MAC-RESOURCE");
            return Some(n);
        };
        fr.bits.extend_from_slice(&b[start..end]);
        self.stats.reassembled += 1;
        self.tm_sdu(&fr.bits, fr.ctx);
        Some(n)
    }

    /// A whole TM-SDU (LLC PDU).
    fn tm_sdu(&mut self, sdu: &[u8], ctx: Ctx) {
        if ctx.mode != 0 {
            // Encrypted: never interpreted.
            return;
        }
        if sdu.is_empty() {
            self.stats.empty_sdu += 1;
            return;
        }
        self.stats.tm_sdu += 1;
        self.note(|| format!("TM-SDU {} bit: {}", sdu.len(), sdu.iter().map(|b| char::from(b'0' + b)).collect::<String>()));
        if sdu.len() < 4 {
            self.fail("LLC", "PDU too short");
            return;
        }
        let t = f(sdu, 0, 4) as usize;
        self.stats.llc[t] += 1;
        let (hdr, fcs) = match t {
            0 | 4 => (6, t == 4),
            1 | 3 | 5 | 7 => (5, t >= 4),
            2 | 6 => (4, t == 6),
            _ => {
                self.fail("LLC", LLC_NAMES[t]);
                return;
            }
        };
        if sdu.len() < hdr + if fcs { 32 } else { 0 } {
            self.fail("LLC", "PDU too short");
            return;
        }
        let mut tl = &sdu[hdr..];
        if fcs {
            let (data, check) = tl.split_at(tl.len() - 32);
            if crc32(data) != f(check, 0, 32) {
                self.stats.fcs_bad += 1;
                self.fail("LLC", "bad FCS");
                return;
            }
            self.stats.fcs_ok += 1;
            tl = data;
        }
        if tl.is_empty() {
            // A bare BL-ACK.
            return;
        }
        if tl.len() < 3 {
            self.fail("MLE", "PDU too short");
            return;
        }
        let pd = f(tl, 0, 3) as usize;
        self.stats.mle[pd] += 1;
        if pd == 2 {
            self.cmce(&tl[3..], ctx);
        }
    }

    fn declare(&mut self, marker: Option<u8>, kind: DeclKind) {
        let (slot, stch) = (self.cur_slot, self.cur_stch);
        if let Some(d) = self.declarations.as_mut() {
            if d.len() < KEEP {
                d.push(Declaration { marker, slot: (slot != 0).then_some(slot), stch, kind });
            }
        }
    }

    fn call(&mut self, id: u16) -> &mut Call {
        match self.calls.iter().position(|c| c.id == id) {
            Some(i) => &mut self.calls[i],
            None => {
                if self.calls.len() >= KEEP {
                    self.calls.remove(0);
                }
                self.calls.push(Call { id, ..Call::default() });
                self.calls.last_mut().expect("just pushed")
            }
        }
    }

    fn cmce(&mut self, b: &[u8], ctx: Ctx) {
        if b.len() < 5 {
            self.fail("CMCE", "PDU too short");
            return;
        }
        let t = f(b, 0, 5) as usize;
        self.stats.cmce[t] += 1;
        let name = cmce_name(t);
        let mut r = Rd::new(b);
        r.p = 5;
        let res = match t {
            1 | 2 | 3 | 5 | 6 | 7 | 9 | 11 => self.call_pdu(t, name, &mut r, ctx),
            8 => d_status(&mut r).map(|(from, status)| {
                let to = ctx.address.map(|a| a.value);
                self.note(|| format!("D-STATUS from {from:?} to {to:?}: status {status:#06x}"));
                if self.status.len() < KEEP {
                    self.status.push((from, to, status));
                }
            }),
            15 => self.d_sds(&mut r, ctx),
            _ => Ok(()),
        };
        if let Err(e) = res {
            self.fail(name, e);
        }
    }

    /// Call-related CMCE PDUs (clause 14.7.1).
    fn call_pdu(&mut self, t: usize, name: &'static str, r: &mut Rd, ctx: Ctx) -> R<()> {
        let id = r.get(14)? as u16;
        let mut comm = None;
        let mut service_enc = None;
        let mut calling = None;
        let mut talker = None;
        let mut tx_enc = None;
        let mut cause = None;
        let mut basic = |v: u32| {
            service_enc = Some(v >> 4 & 1 == 1);
            comm = Some((v >> 2 & 3) as u8);
        };
        match t {
            7 => {
                // D-SETUP: call time-out 4, hook 1, simplex/duplex 1, basic
                // service information 8, transmission grant 2, transmission
                // request permission 1, call priority 4.
                r.get(6)?;
                basic(r.get(8)?);
                r.get(7)?;
                if r.flag()? {
                    r.opt(6)?; // notification indicator
                    r.opt(24)?; // temporary address
                    if let Some(cpti) = r.opt(2)? {
                        calling = party(r, cpti)?;
                    }
                }
            }
            1 => {
                // D-CALL-PROCEEDING: call time-out set-up phase 3, hook 1,
                // simplex/duplex 1.
                r.get(5)?;
                if r.flag()? {
                    if let Some(v) = r.opt(8)? {
                        basic(v);
                    }
                }
            }
            2 => {
                // D-CONNECT: call time-out 4, hook 1, simplex/duplex 1,
                // transmission grant 2, request permission 1, call ownership 1.
                r.get(10)?;
                if r.flag()? {
                    r.opt(4)?; // call priority
                    if let Some(v) = r.opt(8)? {
                        basic(v);
                    }
                }
            }
            3 => {
                // D-CONNECT ACKNOWLEDGE: call time-out 4, grant 2, permission 1.
                r.get(7)?;
            }
            5 => {
                // D-INFO: reset call time-out 1, poll request 1 (type-2
                // elements not read).
                r.get(2)?;
            }
            6 => {
                // D-RELEASE: disconnect cause 5.
                cause = Some(r.get(5)? as u8);
            }
            9 => {
                // D-TX-CEASED: transmission request permission 1.
                r.get(1)?;
            }
            11 => {
                // D-TX-GRANTED: grant 2, request permission 1, encryption
                // control 1, reserved 1.
                r.get(3)?;
                tx_enc = Some(r.flag()?);
                r.get(1)?;
                if r.flag()? {
                    r.opt(6)?; // notification indicator
                    if let Some(tpti) = r.opt(2)? {
                        talker = party(r, tpti)?;
                    }
                }
            }
            _ => {}
        }
        let addr = ctx.address;
        let c = self.call(id);
        let had_marker = c.usage_marker;
        if c.pdus.last() != Some(&name) && c.pdus.len() < 32 {
            c.pdus.push(name);
        }
        if t == 7 {
            c.addressed = addr.map(|a| a.value);
        }
        if let Some(a) = addr {
            if a.usage_marker.is_some() {
                c.usage_marker = a.usage_marker;
            }
        }
        if ctx.timeslots.is_some() {
            c.timeslots = ctx.timeslots;
        }
        c.mac_mode = c.mac_mode.max(ctx.mode);
        if comm.is_some() {
            c.comm_type = comm;
        }
        if service_enc.is_some() {
            c.service_encryption = service_enc;
            c.encryption_pdu = Some(name);
        }
        if calling.is_some() {
            c.calling = calling;
        }
        if let Some(tk) = talker {
            if !c.talkers.contains(&tk) && c.talkers.len() < 16 {
                c.talkers.push(tk);
            }
        }
        if tx_enc.is_some() {
            c.tx_encryption = tx_enc;
            c.encryption_pdu = Some(name);
        }
        if cause.is_some() {
            c.disconnect_cause = cause;
        }
        let marker = c.usage_marker;
        // A call's usage marker may come after its encryption fields (the
        // D-SETUP to the called party, the marker in D-CONNECT
        // ACKNOWLEDGE): the fields known then are declared for it.
        let (service_enc, tx_enc) = if service_enc.is_none() && tx_enc.is_none() && marker.is_some() && marker != had_marker {
            (c.service_encryption, c.tx_encryption)
        } else {
            (service_enc, tx_enc)
        };
        let pdu = c.encryption_pdu.unwrap_or(name);
        let decl = match (service_enc, tx_enc) {
            _ if t == 6 => Some(DeclKind::Release { call: id }),
            // Encrypted wins when both are known.
            (Some(a), Some(b)) if a != b => Some(DeclKind::CallFlag { call: id, encrypted: true, service: a, pdu }),
            (Some(e), _) => Some(DeclKind::CallFlag { call: id, encrypted: e, service: true, pdu }),
            (None, Some(e)) => Some(DeclKind::CallFlag { call: id, encrypted: e, service: false, pdu }),
            _ => None,
        };
        if let Some(k) = decl.filter(|_| marker.is_some() || self.cur_stch) {
            self.declare(marker, k);
        }
        self.note(|| format!("{name}: call {id}, MAC address {:?}, calling {calling:?}, talker {talker:?}", addr.map(|a| a.value)));
        Ok(())
    }

    /// D-SDS-DATA (clause 14.7.1.10).
    fn d_sds(&mut self, r: &mut Rd, ctx: Ctx) -> R<()> {
        let cpti = r.get(2)?;
        let from = party(r, cpti)?;
        let kind = r.get(2)? as u8;
        let n = match kind {
            0 => 16,
            1 => 32,
            2 => 64,
            _ => r.get(11)? as usize,
        };
        if r.left() < n {
            return Err("truncated SDS data");
        }
        let data = &r.rest()[..n];
        self.stats.sds[kind as usize] += 1;
        let (protocol, content) = if kind == 3 {
            if n < 8 {
                (None, "not decoded: SDS type 4 without a protocol identifier".to_string())
            } else {
                let pi = f(data, 0, 8) as u8;
                (Some(pi), sds_content(pi, &data[8..]))
            }
        } else {
            (None, format!("user data type {}: {:#x}", kind + 1, f(data, 0, n.min(32))))
        };
        let to = ctx.address.map(|a| a.value);
        self.note(|| format!("D-SDS-DATA type {} from {from:?} to {to:?}: {content}", kind + 1));
        if self.sds.len() < KEEP {
            let raw = data.chunks(8).map(|c| format!("{:02X}", f(c, 0, c.len()) << (8 - c.len()))).collect::<Vec<_>>().join(" ");
            self.sds.push(Sds { kind: kind + 1, from, to, protocol, content, raw });
        }
        Ok(())
    }
}

/// Calling / transmitting party by its type identifier: 0 short number
/// address (8 bits, not an SSI), 1 SSI, 2 SSI + extension (MCC, MNC).
fn party(r: &mut Rd, ti: u32) -> R<Option<u32>> {
    Ok(match ti {
        0 => {
            r.get(8)?;
            None
        }
        1 => Some(r.get(24)?),
        2 => {
            let s = r.get(24)?;
            r.get(24)?;
            Some(s)
        }
        _ => return Err("reserved address type"),
    })
}

/// D-STATUS (clause 14.7.1.11): calling party, pre-coded status.
fn d_status(r: &mut Rd) -> R<(Option<u32>, u16)> {
    let cpti = r.get(2)?;
    let from = party(r, cpti)?;
    Ok((from, r.get(16)? as u16))
}

/// FCS of the LLC (clause 22.3.2.3): CRC-32, generator 0x04C11DB7, register
/// preset to ones, ones complement transmitted, bits in transmission order.
pub fn crc32(bits: &[u8]) -> u32 {
    let mut reg = 0xFFFF_FFFFu32;
    for &b in bits {
        let fb = (reg >> 31) ^ (b as u32 & 1);
        reg <<= 1;
        if fb != 0 {
            reg ^= 0x04C1_1DB7;
        }
    }
    !reg
}

/// GSM 7-bit default alphabet (3GPP TS 23.038), basic table.
const GSM7: [char; 128] = [
    '@', '£', '$', '¥', 'è', 'é', 'ù', 'ì', 'ò', 'Ç', '\n', 'Ø', 'ø', '\r', 'Å', 'å', 'Δ', '_', 'Φ', 'Γ', 'Λ', 'Ω', 'Π', 'Ψ', 'Σ', 'Θ', 'Ξ', ' ', 'Æ',
    'æ', 'ß', 'É', ' ', '!', '"', '#', '¤', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    ':', ';', '<', '=', '>', '?', '¡', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
    'W', 'X', 'Y', 'Z', 'Ä', 'Ö', 'Ñ', 'Ü', '§', '¿', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's',
    't', 'u', 'v', 'w', 'x', 'y', 'z', 'ä', 'ö', 'ñ', 'ü', 'à',
];

/// Text in a text coding scheme (clause 29.5.4.1): 0 GSM 7-bit (septets in
/// transmission order, most significant bit first), 1 ISO 8859-1. A payload
/// that does not read as text ([`printable`]) is reported as data (the
/// caller shows its octets), never as "testo".
fn text(tcs: u32, b: &[u8]) -> Result<String, String> {
    let s: String = match tcs {
        0 => (0..b.len() / 7).map(|i| GSM7[f(b, 7 * i, 7) as usize]).collect(),
        1 => (0..b.len() / 8).map(|i| char::from(f(b, 8 * i, 8) as u8)).collect(),
        n => return Err(format!("not decoded: text coding scheme {n}")),
    };
    if !printable(&s) {
        return Err(format!("data, not text (scheme {tcs})"));
    }
    Ok(s)
}

/// Whether decoded characters read as a message: no control characters
/// (line breaks and tabs aside) and at least 60 % letters (ASCII or Latin-1
/// accented), digits, spaces and ASCII punctuation.
fn printable(s: &str) -> bool {
    let n = s.chars().count();
    if n == 0 || s.chars().any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t')) {
        return false;
    }
    let plain = s
        .chars()
        .filter(|&c| c.is_ascii_alphanumeric() || c.is_whitespace() || c.is_ascii_punctuation() || (('\u{C0}'..='\u{FF}').contains(&c) && c != '×' && c != '÷'))
        .count();
    plain * 10 >= n * 6
}

/// Content of an SDS type 4 by protocol identifier (clause 29.4.3.9).
fn sds_content(pi: u8, b: &[u8]) -> String {
    let res: Result<String, String> = (|| {
        match pi {
            // Simple text messaging / simple immediate text messaging:
            // fill bit, text coding scheme 7, text.
            0x02 | 0x09 => {
                if b.len() < 8 {
                    return Err("not decoded: simple text truncated".into());
                }
                let tcs = f(b, 1, 7);
                Ok(format!("text (scheme {tcs}): \"{}\"", text(tcs, &b[8..])?))
            }
            0x0A => lip(b),
            0x08 | 0x88 => Ok("encrypted end-to-end (declared by the protocol identifier): not interpreted".into()),
            0x82 | 0x89 => {
                // SDS-TL: message type 4.
                if b.len() < 4 {
                    return Err("not decoded: SDS-TL truncated".into());
                }
                let mt = f(b, 0, 4);
                if mt != 0 {
                    return Ok(format!("SDS-TL message of type {mt} (report/acknowledgement)"));
                }
                // SDS-TRANSFER: report request 2, service selection 1,
                // storage 1, message reference 8.
                if b.len() < 16 {
                    return Err("not decoded: SDS-TRANSFER truncated".into());
                }
                if b[7] == 1 {
                    return Err("not decoded: SDS-TRANSFER with storage".into());
                }
                let u = &b[16..];
                // Text messaging: timestamp used 1, text coding scheme 7,
                // timestamp 24 when used.
                if u.len() < 8 {
                    return Err("not decoded: text truncated".into());
                }
                let ts = u[0] == 1;
                let tcs = f(u, 1, 7);
                let from = if ts { 32 } else { 8 };
                if u.len() < from {
                    return Err("not decoded: text truncated".into());
                }
                Ok(format!("text: \"{}\"", text(tcs, &u[from..])?))
            }
            0x83 | 0x03 => Err("not decoded: location system".into()),
            p => Err(format!("not decoded: protocol identifier {p:#04x}")),
        }
    })();
    res.unwrap_or_else(|e| e)
}

/// LIP short location report (ETSI TS 100 392-18-1, clause 6.2.1): PDU
/// type 2, time elapsed 2, longitude 25, latitude 24 (two's complement,
/// 360 / 2^25 and 180 / 2^24 degrees), position error 3, horizontal
/// velocity 7, direction of travel 4, ...
fn lip(b: &[u8]) -> Result<String, String> {
    if b.len() < 2 {
        return Err("not decoded: LIP truncated".into());
    }
    if f(b, 0, 2) != 0 {
        return Err(format!("not decoded: LIP of type {}", f(b, 0, 2)));
    }
    if b.len() < 53 {
        return Err("not decoded: LIP truncated".into());
    }
    let sx = |v: u32, n: u32| ((v << (32 - n)) as i32 >> (32 - n)) as f64;
    let lon = sx(f(b, 4, 25), 25) * 360.0 / (1u64 << 25) as f64;
    let lat = sx(f(b, 29, 24), 24) * 180.0 / (1u64 << 24) as f64;
    Ok(format!("LIP position: latitude {lat:.5}, longitude {lon:.5}"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tetra::tests::push;

    /// SYSINFO of the cell 460.825 MHz of the survey, built by hand.
    pub(crate) fn sysinfo_bits(la: u16, main: u16, band: u8, enc: bool) -> Vec<u8> {
        let mut b = Vec::new();
        push(&mut b, 2, 2); // MAC-BROADCAST
        push(&mut b, 0, 2); // SYSINFO
        push(&mut b, main as u32, 12);
        push(&mut b, band as u32, 4);
        push(&mut b, 0, 2); // offset
        push(&mut b, 4, 3); // duplex spacing
        push(&mut b, 0, 1); // reverse
        push(&mut b, 1, 2); // secondary control channels
        push(&mut b, 5, 3);
        push(&mut b, 3, 4);
        push(&mut b, 7, 4);
        push(&mut b, 2, 4);
        push(&mut b, 0, 1); // hyperframe follows
        push(&mut b, 0xABCD, 16);
        push(&mut b, 0, 2);
        push(&mut b, 0x12345, 20);
        push(&mut b, la as u32, 14);
        push(&mut b, 0xFFFF, 16);
        // BS service details: registration, deregistration, priority, minimum
        // mode, migration, system-wide, voice, circuit data, reserved,
        // SNDCP, encryption, advanced link.
        let services = [1, 1, 0, 0, 0, 1, 1, 0, 0, 1, enc as u32, 0];
        for s in services {
            push(&mut b, s, 1);
        }
        assert_eq!(b.len(), 124);
        b
    }

    #[test]
    fn hand_built_sysinfo() {
        let b = sysinfo_bits(7905, 2433, 4, false);
        let s = SysInfo::parse(&b).unwrap();
        assert_eq!((s.location_area, s.main_carrier, s.band, s.duplex_spacing, s.secondary_control_channels), (7905, 2433, 4, 4, 1));
        assert!(s.voice_service() && !s.circuit_data_service() && s.sndcp_service() && !s.encryption_service());
        assert_eq!(s.main_carrier_hz(), 460_825_000.0);
        let s = SysInfo::parse(&sysinfo_bits(1514, 3640, 3, true)).unwrap();
        assert!(s.encryption_service());
        assert_eq!(s.main_carrier_hz(), 391_000_000.0);
        let mut u = UpperMac::new();
        u.block(&b, Channel::Bnch, Some(1));
        assert_eq!(u.sysinfo.values().sum::<u64>(), 1);
    }

    /// MAC-RESOURCE + BL-DATA + CMCE D-SETUP (group call), in a half-slot
    /// block with fill bits.
    /// MAC-RESOURCE (address type 6: GSSI 9001 + usage marker 17) carrying
    /// `sdu`, then a null PDU, in a block of `len` type-1 bits.
    pub(crate) fn resource_block(mode: u8, sdu: &[u8], len: usize) -> Vec<u8> {
        // Header: 2+1+1+2+1+6+3 + SSI+usage 30 + 3 flags = 49.
        let mut b = Vec::new();
        let total = 49 + sdu.len();
        let octets = total.div_ceil(8);
        push(&mut b, 0, 2);
        push(&mut b, (octets * 8 != total) as u32, 1); // fill bits
        push(&mut b, 0, 1);
        push(&mut b, mode as u32, 2);
        push(&mut b, 0, 1);
        push(&mut b, octets as u32, 6);
        push(&mut b, 6, 3); // SSI + usage marker
        push(&mut b, 9_001, 24); // GSSI
        push(&mut b, 17, 6); // usage marker
        push(&mut b, 0, 3);
        b.extend_from_slice(sdu);
        if b.len() < octets * 8 {
            b.push(1);
            b.resize(octets * 8, 0);
        }
        // Null PDU (length 2 octets), then zeros.
        push(&mut b, 0, 7);
        push(&mut b, 2, 6);
        push(&mut b, 0, 3);
        assert!(b.len() <= len);
        b.resize(len, 0);
        b
    }

    /// TM-SDU: LLC BL-DATA, MLE CMCE, D-SETUP of group call 1234 from SSI
    /// 7654321.
    pub(crate) fn setup_sdu() -> Vec<u8> {
        let mut sdu = Vec::new();
        push(&mut sdu, 1, 4);
        push(&mut sdu, 0, 1);
        push(&mut sdu, 2, 3);
        push(&mut sdu, 7, 5); // D-SETUP
        push(&mut sdu, 1234, 14); // call identifier
        push(&mut sdu, 3, 4); // call time-out
        push(&mut sdu, 0, 1); // hook
        push(&mut sdu, 0, 1); // simplex
        push(&mut sdu, 0b0000_0100, 8); // speech, clear, point to multipoint
        push(&mut sdu, 0, 2); // grant
        push(&mut sdu, 0, 1);
        push(&mut sdu, 5, 4); // priority
        push(&mut sdu, 1, 1); // O-bit
        push(&mut sdu, 0, 1); // no notification indicator
        push(&mut sdu, 0, 1); // no temporary address
        push(&mut sdu, 1, 1); // calling party type identifier present
        push(&mut sdu, 1, 2); // SSI
        push(&mut sdu, 7_654_321, 24);
        push(&mut sdu, 0, 1); // no type-3 elements (M-bit)
        sdu
    }

    /// TM-SDU: LLC BL-UDATA, MLE CMCE, D-RELEASE of call 1234, cause 1.
    pub(crate) fn release_sdu() -> Vec<u8> {
        let mut sdu = Vec::new();
        push(&mut sdu, 2, 4);
        push(&mut sdu, 2, 3);
        push(&mut sdu, 6, 5);
        push(&mut sdu, 1234, 14);
        push(&mut sdu, 1, 5);
        push(&mut sdu, 0, 1);
        sdu
    }

    /// The D-SETUP in a full-slot (SCH/F) block.
    pub(crate) fn setup_block(mode: u8) -> Vec<u8> {
        resource_block(mode, &setup_sdu(), 268)
    }

    #[test]
    fn hand_built_resource_and_setup() {
        let mut u = UpperMac::new();
        u.trace = true;
        u.block(&setup_block(0), Channel::SchF, Some(2));
        u.block(&resource_block(0, &release_sdu(), 124), Channel::SchHd, Some(2));
        eprintln!("{:#?}", u.log);
        assert_eq!((u.stats.mac_resource, u.stats.null_pdu), (2, 2));
        assert_eq!(u.stats.mode, [2, 0, 0, 0]);
        assert_eq!(u.stats.cmce[7], 1);
        assert!(u.stats.not_decoded.is_empty(), "{:?}", u.stats.not_decoded);
        let c = &u.calls[0];
        assert_eq!((c.id, c.addressed, c.calling, c.usage_marker, c.comm_type, c.service_encryption), (1234, Some(9_001), Some(7_654_321), Some(17), Some(1), Some(false)));
        assert_eq!((c.pdus.clone(), c.disconnect_cause), (vec!["D-SETUP", "D-RELEASE"], Some(1)));
        // Encryption mode 1: counted, header kept, TM-SDU not interpreted.
        let mut u = UpperMac::new();
        u.block(&setup_block(1), Channel::SchF, Some(2));
        assert_eq!(u.stats.mode, [0, 1, 0, 0]);
        assert_eq!(u.stats.cmce[7], 0);
        assert!(u.calls.is_empty());
        assert_eq!(u.encrypted.len(), 1);
        assert_eq!(u.encrypted[0].address.map(|a| (a.value, a.usage_marker)), Some((9_001, Some(17))));
    }

    #[test]
    fn fragmented_resource_is_reassembled() {
        // A D-SDS-DATA with a type-4 simple text "CIAO" (Latin 1), split
        // over MAC-RESOURCE (start of fragmentation) and MAC-END.
        let mut sdu = Vec::new();
        push(&mut sdu, 2, 4); // BL-UDATA
        push(&mut sdu, 2, 3); // CMCE
        push(&mut sdu, 15, 5); // D-SDS-DATA
        push(&mut sdu, 1, 2);
        push(&mut sdu, 4321, 24);
        push(&mut sdu, 3, 2); // type 4
        let text = b"CIAO";
        push(&mut sdu, 16 + 8 * text.len() as u32, 11);
        push(&mut sdu, 0x02, 8); // simple text messaging
        push(&mut sdu, 0, 1);
        push(&mut sdu, 1, 7); // Latin 1
        for &c in text {
            push(&mut sdu, c as u32, 8);
        }
        push(&mut sdu, 0, 1); // O-bit
        let (a, z) = sdu.split_at(40);
        let mut b1 = Vec::new();
        push(&mut b1, 0, 2);
        push(&mut b1, 1, 1); // fill bits after the TM-SDU
        push(&mut b1, 0, 1);
        push(&mut b1, 0, 2);
        push(&mut b1, 0, 1);
        push(&mut b1, 0x3F, 6);
        push(&mut b1, 1, 3);
        push(&mut b1, 55, 24);
        push(&mut b1, 0, 3);
        b1.extend(a);
        b1.push(1);
        b1.resize(124, 0);
        // MAC-END: 2+1+1+1+6+1+1 = 13 header bits.
        let mut b2 = Vec::new();
        let total = 13 + z.len();
        let octets = total.div_ceil(8);
        push(&mut b2, 1, 2);
        push(&mut b2, 1, 1);
        push(&mut b2, (octets * 8 != total) as u32, 1);
        push(&mut b2, 0, 1);
        push(&mut b2, octets as u32, 6);
        push(&mut b2, 0, 2);
        b2.extend(z);
        if b2.len() < octets * 8 {
            b2.push(1);
            b2.resize(octets * 8, 0);
        }
        b2.resize(124, 0);
        let mut u = UpperMac::new();
        u.block(&b1, Channel::SchHd, Some(3));
        u.block(&b2, Channel::SchHd, Some(3));
        assert_eq!(u.stats.reassembled, 1);
        assert_eq!(u.sds.len(), 1, "{:?}", u.stats.not_decoded);
        assert_eq!(u.sds[0].content, "text (scheme 1): \"CIAO\"");
        assert_eq!(u.sds[0].raw, "02 01 43 49 41 4F");
        assert_eq!((u.sds[0].from, u.sds[0].to), (Some(4321), Some(55)));
    }

    #[test]
    fn binary_sds_payload_is_data_not_text() {
        // The payload of a real SDS (protocol 0x02, scheme 1) that is not text.
        let bytes = [0x13u8, 0x06, 0x12, 0x16, 0x1E, 0x08, 0x0C, 0xEA, 0xAA, 0x05];
        let mut b = Vec::new();
        push(&mut b, 0, 1);
        push(&mut b, 1, 7);
        for v in bytes {
            push(&mut b, v as u32, 8);
        }
        let c = sds_content(0x02, &b);
        assert_eq!(c, "data, not text (scheme 1)");
        assert!(printable("Hello, see you at 18:30."));
        assert!(!printable("\u{13}\u{6}ab"));
        assert!(!printable("ê¾ªÛ«"));
    }

    #[test]
    fn lip_short_report() {
        let mut b = Vec::new();
        push(&mut b, 0, 2);
        push(&mut b, 0, 2);
        let lon = (12.5f64 / 360.0 * (1u64 << 25) as f64).round() as i64;
        let lat = (-41.9f64 / 180.0 * (1u64 << 24) as f64).round() as i64;
        push(&mut b, (lon as u32) & 0x1FF_FFFF, 25);
        push(&mut b, (lat as u32) & 0xFF_FFFF, 24);
        b.resize(76, 0);
        assert_eq!(lip(&b).unwrap(), "LIP position: latitude -41.90000, longitude 12.50000");
    }

    #[test]
    fn crc32_known_value() {
        // "123456789" MSB first: CRC-32/BZIP2 check value 0xFC891918.
        let bits: Vec<u8> = b"123456789".iter().flat_map(|&c| (0..8).rev().map(move |i| (c >> i) & 1)).collect();
        assert_eq!(crc32(&bits), 0xFC89_1918);
    }
}
