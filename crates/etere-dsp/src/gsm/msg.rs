//! Messages of the broadcast and common control channels (TS 44.018).
//! Only system information is read in full; paging requests and
//! assignments are counted, and nothing that identifies a phone is ever
//! copied out of a block.

use super::freqlist::{self, FreqList};

/// Kind of a block with a valid check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Si1,
    Si2,
    Si2bis,
    Si2ter,
    Si2quater,
    Si3,
    Si4,
    Si13,
    Paging1,
    Paging2,
    Paging3,
    ImmAssignment,
    ImmAssignmentExt,
    ImmAssignmentReject,
    Fill,
    /// Protocol discriminator 6, other message type.
    Other(u8),
    /// Anything else: nothing of it is read.
    Unknown,
}

impl Kind {
    /// Label of `--gsm-test --blocks`.
    pub fn label(self) -> String {
        match self {
            Kind::Si1 => "SI_1".into(),
            Kind::Si2 => "SI_2".into(),
            Kind::Si2bis => "SI_2bis".into(),
            Kind::Si2ter => "SI_2ter".into(),
            Kind::Si2quater => "SI_2quater".into(),
            Kind::Si3 => "SI_3".into(),
            Kind::Si4 => "SI_4".into(),
            Kind::Si13 => "SI_13".into(),
            Kind::Paging1 => "paging_request_1".into(),
            Kind::Paging2 => "paging_request_2".into(),
            Kind::Paging3 => "paging_request_3".into(),
            Kind::ImmAssignment => "immediate_assignment".into(),
            Kind::ImmAssignmentExt => "immediate_assignment_extended".into(),
            Kind::ImmAssignmentReject => "immediate_assignment_reject".into(),
            Kind::Fill => "fill".into(),
            Kind::Other(t) => format!("other_{t:02X}"),
            Kind::Unknown => "other".into(),
        }
    }

    /// System information: the only kind whose octets may be shown.
    pub fn is_system_information(self) -> bool {
        matches!(self, Kind::Si1 | Kind::Si2 | Kind::Si2bis | Kind::Si2ter | Kind::Si2quater | Kind::Si3 | Kind::Si4 | Kind::Si13)
    }

    pub fn is_paging(self) -> bool {
        matches!(self, Kind::Paging1 | Kind::Paging2 | Kind::Paging3)
    }

    pub fn is_assignment(self) -> bool {
        matches!(self, Kind::ImmAssignment | Kind::ImmAssignmentExt | Kind::ImmAssignmentReject)
    }
}

/// Kind of a block from its octets.
pub fn classify(o: &[u8; 23]) -> Kind {
    if o[0] == 0x01 && o[1..].iter().all(|&b| b == 0x2B) {
        return Kind::Fill;
    }
    if o[1] != 0x06 {
        return Kind::Unknown;
    }
    match o[2] {
        0x19 => Kind::Si1,
        0x1A => Kind::Si2,
        0x02 => Kind::Si2bis,
        0x03 => Kind::Si2ter,
        0x07 => Kind::Si2quater,
        0x1B => Kind::Si3,
        0x1C => Kind::Si4,
        0x00 => Kind::Si13,
        0x21 => Kind::Paging1,
        0x22 => Kind::Paging2,
        0x24 => Kind::Paging3,
        0x3F => Kind::ImmAssignment,
        0x39 => Kind::ImmAssignmentExt,
        0x3A => Kind::ImmAssignmentReject,
        t => Kind::Other(t),
    }
}

/// Identities paged in one block, by type (counts only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdCounts {
    /// Permanent identities (IMSI).
    pub imsi: u32,
    /// Temporary identities (TMSI).
    pub tmsi: u32,
    /// "No identity" (an empty paging request: not a call).
    pub none: u32,
    pub other: u32,
}

impl IdCounts {
    pub fn add(&mut self, o: &IdCounts) {
        self.imsi += o.imsi;
        self.tmsi += o.tmsi;
        self.none += o.none;
        self.other += o.other;
    }

    /// Identities that are calls (everything except "none").
    pub fn calls(&self) -> u32 {
        self.imsi + self.tmsi + self.other
    }

    /// `imsi=1,tmsi=2` (alphabetical), or `-` when empty.
    pub fn label(&self) -> String {
        let parts: Vec<String> = [("imsi", self.imsi), ("none", self.none), ("other", self.other), ("tmsi", self.tmsi)]
            .iter()
            .filter(|(_, n)| *n > 0)
            .map(|(k, n)| format!("{k}={n}"))
            .collect();
        if parts.is_empty() {
            "-".into()
        } else {
            parts.join(",")
        }
    }

    fn count_type(&mut self, first_octet: u8) {
        match first_octet & 7 {
            0 => self.none += 1,
            1 => self.imsi += 1,
            4 => self.tmsi += 1,
            _ => self.other += 1,
        }
    }
}

/// Counts the identities of a paging request. Only the type bits and the
/// lengths are looked at; no identity digit leaves this function.
pub fn paging_counts(o: &[u8; 23]) -> Option<IdCounts> {
    let mut c = IdCounts::default();
    // Octets 1..=len are the message; what follows is rest octets.
    let len = (o[0] >> 2) as usize;
    match classify(o) {
        Kind::Paging1 => {
            // Octet 3 page mode, octet 4 length of mobile identity 1.
            let l1 = o[4] as usize;
            if l1 == 0 || 5 + l1 > 23 {
                return None;
            }
            c.count_type(o[5]);
            let p = 5 + l1;
            if p + 2 < 23 && len >= p + 2 && o[p] == 0x17 {
                let l2 = o[p + 1] as usize;
                if l2 > 0 && p + 2 + l2 <= 23 {
                    c.count_type(o[p + 2]);
                }
            }
        }
        Kind::Paging2 => {
            // Two temporary identities (octets 4-11), optional identity 3.
            c.tmsi += 2;
            let p = 12;
            if len >= p + 2 && o[p] == 0x17 {
                let l3 = o[p + 1] as usize;
                if l3 > 0 && p + 2 + l3 <= 23 {
                    c.count_type(o[p + 2]);
                }
            }
        }
        Kind::Paging3 => c.tmsi += 4,
        _ => return None,
    }
    Some(c)
}

/// Location area identification (TS 24.008 10.5.1.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Lai {
    pub mcc: u16,
    pub mnc: u16,
    /// 2 or 3 digits.
    pub mnc_digits: u8,
    pub lac: u16,
}

impl Lai {
    fn parse(o: &[u8]) -> Lai {
        let d = |b: u8| (b & 0x0F) as u16;
        let h = |b: u8| (b >> 4) as u16;
        let mcc = d(o[0]) * 100 + h(o[0]) * 10 + d(o[1]);
        let mnc3 = h(o[1]);
        let (mnc, digits) = if mnc3 == 0xF { (d(o[2]) * 10 + h(o[2]), 2) } else { (d(o[2]) * 100 + h(o[2]) * 10 + mnc3, 3) };
        Lai { mcc, mnc, mnc_digits: digits, lac: u16::from_be_bytes([o[3], o[4]]) }
    }

    /// "222-01" / "001-123".
    pub fn network(&self) -> String {
        if self.mnc_digits == 3 {
            format!("{:03}-{:03}", self.mcc, self.mnc)
        } else {
            format!("{:03}-{:02}", self.mcc, self.mnc)
        }
    }
}

/// Control channel description (10.5.2.11).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ControlChannel {
    pub mscr: bool,
    pub attach: bool,
    pub ag_blocks: u8,
    pub ccch_conf: u8,
    /// BS-PA-MFRMS code: paging every code + 2 multiframes.
    pub pa_mfrms: u8,
    /// Periodic update in units of 6 minutes, 0 = none.
    pub t3212: u8,
}

impl ControlChannel {
    /// CCCH-CONF 1: timeslot 0 shared with dedicated channels.
    pub fn combined(&self) -> bool {
        !matches!(self.ccch_conf, 0 | 2 | 4 | 6)
    }
}

/// Cell options (BCCH) (10.5.2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CellOptions {
    pub dn_ind: bool,
    pub power_control: bool,
    /// 0 phones may use uplink DTX, 1 shall use, 2 shall not use, 3 reserved.
    pub dtx: u8,
    /// Code: radio link timeout = 4 (code + 1) blocks.
    pub radio_link_timeout: u8,
}

/// Cell selection parameters (10.5.2.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CellSelection {
    /// Reselection hysteresis code (2 dB per unit).
    pub hysteresis: u8,
    pub max_power: u8,
    pub acs: bool,
    pub neci: bool,
    pub rxlev_min: u8,
}

/// RACH control parameters (10.5.2.29).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RachControl {
    /// Code 0-3 = 1, 2, 4, 7 retransmissions.
    pub max_retrans: u8,
    pub tx_integer: u8,
    pub barred: bool,
    pub reestablishment_allowed: bool,
    pub emergency_allowed: bool,
    /// Bit N = access class N barred (bit 10 unused).
    pub barred_classes: u16,
}

impl RachControl {
    fn parse(o: &[u8]) -> RachControl {
        RachControl {
            max_retrans: o[0] >> 6,
            tx_integer: (o[0] >> 2) & 0x0F,
            barred: o[0] & 2 != 0,
            reestablishment_allowed: o[0] & 1 == 0,
            emergency_allowed: o[1] & 4 == 0,
            barred_classes: (((o[1] as u16) << 8) | o[2] as u16) & !(1 << 10),
        }
    }

    pub fn retransmissions(&self) -> u8 {
        [1, 2, 4, 7][self.max_retrans as usize & 3]
    }

    /// Slots used to spread the transmission.
    pub fn tx_slots(&self) -> u8 {
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 25, 32, 50][self.tx_integer as usize & 15]
    }
}

impl CellSelection {
    fn parse(o: &[u8]) -> CellSelection {
        CellSelection { hysteresis: o[0] >> 5, max_power: o[0] & 0x1F, acs: o[1] & 0x80 != 0, neci: o[1] & 0x40 != 0, rxlev_min: o[1] & 0x3F }
    }
}

/// Bit reader of rest octets (most significant bit first) with L/H
/// relative to the padding pattern 0x2B.
struct Bits<'a> {
    o: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<u8> {
        let b = self.o.get(self.pos / 8)?;
        let v = (b >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(v)
    }

    fn read(&mut self, n: usize) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit()? as u32;
        }
        Some(v)
    }

    /// True for H.
    fn lh(&mut self) -> Option<bool> {
        let pad = (0x2Bu8 >> (7 - self.pos % 8)) & 1;
        Some(self.bit()? != pad)
    }
}

/// Selection parameters of the SI 3 rest octets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SelectionParams {
    pub cbq: u8,
    /// 2 dB per unit.
    pub reselect_offset: u8,
    pub temporary_offset: u8,
    pub penalty_time: u8,
}

/// SI 3 rest octets (table 10.5.2.34.1); `None` = absent or cut short.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Si3Rest {
    pub selection: Option<SelectionParams>,
    pub power_offset: Option<u8>,
    pub si2ter: Option<bool>,
    pub early_classmark: Option<bool>,
    /// WHERE of the scheduling information (SI 9), if sent.
    pub scheduling_where: Option<Option<u8>>,
    /// GPRS indicator: (RA colour, SI 13 position), or not supported.
    pub gprs: Option<Option<(u8, u8)>>,
    pub early_classmark_3g_restriction: Option<bool>,
    /// SI 2quater indicator: position, or not broadcast.
    pub si2quater: Option<Option<u8>>,
}

fn si3_rest(o: &[u8]) -> Si3Rest {
    let mut r = Si3Rest::default();
    let mut b = Bits { o, pos: 0 };
    let _ = (|| -> Option<()> {
        r.selection = if b.lh()? {
            Some(SelectionParams { cbq: b.read(1)? as u8, reselect_offset: b.read(6)? as u8, temporary_offset: b.read(3)? as u8, penalty_time: b.read(5)? as u8 })
        } else {
            None
        };
        r.power_offset = if b.lh()? { Some(b.read(2)? as u8) } else { None };
        r.si2ter = Some(b.lh()?);
        r.early_classmark = Some(b.lh()?);
        r.scheduling_where = Some(if b.lh()? { Some(b.read(3)? as u8) } else { None });
        r.gprs = Some(if b.lh()? { Some((b.read(3)? as u8, b.read(1)? as u8)) } else { None });
        r.early_classmark_3g_restriction = Some(b.lh()?);
        r.si2quater = Some(if b.lh()? { Some(b.read(1)? as u8) } else { None });
        Some(())
    })();
    r
}

/// System information type 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Si3 {
    pub cell_id: u16,
    pub lai: Lai,
    pub control: ControlChannel,
    pub options: CellOptions,
    pub selection: CellSelection,
    pub rach: RachControl,
    pub rest: Si3Rest,
}

/// Cell broadcast channel description of SI 4 (10.5.2.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Cbch {
    /// Channel type and TDMA offset (5 bits).
    pub channel_type: u8,
    pub timeslot: u8,
    pub tsc: u8,
    pub hopping: bool,
    /// Channel number when not hopping.
    pub arfcn: Option<u16>,
    /// MAIO and HSN when hopping.
    pub maio_hsn: Option<(u8, u8)>,
}

impl Cbch {
    /// "SDCCH/8 sub-channel 2" / "SDCCH/4 sub-channel 1".
    pub fn channel_label(&self) -> String {
        let t = self.channel_type;
        if t >> 3 == 1 {
            format!("SDCCH/8 sub-channel {}", t & 7)
        } else if t >> 2 == 1 {
            format!("SDCCH/4 sub-channel {}", t & 3)
        } else {
            format!("type {t}")
        }
    }
}

/// System information type 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Si4 {
    pub lai: Lai,
    pub selection: CellSelection,
    pub rach: RachControl,
    pub cbch: Option<Cbch>,
    /// Length of the CBCH mobile allocation, if present.
    pub cbch_ma_len: Option<u8>,
}

/// SI 1: cell carriers.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Si1 {
    pub cells: FreqList,
    pub rach: RachControl,
}

/// SI 2 / 2bis / 2ter: neighbour carriers.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Si2x {
    pub neighbours: FreqList,
    pub ext_ind: bool,
    pub ba_ind: bool,
    /// SI 2ter: multiband reporting.
    pub multiband: Option<u8>,
    /// SI 2: permitted network colours (bit N = colour N).
    pub ncc_permitted: Option<u8>,
    pub rach: Option<RachControl>,
}

/// SI 2quater: the first fields of the rest octets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Si2quater {
    pub ba_ind: u8,
    pub ba_ind_3g: u8,
    pub mp_change_mark: u8,
    pub index: u8,
    pub count: u8,
}

/// SI 13 rest octets, up to where the norm on disk defines them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Si13 {
    /// False when the rest octets start with L (nothing else is sent).
    pub present: bool,
    pub bcch_change_mark: u8,
    pub si_change_field: u8,
    pub si13_change_mark: Option<u8>,
    /// A GPRS mobile allocation follows (defined in TS 44.060: reading stops).
    pub gprs_ma: bool,
    /// PBCCH present (reading stops).
    pub pbcch: Option<bool>,
    pub rac: Option<u8>,
    pub spgc_ccch_sup: Option<bool>,
    pub priority_access_thr: Option<u8>,
    pub network_control_order: Option<u8>,
}

/// Parsed system information.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SysInfo {
    Si1(Si1),
    Si2(Si2x),
    Si2bis(Si2x),
    Si2ter(Si2x),
    Si2quater(Si2quater),
    Si3(Si3),
    Si4(Si4),
    Si13(Si13),
}

fn list16(o: &[u8]) -> [u8; 16] {
    std::array::from_fn(|i| o[i])
}

/// Parses a system information block (octets of a block with a valid check).
pub fn parse_si(o: &[u8; 23]) -> Option<SysInfo> {
    Some(match classify(o) {
        Kind::Si1 => SysInfo::Si1(Si1 { cells: freqlist::decode(&list16(&o[3..19]), false), rach: RachControl::parse(&o[19..22]) }),
        Kind::Si2 => SysInfo::Si2(Si2x {
            neighbours: freqlist::decode(&list16(&o[3..19]), false),
            ext_ind: o[3] & 0x20 != 0,
            ba_ind: o[3] & 0x10 != 0,
            multiband: None,
            ncc_permitted: Some(o[19]),
            rach: Some(RachControl::parse(&o[20..23])),
        }),
        Kind::Si2bis => SysInfo::Si2bis(Si2x {
            neighbours: freqlist::decode(&list16(&o[3..19]), false),
            ext_ind: o[3] & 0x20 != 0,
            ba_ind: o[3] & 0x10 != 0,
            multiband: None,
            ncc_permitted: None,
            rach: Some(RachControl::parse(&o[19..22])),
        }),
        Kind::Si2ter => SysInfo::Si2ter(Si2x {
            neighbours: freqlist::decode(&list16(&o[3..19]), true),
            ext_ind: false,
            ba_ind: o[3] & 0x10 != 0,
            multiband: Some((o[3] >> 5) & 3),
            ncc_permitted: None,
            rach: None,
        }),
        Kind::Si2quater => {
            let mut b = Bits { o: &o[3..], pos: 0 };
            SysInfo::Si2quater(Si2quater {
                ba_ind: b.read(1)? as u8,
                ba_ind_3g: b.read(1)? as u8,
                mp_change_mark: b.read(1)? as u8,
                index: b.read(4)? as u8,
                count: b.read(4)? as u8,
            })
        }
        Kind::Si3 => SysInfo::Si3(Si3 {
            cell_id: u16::from_be_bytes([o[3], o[4]]),
            lai: Lai::parse(&o[5..10]),
            control: ControlChannel {
                mscr: o[10] & 0x80 != 0,
                attach: o[10] & 0x40 != 0,
                ag_blocks: (o[10] >> 3) & 7,
                ccch_conf: o[10] & 7,
                pa_mfrms: o[11] & 7,
                t3212: o[12],
            },
            options: CellOptions { dn_ind: o[13] & 0x80 != 0, power_control: o[13] & 0x40 != 0, dtx: (o[13] >> 4) & 3, radio_link_timeout: o[13] & 0x0F },
            selection: CellSelection::parse(&o[14..16]),
            rach: RachControl::parse(&o[16..19]),
            rest: si3_rest(&o[19..23]),
        }),
        Kind::Si4 => {
            let mut s = Si4 { lai: Lai::parse(&o[3..8]), selection: CellSelection::parse(&o[8..10]), rach: RachControl::parse(&o[10..13]), cbch: None, cbch_ma_len: None };
            // Octets 1..=len are the message; what follows is rest octets.
            let len = (o[0] >> 2) as usize;
            let mut p = 13;
            if o[p] == 0x64 && len >= p + 3 {
                let (a, b, c) = (o[p + 1], o[p + 2], o[p + 3]);
                let hopping = b & 0x10 != 0;
                s.cbch = Some(Cbch {
                    channel_type: a >> 3,
                    timeslot: a & 7,
                    tsc: b >> 5,
                    hopping,
                    arfcn: (!hopping).then_some((((b & 3) as u16) << 8) | c as u16),
                    maio_hsn: hopping.then_some((((b & 0x0F) << 2) | (c >> 6), c & 0x3F)),
                });
                p += 4;
                if len > p && o[p] == 0x72 {
                    s.cbch_ma_len = Some(o[p + 1]);
                }
            }
            SysInfo::Si4(s)
        }
        Kind::Si13 => {
            let mut s = Si13::default();
            let mut b = Bits { o: &o[3..], pos: 0 };
            let _ = (|| -> Option<()> {
                if !b.lh()? {
                    return Some(());
                }
                s.present = true;
                s.bcch_change_mark = b.read(3)? as u8;
                s.si_change_field = b.read(4)? as u8;
                if b.read(1)? == 1 {
                    s.si13_change_mark = Some(b.read(2)? as u8);
                    s.gprs_ma = true;
                    return Some(());
                }
                let pbcch = b.read(1)? == 1;
                s.pbcch = Some(pbcch);
                if pbcch {
                    return Some(());
                }
                s.rac = Some(b.read(8)? as u8);
                s.spgc_ccch_sup = Some(b.read(1)? == 1);
                s.priority_access_thr = Some(b.read(3)? as u8);
                s.network_control_order = Some(b.read(2)? as u8);
                Some(())
            })();
            SysInfo::Si13(s)
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Octets from hex (spaces ignored), padded with 0x2B.
    fn hex(s: &str) -> [u8; 23] {
        let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let v: Vec<u8> = (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect();
        let mut o = [0x2Bu8; 23];
        o[..v.len()].copy_from_slice(&v);
        o
    }

    #[test]
    fn classify_kinds() {
        assert_eq!(classify(&hex("01")), Kind::Fill);
        assert_eq!(classify(&hex("0106")), Kind::Other(0x2B));
        assert_eq!(classify(&hex("49061b")), Kind::Si3);
        assert_eq!(classify(&hex("01060d")), Kind::Other(0x0D));
        assert_eq!(Kind::Other(0x0D).label(), "other_0D");
        assert_eq!(classify(&hex("2d063f")), Kind::ImmAssignment);
        assert_eq!(classify(&hex("010303")), Kind::Unknown);
        assert_eq!(classify(&hex("0116")), Kind::Unknown);
    }

    #[test]
    fn si3_hand_written() {
        // Invented cell: id 0x1234, 001-01 area 0x0102, attach, 2 AG blocks, CCCH-CONF 0,
        // paging every 4 multiframes, T3212 10; options DTX 2, RLT code 8; hysteresis 2,
        // power 5, NECI, level 6; retransmissions code 1, tx 10, not barred, re-establishment
        // allowed; rest octets: no selection parameters, GPRS (colour 5, position 0), SI2quater.
        let o = hex("49061b 1234 00f1100102 50020a 28 4546 680000 2eb32b2b");
        let Some(SysInfo::Si3(s)) = parse_si(&o) else { panic!() };
        assert_eq!(s.cell_id, 0x1234);
        assert_eq!(s.lai, Lai { mcc: 1, mnc: 1, mnc_digits: 2, lac: 0x0102 });
        assert_eq!(s.lai.network(), "001-01");
        assert_eq!(s.control, ControlChannel { mscr: false, attach: true, ag_blocks: 2, ccch_conf: 0, pa_mfrms: 2, t3212: 10 });
        assert!(!s.control.combined());
        assert_eq!(s.options, CellOptions { dn_ind: false, power_control: false, dtx: 2, radio_link_timeout: 8 });
        assert_eq!(s.selection, CellSelection { hysteresis: 2, max_power: 5, acs: false, neci: true, rxlev_min: 6 });
        assert_eq!(s.rach.retransmissions(), 2);
        assert_eq!(s.rach.tx_slots(), 14);
        assert!(!s.rach.barred && s.rach.reestablishment_allowed && s.rach.emergency_allowed);
        let r = s.rest;
        assert_eq!(r.selection, None);
        assert_eq!(r.power_offset, None);
        assert_eq!(r.si2ter, Some(false));
        assert_eq!(r.early_classmark, Some(false));
        assert_eq!(r.scheduling_where, Some(None));
        assert_eq!(r.gprs, Some(Some((5, 0))));
        assert_eq!(r.early_classmark_3g_restriction, Some(false));
        assert_eq!(r.si2quater, Some(Some(0)));
    }

    #[test]
    fn si3_rest_with_selection_parameters_and_three_digit_network() {
        // 001-123: octets 00 31 21; CCCH-CONF 1; RACH ea 04 00: retransmissions code 3,
        // tx 10, barred, re-establishment allowed, emergency calls not allowed.
        // Rest: H, CBQ 0, offset 10, temporary 0, penalty 0 (8a 00), then
        // 0b = 0000 1011 against 2b = 0010 1011: only bit 18 differs (early classmark H).
        let o = hex("49061b fde8 0031210007 410000 28 f37f ea0400 8a000b2b");
        let Some(SysInfo::Si3(s)) = parse_si(&o) else { panic!() };
        assert_eq!(s.cell_id, 65000);
        assert_eq!(s.lai.network(), "001-123");
        assert_eq!(s.lai.lac, 7);
        assert_eq!(s.control.ccch_conf, 1);
        assert!(s.control.combined());
        assert_eq!(s.control.t3212, 0);
        assert_eq!((s.selection.hysteresis, s.selection.max_power, s.selection.rxlev_min), (7, 19, 63));
        assert!(s.rach.barred && !s.rach.emergency_allowed && s.rach.reestablishment_allowed);
        assert_eq!(s.rach.retransmissions(), 7);
        assert_eq!(s.rest.selection, Some(SelectionParams { cbq: 0, reselect_offset: 10, temporary_offset: 0, penalty_time: 0 }));
        assert_eq!(s.rest.power_offset, None);
        assert_eq!(s.rest.si2ter, Some(false));
        assert_eq!(s.rest.early_classmark, Some(true));
        assert_eq!(s.rest.gprs, Some(None));
        assert_eq!(s.rest.si2quater, Some(None));
    }

    #[test]
    fn si3_rest_cut_short() {
        // Everything present: selection (16 bits) + power offset (3) + ... overflows 32 bits.
        let mut o = hex("49061b");
        o[19] = 0xff;
        o[20] = 0xff;
        o[21] = 0xff;
        // Last bit 0 against padding 1: H, whose position bit is beyond the end.
        o[22] = 0xfe;
        let Some(SysInfo::Si3(s)) = parse_si(&o) else { panic!() };
        assert!(s.rest.selection.is_some());
        assert_eq!(s.rest.power_offset, Some(3));
        assert_eq!(s.rest.gprs, Some(Some((7, 1))));
        assert!(s.rest.si2quater.is_none());
    }

    #[test]
    fn si4_with_and_without_cbch() {
        let o = hex("41061c 22f2103039 4546 680000 64 51e046");
        let Some(SysInfo::Si4(s)) = parse_si(&o) else { panic!() };
        assert_eq!(s.lai.network(), "222-01");
        assert_eq!(s.lai.lac, 0x3039);
        let c = s.cbch.unwrap();
        assert_eq!(c.channel_label(), "SDCCH/8 sub-channel 2");
        assert_eq!((c.timeslot, c.tsc, c.hopping, c.arfcn), (1, 7, false, Some(70)));
        assert_eq!(s.cbch_ma_len, None);
        // Hopping with a mobile allocation of 2 octets.
        let Some(SysInfo::Si4(s)) = parse_si(&hex("51061c22f2103039454668000064 2c f3 05 72 02 8000")) else { panic!() };
        let c = s.cbch.unwrap();
        assert_eq!(c.channel_label(), "SDCCH/4 sub-channel 1");
        assert!(c.hopping);
        assert_eq!(c.maio_hsn, Some((0b1100, 5)));
        assert_eq!(s.cbch_ma_len, Some(2));
        let Some(SysInfo::Si4(s)) = parse_si(&hex("31061c22f2103039454668000000")) else { panic!() };
        assert_eq!(s.cbch, None);
        // 0x64 as the first rest octet of a message without the channel description: not read.
        let Some(SysInfo::Si4(s)) = parse_si(&hex("31061c22f2103039454668000064 51e046")) else { panic!() };
        assert_eq!(s.cbch, None);
    }

    #[test]
    fn si1_si2_lists() {
        // SI 1, bit map 0 with channels 5, 20, 70.
        let mut o = [0x2Bu8; 23];
        o[..3].copy_from_slice(&[0x55, 0x06, 0x19]);
        let mut l = [0u8; 16];
        for n in [5usize, 20, 70] {
            let i = 128 - n;
            l[i / 8] |= 1 << (7 - i % 8);
        }
        o[3..19].copy_from_slice(&l);
        o[19..22].copy_from_slice(&[0x68, 0x00, 0x00]);
        let Some(SysInfo::Si1(s)) = parse_si(&o) else { panic!() };
        assert_eq!(s.cells.arfcns, vec![5, 20, 70]);
        // SI 2 with EXT-IND and BA-IND set, NCC permitted 0xff.
        o[2] = 0x1A;
        o[3] |= 0x30;
        o[19] = 0xFF;
        o[20..23].copy_from_slice(&[0x68, 0x00, 0x00]);
        let Some(SysInfo::Si2(s)) = parse_si(&o) else { panic!() };
        assert!(s.ext_ind && s.ba_ind);
        assert_eq!(s.ncc_permitted, Some(0xFF));
        assert_eq!(s.neighbours.arfcns, vec![5, 20, 70]);
    }

    #[test]
    fn si2quater_index_count() {
        // BA 1, 3G BA 0, MP 1, index 3, count 5 -> 1 0 1 0011 0101 -> 0xA6 0xA0 (+ padding).
        let mut o = hex("050607");
        o[3] = 0xA6;
        o[4] = 0xAB;
        let Some(SysInfo::Si2quater(s)) = parse_si(&o) else { panic!() };
        assert_eq!(s, Si2quater { ba_ind: 1, ba_ind_3g: 0, mp_change_mark: 1, index: 3, count: 5 });
    }

    #[test]
    fn si13_variants() {
        // L: nothing.
        let Some(SysInfo::Si13(s)) = parse_si(&hex("010600")) else { panic!() };
        assert!(!s.present);
        // H, change mark 2, field 0, no GPRS MA, no PBCCH, RAC 0x4D, SPGC 0, PRIO 6, NCO 0.
        // Bits: 1 010 0000 0 0 01001101 0 110 00 -> 1010 0000 0001 0011 0101 1000 = a0 13 58 (+2b).
        let Some(SysInfo::Si13(s)) = parse_si(&hex("010600a01358")) else { panic!() };
        assert!(s.present);
        assert_eq!((s.bcch_change_mark, s.si_change_field), (2, 0));
        assert_eq!((s.si13_change_mark, s.gprs_ma, s.pbcch), (None, false, Some(false)));
        assert_eq!(s.rac, Some(0x4D));
        assert_eq!((s.spgc_ccch_sup, s.priority_access_thr, s.network_control_order), (Some(false), Some(6), Some(0)));
        // GPRS mobile allocation: reading stops after the SI13 change mark.
        // 1 011 0001 1 10 ... = 1011 0001 110x -> b1 c0
        let Some(SysInfo::Si13(s)) = parse_si(&hex("010600b1c0")) else { panic!() };
        assert_eq!((s.bcch_change_mark, s.si_change_field, s.si13_change_mark, s.gprs_ma), (3, 1, Some(2), true));
        assert_eq!(s.rac, None);
        // PBCCH present: stops.
        // 1 000 0000 0 1 -> 1000 0000 01xx -> 80 40
        let Some(SysInfo::Si13(s)) = parse_si(&hex("0106008040")) else { panic!() };
        assert_eq!(s.pbcch, Some(true));
        assert_eq!(s.rac, None);
    }

    #[test]
    fn paging_counts_all_types() {
        // Type 1, no identity.
        assert_eq!(paging_counts(&hex("1506210001f0")), Some(IdCounts { none: 1, ..Default::default() }));
        // Type 1, TMSI + identity 2 (TMSI).
        let c = paging_counts(&hex("4106210005f4aabbccdd1705f411223344")).unwrap();
        assert_eq!(c, IdCounts { tmsi: 2, ..Default::default() });
        assert_eq!(c.label(), "tmsi=2");
        // Type 1, IMSI (type 1) + identity 2 IMEI (type 2 -> other).
        let c = paging_counts(&hex("410621000809101010325476981702 0a00")).unwrap();
        assert_eq!(c, IdCounts { imsi: 1, other: 1, ..Default::default() });
        assert_eq!(c.label(), "imsi=1,other=1");
        // Type 2 with identity 3 (IMSI).
        let c = paging_counts(&hex("55062200aabbccdd11223344170809101010325476")).unwrap();
        assert_eq!(c, IdCounts { tmsi: 2, imsi: 1, ..Default::default() });
        // The same octets outside the message length are rest octets: not counted.
        assert_eq!(paging_counts(&hex("2d062200aabbccdd11223344170809101010325476")).unwrap(), IdCounts { tmsi: 2, ..Default::default() });
        // Type 2 without.
        assert_eq!(paging_counts(&hex("2d062200aabbccdd11223344")).unwrap().tmsi, 2);
        // Type 3.
        assert_eq!(paging_counts(&hex("4d062400")).unwrap(), IdCounts { tmsi: 4, ..Default::default() });
        // Not a paging request / broken length.
        assert_eq!(paging_counts(&hex("49061b")), None);
        assert_eq!(paging_counts(&hex("15062100ff")), None);
        assert_eq!(IdCounts::default().label(), "-");
    }

    #[test]
    fn random_octets_never_panic() {
        let mut x = 99u64;
        for i in 0..50000 {
            let mut o: [u8; 23] = std::array::from_fn(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            });
            o[1] = 0x06;
            o[2] = [0x19, 0x1A, 0x02, 0x03, 0x07, 0x1B, 0x1C, 0x00, 0x21, 0x22, 0x24][i % 11];
            let _ = parse_si(&o);
            let _ = paging_counts(&o);
        }
    }
}
