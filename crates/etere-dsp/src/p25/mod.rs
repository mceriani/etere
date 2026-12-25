//! P25 phase 1 (Project 25, C4FM): recognition of the transmissions on the
//! tuned channel, who calls whom, the clear voice's frames, and the clear
//! messages of a trunked system's control channel. Encrypted transmissions
//! are recognised and labelled, never decoded: their voice frames do not
//! leave [`decoder::P25Decoder`].
//!
//! # Format (checked on two real recordings
//! but for what is marked in [`msg`])
//!
//! 4800 symbols/s on four levels, dibit 01 = +1800 Hz, 00 = +600, 10 =
//! -600, 11 = -1800 (the DMR mapping, [`crate::fsk4::dibit_level`]). The
//! transmitter's pulse is a raised cosine of roll-off 0.2 times (pi f T) /
//! sin(pi f T): the receiver averages over a symbol.
//!
//! A unit is the sync word (24 dibits), the network identifier (32 dibits:
//! NAC, the number that tells the systems apart, and DUID, the unit's kind),
//! the body, zeros up to a multiple of 35 dibits; after every 35 dibits,
//! counted from the sync, one status dibit that is not part of it.
//!
//! * DUID 0, header: 36 Golay (18,6,8) words = Reed-Solomon (36,20,17):
//!   message indicator 72 bits, MFID 8, algorithm 8, key 16, group 16.
//! * DUID 5 and 10, voice (180 ms, alternating): nine voice frames of 72
//!   dibits, 24 Hamming (10,6,3) words and 16 dibits of slow data (ignored).
//!   The words are RS (24,12,13) = the link control (5) or RS (24,16,9) =
//!   message indicator, algorithm and key (10).
//! * DUID 3 and 15, end: bare, or 12 Golay (24,12,8) words = a link control.
//! * DUID 7, control messages: one to three blocks of 98 dibits (rate 1/2
//!   trellis, CRC-16), see [`msg`]. DUID 12, data packet: a header block and
//!   as many as it says after it.
//!
//! Every value shown was read from a word its own code or CRC accepts.

pub mod coding;
pub mod decoder;
pub mod msg;
pub mod synth;

pub use decoder::{EndReason, P25Decoder, P25Event, P25Stats};
pub use msg::{Control, Note};

pub const SYMBOL_RATE: f64 = 4800.0;
/// Sync word, 24 dibits.
pub const SYNC: u64 = 0x5575_F5FF_77FF;
pub const SYNC_SYMBOLS: usize = 24;
pub const NID_SYMBOLS: usize = 32;
/// First dibit of the body.
pub const BODY: usize = SYNC_SYMBOLS + NID_SYMBOLS;
/// Outer (+-3) deviation, Hz.
pub const OUTER_HZ: f64 = 1800.0;
/// Dibits of a voice frame (20 ms of sound).
pub const VOICE_DIBITS: usize = 72;
/// Voice frames of a voice unit.
pub const UNIT_VOICE: usize = 9;

pub const DUID_HEADER: u8 = 0;
pub const DUID_END: u8 = 3;
pub const DUID_LDU1: u8 = 5;
pub const DUID_CONTROL: u8 = 7;
pub const DUID_LDU2: u8 = 10;
pub const DUID_PACKET: u8 = 12;
pub const DUID_END_LC: u8 = 15;

/// Dibits of the bodies: header, voice units, end with link control.
pub const HEADER_BODY: usize = 324;
pub const VOICE_BODY: usize = 784;
pub const END_BODY: usize = 144;

/// Body dibits where the nine voice frames of a voice unit start.
pub const VOICE_AT: [usize; UNIT_VOICE] = [0, 72, 164, 256, 348, 440, 532, 624, 712];
/// Body dibits where the six groups of link data (20 dibits, four Hamming
/// words) start.
pub const LINK_AT: [usize; 6] = [144, 236, 328, 420, 512, 604];

/// Position on the air of dibit `k` of a unit, status dibits counted.
pub const fn on_air(k: usize) -> usize {
    k + k / 35
}

/// Length on the air of a unit with `body` dibits after its identifier.
pub const fn unit_symbols(body: usize) -> usize {
    (BODY + body).div_ceil(35) * 36
}

/// The algorithm number that declares a transmission clear.
pub const ALG_CLEAR: u8 = 0x80;

/// Name of an encryption algorithm.
pub fn algorithm_name(alg: u8) -> String {
    match alg {
        0x81 => "DES-OFB".into(),
        0x82 | 0x83 => "triple DES".into(),
        0x84 => "AES".into(),
        0..=4 | 0x41 => "type 1".into(),
        a => format!("algorithm 0x{a:02X}"),
    }
}

/// What the transmission has declared so far about its encryption.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cipher {
    /// No valid header, encryption word or protected option yet.
    #[default]
    Undeclared,
    Clear,
    /// Algorithm and key number, when declared (the protected option of a
    /// link control says neither).
    Encrypted(Option<(u8, u16)>),
}

impl Cipher {
    /// "voice", "encrypted (AES) · key 0A0B", "waiting for the declaration".
    pub fn text(&self) -> String {
        match self {
            Cipher::Undeclared => "waiting for the declaration".into(),
            Cipher::Clear => "voice".into(),
            Cipher::Encrypted(None) => "encrypted".into(),
            Cipher::Encrypted(Some((alg, key))) => format!("encrypted ({}) · key {key:04X}", algorithm_name(*alg)),
        }
    }

    pub fn encrypted(&self) -> bool {
        matches!(self, Cipher::Encrypted(_))
    }
}

/// The nine octets of a link control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkControl {
    Group { options: u8, group: u16, source: u32 },
    Unit { options: u8, target: u32, source: u32 },
    /// End of the call.
    Release,
    /// Not interpreted: only its number.
    Other(u8),
}

/// Service option bits.
pub const OPT_EMERGENCY: u8 = 0x80;
pub const OPT_PROTECTED: u8 = 0x40;

pub(crate) fn be(b: &[u8]) -> u32 {
    b.iter().fold(0, |v, &x| v << 8 | x as u32)
}

impl LinkControl {
    pub fn parse(b: &[u8; 9]) -> LinkControl {
        match (b[0], b[1]) {
            (0x00, 0 | 1) => LinkControl::Group { options: b[2], group: be(&b[4..6]) as u16, source: be(&b[6..9]) },
            (0x03, 0 | 1) => LinkControl::Unit { options: b[2], target: be(&b[3..6]), source: be(&b[6..9]) },
            (0x0F, _) => LinkControl::Release,
            (n, _) => LinkControl::Other(n),
        }
    }
}

/// A transmission: who calls whom, as far as declared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Talk {
    pub nac: u16,
    /// Group called; 0 is "none" and never stored.
    pub group: Option<u16>,
    /// Radio called (a call between two radios).
    pub target: Option<u32>,
    pub source: Option<u32>,
    pub emergency: bool,
    pub cipher: Cipher,
}

impl Talk {
    /// "from 7654321 to group 1234", the parts known; empty if none.
    pub fn who(&self) -> String {
        let to = match (self.target, self.group) {
            (Some(t), _) => Some(t.to_string()),
            (None, Some(g)) => Some(format!("group {g}")),
            _ => None,
        };
        match (self.source, to) {
            (Some(s), Some(d)) => format!("from {s} to {d}"),
            (Some(s), None) => format!("from {s}"),
            (None, Some(d)) => format!("to {d}"),
            (None, None) => String::new(),
        }
    }

    /// Takes in a valid link control.
    fn apply(&mut self, lc: &LinkControl) {
        let some = |v: u32| (v != 0).then_some(v);
        let options = match *lc {
            LinkControl::Group { options, group, source } => {
                self.group = some(group as u32).map(|g| g as u16);
                self.target = None;
                self.source = some(source);
                options
            }
            LinkControl::Unit { options, target, source } => {
                self.group = None;
                self.target = some(target);
                self.source = some(source);
                options
            }
            _ => return,
        };
        self.emergency = options & OPT_EMERGENCY != 0;
        if options & OPT_PROTECTED != 0 && !self.cipher.encrypted() {
            self.cipher = Cipher::Encrypted(None);
        }
    }

    /// Takes in a valid declaration of algorithm and key. Encrypted once is
    /// encrypted to the end of the transmission.
    fn declare(&mut self, alg: u8, key: u16) {
        if alg != ALG_CLEAR {
            self.cipher = Cipher::Encrypted(Some((alg, key)));
        } else if self.cipher == Cipher::Undeclared {
            self.cipher = Cipher::Clear;
        }
    }
}

/// Header block of a data packet (its CRC-16 valid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet {
    pub outbound: bool,
    pub format: u8,
    pub sap: u8,
    pub mfid: u8,
    pub unit: u32,
    pub blocks: u8,
    pub pad: u8,
}

impl Packet {
    pub fn parse(b: &[u8; 12]) -> Packet {
        Packet { outbound: b[0] & 0x20 != 0, format: b[0] & 31, sap: b[1] & 63, mfid: b[2], unit: be(&b[3..6]), blocks: b[6] & 127, pad: b[7] & 31 }
    }

    pub fn encrypted(&self) -> bool {
        matches!(self.sap, 0x01 | 0x29)
    }

    /// Octets of the message: known for the unconfirmed packets, whose
    /// blocks carry nothing but it, the filling and the CRC-32.
    pub fn octets(&self) -> Option<usize> {
        (self.format == 0x15).then(|| (self.blocks as usize * 12).checked_sub(4 + self.pad as usize)).flatten()
    }

    /// What it is, and how long; never its content.
    pub fn text(&self) -> String {
        let kind = match (self.format, self.sap) {
            (3, _) => "packet acknowledgement".to_string(),
            (_, 0x01) => "encrypted data packet".into(),
            (_, 0x29) => "encrypted key management packet".into(),
            (_, 0x00) => "user data packet".into(),
            (_, 0x04) => "data packet".into(),
            (_, 0x05) => "address resolution packet".into(),
            (_, 0x06) => "packet data control".into(),
            (_, 0x20) => "registration packet".into(),
            (_, 0x28) => "key management packet".into(),
            (_, 0x3D | 0x3F) => "control message in several blocks, not interpreted".into(),
            (_, s) => format!("packet of service 0x{s:02X}"),
        };
        let size = match self.octets() {
            Some(n) => format!("{n} octets"),
            None if self.blocks == 1 => "1 block".into(),
            None => format!("{} blocks", self.blocks),
        };
        format!("{kind}, {size}")
    }
}

#[cfg(test)]
mod tests;
