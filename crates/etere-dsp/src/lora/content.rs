//! What a packet's octets are: an amateur APRS packet, a LoRaWAN frame, a
//! text, or data nobody described.

use crate::ax25::Frame;

/// What precedes the text of an APRS packet.
const APRS_PREFIX: [u8; 3] = [b'<', 0xFF, 0x01];
/// Sync word of the public LoRaWAN networks.
const LORAWAN_SYNC: u8 = 0x34;

#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    Aprs(Frame),
    Lorawan(Wan),
    Text(String),
    /// Octets of a format that is not known.
    Data(usize),
}

/// Kind of a LoRaWAN frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WanKind {
    JoinRequest,
    JoinAccept,
    /// Data from a device (or to one), octets of its content: always
    /// encrypted by the standard. 0: only the frame's own header.
    Data { up: bool, octets: usize },
    Rejoin,
    Proprietary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wan {
    pub kind: WanKind,
    /// Lowest octet of the device's address or identifier: no more of it
    /// is kept.
    pub device: Option<u8>,
}

impl Wan {
    /// None when the frame is not well formed.
    fn parse(b: &[u8]) -> Option<Wan> {
        let (&head, len) = (b.first()?, b.len());
        if head & 0x1F != 0 && head >> 5 != 7 {
            return None;
        }
        let wan = |kind, device| Some(Wan { kind, device });
        match head >> 5 {
            0 if len == 23 => wan(WanKind::JoinRequest, Some(b[9])),
            1 if len == 17 || len == 33 => wan(WanKind::JoinAccept, None),
            t @ 2..=5 if len >= 12 => {
                // Address 4, control 1, counter 2, options, port, content, MIC 4.
                let rest = len.checked_sub(12 + (b[5] & 15) as usize)?;
                wan(WanKind::Data { up: t % 2 == 0, octets: rest.saturating_sub(1) }, Some(b[1]))
            }
            6 if (len == 19 && matches!(b[1], 0 | 2)) || (len == 24 && b[1] == 1) => wan(WanKind::Rejoin, Some(if b[1] == 1 { b[10] } else { b[5] })),
            7 if len >= 5 => wan(WanKind::Proprietary, None),
            _ => None,
        }
    }

    pub fn text(&self) -> String {
        match self.kind {
            WanKind::JoinRequest => "Asks to join the network".into(),
            WanKind::JoinAccept => "Accepted into the network".into(),
            WanKind::Data { octets: 0, .. } => "No data, link control only".into(),
            WanKind::Data { up: true, octets } => format!("Data, {}, encrypted", octets_text(octets)),
            WanKind::Data { up: false, octets } => format!("Data to the device, {}, encrypted", octets_text(octets)),
            WanKind::Rejoin => "Asks to join the network again".into(),
            WanKind::Proprietary => "Proprietary frame".into(),
        }
    }
}

pub fn octets_text(n: usize) -> String {
    format!("{n} octet{}", if n == 1 { "" } else { "s" })
}

/// The content, decided by the octets (and the sync word).
pub fn read(octets: &[u8], sync: u8) -> Content {
    if let Some(f) = octets.strip_prefix(&APRS_PREFIX).and_then(|t| Frame::from_text(t, false)) {
        return Content::Aprs(f);
    }
    if sync == LORAWAN_SYNC {
        if let Some(w) = Wan::parse(octets) {
            return Content::Lorawan(w);
        }
    }
    if let Some(f) = Frame::from_text(octets, true) {
        return Content::Aprs(f);
    }
    let text = octets.trim_ascii_end();
    if text.len() >= 4 && text.iter().all(|c| (0x20..0x7F).contains(c)) {
        return Content::Text(String::from_utf8_lossy(text).into_owned());
    }
    Content::Data(octets.len())
}

/// The station an APRS packet was heard through: the last one of its path
/// that has repeated it.
pub fn heard_through(f: &Frame) -> Option<String> {
    f.path.iter().rfind(|a| a.repeated).map(|a| a.text())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aprs(t: &[u8]) -> Vec<u8> {
        [&APRS_PREFIX, t].concat()
    }

    #[test]
    fn aprs_with_and_without_the_prefix() {
        let Content::Aprs(f) = read(&aprs(b"IW2QQ-9>APLRT1,WIDE1-1,IR2ZZ-13*:!4530.60N/00919.80E>088/036x"), 0x12) else { panic!() };
        assert_eq!((f.source.text(), heard_through(&f)), ("IW2QQ-9".into(), Some("IR2ZZ-13".into())));
        let p = f.position.as_ref().unwrap();
        assert!((p.lat - 45.51).abs() < 1e-6 && (p.lon - 9.33).abs() < 1e-6);
        // Mic-E: the latitude is in the destination.
        let Content::Aprs(f) = read(&aprs(b"IW2QQ-9>T5SPQZ,WIDE1-1:`%'(n\x1c\x1c>/"), 0x12) else { panic!() };
        assert_eq!(f.position.as_ref().unwrap().format, "Mic-E");
        assert_eq!(heard_through(&f), None);
        // Letters after the hyphen are used too.
        let Content::Aprs(f) = read(&aprs(b"IR2ZZ-L1>APLRG1:>testing"), 0x12) else { panic!() };
        assert_eq!(f.source.text(), "IR2ZZ-L1");
        // Without the prefix: only a well-formed header.
        assert!(matches!(read(b"IQ2XX-10>APLRG1,WIDE1-1:>testing", 0x12), Content::Aprs(_)));
        assert!(matches!(read(b"level>HIGH: 12", 0x12), Content::Text(_)));
        assert!(matches!(read(b"A>B:C", 0x12), Content::Text(_)));
        assert!(matches!(read(&aprs(b"no header here"), 0x12), Content::Data(17)));
    }

    #[test]
    fn lorawan_frames() {
        // Invented identifiers. Data from a device: address 26011B3F, two
        // octets of options, port 1, 5 octets.
        let mut b = vec![0x40, 0x3F, 0x1B, 0x01, 0x26, 0x82, 1, 0, 2, 3, 1];
        b.extend([9; 5 + 4]);
        let Content::Lorawan(w) = read(&b, 0x34) else { panic!() };
        assert_eq!(w, Wan { kind: WanKind::Data { up: true, octets: 5 }, device: Some(0x3F) });
        assert_eq!(w.text(), "Data, 5 octets, encrypted");
        // The same octets with another sync word are not said to be LoRaWAN.
        assert_eq!(read(&b, 0x12), Content::Data(20));
        // Options longer than the frame.
        b[5] = 0x8F;
        assert_eq!(read(&b, 0x34), Content::Data(20));
        let mut j = vec![0u8; 23];
        j[9] = 0xA2;
        assert_eq!(read(&j, 0x34), Content::Lorawan(Wan { kind: WanKind::JoinRequest, device: Some(0xA2) }));
        assert_eq!(read(&j[..22], 0x34), Content::Data(22));
        assert_eq!(read(&[0x60, 1, 2, 3, 4, 0, 0, 0, 9, 9, 9, 9], 0x34), Content::Lorawan(Wan { kind: WanKind::Data { up: false, octets: 0 }, device: Some(1) }));
    }

    #[test]
    fn text_and_data() {
        assert_eq!(read(b"TEMP 21.4", 0x12), Content::Text("TEMP 21.4".into()));
        assert_eq!(read(b"TEMP 21.4\r\n", 0x12), Content::Text("TEMP 21.4".into()));
        assert_eq!(read(b"abc", 0x12), Content::Data(3));
        assert_eq!(read(b"TEMP\x0121", 0x12), Content::Data(7));
    }
}
