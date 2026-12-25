//! A 2-FSK data link seen at 433 MHz (9600 Bd, +-45 kHz): preamble 1010...,
//! sync word 0x2DD4, the ASCII header "jack", a length byte L, L bytes and
//! a CRC-16 (polynomial 0x8005, initial value 0, MSB first) over the header,
//! the length and the L bytes. Format worked out from the recording itself
//! (no public description found); the product is unknown, so the name is
//! generic and the content is shown in hex only.
//!
//! Each frame is often followed, 150-250 ms later, by a weaker burst on the
//! same carrier ("risposta"); those carrying the sync without a valid frame
//! are labelled, not decoded.

use super::{bytes_from, crc16, find_all, hex, Input, Outcome};

pub const NAME: &str = "'jack' data link";
const SYNC: u64 = 0x2DD4;
const MAGIC: &[u8; 4] = b"jack";

/// Valid frames of the last second: (time, frequency).
#[derive(Default)]
pub struct Recent(Vec<(f64, f64)>);

pub fn decode(inp: &Input, recent: &mut Recent, o: &mut Outcome) {
    let mut sync_seen = false;
    let mut magic_seen = false;
    let mut valid = false;
    for row in &inp.a.rows {
        for p in find_all(&row.bits, SYNC, 16) {
            sync_seen = true;
            let d = bytes_from(&row.bits, p + 16);
            if d.len() < 7 || &d[..4] != MAGIC {
                continue;
            }
            magic_seen = true;
            let l = d[4] as usize;
            if d.len() < l + 7 || crc16(&d[..l + 5], 0x8005, 0) != u16::from_be_bytes([d[l + 5], d[l + 6]]) {
                continue;
            }
            valid = true;
            let mut f = vec![("length", format!("{l} bytes"))];
            if l >= 3 {
                f.push(("counter", format!("{:02X}", d[7])));
            }
            f.push(("data", hex(&d[5..l + 5])));
            o.messages.push(inp.message(NAME, false, "-".into(), f, "CRC-16".into()));
        }
    }
    recent.0.retain(|&(t, _)| inp.time - t < 1.0);
    if valid {
        recent.0.push((inp.time, inp.freq_hz));
    } else if sync_seen {
        // The sync word 0x2DD4 is common to many radio chips: only bursts
        // after a valid frame on the same carrier, or with the header, are labelled.
        let after = recent.0.iter().any(|&(t, f)| inp.time > t && (inp.freq_hz - f).abs() < 80e3);
        if after {
            o.label = Some("'jack' reply");
        } else if magic_seen {
            o.label = Some("'jack' without a valid CRC");
        }
    }
}
