//! Packets in the format of the TI CC1101 packet handler (TI CC1101 data
//! sheet, "Packet handling support"): preamble 1010..., the 32-bit sync word
//! D391D391 (the chip default D391 sent twice), a length byte L, L bytes and
//! a CRC-16 (polynomial 0x8005, initial value 0xFFFF, MSB first) over the
//! length and the data. With data whitening the length, data and CRC are
//! XORed with the PN9 sequence (seed 0x1FF); both forms are tried and the
//! CRC decides. Any symbol rate. The meaning of the data depends on the
//! product, so the content is "non decodificato".

use super::{bytes_from, crc16, find_all, hex, Input, Outcome};

pub const NAME: &str = "data packet (CC1101 format)";
const SYNC: u64 = 0xD391_D391;

/// The PN9 whitening sequence (CC1101 data sheet), `n` bytes.
pub fn pn9(n: usize) -> Vec<u8> {
    let mut s: u16 = 0x1FF;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push((s & 0xFF) as u8);
        for _ in 0..8 {
            let fb = ((s >> 5) ^ s) & 1;
            s = (s >> 1) | (fb << 8);
        }
    }
    out
}

/// A frame at the start of `d` (bytes after the sync): (whitened, frame bytes len+data+crc).
pub fn frame(d: &[u8]) -> Option<(bool, Vec<u8>)> {
    for wh in [false, true] {
        let x: Vec<u8> = if wh { d.iter().zip(pn9(d.len())).map(|(a, b)| a ^ b).collect() } else { d.to_vec() };
        let &l = x.first()?;
        let l = l as usize;
        if l >= 2 && x.len() >= l + 3 && crc16(&x[..l + 1], 0x8005, 0xFFFF) == u16::from_be_bytes([x[l + 1], x[l + 2]]) {
            return Some((wh, x[..l + 3].to_vec()));
        }
    }
    None
}

pub fn decode(inp: &Input, o: &mut Outcome) {
    for row in &inp.a.rows {
        let mut next = 0;
        for p in find_all(&row.bits, SYNC, 32) {
            if p < next {
                continue;
            }
            let d = bytes_from(&row.bits, p + 32);
            let Some((wh, x)) = frame(&d[..d.len().min(260)]) else { continue };
            let l = x[0] as usize;
            next = p + 32 + 8 * (l + 3);
            let mut f = vec![("length", format!("{l} bytes")), ("byte 1-3", hex(&x[1..4.min(l + 1)]))];
            if l >= 4 {
                f.push(("byte 4-9", hex(&x[4..10.min(l + 1)])));
            }
            f.push(("speed", format!("{:.0} Bd", inp.a.baud())));
            f.push(("PN9 whitening", if wh { "yes" } else { "no" }.into()));
            f.push(("content", "not decoded".into()));
            let mut m = inp.message(NAME, false, "-".into(), f, "CRC-16".into());
            m.raw = x;
            o.messages.push(m);
        }
    }
}
