//! LaCrosse "IT+" sensors TX29 / TX35 (format description: comments of the
//! rtl_433 lacrosse_tx35 decoder): 2-FSK, preamble 1010..., sync word
//! 0x2DD4, then 5 bytes: model nibble 9, 6-bit random identifier, new
//! battery flag, temperature in 3 BCD digits (tenths, offset -40 °C), weak
//! battery flag, 7-bit humidity (0x6A = no humidity sensor), CRC-8
//! (polynomial 0x31, initial value 0) over the first 4 bytes. TX29 sends at
//! about 17.24 kbit/s, TX35 at about 9.58 kbit/s.

use super::{bytes_from, crc8, find_all, Input, Outcome};

pub const NAME: &str = "LaCrosse IT+ sensor (TX29/TX35)";

pub fn decode(inp: &Input, o: &mut Outcome) {
    for row in &inp.a.rows {
        for bits in [row.bits.clone(), row.bits.inverted()] {
            for p in find_all(&bits, 0x2DD4, 16) {
                let d = bytes_from(&bits, p + 16);
                if d.len() < 5 || d[0] >> 4 != 9 || crc8(&d[..4], 0x31, 0) != d[4] {
                    continue;
                }
                let (t10, t1, t01) = (d[1] & 15, d[2] >> 4, d[2] & 15);
                let hum = d[3] & 0x7F;
                if t10 > 9 || t1 > 9 || t01 > 9 || (hum > 100 && hum != 0x6A) {
                    continue;
                }
                let t = t10 as f32 * 10.0 + t1 as f32 + t01 as f32 / 10.0 - 40.0;
                let id = ((d[0] & 15) << 2) | (d[1] >> 6);
                let model = if inp.a.baud() > 13e3 { "TX29" } else { "TX35" };
                let mut f = vec![("model", model.into()), ("temperature", format!("{t:.1} °C"))];
                if hum != 0x6A {
                    f.push(("humidity", format!("{hum} %")));
                }
                f.push(("battery", if d[3] & 0x80 != 0 { "low" } else { "ok" }.into()));
                if d[1] & 0x20 != 0 {
                    f.push(("new battery", "yes".into()));
                }
                o.messages.push(inp.message(NAME, true, format!("{id:02X}"), f, "CRC-8".into()));
            }
        }
    }
}
