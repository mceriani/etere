//! Fine Offset OOK sensors (format description: comments of the rtl_433
//! fineoffset and fineoffset_wh1080 decoders): pulse width, about 544 us
//! = 1 and 1524 us = 0, gaps of about 1036 us; a preamble byte 0xFF, then
//!  - WH2 (type nibble 4): 8-bit identifier, 12-bit temperature (sign bit +
//!    11 bits, tenths of a degree), humidity (0xFF = none), CRC-8;
//!  - WH1080 (type nibble A): 8-bit identifier, 12-bit temperature (tenths
//!    of a degree + 40 °C), humidity, wind average and gust (0.34 m/s
//!    steps), 12-bit rain counter (0.3 mm steps), battery and wind
//!    direction (16 sectors), CRC-8.
//!
//! CRC-8: polynomial 0x31, initial value 0, over the bytes after the preamble.

use super::{crc8, deglitched, pairs, two_widths, Input, Outcome};

pub const NAME_WH2: &str = "Fine Offset WH2 sensor";
pub const NAME_WH1080: &str = "Fine Offset WH1080 weather station";

/// Bits of the timeline in pulse width (short = 1), with the gap after each
/// pulse (us). The short pulse is about 0.5 ms (accepted 0.25..1 ms).
pub fn pwm_bits(tl: &[i32]) -> Option<(Vec<u8>, Vec<f32>)> {
    let p = pairs(&deglitched(tl));
    if p.len() < 40 {
        return None;
    }
    let w: Vec<f32> = p.iter().map(|x| x.0).collect();
    let (s, l, thr) = two_widths(&w, 2.0)?;
    if l > 4.0 * s || !(250.0..1000.0).contains(&s) {
        return None;
    }
    Some((w.iter().map(|&x| (x < thr) as u8).collect(), p.iter().map(|x| x.1).collect()))
}

/// The gaps inside a frame are all about the same (within 40 % of their median).
fn constant_gaps(g: &[f32]) -> bool {
    let mut v = g.to_vec();
    let m = super::median(&mut v);
    m > 0.0 && g.iter().all(|&x| (x - m).abs() < 0.4 * m)
}

fn byte(b: &[u8], at: usize) -> u8 {
    b[at..at + 8].iter().fold(0u8, |a, &x| (a << 1) | x)
}

pub fn decode(inp: &Input, o: &mut Outcome) {
    let Some((b, gaps)) = pwm_bits(&inp.a.timeline) else { return };
    let mut i = 0;
    while i + 12 <= b.len() {
        if byte(&b, i) != 0xFF || b[i + 8..i + 12] == [1, 1, 1, 1] {
            i += 1;
            continue;
        }
        let ty = b[i + 8..i + 12].iter().fold(0u8, |a, &x| (a << 1) | x);
        let s = i + 8;
        let n = match ty {
            4 => 5,
            0xA => 10,
            _ => {
                i += 1;
                continue;
            }
        };
        if s + 8 * n > b.len() {
            break;
        }
        let d: Vec<u8> = (0..n).map(|k| byte(&b, s + 8 * k)).collect();
        // The last gap of the frame may be the end of the burst.
        if crc8(&d[..n - 1], 0x31, 0) != d[n - 1] || !constant_gaps(&gaps[i..s + 8 * n - 1]) {
            i += 1;
            continue;
        }
        let id = (d[0] << 4) | (d[1] >> 4);
        if ty == 4 {
            let raw = (((d[1] & 15) as u16) << 8) | d[2] as u16;
            let t = (raw & 0x7FF) as f32 / 10.0 * if raw & 0x800 != 0 { -1.0 } else { 1.0 };
            if (-40.0..=70.0).contains(&t) && (d[3] <= 100 || d[3] == 0xFF) {
                let mut f = vec![("temperature", format!("{t:.1} °C"))];
                if d[3] != 0xFF {
                    f.push(("humidity", format!("{} %", d[3])));
                }
                o.messages.push(inp.message(NAME_WH2, true, format!("{id:02X}"), f, "CRC-8".into()));
            }
        } else {
            let t = ((((d[1] & 3) as u16) << 8 | d[2] as u16) as f32 - 400.0) / 10.0;
            let rain = (((d[6] & 15) as u16) << 8 | d[7] as u16) as f32 * 0.3;
            if (-40.0..=70.0).contains(&t) && d[3] <= 100 && d[8] & 0xF0 <= 0x10 {
                let f = vec![
                    ("temperature", format!("{t:.1} °C")),
                    ("humidity", format!("{} %", d[3])),
                    ("mean wind", format!("{:.1} m/s", d[4] as f32 * 0.34)),
                    ("gust", format!("{:.1} m/s", d[5] as f32 * 0.34)),
                    ("rain", format!("{rain:.1} mm")),
                    ("direction", format!("{:.1}°", (d[8] & 15) as f32 * 22.5)),
                    ("battery", if d[8] & 0xF0 != 0 { "low" } else { "ok" }.into()),
                ];
                o.messages.push(inp.message(NAME_WH1080, true, format!("{id:02X}"), f, "CRC-8".into()));
            }
        }
        i = s + 8 * n;
    }
}
