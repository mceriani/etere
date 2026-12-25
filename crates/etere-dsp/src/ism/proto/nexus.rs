//! Thermo-hygrometers of the "Nexus" family (format description: comments
//! of the rtl_433 nexus decoder): OOK pulse position, pulses of about
//! 500 us, gap 1000 us = 0, 2000 us = 1, about 4000 us between the repeated
//! 36-bit words: 8-bit identifier, battery bit, test bit, 2-bit channel,
//! 12-bit signed temperature in tenths of a degree, the fixed nibble 1111,
//! 8-bit humidity (0 = temperature only). No checksum: a message needs two
//! identical words in the same train, the fixed nibble, a valid channel and
//! plausible values.

use super::{deglitched, median, pairs, rows_of, two_widths, Input, Outcome};

pub const NAME: &str = "Nexus type thermo-hygrometer (36 bits)";

/// The 36-bit words of a timeline. Pulses and gaps may come out longer or
/// shorter by a constant (the slicing level), so the gaps are judged
/// against the short gap: rows end at gaps over 2.9 short gaps (the long
/// gap is about 2, the separator about 4), bits split at the geometric mean
/// of the two gap widths.
pub fn words(tl: &[i32]) -> Vec<u64> {
    let p = pairs(&deglitched(tl));
    let mut out = Vec::new();
    let mut pw: Vec<f32> = p.iter().map(|x| x.0).collect();
    let pu = median(&mut pw);
    let mut gs: Vec<f32> = p.iter().map(|x| x.1).filter(|&g| g > 0.0).collect();
    if pu <= 0.0 || gs.len() < 36 {
        return out;
    }
    gs.sort_by(|a, b| a.total_cmp(b));
    let g0 = gs[gs.len() / 5];
    for row in rows_of(&p, 2.9 * g0) {
        // 36 bits are the gaps after the first 36 pulses; a 37th pulse closes the word.
        if row.len() != 37 && row.len() != 38 {
            continue;
        }
        let gaps: Vec<f32> = row[..36].iter().map(|x| x.1).collect();
        let Some((s, l, thr)) = two_widths(&gaps, 1.5) else { continue };
        let ok = row.iter().all(|x| x.0 > 0.5 * pu && x.0 < 1.6 * pu) && l < 3.0 * s && gaps.iter().all(|&g| g > 0.6 * s && g < 1.4 * l);
        if !ok {
            continue;
        }
        out.push(gaps.iter().fold(0u64, |a, &g| (a << 1) | (g > thr) as u64));
    }
    out
}

pub struct Reading {
    pub id: u8,
    pub battery_ok: bool,
    pub channel: u8,
    pub temp_c: f32,
    pub humidity: u8,
}

pub fn parse(w: u64) -> Option<Reading> {
    let id = (w >> 28) as u8;
    let flags = ((w >> 24) & 15) as u8;
    let ch = flags & 3;
    let raw = ((w >> 12) & 0xFFF) as i32;
    let temp = if raw & 0x800 != 0 { raw - 0x1000 } else { raw } as f32 / 10.0;
    let fixed = (w >> 8) & 15;
    let hum = (w & 0xFF) as u8;
    if fixed != 15 || ch == 3 || hum > 100 || !(-40.0..=70.0).contains(&temp) || id == 0 || id == 0xFF {
        return None;
    }
    Some(Reading { id, battery_ok: flags & 8 != 0, channel: ch + 1, temp_c: temp, humidity: hum })
}

pub fn decode(inp: &Input, o: &mut Outcome) {
    let w = words(&inp.a.timeline);
    let mut best: Option<(u64, usize)> = None;
    for &x in &w {
        let n = w.iter().filter(|&&y| y == x).count();
        if n >= 2 && best.is_none_or(|b| n > b.1) {
            best = Some((x, n));
        }
    }
    let Some((x, n)) = best else { return };
    let Some(r) = parse(x) else { return };
    let mut f = vec![("channel", r.channel.to_string()), ("temperature", format!("{:.1} °C", r.temp_c))];
    if r.humidity > 0 {
        f.push(("humidity", format!("{} %", r.humidity)));
    }
    f.push(("battery", if r.battery_ok { "ok" } else { "low" }.into()));
    o.messages.push(inp.message(NAME, true, format!("{:02X}", r.id), f, format!("{n} identical repeats, fixed nibble 1111")));
}
