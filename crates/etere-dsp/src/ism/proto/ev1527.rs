//! Fixed-code remote controls and door / window sensors of the EV1527
//! family (EV1527 data sheet): each code word is a sync pulse of 1 Te with
//! a gap of 31 Te, then 24 bits of 4 Te each: 1 = 3 Te pulse + 1 Te gap,
//! 0 = 1 Te pulse + 3 Te gap; 20 bits of identifier, 4 data (button) bits.
//! The word is repeated while the button is held. No checksum: a message
//! needs two identical words in the same train. The identifier is never
//! shown in full, only its last two hex digits.

use super::{deglitched, pairs, rows_of, short_id, two_widths, Input, Outcome};

pub const NAME: &str = "fixed code remote control / sensor (EV1527 type)";

/// The 24-bit words of a timeline, with the period 4 Te of each.
pub fn words(tl: &[i32]) -> Vec<u32> {
    let p = pairs(&deglitched(tl));
    let mut out = Vec::new();
    // Rows end at the sync gaps (> 12 Te; Te is at least 80 us).
    let mut per: Vec<f32> = p.iter().map(|x| x.0 + x.1).filter(|&v| v > 0.0).collect();
    let pm = super::median(&mut per);
    if pm <= 0.0 {
        return out;
    }
    for row in rows_of(&p, 3.0 * pm) {
        // 24 data pairs, then (optionally) the sync pulse whose gap ends the row.
        if row.len() != 24 && row.len() != 25 {
            continue;
        }
        let te = pm / 4.0;
        let data = &row[..24];
        let regular = data[..23].iter().all(|x| ((x.0 + x.1) - pm).abs() < 0.25 * pm);
        let w: Vec<f32> = data.iter().map(|x| x.0).collect();
        let Some((s, l, thr)) = two_widths(&w, 2.0) else { continue };
        if !regular || (s - te).abs() > 0.5 * te || (l - 3.0 * te).abs() > 0.8 * te {
            continue;
        }
        // The sync gap: about 31 Te after the last pair of the previous row or this one.
        let sync = row.last().expect("row").1;
        if row.len() == 25 && !(15.0 * te..45.0 * te).contains(&sync) {
            continue;
        }
        out.push(data.iter().fold(0u32, |a, x| (a << 1) | (x.0 > thr) as u32));
    }
    out
}

pub fn decode(inp: &Input, o: &mut Outcome) {
    let w = words(&inp.a.timeline);
    if !w.is_empty() {
        o.remote = true;
    }
    let mut best: Option<(u32, usize)> = None;
    for &x in &w {
        let n = w.iter().filter(|&&y| y == x).count();
        if n >= 2 && best.is_none_or(|b| n > b.1) {
            best = Some((x, n));
        }
    }
    let Some((x, n)) = best else { return };
    let id = x >> 4;
    if id == 0 || id == 0xF_FFFF {
        return;
    }
    let f = vec![("buttons", format!("{:04b}", x & 15))];
    o.messages.push(inp.message(NAME, true, short_id(id as u64), f, format!("{n} identical repeats")));
}
