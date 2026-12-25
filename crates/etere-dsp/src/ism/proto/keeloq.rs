//! Rolling-code remote controls of the KeeLoq / HCS family (Microchip
//! HCS301 data sheet: "Transmission format"): a preamble of about 23
//! pulses, a header gap of about 10 Te, then 66 bits in pulse width, each
//! 3 Te long: 1 Te pulse = 1, 2 Te pulse = 0, sent LSB first: 32 bits of
//! encrypted (hopping) code, 28 bits of serial number, 4 button bits,
//! battery-low and repeat flags. Recognised only: the hopping part is
//! never read and the code is never shown; the short identifier is the
//! last two hex digits of the serial number. A message needs the whole
//! structure in at least two trains of the same transmission (same serial
//! and buttons, trains less than 1.5 s apart).

use super::{deglitched, median, pairs, short_id, two_widths, Input, Outcome};

pub const NAME: &str = "rolling code remote control (KeeLoq/HCS type)";
const BITS: usize = 66;

struct Seen {
    time: f64,
    first: f64,
    freq: f64,
    serial: u32,
    buttons: u8,
    trains: u32,
    done: bool,
}

#[derive(Default)]
pub struct Trains(Vec<Seen>);

/// The 66-bit trains of a timeline (bits in transmission order).
pub fn trains(tl: &[i32]) -> Vec<Vec<u8>> {
    let p = pairs(&deglitched(tl));
    let mut out = Vec::new();
    let mut i = 0;
    while i + BITS <= p.len() {
        // Header: the gap after pair i, data from pair i + 1.
        let data = &p[i + 1..(i + 1 + BITS).min(p.len())];
        if data.len() < BITS {
            break;
        }
        let mut per: Vec<f32> = data[..BITS - 1].iter().map(|x| x.0 + x.1).collect();
        let pm = median(&mut per);
        let te = pm / 3.0;
        let header = p[i].1;
        let regular = data[..BITS - 1].iter().all(|x| ((x.0 + x.1) - pm).abs() < 0.25 * pm);
        let widths: Vec<f32> = data.iter().map(|x| x.0).collect();
        let split = two_widths(&widths, 1.4);
        let ok = regular
            && te > 60.0
            && header > 6.0 * te
            && header < 16.0 * te
            && split.is_some_and(|(s, l, _)| (s - te).abs() < 0.45 * te && (l - 2.0 * te).abs() < 0.6 * te)
            && preamble(&p[..=i], te);
        if ok {
            let thr = split.expect("checked").2;
            out.push(data.iter().map(|x| (x.0 < thr) as u8).collect());
            i += BITS + 1;
        } else {
            i += 1;
        }
    }
    out
}

/// At least 8 regular pulses before the header (the last pair is the one carrying it).
fn preamble(p: &[(f32, f32)], te: f32) -> bool {
    if p.len() < 9 {
        return false;
    }
    let last = p.len() - 1;
    let pre = &p[last - 8..last];
    pre.iter().all(|x| {
        let per = x.0 + x.1;
        per > 0.6 * te && per < 2.8 * te && x.0 > 0.3 * te && x.0 < 1.6 * te
    }) && p[last].0 < 1.6 * te
}

fn lsb(b: &[u8]) -> u32 {
    b.iter().rev().fold(0u32, |a, &x| (a << 1) | x as u32)
}

/// Loose shape of a train (for masking only): a gap of 2.5-6 ms followed by
/// at least 50 pulses at a regular period.
pub fn looks_like(tl: &[i32]) -> bool {
    let p = pairs(&deglitched(tl));
    (0..p.len()).any(|i| {
        let (g, rest) = (p[i].1, &p[(i + 1).min(p.len())..]);
        if !(2500.0..6000.0).contains(&g) || rest.len() < 50 {
            return false;
        }
        let mut per: Vec<f32> = rest[..49].iter().map(|x| x.0 + x.1).collect();
        let pm = median(&mut per);
        per.iter().filter(|&&x| (x - pm).abs() < 0.25 * pm).count() >= 45
    })
}

pub fn decode(inp: &Input, st: &mut Trains, o: &mut Outcome) {
    st.0.retain(|s| inp.time - s.time < 5.0);
    // Bursts near a recognised train, or shaped like one, are masked even when not read.
    if looks_like(&inp.a.timeline) || st.0.iter().any(|s| (s.freq - inp.freq_hz).abs() < 30e3 && inp.time - s.time < 1.5) {
        o.remote = true;
    }
    for (k, t) in trains(&inp.a.timeline).into_iter().enumerate() {
        o.remote = true;
        let serial = lsb(&t[32..60]);
        let buttons = lsb(&t[60..64]) as u8;
        let vlow = t[64];
        let found = st.0.iter_mut().find(|s| s.serial == serial && s.buttons == buttons && (s.freq - inp.freq_hz).abs() < 30e3 && inp.time - s.time < 1.5);
        let s = match found {
            Some(s) => {
                if k > 0 || inp.time > s.time + 1e-3 {
                    s.trains += 1;
                    s.time = inp.time;
                }
                s
            }
            None => {
                st.0.push(Seen { time: inp.time, first: inp.time, freq: inp.freq_hz, serial, buttons, trains: 1, done: false });
                st.0.last_mut().expect("pushed")
            }
        };
        if s.trains >= 2 && !s.done {
            s.done = true;
            let f = vec![
                ("buttons", format!("{:04b}", s.buttons)),
                ("battery", if vlow != 0 { "low" } else { "ok" }.into()),
                ("content", "not decoded".into()),
            ];
            let mut m = inp.message(NAME, false, short_id(serial as u64), f, format!("preamble, header and 66 bits in {} trains", s.trains));
            m.time = s.first;
            o.messages.push(m);
        }
    }
}
