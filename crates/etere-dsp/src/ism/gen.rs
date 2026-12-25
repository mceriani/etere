//! Synthetic frames of every decoded format, with random contents, for the
//! tests and for `etere --ism-test --synthetic`. Each generator returns the
//! waveform, the protocol name and identifier the decoder must report, and
//! the bandwidth in which the S/N of the tables is measured (the occupied
//! band: 2 / shortest pulse for on-off keying, Carson's rule
//! 2 * (deviation + rate / 2) for FSK, the swept band for chirps).

use super::proto::{self, cc1101, crc16, crc8, wmbus};
use super::synth::{manchester_timeline, Rng, Scene};

pub enum Wave {
    /// Pulse/gap timeline (us), + = carrier on.
    Ook(Vec<i32>),
    /// Bits at `baud`, tones at +-`dev` (1 = upper).
    Fsk { bits: Vec<u8>, baud: f64, dev: f64 },
    /// Gaussian 2-FSK: bits at `baud`, tones at +-`dev` (1 = upper),
    /// bandwidth-time product `bt`.
    Gfsk { bits: Vec<u8>, baud: f64, dev: f64, bt: f64 },
    /// LoRa-type chirps: band, spreading factor, symbols (value, up).
    Chirp { bw: f64, sf: u32, symbols: Vec<(u32, bool)> },
}

pub struct Frame {
    pub wave: Wave,
    pub protocol: &'static str,
    pub id: String,
    pub bw_hz: f64,
    /// Duration (s).
    pub secs: f64,
    /// The fields the decoder must report (empty: not checked).
    pub fields: Vec<(&'static str, String)>,
    /// Where the frame belongs (Hz), for formats on fixed channels (the
    /// tables place it there, plus its frequency error); None: anywhere.
    pub at_hz: Option<f64>,
    /// Start of the sync word from the start of the frame (s).
    pub sync_s: f64,
}

/// The generator names, in the order of the tables.
pub const NAMES: &[&str] = &[
    "oregon1", "jack", "cc1101", "cc1101-pn9", "keeloq", "carrier", "lora", "oregon21", "oregon3", "nexus", "tx29", "wh2", "wh1080", "wmbus-t1", "wmbus-c1", "ev1527",
    "tpms-psa", "tpms-renault", "tpms-hyundai", "tpms-toyota", "tpms-bmw", "tpms-ford",
    "wmbus-n-a2400", "wmbus-n-a4800", "wmbus-n-b2400", "wmbus-n-b4800",
];

fn bits_of(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().flat_map(|&b| (0..8).rev().map(move |k| (b >> k) & 1)).collect()
}

fn alternating(n: usize) -> Vec<u8> {
    (0..n).map(|i| ((i + 1) % 2) as u8).collect()
}

fn rand_byte(r: &mut Rng) -> u8 {
    r.next_u64() as u8
}

fn duration(w: &Wave) -> f64 {
    match w {
        Wave::Ook(t) => t.iter().map(|d| d.unsigned_abs() as f64).sum::<f64>() * 1e-6,
        Wave::Fsk { bits, baud, .. } | Wave::Gfsk { bits, baud, .. } => bits.len() as f64 / baud,
        Wave::Chirp { bw, sf, symbols } => symbols.len() as f64 * (1u64 << sf) as f64 / bw,
    }
}

fn frame(wave: Wave, protocol: &'static str, id: String, bw_hz: f64) -> Frame {
    let secs = duration(&wave);
    Frame { wave, protocol, id, bw_hz, secs, fields: Vec::new(), at_hz: None, sync_s: 0.0 }
}

fn fsk_bw(dev: f64, baud: f64) -> f64 {
    2.0 * (dev + baud / 2.0)
}

/// A random frame of generator `name`.
pub fn make(name: &str, r: &mut Rng) -> Option<Frame> {
    Some(match name {
        "oregon1" => oregon1(r),
        "oregon21" | "oregon3" => oregon2(r, name == "oregon21"),
        "jack" => jack(r),
        "cc1101" | "cc1101-pn9" => cc(r, name == "cc1101-pn9"),
        "keeloq" => keeloq(r),
        "carrier" => frame(Wave::Ook(vec![2000 + (r.uniform() * 20000.0) as i32]), proto::misc::CARRIER, "-".into(), 1e3),
        "lora" => lora(r),
        "nexus" => nexus(r),
        "tx29" => tx29(r),
        "wh2" | "wh1080" => fineoffset(r, name == "wh1080"),
        "wmbus-t1" | "wmbus-c1" => wmbus_frame(r, name == "wmbus-c1"),
        "ev1527" => ev1527(r),
        "tpms-psa" | "tpms-renault" | "tpms-hyundai" | "tpms-ford" => tyre_aaa9(r, name),
        "tpms-toyota" => tyre_toyota(r),
        "tpms-bmw" => tyre_bmw(r),
        "wmbus-n-a2400" => wmbus_n(r, false, 2400.0),
        "wmbus-n-a4800" => wmbus_n(r, false, 4800.0),
        "wmbus-n-b2400" => wmbus_n(r, true, 2400.0),
        "wmbus-n-b4800" => wmbus_n(r, true, 4800.0),
        _ => return None,
    })
}

/// Places a frame at `t0` (s), carrier offset `offset_hz`, amplitude `amp`.
pub fn place(sc: &mut Scene, f: &Frame, t0: f64, offset_hz: f64, amp: f32) {
    match &f.wave {
        Wave::Ook(t) => sc.ook(t0, offset_hz, amp, t),
        Wave::Fsk { bits, baud, dev } => sc.fsk(t0, offset_hz, *dev, *baud, amp, bits),
        Wave::Gfsk { bits, baud, dev, bt } => sc.gfsk(t0, offset_hz, *dev, *baud, *bt, amp, bits),
        Wave::Chirp { bw, sf, symbols } => chirps(sc, t0, offset_hz, amp, *bw, *sf, symbols),
    }
}

fn chirps(sc: &mut Scene, t0: f64, offset: f64, amp: f32, bw: f64, sf: u32, symbols: &[(u32, bool)]) {
    let m = (1u64 << sf) as f64;
    let ts = m / bw;
    let mut ph = 0.0f64;
    let a = (t0 * sc.rate).round() as usize;
    let per = ts * sc.rate;
    for (k, &(v, up)) in symbols.iter().enumerate() {
        let s0 = (k as f64 * per).round() as usize;
        let s1 = ((k + 1) as f64 * per).round() as usize;
        for i in s0..s1 {
            let t = (i - s0) as f64 / sc.rate;
            // Frequency from -bw/2, rising (or falling) through the band, starting at the symbol value.
            let x = ((v as f64 / m) + t / ts).fract();
            let f = if up { -bw / 2.0 + x * bw } else { bw / 2.0 - x * bw };
            ph += 2.0 * std::f64::consts::PI * (offset + f) / sc.rate;
            if let Some(z) = sc.z.get_mut(a + i) {
                let (s, c) = ph.sin_cos();
                z.0 += amp * c as f32;
                z.1 += amp * s as f32;
            }
        }
    }
}

fn lora(r: &mut Rng) -> Frame {
    let sf = 7 + (r.next_u64() % 3) as u32;
    let bw = 125e3;
    let mut s: Vec<(u32, bool)> = vec![(0, true); 8];
    s.push((8, true));
    s.push((16, true));
    s.push((0, false));
    s.push((0, false));
    for _ in 0..20 {
        s.push(((r.next_u64() % (1 << sf)) as u32, true));
    }
    frame(Wave::Chirp { bw, sf, symbols: s }, proto::misc::LORA, "-".into(), bw)
}

fn bcd_temp(r: &mut Rng, lo: f64, hi: f64) -> i32 {
    (lo * 10.0 + r.uniform() * (hi - lo) * 10.0).round() as i32
}

fn oregon1(r: &mut Rng) -> Frame {
    let t = bcd_temp(r, -20.0, 40.0);
    let a = t.unsigned_abs();
    let id = (r.next_u64() % 16) as u8;
    let ch = (r.next_u64() % 3) as u8;
    let b0 = id | (ch << 6);
    let b1 = ((a % 10) as u8) | (((a / 10 % 10) as u8) << 4);
    let b2 = ((a / 100) as u8) | if t < 0 { 0x20 } else { 0 };
    let s = b0 as u16 + b1 as u16 + b2 as u16;
    let b3 = ((s & 0xFF) + (s >> 8)) as u8;
    let data: Vec<u8> = [b0, b1, b2, b3].iter().flat_map(|&b| (0..8).map(move |k| (b >> k) & 1)).collect();
    let half = 1465;
    let mut tl = manchester_timeline(&[1u8; 12], half);
    // Sync: the low half of the last preamble bit grows to 4.2 ms, 5.78 ms pulse, 5.2 ms gap.
    *tl.last_mut().expect("tl") = -4200;
    tl.push(5780);
    tl.push(-5200);
    let d = manchester_timeline(&data, half);
    for x in d {
        match tl.last_mut() {
            Some(l) if (*l > 0) == (x > 0) => *l += x,
            _ => tl.push(x),
        }
    }
    if tl.last().is_some_and(|&x| x < 0) {
        tl.pop();
    }
    frame(Wave::Ook(tl), proto::oregon::NAME_V1, format!("{id:X}"), 2e6 / half as f64)
}

fn oregon2(r: &mut Rng, v21: bool) -> Frame {
    let th = r.uniform() < 0.5;
    let ty: u16 = if v21 { if th { 0x1D20 } else { 0xEC40 } } else { 0xF824 };
    let hum = ty != 0xEC40;
    let t = bcd_temp(r, -20.0, 40.0);
    let a = t.unsigned_abs();
    let rc = rand_byte(r);
    let mut n: Vec<u8> = vec![(ty >> 12) as u8, (ty >> 8 & 15) as u8, (ty >> 4 & 15) as u8, (ty & 15) as u8];
    n.push([1u8, 2, 4][(r.next_u64() % 3) as usize]);
    n.push(rc >> 4);
    n.push(rc & 15);
    n.push(0);
    n.push((a % 10) as u8);
    n.push((a / 10 % 10) as u8);
    n.push((a / 100 % 10) as u8);
    n.push(if t < 0 { 8 } else { 0 });
    if hum {
        let h = 20 + (r.next_u64() % 75) as u8;
        n.push(h % 10);
        n.push(h / 10);
        n.push(0);
    }
    let sum: u32 = n.iter().map(|&x| x as u32).sum();
    n.push((sum & 15) as u8);
    n.push((sum >> 4 & 15) as u8);
    let mut d: Vec<u8> = vec![1; if v21 { 16 } else { 24 }];
    d.extend([0, 1, 0, 1]);
    for x in &n {
        d.extend((0..4).map(|k| (x >> k) & 1));
    }
    let raw: Vec<u8> = if v21 { d.iter().flat_map(|&b| [1 - b, b]).collect() } else { d };
    let mut tl = manchester_timeline(&raw, 488);
    if v21 {
        let copy = tl.clone();
        match tl.last_mut() {
            Some(l) if *l < 0 => *l -= 10_000,
            _ => tl.push(-10_000),
        }
        tl.extend(copy);
    }
    while tl.last().is_some_and(|&x| x < 0) {
        tl.pop();
    }
    let name = if v21 { proto::oregon::NAME_V21 } else { proto::oregon::NAME_V3 };
    frame(Wave::Ook(tl), name, format!("{rc:02X}"), 2e6 / 488.0)
}

fn jack(r: &mut Rng) -> Frame {
    let l = 0x20usize;
    let mut d: Vec<u8> = b"jack".to_vec();
    d.push(l as u8);
    for _ in 0..l {
        d.push(rand_byte(r));
    }
    let c = crc16(&d, 0x8005, 0);
    d.extend(c.to_be_bytes());
    let mut bits = alternating(40);
    bits.extend(bits_of(&[0x2D, 0xD4]));
    bits.extend(bits_of(&d));
    bits.extend(alternating(8));
    frame(Wave::Fsk { bits, baud: 9600.0, dev: 45e3 }, proto::jack::NAME, "-".into(), fsk_bw(45e3, 9600.0))
}

fn cc(r: &mut Rng, pn9: bool) -> Frame {
    let l = 12 + (r.next_u64() % 30) as usize;
    let mut d = vec![l as u8];
    for _ in 0..l {
        d.push(rand_byte(r));
    }
    let c = crc16(&d, 0x8005, 0xFFFF);
    d.extend(c.to_be_bytes());
    if pn9 {
        for (x, w) in d.iter_mut().zip(cc1101::pn9(l + 3)) {
            *x ^= w;
        }
    }
    let baud = if pn9 { 38_383.0 } else { 50_000.0 };
    let dev = if pn9 { 20e3 } else { 25e3 };
    let mut bits = alternating(32);
    bits.extend(bits_of(&[0xD3, 0x91, 0xD3, 0x91]));
    bits.extend(bits_of(&d));
    bits.extend(alternating(8));
    frame(Wave::Fsk { bits, baud, dev }, cc1101::NAME, "-".into(), fsk_bw(dev, baud))
}

fn keeloq(r: &mut Rng) -> Frame {
    let te = 400;
    let serial = (r.next_u64() & 0x0FFF_FFFF) as u32;
    let buttons = 1 + (r.next_u64() % 15) as u32;
    let hop = r.next_u64() as u32;
    let mut b: Vec<u8> = (0..32).map(|k| ((hop >> k) & 1) as u8).collect();
    b.extend((0..28).map(|k| ((serial >> k) & 1) as u8));
    b.extend((0..4).map(|k| ((buttons >> k) & 1) as u8));
    b.extend([0, 0]);
    let mut tl = Vec::new();
    for train in 0..3 {
        for k in 0..23 {
            tl.push(te / 2);
            tl.push(if k == 22 { -10 * te } else { -te / 2 });
        }
        for &x in &b {
            tl.push(if x != 0 { te } else { 2 * te });
            tl.push(if x != 0 { -2 * te } else { -te });
        }
        if train < 2 {
            *tl.last_mut().expect("tl") = -16_000;
        } else {
            tl.pop();
        }
    }
    frame(Wave::Ook(tl), proto::keeloq::NAME, proto::short_id(serial as u64), 2e6 / (te / 2) as f64)
}

fn nexus(r: &mut Rng) -> Frame {
    let id = 1 + r.next_u64() % 254;
    let ch = r.next_u64() % 3;
    let t = bcd_temp(r, -20.0, 40.0);
    let hum = 20 + r.next_u64() % 75;
    let w: u64 = id << 28 | (8 | ch) << 24 | ((t as i64 as u64) & 0xFFF) << 12 | 0xF << 8 | hum;
    let mut tl = Vec::new();
    for rep in 0..12 {
        for k in (0..36).rev() {
            tl.push(500);
            tl.push(if (w >> k) & 1 != 0 { -2000 } else { -1000 });
        }
        tl.push(500);
        if rep < 11 {
            tl.push(-4000);
        }
    }
    frame(Wave::Ook(tl), proto::nexus::NAME, format!("{id:02X}"), 2e6 / 500.0)
}

fn tx29(r: &mut Rng) -> Frame {
    let id = (r.next_u64() % 64) as u8;
    let t = bcd_temp(r, -20.0, 40.0) + 400;
    let a = t as u32;
    let hum = 20 + (r.next_u64() % 75) as u8;
    let mut d = [0x90 | (id >> 2), (id << 6) | (a / 100 % 10) as u8, (((a / 10 % 10) as u8) << 4) | (a % 10) as u8, hum, 0];
    d[4] = crc8(&d[..4], 0x31, 0);
    let mut bits = alternating(16);
    bits.extend(bits_of(&[0x2D, 0xD4]));
    bits.extend(bits_of(&d));
    bits.extend(alternating(4));
    let baud = 17_241.0;
    frame(Wave::Fsk { bits, baud, dev: 30e3 }, proto::lacrosse::NAME, format!("{id:02X}"), fsk_bw(30e3, baud))
}

fn fineoffset(r: &mut Rng, wh1080: bool) -> Frame {
    let id = rand_byte(r);
    let mut d: Vec<u8> = Vec::new();
    let name = if wh1080 {
        let t = (bcd_temp(r, -20.0, 40.0) + 400) as u16;
        d.extend([0xA0 | (id >> 4), (id << 4) | (t >> 8) as u8, t as u8, 20 + (r.next_u64() % 75) as u8]);
        d.extend([(r.next_u64() % 30) as u8, (r.next_u64() % 40) as u8, (r.next_u64() % 16) as u8, rand_byte(r), (r.next_u64() % 16) as u8]);
        proto::fineoffset::NAME_WH1080
    } else {
        let t = bcd_temp(r, -20.0, 40.0);
        let raw = (t.unsigned_abs() as u16 & 0x7FF) | if t < 0 { 0x800 } else { 0 };
        d.extend([0x40 | (id >> 4), (id << 4) | (raw >> 8) as u8, raw as u8, 20 + (r.next_u64() % 75) as u8]);
        proto::fineoffset::NAME_WH2
    };
    let c = crc8(&d, 0x31, 0);
    d.push(c);
    let mut all = vec![0xFFu8];
    all.extend(d);
    let mut tl = Vec::new();
    for b in bits_of(&all) {
        tl.push(if b != 0 { 544 } else { 1524 });
        tl.push(-1036);
    }
    tl.pop();
    frame(Wave::Ook(tl), name, format!("{id:02X}"), 2e6 / 544.0)
}

fn wmbus_frame(r: &mut Rng, c1: bool) -> Frame {
    let letters = [b'A' + (r.next_u64() % 26) as u8, b'A' + (r.next_u64() % 26) as u8, b'A' + (r.next_u64() % 26) as u8];
    let m: u16 = letters.iter().fold(0u16, |a, &c| (a << 5) | (c - 0x40) as u16);
    let id: Vec<u8> = (0..4).map(|_| {
        let v = (r.next_u64() % 100) as u8;
        (v / 10) << 4 | (v % 10)
    }).collect();
    let version = 1 + (r.next_u64() % 20) as u8;
    let mut b1 = vec![25u8, 0x44, m as u8, (m >> 8) as u8];
    b1.extend(&id);
    b1.extend([version, 0x07]);
    let c = crc16(&b1, 0x3D65, 0) ^ 0xFFFF;
    b1.extend(c.to_be_bytes());
    // Encrypted (mode 5), clear with records, or DLMS declaring its ciphering.
    let kind = r.next_u64() % 3;
    let (st, st_words) = STATUS[(r.next_u64() % STATUS.len() as u64) as usize];
    let (ci, mut b2, label, readings, skipped) = match kind {
        0 => (0x7A, vec![0x7A, rand_byte(r), st, 0, 5], "encrypted (mode 5)", Vec::new(), 0),
        1 => {
            let mut b = vec![0x7A, rand_byte(r), st, 0, 0];
            let (recs, readings, skipped) = clear_records(r, 2, 11);
            b.extend(recs);
            (0x7A, b, "clear", readings, skipped)
        }
        _ => {
            // 7D: short header, 01 01 DB, no system title, the length of the rest, security 30.
            let b = vec![0x7D, rand_byte(r), rand_byte(r), 0, 0x80, 0x01, 0x01, 0xDB, 0x00, 16 - 10, 0x30];
            (0x7D, b, "encrypted (DLMS ciphering)", Vec::new(), 0)
        }
    };
    while b2.len() < 16 {
        b2.push(if kind == 1 { 0x2F } else { rand_byte(r) });
    }
    let c = crc16(&b2, 0x3D65, 0) ^ 0xFFFF;
    b2.extend(c.to_be_bytes());
    let mut fields = vec![("device", wmbus::device_words(0x07))];
    if ci == 0x7A {
        if let Some(w) = st_words {
            fields.push(("status", w.to_string()));
        }
    }
    fields.extend([
        ("manufacturer", String::from_utf8(letters.to_vec()).expect("ascii")),
        ("version", version.to_string()),
        ("function", wmbus::c_words(0x44).to_string()),
        ("C", "44".to_string()),
        ("CI", format!("{ci:02X}")),
        ("L", "25".to_string()),
        ("content", label.to_string()),
    ]);
    fields.extend(readings);
    if skipped > 0 {
        fields.push(("not interpreted", if skipped == 1 { "1 record".to_string() } else { format!("{skipped} records") }));
    }
    let mut frame_bytes = b1;
    frame_bytes.extend(b2);
    let idstr = format!("…{:02X}", id[0]);
    let mut bits;
    if c1 {
        bits = alternating(32);
        bits.extend(bits_of(&[0x54, 0x3D, 0x54, 0xCD]));
        bits.extend(bits_of(&frame_bytes));
    } else {
        // Preamble 1010...1, then the sync 0000111101 (together they end in 0x543D).
        bits = alternating(39);
        bits.extend([0, 0, 0, 0, 1, 1, 1, 1, 0, 1]);
        for &x in &frame_bytes {
            for nib in [x >> 4, x & 15] {
                let code = wmbus::CODES[nib as usize];
                bits.extend((0..6).rev().map(|k| (code >> k) & 1));
            }
        }
    }
    bits.extend(alternating(8));
    let dev = if c1 { 45e3 } else { 50e3 };
    let name = if c1 { wmbus::NAME_C1 } else { wmbus::NAME_T1 };
    let mut f = frame(Wave::Fsk { bits, baud: 100e3, dev }, name, idstr, fsk_bw(dev, 100e3));
    f.fields = fields;
    f
}

/// Status bytes of the transport header and their words (bits 5-7 are the
/// manufacturer's: never shown).
const STATUS: [(u8, Option<&str>); 6] = [
    (0x00, None),
    (0x04, Some("power low")),
    (0x01, Some("application busy")),
    (0x0B, Some("alarm, permanent error")),
    (0x12, Some("application error, temporary error")),
    (0xE0, None),
];

/// Up to `max` data records (EN 13757-3) with invented values, and the
/// readings the reader must show (written here independently of it), and
/// the records it must skip. At least one reading; a record that would
/// pass `budget` bytes is left out.
fn clear_records(r: &mut Rng, max: usize, budget: usize) -> (Vec<u8>, Vec<(&'static str, String)>, usize) {
    let (mut b, mut out, mut skipped) = (Vec::new(), Vec::new(), 0);
    let n = 1 + (r.next_u64() % max as u64) as usize;
    let thousandths = |v: u64| format!("{}.{:03}", v / 1000, v % 1000);
    for k in 0..n {
        let before = (b.len(), out.len(), skipped);
        // The first record is always a reading (at most 7 bytes).
        let pick = if k == 0 { r.next_u64() % 5 } else { r.next_u64() % 7 };
        match pick {
            0 => {
                // Volume, 32 bits, 10^-3 m³; storage 1 half of the time.
                let v = r.next_u64() % 100_000_000;
                let st = r.next_u64() & 1 == 1;
                b.extend([if st { 0x44 } else { 0x04 }, 0x13]);
                b.extend((v as u32).to_le_bytes());
                out.push(("volume", format!("{}{} m³", if st { "(storage 1) " } else { "" }, thousandths(v))));
            }
            1 => {
                // Date, type G.
                let (y, m, d) = (r.next_u64() % 128, 1 + r.next_u64() % 12, 1 + r.next_u64() % 28);
                b.extend([0x02, 0x6C, (d | (y & 7) << 5) as u8, (m | (y >> 3) << 4) as u8]);
                out.push(("date", format!("{:04}-{m:02}-{d:02}", 2000 + y)));
            }
            2 => {
                // External temperature, 16 bits signed, 10^-2 °C.
                let v = (r.next_u64() % 10_000) as i32 - 4000;
                b.extend([0x02, 0x65]);
                b.extend((v as i16).to_le_bytes());
                let s = if v < 0 { "-" } else { "" };
                out.push(("external temperature", format!("{s}{}.{:02} °C", v.abs() / 100, v.abs() % 100)));
            }
            3 => {
                // Maximum volume flow, 16 bits, 10^-3 m³/h.
                let v = r.next_u64() % 30_000;
                b.extend([0x12, 0x3B]);
                b.extend((v as u16).to_le_bytes());
                out.push(("volume flow", format!("(maximum) {} m³/h", thousandths(v))));
            }
            4 => {
                // Energy on tariff 1 (DIFE 0x10), 32 bits, Wh -> kWh.
                let v = r.next_u64() % 100_000_000;
                b.extend([0x84, 0x10, 0x03]);
                b.extend((v as u32).to_le_bytes());
                out.push(("energy", format!("(tariff 1) {} kWh", thousandths(v))));
            }
            5 => {
                // Fabrication number (an identifier: skipped), 8 BCD digits.
                b.extend([0x0C, 0x78]);
                b.extend((0..4).map(|_| {
                    let v = (r.next_u64() % 100) as u8;
                    (v / 10) << 4 | (v % 10)
                }));
                skipped += 1;
            }
            _ => {
                // Error flags with a VIFE (skipped).
                b.extend([0x01, 0xFD, 0x17, rand_byte(r)]);
                skipped += 1;
            }
        }
        if b.len() > budget {
            b.truncate(before.0);
            out.truncate(before.1);
            skipped = before.2;
        }
    }
    (b, out, skipped)
}

fn ev1527(r: &mut Rng) -> Frame {
    let te = 350;
    let id = 1 + (r.next_u64() % 0xF_FFFE) as u32;
    let code = id << 4 | (1 << (r.next_u64() % 4));
    let mut tl = Vec::new();
    for _ in 0..8 {
        tl.push(te);
        tl.push(-31 * te);
        for k in (0..24).rev() {
            if (code >> k) & 1 != 0 {
                tl.extend([3 * te, -te]);
            } else {
                tl.extend([te, -3 * te]);
            }
        }
    }
    tl.pop();
    frame(Wave::Ook(tl), proto::ev1527::NAME, proto::short_id(id as u64), 2e6 / te as f64)
}

/// Tyre sensors: chips of 52 us (19.2 kchip/s), FSK deviation as used here.
const TYRE_CHIP_BAUD: f64 = 1e6 / 52.0;
const TYRE_DEV: f64 = 35e3;

/// Manchester chips, "01" = 1 (the convention of the tyre descriptions).
fn man01(bits: &[u8]) -> Vec<u8> {
    bits.iter().flat_map(|&b| if b != 0 { [0u8, 1] } else { [1, 0] }).collect()
}

/// The chips of a tyre sensor frame (`data`: the whole frame, check value
/// included), in the polarity of the descriptions: preamble, sync, coded
/// data, a short tail.
pub fn tyre_chips(protocol: &str, data: &[u8]) -> Vec<u8> {
    use proto::tpms;
    let mut chips;
    if protocol == tpms::NAME_TOYOTA {
        chips = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1];
        let mut prev = 1u8;
        for b in bits_of(data) {
            let a = 1 - prev;
            let c = if b != 0 { a } else { 1 - a };
            chips.extend([a, c]);
            prev = c;
        }
        chips.extend([1 - prev, prev, prev]);
        return chips;
    }
    if protocol == tpms::NAME_BMW {
        chips = bits_of(&[0xAA, 0xAA, 0xAA, 0x59]);
        let inv: Vec<u8> = bits_of(data).iter().map(|&b| 1 - b).collect();
        chips.extend(man01(&inv));
    } else {
        chips = bits_of(&[0xAA, 0xAA, 0xAA, 0xA9]);
        chips.extend(man01(&bits_of(data)));
    }
    chips.extend([1, 0, 1]);
    chips
}

/// The chips on air in a random polarity (the descriptions do not fix
/// which tone is which).
fn tyre_wave(r: &mut Rng, chips: Vec<u8>, baud: f64, protocol: &'static str, id: u32, fields: Vec<(&'static str, String)>) -> Frame {
    let flip = (r.next_u64() & 1) as u8;
    let bits: Vec<u8> = chips.iter().map(|&c| c ^ flip).collect();
    let mut f = frame(Wave::Fsk { bits, baud, dev: TYRE_DEV }, protocol, proto::short_id(id as u64), fsk_bw(TYRE_DEV, baud));
    f.fields = fields;
    f
}

/// Expected fields: pressure (kPa) and temperature (°C), as the window shows them.
fn tyre_fields(kpa: f64, celsius: Option<i32>) -> Vec<(&'static str, String)> {
    let mut f = vec![("pressure", format!("{:.2} bar", kpa / 100.0))];
    if let Some(t) = celsius {
        f.push(("temperature", format!("{t} °C")));
    }
    f
}

/// PSA, Renault, Hyundai / Kia and Ford: preamble AA AA AA A9, Manchester.
fn tyre_aaa9(r: &mut Rng, name: &str) -> Frame {
    use proto::tpms;
    let id = (r.next_u64() as u32) | 1;
    let range = |r: &mut Rng, lo: u64, hi: u64| (lo + r.next_u64() % (hi - lo + 1)) as u8;
    let (d, protocol, id_shown, fields): (Vec<u8>, &'static str, u32, _) = match name {
        "tpms-renault" => {
            let p = 150 + (r.next_u64() % 400) as u16; // 1.1 .. 4.1 bar
            let id = id & 0xFF_FFFF;
            let t = range(r, 0, 120);
            let mut d = vec![0xC0 | (p >> 8) as u8, p as u8, t, id as u8, (id >> 8) as u8, (id >> 16) as u8, 0xFF, 0xFF];
            d.push(crc8(&d, 0x07, 0));
            (d, tpms::NAME_RENAULT, id, tyre_fields(p as f64 * 0.75, Some(t as i32 - 30)))
        }
        "tpms-ford" => {
            let p = 60 + (r.next_u64() % 400) as u16; // 15 .. 115 psi
            let state = [0x08u8, 0x04, 0x44][(r.next_u64() % 3) as usize];
            let ff = state | if p >= 256 { 0x20 } else { 0 } | (r.next_u64() & 3) as u8;
            let t = range(r, 16, 127);
            let mut d = id.to_be_bytes().to_vec();
            d.extend([p as u8, t, ff]);
            d.push(d.iter().fold(0u8, |a, &x| a.wrapping_add(x)));
            let mut f = tyre_fields(p as f64 * 0.25 * 6.894_757, Some(t as i32 - 56));
            f.push(("state", match state { 0x08 => "learn", 0x04 => "at rest", _ => "moving" }.into()));
            (d, tpms::NAME_FORD, id, f)
        }
        _ => {
            let mut d = vec![range(r, 0x20, 0x23)];
            d.extend(id.to_be_bytes());
            let (p, t) = (range(r, 1, 255), range(r, 10, 175));
            d.extend([range(r, 0, 3), p, t, rand_byte(r)]);
            if name == "tpms-psa" {
                d.push(d[1..].iter().fold(0, |a, &x| a ^ x));
                (d, tpms::NAME_PSA, id, tyre_fields(p as f64 * 1.364, Some(t as i32 - 50)))
            } else {
                d.push(crc8(&d, 0x07, 0xAA));
                (d, tpms::NAME_HYUNDAI, id, tyre_fields(p as f64 * 1.375, Some(t as i32 - 50)))
            }
        }
    };
    tyre_wave(r, tyre_chips(protocol, &d), TYRE_CHIP_BAUD, protocol, id_shown, fields)
}

/// Toyota: sync 0101 0101 0011 11, 72 bits differential Manchester.
fn tyre_toyota(r: &mut Rng) -> Frame {
    let id = r.next_u64() as u32;
    let p = 60 + (r.next_u64() % 160) as u8; // 8 .. 48 psi
    let t = 20 + (r.next_u64() % 120) as u8;
    let st = r.next_u64();
    let mut bits: Vec<u8> = bits_of(&id.to_be_bytes());
    bits.push((st & 1) as u8);
    bits.extend((0..8).rev().map(|k| (p >> k) & 1));
    bits.extend((0..8).rev().map(|k| (t >> k) & 1));
    bits.extend((0..7).rev().map(|k| ((st >> 1) >> k) as u8 & 1));
    bits.extend((0..8).rev().map(|k| (!p >> k) & 1));
    let mut bytes: Vec<u8> = bits.chunks(8).map(|c| c.iter().fold(0u8, |a, &x| (a << 1) | x)).collect();
    bytes.push(crc8(&bytes, 0x07, 0x80));
    let chips = tyre_chips(proto::tpms::NAME_TOYOTA, &bytes);
    let f = tyre_fields(((p as f64 * 0.25 - 7.0) * 6.894_757).max(0.0), Some(t as i32 - 40));
    tyre_wave(r, chips, TYRE_CHIP_BAUD, proto::tpms::NAME_TOYOTA, id, f)
}

/// BMW (11 bytes) or Audi pressure alert (8 bytes): 25 us chips, sync AA59,
/// Manchester of the inverted bytes.
fn tyre_bmw(r: &mut Rng) -> Frame {
    let id = r.next_u64() as u32;
    let mut d = vec![[0x03u8, 0x23, 0x80, 0x88][(r.next_u64() % 4) as usize]];
    d.extend(id.to_be_bytes());
    let (p, t) = (90 + (r.next_u64() % 60) as u8, 50 + (r.next_u64() % 80) as u8);
    d.extend([p, t]);
    if r.uniform() < 0.75 {
        d.extend([rand_byte(r), rand_byte(r), rand_byte(r)]);
    }
    d.push(crc8(&d, 0x2F, 0xAA));
    let chips = tyre_chips(proto::tpms::NAME_BMW, &d);
    tyre_wave(r, chips, 40_000.0, proto::tpms::NAME_BMW, id, tyre_fields(p as f64 * 2.45, Some(t as i32 - 52)))
}

/// A Wireless M-Bus frame from its first 10 bytes (L is set here) and the
/// bytes from the CI on: format A (blocks of 16 with their CRCs) or B (one
/// CRC over the first 128 bytes, a second over the rest).
pub fn wmbus_bytes(head: &[u8; 10], after: &[u8], format_b: bool) -> Vec<u8> {
    let mut h = *head;
    if format_b {
        let mut l = 9 + after.len() + 2;
        if l + 1 > 128 {
            l += 2;
        }
        h[0] = l as u8;
        let total = l + 1;
        let first = total.min(128) - 2 - 10;
        let mut d = h.to_vec();
        d.extend(&after[..first]);
        let c = wmbus::crc(&d);
        d.extend(c.to_be_bytes());
        if total > 128 {
            let rest = &after[first..];
            d.extend(rest);
            d.extend(wmbus::crc(rest).to_be_bytes());
        }
        d
    } else {
        h[0] = (9 + after.len()) as u8;
        let mut d = h.to_vec();
        d.extend(wmbus::crc(&h).to_be_bytes());
        for chunk in after.chunks(16) {
            d.extend(chunk);
            d.extend(wmbus::crc(chunk).to_be_bytes());
        }
        d
    }
}

/// Mode N (169 MHz): GFSK BT 0.5, +-2.4 kHz, on one of the six channels
/// with a frequency error drawn in +-2.5 kHz, either polarity; frames of
/// about 60 bytes of the kinds heard here (invented identifiers).
fn wmbus_n(r: &mut Rng, format_b: bool, baud: f64) -> Frame {
    use super::nmode::CHANNELS_HZ;
    let letters = [b'A' + (r.next_u64() % 26) as u8, b'A' + (r.next_u64() % 26) as u8, b'A' + (r.next_u64() % 26) as u8];
    let m: u16 = letters.iter().fold(0u16, |a, &c| (a << 5) | (c - 0x40) as u16);
    let id: Vec<u8> = (0..4)
        .map(|_| {
            let v = (r.next_u64() % 100) as u8;
            (v / 10) << 4 | (v % 10)
        })
        .collect();
    let version = rand_byte(r);
    // (C, device type, CI, configuration field high byte, content label)
    const KINDS: [(u8, u8, u8, u8, &str); 8] = [
        (0x44, 0x03, 0x7A, 0x05, "encrypted (mode 5)"),
        (0x44, 0x07, 0x7A, 0x00, "clear"),
        (0x46, 0x03, 0x72, 0x07, "encrypted (mode 7)"),
        (0x44, 0x07, 0x72, 0x00, "clear"),
        (0x44, 0x03, 0x7D, 0x80, "encrypted (DLMS ciphering)"),
        (0x43, 0x31, 0x60, 0xC0, "encrypted (DLMS ciphering)"),
        (0x44, 0x03, 0x7D, 0x00, "DLMS/COSEM (not decoded)"),
        (0x06, 0x5E, 0x8E, 0x00, "not decoded"),
    ];
    let (c, device, ci, cf_hi, label) = KINDS[(r.next_u64() % KINDS.len() as u64) as usize];
    let (st, st_words) = STATUS[(r.next_u64() % STATUS.len() as u64) as usize];
    let mut after = vec![ci];
    match wmbus::tpl(ci) {
        wmbus::Tpl::Short => after.extend([rand_byte(r), st, 0x00, cf_hi]),
        wmbus::Tpl::Long => {
            after.extend((0..8).map(|_| rand_byte(r)));
            after.extend([rand_byte(r), st, 0x00, cf_hi]);
        }
        wmbus::Tpl::None => {}
    }
    let len = 45 + (r.next_u64() % 20) as usize;
    let (mut readings, mut skipped) = (Vec::new(), 0);
    if wmbus::is_dlms(ci) {
        // 01 01 DB, a system title of 0 or 8 bytes, the length of the rest,
        // the security control byte: 30 (encrypted, authenticated) declares
        // the ciphering, 10 (authenticated only) does not.
        after.extend([0x01, 0x01, 0xDB]);
        let title = if r.next_u64() & 1 == 1 { 8 } else { 0 };
        after.push(title as u8);
        after.extend((0..title).map(|_| rand_byte(r)));
        after.push((len - after.len() - 1) as u8);
        after.push(if label.starts_with("encrypted") { 0x30 } else { 0x10 });
    } else if label == "clear" {
        let (recs, rd, sk) = clear_records(r, 5, len - after.len());
        after.extend(recs);
        (readings, skipped) = (rd, sk);
    }
    while after.len() < len {
        after.push(if label == "clear" { 0x2F } else { rand_byte(r) });
    }
    let head = [0, c, m as u8, (m >> 8) as u8, id[0], id[1], id[2], id[3], version, device];
    let bytes = wmbus_bytes(&head, &after, format_b);
    let pre = 32;
    let mut bits: Vec<u8> = (0..pre).map(|i| (i % 2) as u8).collect();
    bits.extend(bits_of(&[0xF6, if format_b { 0x72 } else { 0x8D }]));
    bits.extend(bits_of(&bytes));
    bits.extend((0..8).map(|i| (i % 2) as u8));
    if r.next_u64() & 1 == 1 {
        for b in &mut bits {
            *b ^= 1;
        }
    }
    let ch = (r.next_u64() % 6) as usize;
    let err = -2.5e3 + 5e3 * r.uniform();
    let mut fields = vec![("device", wmbus::device_words(device))];
    if ci == 0x7A || ci == 0x72 {
        if let Some(w) = st_words {
            fields.push(("status", w.to_string()));
        }
    }
    fields.extend([
        ("manufacturer", String::from_utf8(letters.to_vec()).expect("ascii")),
        ("version", version.to_string()),
        ("function", wmbus::c_words(c).to_string()),
        ("C", format!("{c:02X}")),
        ("CI", format!("{ci:02X}")),
        ("L", bytes[0].to_string()),
        ("content", label.to_string()),
    ]);
    fields.extend(readings);
    if skipped > 0 {
        fields.push(("not interpreted", if skipped == 1 { "1 record".to_string() } else { format!("{skipped} records") }));
    }
    fields.push(("speed", format!("{baud:.0} bit/s")));
    let mut f = frame(Wave::Gfsk { bits, baud, dev: 2.4e3, bt: 0.5 }, wmbus::NAME_N, format!("…{:02X}", id[0]), 12.5e3);
    f.fields = fields;
    f.at_hz = Some(CHANNELS_HZ[ch] + err);
    f.sync_s = pre as f64 / baud;
    f
}
