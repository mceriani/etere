//! Tests of the HFDL receiver on octets and bursts built here.

use super::burst::{BurstDecoder, AFTER, BEFORE};
use super::codec::*;
use super::synth::*;
use super::*;
use crate::sonde::synth::Rng;

fn format(rate: u32, slots: u8) -> Format {
    *FORMATS.iter().find(|f| f.rate == rate && f.slots == slots).unwrap()
}

/// A frame of about `n` octets of random data from an invented aircraft.
fn filler(n: usize, r: &mut Rng) -> Vec<u8> {
    let mut links = Vec::new();
    let mut left = n - 9;
    while left > 16 {
        let k = left.min(240) - 1;
        let mut l = vec![0x0D, 0xFF, 0xFF];
        l.extend((0..k - 5).map(|_| r.next_u64() as u8));
        links.push(fcs(&l));
        left -= k + 1;
    }
    down(15, 77, &links)
}

/// Bursts read out of `n` straight from the burst decoder, and the mean
/// number of passes.
fn trials(f: Format, snr: f64, len: usize, paths: &[Path], n: usize, seed: u64, passes_max: usize) -> (usize, f64, f64) {
    let mut r = Rng(seed);
    let mut d = BurstDecoder::default();
    d.passes = passes_max;
    let fs = front::CHANNEL_RATE;
    let (mut ok, mut passes, mut cost) = (0, 0, 0.0);
    for _ in 0..n {
        let o = filler(len, &mut r);
        let sy = symbols(&o, f);
        let hz = 40.0 * (r.uniform() - 0.5);
        let mut z: Vec<Complex32> = (0..BEFORE + 2 * (PREKEY + f.symbols()) + AFTER + 40).map(|_| noise(&mut r)).collect();
        let lead = (BEFORE as f64 + 0.5 * r.uniform()) / fs;
        add(&mut z, fs, &sy, lead, hz, amplitude(snr, fs), paths, &mut r);
        // The search, then the decoder.
        let mut s = sync::Sync::new(0);
        let mut found = Vec::new();
        s.process(&z, 0, &mut found);
        let Some(g) = found.iter().find(|g| (g.at as i64 - (BEFORE + 2 * PREKEY) as i64).abs() < 16 && g.format == f) else { continue };
        let from = g.at as usize - BEFORE;
        if from + BEFORE + 2 * f.symbols() + AFTER > z.len() {
            continue;
        }
        let t = std::time::Instant::now();
        let got = d.decode(&z[from..], f, g.offset, g.share);
        cost += t.elapsed().as_secs_f64();
        passes += got.passes;
        ok += (got.octets == o) as usize;
    }
    (ok, passes as f64 / n as f64, 1e3 * cost / n as f64)
}

/// Sensitivity table (by hand: `cargo test --release -p etere-dsp hfdl_table -- --ignored --nocapture`).
#[test]
#[ignore]
fn hfdl_table() {
    let n = 60;
    let two = [(0.0, 0.5f64.sqrt(), 1.0), (0.002, 0.5f64.sqrt(), 1.0)];
    let one = [(0.0, 1.0, 0.0)];
    let wide = [(0.0, 0.5f64.sqrt(), 1.0), (0.004, 0.5f64.sqrt(), 1.0)];
    let fast = [(0.0, 0.5f64.sqrt(), 2.0), (0.002, 0.5f64.sqrt(), 2.0)];
    for (rate, len, a, b) in [(300, 60, -6.0, -1.0), (600, 130, -3.0, 3.0), (1200, 256, 1.0, 7.0), (1800, 390, 6.0, 12.0)] {
        for (name, paths) in [("steady", &one[..]), ("fading 2 ms 1 Hz", &two[..]), ("fading 4 ms 1 Hz", &wide[..]), ("fading 2 ms 2 Hz", &fast[..])] {
            for snr in [a, a + 1.5, a + 3.0, b, b + 4.0] {
                if name == "steady" && snr > b {
                    continue;
                }
                let (ok, p, ms) = trials(format(rate, 1), snr, len, paths, n, 99, 10);
                let (one, _, _) = trials(format(rate, 1), snr, len, paths, n, 99, 1);
                println!("{rate} bit/s {name}: {snr:+.1} dB {ok}/{n} (one pass {one}), passes {p:.1}, {ms:.1} ms");
            }
        }
    }
}

fn hex(s: &str) -> Vec<u8> {
    let c: Vec<u8> = s.bytes().filter(|b| *b != b' ').collect();
    c.chunks(2).map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap()).collect()
}

#[test]
fn sequences() {
    let (a, m) = (seq_a(), seq_m1());
    assert_eq!((a.len(), m.len()), (127, 127));
    // The printed part of M1, and what the print still has after its gap.
    let text: String = m.iter().map(|b| (b + b'0') as char).collect();
    assert!(text.starts_with("0111011011110100010110010111110001000000110011011000111001110101110000100110000010101"), "{text}");
    assert!(text.ends_with("1111111"));
    // Both are maximal: 64 ones, and -1 at every shift.
    for s in [&a, &m] {
        assert_eq!(s.iter().filter(|&&b| b == 1).count(), 64);
        for d in 1..127 {
            let same = (0..127).filter(|&i| s[i] == s[(i + d) % 127]).count() as i32;
            assert_eq!(2 * same - 127, -1);
        }
    }
    let p = preamble(format(300, 1));
    assert_eq!(p.len(), PREAMBLE);
    assert_eq!(p[254], 1.0 - 2.0 * m[72] as f32);
    assert_eq!(p[381..396], p[254..269]);
    // 131B... : 0001 0011 0001 1011.
    let s: Vec<f32> = (0..8).map(scramble).collect();
    assert_eq!(s, [1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]);
    assert_eq!(scramble(120), scramble(0));
}

#[test]
fn sizes_of_the_standard() {
    // Table 2-2 (bits) and 2-6 (interleaver columns).
    for (rate, one, two, n1, n2) in [(300, 540, 1260, 54, 126), (600, 1080, 2520, 54, 126), (1200, 2160, 5040, 108, 252), (1800, 3240, 7560, 162, 378)] {
        for (slots, bits, cols) in [(1, one, n1), (2, two, n2)] {
            let f = format(rate, slots);
            assert_eq!((f.bits(), f.chips() / 40), (bits, cols), "{f:?}");
        }
    }
}

#[test]
fn interleaver_as_the_text_says() {
    // N = 108, 1.8 s: the second chip out is from row 1, column 91, the
    // third from row 2, column 74; the 41st from row 0.
    let f = format(1200, 1);
    let map = interleave_map(f);
    // Chip j is written in row 9 j mod 40 of column j / 40.
    let place = |row: usize, col: usize| map[(0..40).find(|j| j * 9 % 40 == row).unwrap() + 40 * col];
    assert_eq!((place(0, 0), place(1, 91), place(2, 74)), (0, 1, 2));
    // 39 steps of -17 from 0, then + 1 - 17.
    let col = (-17i32 * 39).rem_euclid(108);
    assert_eq!(place(39, col as usize), 39);
    assert_eq!(place(0, (col + 1 - 17).rem_euclid(108) as usize), 40);
    for f in FORMATS {
        let mut m = interleave_map(f);
        m.sort_unstable();
        assert!(m.iter().enumerate().all(|(i, &v)| i as u32 == v), "{f:?}: every chip once");
    }
}

#[test]
fn constellations() {
    // The right-most chip of the table is the first out of the interleaver.
    let deg = |k, c| (point(k, c).arg().to_degrees().round() as i32).rem_euclid(360);
    assert_eq!((deg(1, 0), deg(1, 1)), (0, 180));
    assert_eq!([0b00, 0b01, 0b11, 0b10].map(|c| deg(2, c)), [0, 90, 180, 270]);
    assert_eq!([0b000, 0b001, 0b011, 0b010, 0b110, 0b111, 0b101, 0b100].map(|c| deg(3, c)), [0, 45, 90, 135, 180, 225, 270, 315]);
}

#[test]
fn code_corrects_errors() {
    // One bit through the encoder: the two generators, 133 and 171 octal.
    let c = encode(&[1, 0, 0, 0, 0, 0, 0]);
    let g = |o: usize| c.iter().skip(o).step_by(2).fold(0u32, |a, &b| a << 1 | b as u32);
    assert_eq!((g(0), g(1)), (0o133, 0o171));
    let mut r = Rng(5);
    let mut bits: Vec<u8> = (0..500).map(|_| (r.next_u64() & 1) as u8).collect();
    bits.extend([0; 40]);
    let mut l: Vec<f32> = encode(&bits).iter().map(|&b| 1.0 - 2.0 * b as f32).collect();
    for i in (3..l.len()).step_by(17) {
        l[i] = -l[i];
    }
    for i in (9..l.len()).step_by(11) {
        l[i] = 0.0;
    }
    let mut fec = Fec::default();
    assert_eq!(fec.viterbi(&l), bits);
    let mut app = Vec::new();
    assert_eq!(fec.soft(&l, usize::MAX, &mut app), bits);
    // The soft output has the right sign everywhere, also where the input
    // was wrong or missing.
    assert!(encode(&bits).iter().zip(&app).all(|(&b, &a)| (a < 0.0) == (b == 1)));
    // Bits known to be zero help: only noise after the 500th.
    for v in &mut l[1000..] {
        *v = r.gauss().0 as f32;
    }
    assert_eq!(fec.soft(&l, 500, &mut app)[..500], bits[..500]);
}

#[test]
fn frame_check() {
    // The check value of CRC-16/X-25.
    assert_eq!(!crc(b"123456789"), 0x906E);
    let f = fcs(b"123456789");
    assert_eq!(f[9..], [0x6E, 0x90]);
    assert!(fcs_ok(&f) && !fcs_ok(&f[..10]) && !fcs_ok(&[0, 0]));
}

fn links(o: &[u8]) -> Vec<pdu::Link> {
    match Pdu::parse(o) {
        Some(Pdu::Frame(f)) => f.groups.into_iter().flat_map(|g| g.links).collect(),
        x => panic!("{x:?}"),
    }
}

/// The network unit of a frame with one unnumbered unit carrying `b`.
fn net(b: &[u8]) -> pdu::Net {
    match links(&down(15, 34, &[fcs(&[&[0x0D], b].concat())])).pop() {
        Some(pdu::Link::Data { net: Some(n), .. }) => n,
        x => panic!("{x:?}"),
    }
}

#[test]
fn squitter() {
    let mut o = vec![0u8; 64];
    o[0] = 0b0100_0010; // channel going down, reliable link service
    o[1] = 0x80 | 15;
    o[2] = 0x90;
    o[3] = 0x03 | 5 << 4; // frame 912, offset 5
    o[40..45].fill(0xFE);
    o[45] = 34;
    o[52] = 7;
    // Version 51, frequencies 0b110; station 17 (not on UTC) 0b10; station
    // 7 on UTC, its 4th.
    for (i, v) in [0x33, 0x60, 0x00, 0x00, 0x11, 0x02, 0x00, 0x70, 0x88, 0x00, 0x00].iter().enumerate() {
        o[53 + i] = *v;
    }
    let o = fcs(&o);
    assert_eq!(pdu::check(&[&o[..], &[0; 5]].concat()), pdu::Check { header: true, complete: true, len: 66, score: 1000 });
    let Some(Pdu::Squitter(s)) = Pdu::parse(&o) else { panic!() };
    assert_eq!((s.station, s.utc_sync, s.change, s.rls, s.iso8208), (15, true, 1, true, false));
    assert_eq!((s.frame, s.offset, s.free_slots, s.priority, s.table), (912, 5, 5, 7, 51));
    assert_eq!((s.freqs, s.others), (0b110, [(17, false, 0b10), (7, true, 0b1000)]));
    assert_eq!(stations::frequencies(15, s.freqs), [17967, 13354]);
    let mut bad = o.clone();
    bad[30] ^= 1;
    assert_eq!(Pdu::parse(&bad), None);
}

#[test]
fn log_on_and_off() {
    // 4B0A11 with every octet turned round: D2 50 88.
    assert_eq!(address(0x4B0A11), [0xD2, 0x50, 0x88]);
    let unit = |t: u8, rest: &[u8]| links(&down(15, 255, &[fcs(&[&[t, 0xD2, 0x50, 0x88], rest].concat())])).remove(0);
    let a = 0x4B0A11;
    assert_eq!(unit(0x8F, &[]), pdu::Link::LogOn { address: a, dls: false, resume: false, net: None });
    assert_eq!(unit(0xBF, &[]), pdu::Link::LogOn { address: a, dls: true, resume: false, net: None });
    assert_eq!(unit(0x9F, &[34, 8, 0, 0]), pdu::Link::Confirm { address: a, aircraft: 34, window: 8, resume: false });
    assert_eq!(unit(0x5F, &[34, 8, 0, 0]), pdu::Link::Confirm { address: a, aircraft: 34, window: 8, resume: true });
    assert_eq!(unit(0x2F, &[1]), pdu::Link::Denied { address: a, reason: 1 });
    assert_eq!(unit(0x3F, &[4]), pdu::Link::LogOff { address: a, reason: 4 });
    // Cut short: shown as it is.
    assert_eq!(unit(0x9F, &[]), pdu::Link::Other(vec![0x9F, 0xD2, 0x50, 0x88]));
    assert_eq!(pdu::denied_reason(1), "aircraft number not available");
}

/// Frequency data of ABC123 at 45.70 N 9.11 W, 08:10:10.
fn report() -> Vec<u8> {
    let mut n = vec![0xFF, 0xD5];
    n.extend(b"ABC123");
    n.extend(fix(45.70, -9.11, 8 * 3600 + 610));
    n.extend(hex("0F 06 00 F0 03 00"));
    n.extend(hex("08 00 00 F0 0F 00"));
    n.extend([0; 24]);
    n
}

#[test]
fn frequency_data() {
    let pdu::Net::Frequencies(f) = net(&report()) else { panic!() };
    assert_eq!(f.flight, "ABC123");
    assert!((f.fix.lat - 45.70).abs() < 2e-4 && (f.fix.lon + 9.11).abs() < 2e-4 && f.fix.utc_s == 29410 && f.fix.valid());
    assert_eq!(f.stations, [(15, 0b110, 0b111111), (8, 0, 0xFF)]);
    // All of a log-on resume.
    let l = links(&down(15, 255, &[fcs(&[&[0x4F, 0xD2, 0x50, 0x88], &report()[..]].concat())]));
    assert!(matches!(&l[0], pdu::Link::LogOn { address: 0x4B0A11, resume: true, net: Some(pdu::Net::Frequencies(_)), .. }));
}

/// Performance data of XYZ45K at 33.25 S 151.50 E.
fn performance() -> Vec<u8> {
    let mut n = vec![0xFF, 0xD1];
    n.extend(b"XYZ45K");
    n.extend(fix(-33.25, 151.5, 86_398));
    n.extend(hex("01 03 0F 02  02 00 01 00  58 02 0A 00  00 00 04 0A  00 00 01 00  35 01 02  00 00 01 04  00 00 01 03  F7"));
    n
}

#[test]
fn performance_data() {
    let pdu::Net::Performance(p) = net(&performance()) else { panic!() };
    assert_eq!((p.flight.as_str(), p.version, p.leg, p.station, p.freq_id), ("XYZ45K", 1, 3, 15, 2));
    assert!((p.fix.lat + 33.25).abs() < 2e-4 && (p.fix.lon - 151.5).abs() < 2e-4 && p.fix.utc_s == 86_398);
    assert_eq!((p.searches, p.disabled_s), ([2, 1], [600, 10]));
    assert_eq!((p.received, p.errors, p.squitters, p.squitters_lost), ([0, 0, 4, 10], [0, 0, 1, 0], 0x135, 2));
    assert_eq!((p.sent, p.delivered, p.change), ([0, 0, 1, 4], [0, 0, 1, 3], 7));
}

#[test]
fn system_table() {
    // Part 2 of 5, version 51: one station, two frequencies (17967 kHz in
    // slot 5, 8885 kHz in slot 12).
    let mut n = hex("FF D0 41 30 03 8F");
    n.extend(&fix(26.27, 50.64, 0)[..5]);
    n.extend(hex("10  70 96 17 05  50 88 08 0C"));
    let pdu::Net::SystemTable { part, parts, version, stations: s } = net(&n) else { panic!() };
    assert_eq!((part, parts, version, s.len()), (2, 5, 51, 1));
    assert_eq!((s[0].station, s[0].utc_sync, &s[0].freqs), (15, true, &vec![(17_967_000, 5), (8_885_000, 12)]));
    assert!((s[0].lat - 26.27).abs() < 2e-4 && (s[0].lon - 50.64).abs() < 2e-4);
    // Digits that are not decimal: not a table.
    let k = n.len() - 8;
    n[k] = 0x7F;
    assert!(matches!(net(&n), pdu::Net::Other(_)));
    assert_eq!(net(&hex("FF D2 05 00")), pdu::Net::TableRequest(5));
}

#[test]
fn other_network_units() {
    assert_eq!(net(&hex("31 07 AA")), pdu::Net::Packet("data", hex("31 07 AA")));
    assert!(matches!(net(&hex("85 07")), pdu::Net::Packet("connection request", _)));
    assert_eq!(net(&hex("FF DE 01 02")), pdu::Net::Echo(vec![1, 2]));
    assert_eq!(net(&hex("FF FF 01 02 03")), pdu::Net::Enveloped(vec![1, 2, 3]));
    assert_eq!(net(&hex("FF D7 01")), pdu::Net::Other(hex("FF D7 01")));
}

/// An ACARS block of the invented EI-TST in enveloped data.
fn acars(text: &str) -> Vec<u8> {
    let b: Vec<u8> = format!("2.EI-TST\x15H12\x02M01AAB0123{text}\x03").bytes().map(crate::acars::with_parity).collect();
    [&[0xFF, 0xFF, 1], &b[..], &crate::acars::bcs(&b).to_le_bytes(), &[0x7F]].concat()
}

#[test]
fn acars_in_enveloped_data() {
    let pdu::Net::Acars(m) = net(&acars("- TEST REPORT")) else { panic!() };
    assert_eq!((m.registration.as_str(), m.label.as_str(), m.flight.as_deref(), m.text.as_str()), (".EI-TST", "H1", Some("AB0123"), "- TEST REPORT"));
    // A wrong block check, or a text nobody can read: data.
    let mut b = acars("- TEST REPORT");
    b[30] ^= 3;
    assert!(matches!(net(&b), pdu::Net::Enveloped(_)));
    assert!(matches!(net(&acars("\x01\x02\x05\x06\x07\x08\x0E\x0F")), pdu::Net::Enveloped(_)));
}

#[test]
fn one_damaged_unit_leaves_the_others() {
    let l = |t: &[u8]| fcs(&[&[0x0D, 0xFF, 0xFF], t].concat());
    let mut o = up(17, &[(40, vec![l(b"one")]), (41, vec![l(b"two"), l(b"three")])]);
    assert!(pdu::check(&o).complete);
    let n = o.len();
    o[n - 13] ^= 0x40; // inside "two"
    let c = pdu::check(&o);
    assert_eq!((c.header, c.complete, c.len, c.score), (true, false, n, 3));
    let Some(Pdu::Frame(f)) = Pdu::parse(&o) else { panic!() };
    assert_eq!((f.down, f.station, f.groups.len()), (false, 17, 2));
    assert_eq!((f.groups[1].aircraft, f.groups[1].links.len(), f.groups[1].damaged), (41, 1, 1));
}

/// A burst with this content, for the tracker.
fn heard(o: &[u8]) -> Burst {
    Burst { channel_hz: 17_967e3, time_s: 0.0, rate: 300, slots: 1, offset_hz: -2.0, snr_db: 15.0, octets: o.to_vec(), pdu: Pdu::parse(o).unwrap() }
}

#[test]
fn numbers_become_flights() {
    use track::Tracker;
    let mut t = Tracker::default();
    let mut say = |o: Vec<u8>, at: f64| {
        let r = t.take(&heard(&o), at).pop().unwrap();
        (r.from, r.to, r.message, r.details.join(" / "))
    };
    let perf = |id: u8| down(15, id, &[fcs(&[&[0x0D], &performance()[..]].concat())]);
    let echo = |id: u8| down(15, id, &[fcs(&hex("0D FF DE 01"))]);
    // Nothing known yet.
    assert_eq!(say(echo(34), 0.0).0, "aircraft 34");
    // The confirmation gives the address, an earlier request its flight.
    let log_on = down(15, 255, &[fcs(&[&[0x4F, 0xD2, 0x50, 0x88], &report()[..]].concat())]);
    let r = say(log_on, 10.0);
    assert_eq!((r.0.as_str(), r.1.as_str(), r.2.as_str()), ("ABC123", "Al Muharraq", "Log-on (resume)"));
    assert!(r.3.contains("aircraft address 4B0A11") && r.3.contains("sent at 08:10:10 UTC") && r.3.contains("Hears: Al Muharraq 17 967, 13 354 kHz (table 51)") && r.3.contains("Does not hear: Johannesburg"), "{}", r.3);
    assert!(r.3.ends_with("300 bit/s · single slot · S/N 15 dB · tuning error \u{2212}2 Hz corrected · check ok"), "{}", r.3);
    let confirm = |id: u8| up(15, &[(id, vec![fcs(&[0x5F, 0xD2, 0x50, 0x88, id, 8, 0, 0])])]);
    assert_eq!(say(confirm(34), 12.0).1, "ABC123");
    assert_eq!(say(echo(34), 20.0).0, "ABC123");
    // Another number for the same aircraft: the old one is free.
    say(confirm(35), 30.0);
    assert_eq!((say(echo(34), 31.0).0.as_str(), say(echo(35), 32.0).0.as_str()), ("aircraft 34", "ABC123"));
    // Performance data name a number too; an hour later it is forgotten.
    assert_eq!(say(perf(50), 40.0).0, "XYZ45K");
    assert_eq!(say(echo(50), 3000.0).0, "XYZ45K");
    assert_eq!(say(echo(50), 6500.0).0, "XYZ45K");
    assert_eq!(say(echo(50), 10_200.0).0, "aircraft 50");
    // A log-off frees the number after its own row.
    say(perf(60), 10_300.0);
    let off = say(down(15, 60, &[fcs(&[0x3F, 0x11, 0x22, 0x33, 6])]), 10_301.0);
    assert_eq!((off.0.as_str(), off.2.as_str()), ("XYZ45K", "Log-off: other reason"));
    assert_eq!(say(echo(60), 10_302.0).0, "aircraft 60");
}

#[test]
fn segments_make_one_message() {
    use track::Tracker;
    let text = "POSN4532N00915E, A TEXT IN THREE PARTS, LONGER THAN THE ROW OF THE TABLE CAN SHOW";
    let whole = acars(text);
    let part = |rn: u8, place: u8, more: bool| {
        let d = &whole[place as usize * 30..if more { (place as usize + 1) * 30 } else { whole.len() }];
        down(17, 40, &[fcs(&[&[5 << 3 | rn << 1, place << 5 | (more as u8) << 4 | 7], d].concat())])
    };
    let mut t = Tracker::default();
    let mut say = |o: Vec<u8>, at: f64| t.take(&heard(&o), at);
    // Out of order, one of them twice.
    assert!(say(part(1, 0, true), 0.0).is_empty() && say(part(1, 2, false), 2.0).is_empty() && say(part(1, 2, false), 3.0).is_empty());
    let r = say(part(1, 1, true), 5.0);
    assert_eq!(r.len(), 1);
    assert!(r[0].message.starts_with("ACARS H1: \u{201c}POSN4532N00915E") && r[0].message.ends_with("\u{2026}\u{201d}"), "{}", r[0].message);
    assert!(r[0].details.iter().any(|d| d == text) && r[0].details[0].contains("received in 3 parts"), "{:?}", r[0].details);
    // Sent again: no second row. Another reference number: another message.
    assert!((0..3).all(|k| say(part(1, k, k < 2), 10.0 + k as f64).is_empty()));
    assert!(say(part(2, 0, true), 20.0).is_empty() && say(part(2, 1, true), 21.0).is_empty());
    // The last part comes too late.
    assert!(say(part(2, 2, false), 220.0).is_empty());
}

#[test]
fn rows_of_the_panel() {
    use track::{khz_text, Row, Rows, KEEP};
    let mut r = Rows::default();
    let st = |station, unix| Row { squitter: true, station, unix, count: 1, message: "Station on the air".into(), ..Default::default() };
    r.add(st(15, 1.0));
    let id = r.stations[0].id;
    r.add(st(17, 2.0));
    for _ in 0..3 {
        r.add(st(15, 3.0));
    }
    assert_eq!((r.stations.len(), r.stations[0].count, r.stations[0].id), (2, 4, id));
    for i in 0..KEEP + 10 {
        r.add(Row { unix: 10.0 + i as f64, ..Default::default() });
    }
    let s = r.shown();
    assert_eq!((r.messages.len(), s.len()), (KEEP, KEEP + 2));
    assert!(s[0].unix > s[1].unix && s[KEEP].station == 15 && s[KEEP + 1].station == 17);
    assert_eq!(s[KEEP].text(), "Station on the air · heard 4 times");
    assert_eq!((khz_text(17967.0).as_str(), khz_text(8885.5).as_str()), ("17 967", "8 885.5"));
}

#[test]
fn station_table() {
    use stations::*;
    assert_eq!(STATIONS.len(), 16);
    for s in &STATIONS {
        assert!(s.khz.windows(2).all(|w| w[0] < w[1]) && s.khz.len() <= 20, "{}", s.name);
        assert!(s.lat.abs() < 90.0 && s.lon.abs() < 180.0);
    }
    assert_eq!((name(17).as_str(), full_name(15).as_str(), name(12).as_str()), ("Canarias", "Al Muharraq, Bahrain", "station 12"));
    // Bit 1 is the highest; bits past the list mean nothing.
    assert_eq!(frequencies(7, 0b1000_0001), [11384, 2998]);
    assert_eq!(frequencies(7, 1 << 12), [0u16; 0]);
}

/// Every format through the whole receiver: three channels of a slice, two
/// of them 3 kHz apart and on the air together.
#[test]
fn round_trip_through_the_slice() {
    let fs = 50_000.0;
    let centre = 17_920e3;
    let ch = [17_916e3, 17_919e3, 17_934e3];
    let mut r = Rng(77);
    let mut sent = Vec::new();
    let mut z: Vec<Complex32> = (0..(12.5 * fs) as usize).map(|_| noise(&mut r)).collect();
    let mut free = [0.2f64; 3];
    for (i, f) in FORMATS.into_iter().enumerate() {
        let k = (0..3).min_by(|&a, &b| free[a].total_cmp(&free[b])).unwrap();
        let o = filler((f.bits() / 8 - 1).min(300), &mut r);
        let hz = [-70.0, 70.0, 3.0, -20.0, 40.0, -140.0, 0.0, 12.5][i];
        add(&mut z, fs, &symbols(&o, f), free[k], ch[k] + SUBCARRIER_HZ + hz - centre, amplitude(20.0, fs), &[(0.0, 1.0, 0.0)], &mut r);
        sent.push((ch[k], free[k], f, hz, o));
        free[k] += if f.slots == 1 { 2.462 } else { 4.923 };
    }
    let mut rx = HfdlReceiver::new(fs, centre, &ch);
    let mut out = Vec::new();
    for (i, x) in z.chunks(777).enumerate() {
        rx.process(x, &mut out);
        if i == 100 {
            // A channel more does not disturb the others.
            rx.set_channels(&[17_912e3, ch[0], ch[1], ch[2]]);
        }
    }
    rx.flush(&mut out);
    assert_eq!(out.len(), sent.len(), "{:?}", rx.stats);
    for (hz, t, f, off, o) in sent {
        let b = out.iter().find(|b| b.octets == o).unwrap_or_else(|| panic!("{f:?} lost"));
        assert_eq!((b.channel_hz, b.rate, b.slots), (hz, f.rate, f.slots));
        assert!((b.time_s - t).abs() < 0.02 && (b.offset_hz - off).abs() < 1.0 && (b.snr_db - 20.0).abs() < 1.5, "{f:?}: {} {} {}", b.time_s - t, b.offset_hz, b.snr_db);
    }
    assert!(rx.memory_bytes() < 8 << 20);
}

/// The standard's fading channel (two paths 2 ms apart, 1 Hz) at its
/// levels, one slot; and at 1200 bit/s two paths 4 ms apart.
#[test]
fn fading_channel() {
    let two = |d: f64| [(0.0, 0.5f64.sqrt(), 1.0), (d, 0.5f64.sqrt(), 1.0)];
    for (rate, len, snr, delay) in [(300, 60, 5.0, 0.002), (600, 125, 8.0, 0.002), (1200, 256, 11.5, 0.002), (1800, 390, 16.0, 0.002), (1200, 256, 13.0, 0.004)] {
        let (ok, _, _) = trials(format(rate, 1), snr, len, &two(delay), 12, 3, 10);
        assert!(ok >= 11, "{rate} bit/s {snr} dB {delay} s: {ok} of 12");
    }
}

/// Nothing out of noise, of a plain carrier, of a keyed one.
#[test]
fn nothing_from_noise() {
    let mut r = Rng(9);
    let fs = 50_000.0;
    let mut rx = HfdlReceiver::new(fs, 17_920e3, &[17_916e3, 17_919e3, 17_928e3]);
    let mut out = Vec::new();
    for s in 0..40 {
        let x: Vec<Complex32> = (0..fs as usize)
            .map(|i| {
                let t = s as f64 + i as f64 / fs;
                let key = if ((t * 12.0) as u64).is_multiple_of(3) { 0.0 } else { 0.5 };
                let w = |f: f64, a: f64| Complex32::from_polar(a as f32, ((f * t) % 1.0 * std::f64::consts::TAU) as f32);
                noise(&mut r) + w(-1_060.0 + 1_500.0, 0.5) + w(8_000.0 + 1_440.0, key)
            })
            .collect();
        rx.process(&x, &mut out);
    }
    assert!(out.is_empty() && rx.stats.found < 4, "{:?}", rx.stats);
}
