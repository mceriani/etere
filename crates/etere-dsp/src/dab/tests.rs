//! Tests of the DAB+ library (synthetic signals and hand-built bytes only).

use super::coding::*;
use super::fig::*;
use super::pad::*;
use super::superframe::*;
use super::*;
use crate::gsm::synth::Rng;

#[test]
fn block_table() {
    assert_eq!(BLOCKS.len(), 38);
    assert_eq!(block_named("12C").map(|b| b.hz), Some(227.360e6));
    assert_eq!(block_at(227.360e6 + 768e3).map(|b| b.name), Some("12C"));
    assert_eq!(block_at(227.360e6 - 768e3).map(|b| b.name), Some("12C"));
    // Between 13C and 13D (1.568 MHz apart) a gap of 32 kHz belongs to neither.
    assert_eq!(block_at(234.976e6).map(|b| b.name), Some("13C"));
    assert_eq!(block_at(235.008e6).map(|b| b.name), Some("13D"));
    assert_eq!(block_at(234.992e6), None);
    assert_eq!(block_at(174.928e6 - 769e3), None);
    assert_eq!(block_at(239.200e6 + 769e3), None);
    assert_eq!(block_at(100.0e6), None);
    // Whole block within +-0.45 x rate: at 2 MS/s only when centred (+-132 kHz).
    assert!(block_inside(227.360e6, 227.360e6, 2e6));
    assert!(block_inside(227.360e6, 227.360e6 + 132e3, 2e6));
    assert!(!block_inside(227.360e6, 227.360e6 + 133e3, 2e6));
    // 20 MS/s: up to 8.232 MHz away.
    assert!(block_inside(227.360e6, 219.128e6, 20e6));
    assert!(!block_inside(227.360e6, 219.120e6, 20e6));
}

#[test]
fn crc_and_prbs() {
    // The first 16 bits of the PRBS (table 12).
    assert_eq!(prbs(16), vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0]);
    let mut fib = vec![0u8; 32];
    fib[0] = 0xFF;
    let c = crc16(&fib[..30]);
    fib[30..].copy_from_slice(&c.to_be_bytes());
    assert!(crc16_ok(&fib));
    fib[5] ^= 1;
    assert!(!crc16_ok(&fib));
}

#[test]
fn puncturing_lengths() {
    // FIC: 768 bits -> 2304.
    let p = Profile::fic();
    assert_eq!((p.info_bits(), p.coded_bits()), (768, 2304));
    // EEP set A: 6n, 4n CUs at levels 3 and 4; set B 3B: 18n CUs.
    for (prof, cus) in [
        (Profile::eep_a(3, 6), 36),
        (Profile::eep_a(4, 6), 24),
        (Profile::eep_a(3, 9), 54),
        (Profile::eep_a(3, 8), 48),
        (Profile::eep_a(3, 4), 24),
        (Profile::eep_a(3, 1), 6),
        (Profile::eep_b(3, 2), 36),
        (Profile::eep_a(1, 6), 72),
        (Profile::eep_a(2, 1), 8),
        (Profile::eep_a(2, 6), 48),
        (Profile::eep_b(1, 2), 54),
    ] {
        let prof = prof.unwrap();
        assert_eq!(prof.coded_bits(), cus * 64, "{prof:?}");
    }
    // Round trip through the mother code, puncturing and the Viterbi decoder.
    let mut rng = Rng(3);
    let prof = Profile::eep_a(4, 6).unwrap();
    let bits: Vec<u8> = (0..prof.info_bits()).map(|_| (rng.next_u64() & 1) as u8).collect();
    let cw = puncture(&conv_encode(&bits), &prof);
    assert_eq!(cw.len(), prof.coded_bits());
    let mut soft: Vec<i8> = cw.iter().map(|&b| if b == 0 { 60 } else { -60 }).collect();
    // A few hard errors are corrected.
    for i in [10, 400, 900] {
        soft[i] = -soft[i];
    }
    let mut mother = Vec::new();
    depuncture(&soft, &prof, &mut mother);
    let mut out = Vec::new();
    Viterbi::new().decode(&mother, &mut out);
    assert_eq!(out, bits);
}

#[test]
fn time_interleaver_round_trip() {
    let n = 128;
    let mut il = Interleaver::new(n);
    let mut de = Deinterleaver::new(n);
    let mut rng = Rng(9);
    let frames: Vec<Vec<u8>> = (0..40).map(|_| (0..n).map(|_| (rng.next_u64() & 1) as u8).collect()).collect();
    let mut out = Vec::new();
    let mut got = Vec::new();
    for f in &frames {
        let c = il.push(f);
        let soft: Vec<i8> = c.iter().map(|&b| if b == 0 { 1 } else { -1 }).collect();
        if de.push(&soft, &mut out) {
            got.push(out.iter().map(|&s| (s < 0) as u8).collect::<Vec<u8>>());
        }
    }
    assert_eq!(got.len(), 25);
    for (k, g) in got.iter().enumerate() {
        assert_eq!(g, &frames[k], "frame {k}");
    }
}

#[test]
fn energy_dispersal_is_its_own_inverse() {
    let p = prbs(768);
    let data: Vec<u8> = (0..768).map(|i| (i % 3 == 0) as u8).collect();
    let s: Vec<u8> = data.iter().zip(&p).map(|(a, b)| a ^ b).collect();
    let back: Vec<u8> = s.iter().zip(&p).map(|(a, b)| a ^ b).collect();
    assert_eq!(back, data);
    assert_ne!(s, data);
}

/// A FIB holding `figs` (with CRC).
fn fib(figs: &[Vec<u8>]) -> Vec<u8> {
    let mut d: Vec<u8> = figs.concat();
    if d.len() < 30 {
        d.push(0xFF);
    }
    d.resize(30, 0);
    let c = crc16(&d);
    d.extend_from_slice(&c.to_be_bytes());
    d
}

fn fig(ty: u8, body: &[u8]) -> Vec<u8> {
    let mut v = vec![(ty << 5) | body.len() as u8];
    v.extend_from_slice(body);
    v
}

#[test]
fn figs_from_hand_built_bytes() {
    let mut e = Ensemble::default();
    // FIG 0/0: EId 0xE0FF, CIF count 3 * 250 + 17.
    assert!(e.fib(&fib(&[fig(0, &[0x00, 0xE0, 0xFF, 0x03, 17])]), 0.0));
    assert_eq!((e.eid, e.cif_count), (Some(0xE0FF), Some(767)));
    // FIG 0/1 short form (index 31) and long forms A (3A, 36 CU) and B (3B, 36 CU).
    let f01 = fig(0, &[0x01, (8 << 2), 240, 31, (1 << 2), 0, 0x80 | (2 << 2), 36, (7 << 2), 200, 0x80 | 0x10 | (2 << 2), 36]);
    assert!(e.fib(&fib(&[f01]), 0.0));
    let s8 = e.subchannel(8).unwrap();
    assert_eq!((s8.start, s8.size, s8.kbps, s8.prot.label()), (240, 84, Some(112), "UEP 3".to_string()));
    let s1 = e.subchannel(1).unwrap();
    assert_eq!((s1.start, s1.size, s1.kbps, s1.prot.label()), (0, 36, Some(48), "EEP 3A".to_string()));
    let s7 = e.subchannel(7).unwrap();
    assert_eq!((s7.start, s7.size, s7.kbps, s7.prot.label()), (200, 36, Some(64), "EEP 3B".to_string()));
    // FIG 0/2: a programme service (DAB+ on sub-channel 1), a data service
    // (packet, SCId 6) with a 32-bit SId.
    let w: u16 = 63 << 8 | 1 << 2 | 2;
    let f02 = fig(0, &[0x02, 0xE0, 0x01, 0x01, (w >> 8) as u8, w as u8]);
    let wp: u16 = 3 << 14 | 6 << 2 | 2;
    let f02d = fig(0, &[0x22, 0xE0, 0x00, 0x00, 0x06, 0x01, (wp >> 8) as u8, wp as u8]);
    // FIG 0/3: SCId 6 -> sub-channel 6.
    let f03 = fig(0, &[0x03, 0x00, 0x60, 60, 6 << 2, 1]);
    // FIG 0/17: programme type 10 for E001.
    let f017 = fig(0, &[17, 0xE0, 0x01, 0x00, 10]);
    assert!(e.fib(&fib(&[f02, f02d, f03, f017]), 0.5));
    // FIG 1/0, 1/1 and 1/5.
    let lab = |s: &str| {
        let mut v: Vec<u8> = s.bytes().collect();
        v.resize(16, 0);
        v
    };
    let f10 = fig(1, &[&[0x00, 0xE0, 0xFF][..], &lab("EXAMPLE DAB"), &[0xFF, 0]].concat());
    assert!(e.fib(&fib(&[f10]), 0.6));
    let f11 = fig(1, &[&[0x01, 0xE0, 0x01][..], &lab("Radio Alfa"), &[0xFF, 0]].concat());
    assert!(e.fib(&fib(&[f11]), 0.6));
    let f15 = fig(1, &[&[0x05, 0xE0, 0x00, 0x00, 0x06][..], &lab("EXAMPLE EPG"), &[0xFF, 0]].concat());
    assert!(e.fib(&fib(&[f15]), 0.6));
    assert_eq!(e.label.as_deref(), Some("EXAMPLE DAB"));
    let rows = e.rows();
    assert_eq!(rows.len(), 2);
    assert_eq!((rows[0].label.as_deref(), rows[0].kind, rows[0].pty, rows[0].sid_hex()), (Some("Radio Alfa"), Kind::DabPlus, Some(10), "E001".to_string()));
    assert_eq!((rows[1].label.as_deref(), rows[1].kind, rows[1].subch_id, rows[1].sid_hex()), (Some("EXAMPLE EPG"), Kind::Data, Some(6), "E0000006".to_string()));
    // A wrong CRC changes nothing.
    let mut bad = fib(&[fig(0, &[0x00, 0x12, 0x34, 0, 0])]);
    bad[3] ^= 0x40;
    assert!(!e.fib(&bad, 1.0));
    assert_eq!(e.eid, Some(0xE0FF));
    // Not refreshed: a reconfiguration removes them.
    e.expire(10.0);
    assert!(e.rows().is_empty() && e.subchannel(1).is_none());
    assert_eq!(pty_name(Some(10)), "Pop Music");
    assert_eq!(pty_name(Some(18)), "Children's");
    assert_eq!(pty_name(Some(0)), "—");
    assert_eq!(pty_name(Some(31)), "—");
    assert_eq!(pty_name(None), "—");
}

#[test]
fn fire_code_accepts_and_rejects() {
    let rs = Rs::new();
    let p = AudioParams { dac48: true, sbr: true, stereo: false, ps: true, mpeg_surround: 0 };
    let s = 6;
    let room = unit_room(p, s);
    let units: Vec<Vec<u8>> = (0..3).map(|k| vec![k as u8 + 1; if k == 2 { room - 2 * (room / 3) } else { room / 3 }]).collect();
    let sf = build(p, &units, s, &rs);
    assert!(fire_ok(&sf));
    for bit in [0usize, 17, 40, 87] {
        let mut b = sf.clone();
        b[bit / 8] ^= 0x80 >> (bit % 8);
        assert!(!fire_ok(&b), "bit {bit}");
    }
}

#[test]
fn reed_solomon_corrects_up_to_five() {
    let rs = Rs::new();
    let mut rng = Rng(5);
    let data: Vec<u8> = (0..110).map(|_| rng.next_u64() as u8).collect();
    let mut cw = data.clone();
    cw.extend_from_slice(&rs.parity(&data));
    assert_eq!(rs.correct(&mut cw.clone()), Some(0));
    for k in [1usize, 3, 5] {
        for trial in 0..20 {
            let mut c = cw.clone();
            let mut pos = Vec::new();
            while pos.len() < k {
                let j = (rng.next_u64() % 120) as usize;
                if !pos.contains(&j) {
                    pos.push(j);
                }
            }
            for &j in &pos {
                c[j] ^= 1 + (rng.next_u64() % 255) as u8;
            }
            assert_eq!(rs.correct(&mut c), Some(k), "{k} errors, trial {trial}");
            assert_eq!(c, cw);
        }
    }
    // Six errors: never "corrected" into the sent word.
    let mut refused = 0;
    for _ in 0..50 {
        let mut c = cw.clone();
        let mut pos = Vec::new();
        while pos.len() < 6 {
            let j = (rng.next_u64() % 120) as usize;
            if !pos.contains(&j) {
                pos.push(j);
            }
        }
        for &j in &pos {
            c[j] ^= 1 + (rng.next_u64() % 255) as u8;
        }
        match rs.correct(&mut c) {
            None => refused += 1,
            Some(_) => assert_ne!(c, cw),
        }
    }
    assert!(refused >= 45, "{refused} of 50 refused");
}

#[test]
fn access_unit_crc_and_superframe() {
    let rs = Rs::new();
    let p = AudioParams { dac48: true, sbr: true, stereo: true, ps: false, mpeg_surround: 0 };
    let s = 9;
    let room = unit_room(p, s);
    let sizes = [room / 3, room / 3, room - 2 * (room / 3)];
    let units: Vec<Vec<u8>> = sizes.iter().enumerate().map(|(k, &n)| (0..n).map(|i| (i * 7 + k) as u8).collect()).collect();
    let sf = build(p, &units, s, &rs);
    let mut d = SuperFrames::new(72);
    let mut got = None;
    // Two frames of rubbish first: alignment by the Fire code.
    for f in [vec![0x55u8; 24 * s], vec![0xAA; 24 * s]].iter().chain(sf.chunks(24 * s).map(|c| c.to_vec()).collect::<Vec<_>>().iter()) {
        if let Some(x) = d.push(f) {
            got = Some(x);
        }
    }
    match got {
        Some(SuperFrame::Good { params, units: u, corrected }) => {
            assert_eq!(params, p);
            assert_eq!(corrected, 0);
            assert_eq!(u.len(), 3);
            for (a, b) in u.iter().zip(&units) {
                assert!(a.ok);
                assert_eq!(&a.data, b);
            }
        }
        other => panic!("{other:?}"),
    }
    // One byte of a unit damaged beyond the RS (6 errors in its codeword).
    let mut bad = sf.clone();
    let start = p.first_au_start() + 20;
    let i = start % s;
    for j in (start / s)..(start / s) + 6 {
        bad[i + j * s] ^= 0x5A;
    }
    let mut d = SuperFrames::new(72);
    let mut res = None;
    for f in bad.chunks(24 * s) {
        if let Some(x) = d.push(f) {
            res = Some(x);
        }
    }
    if let Some(SuperFrame::Good { units: u, .. }) = res {
        assert!(!u[0].ok);
        assert!(u[1].ok && u[2].ok);
    } else {
        panic!("the header is intact: {res:?}");
    }
}

/// The label with the reader of the X-PAD before it.
struct Label {
    x: XPad,
    dl: DynamicLabel,
}

impl Label {
    fn new() -> Label {
        Label { x: XPad::default(), dl: DynamicLabel::new() }
    }

    fn pad(&mut self, pad: &[u8], ev: &mut Vec<DlEvent>) {
        self.x.read(pad, |app, d| self.dl.subfield(app, d, ev));
    }
}

impl std::ops::Deref for Label {
    type Target = DynamicLabel;
    fn deref(&self) -> &DynamicLabel {
        &self.dl
    }
}

impl std::ops::DerefMut for Label {
    fn deref_mut(&mut self) -> &mut DynamicLabel {
        &mut self.dl
    }
}

/// X-PAD helpers: a PAD field from logical X-PAD bytes and the F-PAD.
fn pad_field(xpad_logical: &[u8], ind: u8, ci: bool) -> Vec<u8> {
    let mut v: Vec<u8> = xpad_logical.iter().rev().copied().collect();
    v.push(ind << 4);
    v.push(if ci { 2 } else { 0 });
    v
}

fn segment(toggle: bool, first: bool, last: bool, num: u8, charset: u8, text: &[u8]) -> Vec<u8> {
    let mut g = vec![(toggle as u8) << 7 | (first as u8) << 6 | (last as u8) << 5 | (text.len() as u8 - 1), if first { charset << 4 } else { num << 4 }];
    g.extend_from_slice(text);
    let c = crc16(&g);
    g.extend_from_slice(&c.to_be_bytes());
    g
}

fn texts(ev: &[DlEvent]) -> Vec<String> {
    ev.iter()
        .filter_map(|e| match e {
            DlEvent::Text(t) => Some(t.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn dynamic_label_in_one_segment_and_variable_xpad() {
    let mut dl = Label::new();
    let mut ev = Vec::new();
    let g = segment(false, true, true, 0, 0, b"Hello");
    // CI: 16 bytes (index 4), application type 2; end marker.
    let mut x = vec![(4 << 5) | 2, 0];
    let mut sub = g.clone();
    sub.resize(16, 0);
    x.extend(sub);
    dl.pad(&pad_field(&x, 2, true), &mut ev);
    assert_eq!(texts(&ev), vec!["Hello"]);
    // Repeated: nothing new.
    ev.clear();
    dl.pad(&pad_field(&x, 2, true), &mut ev);
    assert!(ev.is_empty());
    // Wrong CRC: ignored.
    let mut dl2 = Label::new();
    let mut x2 = x.clone();
    x2[4] ^= 1;
    dl2.pad(&pad_field(&x2, 2, true), &mut ev);
    assert!(ev.is_empty() && dl2.bad == 1);
}

#[test]
fn dynamic_label_in_six_segments_with_short_xpad_interrupted_and_resumed() {
    let text = b"Now: the second example text, long enough to need more than three segments of sixteen bytes";
    let pieces: Vec<&[u8]> = text.chunks(16).collect();
    assert_eq!(pieces.len(), 6);
    let mut dl = Label::new();
    let mut ev = Vec::new();
    for (i, p) in pieces.iter().enumerate() {
        let g = segment(true, i == 0, i + 1 == pieces.len(), i as u8, 0, p);
        // Short X-PAD: CI (application 2) + 3 bytes, then 4-byte
        // continuations without CI; after the second piece another
        // application (type 12) interrupts and DL resumes with type 3.
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let mut first = true;
        let mut rest: &[u8] = &g;
        while !rest.is_empty() {
            let n = if first { 3 } else { 4 };
            let mut c = rest[..n.min(rest.len())].to_vec();
            c.resize(n, 0);
            rest = &rest[n.min(rest.len())..];
            if first {
                c.insert(0, 2);
                dl.pad(&pad_field(&c, 1, true), &mut ev);
                first = false;
            } else {
                dl.pad(&pad_field(&c, 1, false), &mut ev);
            }
            chunks.push(c);
            if i == 1 && chunks.len() == 2 {
                // Interruption by another application, then resumed.
                dl.pad(&pad_field(&[12, 9, 9, 9], 1, true), &mut ev);
                let mut r = rest[..3.min(rest.len())].to_vec();
                r.resize(3, 0);
                rest = &rest[3.min(rest.len())..];
                r.insert(0, 3);
                dl.pad(&pad_field(&r, 1, true), &mut ev);
            }
        }
    }
    assert_eq!(texts(&ev), vec![String::from_utf8(text.to_vec()).unwrap()]);
}

#[test]
fn dynamic_label_toggle_clear_and_utf8() {
    let mut dl = Label::new();
    let mut ev = Vec::new();
    dl.segment(&segment(false, true, true, 0, 0, b"First")[..7], &mut ev);
    // A segment of a new message (toggle changed) does not complete it.
    dl.segment(&segment(true, true, false, 0, 15, "Caff\u{e8} ".as_bytes())[..9], &mut ev);
    assert_eq!(dl.shown(), Some("First"));
    dl.segment(&segment(true, false, true, 1, 15, b"del mattino")[..13], &mut ev);
    assert_eq!(texts(&ev), vec!["First", "Caff\u{e8} del mattino"], "{:?}", dl.shown());
    // Clear display: the text goes.
    let mut clear = vec![0x10 | 1, 0];
    let c = crc16(&clear);
    clear.extend_from_slice(&c.to_be_bytes());
    dl.segment(&clear[..2], &mut ev);
    assert_eq!(dl.shown(), None);
    assert_eq!(ev.last(), Some(&DlEvent::Clear));
    // A DL Plus command that is not the tags one (identifier 0).
    let mut plus = vec![0x70 | 2, 0x03, 0x11, 2, 3, 4];
    let c = crc16(&plus);
    plus.extend_from_slice(&c.to_be_bytes());
    let mut x = vec![(2 << 5) | 2, 0];
    let mut sub = plus.clone();
    sub.resize(8, 0);
    x.extend(sub);
    let n = ev.len();
    dl.pad(&pad_field(&x, 2, true), &mut ev);
    assert_eq!(ev.len(), n);
    assert_eq!(dl.good, 1);
}

fn tags(ev: &[DlEvent]) -> Vec<(bool, Vec<(u8, String)>)> {
    ev.iter()
        .filter_map(|e| match e {
            DlEvent::Tags { running, tags, .. } => Some((*running, tags.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn tags_are_cut_from_the_text_they_are_linked_to() {
    let mut dl = DynamicLabel::new();
    let mut ev = Vec::new();
    let cmd = |link, tags: &[(u8, u8, u8)]| {
        let g = synth::tag_segment(link, false, true, tags);
        g[..g.len() - 2].to_vec()
    };
    let text = |toggle, s: &str| {
        let g = segment(toggle, true, true, 0, 15, s.as_bytes());
        g[..g.len() - 2].to_vec()
    };
    // A command before any text is for one that was lost.
    dl.segment(&cmd(false, &[(4, 0, 5), (1, 8, 3)]), &mut ev);
    dl.segment(&text(false, "Caff\u{e8} - One"), &mut ev);
    assert_eq!(tags(&ev), []);
    // Positions are characters.
    dl.segment(&cmd(false, &[(4, 0, 5), (1, 8, 3)]), &mut ev);
    assert_eq!(tags(&ev), [(true, vec![(4, "Caff\u{e8}".to_string()), (1, "One".to_string())])]);
    // Repeated: nothing new.
    ev.clear();
    dl.segment(&cmd(false, &[(4, 0, 5), (1, 8, 3)]), &mut ev);
    assert!(ev.is_empty());
    // A new text: the old command is not for it (its link bit differs), and
    // one tag of the new command is outside.
    dl.segment(&text(true, "Two - Band"), &mut ev);
    assert_eq!(tags(&ev), []);
    dl.segment(&cmd(true, &[(1, 0, 3), (4, 6, 9)]), &mut ev);
    assert_eq!(tags(&ev), [(true, vec![(1, "Two".to_string())])]);
    // Two texts lost in between, same toggle: half of the old one and half of
    // the new are never cut.
    ev.clear();
    let two = |s: &str, i: u8| {
        let g = segment(false, i == 0, i == 1, i, 0, s.as_bytes());
        g[..g.len() - 2].to_vec()
    };
    dl.segment(&two("Old Artist - Old", 0), &mut ev);
    dl.segment(&two(" Title", 1), &mut ev);
    dl.segment(&cmd(false, &[(1, 13, 9)]), &mut ev);
    assert_eq!(tags(&ev), [(true, vec![(1, "Old Title".to_string())])]);
    ev.clear();
    dl.segment(&two("New Artist - New", 0), &mut ev);
    dl.segment(&cmd(false, &[(1, 13, 9)]), &mut ev);
    assert_eq!(tags(&ev), []);
    dl.segment(&two(" Song!", 1), &mut ev);
    dl.segment(&cmd(false, &[(1, 13, 9)]), &mut ev);
    assert_eq!(tags(&ev), [], "the first half may be of a third text");
    dl.segment(&two("New Artist - New", 0), &mut ev);
    assert_eq!(tags(&ev), [(true, vec![(1, "New Song!".to_string())])]);
}

fn all(mot: &mut mot::Mot, groups: &[Vec<u8>]) -> Vec<mot::Received> {
    groups.iter().filter_map(|g| mot.data_group(g)).collect()
}

#[test]
fn a_picture_joined_halfway_and_with_losses() {
    let file = synth::slide_file(0);
    let g = mot::data_groups(7, "a.jpg", &file, 300);
    assert!(g.len() > 10, "{}", g.len());
    let mut m = mot::Mot::default();
    // From the middle, one lost, one damaged; the header comes late.
    assert!(all(&mut m, &g[8..]).is_empty());
    assert_eq!(m.progress(), None, "size not known yet");
    let mut bad = g[3].clone();
    bad[20] ^= 1;
    assert!(m.data_group(&bad).is_none() && m.stats.bad_groups == 1);
    assert!(all(&mut m, &g[4..8]).is_empty());
    assert!(all(&mut m, &g[..3]).is_empty());
    assert!((50..100).contains(&m.progress().unwrap()));
    let got = all(&mut m, &g[3..4]);
    assert_eq!(got, [mot::Received { name: "a.jpg".into(), kind: "jpg", data: std::sync::Arc::new(file) }]);
    // Its repetitions are not collected again; other data under the same
    // number are another picture.
    assert!(all(&mut m, &g).is_empty() && m.progress().is_none());
    let other = synth::slide_file(1);
    let got = all(&mut m, &mot::data_groups(7, "b.jpg", &other, 300));
    assert_eq!((got.len(), got[0].name.as_str(), &*got[0].data), (1, "b.jpg", &other));
}

#[test]
fn two_pictures_at_once_and_what_is_not_one() {
    let f = [0, 1].map(synth::slide_file);
    let a = mot::data_groups(1, "a", &f[0], 1000);
    let b = mot::data_groups(2, "b", &f[1], 1000);
    let mut m = mot::Mot::default();
    let mut got = Vec::new();
    for i in 0..a.len().max(b.len()) {
        got.extend(a.get(i).and_then(|g| m.data_group(g)));
        got.extend(b.get(i).and_then(|g| m.data_group(g)));
    }
    got.sort_by(|x, y| x.name.cmp(&y.name));
    assert_eq!(got.iter().map(|g| &*g.data).collect::<Vec<_>>(), [&f[0], &f[1]]);
    // Not a picture; a body of another size than the header says; directory
    // mode.
    assert!(all(&mut m, &mot::data_groups(3, "t", &[65; 900], 200)).is_empty());
    let mut short = mot::data_groups(4, "s", &f[0], 1000);
    let long = mot::data_groups(4, "s", &[f[0].clone(), vec![0]].concat(), 1000);
    short[0] = long[0].clone();
    assert!(all(&mut m, &short).is_empty());
    let mut d = a[0].clone();
    d[0] = 0x76;
    let n = d.len() - 2;
    let c = crc16(&d[..n]);
    d[n..].copy_from_slice(&c.to_be_bytes());
    assert!(m.data_group(&d).is_none() && m.stats.directory == 1);
}

/// A picture over short X-PAD: the length indicator in two sub-fields.
#[test]
fn picture_over_short_xpad() {
    let file = synth::slide_file(0);
    let (mut x, mut m, mut got) = (XPad::default(), mot::Mot::default(), Vec::new());
    for g in mot::data_groups(9, "x", &file, 2000) {
        let mut l = (g.len() as u16).to_be_bytes().to_vec();
        l.extend(crc16(&l).to_be_bytes());
        let mut feed = |p: &[u8], ci: bool| x.read(&pad_field(p, 1, ci), |app, d| got.extend(m.subfield(app, d)));
        feed(&[1, l[0], l[1], l[2]], true);
        feed(&[l[3], 0, 0, 0], false);
        feed(&[12, g[0], g[1], g[2]], true);
        for c in g[3..].chunks(4) {
            let mut c = c.to_vec();
            c.resize(4, 0);
            feed(&c, false);
        }
    }
    assert_eq!(got.len(), 1);
    assert_eq!(*got[0].data, file);
}

/// Any data groups and any X-PAD: no panic, bounded memory.
#[test]
fn any_input_for_pictures_and_tags() {
    let mut rng = Rng(5);
    let (mut m, mut dl, mut ev) = (mot::Mot::default(), Label::new(), Vec::new());
    for i in 0..60_000u32 {
        let n = (rng.next_u64() % 60) as usize;
        let mut g: Vec<u8> = (0..n + 9).map(|_| rng.next_u64() as u8).collect();
        if i % 2 == 0 {
            // Valid down to the segment.
            g[0] = 0x73 + (g[0] & 1);
            g[2] &= 0x80;
            (g[4], g[5], g[6]) = (0x12, 0, g[6] & 3);
            (g[7], g[8]) = (0, n as u8);
        }
        let c = crc16(&g);
        g.extend(c.to_be_bytes());
        m.data_group(&g);
        let pad = pad_field(&g, 1 + (i % 2) as u8, i % 3 != 0);
        dl.pad(&pad, &mut ev);
        dl.x.read(&pad, |app, d| drop(m.subfield(app, d)));
        assert!(m.memory_bytes() < 1 << 20);
    }
}

#[test]
fn pad_of_access_unit() {
    let p = AudioParams { dac48: true, sbr: true, stereo: false, ps: true, mpeg_surround: 0 };
    let pad = synth::pad_with_group(&segment(false, true, true, 0, 0, b"Hi"));
    let au = synth::silent_unit(p, &pad, 200);
    assert_eq!(au.len(), 200);
    assert_eq!(pad::pad_of_au(&au), Some(&pad[..]));
    let au2 = synth::silent_unit(p, &[], 100);
    assert_eq!(pad::pad_of_au(&au2), None);
}

#[test]
fn decoder_guard_restarts_and_gives_silence() {
    use super::aac::*;
    let p = AudioParams { dac48: true, sbr: true, stereo: false, ps: true, mpeg_surround: 0 };
    assert_eq!(audio_specific_config(p), vec![0x13, 0x0C, 0x56, 0xE5, 0x9D, 0x48, 0x80]);
    let ps = AudioParams { ps: false, stereo: true, ..p };
    assert_eq!(audio_specific_config(ps), vec![0x13, 0x14, 0x56, 0xE5, 0x98]);
    // The checks.
    assert!(check(p, 48_000, 2, &vec![0.0; 3840]).is_ok());
    assert_eq!(check(p, 48_000, 11, &vec![0.0; 3840]), Err(Reject::Shape));
    assert_eq!(check(p, 48_000, 2, &vec![0.0; 3000]), Err(Reject::Shape));
    let mut bad = vec![0.0f32; 3840];
    bad[7] = f32::NAN;
    assert_eq!(check(p, 48_000, 2, &bad), Err(Reject::Samples));
    bad[7] = 5.0;
    assert_eq!(check(p, 48_000, 2, &bad), Err(Reject::Samples));
    // A station: silent units decode; a rubbish unit restarts and gives silence.
    let mut st = Station::new(p);
    let mut out = Vec::new();
    let unit = synth::silent_unit(p, &[], 150);
    for _ in 0..3 {
        assert!(st.unit(&unit, true, &mut out));
    }
    assert!(!st.unit(&[0x5A; 150], true, &mut out));
    assert_eq!(st.restarts, 1);
    assert!(st.unit(&unit, true, &mut out));
    // A unit with a wrong CRC is never decoded (no restart).
    assert!(!st.unit(&unit, false, &mut out));
    assert_eq!(st.restarts, 1);
    st.flush(&mut out);
    assert_eq!(out.len(), 6 * 1920);
    assert!(out.iter().all(|v| v.is_finite() && v.abs() < 1e-3));
}

#[test]
fn silent_units_of_every_scene_configuration_decode() {
    use super::aac::Station;
    for sv in synth::scene() {
        let Some(p) = sv.params else { continue };
        let mut st = Station::new(p);
        let mut out = Vec::new();
        let room = unit_room(p, sv.kbps as usize / 8);
        let pad = synth::pad_with_group(&segment(false, true, true, 0, 0, b"x"));
        for _ in 0..4 {
            assert!(st.unit(&synth::silent_unit(p, &pad, room / p.num_aus()), true, &mut out), "{}", sv.label);
        }
        assert_eq!(st.restarts, 0, "{}", sv.label);
    }
}

/// The synthetic transmitter's samples of `seconds` at `rate`.
fn synth_iq(rate: f64, centre: f64, seconds: f64, offset_hz: f64) -> Vec<i8> {
    let o = synth::Opts { rate, seconds, centre_hz: centre, block_hz: 227.360e6, offset_hz, snr_db: Some(25.0), rs_errors: 0, noise_only: false, seed: 7 };
    let mut v = Vec::new();
    synth::generate(&o, &mut |s| {
        v.extend_from_slice(s);
        Ok(())
    })
    .unwrap();
    v
}

fn run_chain(iq: &[i8], rate: f64, centre: f64, station: Option<u8>, gap_at: Option<usize>) -> (DabDecoder, Vec<DabEvent>) {
    let mut dec = DabDecoder::new(rate, centre, block_named("12C").unwrap());
    dec.select(station, None);
    let mut ev = Vec::new();
    for (k, c) in iq.chunks(2 * 100_000).enumerate() {
        if Some(k) == gap_at {
            dec.resync();
            continue;
        }
        dec.process_iq(c, &mut ev);
    }
    (dec, ev)
}

#[test]
fn whole_chain_at_2_msps() {
    let iq = synth_iq(2e6, 227.360e6, 4.0, 1500.0);
    let (mut dec, ev) = run_chain(&iq, 2e6, 227.360e6, Some(2), None);
    let st = dec.stats();
    assert!(st.frames >= 35, "{st:?}");
    assert!(st.fib_valid as f64 >= 0.99 * st.fibs as f64, "{st:?}");
    assert!((st.freq_hz - 1500.0).abs() < 30.0, "{}", st.freq_hz);
    let e = dec.ensemble();
    assert_eq!(e.eid, Some(0xE0FF));
    assert_eq!(e.label.as_deref(), Some("EXAMPLE DAB"));
    let rows = dec.rows();
    assert_eq!(rows.len(), 8);
    assert!(st.audio.units_valid >= 40 && st.audio.units_valid == st.audio.units, "{:?}", st.audio);
    assert!(ev.iter().any(|e| matches!(e, DabEvent::Text { text, .. } if text == "Example Artist - Example Song")));
    // The picture as sent, title and artist; another station: they go.
    let pics: Vec<_> = ev.iter().filter_map(|e| if let DabEvent::Picture { picture, .. } = e { Some(picture) } else { None }).collect();
    assert_eq!(pics.len(), 1, "a file of {} octets", synth::slide_file(0).len());
    assert_eq!((pics[0].name.as_str(), pics[0].kind), ("slide1.jpg", "jpg"));
    assert!(*pics[0].data == synth::slide_file(0));
    assert_eq!((dec.on_air().title.as_str(), dec.on_air().artist.as_str()), ("Example Song", "Example Artist"));
    dec.select(Some(5), None);
    assert_eq!(dec.on_air(), crate::plus::OnAir::default());
    let mut a = Vec::new();
    dec.take_audio(&mut a);
    assert!(a.len() > 48_000);
}

#[test]
fn whole_chain_from_8_msps_off_centre_with_a_gap() {
    let iq = synth_iq(8e6, 225.0e6, 3.5, -800.0);
    let (dec, _) = run_chain(&iq, 8e6, 225.0e6, Some(5), Some(60));
    let st = dec.stats();
    assert!(st.frames >= 25, "{st:?}");
    assert_eq!(dec.rows().len(), 8);
    assert!(st.audio.units_valid >= 10, "{:?}", st.audio);
    assert_eq!(dec.text(), Some("Caff\u{e8} del mattino"));
}


/// Cost of the parts on 10 s of the synthetic scene (run by hand:
/// `cargo test --release dab::tests::cost -- --ignored --nocapture`).
#[test]
#[ignore]
fn cost() {
    for rate in [2e6, 8e6] {
        let iq = synth_iq(rate, 227.360e6, 10.0, 0.0);
        let t = std::time::Instant::now();
        let mut f = super::ofdm::Front::new(rate, 0.0);
        let mut out = Vec::new();
        for c in iq.chunks(2 * 131_072) {
            out.clear();
            f.process(c, &mut out);
        }
        let front = t.elapsed().as_secs_f64();
        for st in [None, Some(2u8)] {
            let t = std::time::Instant::now();
            let (dec, _) = run_chain(&iq, rate, 227.360e6, st, None);
            eprintln!("COST rate {rate}: front {:.1} %, whole with station {st:?} {:.1} % of a core; memory {} kB", front * 10.0, t.elapsed().as_secs_f64() * 10.0, dec.memory_bytes() / 1024);
        }
    }
}

#[test]
#[ignore]
fn cost_front_parts() {
    use num_complex::Complex32;
    let iq = synth_iq(2e6, 227.360e6, 10.0, 0.0);
    let z: Vec<Complex32> = iq.chunks(2).map(|p| Complex32::new(p[0] as f32 / 128.0, p[1] as f32 / 128.0)).collect();
    let t = std::time::Instant::now();
    let mut d = crate::ddc::Ddc::with_spec(2e6, 1.9e6, 0.0, 0.395, 60.0);
    let mut out = Vec::new();
    for c in iq.chunks(2 * 131_072) {
        out.clear();
        d.process(c, &mut out);
    }
    eprintln!("PARTS ddc {:.1} % taps {:?}", t.elapsed().as_secs_f64() * 10.0, d.info());
    let mut f2 = super::ofdm::Front::new(2e6, 0.0);
    let t = std::time::Instant::now();
    for c in iq.chunks(2 * 131_072) {
        out.clear();
        f2.process(c, &mut out);
    }
    eprintln!("PARTS front at 2 MS/s {:.1} %", t.elapsed().as_secs_f64() * 10.0);
    let mut r = crate::resample::Resampler::new(2e6, 2.048e6, 780e3);
    let t = std::time::Instant::now();
    for c in z.chunks(131_072) {
        out.clear();
        r.process_iq(c, &mut out);
    }
    eprintln!("PARTS resampler {:.1} % taps {}", t.elapsed().as_secs_f64() * 10.0, r.taps());
}

#[test]
#[ignore]
fn cost_ddc_8m() {
    let iq = synth_iq(8e6, 225.0e6, 5.0, 0.0);
    for atten in [60.0, 50.0, 45.0] {
        for target in [1.9e6, 2.4e6] {
            let t = std::time::Instant::now();
            let d0 = crate::ddc::Ddc::new(8e6, target, 2.36e6);
            let fs1 = d0.output_rate();
            let mut d = crate::ddc::Ddc::with_spec(8e6, target, 2.36e6, (790e3 / fs1).min(0.49), atten);
            let mut out = Vec::new();
            for c in iq.chunks(2 * 131_072) {
                out.clear();
                d.process(c, &mut out);
            }
            eprintln!("DDC8 atten {atten} target {target}: {:.1} % {:?}", t.elapsed().as_secs_f64() * 20.0, d.info());
        }
    }
}

/// Cost of the front end alone and of the whole chain at every rate, the
/// block 1.712 MHz under the centre above 2 MS/s (run by hand:
/// `cargo test --release dab::tests::cost_rates -- --ignored --nocapture`).
#[test]
#[ignore]
fn cost_rates() {
    for rate in [2e6, 8e6, 10e6, 12.5e6, 16e6, 20e6] {
        let centre = if rate > 2e6 { 227.360e6 + 1.712e6 } else { 227.360e6 };
        let iq = synth_iq(rate, centre, 6.0, 0.0);
        let mut front = f64::MAX;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let mut f = super::ofdm::Front::new(rate, 227.360e6 - centre);
            let mut out = Vec::new();
            for c in iq.chunks(65_536) {
                out.clear();
                f.process(c, &mut out);
            }
            front = front.min(t.elapsed().as_secs_f64() / 6.0 * 100.0);
        }
        let mut whole = f64::MAX;
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let (dec, _) = run_chain(&iq, rate, centre, Some(2), None);
            assert!(dec.stats().audio.units_valid > 100);
            whole = whole.min(t.elapsed().as_secs_f64() / 6.0 * 100.0);
        }
        eprintln!("RATES {rate}: front {front:.1} %, whole with a station {whole:.1} % of a core");
    }
}
