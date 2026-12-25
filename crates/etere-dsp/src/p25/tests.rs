use super::coding::*;
use super::decoder::*;
use super::*;
use crate::nx::synth::Rng;
use num_complex::Complex32;

const FS: f64 = 72_000.0;

fn soft(v: u32, n: usize) -> Vec<f32> {
    (0..n).rev().map(|i| if v >> i & 1 == 1 { 1.0 } else { -1.0 }).collect()
}

/// `n` different positions below `of`.
fn places(rng: &mut Rng, n: usize, of: usize) -> Vec<usize> {
    let mut p = Vec::new();
    while p.len() < n {
        let k = (rng.next_u64() >> 20) as usize % of;
        if !p.contains(&k) {
            p.push(k);
        }
    }
    p
}

#[test]
fn identifier_corrects_eleven_errors() {
    let mut rng = Rng(25);
    for k in 0..40 {
        let (nac, duid) = ((rng.next_u64() >> 30) as u16 & 0xFFF, [0, 3, 5, 7, 10, 12, 15][k % 7]);
        let w = nid_encode(nac, duid);
        let e = places(&mut rng, 11, 64).iter().fold(0u64, |e, p| e | 1 << p);
        for near in [None, Some(nac), Some(nac ^ 1)] {
            assert_eq!(nid_decode(w ^ e, near), Some((nac, duid, 11)));
        }
        // One more is never read as this one.
        let more = (0..64).find(|p| e >> p & 1 == 0).unwrap();
        assert_ne!(nid_decode(w ^ e ^ 1 << more, None).map(|r| (r.0, r.1)), Some((nac, duid)));
    }
}

#[test]
fn reed_solomon_words_correct_half_their_checks() {
    let mut rng = Rng(6);
    for (n, check) in [(36, 16), (24, 12), (24, 8)] {
        for errors in 0..=check / 2 + 1 {
            for _ in 0..20 {
                let data: Vec<u8> = (0..n - check).map(|_| rng.next_u64() as u8 & 63).collect();
                let w = rs_encode(&data, check);
                let mut r = w.clone();
                for p in places(&mut rng, errors, n) {
                    r[p] ^= 1 + (rng.next_u64() >> 9) as u8 % 63;
                }
                if errors <= check / 2 {
                    assert_eq!(rs_decode(&mut r, check), Some(errors), "({n},{check}) with {errors}");
                    assert_eq!(r, w);
                } else {
                    // Beyond: refused, or (rarely) another word.
                    assert!(rs_decode(&mut r, check).is_none() || r != w);
                }
            }
        }
    }
}

#[test]
fn inner_codes_have_their_distance() {
    for a in 0..64u8 {
        for b in 0..a {
            assert!((hamming_encode(a) ^ hamming_encode(b)).count_ones() >= 3);
            assert!((golay18_encode(a) ^ golay18_encode(b)).count_ones() >= 8);
        }
        for i in 0..10 {
            assert_eq!(hamming_decode(&soft(hamming_encode(a) as u32 ^ 1 << i, 10)), (a, 1));
        }
        assert_eq!(golay18_decode(&soft(golay18_encode(a) ^ 0b1001_0000_0000_0100, 18)), (a, 3));
    }
}

#[test]
fn checksums_against_published_values() {
    // The example header of the thesis in `specifiche/p25/base`.
    let h = [0x35, 0xC4, 0, 0, 0, 0x36, 0x83, 0x0E, 0, 0, 0x70, 0x1E];
    assert!(crate::dmr::fec::check_ccitt(&h, 0));
    let p = Packet::parse(&h);
    assert_eq!((p.outbound, p.format, p.sap, p.unit, p.blocks, p.pad), (true, 0x15, 4, 0x36, 3, 14));
    // The catalogue's check value of this CRC-32 (POSIX cksum's).
    assert_eq!(crc32(b"123456789"), 0x765E_7680);
}

#[test]
fn trellis_corrects_scattered_errors() {
    let mut rng = Rng(12);
    for _ in 0..50 {
        let b: [u8; 12] = std::array::from_fn(|_| (rng.next_u64() >> 11) as u8);
        let mut x = trellis_encode(&b).map(|l| l as f32);
        assert_eq!(trellis_decode(&x), Some((b, 0)));
        // Six symbols, far apart, received on the level beside theirs.
        for p in [3, 18, 31, 49, 70, 90] {
            x[p] -= 2.0 * x[p].signum();
        }
        assert_eq!(trellis_decode(&x), Some((b, 6)));
    }
}

fn frames(n: usize, rng: &mut Rng) -> Vec<VoiceFrame> {
    (0..n).map(|_| std::array::from_fn(|_| (rng.next_u64() >> 17) as u8 & 3)).collect()
}

const NAC: u16 = 0x293;
const AES: u8 = 0x84;

/// A call's units: the header (if any), then the voice units with `lc` and
/// the encryption word of `alg` in turn, starting with the first kind.
fn call(header: Option<u8>, alg: u8, lc: &[u8; 9], v: &[VoiceFrame]) -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = header.map(|a| synth::header(NAC, 0, a, if a == ALG_CLEAR { 0 } else { 0x0A0B }, 1234)).into_iter().collect();
    for (k, f) in v.chunks(9).enumerate() {
        let es = synth::encryption(alg, if alg == ALG_CLEAR { 0 } else { 0x0A0B });
        u.push(if k % 2 == 0 { synth::voice_unit(NAC, lc, f) } else { synth::voice_unit(NAC, &es, f) });
    }
    u
}

struct Air {
    x: Vec<Complex32>,
    rng: Rng,
}

impl Air {
    fn new() -> Air {
        let mut a = Air { x: Vec::new(), rng: Rng(77) };
        a.gap(0.1);
        a
    }

    fn gap(&mut self, s: f64) {
        self.x.resize(self.x.len() + (s * FS) as usize, Complex32::new(0.0, 0.0));
    }

    fn send(&mut self, units: &[Vec<u8>], offset: f64, invert: bool) {
        self.x.extend(synth::modulate(&units.concat(), FS, offset, invert));
    }

    /// The events with noise `sigma` per component added.
    fn hear(mut self, sigma: f32) -> Vec<P25Event> {
        self.gap(0.3);
        let mut d = P25Decoder::new(FS);
        let mut ev = Vec::new();
        for c in self.x.chunks_mut(700) {
            for z in c.iter_mut() {
                let (a, b) = self.rng.gauss();
                *z += Complex32::new(a as f32, b as f32) * sigma;
            }
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        ev
    }
}

fn played(ev: &[P25Event]) -> Vec<VoiceFrame> {
    ev.iter().filter_map(|e| if let P25Event::Voice { frame, .. } = e { *frame } else { None }).collect()
}

fn ends(ev: &[P25Event]) -> Vec<(Talk, EndReason, u32, u32)> {
    ev.iter().filter_map(|e| if let P25Event::End { talk, reason, frames, played, .. } = e { Some((*talk, *reason, *frames, *played)) } else { None }).collect()
}

#[test]
fn clear_call_read_whole_off_frequency() {
    let mut rng = Rng(1);
    let v = frames(36, &mut rng);
    for offset in [0.0, 1000.0, -1000.0] {
        let mut a = Air::new();
        let mut u = call(Some(ALG_CLEAR), ALG_CLEAR, &synth::group_call(0x80, 1234, 7654321), &v);
        u.push(synth::end(NAC, None));
        a.send(&u, offset, false);
        let ev = a.hear(0.05);
        assert_eq!(played(&ev), v, "{offset} Hz");
        let e = ends(&ev);
        assert_eq!(e.len(), 1);
        let (talk, reason, n, p) = e[0];
        assert_eq!((reason, n, p), (EndReason::Terminator, 36, 36));
        assert_eq!(talk, Talk { nac: NAC, group: Some(1234), target: None, source: Some(7654321), emergency: true, cipher: Cipher::Clear });
        assert_eq!(talk.who(), "from 7654321 to group 1234");
        assert!(matches!(ev[0], P25Event::Found { nac: NAC, .. }));
        assert!(matches!(ev[1], P25Event::Start { header: true, .. }));
    }
}

#[test]
fn joined_midway_holds_the_voice_until_it_is_declared_clear() {
    let mut rng = Rng(2);
    let v = frames(27, &mut rng);
    let mut a = Air::new();
    let mut u = call(None, ALG_CLEAR, &synth::unit_call(0, 2222222, 1111111), &v);
    u.push(synth::end(NAC, Some(&[0x0F, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF])));
    a.send(&u, 0.0, false);
    let ev = a.hear(0.05);
    assert_eq!(played(&ev), v);
    let declared = ev.iter().position(|e| matches!(e, P25Event::Talk { talk: Talk { cipher: Cipher::Clear, .. }, .. })).unwrap();
    let first = ev.iter().position(|e| matches!(e, P25Event::Voice { .. })).unwrap();
    assert!(declared < first);
    assert_eq!(ends(&ev)[0].0.who(), "from 1111111 to 2222222");
    // Alone, the first unit says nothing of it: not played.
    let mut a = Air::new();
    a.send(&u[..1], 0.0, false);
    let ev = a.hear(0.05);
    assert_eq!(played(&ev).len(), 0);
    assert_eq!(ends(&ev)[0].0.cipher, Cipher::Undeclared);
}

#[test]
fn encrypted_voice_never_leaves_the_decoder() {
    let mut rng = Rng(3);
    let v = frames(36, &mut rng);
    let lc = synth::group_call(0, 4321, 3333333);
    let protected = synth::group_call(OPT_PROTECTED, 4321, 3333333);
    // By header, by encryption word (midway), by the protected option alone
    // (even where the algorithm says clear).
    for (header, alg, lc) in [(Some(AES), AES, &lc), (None, AES, &lc), (Some(ALG_CLEAR), ALG_CLEAR, &protected), (None, ALG_CLEAR, &protected), (Some(ALG_CLEAR), AES, &protected)] {
        let mut a = Air::new();
        let mut u = call(header, alg, lc, &v);
        u.push(synth::end(NAC, None));
        a.send(&u, 0.0, false);
        let ev = a.hear(0.05);
        assert!(!ev.iter().any(|e| matches!(e, P25Event::Voice { .. })), "{header:?} {alg:02X}");
        let e = ends(&ev);
        assert!(e[0].0.cipher.encrypted());
        assert_eq!((e[0].2, e[0].3), (36, 0));
        if alg == AES {
            assert_eq!(e[0].0.cipher.text(), "encrypted (AES) · key 0A0B");
        }
    }
}

#[test]
fn a_declaration_does_not_pass_to_the_next_transmission() {
    let mut rng = Rng(4);
    let v = frames(36, &mut rng);
    let lc = synth::group_call(0, 1234, 7654321);
    // Clear, cut without an end unit; at once an encrypted one, its header
    // and first unit not received: nothing of it is played.
    let mut a = Air::new();
    a.send(&call(Some(ALG_CLEAR), ALG_CLEAR, &lc, &v[..18]), 0.0, false);
    a.gap(0.07);
    a.send(&call(None, AES, &synth::group_call(0, 4321, 3333333), &v[18..]), 0.0, false);
    let ev = a.hear(0.02);
    assert_eq!(played(&ev), v[..18]);
    let e = ends(&ev);
    assert_eq!(e.len(), 2);
    assert_eq!((e[0].0.cipher, e[0].1), (Cipher::Clear, EndReason::SyncLost));
    assert!(e[1].0.cipher.encrypted());
}

#[test]
fn a_unit_lost_in_a_call_is_filled_and_the_call_goes_on() {
    let mut rng = Rng(5);
    let v = frames(45, &mut rng);
    let mut u = call(Some(ALG_CLEAR), ALG_CLEAR, &synth::group_call(0, 1234, 7654321), &v);
    let n = u[3].len();
    // The third voice unit replaced by an outer level.
    u[3] = vec![1; n];
    u.push(synth::end(NAC, None));
    let mut a = Air::new();
    a.send(&u, 0.0, false);
    let ev = a.hear(0.05);
    let got: Vec<Option<VoiceFrame>> = ev.iter().filter_map(|e| if let P25Event::Voice { frame, .. } = e { Some(*frame) } else { None }).collect();
    let want: Vec<Option<VoiceFrame>> = v.iter().enumerate().map(|(k, f)| (!(18..27).contains(&k)).then_some(*f)).collect();
    assert_eq!(got, want);
    assert_eq!(ends(&ev).len(), 1);
}

#[test]
fn nothing_from_noise_or_the_other_polarity() {
    let mut a = Air::new();
    a.gap(20.0);
    assert_eq!(a.hear(0.3), vec![]);
    let mut rng = Rng(6);
    let mut a = Air::new();
    a.send(&call(Some(ALG_CLEAR), ALG_CLEAR, &synth::group_call(0, 1234, 7654321), &frames(36, &mut rng)), 0.0, true);
    assert_eq!(a.hear(0.05), vec![]);
}

#[test]
fn one_identifier_alone_proves_nothing() {
    // A bare end unit, then silence.
    let mut a = Air::new();
    a.send(&[synth::end(NAC, None)], 0.0, false);
    assert_eq!(a.hear(0.05), vec![]);
    // Two in their places: a P25 carrier, without a transmission.
    let mut a = Air::new();
    a.send(&[synth::end(NAC, None), synth::end(NAC, None)], 0.0, false);
    let ev = a.hear(0.05);
    assert!(matches!(ev[..], [P25Event::Found { nac: NAC, .. }, P25Event::Lost { .. }]), "{ev:?}");
}

/// Table 1: 430 MHz, 12.5 kHz steps, +5 MHz.
const TABLE: u64 = 1 << 60 | 5 << 56 | (1 << 13 | 400) << 42 | 100 << 32 | 86_000_000;
const SITE: u64 = 1 << 56 | 3 << 52 | 0x321 << 40 | 3 << 32 | 7 << 24 | (1 << 12 | 284) << 8 | 0x70;
const NETWORK: u64 = 1 << 56 | 0xABCDE << 36 | 0x321 << 24 | (1 << 12 | 284) << 8 | 0x70;

#[test]
fn control_messages_of_any_number_of_blocks() {
    let m: Vec<[u8; 12]> = [(0x34, TABLE), (0x3A, SITE), (0x3B, NETWORK), (0x1F, 5)].iter().map(|&(op, a)| synth::message(op, 0, a)).collect();
    let mut bad = m[0];
    bad[11] ^= 1;
    let mut sent = Vec::new();
    let mut a = Air::new();
    for n in [3, 1, 2, 1] {
        sent.push(synth::control(0x123, &m[..n]));
    }
    // A first block that fails, in units of two and of three.
    sent.push(synth::control(0x123, &[bad, m[1]]));
    sent.push(synth::control(0x123, &[bad, m[1], m[2]]));
    sent.push(synth::control(0x123, &m[1..3]));
    sent.push(synth::packet(0x123, 4, 7654321, b"INVENTED DATA, 26 OCTETS.."));
    a.send(&sent, 0.0, false);
    let ev = a.hear(0.05);
    let got: Vec<u8> = ev.iter().filter_map(|e| if let P25Event::Message { block, .. } = e { Some(block[0] & 63) } else { None }).collect();
    assert_eq!(got, [0x34, 0x3A, 0x3B, 0x34, 0x34, 0x3A, 0x34, 0x3A, 0x3A, 0x3B, 0x3A, 0x3B]);
    let packets: Vec<_> = ev.iter().filter_map(|e| if let P25Event::Packet { head, crc_ok, .. } = e { Some((Packet::parse(head), *crc_ok)) } else { None }).collect();
    assert_eq!(packets.len(), 1);
    assert!(packets[0].1);
    assert_eq!((packets[0].0.unit, packets[0].0.text()), (7654321, "data packet, 26 octets".to_string()));
}

#[test]
fn control_channel_texts() {
    let mut c = Control::default();
    let mut say = |op: u8, mfid: u8, a: u64| c.apply(&synth::message(op, mfid, a)).iter().map(Note::line).collect::<Vec<_>>();
    let ch = |n: u64| 1 << 12 | n;
    // No frequency before its table.
    assert_eq!(say(0x3A, 0, SITE), ["P25 control channel · system 321 · site 3-7 · channel 1-284"]);
    assert_eq!(say(0x34, 0, TABLE), ["P25 · channel table 1 · from 430.0000 MHz in steps of 12.5 kHz · transmit +5 MHz", "P25 control channel · system 321 · site 3-7 · 433.5500 MHz"]);
    assert_eq!(say(0x3B, 0, NETWORK), ["P25 control channel · network ABCDE · system 321 · site 3-7 · 433.5500 MHz"]);
    assert_eq!(say(0x3B, 0, NETWORK), Vec::<String>::new());
    assert_eq!(say(0x3C, 0, SITE + (1 << 24) + (16 << 8)), ["P25 · neighbour site 3-8 · 433.7500 MHz"]);
    assert_eq!(say(0x00, 0, 0x84 << 56 | ch(320) << 40 | 1234 << 24 | 7654321), ["P25 · from 7654321 to group 1234 · voice call on 434.0000 MHz · emergency"]);
    assert_eq!(say(0x00, 0, 0x44 << 56 | ch(320) << 40 | 1234 << 24 | 7654321), ["P25 · from 7654321 to group 1234 · voice call on 434.0000 MHz · encrypted"]);
    assert_eq!(say(0x02, 0, ch(320) << 48 | 1234 << 32 | ch(321) << 16 | 5678), ["P25 · to group 1234 · voice call in progress on 434.0000 MHz", "P25 · to group 5678 · voice call in progress on 434.0125 MHz"]);
    assert_eq!(say(0x04, 0, ch(323) << 48 | 2222222 << 24 | 1111111), ["P25 · from 1111111 to 2222222 · voice call on 434.0375 MHz"]);
    assert_eq!(say(0x28, 0, 1234 << 24 | 7654321), ["P25 · to 7654321 · affiliation to group 1234 accepted"]);
    assert_eq!(say(0x2C, 0, 2 << 60 | 0x321 << 48 | 7654321 << 24 | 7654321), ["P25 · to 7654321 · registration denied"]);
    assert_eq!(say(0x39, 0, 3 << 56 | 7 << 48 | ch(290) << 32 | ch(290) << 8), ["P25 · site 3-7 · secondary control channel 433.6250 MHz"]);
    // Two-slot channels: named, without a frequency.
    assert_eq!(say(0x33, 0, 2 << 60 | 3 << 56 | 50 << 32 | 86_000_000), ["P25 · channel table 2 · from 430.0000 MHz in steps of 6.25 kHz · two-slot channels (phase 2), voice not read"]);
    assert_eq!(say(0x04, 0, (2 << 12 | 9) << 48 | 2222222 << 24 | 1111111), ["P25 · from 1111111 to 2222222 · voice call on two-slot channel 2-9, not read"]);
    // Bandwidth and offset of the other table.
    assert_eq!(say(0x3D, 0, 3 << 60 | 100 << 51 | 20 << 42 | 50 << 32 | 88_001_250), ["P25 · channel table 3 · from 440.00625 MHz in steps of 6.25 kHz · transmit -5 MHz"]);
    // Counted only; a protected message says nothing else.
    assert_eq!(say(0x1F, 0, 7), ["P25 · message type 0x1F, not interpreted"]);
    assert_eq!(say(0x0B, 0x90, 7), ["P25 · manufacturer's message 0x0B (MFID 0x90)"]);
    assert_eq!(say(0x40, 0, u64::MAX), ["P25 · protected message"]);
    assert_eq!(c.apply(&synth::message(0x5F, 0, 8)), [Note::Counted { what: "protected message".into(), n: 2 }]);
    assert_eq!(c.frequency(ch(284) as u16), Some(433_550_000));
}

/// The scan's snapshot (0.25 s) names a voice call and a control channel,
/// with noise, off frequency; not the other polarity.
#[test]
fn the_scan_names_it() {
    use crate::fsk4::{Fsk4Detector, System};
    let fs = 100_000.0;
    let mut rng = Rng(8);
    let voice = call(Some(ALG_CLEAR), ALG_CLEAR, &synth::group_call(0, 1234, 7654321), &frames(72, &mut rng)).concat();
    let control: Vec<u8> = (0..20).flat_map(|_| synth::control(0x123, &[synth::message(0x3A, 0, SITE), synth::message(0x3B, 0, NETWORK)])).collect();
    let mut det = Fsk4Detector::new(fs);
    for (name, units) in [("voice", &voice), ("control", &control)] {
        for (offset, invert) in [(0.0, false), (700.0, false), (0.0, true)] {
            let mut x = synth::modulate(units, fs, offset, invert);
            for z in &mut x {
                let (a, b) = rng.gauss();
                *z += Complex32::new(a as f32, b as f32) * 0.2;
            }
            for (k, w) in x.chunks_exact((0.25 * fs) as usize).take(4).enumerate() {
                let d = det.detect(w).map(|d| d.system);
                assert_eq!(d, (!invert).then_some(System::P25), "{name} {offset} {invert} window {k}");
            }
        }
    }
}
