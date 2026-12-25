use super::synth::{self, TxSpec};
use super::*;
use crate::dmr::ambe;
use crate::nx::synth::Rng;

#[test]
fn scrambler_starts_ff_83_df_17() {
    let mut b = vec![0u8; 32];
    scramble(&mut b);
    let bytes: Vec<u8> = b.chunks(8).map(|c| conv::value(c) as u8).collect();
    assert_eq!(bytes, [0xFF, 0x83, 0xDF, 0x17]);
    // Period 511 (maximal length).
    let mut long = vec![0u8; 1022];
    scramble(&mut long);
    assert_eq!(long[..511], long[511..]);
    assert_eq!(long[..511].iter().filter(|&&x| x == 1).count(), 256);
}

#[test]
fn hamming_corrects_every_single_error_and_has_distance_3() {
    for d in 0..=255u8 {
        let w = hamming_encode(d);
        assert_eq!(hamming_decode(w), Some((d, 0)));
        for i in 0..12 {
            assert_eq!(hamming_decode(w ^ (1 << i)), Some((d, 1)), "byte {d:02X} bit {i}");
        }
    }
    let mut min = 12;
    for a in 0..=255u16 {
        for b in a + 1..=255u16 {
            min = min.min((hamming_encode(a as u8) ^ hamming_encode(b as u8)).count_ones());
        }
    }
    assert_eq!(min, 3);
    // The parity rows of table 7.1.
    let rows: Vec<u16> = (0..8).map(|i| hamming_encode(0x80 >> i) & 0xF).collect();
    assert_eq!(rows, [0b1110, 0b0111, 0b1010, 0b0101, 0b1011, 0b1100, 0b0110, 0b0011]);
}

#[test]
fn interleavers_are_permutations_in_the_on_air_order() {
    for (cols, n) in [(6usize, 72usize), (10, 120)] {
        let mut seen = vec![false; n];
        for k in 0..n {
            let i = interleave_index(k, cols);
            assert!(!seen[i]);
            seen[i] = true;
        }
        // Tables 7.2 / 7.3: the output starts 1, 13, 25, ... (1-based).
        let x: Vec<u8> = (0..n).map(|i| i as u8).collect();
        let y = interleave(&x, cols);
        assert_eq!(&y[..4], &[0, 12, 24, 36]);
        assert_eq!(y[cols], 1);
        assert_eq!(deinterleave(&y, cols), x);
    }
}

#[test]
fn header_round_trip_every_ht_and_mode() {
    for ht in 0..16u8 {
        for mode in 0..8u8 {
            let hi = Hi { ht, called: 0x1B91FD ^ (ht as u32) << 3, own: 0x68BF08 + mode as u32, mode, version: 0, format: 1, reserved: 0, ci: 0x123 + ht as u16 };
            let air = hi_encode(&hi);
            assert_eq!(air.len(), 120);
            assert_eq!(hi_decode(&air), Some((hi, 0)));
            // One error per Hamming word is corrected.
            let mut bad = air.clone();
            for w in 0..10 {
                // On-air position of coded bit 12 w + 3.
                let k = (0..120).find(|&k| interleave_index(k, 10) == 12 * w + 3).expect("permutation");
                bad[k] ^= 1;
            }
            assert_eq!(hi_decode(&bad), Some((hi, 10)));
        }
    }
}

#[test]
fn cch_round_trip_every_frame_number_and_mode() {
    for fn_ in 0..4u8 {
        for mode in 0..8u8 {
            let c = Cch { fn_, id: 0xABC ^ fn_ as u16, mode, version: 0, format: 1, reserved: 0, sld: 0x2_5A5A ^ mode as u32 };
            let air = cch_encode(&c);
            let mut clear = air.clone();
            scramble(&mut clear);
            assert_eq!(cch_decode_clear(&clear), Some((c, 0)));
            let tch: Vec<u8> = (0..TCH_BITS).map(|i| (i * 7 % 3 == 0) as u8).collect();
            let a = data_frame_encode(&c, &tch);
            let mut cl = a[..72].to_vec();
            scramble(&mut cl);
            assert_eq!(cch_decode_clear(&cl).map(|x| x.0), Some(c));
            assert_eq!(data_tch(&a), tch);
        }
    }
}

#[test]
fn end_round_trip_and_copies() {
    for et in 0..4u8 {
        for arq in 0..4u8 {
            let e = EndInfo { et, arq, wait: 3, stat: 21 + et, reserved: 0 };
            let air = end_encode(&e);
            assert_eq!(air.len(), 72);
            assert_eq!(air[..36], air[36..]);
            assert_eq!(end_decode(&air), Some((e, 0)));
            // A copy destroyed: the other one is enough.
            let mut b = air.clone();
            for x in b[..36].iter_mut().step_by(5) {
                *x ^= 1;
            }
            assert_eq!(end_decode(&b).map(|x| x.0), Some(e));
        }
    }
    assert_eq!(EndInfo { et: 1, stat: 21, ..EndInfo::default() }.status(), Some(21));
    assert_eq!(EndInfo { et: 0, stat: 21, ..EndInfo::default() }.status(), None);
}

/// A field bit changed after the CRC (every Hamming word valid): the CRC
/// must reject it.
#[test]
fn crc_rejects_damaged_hi_cch_and_end() {
    let hi = Hi { ht: 0, called: 0x1B91FD, own: 0x68BF08, mode: 1, version: 0, format: 1, reserved: 0, ci: 0 };
    let bits = hi.bits();
    let good = crc(&bits, CRC8.0, CRC8.1);
    for i in 0..72 {
        let mut b = bits.clone();
        b[i] ^= 1;
        conv::push_bits(good as u64, 8, &mut b);
        let mut coded = Vec::new();
        for byte in b.chunks(8) {
            conv::push_bits(hamming_encode(conv::value(byte) as u8) as u64, 12, &mut coded);
        }
        let mut air = interleave(&coded, 10);
        scramble(&mut air);
        assert_eq!(hi_decode(&air), None, "HI bit {i}");
    }
    let c = Cch { fn_: 2, id: 0x765, mode: 1, version: 0, format: 1, reserved: 0, sld: 0x1_2345 };
    let bits = c.bits();
    let good = crc(&bits, CRC7.0, CRC7.1);
    for i in 0..41 {
        let mut b = bits.clone();
        b[i] ^= 1;
        conv::push_bits(good as u64, 7, &mut b);
        let mut coded = Vec::new();
        for byte in b.chunks(8) {
            conv::push_bits(hamming_encode(conv::value(byte) as u8) as u64, 12, &mut coded);
        }
        assert_eq!(cch_decode_clear(&interleave(&coded, 6)), None, "CCH bit {i}");
    }
    let e = EndInfo { et: 1, arq: 1, wait: 2, stat: 21, reserved: 0 };
    let bits = e.bits();
    let good = crc(&bits, CRC7.0, CRC7.1);
    for i in 0..17 {
        let mut b = bits.clone();
        b[i] ^= 1;
        conv::push_bits(good as u64, 7, &mut b);
        let mut coded = Vec::new();
        for byte in b.chunks(8) {
            conv::push_bits(hamming_encode(conv::value(byte) as u8) as u64, 12, &mut coded);
        }
        scramble(&mut coded);
        let mut air = coded.clone();
        air.extend_from_slice(&coded);
        assert_eq!(end_decode(&air), None, "END bit {i}");
    }
}

#[test]
fn b2_and_its_inverse_on_table_a2() {
    for (s, v) in [("1234567", 0x1B91FD), ("468956*", 0x68BF08), ("012345*", 0x02C00A), ("0123460", 0x02C00B), ("999****", 0xDF6767)] {
        assert_eq!(b2(s), Some(v), "{s}");
        assert_eq!(b2_inverse(v).as_deref(), Some(s));
    }
    assert_eq!(b2("12*4567"), None);
    assert_eq!(b2_inverse(0), None);
    assert_eq!(b2_inverse(B2_MAX + 1), None);
    assert_eq!(address_text(ALL_PREFIX, Some(Group::B)), "all with prefix 0");
    assert_eq!(address_text(ALL_PREFIX + 9, Some(Group::B)), "all with prefix 9");
    assert_eq!(address_text(0xF833A5, Some(Group::B)), "all with prefix 9");
    assert_eq!(address_text(ALL_CALL, Some(Group::B)), "all");
    assert_eq!(address_text(0x1B91FD, Some(Group::B)), "1234567");
    assert_eq!(address_text(77 << 16 | 0xFFFF, Some(Group::A)), "common ID 77");
    assert_eq!(address_text(0xFFFFFF, Some(Group::A)), "all (common ID 255)");
    assert_eq!(address_text(0x1B91FD, Some(Group::A)), "1B91FD (hexadecimal)");
    assert_eq!(address_text(0xF00000, Some(Group::B)), "F00000 (hexadecimal)");
    assert_eq!(address_text(0x1B91FD, None), "1B91FD (hexadecimal)");
}

#[test]
fn channel_codes_distinct_with_group_boundaries() {
    for (i, &a) in CHANNEL_CODES.iter().enumerate() {
        for &b in &CHANNEL_CODES[i + 1..] {
            assert_ne!(a, b);
        }
        assert_eq!(channel_index(a), Some(i));
        let mut air = Vec::new();
        conv::push_bits(channel_air(a), 24, &mut air);
        assert_eq!(channel_from_air(&air), Some(a));
    }
    // Table 6.1: 446.003125 MHz group A 010101110111010101110111, group B
    // 111101110101011101010111; 446.096875 group A 011101110101110111010111.
    assert_eq!(channel_air(CHANNEL_CODES[0]), 0b010101110111010101110111);
    assert_eq!(channel_air(CHANNEL_CODES[15]), 0b011101110101110111010111);
    assert_eq!(channel_air(CHANNEL_CODES[47]), 0b111101110101011101010111);
    assert_eq!(channel_of(0), (Group::A, 1));
    assert_eq!(channel_of(15), (Group::A, 16));
    assert_eq!(channel_of(16), (Group::Reserved, 1));
    assert_eq!(channel_of(46), (Group::Reserved, 31));
    assert_eq!(channel_of(47), (Group::B, 1));
    assert_eq!(channel_of(62), (Group::B, 16));
    assert_eq!(channel_code_index(Group::B, 1), 47);
    assert_eq!(channel_text(47), "channel 1 group B");
    let min = CHANNEL_CODES.iter().enumerate().flat_map(|(i, a)| CHANNEL_CODES[i + 1..].iter().map(move |b| (a ^ b).count_ones())).min();
    // Minimum distance between two codes (12-bit words).
    assert_eq!(min, Some(MIN_CC_DISTANCE));
}

#[test]
fn slow_data_text_round_trip() {
    let text = b"CIAO ETERE 1";
    let s = sld_for_text(text, 40);
    let cch = |v: u32| Cch { sld: v, ..Cch::default() };
    // From the start.
    let mut d = SlowData::new(true);
    let mut out = Vec::new();
    for &v in &s {
        d.frame(Some(cch(v).sld_bytes()), &mut out);
    }
    assert_eq!(out.len(), 80 / 12);
    assert!(out.iter().all(|m| m.text().as_deref() == Some("CIAO ETERE 1")));
    // Late: the first message is incomplete; a lost frame breaks one.
    let mut d = SlowData::new(false);
    let mut out = Vec::new();
    for (k, &v) in s.iter().enumerate().skip(3) {
        d.frame(if k == 20 { None } else { Some(cch(v).sld_bytes()) }, &mut out);
    }
    assert_eq!(out[0].text(), None);
    assert!(out[1].text().is_some());
    let texts: Vec<bool> = out.iter().map(|m| m.text().is_some()).collect();
    assert!(texts.contains(&false) && texts.iter().filter(|&&t| t).count() >= 3);
    // Not printable: not text.
    assert_eq!(SlowMessage { bytes: vec![0x41, 0x07], complete: true }.text(), None);
}

#[test]
fn voice_rule_random_frames_fail_coded_frames_pass() {
    let mut rng = Rng(99);
    let mut j = VoiceJudge::default();
    let (mut good, mut played) = (0, 0);
    let n = 200_000;
    for _ in 0..n {
        let mut f = [0u8; 72];
        let mut r = rng.next_u64();
        for (i, b) in f.iter_mut().enumerate() {
            if i % 64 == 0 {
                r = rng.next_u64();
            }
            *b = (r >> (i % 64) & 1) as u8;
        }
        let fr = ambe::decode_frame(&f);
        good += (fr.errors() <= GOOD_MAX_ERRORS) as u32;
        played += j.frame(&fr) as u32;
    }
    assert_eq!(played, 0);
    // 1.35e-4 expected: 27 of 200000.
    assert!(good < 60, "{good}");
    let mut j = VoiceJudge::default();
    let mut v = Vec::new();
    for k in 0..20u64 {
        let f = ambe::encode_frame((k * 0x1_2345_6789) & ((1 << 49) - 1));
        v.push(j.frame(&ambe::decode_frame(&f)));
    }
    assert_eq!(v.iter().position(|&p| p), Some(PROVE_RUN as usize - 1));
    assert!(v[2..].iter().all(|&p| p));
}

fn decode_all(x: &[num_complex::Complex32], fs: f64) -> Vec<DpmrEvent> {
    let mut d = DpmrDecoder::new(fs);
    let mut ev = Vec::new();
    for c in x.chunks(4800) {
        d.process(c, &mut ev);
    }
    d.finish(&mut ev);
    ev
}

#[test]
fn synthetic_transmissions_decode() {
    let fs = 72_000.0;
    let called = b2("1234567").unwrap();
    let own = b2("7654321").unwrap();
    let mut rng = Rng(5);
    let mut vrng = Rng(11);
    let mut sent_voice = Vec::new();
    let mut voice = || {
        let f = ambe::encode_frame(vrng.next_u64() & ((1 << 49) - 1));
        sent_voice.push(f);
        f
    };
    let mut a = TxSpec::voice(called, own, 47, 3);
    a.hi.mode = M_VOICE_SLD;
    a.slow_text = b"CIAO ETERE 1".to_vec();
    a.end = Some(EndInfo { et: 1, stat: 21, ..EndInfo::default() });
    let t1 = synth::tx_bits(&a, &mut voice, &mut rng);
    let mut b = TxSpec::voice(called, own, 47, 0);
    b.hi.ht = HT_CONNECT;
    let t2 = synth::tx_bits(&b, &mut voice, &mut rng);
    let mut c = TxSpec::voice(77 << 16 | 0xFFFF, 77 << 16 | 0xFFFF, 0, 4);
    c.late_from = Some(5);
    let t3 = synth::tx_bits(&c, &mut voice, &mut rng);
    let mut d = TxSpec::voice(called, own, 47, 1);
    d.hi.mode = M_DATA2;
    let t4 = synth::tx_bits(&d, &mut voice, &mut rng);
    let x = synth::baseband(fs, 300.0, &[t1.bits, t2.bits, t3.bits, t4.bits], 0.4);
    let ev = decode_all(&x, fs);
    let starts: Vec<&DpmrEvent> = ev.iter().filter(|e| matches!(e, DpmrEvent::Start { .. })).collect();
    let ends: Vec<&DpmrEvent> = ev.iter().filter(|e| matches!(e, DpmrEvent::End { .. })).collect();
    assert_eq!(starts.len(), 4, "{ev:#?}");
    assert_eq!(ends.len(), 4);
    match starts[0] {
        DpmrEvent::Start { header: true, info, .. } => {
            assert_eq!((info.called, info.own, info.channel, info.mode), (Some(called), Some(own), Some(47), Some(M_VOICE_SLD)));
        }
        e => panic!("{e:?}"),
    }
    match ends[0] {
        DpmrEvent::End { reason: EndReason::EndFrame, end: Some(e), voice, played, .. } => {
            assert_eq!(e.status(), Some(21));
            assert_eq!(*voice, 48);
            assert_eq!(*played, 46);
        }
        e => panic!("{e:?}"),
    }
    assert!(matches!(starts[1], DpmrEvent::Start { header: true, info, .. } if info.ht == Some(HT_CONNECT)));
    assert!(matches!(ends[1], DpmrEvent::End { reason: EndReason::EndFrame, frames: 0, .. }));
    // Late entry at frame 5 (FN 1): from that frame on, IDs from the
    // superframes.
    assert!(matches!(starts[2], DpmrEvent::Start { header: false, info, .. } if info.channel == Some(0)));
    assert!(matches!(ends[2], DpmrEvent::End { frames: 11, voice: 44, .. }), "{:?}", ends[2]);
    let id = ev.iter().find_map(|e| match e {
        DpmrEvent::Identity { info, .. } if info.called.is_some() && info.own.is_some() => Some(*info),
        _ => None,
    });
    assert_eq!(id.map(|i| (i.called, i.own)), Some((Some(77 << 16 | 0xFFFF), Some(77 << 16 | 0xFFFF))));
    let texts: Vec<String> = ev.iter().filter_map(|e| if let DpmrEvent::Slow { msg, .. } = e { msg.text() } else { None }).collect();
    assert_eq!(texts.len(), 2);
    assert_eq!(texts[0], "CIAO ETERE 1");
    // Every voice frame as sent.
    let got: Vec<[u8; 72]> = ev.iter().filter_map(|e| if let DpmrEvent::Voice { bits, .. } = e { Some(*bits) } else { None }).collect();
    let mut want = sent_voice[..48].to_vec();
    want.extend_from_slice(&sent_voice[48..48 + 44]);
    assert_eq!(got, want);
    let data: Vec<&DpmrEvent> = ev.iter().filter(|e| matches!(e, DpmrEvent::Data { .. })).collect();
    assert_eq!(data.len(), 16);
    assert!(data.iter().all(|e| matches!(e, DpmrEvent::Data { ok: true, mode: M_DATA2, bytes, .. } if bytes.len() == 5)));
}

#[test]
fn inverted_polarity_and_noise_give_nothing() {
    let fs = 72_000.0;
    let mut rng = Rng(3);
    let mut vr = Rng(4);
    let a = TxSpec::voice(b2("1234567").unwrap(), b2("7654321").unwrap(), 47, 3);
    let t = synth::tx_bits(&a, &mut || {
        let mut f = [0u8; 72];
        for b in f.iter_mut() {
            *b = (vr.next_u64() >> 50 & 1) as u8;
        }
        f
    }, &mut rng);
    let inv: Vec<u8> = t.bits.chunks(2).flat_map(|d| {
        // Level negated: 01 <-> 11, 00 <-> 10.
        [d[0] ^ 1, d[1]]
    }).collect();
    let x = synth::baseband(fs, 0.0, &[inv], 0.3);
    let ev = decode_all(&x, fs);
    assert!(ev.is_empty(), "{ev:?}");
    let mut noise = Rng(9);
    let n: Vec<num_complex::Complex32> = (0..(fs * 5.0) as usize).map(|_| {
        let (a, b) = noise.gauss();
        num_complex::Complex32::new(a as f32, b as f32)
    }).collect();
    assert!(decode_all(&n, fs).is_empty());
}
