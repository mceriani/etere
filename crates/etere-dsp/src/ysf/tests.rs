use super::synth::{self, C4fm, Mode};
use super::*;
use crate::nx::synth::Rng;

fn soft(bits: &[u8]) -> Vec<f32> {
    bits.iter().map(|&b| if b == 1 { 1.0 } else { -1.0 }).collect()
}

/// Golay parity halves of the twelve rows of appendix A.
const APPENDIX_A: [u16; 12] = [0xC75, 0x63B, 0xF68, 0x7B4, 0x3DA, 0xD99, 0x6CD, 0x367, 0xDC6, 0xA97, 0x93E, 0x8EB];

#[test]
fn golay_is_the_code_of_appendix_a() {
    for (i, &p) in APPENDIX_A.iter().enumerate() {
        let w = golay24_encode(1 << (11 - i));
        assert_eq!(w >> 12, 1 << (11 - i));
        assert_eq!(w & 0xFFF, p as u32, "row {i}");
    }
}

#[test]
fn golay_corrects_three_and_never_silently_miscorrects_four() {
    let mut rng = Rng(7);
    for _ in 0..20 {
        let d = (rng.next_u64() & 0xFFF) as u16;
        let c = golay24_encode(d);
        // Every pattern of up to 3 errors is corrected.
        for a in 0..24 {
            for b in a..24 {
                for e in b..24 {
                    let err = (1u32 << a) | (1 << b) | (1 << e);
                    let (dd, n) = golay24_decode(c ^ err);
                    assert_eq!(dd, d);
                    assert_eq!(n, err.count_ones());
                }
            }
        }
        // Every pattern of 4 errors is reported as 4 (rejected by
        // `fich_decode`): never a wrong word with 3 or fewer corrections.
        for a in 0..24 {
            for b in a + 1..24 {
                for e in b + 1..24 {
                    for f in e + 1..24 {
                        let err = (1u32 << a) | (1 << b) | (1 << e) | (1 << f);
                        let (_, n) = golay24_decode(c ^ err);
                        assert!(n >= 4, "{err:06x}");
                    }
                }
            }
        }
    }
}

#[test]
fn whitening_starts_as_read() {
    assert_eq!(whitening_bytes(3), vec![0x93, 0xD7, 0x51]);
}

#[test]
fn fich_round_trip_for_every_dt_and_fi() {
    let mut s = Scratch::default();
    for fi in 0..4u8 {
        for dt in 0..4u8 {
            let f = Fich { fi, cs: 2, cm: 3, bn: 1, bt: 2, fn_: 5, ft: 6, rsv: false, dev: dt == 1, mr: 2, voip: fi == 3, dt, sql: dt == 2, sc: 77 };
            let air = fich_encode(&f);
            assert_eq!(air.len(), FICH_BITS);
            let (g, e) = fich_decode(&soft(&air), &mut s).expect("decodes");
            assert_eq!(g, f);
            assert_eq!(e, 0);
            assert_eq!(Fich::from_u32(f.to_u32()), f);
        }
    }
}

/// The FICH coding with the CRC given (to send a wrong one).
fn fich_air_with_crc(word: u32, crc: u16) -> Vec<u8> {
    let mut bits = Vec::new();
    conv::push_bits(word as u64, 32, &mut bits);
    conv::push_bits(crc as u64, 16, &mut bits);
    let mut g = Vec::new();
    for w in bits.chunks(12) {
        conv::push_bits(golay24_encode(conv::value(w) as u16) as u64, 24, &mut g);
    }
    code_and_interleave(&g, 20, 5)
}

#[test]
fn crc_rejects_a_damaged_fich_and_a_damaged_dch() {
    let mut s = Scratch::default();
    let f = Fich { fi: 1, cs: 2, dt: 2, fn_: 3, ft: 6, ..Fich::default() };
    let mut bits = Vec::new();
    conv::push_bits(f.to_u32() as u64, 32, &mut bits);
    let good = crc16(&bits);
    assert!(fich_decode(&soft(&fich_air_with_crc(f.to_u32(), good)), &mut s).is_some());
    for k in 0..32 {
        assert!(fich_decode(&soft(&fich_air_with_crc(f.to_u32() ^ 1 << k, good)), &mut s).is_none(), "bit {k}");
    }
    // DCH: one data bit changed after the CRC was computed.
    for n in [20usize, 10] {
        let unit: Vec<u8> = (0..n as u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
        let mut b = Vec::new();
        byte_bits(&unit, &mut b);
        for (x, w) in b.iter_mut().zip(WHITENING.iter()) {
            *x ^= w;
        }
        let c = crc16(&b);
        for k in [0, 7, 8 * n - 1] {
            let mut d = b.clone();
            d[k] ^= 1;
            conv::push_bits(c as u64, 16, &mut d);
            let air = code_and_interleave(&d, 20, if n == 20 { 9 } else { 5 });
            assert!(dch_decode(&soft(&air), &mut s).is_none());
        }
    }
}

#[test]
fn dch_round_trip_both_sizes() {
    let mut s = Scratch::default();
    for n in [20usize, 10] {
        let unit: Vec<u8> = (0..n as u8).map(|i| b'A' + i).collect();
        let air = dch_encode(&unit);
        assert_eq!(air.len(), if n == 20 { 360 } else { 200 });
        let (got, e) = dch_decode(&soft(&air), &mut s).expect("decodes");
        assert_eq!(got, unit);
        assert_eq!(e, 0);
    }
}

/// Number of evenly spread errors the Viterbi decoder still corrects on a
/// 20-byte unit (360 coded bits), and the first spacing that fails.
#[test]
fn viterbi_corrects_scattered_errors() {
    let mut s = Scratch::default();
    let unit: Vec<u8> = (0..20u8).map(|i| i.wrapping_mul(91) ^ 0x3C).collect();
    let air = dch_encode(&unit);
    // Coded bit c (dibit c / 2 of the coder's order) -> air bit.
    let mut air_of = vec![0usize; 360];
    for t in 0..180 {
        let d = conv::interleave_index(t, 20, 9);
        air_of[2 * d] = 2 * t;
        air_of[2 * d + 1] = 2 * t + 1;
    }
    let mut worked = 0;
    for every in (2..=40).rev() {
        let mut x = soft(&air);
        let mut n = 0;
        // Spread evenly in the coder's order (the air order would put them
        // side by side after deinterleaving).
        for c in (every / 2..360).step_by(every) {
            x[air_of[c]] = -x[air_of[c]];
            n += 1;
        }
        // The decoder's own limit (1 corrected bit in 8) is part of it.
        match dch_decode(&x, &mut s) {
            Some((got, e)) => {
                assert_eq!(got, unit, "a wrong unit with {n} errors");
                assert_eq!(e, n);
                worked = n;
            }
            None => break,
        }
    }
    // One error in every 8 coded bits (45 of 360) is corrected.
    eprintln!("viterbi: {worked} scattered errors of 360 corrected");
    assert!(worked >= 30, "{worked}");
}

#[test]
fn vd2_voice_round_trip_with_one_error_per_triple() {
    let mut rng = Rng(11);
    for _ in 0..50 {
        let v = rng.next_u64() & ((1 << 49) - 1);
        let air = vd2_encode(v);
        assert_eq!(air.len(), 104);
        assert_eq!(vd2_decode(&soft(&air)), (v, 0));
        // One copy of every triple wrong: the deinterleaved, de-whitened
        // positions 3i + (i % 3).
        let mut x = vec![0u8; 104];
        for (t, &b) in air.iter().enumerate() {
            x[conv::interleave_index(t, 4, 26)] = b;
        }
        for i in 0..27 {
            x[3 * i + i % 3] ^= 1;
        }
        let air2 = conv::interleave(&x, 4, 26);
        assert_eq!(vd2_decode(&soft(&air2)), (v, 27));
    }
    assert_eq!(vd2_vectors(vd2_from_vectors(&[0xABC, 0x123, 0x456, 0x2BCD])), [0xABC, 0x123, 0x456, 0x2BCD]);
}

#[test]
fn interleavers_are_permutations_in_the_air_order() {
    // On air: FICH S0 S5 S10 ... S95 S1; DCH S0 S9 S18 ... (20 bytes),
    // S0 S5 ... (10 bytes); voice S0 S26 S52 S78 S1 ...
    for (rows, cols, first) in [(20usize, 5usize, vec![0usize, 5, 10, 15]), (20, 9, vec![0, 9, 18, 27]), (4, 26, vec![0, 26, 52, 78, 1, 27])] {
        let x: Vec<usize> = (0..rows * cols).collect();
        let t = conv::interleave(&x, rows, cols);
        assert_eq!(&t[..first.len()], &first[..]);
        assert_eq!(t[rows], 1);
        let mut s = t.clone();
        s.sort_unstable();
        assert_eq!(s, x, "{rows}x{cols}");
    }
}

#[test]
fn decoder_reads_a_clean_transmission() {
    let fs = 72_000.0;
    for (mode, late, narrow) in [(Mode::Vd2, None, false), (Mode::Vd2, Some(3), true), (Mode::Vd1, None, false), (Mode::VoiceFr, None, false), (Mode::DataFr, None, false)] {
        let mut spec = synth::invented(7, mode);
        spec.frames = 20;
        spec.late_from = late;
        spec.base.dev = narrow;
        let mut rng = Rng(3);
        let mut vr = Rng(5);
        let mut voice = || vr.next_u64() & ((1 << 49) - 1);
        let tx = synth::tx_bits(&spec, &mut voice, &mut rng);
        let mut m = C4fm::new(fs, if narrow { NARROW_OUTER_HZ } else { WIDE_OUTER_HZ }, 1_200.0, 1.0);
        let mut x = Vec::new();
        m.silence(0.2, &mut x);
        m.burst(&synth::levels(&tx.bits), &mut x);
        m.silence(0.3, &mut x);
        let mut d = YsfDecoder::new(fs);
        let mut ev = Vec::new();
        for c in x.chunks(4000) {
            d.process(c, &mut ev);
        }
        d.finish(&mut ev);
        let starts: Vec<_> = ev.iter().filter(|e| matches!(e, YsfEvent::Start { .. })).collect();
        assert_eq!(starts.len(), 1, "{mode:?}");
        let end = ev.iter().find_map(|e| match e {
            YsfEvent::End { csd, reason, .. } => Some((*csd, *reason)),
            _ => None,
        });
        let (csd, reason) = end.expect("an end");
        assert_eq!(reason, EndReason::Terminator, "{mode:?}");
        assert_eq!(csd.src().as_deref(), Some("QX7AAH"), "{mode:?}");
        let got: Vec<u64> = ev
            .iter()
            .filter_map(|e| match e {
                YsfEvent::Voice { bits, lost: false, .. } => Some(*bits),
                _ => None,
            })
            .collect();
        let sent: Vec<u64> = tx.voice.iter().map(|v| v.1).collect();
        assert_eq!(got, sent, "{mode:?}");
        assert_eq!(d.stats().fich_bad, 0, "{mode:?}");
    }
}
