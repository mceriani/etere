use super::demod::Modulation;
use super::image::PassImage;
use super::synth::{transmit, SynthOptions};
use super::*;

/// Runs the decoder over `iq` in chunks of `chunk` samples.
fn run(iq: &[i8], rate: f64, offset_hz: f64, chunk: usize) -> (Vec<MeteorEvent>, MeteorDecoder) {
    let mut d = MeteorDecoder::new(MeteorConfig { rate, offset_hz });
    let mut ev = Vec::new();
    for c in iq.chunks(2 * chunk) {
        d.process_iq(c, &mut ev);
    }
    (ev, d)
}

/// Pieces equal to the reference (row offset found from the first piece),
/// and pieces that differ.
fn compare(ev: &[MeteorEvent], sent: &super::synth::Sent, apids: &[u16]) -> (usize, usize) {
    let mut img = PassImage::new();
    for e in ev {
        if let MeteorEvent::Piece { channel, row, col, points } = e {
            img.put(*channel as usize, row / 8, col / 112, points);
        }
    }
    let strips = sent.pictures[0].1.len() / (8 * WIDTH);
    // Offset: the decoded row 0 is the first strip received.
    let mut best = (0usize, 0usize, 0usize);
    for off in 0..strips {
        let (mut good, mut bad) = (0, 0);
        for (ci, (apid, pic)) in sent.pictures.iter().enumerate() {
            let _ = ci;
            let ch = (*apid - 64) as usize;
            let Some(dec) = img.channels[ch].as_ref() else { continue };
            for s in 0..img.rows / 8 {
                if s + off >= strips {
                    continue;
                }
                for p in 0..14 {
                    let mut diff = 0u64;
                    let mut black = true;
                    for y in 0..8 {
                        for x in 0..112 {
                            let a = dec[(s * 8 + y) * WIDTH + p * 112 + x];
                            let b = pic[((s + off) * 8 + y) * WIDTH + p * 112 + x];
                            black &= a == 0;
                            diff += (a as i64 - b as i64).unsigned_abs();
                        }
                    }
                    if black {
                        continue;
                    }
                    if diff < 896 {
                        good += 1;
                    } else {
                        bad += 1;
                    }
                }
            }
        }
        if good > best.0 {
            best = (good, bad, off);
        }
    }
    let _ = apids;
    (best.0, best.1)
}

#[test]
fn code_chain_round_trip_oqpsk_and_qpsk() {
    for (m, inv) in [(Modulation::Oqpsk, false), (Modulation::Qpsk, true)] {
        let o = SynthOptions { modulation: m, strips: 10, offset_hz: if inv { -150_000.0 } else { 120_000.0 }, ..Default::default() };
        let sent = transmit(&o);
        let (ev, d) = run(&sent.iq, o.rate, o.offset_hz + 1500.0, 65536);
        let (good, bad) = compare(&ev, &sent, &o.apids);
        let pass = d.pass().expect("a pass");
        assert_eq!(bad, 0, "{m:?}");
        // All strips but the first couple (acquisition).
        assert!(good >= 3 * 14 * 8, "{m:?}: {good} pieces");
        assert_eq!(pass.apids, vec![64, 65, 67]);
        assert_eq!(pass.mode.unwrap().modulation, m, "{:?}", pass);
        assert_eq!(pass.frames_bad, 0);
        let off = pass.offset_first_hz.unwrap();
        assert!((off + 1500.0).abs() < 50.0, "{m:?}: offset {off}");
    }
}

/// The pieces as comparable values.
fn pieces(ev: &[MeteorEvent]) -> Vec<(u8, usize, usize, Vec<u8>)> {
    ev.iter()
        .filter_map(|e| match e {
            MeteorEvent::Piece { channel, row, col, points } => Some((*channel, *row, *col, points.to_vec())),
            _ => None,
        })
        .collect()
}

#[test]
fn same_result_however_the_input_is_cut() {
    let o = SynthOptions { modulation: Modulation::Qpsk, differential: true, strips: 6, ..Default::default() };
    let sent = transmit(&o);
    let (a, da) = run(&sent.iq, o.rate, o.offset_hz, 65536);
    // Uneven pieces: 1, 7, 333, 4093, ... samples.
    let mut d = MeteorDecoder::new(MeteorConfig { rate: o.rate, offset_hz: o.offset_hz });
    let mut b = Vec::new();
    let (mut at, mut k) = (0usize, 0usize);
    let sizes = [1usize, 7, 333, 4093, 20000, 2, 65537];
    while at < sent.iq.len() {
        let n = (2 * sizes[k % sizes.len()]).min(sent.iq.len() - at);
        d.process_iq(&sent.iq[at..at + n], &mut b);
        at += n;
        k += 1;
    }
    let (pa, pb) = (pieces(&a), pieces(&b));
    assert!(pa.len() >= 3 * 14 * 3, "{} pieces", pa.len());
    assert!(pa == pb, "{} and {} pieces", pa.len(), pb.len());
    let (sa, sb) = (da.pass().unwrap(), d.pass().unwrap());
    assert_eq!((sa.frames_good, sa.frames_bad), (sb.frames_good, sb.frames_bad));
    assert_eq!(sa.mode, sb.mode);
    assert_eq!(sa.mode.unwrap().differential, Some(true));
}

#[test]
fn interleaved_mode_round_trip() {
    let o = SynthOptions { interleaved: true, strips: 6, tail_frames: 200, ..Default::default() };
    let sent = transmit(&o);
    let (ev, d) = run(&sent.iq, o.rate, o.offset_hz, 65536);
    let (good, bad) = compare(&ev, &sent, &o.apids);
    let pass = d.pass().expect("a pass");
    assert_eq!(bad, 0);
    assert!(good >= 2 * 14 * 3, "{good} pieces");
    assert!(pass.mode.unwrap().interleaved);
    assert_eq!(pass.mode.unwrap().symbol_rate(), 80_000);
}

#[test]
fn noise_gives_no_pass() {
    let mut x = 0x1234_5678u32;
    let iq: Vec<i8> = (0..2 * 6_000_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x >> 24) as i32 % 21 - 10) as i8
        })
        .collect();
    let (ev, d) = run(&iq, 1e6, 120_000.0, 65536);
    assert!(d.pass().is_none() && d.last_pass().is_none());
    assert!(!ev.iter().any(|e| matches!(e, MeteorEvent::PassStarted { .. } | MeteorEvent::Piece { .. })));
}
