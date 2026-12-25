//! Encode-then-decode tests of the FEC layers and a synthetic 4FSK stream.

use super::fec::*;
use super::*;

pub(crate) fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 33
}

#[test]
fn dmr_bptc196_corrects_one_error_per_row() {
    let data: [u8; 12] = [0x00, 0x10, 0x00, 0x01, 0xE2, 0x40, 0x00, 0xFF, 0x98, 0x12, 0x34, 0x56];
    let raw = bptc196_encode(&data);
    assert_eq!(bptc196_decode(&raw).unwrap(), Decoded { data, corrected: 0 });
    // One error in each of the 9 data rows (matrix position -> received bit).
    let mut bad = raw;
    for r in 0..9 {
        let a = 1 + 15 * r + r + 1; // distinct columns
        let rx = (a * 181) % 196;
        bad[rx] ^= 1;
    }
    let d = bptc196_decode(&bad).unwrap();
    assert_eq!(d.data, data);
    assert_eq!(d.corrected, 9);
}

#[test]
fn dmr_rs129_masks_and_correction() {
    let lc: [u8; 9] = [0, 0, 0, 0x01, 0xE2, 0x40, 0x00, 0xFF, 0x98];
    for mask in [RS_MASK_VOICE_HEADER, RS_MASK_TERMINATOR] {
        let w = rs129_encode(&lc, mask);
        assert_eq!(rs129_decode(&w, mask).unwrap().data, lc);
        for pos in 0..12 {
            let mut e = w;
            e[pos] ^= 0x5C;
            let d = rs129_decode(&e, mask).unwrap();
            assert_eq!((d.data, d.corrected), (lc, 1), "error at {pos}");
        }
    }
    // A header checked with the terminator's mask is refused.
    let w = rs129_encode(&lc, RS_MASK_VOICE_HEADER);
    assert!(rs129_decode(&w, RS_MASK_TERMINATOR).is_none());
    // Two octets wrong are not "corrected" into something else.
    let mut e = w;
    e[1] ^= 1;
    e[7] ^= 0x80;
    assert!(rs129_decode(&e, RS_MASK_VOICE_HEADER).is_none());
}

#[test]
fn dmr_ccitt_crc_masks() {
    for mask in [CRC_MASK_CSBK, CRC_MASK_PI, CRC_MASK_DATA_HEADER] {
        let mut b = [0xBD, 0x00, 0x80, 0x0A, 0x00, 0x04, 0xB1, 0x00, 0x07, 0xD2, 0, 0];
        put_ccitt(&mut b, mask);
        assert!(check_ccitt(&b, mask));
        for other in [CRC_MASK_CSBK, CRC_MASK_PI, CRC_MASK_DATA_HEADER] {
            assert_eq!(check_ccitt(&b, other), other == mask);
        }
        b[3] ^= 4;
        assert!(!check_ccitt(&b, mask));
    }
    // A data header with invented numbers, its CRC worked out separately:
    // short data defined, 2002 -> 1201.
    let h = [0x0D, 0xA2, 0x00, 0x04, 0xB1, 0x00, 0x07, 0xD2, 0x01, 0x10, 0x61, 0x32];
    assert!(check_ccitt(&h, CRC_MASK_DATA_HEADER));
    let p = DataHeader::parse(&h);
    assert_eq!((p.dpf, p.sap, p.destination, p.source, p.blocks, p.pad_bits), (Dpf::ShortDefined, 10, 1201, 2002, 2, 16));
}

#[test]
fn dmr_crc32_and_crc9_and_crc8() {
    // A packet with an invented number (two rate 1/2 blocks, CRC in the last 4 octets).
    let b: Vec<u8> = (0..24).map(|i| u8::from_str_radix(&"020011008000090C0004B10000000708DD03000030DD4E39"[2 * i..2 * i + 2], 16).unwrap()).collect();
    let crc = u32::from_le_bytes([b[20], b[21], b[22], b[23]]);
    assert_eq!(crc32_packet(&b[..20]), crc);
    // CRC-9: a single changed bit always changes it.
    let p = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let c = crc9(&p, 5, CRC9_MASK_RATE_12);
    let mut q = p;
    q[4] ^= 0x10;
    assert_ne!(crc9(&q, 5, CRC9_MASK_RATE_12), c);
    assert_ne!(crc9(&p, 6, CRC9_MASK_RATE_12), c);
    assert_ne!(crc9(&p, 5, CRC9_MASK_RATE_34), c);
    // Short LC CRC-8 on a block printed by the reference decoder.
    assert_eq!(crc8_bits(0x180A800, 28), 0xAD);
}

#[test]
fn dmr_embedded_lc_and_short_lc() {
    let lc: [u8; 9] = [0, 0, 0, 0x01, 0xE2, 0x40, 0x00, 0xFF, 0x98];
    let raw = embedded_lc_encode(&lc);
    assert_eq!(embedded_lc_decode(&raw).unwrap().data, lc);
    let mut bad = raw;
    bad[5] ^= 1; // one error in a Hamming (16,11) row
    let d = embedded_lc_decode(&bad).unwrap();
    assert_eq!((d.data, d.corrected), (lc, 1));
    // A wrong checksum: change an LC octet and re-encode with the old sum.
    let mut lc2 = lc;
    lc2[8] ^= 1;
    let mut raw2 = embedded_lc_encode(&lc2);
    let cs_old = five_bit_checksum(&lc);
    let mut m = [0u8; 128];
    for (a, &v) in raw2.iter().enumerate() {
        m[(a % 8) * 16 + a / 8] = v;
    }
    let mut lcm = lc2;
    let _ = &mut lcm;
    // Rebuild with the original checksum bits forced (rows re-encoded).
    for (i, &pos) in [42usize, 58, 74, 90, 106].iter().enumerate() {
        m[pos] = ((cs_old >> (4 - i)) & 1) as u8;
    }
    for r in 0..7 {
        let mut row = [0u8; 16];
        row.copy_from_slice(&m[16 * r..16 * r + 16]);
        let d = row;
        H16_11.encode(&d, &mut row);
        m[16 * r..16 * r + 16].copy_from_slice(&row);
    }
    for c in 0..16 {
        m[112 + c] = (0..7).fold(0u8, |a, r| a ^ m[16 * r + c]);
    }
    for (a, v) in raw2.iter_mut().enumerate() {
        *v = m[(a % 8) * 16 + a / 8];
    }
    assert!(embedded_lc_decode(&raw2).is_none());
    // Short LC (activity update printed by the reference decoder).
    let s = short_lc_encode(0x180A800);
    assert_eq!(short_lc_decode(&s), Some(0x180A800));
    let mut s2 = s;
    s2[9] ^= 1;
    assert_eq!(short_lc_decode(&s2), Some(0x180A800));
}

#[test]
fn dmr_trellis34_round_trip() {
    let mut seed = 7u64;
    for _ in 0..20 {
        let mut d = [0u8; 18];
        for v in &mut d {
            *v = lcg(&mut seed) as u8;
        }
        let raw = trellis34_encode(&d);
        assert_eq!(trellis34_decode(&raw).unwrap().data, d);
        // 4FSK symbol errors go to the neighbouring level: flipping the second
        // bit of a dibit does that (+3 <-> +1, -1 <-> -3).
        let mut bad = raw;
        bad[41] ^= 1;
        bad[151] ^= 1;
        assert_eq!(trellis34_decode(&bad).unwrap().data, d);
        // Soft levels with a small offset decode too.
        let mut soft = [0f32; 98];
        for (i, v) in soft.iter_mut().enumerate() {
            *v = crate::fsk4::dibit_level(raw[2 * i] << 1 | raw[2 * i + 1]) as f32 * 0.8 + 0.3;
        }
        assert_eq!(trellis34_decode_soft(&soft).unwrap().data, d);
    }
}

#[test]
fn dmr_hamming_codes_have_distance_three() {
    for code in [&H15_11, &H13_9, &H16_11, &H17_12, &H7_4] {
        let mut seed = 3u64;
        for _ in 0..50 {
            let data: Vec<u8> = (0..code.k).map(|_| (lcg(&mut seed) & 1) as u8).collect();
            let mut w = vec![0u8; code.n];
            code.encode(&data, &mut w);
            for i in 0..code.n {
                let mut e = w.clone();
                e[i] ^= 1;
                assert_eq!(code.correct(&mut e), Some(1));
                assert_eq!(e, w);
            }
        }
    }
}

// ------------------------------------------------------------ synthetic stream

pub(crate) const FS: f64 = 48_000.0;

pub(crate) struct Tx {
    pub(crate) cc: u8,
    /// Symbol levels of the whole stream.
    pub(crate) sym: Vec<i8>,
    pub(crate) n: u64,
}

pub(crate) fn bits_of(v: u64, n: usize) -> Vec<u8> {
    (0..n).map(|i| ((v >> (n - 1 - i)) & 1) as u8).collect()
}

impl Tx {
    pub(crate) fn push_bits(&mut self, b: &[u8]) {
        for d in b.chunks(2) {
            self.sym.push(crate::fsk4::dibit_level(d[0] << 1 | d[1]));
        }
    }

    /// CACH (TACT: AT 1, TC = slot - 1, LCSS 0; payload zeros) then the burst.
    pub(crate) fn burst(&mut self, slot: u8, burst: &[u8; 264]) {
        let tact = [1u8, slot - 1, 0, 0];
        let mut t = [0u8; 7];
        H7_4.encode(&tact, &mut t);
        let mut cach = [0u8; 24];
        for (i, &p) in [0usize, 4, 8, 12, 14, 18, 22].iter().enumerate() {
            cach[p] = t[i];
        }
        self.push_bits(&cach);
        self.push_bits(burst);
        self.n += 1;
    }

    pub(crate) fn data(&mut self, slot: u8, dt: u8, info: &[u8; 196]) {
        let mut b = [0u8; 264];
        b[..98].copy_from_slice(&info[..98]);
        b[166..].copy_from_slice(&info[98..]);
        let st = bits_of(crate::fsk4::slot_type(self.cc, dt) as u64, 20);
        b[98..108].copy_from_slice(&st[..10]);
        b[156..166].copy_from_slice(&st[10..]);
        let (w, _) = crate::fsk4::sync_word(SyncKind::BsData);
        b[108..156].copy_from_slice(&bits_of(w, 48));
        self.burst(slot, &b);
    }

    pub(crate) fn idle_other(&mut self) {
        self.data(2, 9, &bptc196_encode(&[0; 12]));
    }

    pub(crate) fn voice(&mut self, slot: u8, frames: [u64; 3], emb: Option<(u8, &[u8])>, pi: bool) {
        let mut b = [0u8; 264];
        ambe::put_burst_frames(&mut b, frames);
        match emb {
            None => {
                let (w, _) = crate::fsk4::sync_word(SyncKind::BsVoice);
                b[108..156].copy_from_slice(&bits_of(w, 48));
            }
            Some((lcss, frag)) => {
                let e = bits_of(crate::fsk4::emb(self.cc, pi, lcss) as u64, 16);
                b[108..116].copy_from_slice(&e[..8]);
                b[116..148].copy_from_slice(frag);
                b[148..156].copy_from_slice(&e[8..]);
            }
        }
        self.burst(slot, &b);
    }

    /// One call on slot 1 (slot 2 idle): header, optional PI header, one
    /// superframe with the embedded LC, terminator.
    pub(crate) fn call(&mut self, lc: &Lc, pi: Option<(u8, u8)>, frame_base: u64) {
        let lcb = lc.bytes();
        let hdr = rs129_encode(&lcb, RS_MASK_VOICE_HEADER);
        for _ in 0..2 {
            self.data(1, 1, &bptc196_encode(&hdr));
            self.idle_other();
        }
        if let Some((alg, key)) = pi {
            let mut p = [0u8; 12];
            p[0] = alg;
            p[2] = key;
            p[3..7].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
            p[7..10].copy_from_slice(&lc.target.to_be_bytes()[1..]);
            put_ccitt(&mut p, CRC_MASK_PI);
            self.data(1, 0, &bptc196_encode(&p));
            self.idle_other();
        }
        let emb = embedded_lc_encode(&lcb);
        for bi in 0..6u64 {
            let f = [frame_base + 3 * bi, frame_base + 3 * bi + 1, frame_base + 3 * bi + 2];
            match bi {
                0 => self.voice(1, f, None, false),
                1..=4 => {
                    let lcss = match bi {
                        1 => 1,
                        4 => 2,
                        _ => 3,
                    };
                    let frag = &emb[32 * (bi as usize - 1)..32 * bi as usize];
                    self.voice(1, f, Some((lcss, frag)), pi.is_some());
                }
                _ => self.voice(1, f, Some((0, &[0u8; 32])), pi.is_some()),
            }
            self.idle_other();
        }
        let term = rs129_encode(&lcb, RS_MASK_TERMINATOR);
        for _ in 0..2 {
            self.data(1, 2, &bptc196_encode(&term));
            self.idle_other();
        }
    }

    /// 4FSK at 48 kHz: impulses through an RRC (the transmit filter), +-3 =
    /// 1944 Hz, plus white noise of `noise_hz` rms.
    fn modulate(&self, noise_hz: f32, seed: &mut u64) -> Vec<f32> {
        self.modulate_at(FS, noise_hz, seed)
    }

    /// The same at sample rate `fs`.
    pub(crate) fn modulate_at(&self, fs: f64, noise_hz: f32, seed: &mut u64) -> Vec<f32> {
        let sps = fs / SYMBOL_RATE;
        let half = (6.0 * sps) as i32;
        let taps: Vec<f32> = (-half..=half).map(|k| crate::fsk4::rrc(k as f64 / sps, crate::fsk4::ROLLOFF) as f32).collect();
        let n = (self.sym.len() as f64 * sps) as usize + taps.len();
        let mut x = vec![0f32; n];
        for (i, &s) in self.sym.iter().enumerate() {
            let at = (i as f64 * sps) as usize;
            for (j, &t) in taps.iter().enumerate() {
                x[at + j] += s as f32 * 648.0 * t;
            }
        }
        for v in &mut x {
            // Sum of uniforms: roughly Gaussian.
            let g: f32 = (0..4).map(|_| (lcg(seed) % 10_000) as f32 / 10_000.0 - 0.5).sum::<f32>() * (12.0f32 / 4.0).sqrt();
            *v += g * noise_hz;
        }
        x
    }
}

fn decode(x: &[f32]) -> Vec<DmrEvent> {
    let mut d = Dmr::new(FS);
    let mut ev = Vec::new();
    for c in x.chunks(3000) {
        d.process(c, &mut ev);
    }
    d.finish(&mut ev);
    ev
}

#[test]
fn dmr_synthetic_stream_decodes() {
    let mut tx = Tx { cc: 5, sym: Vec::new(), n: 0 };
    // Lead-in of idle bursts on both slots.
    for _ in 0..4 {
        tx.data(1, 9, &bptc196_encode(&[0; 12]));
        tx.idle_other();
    }
    let clear = Lc { protect: false, flco: 0, fid: 0, service_options: 0, target: 123456, source: 65432 };
    tx.call(&clear, None, 0x1_0000_0000);
    // A CSBK preamble 2002 -> 1201.
    let mut c = [0x80 | 61, 0, 0x80, 2, 0, 0x04, 0xB1, 0, 0x07, 0xD2, 0, 0];
    put_ccitt(&mut c, CRC_MASK_CSBK);
    tx.data(1, 3, &bptc196_encode(&c));
    tx.idle_other();
    // An encrypted call, declared by a PI header (algorithm 0x21, key 5).
    let enc = Lc { protect: false, flco: 0, fid: 0, service_options: 0, target: 9, source: 12345 };
    tx.call(&enc, Some((0x21, 5)), 0x5_0000_0000);
    // A voice header with a broken CRC (wrong mask).
    let bad = rs129_encode(&Lc { target: 77, source: 88, ..clear }.bytes(), RS_MASK_TERMINATOR);
    tx.data(1, 1, &bptc196_encode(&bad));
    tx.idle_other();
    for _ in 0..4 {
        tx.data(1, 9, &bptc196_encode(&[0; 12]));
        tx.idle_other();
    }
    let mut seed = 11u64;
    // Noise: 150 Hz rms against levels 648 Hz apart.
    let x = tx.modulate(150.0, &mut seed);
    let ev = decode(&x);

    assert!(ev.iter().any(|e| e.event == Event::Carrier { colour_code: 5, mode: Mode::Bs }), "{ev:#?}");
    let calls: Vec<&CallInfo> = ev
        .iter()
        .filter_map(|e| match &e.event {
            Event::Call(c) => Some(c),
            _ => None,
        })
        .collect();
    let clear_call = calls.iter().find(|c| c.lc.is_some_and(|l| l.target == 123456)).expect("clear call");
    assert_eq!(clear_call.lc.unwrap().source, 65432);
    assert_eq!(clear_call.privacy, Privacy::Clear);
    // The encrypted call: declared, never "clear".
    let enc_calls: Vec<&&CallInfo> = calls.iter().filter(|c| c.lc.is_some_and(|l| l.target == 9)).collect();
    assert!(!enc_calls.is_empty());
    for c in &enc_calls {
        assert_eq!(c.privacy, Privacy::Declared(Declaration::PiHeader { algorithm: 0x21, key_id: 5 }));
    }
    // Voice: the 18 frames of the clear call exactly, none of the encrypted one.
    let voice: Vec<u64> = ev
        .iter()
        .filter_map(|e| match &e.event {
            Event::Voice(f) => Some(f.bits),
            _ => None,
        })
        .collect();
    let want: Vec<u64> = (0..18).map(|i| 0x1_0000_0000 + i).collect();
    assert_eq!(voice, want);
    let ends: Vec<&CallSummary> = ev
        .iter()
        .filter_map(|e| match &e.event {
            Event::CallEnd(s) => Some(s),
            _ => None,
        })
        .collect();
    let enc_end = ends.iter().find(|s| s.lc.is_some_and(|l| l.target == 9)).expect("encrypted call end");
    assert_eq!((enc_end.frames, enc_end.withheld), (18, 18));
    // The CSBK.
    assert!(ev.iter().any(|e| matches!(&e.event, Event::Csbk(c) if c.kind() == CsbkKind::Preamble { data: true, group: false, blocks: 2, target: 1201, source: 2002 })));
    // The broken header: not decoded, and nothing about 77/88 or encryption.
    assert!(ev.iter().any(|e| e.event == Event::Undecoded { field: Field::VoiceHeader, why: Failure::Crc }));
    assert!(!calls.iter().any(|c| c.lc.is_some_and(|l| l.target == 77)));
    // Slot numbers from the CACH.
    assert!(ev.iter().filter(|e| matches!(e.event, Event::Call(_))).all(|e| e.slot == Some(1)));
}

#[test]
fn dmr_encryption_in_lc_and_embedded_lc() {
    // Privacy option in the LC (no PI header): declared by the LC.
    let mut tx = Tx { cc: 9, sym: Vec::new(), n: 0 };
    for _ in 0..4 {
        tx.data(1, 9, &bptc196_encode(&[0; 12]));
        tx.idle_other();
    }
    let lc = Lc { protect: false, flco: 0, fid: 0, service_options: 0x40, target: 1201, source: 23456 };
    tx.call(&lc, None, 0x7_0000_0000);
    for _ in 0..4 {
        tx.data(1, 9, &bptc196_encode(&[0; 12]));
        tx.idle_other();
    }
    let ev = decode(&tx.modulate(100.0, &mut 5u64.clone()));
    assert!(!ev.iter().any(|e| matches!(e.event, Event::Voice(_))));
    let c = ev.iter().find_map(|e| if let Event::Call(c) = &e.event { Some(*c) } else { None }).unwrap();
    assert_eq!(c.privacy, Privacy::Declared(Declaration::LcPrivacy(LcOrigin::Header)));
}

#[test]
fn dmr_noise_alone_gives_nothing() {
    let mut seed = 99u64;
    let x: Vec<f32> = (0..(FS as usize * 10)).map(|_| ((lcg(&mut seed) % 20_000) as f32 / 10_000.0 - 1.0) * 3000.0).collect();
    let ev = decode(&x);
    assert!(ev.iter().all(|e| !matches!(e.event, Event::Call(_) | Event::Voice(_) | Event::Csbk(_))), "{ev:?}");
}

// ------------------------------------------- non-standard LC checksums (R2)

/// A call on slot 1 whose LCs fail their checksum: `infos` are used in order
/// by `headers` voice headers, the embedded LC (when `embedded`) and
/// `terminators` terminators. The EMBs say "in clear" (PI = 0).
pub(crate) fn bad_checksum_call(tx: &mut Tx, infos: &[[u8; 9]], headers: usize, embedded: bool, terminators: usize, frame_base: u64) {
    let mut it = infos.iter().cycle();
    let wrong = |info: &[u8; 9], mask: [u8; 3]| {
        let mut w = rs129_encode(info, mask);
        w[9] ^= 0x5A;
        w[10] ^= 0xA5;
        w[11] ^= 0x3C;
        w
    };
    for _ in 0..headers {
        tx.data(1, 1, &bptc196_encode(&wrong(it.next().unwrap(), RS_MASK_VOICE_HEADER)));
        tx.idle_other();
    }
    let info = *it.next().unwrap();
    let emb = embedded_lc_encode_checksum(&info, (five_bit_checksum(&info) + 7) % 32);
    for bi in 0..6u64 {
        let f = [frame_base + 3 * bi, frame_base + 3 * bi + 1, frame_base + 3 * bi + 2];
        match bi {
            0 => tx.voice(1, f, None, false),
            1..=4 if embedded => {
                let lcss = match bi {
                    1 => 1,
                    4 => 2,
                    _ => 3,
                };
                tx.voice(1, f, Some((lcss, &emb[32 * (bi as usize - 1)..32 * bi as usize])), false);
            }
            _ => tx.voice(1, f, Some((0, &[0u8; 32])), false),
        }
        tx.idle_other();
    }
    for _ in 0..terminators {
        tx.data(1, 2, &bptc196_encode(&wrong(it.next().unwrap(), RS_MASK_TERMINATOR)));
        tx.idle_other();
    }
}

pub(crate) fn lead(tx: &mut Tx) {
    for _ in 0..4 {
        tx.data(1, 9, &bptc196_encode(&[0; 12]));
        tx.idle_other();
    }
}

fn unverified(ev: &[DmrEvent]) -> Vec<(Lc, u32, Privacy)> {
    ev.iter()
        .filter_map(|e| match e.event {
            Event::UnverifiedCall { lc, readings, privacy } => Some((lc, readings, privacy)),
            _ => None,
        })
        .collect()
}

#[test]
fn dmr_nonstandard_checksum_read_three_times_is_unverified() {
    // The LC sets the privacy service option: it must not make the call
    // "encrypted" (the LC is not checksum-valid); the EMBs say clear.
    let info = Lc { protect: false, flco: 0, fid: 0, service_options: 0x40, target: 123456, source: 65432 }.bytes();
    let mut tx = Tx { cc: 5, sym: Vec::new(), n: 0 };
    lead(&mut tx);
    bad_checksum_call(&mut tx, &[info], 2, true, 2, 0x2_0000_0000);
    lead(&mut tx);
    let ev = decode(&tx.modulate(150.0, &mut 21u64.clone()));
    let u = unverified(&ev);
    assert_eq!(u.len(), 1, "{ev:#?}");
    // Two headers, the embedded LC and the first terminator (which ends the call).
    assert_eq!((u[0].0.target, u[0].0.source, u[0].1, u[0].2), (123456, 65432, 4, Privacy::Clear));
    // Never a verified identity, never encrypted.
    assert!(!ev.iter().any(|e| matches!(&e.event, Event::Call(c) if c.lc.is_some() || matches!(c.privacy, Privacy::Declared(_)))));
    // The voice frames are released (EMB says clear).
    assert_eq!(ev.iter().filter(|e| matches!(e.event, Event::Voice(_))).count(), 18);
}

#[test]
fn dmr_nonstandard_checksum_read_twice_is_not_reported() {
    let info = Lc { protect: false, flco: 0, fid: 0, service_options: 0, target: 123456, source: 65432 }.bytes();
    let mut tx = Tx { cc: 5, sym: Vec::new(), n: 0 };
    lead(&mut tx);
    bad_checksum_call(&mut tx, &[info], 1, false, 1, 0x2_0000_0000);
    lead(&mut tx);
    let ev = decode(&tx.modulate(150.0, &mut 22u64.clone()));
    assert!(unverified(&ev).is_empty(), "{ev:#?}");
    assert!(ev.iter().any(|e| e.event == Event::Undecoded { field: Field::VoiceHeader, why: Failure::Crc }));
}

#[test]
fn dmr_random_lc_bits_are_never_reported() {
    let mut seed = 99u64;
    let mut tx = Tx { cc: 5, sym: Vec::new(), n: 0 };
    lead(&mut tx);
    for call in 0..6u64 {
        // Voice LCs (FLCO 0, FID 0) with random identities, different in every field.
        let infos: Vec<[u8; 9]> = (0..5)
            .map(|_| {
                let mut b = [0u8; 9];
                for v in &mut b[2..] {
                    *v = lcg(&mut seed) as u8;
                }
                b
            })
            .collect();
        bad_checksum_call(&mut tx, &infos, 2, true, 2, 0x3_0000_0000 + 0x100 * call);
        lead(&mut tx);
    }
    for noise in [150.0, 300.0] {
        let ev = decode(&tx.modulate(noise, &mut seed.clone()));
        assert!(unverified(&ev).is_empty(), "noise {noise}: {:?}", unverified(&ev));
    }
}
