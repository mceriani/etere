use super::synth::{symbols, wave, Sent};
use super::*;

/// Repeatable noise.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn noise(&mut self) -> Complex32 {
        let r = (-2.0 * (1.0 - self.next()).ln()).sqrt();
        Complex32::from_polar(r as f32, (2.0 * std::f64::consts::PI * self.next()) as f32)
    }

    fn octets(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() * 256.0) as u8).collect()
    }
}

const FS: f64 = 500e3;

/// Packets (start s, slice Hz, S/N in the bandwidth) in noise of unit
/// power per component.
fn scene(rng: &mut Rng, seconds: f64, packets: &[(f64, f64, f64, &Sent, &[u8])]) -> Vec<Complex32> {
    let mut x: Vec<Complex32> = (0..(seconds * FS) as usize).map(|_| rng.noise()).collect();
    for (at, hz, snr, s, p) in packets {
        let a = (2.0 * s.bw / FS * 10f64.powf(snr / 10.0)).sqrt() as f32;
        let i0 = (at * FS) as usize;
        for (i, z) in wave(p, s, FS).into_iter().enumerate() {
            let ph = (2.0 * std::f64::consts::PI * (hz * (i0 + i) as f64 / FS).fract()) as f32;
            x[i0 + i] += z * Complex32::from_polar(a, ph);
        }
    }
    x
}

fn run(x: &[Complex32], channels: &[Channel]) -> (Vec<Packet>, LoraReceiver) {
    let mut r = LoraReceiver::new(FS, 433.8375e6, channels, Some(-62.5e3));
    let mut out = Vec::new();
    for c in x.chunks(12_345) {
        r.process(c, &mut out);
    }
    r.flush(&mut out);
    (out, r)
}

const A: Channel = Channel { hz: 433.775e6, bw: 125e3 };
const B: Channel = Channel { hz: 433.9e6, bw: 125e3 };

/// Symbols of a packet built by hand from the format: SF7, 4/5, one octet.
#[test]
fn symbols_by_hand() {
    // Length 1, rate 1, CRC: nibbles 0 1 3, checksum: c4 = 0; c3 = b1..b3
    // of 1 (0) ^ c0 (1) = 1; c2 = b0 (1) ^ c1 (1) = 0; c1 = b0 ^ c1 ^ c0 =
    // 1; c0 = c1 ^ c0 = 0: 0, 1010.
    assert_eq!(code::header_sum(0, 1, 3), 0b01010);
    let s = symbols(&[0x5A], &Sent::default());
    // First block: 5 rows, nibbles 0 1 3 0 A as code words 4/8. The first
    // symbol has bit 0 of each: row (i - j - 1) mod 5 for j = 0..5: rows 4 3
    // 2 1 0: 0 0 1 1 0 = 6; out of the Gray code 4; times 4, plus 1.
    assert_eq!(s[0], 17);
    // 8 header symbols, one block of 7 nibbles at 5 symbols.
    assert_eq!(s.len(), 13);
    assert_eq!(code::WHITE[..4], [0xFF, 0xFE, 0xFC, 0xF8]);
}

#[test]
fn every_code_word_corrects() {
    for cr in 1..=4 {
        for n in 0..16u8 {
            for bad in 0..4 + cr {
                // One symbol's evidence weakly wrong.
                let c = code::codeword(n, cr);
                let soft: Vec<[f32; 12]> = (0..4 + cr)
                    .map(|i| {
                        let v = if (c >> i) & 1 == 1 { 1.0 } else { -1.0 };
                        [if i == bad { -0.4 * v } else { v }; 12]
                    })
                    .collect();
                let mut out = Vec::new();
                code::block(&soft, 7, cr, &mut out);
                assert_eq!(out, [n; 7], "rate {cr}, nibble {n}, symbol {bad}");
            }
        }
    }
}

#[test]
fn round_trip_of_every_kind() {
    let mut rng = Rng(77);
    for sf in 7..=12 {
        for cr in 1..=4 {
            let p = rng.octets(9 + 5 * cr);
            let s = Sent { sf, cr, sync: 0x34, offset_hz: 9_000.0 - 1_500.0 * sf as f64 * cr as f64 / 2.0, ..Default::default() };
            let s = Sent { ppm: s.offset_hz / 433.775, ..s };
            let len = wave(&p, &s, FS).len() as f64 / FS;
            let x = scene(&mut rng, len + 0.3, &[(0.05, -62.5e3, 0.0, &s, &p)]);
            let (out, r) = run(&x, &[A, B]);
            assert_eq!(out.len(), 1, "SF{sf} 4/{}: {:?}", 4 + cr, r.stats);
            let q = &out[0];
            assert_eq!((q.octets.as_slice(), q.sf as usize, q.cr as usize, q.sync, q.channel), (p.as_slice(), sf, cr, 0x34, A));
            assert!((q.offset_hz - s.offset_hz).abs() < 80.0 && q.snr_db.abs() < 2.0 && (q.time_s - 0.05).abs() < 0.004 * (1 << (sf - 7)) as f64, "{q:?} {s:?}");
            assert_eq!(r.heard.len(), 1);
        }
    }
}

#[test]
fn large_offsets_and_long_packets() {
    let mut rng = Rng(5);
    let p = rng.octets(200);
    for (sf, offset_hz, ppm) in [(9, 30_000.0, 0.0), (9, -30_000.0, 0.0), (12, 6_000.0, 18.0), (7, -3_000.0, 9.0), (7, -3_000.0, -7.0)] {
        // The clock error of the last two is not the one the offset says.
        let ppm = if ppm == 0.0 { offset_hz / 433.775 } else { ppm };
        let s = Sent { sf, offset_hz, ppm, ..Default::default() };
        let len = wave(&p, &s, FS).len() as f64 / FS;
        let x = scene(&mut rng, len + 0.2, &[(0.05, -62.5e3, -4.0, &s, &p)]);
        let (out, r) = run(&x, &[A]);
        assert!(out.len() == 1 && out[0].octets == p, "SF{sf} {offset_hz}: {:?}", r.stats);
    }
}

#[test]
fn damaged_packets_never_come_out() {
    let mut rng = Rng(3);
    let p = rng.octets(20);
    for (k, s) in [Sent { break_crc: true, ..Default::default() }, Sent { break_header: true, ..Default::default() }, Sent { crc: false, ..Default::default() }].iter().enumerate() {
        let x = scene(&mut rng, 0.3, &[(0.05, -62.5e3, 6.0, s, &p)]);
        let (out, r) = run(&x, &[A]);
        assert!(out.is_empty());
        assert_eq!((r.stats.bad_crc, r.stats.headers, r.stats.no_crc), [(1, 1, 0), (0, 0, 0), (0, 1, 1)][k]);
    }
}

/// Two spreading factors at once, two close packets, and the edge of a
/// strong neighbour that must not come out twice.
#[test]
fn together() {
    let mut rng = Rng(9);
    let v: Vec<Vec<u8>> = (0..4).map(|_| rng.octets(20)).collect();
    let (s12, s9, s7) = (Sent { sf: 12, ..Default::default() }, Sent { sf: 9, ..Default::default() }, Sent::default());
    let x = scene(&mut rng, 1.8, &[(0.05, -62.5e3, 12.0, &s12, &v[0]), (0.9, -62.5e3, 6.0, &s9, &v[1]), (1.5, 62.5e3, 3.0, &s7, &v[2]), (1.565, 62.5e3, 3.0, &s7, &v[3])]);
    let (out, r) = run(&x, &[A, B]);
    let mut got: Vec<_> = out.iter().map(|p| (p.octets.clone(), p.channel.hz)).collect();
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut want: Vec<_> = v.iter().cloned().zip([A.hz, A.hz, B.hz, B.hz]).collect();
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(got, want, "{:?}", r.stats);
}

/// A packet far below the noise with the receiver's spike 25 dB above it
/// in the middle of the channel.
#[test]
fn under_the_spike() {
    let mut rng = Rng(31);
    let p = rng.octets(12);
    let s = Sent { sf: 10, offset_hz: 700.0, ..Default::default() };
    let mut x = scene(&mut rng, 1.0, &[(0.3, -62.5e3, -13.0, &s, &p)]);
    let a = (2.0 * 125e3 / FS * 10f64.powf(2.5)).sqrt() as f32;
    for (i, z) in x.iter_mut().enumerate() {
        *z += Complex32::from_polar(a, (2.0 * std::f64::consts::PI * (-62.5e3 * i as f64 / FS).fract()) as f32);
    }
    let (out, r) = run(&x, &[A]);
    assert!(out.len() == 1 && out[0].octets == p && (out[0].snr_db + 13.0).abs() < 2.0, "{out:?} {:?}", r.stats);
}

/// 30 s of noise on two channels: almost no preamble, no header.
#[test]
fn noise_gives_nothing() {
    let mut rng = Rng(21);
    let x = scene(&mut rng, 30.0, &[]);
    let (out, r) = run(&x, &[A, B]);
    assert!(out.is_empty() && r.heard.is_empty() && r.stats.leads < 10 && r.stats.aligned == 0, "{:?}", r.stats);
    assert!(r.memory_bytes() < 4_000_000, "{}", r.memory_bytes());
}

/// Packets read out of 40 at each S/N above the demodulation limit
/// (`cargo test --release lora_table -- --ignored --nocapture`).
#[test]
#[ignore]
fn lora_table() {
    let mut rng = Rng(1234);
    for sf in 7..=12usize {
        let limit = -7.5 - 2.5 * (sf - 7) as f64;
        for over in [2.5, 1.0, 0.0, -1.0, -2.0] {
            let mut ok = 0;
            let mut st = Stats::default();
            for _ in 0..40 {
                let p = rng.octets(20);
                let s = Sent { sf, offset_hz: 8_000.0 * (rng.next() - 0.5), ..Default::default() };
                let s = Sent { ppm: s.offset_hz / 433.775, ..s };
                let len = wave(&p, &s, FS).len() as f64 / FS;
                let at = 0.05 + 0.01 * rng.next();
                let x = scene(&mut rng, len + 0.1, &[(at, -62.5e3, limit + over, &s, &p)]);
                let (out, r) = run(&x, &[A]);
                ok += (out.len() == 1 && out[0].octets == p) as u32;
                st.leads += r.stats.leads.min(1);
                st.aligned += r.stats.aligned.min(1);
                st.headers += r.stats.headers;
            }
            println!("SF{sf} {over:+.1} dB: {ok}/40 (found {}, aligned {}, headers {})", st.leads, st.aligned, st.headers);
        }
    }
}
