//! Decoder tests on synthetic IQ (invented cells only).

use super::msg::Kind;
use super::synth::{self, Rng};
use super::*;

fn hex23(s: &str) -> [u8; 23] {
    let mut o = [0x2Bu8; 23];
    for (i, o) in o.iter_mut().enumerate().take(s.len() / 2) {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
    }
    o
}

const SI3_SEPARATE: &str = "49061b5ba022f210303950020a2845466800002eb32b2b";
const SI3_COMBINED: &str = "49061bfde8003121000741000028f37fea04002b2b2b2b";
const SI1: &str = "550619000000000000002000000000000800106800002b";
/// Paging request type 1 with an IMSI whose digits are 2 2 2 0 1 9 8 7 6 5 4 3 2 1 0
/// (invented) and a temporary identity DE AD BE EF.
const PAGING_IMSI: &str = "4106210008292210896745230117 05f4deadbeef";
/// A block that a shared timeslot 0 carries for one phone: never to be read.
const PRIVATE: &str = "01030141505249564154452d4e4f542d544f2d42452d52";

fn paging_imsi() -> [u8; 23] {
    hex23(&PAGING_IMSI.replace(' ', ""))
}

/// Cell for the tests: SI 3 (or SI 1 when `si3_from` is later), paging on CCCH.
struct Cell {
    bsic: u8,
    si3: &'static str,
    si3_from: u32,
    private_from_22: bool,
}

impl Cell {
    fn block(&self, start: u32, b: u32) -> Option<[u8; 23]> {
        if b == 2 {
            return Some(if start >= self.si3_from && (start / 51).is_multiple_of(2) { hex23(self.si3) } else { hex23(SI1) });
        }
        if b >= 22 && self.private_from_22 {
            return Some(hex23(PRIVATE));
        }
        Some(match (start / 51 + b) % 3 {
            0 => paging_imsi(),
            1 => hex23("1506210001f0"),
            _ => hex23("2d063f0041e046a8383501002b"),
        })
    }

    fn bits(&self, fn0: u32, frames: u32, rng: &mut Rng) -> Vec<u8> {
        let mut v = Vec::with_capacity(frames as usize * 1250);
        for k in 0..frames {
            let f = (fn0 + k) % FN_MODULUS;
            let ts0 = synth::cell_frame(f, self.bsic, &|s, b| self.block(s, b));
            v.extend(synth::frame_bits(&ts0, rng));
        }
        v
    }
}

fn decode(iq: &[i8], rate: f64, centre: f64, offset: f64, chunk: usize) -> (Vec<GsmEvent>, GsmDecoder) {
    let mut d = GsmDecoder::new(GsmConfig::new(rate, centre, offset));
    let mut out = Vec::new();
    for c in iq.chunks(2 * chunk) {
        d.process_iq(c, &mut out);
    }
    d.flush(&mut out);
    (out, d)
}

fn blocks(ev: &[GsmEvent]) -> Vec<&GsmBlock> {
    ev.iter()
        .filter_map(|e| match e {
            GsmEvent::Block(b) => Some(b),
            _ => None,
        })
        .collect()
}

/// IQ of a cell at `centre + offset` (raster carrier), `ppm` receiver error.
#[allow(clippy::too_many_arguments)]
fn cell_iq(cell: &Cell, fn0: u32, frames: u32, rate: f64, carrier: f64, centre: f64, ppm: f64, snr_noise: f64, seed: u64) -> Vec<i8> {
    let mut rng = Rng(seed);
    let bits = cell.bits(fn0, frames, &mut rng);
    let off = carrier - centre - ppm * 1e-6 * carrier;
    synth::modulate(&bits, rate, off, ppm, 40.0, snr_noise, &mut rng)
}

#[test]
fn reads_blocks_at_2_and_8_msps_with_clock_error() {
    let cell = Cell { bsic: 23, si3: SI3_SEPARATE, si3_from: 0, private_from_22: false };
    for &(rate, centre, ppm) in &[(2e6, 949.5e6, 7.5), (8e6, 951.0e6, -12.0)] {
        let fn0 = 1_000_000;
        let iq = cell_iq(&cell, fn0, 240, rate, 949.0e6, centre, ppm, 2.0, 7);
        let (ev, d) = decode(&iq, rate, centre, 949.0e6 - centre, 262144);
        let b = blocks(&ev);
        assert!(ev.iter().any(|e| matches!(e, GsmEvent::State { state: State::Locked, .. })), "{rate}: no lock");
        assert!(b.len() >= 15, "{rate}: {} blocks", b.len());
        for x in &b {
            let t3 = x.fn_ % 51;
            assert!(BLOCK_STARTS.contains(&(t3 as u64)), "{rate}: block at {t3}");
            let start = x.fn_;
            let want = cell.block(start, t3).unwrap();
            assert_eq!(x.kind, msg::classify(&want), "{rate}: fn {}", x.fn_);
            if x.kind.is_system_information() {
                assert_eq!(x.octets, Some(want));
            } else {
                assert_eq!(x.octets, None);
            }
        }
        let si3 = d.info().si3.as_ref().expect("SI 3");
        assert_eq!(si3.value.cell_id, 0x5ba0);
        assert_eq!(d.info().sync.as_ref().unwrap().value.0, 23);
        let st = d.stats();
        assert_eq!(st.blocks_valid, st.blocks_read, "{rate}");
        let ppm_read = d.receiver_ppm().unwrap();
        assert!((ppm_read - ppm).abs() < 0.3, "{rate}: {ppm_read} ppm");
    }
}

#[test]
fn chunk_size_does_not_matter() {
    let cell = Cell { bsic: 23, si3: SI3_SEPARATE, si3_from: 0, private_from_22: false };
    let iq = cell_iq(&cell, 500_000, 220, 2e6, 949.0e6, 949.5e6, 7.5, 6.0, 3);
    let (a, _) = decode(&iq, 2e6, 949.5e6, -500e3, 262144);
    let (b, _) = decode(&iq, 2e6, 949.5e6, -500e3, 100000);
    let (c, _) = decode(&iq, 2e6, 949.5e6, -500e3, 4096);
    assert!(blocks(&a).len() > 10);
    assert_eq!(a, b);
    assert_eq!(a, c);
}

#[test]
fn shared_timeslot_and_si3_rules() {
    // Shared timeslot 0: the blocks at 22-49 are never read (they are valid blocks).
    let cell = Cell { bsic: 51, si3: SI3_COMBINED, si3_from: 0, private_from_22: true };
    let iq = cell_iq(&cell, 1_234_000, 260, 2e6, 949.6e6, 949.5e6, 7.5, 2.0, 11);
    let (ev, d) = decode(&iq, 2e6, 949.5e6, 100e3, 262144);
    let b = blocks(&ev);
    assert!(b.len() > 10);
    assert!(b.iter().all(|x| x.fn_ % 51 <= 16), "a block of 22-49 was read");
    assert!(d.info().si3.as_ref().unwrap().value.control.combined());
    let all = format!("{ev:?} {:?}", d.info());
    assert!(!all.contains("PRIVATE") && !all.contains("41505249"));
    // Separate CCCH, SI 3 only later: no block at 22-49 before SI 3 has been read.
    let cell = Cell { bsic: 23, si3: SI3_SEPARATE, si3_from: 1_000_000 + 51 * 2, private_from_22: false };
    let iq = cell_iq(&cell, 1_000_000, 200, 2e6, 949.0e6, 949.5e6, 7.5, 2.0, 12);
    let (ev, _) = decode(&iq, 2e6, 949.5e6, -500e3, 262144);
    let b = blocks(&ev);
    let first_si3 = b.iter().find(|x| x.kind == Kind::Si3).expect("SI 3 read").fn_;
    assert!(b.iter().filter(|x| x.fn_ < first_si3).all(|x| x.fn_ % 51 <= 16));
    assert!(b.iter().any(|x| x.fn_ > first_si3 && x.fn_ % 51 >= 22), "CCCH 22-49 read after SI 3");
}

#[test]
fn frame_number_wrap() {
    let cell = Cell { bsic: 23, si3: SI3_SEPARATE, si3_from: 0, private_from_22: false };
    let fn0 = FN_MODULUS - 80;
    let iq = cell_iq(&cell, fn0, 180, 2e6, 949.0e6, 949.5e6, 7.5, 2.0, 5);
    let (ev, d) = decode(&iq, 2e6, 949.5e6, -500e3, 262144);
    let b = blocks(&ev);
    assert!(b.iter().any(|x| x.fn_ > FN_MODULUS - 60));
    assert!(b.iter().filter(|x| x.fn_ < 100).count() >= 10, "blocks after the wrap");
    assert!(!ev.iter().any(|e| matches!(e, GsmEvent::State { state: State::Lost, .. })));
    assert_eq!(d.stats().fn_inconsistent, 0);
    for x in &b {
        let want = cell.block(x.fn_, x.fn_ % 51).unwrap();
        assert_eq!(x.kind, msg::classify(&want));
    }
}

#[test]
fn paging_identities_never_leave_the_decoder() {
    let cell = Cell { bsic: 23, si3: SI3_SEPARATE, si3_from: 0, private_from_22: false };
    let iq = cell_iq(&cell, 2_000_000, 120, 2e6, 949.0e6, 949.5e6, 7.5, 2.0, 9);
    let (ev, d) = decode(&iq, 2e6, 949.5e6, -500e3, 262144);
    let b = blocks(&ev);
    let pagings: Vec<_> = b.iter().filter(|x| x.kind == Kind::Paging1 && x.ids.imsi == 1).collect();
    assert!(!pagings.is_empty());
    assert_eq!(pagings[0].ids.tmsi, 1);
    // Direct parse too.
    let c = msg::paging_counts(&paging_imsi()).unwrap();
    let mut text = format!("{ev:?}\n{:?}\n{:?}\n{c:?}\n{}", d.info(), d.stats(), c.label());
    for x in &b {
        text += &x.line();
        text += "\n";
    }
    let digits = ["222019876543210", "2220198765", "9876543210", "deadbeef", "DEADBEEF", "DE AD BE EF", "3735928559", "292210896745", "222, 0, 1, 9"];
    for d in digits {
        assert!(!text.contains(d), "{d} found");
    }
}

#[test]
fn noise_and_random_input_find_nothing_and_never_panic() {
    let mut rng = Rng(4242);
    for &rate in &[2e6, 20e6] {
        let n = (rate * 0.6) as usize;
        let iq: Vec<i8> = (0..2 * n).map(|_| (rng.gauss().0 * 10.0).round().clamp(-128.0, 127.0) as i8).collect();
        let mut d = GsmDecoder::new(GsmConfig::new(rate, 950e6, 300e3));
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < iq.len() {
            let len = (rng.next_u64() % 70000) as usize + 1;
            let end = (pos + len).min(iq.len());
            d.process_iq(&iq[pos..end], &mut out);
            pos = end;
        }
        assert!(blocks(&out).is_empty());
        assert!(!out.iter().any(|e| matches!(e, GsmEvent::State { state: State::Locked, .. })));
    }
    // Saturated and constant input, odd lengths.
    let mut d = GsmDecoder::new(GsmConfig::new(2e6, 950e6, 0.0));
    let mut out = Vec::new();
    d.process_iq(&[127i8; 100_001], &mut out);
    d.process_iq(&[-128i8; 3], &mut out);
    d.process(&[Complex32::new(5.0, -7.0); 50_000], &mut out);
    assert!(blocks(&out).is_empty());
}

#[test]
fn channel_numbers_and_power() {
    assert_eq!(arfcn_of(949.0e6), Some(70));
    assert_eq!(arfcn_of(935.0e6), Some(0));
    assert_eq!(arfcn_of(925.0e6), Some(974));
    assert_eq!(arfcn_of(921.2e6), Some(955));
    assert_eq!(arfcn_of(1822.8e6), Some(600));
    assert_eq!(arfcn_of(1805.2e6), Some(512));
    assert_eq!(arfcn_of(1879.8e6), Some(885));
    assert_eq!(arfcn_of(800e6), None);
    assert_eq!(freq_of(974), Some(925.0e6));
    assert_eq!(freq_of(600).map(|f| (f / 1e5).round()), Some(18228.0));
    assert_eq!(channel_text(300), "channel 300");
    assert_eq!(raster(949.07e6), 949.0e6);
    assert_eq!(max_power_dbm(5, false), 33);
    assert_eq!(max_power_dbm(1, false), 39);
    assert_eq!(max_power_dbm(25, false), 5);
    assert_eq!(max_power_dbm(0, true), 30);
    assert_eq!(max_power_dbm(29, true), 36);
    assert_eq!(rxlev_dbm(6), -104);
    assert_eq!(operator_name(222, 10), Some("Vodafone"));
    assert_eq!(country_name(1), Some("test network"));
}

/// Stream times of the lock events.
fn locked_times(ev: &[GsmEvent]) -> Vec<f64> {
    ev.iter()
        .filter_map(|e| match e {
            GsmEvent::State { time, state: State::Locked } => Some(*time),
            _ => None,
        })
        .collect()
}

#[test]
fn gap_in_the_stream_resyncs_and_keeps_what_was_read() {
    let cell = Cell { bsic: 23, si3: SI3_SEPARATE, si3_from: 0, private_from_22: false };
    let rate = 2e6;
    let iq = cell_iq(&cell, 1_000_000, 330, rate, 949.0e6, 949.5e6, 7.5, 2.0, 21);
    let mut d = GsmDecoder::new(GsmConfig::new(rate, 949.5e6, -500e3));
    let mut ev = Vec::new();
    // About 0.7 s: locked, SI 3 read.
    let cut = 2 * (0.7 * rate) as usize;
    for c in iq[..cut].chunks(2 * 65536) {
        d.process_iq(c, &mut ev);
    }
    assert_eq!(d.state(), State::Locked);
    let si3 = d.info().si3.clone().expect("SI 3 read before the gap");
    // 30 ms lost.
    let skip = 2 * (0.03 * rate) as usize;
    let n_before = ev.len();
    d.resync(&mut ev);
    assert_eq!(d.state(), State::Searching);
    assert_eq!(d.info().si3.as_ref(), Some(&si3), "kept at the gap");
    let t_gap = match ev[n_before..].first() {
        Some(GsmEvent::State { time, state: State::Lost }) => *time,
        other => panic!("lost at the gap, got {other:?}"),
    };
    for c in iq[cut + skip..].chunks(2 * 65536) {
        d.process_iq(c, &mut ev);
    }
    let relock = locked_times(&ev[n_before..]);
    assert!(!relock.is_empty(), "locked again");
    assert!(relock[0] - t_gap < 0.5, "locked again {} s after the gap", relock[0] - t_gap);
    assert!(d.info().si3.is_some());
    assert_eq!(d.forgotten(), 0);
    // Every block reported is the one sent (a failed check is never reported).
    for x in blocks(&ev) {
        let want = cell.block(x.fn_, x.fn_ % 51).unwrap();
        assert_eq!(x.kind, msg::classify(&want), "fn {}", x.fn_);
        if x.kind.is_system_information() {
            assert_eq!(x.octets, Some(want));
        }
    }
    let st = d.stats();
    assert!(st.blocks_valid > 0);
}

/// SI 3 of cell A with another cell identity (invented).
const SI3_OTHER_CELL: &str = "49061b123422f210303950020a2845466800002eb32b2b";

#[test]
fn another_cell_on_the_carrier_is_read_from_scratch() {
    let rate = 2e6;
    // (1) Another colour code after a hole in the stream.
    let a = Cell { bsic: 23, si3: SI3_SEPARATE, si3_from: 0, private_from_22: false };
    let c = Cell { bsic: 51, si3: SI3_COMBINED, si3_from: 0, private_from_22: false };
    let iq_a = cell_iq(&a, 1_000_000, 160, rate, 949.0e6, 949.5e6, 7.5, 2.0, 31);
    let iq_c = cell_iq(&c, 1_500_000, 220, rate, 949.0e6, 949.5e6, 7.5, 2.0, 32);
    let mut d = GsmDecoder::new(GsmConfig::new(rate, 949.5e6, -500e3));
    let mut ev = Vec::new();
    d.process_iq(&iq_a, &mut ev);
    assert_eq!(d.info().sync.as_ref().unwrap().value.0, 23);
    assert!(d.info().si3.is_some() || !d.info().kinds.is_empty(), "something read of cell A");
    d.resync(&mut ev);
    let n0 = ev.len();
    d.process_iq(&iq_c, &mut ev);
    assert_eq!(d.forgotten(), 1);
    let info = d.info();
    assert_eq!(info.sync.as_ref().unwrap().value.0, 51);
    if let Some(s) = &info.si3 {
        assert_eq!(s.value.cell_id, 65000, "only cell C's SI 3");
    }
    let after: u64 = blocks(&ev[n0..]).len() as u64;
    assert_eq!(info.kinds.values().sum::<u64>(), after, "only cell C's blocks are counted");
    // (2) Same colour code, another cell identity in SI 3, no hole.
    let b = Cell { bsic: 23, si3: SI3_OTHER_CELL, si3_from: 0, private_from_22: false };
    let mut rng = Rng(41);
    let mut bits = a.bits(1_000_000, 200, &mut rng);
    bits.extend(b.bits(1_000_200, 200, &mut rng));
    let off = 949.0e6 - 949.5e6 - 7.5e-6 * 949.0e6;
    let iq = synth::modulate(&bits, rate, off, 7.5, 40.0, 2.0, &mut rng);
    let mut d = GsmDecoder::new(GsmConfig::new(rate, 949.5e6, -500e3));
    let mut ev = Vec::new();
    d.process_iq(&iq[..2 * (0.9 * rate) as usize], &mut ev);
    assert_eq!(d.info().si3.as_ref().map(|s| s.value.cell_id), Some(0x5ba0));
    assert_eq!(d.forgotten(), 0);
    d.process_iq(&iq[2 * (0.9 * rate) as usize..], &mut ev);
    assert_eq!(d.forgotten(), 1);
    assert_eq!(d.info().si3.as_ref().map(|s| s.value.cell_id), Some(0x1234));
    assert!(d.info().sync.is_some(), "the lock is kept");
    assert!(!ev.iter().any(|e| matches!(e, GsmEvent::State { state: State::Lost, .. })));
}

/// SI 4 of cell A with the public message channel on SDCCH/8 sub-channel 2,
/// timeslot 2, training sequence 5, channel 70 (invented area).
const SI4_CB_TS2: &str = "41061c22f2103039454668000064 52a046";

/// 7-bit text padded with CR, packed (TS 23.038 6.1.2.2), 82 octets.
fn pack_page(text: &[u8]) -> Vec<u8> {
    let mut s = text.to_vec();
    s.resize(93, 0x0D);
    let mut out = vec![0u8; 82];
    for (i, &c) in s.iter().enumerate() {
        for b in 0..7 {
            if c >> b & 1 == 1 {
                let k = i * 7 + b;
                out[k / 8] |= 1 << (k % 8);
            }
        }
    }
    out
}

/// The four blocks of a page (identifier 4370, code 7, update 1, Italian).
fn cb_page_blocks(page: u8, total: u8, text: &[u8]) -> [[u8; 23]; 4] {
    let mut p = vec![0x00, 0x71, 0x11, 0x12, 0x02, (page << 4) | total];
    p.extend(pack_page(text));
    std::array::from_fn(|k| {
        let mut o = [0u8; 23];
        o[0] = 0x20 | k as u8;
        o[1..].copy_from_slice(&p[22 * k..22 * k + 22]);
        o
    })
}

/// Cell A with SI 3 / SI 4 alternating, and on timeslot 2 a message of two
/// pages (page 1 on the basic channel, page 2 on the extended one); every
/// other burst of timeslot 2 carries a phone's block with a marker.
fn cb_cell_iq(fn0: u32, frames: u32, seed: u64) -> Vec<i8> {
    let mut rng = Rng(seed);
    let p1 = cb_page_blocks(1, 2, b"Etere test: ");
    let p2 = cb_page_blocks(2, 2, b"second page.");
    let private = hex23(PRIVATE);
    let mut bits = Vec::with_capacity(frames as usize * 1250);
    for k in 0..frames {
        let f = (fn0 + k) % FN_MODULUS;
        let ts0 = synth::cell_frame(f, 23, &|s, b| {
            Some(match b {
                2 if (s / 51).is_multiple_of(2) => hex23(SI3_SEPARATE),
                2 => hex23(&SI4_CB_TS2.replace(' ', "")),
                _ => hex23("1506210001f0"),
            })
        });
        let mut fb = synth::frame_bits(&ts0, &mut rng);
        let t3 = f % 51;
        if (8..12).contains(&t3) {
            let tb = (f / 51) % 8;
            let o = match tb {
                0..=3 => p1[tb as usize],
                _ => p2[tb as usize - 4],
            };
            synth::put_block_burst(&mut fb, 2, &o, (t3 - 8) as usize, 5);
        } else {
            synth::put_block_burst(&mut fb, 2, &private, (t3 % 4) as usize, 5);
        }
        bits.extend(fb);
    }
    let off = 949.0e6 - 949.5e6 - 7.5e-6 * 949.0e6;
    synth::modulate(&bits, 2e6, off, 7.5, 40.0, 2.0, &mut rng)
}

fn cb_events(ev: &[GsmEvent]) -> (Vec<&cb::CbBlock>, Vec<&cb::CbPage>, Vec<&cb::CbListed>) {
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    for e in ev {
        match e {
            GsmEvent::CbBlock(b) => out.0.push(b),
            GsmEvent::CbPage(p) => out.1.push(p),
            GsmEvent::CbListed(l) => out.2.push(l),
            _ => {}
        }
    }
    out
}

#[test]
fn public_message_on_timeslot_2() {
    // Two multiframes before an 8-multiframe cycle starts: SI 3 and SI 4 read.
    let fn0 = 51 * 8 * 300 - 102;
    let frames = 102 + 2 * 408;
    let iq = cb_cell_iq(fn0, frames, 77);
    let (ev, d) = decode(&iq, 2e6, 949.5e6, -500e3, 262144);
    assert_eq!(d.cb_channel(), cb::CbChannel::Read { timeslot: 2, tsc: 5, first: 8 });
    let (blocks, pages, listed) = cb_events(&ev);
    // Only frames 8..11 of timeslot 2 were ever demodulated: every block read
    // is the channel's, none is a phone's block.
    assert!(blocks.len() >= 14, "{} channel blocks", blocks.len());
    assert!(blocks.iter().all(|b| b.fn_ % 51 == 8 && b.kind != cb::CbKind::Other));
    let st = d.stats();
    assert_eq!(st.cb_valid, blocks.len() as u64);
    assert!(st.cb_read <= 17, "one block in each multiframe: {}", st.cb_read);
    assert_eq!(st.cb_other, 0);
    assert_eq!(pages.len() as u64 % 2, 0);
    assert!(pages.len() >= 2);
    assert_eq!((pages[0].page, pages[0].total, pages[0].id, pages[0].code, pages[0].update, pages[0].chan), (1, 2, 4370, 7, 1, cb::CbChan::Basic));
    assert_eq!((pages[1].page, pages[1].chan), (2, cb::CbChan::Ext));
    assert_eq!(listed.len(), 1);
    let m = d.info().cb.listed();
    assert_eq!(m.len(), 1);
    assert_eq!(m[0].text.text, "Etere test: second page.");
    assert_eq!((m[0].text.language.as_str(), m[0].heard()), ("Italian", pages.len() as u32 / 2));
    // Timeslot 0 is read as before.
    assert!(d.info().si3.is_some() && d.info().si4.is_some());
    let all = format!("{ev:?} {:?}", d.info());
    assert!(!all.contains("PRIVATE") && !all.contains("41505249") && !all.contains("80, 82, 73, 86"));
    // The same with another cutting of the input.
    let (ev2, _) = decode(&iq, 2e6, 949.5e6, -500e3, 4096);
    assert_eq!(ev, ev2);
}

#[test]
fn public_messages_gap_clear_and_other_cell() {
    let fn0 = 51 * 8 * 300 - 102;
    let iq = cb_cell_iq(fn0, 102 + 408 + 150, 78);
    let rate = 2e6;
    let mut d = GsmDecoder::new(GsmConfig::new(rate, 949.5e6, -500e3));
    let mut ev = Vec::new();
    // One cycle: the message is listed; then the first two blocks of the next page.
    let cut = 2 * ((102 + 408 + 51 + 30) as f64 * 1250.0 / SYMBOL_RATE * rate * (1.0 + 7.5e-6)) as usize;
    d.process_iq(&iq[..cut], &mut ev);
    assert_eq!(d.info().cb.listed().len(), 1);
    assert!(d.cb_asm.partial[0].is_some(), "a page being collected");
    // A gap: the page being collected goes, the stored message stays.
    d.resync(&mut ev);
    assert!(d.cb_asm.partial.iter().all(Option::is_none));
    assert_eq!(d.info().cb.listed().len(), 1);
    // Clear forgets the messages.
    d.clear();
    assert!(d.info().cb.messages.is_empty() && d.info().cb.first_valid.is_none());
    // Another cell (other colour code at lock): forgotten too.
    let mut d = GsmDecoder::new(GsmConfig::new(rate, 949.5e6, -500e3));
    d.process_iq(&iq[..cut], &mut ev);
    assert_eq!(d.info().cb.listed().len(), 1);
    d.forget_other_cell();
    assert!(d.info().cb.messages.is_empty());
    assert_eq!(d.cb_channel(), cb::CbChannel::NotAnnounced);
}
