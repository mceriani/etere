//! The synthetic transmitter (tests and screenshots: it writes samples,
//! nothing goes on the air). Built from the norms: FIBs and FIGs (EN 300 401
//! clauses 5.2, 6, 8), energy dispersal, convolutional coding, time
//! interleaving, the CIF, D-QPSK OFDM of mode I; DAB+ super-frames (TS 102
//! 563) with silent AAC units carrying the station text in the PAD, and for
//! one station its tags and pictures.
//!
//! The invented scene: ensemble E0FF "EXAMPLE DAB" with eight services.

use super::coding::{conv_encode, crc16, prbs, puncture, unpack, Interleaver, Profile, Rs};
use super::fig::{Protection, UEP_TABLE};
use super::ofdm::{freq_map, prs, FS, GUARD, K, SYMBOLS, SYMBOL_BITS, TNULL, TU};
use super::superframe::{self, AudioParams};
use crate::gsm::synth::Rng;
use crate::picture::Picture;
use crate::resample::Resampler;
use num_complex::{Complex32, Complex64};
use rustfft::FftPlanner;

/// A text a station sends from `from_s` on: character set and bytes.
#[derive(Clone, Debug)]
pub struct Text {
    pub from_s: f64,
    pub charset: u8,
    pub bytes: Vec<u8>,
}

/// One service of the scene.
#[derive(Clone, Debug)]
pub struct Service {
    pub label: &'static str,
    pub sid: u32,
    pub long: bool,
    /// ASCTy 63 (DAB+), 0 (DAB), or None for a packet data service.
    pub ascty: Option<u8>,
    pub subch: u8,
    pub start: u16,
    pub size: u16,
    pub kbps: u16,
    pub prot: Protection,
    pub pty: Option<u8>,
    pub params: Option<AudioParams>,
    pub texts: Vec<Text>,
    /// It sends pictures ([`slide`]) and tags with its text.
    pub slides: bool,
}

pub const ENSEMBLE_ID: u16 = 0xE0FF;
pub const ENSEMBLE_LABEL: &str = "EXAMPLE DAB";

const fn eep_a(level: u8) -> Protection {
    Protection::Eep { b: false, level }
}

fn hev2() -> Option<AudioParams> {
    Some(AudioParams { dac48: true, sbr: true, stereo: false, ps: true, mpeg_surround: 0 })
}

/// The invented scene of the brief.
pub fn scene() -> Vec<Service> {
    let ascii = |from_s: f64, s: &str| Text { from_s, charset: 0, bytes: s.bytes().collect() };
    vec![
        Service {
            label: "Radio Alfa",
            sid: 0xE001,
            long: false,
            ascty: Some(63),
            subch: 1,
            start: 0,
            size: 36,
            kbps: 48,
            prot: eep_a(3),
            pty: Some(10),
            params: hev2(),
            // "Citta' e' gia' qui" with the accents of EBU Latin (0x81, 0x83).
            texts: vec![Text { from_s: 0.0, charset: 0, bytes: vec![b'C', b'i', b't', b't', 0x81, b' ', 0x83, b' ', b'g', b'i', 0x81, b' ', b'q', b'u', b'i'] }],
            slides: false,
        },
        Service {
            label: "Radio Bravo News",
            sid: 0xE002,
            long: false,
            ascty: Some(63),
            subch: 2,
            start: 36,
            size: 24,
            kbps: 48,
            prot: eep_a(4),
            pty: Some(1),
            params: hev2(),
            texts: vec![
                ascii(0.0, "Example Artist - Example Song"),
                ascii(10.0, "Now: the second example text, long enough to need more than three segments of sixteen bytes"),
            ],
            slides: true,
        },
        Service {
            label: "Radio Charlie",
            sid: 0xE003,
            long: false,
            ascty: Some(63),
            subch: 3,
            start: 60,
            size: 54,
            kbps: 72,
            prot: eep_a(3),
            pty: Some(11),
            params: Some(AudioParams { dac48: true, sbr: true, stereo: true, ps: false, mpeg_surround: 0 }),
            texts: vec![],
            slides: false,
        },
        Service {
            label: "Radio Delta",
            sid: 0xE004,
            long: false,
            ascty: Some(63),
            subch: 4,
            start: 114,
            size: 48,
            kbps: 64,
            prot: eep_a(3),
            pty: Some(14),
            params: Some(AudioParams { dac48: true, sbr: false, stereo: true, ps: false, mpeg_surround: 0 }),
            texts: vec![],
            slides: false,
        },
        Service {
            label: "Radio Echo Talk",
            sid: 0xE005,
            long: false,
            ascty: Some(63),
            subch: 5,
            start: 162,
            size: 24,
            kbps: 32,
            prot: eep_a(3),
            pty: Some(9),
            params: Some(AudioParams { dac48: false, sbr: true, stereo: false, ps: false, mpeg_surround: 0 }),
            texts: vec![Text { from_s: 0.0, charset: 15, bytes: "Caff\u{e8} del mattino".as_bytes().to_vec() }],
            slides: false,
        },
        Service {
            label: "EXAMPLE EPG",
            sid: 0xE000_0006,
            long: true,
            ascty: None,
            subch: 6,
            start: 186,
            size: 6,
            kbps: 8,
            prot: eep_a(3),
            pty: None,
            params: None,
            texts: vec![],
            slides: false,
        },
        Service {
            label: "Radio Foxtrot",
            sid: 0xE007,
            long: false,
            ascty: Some(63),
            subch: 7,
            start: 200,
            size: 36,
            kbps: 64,
            prot: Protection::Eep { b: true, level: 3 },
            pty: Some(15),
            params: hev2(),
            texts: vec![],
            slides: false,
        },
        Service {
            label: "Old Radio Golf",
            sid: 0xE008,
            long: false,
            ascty: Some(0),
            subch: 8,
            start: 240,
            size: 84,
            kbps: 112,
            prot: Protection::Uep { index: 31, level: 3 },
            pty: Some(12),
            params: None,
            texts: vec![],
            slides: false,
        },
    ]
}

/// Service component id of the packet data service.
const EPG_SCID: u16 = 6;

// ---------------------------------------------------------------------------
// AAC units (silent raw_data_blocks of 960-sample frames, ISO/IEC 14496-3
// syntax: data_stream_element, single_channel_element / channel_pair_element
// with max_sfb = 0, fill elements, end).
// ---------------------------------------------------------------------------

struct Bits {
    v: Vec<u8>,
    acc: u32,
    n: u32,
    len: usize,
}

impl Bits {
    fn new() -> Bits {
        Bits { v: Vec::new(), acc: 0, n: 0, len: 0 }
    }

    fn put(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.acc = (self.acc << 1) | ((val >> i) & 1);
            self.n += 1;
            self.len += 1;
            if self.n == 8 {
                self.v.push(self.acc as u8);
                self.acc = 0;
                self.n = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.n != 0 {
            self.put(0, 1);
        }
        self.v
    }
}

/// A silent access unit of exactly `size` bytes with `pad` in its first
/// data_stream_element (none when empty).
pub fn silent_unit(params: AudioParams, pad: &[u8], size: usize) -> Vec<u8> {
    let mut w = Bits::new();
    if !pad.is_empty() {
        w.put(4, 3); // ID_DSE
        w.put(0, 4);
        w.put(1, 1); // data_byte_align_flag
        if pad.len() >= 255 {
            w.put(255, 8);
            w.put((pad.len() - 255) as u32, 8);
        } else {
            w.put(pad.len() as u32, 8);
        }
        for &b in pad {
            w.put(b as u32, 8);
        }
    }
    let ics = |w: &mut Bits| {
        w.put(0, 1); // ics_reserved_bit
        w.put(0, 2); // ONLY_LONG_SEQUENCE
        w.put(0, 1); // window_shape
        w.put(0, 6); // max_sfb
        w.put(0, 1); // predictor_data_present
    };
    if params.stereo {
        w.put(1, 3); // ID_CPE
        w.put(0, 4);
        w.put(1, 1); // common_window
        ics(&mut w);
        w.put(0, 2); // ms_mask_present
        for _ in 0..2 {
            w.put(100, 8); // global_gain
            w.put(0, 3); // pulse, tns, gain control
        }
    } else {
        w.put(0, 3); // ID_SCE
        w.put(0, 4);
        w.put(100, 8);
        ics(&mut w);
        w.put(0, 3);
    }
    // Fill elements up to the size (EXT_FILL payloads), then ID_END.
    let mut rem = 8 * size as i64 - w.len as i64 - 3;
    while rem >= 7 {
        if rem >= 15 + 8 * 15 {
            let c = ((rem - 15) / 8).min(269);
            w.put(6, 3);
            w.put(15, 4);
            w.put((c - 14) as u32, 8);
            w.put(0, 8);
            for _ in 1..c {
                w.put(0xA5, 8);
            }
            rem -= 15 + 8 * c;
        } else {
            let c = ((rem - 7) / 8).min(14);
            w.put(6, 3);
            w.put(c as u32, 4);
            if c > 0 {
                w.put(0, 8);
                for _ in 1..c {
                    w.put(0xA5, 8);
                }
            }
            rem -= 7 + 8 * c;
        }
    }
    w.put(7, 3);
    let mut v = w.finish();
    v.resize(size, 0);
    v
}

/// The dynamic label segments of a text (data groups with CRC).
pub fn dl_segments(text: &Text, toggle: bool) -> Vec<Vec<u8>> {
    let pieces: Vec<&[u8]> = text.bytes.chunks(16).take(8).collect();
    let n = pieces.len();
    pieces
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let first = i == 0;
            let last = i + 1 == n;
            let mut g = vec![(toggle as u8) << 7 | (first as u8) << 6 | (last as u8) << 5 | (p.len() as u8 - 1), if first { text.charset << 4 } else { (i as u8) << 4 }];
            g.extend_from_slice(p);
            let c = crc16(&g);
            g.extend_from_slice(&c.to_be_bytes());
            g
        })
        .collect()
}

/// A PAD field carrying one DL data group in a variable size X-PAD sub-field
/// of 24 bytes (contents indicator list: application type 2, end marker).
pub fn pad_with_group(group: &[u8]) -> Vec<u8> {
    let mut x = vec![(5 << 5) | 2, 0];
    let mut sub = group.to_vec();
    sub.resize(24, 0);
    x.extend_from_slice(&sub);
    let mut pad: Vec<u8> = x.into_iter().rev().collect();
    pad.extend_from_slice(&[0x20, 0x02]);
    pad
}

/// A PAD field of several sub-fields: length index, application type, octets
/// (filled up with zeros).
pub fn pad_with(subs: &[(u8, u8, Vec<u8>)]) -> Vec<u8> {
    const LEN: [usize; 8] = [4, 6, 8, 12, 16, 24, 32, 48];
    let mut x: Vec<u8> = subs.iter().map(|s| s.0 << 5 | s.1).collect();
    if subs.len() < 4 {
        x.push(0);
    }
    for (i, _, d) in subs {
        let at = x.len();
        x.extend_from_slice(d);
        x.resize(at + LEN[*i as usize], 0);
    }
    x.reverse();
    x.extend([0x20, 0x02]);
    x
}

/// The dynamic label command with the tags (content type, first character,
/// characters) of the text sent with toggle `link`.
pub fn tag_segment(link: bool, item: bool, running: bool, tags: &[(u8, u8, u8)]) -> Vec<u8> {
    let mut c = vec![(item as u8) << 3 | (running as u8) << 2 | (tags.len() as u8 - 1)];
    c.extend(tags.iter().flat_map(|t| [t.0, t.1, t.2 - 1]));
    let mut g = vec![(link as u8) << 7 | 0x70 | 2, (link as u8) << 7 | (c.len() as u8 - 1)];
    g.extend(c);
    let c = crc16(&g);
    g.extend(c.to_be_bytes());
    g
}

/// The two invented pictures of the station with `slides`: a disc in a ring
/// on a shade of colours.
pub fn slide(k: usize) -> Picture {
    let (w, h) = (320usize, 240usize);
    let (a, b) = if k == 0 { ([230.0, 90.0, 50.0], [90.0, 40.0, 140.0]) } else { ([30.0, 110.0, 160.0], [20.0, 160.0, 110.0]) };
    let mut rgb = Vec::with_capacity(3 * w * h);
    for y in 0..h {
        for x in 0..w {
            let r = (x as f32 - 160.0).hypot(y as f32 - 105.0);
            let bar = (195..207).contains(&y) && (90..230).contains(&x);
            let t = (x + y) as f32 / (w + h) as f32;
            let white = r < 14.0 || (r - 58.0).abs() < 4.0 || bar;
            rgb.extend([0, 1, 2].map(|c| if white { 255 } else { (a[c] + (b[c] - a[c]) * t) as u8 }));
        }
    }
    Picture { width: w, height: h, rgb }
}

/// The file sent for [`slide`] `k`.
pub fn slide_file(k: usize) -> Vec<u8> {
    crate::picture::enc::jpeg(&slide(k), 60)
}

/// From when each picture is sent (over and over), s.
const SLIDE_FROM_S: [f64; 2] = [0.0, 10.0];

/// The pictures being sent.
struct SlideTx {
    groups: [Vec<Vec<u8>>; 2],
    k: usize,
    group: usize,
    at: usize,
}

impl SlideTx {
    fn new() -> SlideTx {
        let groups = [0, 1].map(|k| super::mot::data_groups(700 + k as u16, &format!("slide{}.jpg", k + 1), &slide_file(k), 1000));
        SlideTx { groups, k: 0, group: 0, at: 0 }
    }

    /// The next sub-fields: the start of a data group with its length, or 144
    /// octets more of it.
    fn next(&mut self, t: f64) -> Vec<(u8, u8, Vec<u8>)> {
        if self.at == 0 {
            let k = usize::from(t >= SLIDE_FROM_S[1]);
            if k != self.k {
                (self.k, self.group) = (k, 0);
            }
        }
        let all = &self.groups[self.k];
        let g = &all[self.group % all.len()];
        let mut v = Vec::new();
        if self.at == 0 {
            let mut l = (g.len() as u16).to_be_bytes().to_vec();
            l.extend(crc16(&l).to_be_bytes());
            v.push((0, 1, l));
        }
        while v.len() < 3 && self.at < g.len() {
            let n = (g.len() - self.at).min(48);
            v.push((7, if self.at == 0 { 12 } else { 13 }, g[self.at..self.at + n].to_vec()));
            self.at += n;
        }
        if self.at == g.len() {
            self.at = 0;
            self.group += 1;
        }
        v
    }
}

// ---------------------------------------------------------------------------
// FIC
// ---------------------------------------------------------------------------

fn fig(ty: u8, body: Vec<u8>) -> Vec<u8> {
    let mut v = vec![(ty << 5) | body.len() as u8];
    v.extend(body);
    v
}

fn label16(s: &str) -> Vec<u8> {
    let mut v: Vec<u8> = s.bytes().take(16).collect();
    v.resize(16, 0);
    v
}

/// The FIGs of the scene except FIG 0/0 (sent at the start of every CIF).
fn figs(sv: &[Service]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    // FIG 0/1: sub-channels, a few per FIG.
    for chunk in sv.chunks(4) {
        let mut b = vec![1u8];
        for s in chunk {
            b.push((s.subch << 2) | (s.start >> 8) as u8);
            b.push(s.start as u8);
            match s.prot {
                Protection::Uep { index, .. } => b.push(index & 0x3F),
                Protection::Eep { b: setb, level } => {
                    b.push(0x80 | (setb as u8) << 4 | (level - 1) << 2 | (s.size >> 8) as u8);
                    b.push(s.size as u8);
                }
            }
        }
        out.push(fig(0, b));
    }
    // FIG 0/2: programme services (16-bit), then the data service (32-bit).
    let prog: Vec<&Service> = sv.iter().filter(|s| !s.long).collect();
    for chunk in prog.chunks(4) {
        let mut b = vec![2u8];
        for s in chunk {
            b.extend_from_slice(&(s.sid as u16).to_be_bytes());
            b.push(1);
            let w: u16 = (s.ascty.unwrap_or(0) as u16) << 8 | (s.subch as u16) << 2 | 2;
            b.extend_from_slice(&w.to_be_bytes());
        }
        out.push(fig(0, b));
    }
    for s in sv.iter().filter(|s| s.long) {
        let mut b = vec![0x20 | 2u8];
        b.extend_from_slice(&s.sid.to_be_bytes());
        b.push(1);
        let w: u16 = 3 << 14 | EPG_SCID << 2 | 2;
        b.extend_from_slice(&w.to_be_bytes());
        out.push(fig(0, b));
        // FIG 0/3: SCId, no CAOrg, DG flag 0, DSCTy 60, sub-channel, address 1.
        let b = vec![3u8, (EPG_SCID >> 4) as u8, ((EPG_SCID & 0xF) << 4) as u8, 60, s.subch << 2, 1];
        out.push(fig(0, b));
    }
    // FIG 0/17.
    for chunk in prog.chunks(4) {
        let mut b = vec![17u8];
        for s in chunk.iter().filter(|s| s.pty.is_some()) {
            b.extend_from_slice(&(s.sid as u16).to_be_bytes());
            b.push(0);
            b.push(s.pty.unwrap_or(0) & 0x1F);
        }
        out.push(fig(0, b));
    }
    // FIG 1/0, 1/1, 1/5 (EBU Latin, charset 0).
    let mut b = vec![0u8];
    b.extend_from_slice(&ENSEMBLE_ID.to_be_bytes());
    b.extend(label16(ENSEMBLE_LABEL));
    b.extend_from_slice(&[0xFF, 0x00]);
    out.push(fig(1, b));
    for s in sv {
        let mut b = vec![if s.long { 5u8 } else { 1 }];
        if s.long {
            b.extend_from_slice(&s.sid.to_be_bytes());
        } else {
            b.extend_from_slice(&(s.sid as u16).to_be_bytes());
        }
        b.extend(label16(s.label));
        b.extend_from_slice(&[0xFF, 0x00]);
        out.push(fig(1, b));
    }
    out
}

fn fig00(cif: u32) -> Vec<u8> {
    let c = cif % 5000;
    let mut b = vec![0u8];
    b.extend_from_slice(&ENSEMBLE_ID.to_be_bytes());
    b.push(((c / 250) as u8) & 0x1F);
    b.push((c % 250) as u8);
    fig(0, b)
}

/// The three FIBs of one CIF.
struct FicGen {
    figs: Vec<Vec<u8>>,
    next: usize,
}

impl FicGen {
    fn fibs(&mut self, cif: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(96);
        for f in 0..3 {
            let mut d: Vec<u8> = Vec::with_capacity(30);
            if f == 0 {
                d.extend(fig00(cif));
            }
            for _ in 0..self.figs.len() {
                let g = &self.figs[self.next];
                if d.len() + g.len() > 30 {
                    break;
                }
                d.extend_from_slice(g);
                self.next = (self.next + 1) % self.figs.len();
            }
            if d.len() < 30 {
                d.push(0xFF);
            }
            d.resize(30, 0);
            let c = crc16(&d);
            d.extend_from_slice(&c.to_be_bytes());
            out.extend(d);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// The transmitter
// ---------------------------------------------------------------------------

/// Options of the synthetic recording.
#[derive(Clone, Debug)]
pub struct Opts {
    pub rate: f64,
    pub seconds: f64,
    /// Receiver centre and the block centre, Hz.
    pub centre_hz: f64,
    pub block_hz: f64,
    /// Carrier shift, Hz.
    pub offset_hz: f64,
    pub snr_db: Option<f64>,
    /// Bytes flipped in every Reed-Solomon codeword.
    pub rs_errors: usize,
    pub noise_only: bool,
    pub seed: u64,
}

/// One DAB+ station's audio source.
struct AudioTx {
    s: usize,
    params: AudioParams,
    texts: Vec<Text>,
    queue: std::collections::VecDeque<Vec<u8>>,
    au_count: u64,
    seg_count: usize,
    text_idx: Option<usize>,
    slides: Option<SlideTx>,
}

/// A sub-channel's encoder.
struct SubTx {
    start: usize,
    size: usize,
    profile: Option<Profile>,
    prbs: Vec<u8>,
    il: Interleaver,
    audio: Option<AudioTx>,
}

/// Generates the samples; `sink` receives interleaved i8 IQ, one frame at a
/// time.
pub fn generate(o: &Opts, sink: &mut dyn FnMut(&[i8]) -> std::io::Result<()>) -> std::io::Result<()> {
    let mut rng = Rng(o.seed | 1);
    let total = (o.seconds * o.rate) as u64;
    if o.noise_only {
        let mut done = 0u64;
        let mut buf = vec![0i8; 2 * 65536];
        while done < total {
            let n = ((total - done) as usize).min(65536);
            for v in buf[..2 * n].chunks_mut(2) {
                let (a, b) = rng.gauss();
                v[0] = (a * 10.0).round().clamp(-128.0, 127.0) as i8;
                v[1] = (b * 10.0).round().clamp(-128.0, 127.0) as i8;
            }
            sink(&buf[..2 * n])?;
            done += n as u64;
        }
        return Ok(());
    }
    let sv = scene();
    let rs = Rs::new();
    let mut fic = FicGen { figs: figs(&sv), next: 0 };
    let fic_prbs = prbs(768);
    let fic_profile = Profile::fic();
    let mut subs: Vec<SubTx> = sv
        .iter()
        .map(|s| {
            let profile = match s.prot {
                Protection::Eep { b: false, level } => Profile::eep_a(level, s.kbps as usize / 8),
                Protection::Eep { b: true, level } => Profile::eep_b(level, s.kbps as usize / 32),
                Protection::Uep { .. } => None,
            };
            let info = profile.as_ref().map_or(0, |p| p.info_bits());
            SubTx {
                start: s.start as usize,
                size: s.size as usize,
                prbs: prbs(info),
                profile,
                il: Interleaver::new(s.size as usize * 64),
                audio: s.params.map(|params| AudioTx { s: s.kbps as usize / 8, params, texts: s.texts.clone(), queue: Default::default(), au_count: 0, seg_count: 0, text_idx: None, slides: s.slides.then(SlideTx::new) }),
            }
        })
        .collect();
    debug_assert!(UEP_TABLE[31].0 == 84);
    let cif_prbs = prbs(55_296);
    let z1 = prs();
    let map = freq_map();
    let ifft = FftPlanner::<f32>::new().plan_fft_inverse(TU);
    let mut rs_out = Resampler::new(FS, o.rate, 780e3);
    let shift = o.block_hz - o.centre_hz + o.offset_hz;
    let w = 2.0 * std::f64::consts::PI * shift / o.rate;
    let rot_step = Complex64::new(w.cos(), w.sin());
    let mut rot = Complex64::new(1.0, 0.0);
    // Levels: the signal at 24 counts RMS, noise from the S/R in the block.
    let amp = 24.0f32;
    let noise = o.snr_db.map(|snr| (amp as f64).powi(2) / 10f64.powf(snr / 10.0) * o.rate / 1.536e6).map(|p| (p / 2.0).sqrt());
    let mut done = 0u64;
    let mut cif: u32 = 0;
    let mut out_c: Vec<Complex32> = Vec::with_capacity((o.rate / FS * 200_000.0) as usize + 1024);
    let mut bytes: Vec<i8> = Vec::new();
    let mut frame_t = 0.0f64;
    let mut renorm = 0u32;
    while done < total {
        // Bits of the frame: FIC (3 symbols) and 4 CIFs (72 symbols).
        let mut fic_bits: Vec<u8> = Vec::with_capacity(9216);
        let mut msc_bits: Vec<u8> = Vec::with_capacity(4 * 55_296);
        for _ in 0..4 {
            let fibs = fic.fibs(cif);
            let mut a = unpack(&fibs);
            for (b, p) in a.iter_mut().zip(&fic_prbs) {
                *b ^= p;
            }
            fic_bits.extend(puncture(&conv_encode(&a), &fic_profile));
            let mut c = cif_prbs.clone();
            for (sub, s) in subs.iter_mut().zip(&sv) {
                let n = sub.size * 64;
                let coded: Vec<u8> = match &sub.profile {
                    Some(p) => {
                        let info = p.info_bits();
                        let frame: Vec<u8> = match sub.audio.as_mut() {
                            Some(a) => {
                                if a.queue.is_empty() {
                                    let sf = superframe_tx(a, frame_t, o.rs_errors, &rs, &mut rng);
                                    for f in sf.chunks(24 * a.s) {
                                        a.queue.push_back(f.to_vec());
                                    }
                                }
                                unpack(&a.queue.pop_front().unwrap_or_default())
                            }
                            None => (0..info).map(|_| (rng.next_u64() & 1) as u8).collect(),
                        };
                        let mut bits = frame;
                        bits.resize(info, 0);
                        for (b, q) in bits.iter_mut().zip(&sub.prbs) {
                            *b ^= q;
                        }
                        let mut cw = puncture(&conv_encode(&bits), p);
                        cw.resize(n, 0);
                        cw
                    }
                    // Unequal protection (old DAB): random bits.
                    None => (0..n).map(|_| (rng.next_u64() & 1) as u8).collect(),
                };
                let _ = s;
                let ci = sub.il.push(&coded);
                c[sub.start * 64..sub.start * 64 + n].copy_from_slice(&ci);
            }
            msc_bits.extend(c);
            cif += 1;
        }
        // OFDM: null, reference, 75 data symbols.
        let mut td: Vec<Complex32> = vec![Complex32::new(0.0, 0.0); TNULL];
        let mut z = z1.clone();
        let sym = |zk: &[Complex32], td: &mut Vec<Complex32>| {
            let mut t = zk.to_vec();
            ifft.process(&mut t);
            let g = 1.0 / (K as f32).sqrt();
            td.extend(t[TU - GUARD..].iter().map(|v| v * g));
            td.extend(t.iter().map(|v| v * g));
        };
        sym(&z, &mut td);
        for l in 2..=SYMBOLS {
            let p = if l <= 4 { &fic_bits[(l - 2) * SYMBOL_BITS..(l - 1) * SYMBOL_BITS] } else { &msc_bits[(l - 5) * SYMBOL_BITS..(l - 4) * SYMBOL_BITS] };
            let s = std::f32::consts::FRAC_1_SQRT_2;
            for (n, &k) in map.iter().enumerate() {
                let y = Complex32::new(s * (1.0 - 2.0 * p[n] as f32), s * (1.0 - 2.0 * p[n + K] as f32));
                let b = k.rem_euclid(TU as i32) as usize;
                z[b] *= y;
            }
            sym(&z, &mut td);
        }
        frame_t += 0.096;
        out_c.clear();
        rs_out.process_iq(&td, &mut out_c);
        bytes.clear();
        for v in &out_c {
            let r = Complex32::new(rot.re as f32, rot.im as f32);
            let mut x = v * r * amp;
            rot *= rot_step;
            renorm += 1;
            if renorm >= 4096 {
                renorm = 0;
                rot /= rot.norm();
            }
            if let Some(sd) = noise {
                let (a, b) = rng.gauss();
                x += Complex32::new((a * sd) as f32, (b * sd) as f32);
            }
            bytes.push(x.re.round().clamp(-128.0, 127.0) as i8);
            bytes.push(x.im.round().clamp(-128.0, 127.0) as i8);
        }
        let n = ((total - done) as usize).min(bytes.len() / 2);
        sink(&bytes[..2 * n])?;
        done += n as u64;
    }
    Ok(())
}

/// The next super-frame (120 s bytes) of a DAB+ station.
fn superframe_tx(a: &mut AudioTx, t: f64, rs_errors: usize, rs: &Rs, rng: &mut Rng) -> Vec<u8> {
    let p = a.params;
    let n = p.num_aus();
    let room = superframe::unit_room(p, a.s);
    let mut units = Vec::with_capacity(n);
    for k in 0..n {
        let size = if k + 1 == n { room - (n - 1) * (room / n) } else { room / n };
        // The text of this time; its segments one per unit, in turn.
        let idx = a.texts.iter().rposition(|x| x.from_s <= t);
        if idx != a.text_idx {
            a.text_idx = idx;
            a.seg_count = 0;
        }
        let pad = match idx {
            Some(i) => {
                let mut segs = dl_segments(&a.texts[i], i % 2 == 1);
                if a.slides.is_some() {
                    // Artist and title of the first text; the second has none
                    // (a dummy tag), the song goes on.
                    let tags: &[(u8, u8, u8)] = if i == 0 { &[(4, 0, 14), (1, 17, 12)] } else { &[(0, 0, 1)] };
                    segs.push(tag_segment(i % 2 == 1, false, true, tags));
                }
                let g = &segs[a.seg_count % segs.len()];
                a.seg_count += 1;
                match a.slides.as_mut() {
                    Some(s) => {
                        let mut subs = vec![(5, 2, g.clone())];
                        subs.extend(s.next(t));
                        pad_with(&subs)
                    }
                    None => pad_with_group(g),
                }
            }
            None => Vec::new(),
        };
        units.push(silent_unit(p, &pad, size));
        a.au_count += 1;
    }
    let mut sf = superframe::build(p, &units, a.s, rs);
    if rs_errors > 0 {
        for i in 0..a.s {
            let mut pos: Vec<usize> = Vec::with_capacity(rs_errors);
            while pos.len() < rs_errors.min(120) {
                let j = (rng.next_u64() % 120) as usize;
                if !pos.contains(&j) {
                    pos.push(j);
                }
            }
            for j in pos {
                sf[i + j * a.s] ^= 1 + (rng.next_u64() % 255) as u8;
            }
        }
    }
    sf
}
