//! DAB+ audio super-frames (TS 102 563 clauses 5.2 and 6): alignment by the
//! Fire code over five logical frames, Reed-Solomon correction, the header
//! and the access units with their CRC.

use super::coding::{crc16_ok, fire_ok, Rs};
use std::collections::VecDeque;

/// Audio parameters of a super-frame header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioParams {
    /// DAC rate 48 kHz (else 32 kHz).
    pub dac48: bool,
    pub sbr: bool,
    /// AAC core stereo.
    pub stereo: bool,
    pub ps: bool,
    pub mpeg_surround: u8,
}

impl AudioParams {
    pub fn from_byte(b: u8) -> AudioParams {
        AudioParams { dac48: b & 0x40 != 0, sbr: b & 0x20 != 0, stereo: b & 0x10 != 0, ps: b & 0x08 != 0, mpeg_surround: b & 7 }
    }

    pub fn to_byte(self) -> u8 {
        (self.dac48 as u8) << 6 | (self.sbr as u8) << 5 | (self.stereo as u8) << 4 | (self.ps as u8) << 3 | (self.mpeg_surround & 7)
    }

    pub fn num_aus(self) -> usize {
        match (self.dac48, self.sbr) {
            (false, true) => 2,
            (true, true) => 3,
            (false, false) => 4,
            (true, false) => 6,
        }
    }

    pub fn first_au_start(self) -> usize {
        match self.num_aus() {
            2 => 5,
            3 => 6,
            4 => 8,
            _ => 11,
        }
    }

    /// Output sampling rate, Hz.
    pub fn rate(self) -> u32 {
        if self.dac48 {
            48_000
        } else {
            32_000
        }
    }

    /// Core sampling rate, Hz.
    pub fn core_rate(self) -> u32 {
        if self.sbr {
            self.rate() / 2
        } else {
            self.rate()
        }
    }

    /// Duration of one access unit, s (960 core samples).
    pub fn au_seconds(self) -> f64 {
        960.0 / self.core_rate() as f64
    }

    /// Channels the decoder gives: 2 with PS or a stereo core.
    pub fn out_channels(self) -> usize {
        if self.stereo || self.ps {
            2
        } else {
            1
        }
    }

    /// "stereo" / "mono".
    pub fn sound(self) -> &'static str {
        if self.stereo || self.ps {
            "stereo"
        } else {
            "mono"
        }
    }

    /// The coding in words.
    pub fn coding(self) -> &'static str {
        match (self.sbr, self.ps) {
            (false, _) => "AAC-LC",
            (true, false) => "HE-AAC with SBR",
            (true, true) => "HE-AAC with SBR and parametric stereo",
        }
    }
}

/// One access unit (CRC excluded) and whether its CRC was right.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub data: Vec<u8>,
    pub ok: bool,
}

/// What one super-frame slot gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SuperFrame {
    /// A super-frame with a valid Fire code.
    Good { params: AudioParams, units: Vec<Unit>, corrected: usize },
    /// The slot of an aligned stream whose header failed: `units` lost.
    Lost { units: usize },
}

/// Aligns and decodes the super-frames of one sub-channel.
pub struct SuperFrames {
    /// Sub-channel index s (bit rate / 8).
    s: usize,
    frames: VecDeque<Vec<u8>>,
    /// Logical frames pushed since the start.
    count: u64,
    /// Alignment: count modulo 5 at which a super-frame ends.
    phase: Option<u64>,
    fails: u32,
    last_params: Option<AudioParams>,
    rs: Rs,
    buf: Vec<u8>,
    cw: Vec<u8>,
}

impl SuperFrames {
    pub fn new(kbps: usize) -> SuperFrames {
        SuperFrames {
            s: kbps / 8,
            frames: VecDeque::with_capacity(5),
            count: 0,
            phase: None,
            fails: 0,
            last_params: None,
            rs: Rs::new(),
            buf: Vec::with_capacity(120 * (kbps / 8).max(1)),
            cw: vec![0; 120],
        }
    }

    pub fn aligned(&self) -> bool {
        self.phase.is_some()
    }

    /// A hole in the stream: the frames collected go, alignment is kept.
    pub fn reset(&mut self) {
        self.frames.clear();
        self.phase = None;
        self.fails = 0;
    }

    /// Pushes one logical frame (24 s bytes).
    pub fn push(&mut self, frame: &[u8]) -> Option<SuperFrame> {
        if self.frames.len() == 5 {
            if let Some(mut f) = self.frames.pop_front() {
                f.clear();
                f.extend_from_slice(frame);
                self.frames.push_back(f);
            }
        } else {
            self.frames.push_back(frame.to_vec());
        }
        let n = self.count;
        self.count += 1;
        if self.frames.len() < 5 || self.s == 0 {
            return None;
        }
        match self.phase {
            Some(p) if n % 5 != p => None,
            Some(_) => {
                let sf = self.decode(true);
                match sf {
                    Some(sf) => {
                        self.fails = 0;
                        Some(sf)
                    }
                    None => {
                        self.fails += 1;
                        if self.fails >= 3 {
                            self.phase = None;
                            self.fails = 0;
                        }
                        Some(SuperFrame::Lost { units: self.last_params.map_or(0, |p| p.num_aus()) })
                    }
                }
            }
            None => {
                let sf = self.decode(false);
                if sf.is_some() {
                    self.phase = Some(n % 5);
                    self.fails = 0;
                }
                sf
            }
        }
    }

    /// Decodes the last five frames as a super-frame (`aligned`: correct
    /// first; searching: try the Fire code before the correction).
    fn decode(&mut self, aligned: bool) -> Option<SuperFrame> {
        self.buf.clear();
        for f in &self.frames {
            self.buf.extend_from_slice(f);
        }
        let s = self.s;
        if self.buf.len() < 120 * s {
            return None;
        }
        if !aligned && !fire_ok(&self.buf) {
            // Only the codewords holding the header need correcting to see
            // whether this could be a super-frame start.
            let mut probe = self.buf[..120 * s].to_vec();
            for i in 0..s.min(11) {
                for j in 0..120 {
                    self.cw[j] = probe[i + j * s];
                }
                if self.rs.correct(&mut self.cw).is_some() {
                    for j in 0..120 {
                        probe[i + j * s] = self.cw[j];
                    }
                }
            }
            if !fire_ok(&probe) {
                return None;
            }
        }
        let mut corrected = 0;
        for i in 0..s {
            for j in 0..120 {
                self.cw[j] = self.buf[i + j * s];
            }
            if let Some(c) = self.rs.correct(&mut self.cw) {
                if c > 0 {
                    corrected += c;
                    for j in 0..120 {
                        self.buf[i + j * s] = self.cw[j];
                    }
                }
            }
        }
        if !fire_ok(&self.buf) {
            return None;
        }
        let size = 110 * s;
        let params = AudioParams::from_byte(self.buf[2]);
        let n = params.num_aus();
        let mut starts = Vec::with_capacity(n + 1);
        starts.push(params.first_au_start());
        let h = &self.buf[3..];
        for k in 0..n - 1 {
            // 12-bit values packed from byte 3.
            let bit = 12 * k;
            let (b0, b1) = (h[bit / 8] as usize, h[bit / 8 + 1] as usize);
            let v = if bit % 8 == 0 { (b0 << 4) | (b1 >> 4) } else { ((b0 & 0x0F) << 8) | b1 };
            starts.push(v);
        }
        starts.push(size);
        let mut units = Vec::with_capacity(n);
        for k in 0..n {
            let (a, b) = (starts[k], starts[k + 1]);
            if b < a + 2 || b > size {
                units.push(Unit { data: Vec::new(), ok: false });
                continue;
            }
            let u = &self.buf[a..b];
            units.push(Unit { data: u[..u.len() - 2].to_vec(), ok: crc16_ok(u) });
        }
        self.last_params = Some(params);
        Some(SuperFrame::Good { params, units, corrected })
    }
}

/// Builds a super-frame (the synthetic transmitter): header with Fire code,
/// units with their CRC, Reed-Solomon parity; returns the 120 s bytes of the
/// five logical frames. `units` must fill 110 s bytes exactly (with the
/// header and the CRCs).
pub fn build(params: AudioParams, units: &[Vec<u8>], s: usize, rs: &Rs) -> Vec<u8> {
    let size = 110 * s;
    let n = params.num_aus();
    let mut a = vec![0u8; size];
    a[2] = params.to_byte();
    let mut starts = vec![params.first_au_start()];
    for u in units.iter().take(n - 1) {
        let last = *starts.last().unwrap_or(&0);
        starts.push(last + u.len() + 2);
    }
    for (k, &st) in starts.iter().enumerate().take(n).skip(1) {
        let v = st as u16 & 0x0FFF;
        let bit = 12 * (k - 1);
        let i = 3 + bit / 8;
        if bit % 8 == 0 {
            a[i] = (v >> 4) as u8;
            a[i + 1] |= ((v & 0x0F) << 4) as u8;
        } else {
            a[i] |= (v >> 8) as u8;
            a[i + 1] = v as u8;
        }
    }
    for (k, u) in units.iter().enumerate().take(n) {
        let p = starts[k];
        let end = (p + u.len()).min(size);
        a[p..end].copy_from_slice(&u[..end - p]);
        if end + 2 <= size {
            let c = super::coding::crc16(&a[p..end]);
            a[end..end + 2].copy_from_slice(&c.to_be_bytes());
        }
    }
    let f = super::coding::fire_code(&a[2..11]);
    a[0..2].copy_from_slice(&f.to_be_bytes());
    let mut out = vec![0u8; 120 * s];
    out[..size].copy_from_slice(&a);
    let mut row = vec![0u8; 110];
    for i in 0..s {
        for j in 0..110 {
            row[j] = a[i + j * s];
        }
        let p = rs.parity(&row);
        for (r, &v) in p.iter().enumerate() {
            out[size + i + r * s] = v;
        }
    }
    out
}

/// Room for the units of a super-frame: bytes for all AUs together.
pub fn unit_room(params: AudioParams, s: usize) -> usize {
    110 * s - params.first_au_start() - 2 * params.num_aus()
}
