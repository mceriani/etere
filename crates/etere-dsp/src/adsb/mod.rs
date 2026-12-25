//! Mode S / ADS-B receiver for 1090 MHz: demodulator ([`demod`]), frame
//! parity and fields ([`frame`]), CPR positions ([`cpr`]), test signal
//! ([`synth`]) and the decoder that validates frames and keeps the aircraft
//! table ([`AdsbDecoder`]).
//!
//! Acceptance rules. DF17/DF18 and DF11 (interrogator 0) only with a zero
//! parity remainder. DF0/4/5/16/20/21 (address overlaid on the parity) only
//! when the recovered address belongs to an aircraft heard with a valid
//! DF11/DF17 in the last 60 s. No error correction unless
//! [`AdsbConfig::fix_single_bit`] (DF17 only). Aircraft expire after 60 s
//! without frames.

pub mod commb;
pub mod cpr;
pub mod demod;
pub mod frame;
pub mod modeac;
pub mod synth;

use std::collections::HashMap;

pub use commb::Mb;
pub use demod::{Candidate, DemodStats};
pub use frame::{Content, RawFrame};
pub use modeac::{AcReply, AcRow, AcStats};

/// Aircraft without frames for this long are forgotten (s).
pub const EXPIRY_S: f64 = 60.0;
/// An even/odd pair farther apart than this is not used for a global fix (s).
pub const PAIR_MAX_S: f64 = 10.0;
/// Positions farther than this from the receiver are rejected (km).
pub const MAX_RANGE_KM: f64 = 500.0;
/// The extra values (GNSS altitude, autopilot settings, replies' contents
/// ...) are forgotten this long after they were last heard (s).
pub const EXTRA_S: f64 = 30.0;
/// A "5,0" reply is checked against an ADS-B velocity this recent (s).
pub const VELOCITY_CHECK_S: f64 = 10.0;

#[derive(Clone, Copy, Debug)]
pub struct AdsbConfig {
    /// Input sampling rate (Hz): 2, 4, 8, 10, 12.5, 16 or 20 MS/s.
    pub rate: f64,
    /// Offset of 1090 MHz from the centre of the input (Hz).
    pub offset_hz: f64,
    /// Receiver position (degrees), if known.
    pub receiver: Option<(f64, f64)>,
    /// Single-bit error correction on DF17 (off by default).
    pub fix_single_bit: bool,
    /// Band selection (FIR by default).
    pub front_end: demod::FrontEnd,
}

impl AdsbConfig {
    pub fn new(rate: f64, offset_hz: f64) -> Self {
        Self { rate, offset_hz, receiver: None, fix_single_bit: false, front_end: demod::FrontEnd::Fir }
    }
}

/// How a position was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PosSource {
    /// Even/odd pair.
    Global,
    /// One frame against the previous position of the aircraft.
    Local,
    /// One frame against the receiver position.
    Receiver,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Position {
    pub lat: f64,
    pub lon: f64,
    pub time: f64,
    pub surface: bool,
    pub source: PosSource,
}

#[derive(Clone, Debug, Default)]
pub struct Aircraft {
    pub address: u32,
    /// DF18 with a non-ICAO (anonymous) address.
    pub non_icao: bool,
    pub callsign: Option<String>,
    pub category: Option<frame::Category>,
    pub position: Option<Position>,
    pub altitude_ft: Option<i32>,
    pub ground_speed_kt: Option<f32>,
    pub track_deg: Option<f32>,
    pub airspeed_kt: Option<f32>,
    pub heading_deg: Option<f32>,
    pub vertical_rate_fpm: Option<i32>,
    pub squawk: Option<u16>,
    pub frames: u32,
    pub positions: u32,
    pub first_seen: f64,
    pub last_seen: f64,
    /// Last valid DF11/DF17 (allows the address/parity formats).
    pub last_trusted: Option<f64>,
    /// When `altitude_ft` was last heard.
    pub altitude_t: f64,
    /// Level of the frames (dB, smoothed over the last few).
    pub level_db: f32,
    /// The values beyond the table's, each with the time it was last heard.
    pub ext: Ext,
    even: Option<(u32, u32, f64)>,
    odd: Option<(u32, u32, f64)>,
}

/// A value and the stream time it was last heard.
pub type Timed<T> = Option<(T, f64)>;

/// The extra values of an aircraft as received (see [`Aircraft::extra`]
/// for what is shown).
#[derive(Clone, Debug, Default)]
pub struct Ext {
    /// GNSS height of type 20-22 (ft).
    pub gnss_height_ft: Timed<i32>,
    /// GNSS minus barometric altitude (type 19, ft).
    pub gnss_diff_ft: Timed<i32>,
    /// Emergency state of type 28.
    pub emergency: Timed<u8>,
    pub target: Timed<frame::TargetState>,
    pub nacp: Timed<u8>,
    pub sil: Timed<u8>,
    pub version: Timed<u8>,
    pub alert: Timed<bool>,
    /// Ident as last said by each kind of report: altitude replies
    /// (DF4/20), identity replies (DF5/21), squitters (surveillance
    /// status). A transponder may say it in one kind only (the flight
    /// status of an alerting aircraft cannot say alert and ident apart
    /// from "alert and ident"), so ident is shown while any kind's latest
    /// report says it.
    pub ident: [Timed<bool>; 3],
    pub ground: Timed<bool>,
    pub acas: Timed<bool>,
    /// Last ADS-B ground velocity and vertical rate.
    pub velocity_t: Option<f64>,
    pub vrate_t: Option<f64>,
    /// Name from the replies (DF20/21).
    pub name_commb: Timed<String>,
    /// Last accepted message per layout ("4,0", "5,0", "6,0") and the
    /// values shown (confirmed by two agreeing messages).
    pub last_mb: [Timed<Mb>; 3],
    pub shown_mb: [Timed<Mb>; 3],
    /// DF20/21 message fields: "4,0", "5,0", "6,0", name, not recognised.
    pub commb_counts: [u32; 5],
    /// MB 1-8 = 0x10 / 0x30.
    pub commb_other: u32,
}

/// The extra values of an aircraft at a given time (those heard in the
/// last [`EXTRA_S`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extra {
    /// The name comes from the replies (no identification squitter).
    pub name_from_replies: bool,
    pub gnss_alt_ft: Option<i32>,
    pub sel_alt_ft: Option<i32>,
    /// The selected altitude comes from the flight computer.
    pub sel_alt_fms: bool,
    pub baro_hpa: Option<f32>,
    pub sel_hdg_deg: Option<f32>,
    pub modes: Option<frame::Modes>,
    pub tcas: Option<bool>,
    pub nacp: Option<u8>,
    pub sil: Option<u8>,
    pub version: Option<u8>,
    /// Type-28 emergency state (0 = none).
    pub emergency: Option<u8>,
    pub alert: Option<bool>,
    pub ident: Option<bool>,
    pub ground: Option<bool>,
    pub acas: Option<bool>,
    pub ias_kt: Option<f32>,
    pub mach: Option<f32>,
    pub tas_kt: Option<f32>,
    pub mag_hdg_deg: Option<f32>,
    pub roll_deg: Option<f32>,
    pub turn_deg_s: Option<f32>,
    pub baro_rate_fpm: Option<i32>,
    pub inertial_rate_fpm: Option<i32>,
    /// Speed and track of the table come from the replies ("5,0").
    pub speed_from_replies: bool,
    /// The vertical rate comes from the replies ("6,0").
    pub vrate_from_replies: bool,
    pub commb_counts: [u32; 5],
}

impl Extra {
    /// Whether anything is known beyond the table's values.
    pub fn any(&self) -> bool {
        *self != Extra::default()
    }
}

fn fresh<T: Clone>(v: &Timed<T>, now: f64) -> Option<T> {
    v.as_ref().filter(|(_, t)| now - t <= EXTRA_S).map(|(v, _)| v.clone())
}

impl Aircraft {
    /// The name shown: the identification squitter's, else the one from
    /// the replies; (name, from the replies).
    pub fn name(&self, now: f64) -> Option<(String, bool)> {
        if let Some(c) = &self.callsign {
            return Some((c.trim_end().to_string(), false));
        }
        fresh(&self.ext.name_commb, now).map(|n| (n, true))
    }

    /// Barometric altitude and its age (s).
    pub fn baro_altitude(&self, now: f64) -> Option<(i32, f64)> {
        self.altitude_ft.map(|a| (a, (now - self.altitude_t).max(0.0)))
    }

    /// GNSS altitude (ft): barometric + the type-19 difference, or the
    /// type 20-22 height.
    pub fn gnss_altitude(&self, now: f64) -> Option<(i32, f64)> {
        if let (Some(a), Some((d, td))) = (self.altitude_ft.filter(|_| now - self.altitude_t <= EXTRA_S), self.ext.gnss_diff_ft.as_ref().filter(|(_, t)| now - t <= EXTRA_S)) {
            return Some((a + d, now - self.altitude_t.min(*td)));
        }
        self.ext.gnss_height_ft.filter(|(_, t)| now - t <= EXTRA_S).map(|(h, t)| (h, now - t))
    }

    fn shown_mb(&self, k: usize, now: f64) -> Option<Mb> {
        fresh(&self.ext.shown_mb[k], now)
    }

    /// Ground speed and track for the table: ADS-B, or "5,0" when no ADS-B
    /// velocity was heard in the last 30 s; (speed, track, from the replies).
    pub fn speed_track(&self, now: f64) -> (Option<f32>, Option<f32>, bool) {
        let adsb_recent = self.ext.velocity_t.is_some_and(|t| now - t <= EXTRA_S);
        if !adsb_recent {
            if let Some(Mb::TrackTurn(t)) = self.shown_mb(1, now) {
                return (Some(t.gs_kt), Some(t.track_deg), true);
            }
        }
        (self.ground_speed_kt, self.track_deg, false)
    }

    /// Vertical rate: ADS-B, else the barometric rate of "6,0"; (rate,
    /// from the replies).
    pub fn vertical_rate(&self, now: f64) -> (Option<i32>, bool) {
        if self.vertical_rate_fpm.is_some() && self.ext.vrate_t.is_some_and(|t| now - t <= EXTRA_S) {
            return (self.vertical_rate_fpm, false);
        }
        if let Some(Mb::HeadingSpeed(h)) = self.shown_mb(2, now) {
            if h.baro_rate_fpm.is_some() {
                return (h.baro_rate_fpm, true);
            }
        }
        (self.vertical_rate_fpm, false)
    }

    /// The extra values heard in the last [`EXTRA_S`] before `now`.
    pub fn extra(&self, now: f64) -> Extra {
        let e = &self.ext;
        let mut x = Extra { commb_counts: e.commb_counts, ..Default::default() };
        x.name_from_replies = self.name(now).is_some_and(|n| n.1);
        x.gnss_alt_ft = self.gnss_altitude(now).map(|g| g.0);
        if let Some(ts) = fresh(&e.target, now) {
            x.sel_alt_ft = ts.sel_alt_ft;
            x.sel_alt_fms = ts.sel_alt_fms;
            x.baro_hpa = ts.baro_hpa;
            x.sel_hdg_deg = ts.sel_hdg_deg;
            x.modes = ts.modes;
            x.tcas = Some(ts.tcas);
        }
        if let Some(Mb::SelVert(s)) = self.shown_mb(0, now) {
            if x.sel_alt_ft.is_none() {
                match (s.mcp_ft, s.fms_ft) {
                    (Some(a), _) => x.sel_alt_ft = Some(a),
                    (None, Some(a)) => {
                        x.sel_alt_ft = Some(a);
                        x.sel_alt_fms = true;
                    }
                    _ => {}
                }
            }
            if x.baro_hpa.is_none() {
                x.baro_hpa = s.baro_hpa;
            }
        }
        x.nacp = fresh(&e.nacp, now);
        x.sil = fresh(&e.sil, now);
        x.version = fresh(&e.version, now);
        x.emergency = fresh(&e.emergency, now);
        x.alert = fresh(&e.alert, now);
        x.ident = e.ident.iter().filter_map(|v| fresh(v, now)).reduce(|a, b| a || b);
        x.ground = fresh(&e.ground, now);
        x.acas = fresh(&e.acas, now);
        if let Some(Mb::TrackTurn(t)) = self.shown_mb(1, now) {
            x.tas_kt = t.tas_kt;
            x.roll_deg = t.roll_deg;
            x.turn_deg_s = t.turn_deg_s;
        }
        if let Some(Mb::HeadingSpeed(h)) = self.shown_mb(2, now) {
            x.ias_kt = h.ias_kt;
            x.mach = h.mach;
            x.mag_hdg_deg = Some(h.mag_hdg_deg);
            x.baro_rate_fpm = h.baro_rate_fpm;
            x.inertial_rate_fpm = h.inertial_rate_fpm;
        }
        x.speed_from_replies = self.speed_track(now).2;
        x.vrate_from_replies = self.vertical_rate(now).1;
        x
    }
}

/// Words for a squawk: emergency state of the special codes.
pub fn code_emergency(squawk: u16) -> Option<u8> {
    match squawk {
        0o7700 => Some(1),
        0o7600 => Some(4),
        0o7500 => Some(5),
        _ => None,
    }
}

/// A frame accepted by the decoder.
#[derive(Clone, Debug)]
pub struct AdsbFrame {
    pub time: f64,
    pub frame: RawFrame,
    pub address: u32,
    pub content: Content,
    pub level_db: f32,
    /// Bits corrected (0, or 1 with the correction option).
    pub corrected: u8,
    /// Position resolved from this frame.
    pub position: Option<Position>,
    /// DF20/21: what the message field was recognised as.
    pub commb: Option<Mb>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AdsbStats {
    pub demod: DemodStats,
    /// Accepted frames per downlink format.
    pub valid: [u64; 32],
    /// Address/parity frames whose address is not a known aircraft.
    pub unknown_address: u64,
    /// Frames accepted after a one-bit correction.
    pub corrected: u64,
    /// Positions rejected (inconsistent pair, jump, range).
    pub positions_rejected: u64,
    /// Mode A/C (zero below 8 MS/s).
    pub ac: AcStats,
}

pub struct AdsbDecoder {
    demod: demod::Demod,
    tracker: Tracker,
    ac: modeac::AcTracker,
    /// Clean Mode A/C replies of the last call, when asked for.
    pub keep_replies: bool,
    pub replies: Vec<AcReply>,
}

/// Frame validation and the aircraft table.
struct Tracker {
    cfg: AdsbConfig,
    table: HashMap<u32, Aircraft>,
    syndromes: HashMap<u32, usize>,
    valid: [u64; 32],
    unknown_address: u64,
    corrected: u64,
    positions_rejected: u64,
}

fn syndrome_table() -> HashMap<u32, usize> {
    let mut t = HashMap::new();
    for bit in 5..112 {
        let mut f = RawFrame::new(&[0u8; 14]).expect("14 bytes");
        f.flip(bit);
        t.insert(f.remainder(), bit);
    }
    t
}

impl AdsbDecoder {
    pub fn new(cfg: AdsbConfig) -> Self {
        Self {
            demod: demod::Demod::with_front_end(cfg.rate, cfg.offset_hz, cfg.front_end),
            tracker: Tracker {
                syndromes: if cfg.fix_single_bit { syndrome_table() } else { HashMap::new() },
                cfg,
                table: HashMap::new(),
                valid: [0; 32],
                unknown_address: 0,
                corrected: 0,
                positions_rejected: 0,
            },
            ac: modeac::AcTracker::new(),
            keep_replies: false,
            replies: Vec::new(),
        }
    }

    /// Whether Mode A/C replies are looked for (8 MS/s and more).
    pub fn mode_ac(&self) -> bool {
        self.demod.mode_ac()
    }

    /// Mode A/C rows (candidates included: see [`AcRow::shown`]).
    pub fn ac_rows(&self) -> &[AcRow] {
        self.ac.rows()
    }

    /// Mode A/C dwells as if heard (tests: no demodulation).
    pub fn feed_ac(&mut self, replies: &[AcReply], now: f64) {
        for r in replies {
            self.ac.push(*r);
        }
        let Self { tracker, ac, .. } = self;
        ac.close(now, &mut |d| tracker.judge(d, now));
    }

    pub fn config(&self) -> &AdsbConfig {
        &self.tracker.cfg
    }

    pub fn set_receiver(&mut self, pos: Option<(f64, f64)>) {
        self.tracker.cfg.receiver = pos;
    }

    pub fn stats(&self) -> AdsbStats {
        let t = &self.tracker;
        AdsbStats {
            demod: self.demod.stats,
            valid: t.valid,
            unknown_address: t.unknown_address,
            corrected: t.corrected,
            positions_rejected: t.positions_rejected,
            ac: self.ac.stats,
        }
    }

    /// Thresholds of the preamble and frame gates (tuning and tests).
    pub fn gate_mut(&mut self) -> &mut demod::Gate {
        &mut self.demod.gate
    }

    /// The demodulator (counters, profile).
    pub fn demod(&self) -> &demod::Demod {
        &self.demod
    }

    pub fn demod_mut(&mut self) -> &mut demod::Demod {
        &mut self.demod
    }

    /// Noise power in the processing band (full scale = 1).
    pub fn noise_power(&self) -> f32 {
        self.demod.noise_power()
    }

    /// Seconds of input processed (a partial segment waiting is not counted).
    pub fn time(&self) -> f64 {
        self.demod.stats.samples as f64 / self.tracker.cfg.rate
    }

    pub fn aircraft(&self) -> impl Iterator<Item = &Aircraft> {
        self.tracker.table.values()
    }

    /// Interleaved signed 8-bit IQ at the configured rate.
    pub fn process_iq(&mut self, iq: &[i8], out: &mut Vec<AdsbFrame>) {
        let Self { demod, tracker, .. } = self;
        demod.process_iq(iq, &mut |c| tracker.accept(c, out));
        self.expire();
    }

    /// Complex baseband at the configured rate.
    pub fn process(&mut self, x: &[num_complex::Complex32], out: &mut Vec<AdsbFrame>) {
        let Self { demod, tracker, .. } = self;
        demod.process(x, &mut |c| tracker.accept(c, out));
        self.expire();
    }

    /// End of the input: decodes the samples still waiting for a whole
    /// segment (see [`demod::SEGMENT`]).
    pub fn flush(&mut self, out: &mut Vec<AdsbFrame>) {
        let Self { demod, tracker, .. } = self;
        demod.flush(&mut |c| tracker.accept(c, out));
        self.expire();
    }

    /// Validates and records one frame given directly (no demodulation), at
    /// stream time `time`. Returns the accepted frame.
    pub fn feed_frame(&mut self, frame: &RawFrame, time: f64) -> Option<AdsbFrame> {
        let mut out = Vec::new();
        self.tracker.accept(&Candidate { frame: *frame, time, level_db: 0.0 }, &mut out);
        out.pop()
    }

    fn expire(&mut self) {
        let now = self.time();
        self.tracker.table.retain(|_, a| now - a.last_seen <= EXPIRY_S);
        if self.demod.mode_ac() {
            let Self { demod, tracker, ac, keep_replies, replies } = self;
            if *keep_replies {
                replies.extend_from_slice(&demod.ac_out);
            }
            for r in demod.ac_out.drain(..) {
                ac.push(r);
            }
            let t = demod.ac_time();
            ac.close(t, &mut |d| tracker.judge(d, t));
        }
    }
}

impl Tracker {
    fn accept(&mut self, c: &Candidate, out: &mut Vec<AdsbFrame>) -> bool {
        let mut f = c.frame;
        let df = f.df();
        let rem = f.remainder();
        let mut corrected = 0u8;
        let address = match df {
            17 | 18 | 11 => {
                if rem != 0 {
                    let bit = if df == 17 { self.syndromes.get(&rem).copied() } else { None };
                    match bit {
                        Some(b) => {
                            f.flip(b);
                            if f.df() != 17 {
                                return false;
                            }
                            corrected = 1;
                        }
                        None => return false,
                    }
                }
                f.aa()
            }
            0 | 4 | 5 | 16 | 20 | 21 => {
                let known = self.table.get(&rem).and_then(|a| a.last_trusted).is_some_and(|t| c.time - t <= EXPIRY_S);
                if !known {
                    self.unknown_address += 1;
                    return false;
                }
                rem
            }
            _ => return false,
        };
        self.valid[df as usize] += 1;
        self.corrected += corrected as u64;
        let content = frame::decode(&f);
        let t = c.time;
        // Cross-check context of the message field, before this frame.
        let ctx = match self.table.get(&address) {
            Some(a) => commb::Context {
                velocity: match (a.ground_speed_kt, a.track_deg, a.ext.velocity_t) {
                    (Some(v), Some(k), Some(tv)) if t - tv <= VELOCITY_CHECK_S => Some((v, k)),
                    _ => None,
                },
                baro_alt_ft: a.altitude_ft,
            },
            None => commb::Context::default(),
        };
        let a = self.table.entry(address).or_insert_with(|| Aircraft { address, first_seen: t, level_db: c.level_db, ..Default::default() });
        a.frames += 1;
        a.last_seen = t;
        a.level_db += 0.25 * (c.level_db - a.level_db);
        if df == 17 || df == 11 {
            a.last_trusted = Some(t);
        }
        if df == 18 && f.field(6, 3) == 1 {
            a.non_icao = true;
        }
        let e = &mut a.ext;
        match df {
            4 | 5 | 20 | 21 => {
                let fs = f.field(6, 3) as u8;
                if fs <= 5 {
                    e.alert = Some((matches!(fs, 2..=4), t));
                    e.ident[usize::from(df == 5 || df == 21)] = Some((matches!(fs, 4 | 5), t));
                    if fs <= 3 {
                        e.ground = Some((fs == 1 || fs == 3, t));
                    }
                }
            }
            0 | 16 => {
                e.ground = Some((f.field(6, 1) == 1, t));
                e.acas = Some((matches!(f.field(14, 4), 3 | 4), t));
            }
            _ => {}
        }
        let mut commb = None;
        if df == 20 || df == 21 {
            let mb = commb::classify(commb::mb_of(&f), &ctx);
            if let Some(k) = mb.slot() {
                e.commb_counts[k] += 1;
            }
            match &mb {
                Mb::Other => e.commb_other += 1,
                Mb::Name(n) => e.name_commb = Some((n.clone(), t)),
                Mb::SelVert(_) | Mb::TrackTurn(_) | Mb::HeadingSpeed(_) => {
                    let k = mb.slot().expect("layout");
                    if let Some((prev, tp)) = &e.last_mb[k] {
                        if t - tp <= EXTRA_S && commb::agree(prev, &mb) {
                            e.shown_mb[k] = Some((mb.clone(), t));
                        }
                    }
                    e.last_mb[k] = Some((mb.clone(), t));
                }
                _ => {}
            }
            commb = Some(mb);
        }
        let mut position = None;
        match &content {
            Content::Identification { category, callsign } => {
                a.callsign = Some(callsign.clone());
                a.category = Some(*category);
            }
            Content::AirbornePosition { altitude_ft, odd, lat_cpr, lon_cpr, ss, gnss_height_m, .. } => {
                if altitude_ft.is_some() {
                    a.altitude_ft = *altitude_ft;
                    a.altitude_t = t;
                }
                if let Some(m) = gnss_height_m {
                    a.ext.gnss_height_ft = Some((frame::gnss_m_to_ft(*m), t));
                }
                // SS 3 (ident) says nothing about the alert.
                if *ss != 3 {
                    a.ext.alert = Some((*ss == 1 || *ss == 2, t));
                }
                a.ext.ident[2] = Some((*ss == 3, t));
                a.ext.ground = Some((false, t));
                position = airborne_fix(a, (*lat_cpr, *lon_cpr), *odd, t, self.cfg.receiver);
            }
            Content::SurfacePosition { speed_kt, track_deg, odd, lat_cpr, lon_cpr, .. } => {
                a.ground_speed_kt = *speed_kt;
                if track_deg.is_some() {
                    a.track_deg = *track_deg;
                }
                a.altitude_ft = None;
                a.ext.ground = Some((true, t));
                position = surface_fix(a, (*lat_cpr, *lon_cpr), *odd, t, self.cfg.receiver);
            }
            Content::GroundVelocity { speed_kt, track_deg, vertical_rate_fpm, gnss_diff_ft, .. } => {
                a.ground_speed_kt = *speed_kt;
                a.track_deg = *track_deg;
                a.vertical_rate_fpm = *vertical_rate_fpm;
                if speed_kt.is_some() {
                    a.ext.velocity_t = Some(t);
                }
                if vertical_rate_fpm.is_some() {
                    a.ext.vrate_t = Some(t);
                }
                if let Some(d) = gnss_diff_ft {
                    a.ext.gnss_diff_ft = Some((*d, t));
                }
            }
            Content::AirVelocity { airspeed_kt, heading_deg, vertical_rate_fpm, gnss_diff_ft, .. } => {
                a.airspeed_kt = *airspeed_kt;
                a.heading_deg = *heading_deg;
                a.vertical_rate_fpm = *vertical_rate_fpm;
                if vertical_rate_fpm.is_some() {
                    a.ext.vrate_t = Some(t);
                }
                if let Some(d) = gnss_diff_ft {
                    a.ext.gnss_diff_ft = Some((*d, t));
                }
            }
            Content::Altitude { altitude_ft } => {
                if altitude_ft.is_some() {
                    a.altitude_ft = *altitude_ft;
                    a.altitude_t = t;
                }
            }
            Content::Identity { squawk } => a.squawk = Some(*squawk),
            Content::AircraftStatus { emergency, squawk } => {
                a.ext.emergency = Some((*emergency, t));
                if *squawk != 0 {
                    a.squawk = Some(*squawk);
                }
            }
            Content::TargetState(ts) => {
                a.ext.target = Some((*ts, t));
                a.ext.nacp = Some((ts.nacp, t));
                a.ext.sil = Some((ts.sil, t));
            }
            Content::OperationalStatus { version, nacp, sil, .. } => {
                a.ext.version = Some((*version, t));
                if let Some(n) = nacp {
                    a.ext.nacp = Some((*n, t));
                }
                if let Some(q) = sil {
                    a.ext.sil = Some((*q, t));
                }
            }
            _ => {}
        }
        match position {
            Some(Ok(p)) => {
                a.position = Some(p);
                a.positions += 1;
            }
            Some(Err(())) => self.positions_rejected += 1,
            None => {}
        }
        out.push(AdsbFrame { time: t, frame: f, address, content, level_db: c.level_db, corrected, position: position.and_then(|p| p.ok()), commb });
        true
    }

    /// A Mode A/C dwell against the Mode S table: an aircraft whose code
    /// and altitude (what both have) agree drops it; one with nothing to
    /// compare at the same level (4 dB) holds it back.
    fn judge(&self, d: &modeac::DwellSummary, now: f64) -> modeac::Verdict {
        let mut held = false;
        // Some aircraft has the dwell's code; some aircraft is at its altitude.
        let (mut code_known, mut alt_known) = (false, false);
        for a in self.table.values() {
            let mut compared = false;
            let mut differs = false;
            if let Some(sq) = a.squawk {
                compared = true;
                differs |= sq != d.code;
                code_known |= sq == d.code;
            }
            let baro = a.baro_altitude(now);
            let gnss = if baro.is_none() { a.gnss_altitude(now) } else { None };
            match d.altitude {
                modeac::DwellAlt::Ft(x) => {
                    let far = if let Some((alt, age)) = baro {
                        Some(((x - alt).abs() as f64) > 150.0 + 100.0 * age)
                    } else {
                        gnss.map(|(alt, age)| ((x - alt).abs() as f64) > 650.0 + 100.0 * age)
                    };
                    if let Some(far) = far {
                        compared = true;
                        differs |= far;
                        alt_known |= !far;
                    }
                }
                modeac::DwellAlt::Empty => {
                    if baro.is_some() || gnss.is_some() {
                        compared = true;
                        differs = true;
                    }
                }
                modeac::DwellAlt::Unknown => {}
            }
            if differs {
                continue;
            }
            if compared {
                return modeac::Verdict::ModeS;
            }
            if (a.level_db - d.level_db).abs() <= 4.0 {
                held = true;
            }
        }
        // The code of one aircraft and the altitude of another: the replies
        // of two Mode S aircraft heard in the same dwell (seen on the air:
        // an aircraft at 21000 ft and one descending through 7600 ft), not a
        // third aircraft.
        if code_known && alt_known {
            return modeac::Verdict::ModeS;
        }
        if held {
            modeac::Verdict::HeldBack
        } else {
            modeac::Verdict::Free
        }
    }
}

/// Largest plausible move between two fixes: 2 km plus 0.5 km/s (970 kt).
fn plausible(from: &Position, to: (f64, f64), t: f64) -> bool {
    cpr::distance_km((from.lat, from.lon), to) <= 2.0 + 0.5 * (t - from.time).max(0.0)
}

fn in_range(rx: Option<(f64, f64)>, p: (f64, f64)) -> bool {
    rx.is_none_or(|r| cpr::distance_km(r, p) <= MAX_RANGE_KM)
}

/// Airborne position from one frame. None = no fix possible yet; Err = a fix
/// was computed and rejected.
fn airborne_fix(a: &mut Aircraft, c: (u32, u32), odd: bool, t: f64, rx: Option<(f64, f64)>) -> Option<Result<Position, ()>> {
    if odd {
        a.odd = Some((c.0, c.1, t));
    } else {
        a.even = Some((c.0, c.1, t));
    }
    let make = |p: (f64, f64), source| Position { lat: p.0, lon: p.1, time: t, surface: false, source };
    let last = a.position.filter(|p| !p.surface && t - p.time <= EXPIRY_S);
    let pair = match (a.even, a.odd) {
        (Some(e), Some(o)) if (e.2 - o.2).abs() <= PAIR_MAX_S => Some(((e.0, e.1), (o.0, o.1))),
        _ => None,
    };
    // Global fix: when there is no trusted track yet, or to confirm one that
    // came from the receiver position.
    if let Some((e, o)) = pair {
        if last.is_none_or(|p| p.source == PosSource::Receiver) {
            return Some(match cpr::global_airborne(e, o, odd) {
                Some(p) if in_range(rx, p) && last.is_none_or(|l| l.source == PosSource::Receiver || plausible(&l, p, t)) => Ok(make(p, PosSource::Global)),
                _ => Err(()),
            });
        }
    }
    if let Some(l) = last {
        let p = cpr::local((l.lat, l.lon), c, odd, false);
        if plausible(&l, p, t) && in_range(rx, p) {
            return Some(Ok(make(p, if l.source == PosSource::Receiver { PosSource::Receiver } else { PosSource::Local })));
        }
        // Lost the track: a new global fix is needed.
        a.position = None;
        return Some(Err(()));
    }
    let r = rx?;
    let p = cpr::local(r, c, odd, false);
    Some(if in_range(rx, p) { Ok(make(p, PosSource::Receiver)) } else { Err(()) })
}

/// Surface position: local decoding only, against the last position or the
/// receiver.
fn surface_fix(a: &mut Aircraft, c: (u32, u32), odd: bool, t: f64, rx: Option<(f64, f64)>) -> Option<Result<Position, ()>> {
    let last = a.position.filter(|p| t - p.time <= EXPIRY_S);
    let (r, source) = match (last, rx) {
        (Some(l), _) => ((l.lat, l.lon), PosSource::Local),
        (None, Some(r)) => (r, PosSource::Receiver),
        (None, None) => return None,
    };
    let p = cpr::local(r, c, odd, true);
    let ok = cpr::distance_km(r, p) <= 45.0 && last.is_none_or(|l| plausible(&l, p, t));
    Some(if ok { Ok(Position { lat: p.0, lon: p.1, time: t, surface: true, source }) } else { Err(()) })
}
