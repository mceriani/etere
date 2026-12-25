//! `--tetra-test --iq-file <rec.iq> --vfo <MHz> [--seconds <s>]`: TETRA
//! downlink recognition on one channel of a recording, as fast as the CPU
//! allows (file playback only, no real-time pacing).
//!
//! Besides the whole run, the channel is cut into pieces of
//! [`PIECE_SECONDS`] (the scan's snapshot length) every 50 ms, each analysed
//! from a fresh state, to measure the burst hits one piece gives.
//!
//! The bursts also go through the lower MAC ([`LowerMac`]: BSCH, AACH,
//! BNCH, SCH/HD, SCH/F with exact CRC) and the upper MAC / LLC / CMCE
//! ([`etere_dsp::tetra_pdu`]): the summary lists block counts, the SYSINFO
//! of the cell, the downlink usage, the MAC PDU types, encryption modes,
//! calls and SDS. Clear signalling only; encrypted parts are counted, never
//! interpreted. `ETERE_TETRA_TRACE` also prints one line per PDU.
//!
//! Traffic (feature `tetra-voice`, options in [`TchOptions`]): the traffic
//! slots go through the encryption rule and the TCH/S channel decoder
//! ([`etere_dsp::tetra_voice`]); a summary per timeslot is printed. The
//! speech frames of one timeslot can be written in the input format of the
//! reference speech decoder (`--tch-bits`), the full slots' soft bits in
//! that of the reference channel decoder (`--tch-soft`). There is no ACELP
//! speech decoder in this build, so `--tch-wav` writes nothing and says so.

use std::io::Read;
use std::process::ExitCode;
use std::time::Instant;

use etere_dsp::digitext::{self, yes};
use etere_dsp::tetra::{recognise_piece, Seq, Tetra, TetraStats, PIECE_MIN_BURSTS, PIECE_SECONDS};
use etere_dsp::tetra_mac::{BlockCount, LowerMac};
use etere_dsp::tetra_pdu::{cmce_name, SysInfo, LLC_NAMES, MLE_NAMES};
use etere_dsp::{Complex32, Ddc};

use crate::source::file::Recording;

/// DDC target rate: at least 4 samples per symbol (the DDC picks the
/// nearest integer decimation above it).
const WORK_RATE: f64 = 4.0 * etere_dsp::tetra::SYMBOL_RATE;
/// Step between the analysed pieces, s.
const PIECE_STEP_S: f64 = 0.05;

fn line(label: &str, s: &TetraStats, secs: f64) {
    let r = |n: u64| n as f64 / secs.max(1e-9);
    println!(
        "{label}: q {:.1}/s, n {:.1}/s, p {:.1}/s, y {:.1}/s | bursts n {:.1}/s, p {:.1}/s, sync {:.1}/s | carrier {:+.0} Hz, symbols {:.1}/s, phase error {:.1} degrees",
        r(s.seq_hits[Seq::Q as usize]),
        r(s.seq_hits[Seq::N as usize]),
        r(s.seq_hits[Seq::P as usize]),
        r(s.seq_hits[Seq::Y as usize]),
        r(s.burst_hits[0]),
        r(s.burst_hits[1]),
        r(s.burst_hits[2]),
        s.carrier_offset_hz,
        s.symbol_rate,
        s.phase_error_deg,
    );
}

fn comma(v: f64, decimals: usize) -> String {
    format!("{v:.decimals$}")
}

/// Traffic options of `--tetra-test`.
#[derive(Clone, Debug, Default)]
pub struct TchOptions {
    /// `--tch-slot <1-4>`: the timeslot written to the files (default: the
    /// first that carries traffic).
    pub slot: Option<u8>,
    /// `--tch-bits <file>`: speech frames, reference speech decoder input.
    pub bits: Option<std::path::PathBuf>,
    /// `--tch-soft <file>`: full slots, reference channel decoder input.
    pub soft: Option<std::path::PathBuf>,
    /// `--tch-wav <file>`: decoded speech (needs an ACELP decoder).
    pub wav: Option<std::path::PathBuf>,
    /// `--tch-decl <file>`: traffic assignments and encryption
    /// declarations, one line each (speech period;event;...).
    pub decl: Option<std::path::PathBuf>,
}

impl TchOptions {
    #[cfg_attr(feature = "tetra-voice", allow(dead_code))]
    pub fn any(&self) -> bool {
        self.slot.is_some() || self.bits.is_some() || self.soft.is_some() || self.wav.is_some() || self.decl.is_some()
    }
}

pub fn run(rec: &Recording, vfo_hz: f64, seconds: f64, tch: &TchOptions) -> ExitCode {
    let mut f = match std::fs::File::open(&rec.path) {
        Ok(f) => f,
        Err(e) => {
            println!("ERROR: {}: {e}", rec.path.display());
            return ExitCode::from(2);
        }
    };
    let total = ((seconds * rec.rate as f64) as u64 * 2).min(rec.bytes);
    let mut ddc = Ddc::new(rec.rate as f64, WORK_RATE, vfo_hz - rec.centre_hz as f64);
    let fs = ddc.output_rate();
    let mut tetra = Tetra::new(fs);
    tetra.enable_bursts();
    let mut mac = LowerMac::new();
    #[cfg(feature = "tetra-voice")]
    let mut voice = voice::Writer::new(tch, &mut mac);
    #[cfg(not(feature = "tetra-voice"))]
    if tch.any() {
        println!("traffic options (--tch-*) ignored: this version is built without TETRA traffic decoding (feature \"tetra-voice\")");
    }
    let dump_path = std::env::var_os("ETERE_TETRA_DUMP");
    let mut dump = String::new();
    if dump_path.is_some() {
        tetra.enable_dump();
    }
    let mut raw = vec![0u8; 1 << 18];
    let mut bb: Vec<Complex32> = Vec::new();
    let mut all: Vec<Complex32> = Vec::new();
    let mut done = 0u64;
    let mut next_report = 1.0f64;
    let (mut cpu_ddc, mut cpu_tetra, mut cpu_mac) = (0.0f64, 0.0f64, 0.0f64);
    let mut seen_valid = 0u64;
    let trace = std::env::var_os("ETERE_TETRA_TRACE").is_some();
    mac.upper.trace = trace;
    while done < total {
        let n = ((total - done) as usize).min(raw.len());
        if let Err(e) = f.read_exact(&mut raw[..n]) {
            println!("ERROR reading: {e}");
            return ExitCode::from(2);
        }
        done += n as u64;
        let t0 = Instant::now();
        let iq: Vec<i8> = raw[..n].iter().map(|&b| b as i8).collect();
        bb.clear();
        ddc.process(&iq, &mut bb);
        let t1 = Instant::now();
        tetra.process(&bb);
        let t2 = Instant::now();
        for b in tetra.take_bursts() {
            mac.process(&b);
        }
        #[cfg(feature = "tetra-voice")]
        voice.drain(&mut mac);
        cpu_ddc += (t1 - t0).as_secs_f64();
        cpu_tetra += (t2 - t1).as_secs_f64();
        cpu_mac += t2.elapsed().as_secs_f64();
        if trace {
            for l in mac.upper.log.drain(..) {
                println!("{:6.2} s  {l}", done as f64 / 2.0 / rec.rate as f64);
            }
        }
        all.extend_from_slice(&bb);
        for burst in tetra.take_dump() {
            for z in burst {
                dump.push_str(&format!("{:.4} {:.4} ", z.re, z.im));
            }
            dump.push('\n');
        }
        let t = done as f64 / 2.0 / rec.rate as f64;
        let s = tetra.stats();
        if trace {
            if s.bsch_valid > seen_valid {
                if let Some(p) = s.last_sync {
                    println!(
                        "{t:6.2} s  SYNC: MCC {} MNC {} colour code {}, timeslot {} frame {} multiframe {}, system code {}",
                        p.mcc, p.mnc, p.colour_code, p.timeslot, p.frame, p.multiframe, p.system_code
                    );
                }
            }
            if t >= next_report {
                line(&format!("{t:5.1} s"), &s, t);
                next_report += 1.0;
            }
        }
        seen_valid = s.bsch_valid;
    }
    if let Some(p) = dump_path {
        if let Err(e) = std::fs::write(&p, &dump) {
            println!("ERROR: {e}");
        }
    }
    let secs = done as f64 / 2.0 / rec.rate as f64;
    let s = tetra.stats();
    let bursts: u64 = s.burst_hits.iter().sum();
    let rate = bursts as f64 / secs.max(1e-9);
    let mhz = comma(vfo_hz / 1e6, 4);
    match s.network {
        Some(id) => println!(
            "TETRA at {mhz} MHz: syncs {bursts} ({}/s), valid BSCH {} of {}, network {}-{}, colour code {}",
            comma(rate, 1),
            s.bsch_valid,
            s.bsch_tried,
            id.mcc,
            id.mnc,
            id.colour_code
        ),
        None if rate * PIECE_SECONDS >= PIECE_MIN_BURSTS as f64 => println!(
            "TETRA at {mhz} MHz: recognised from the sync, network not read (syncs {bursts} ({}/s), valid BSCH {} of {})",
            comma(rate, 1),
            s.bsch_valid,
            s.bsch_tried
        ),
        None => println!("TETRA at {mhz} MHz: not recognised (syncs {bursts}, valid BSCH {} of {})", s.bsch_valid, s.bsch_tried),
    }
    line("training sequences", &s, secs);
    if let Some(p) = s.last_sync {
        println!(
            "last valid SYNC: MCC {} MNC {} colour code {}, timeslot {} frame {} multiframe {}, system code {}",
            p.mcc, p.mnc, p.colour_code, p.timeslot, p.frame, p.multiframe, p.system_code
        );
    }
    // Pieces of the scan's snapshot length.
    let plen = (PIECE_SECONDS * fs).round() as usize;
    let step = (PIECE_STEP_S * fs).round() as usize;
    let (mut pmin, mut pmax, mut pn, mut pok) = (u64::MAX, 0u64, 0usize, 0usize);
    let mut start = 0usize;
    while start + plen <= all.len() {
        let (n, ok) = recognise_piece(&all[start..start + plen], fs);
        pmin = pmin.min(n);
        pmax = pmax.max(n);
        pn += 1;
        pok += ok as usize;
        start += step;
    }
    if pn > 0 {
        println!(
            "pieces of {} s (every {} s, {pn} pieces): bursts per piece minimum {pmin}, maximum {pmax}; recognised (>= {PIECE_MIN_BURSTS}) {pok} of {pn}",
            comma(PIECE_SECONDS, 2),
            comma(PIECE_STEP_S, 2)
        );
    }
    mac_report(&mac, vfo_hz + s.carrier_offset_hz);
    #[cfg(feature = "tetra-voice")]
    voice.finish(&mac, secs);
    println!(
        "computing time per second of channel: TETRA {} ms, MAC {} ms, DDC from {} MS/s {} ms (working sample rate {:.0} Hz)",
        comma(1000.0 * cpu_tetra / secs.max(1e-9), 1),
        comma(1000.0 * cpu_mac / secs.max(1e-9), 2),
        comma(rec.rate as f64 / 1e6, 0),
        comma(1000.0 * cpu_ddc / secs.max(1e-9), 1),
        fs
    );
    println!(
        "real-time factor of decoding one carrier (demodulator + MAC, without DDC): {} (={} % of a core); with the DDC {} %",
        comma((cpu_tetra + cpu_mac) / secs.max(1e-9), 4),
        comma(100.0 * (cpu_tetra + cpu_mac) / secs.max(1e-9), 2),
        comma(100.0 * (cpu_tetra + cpu_mac + cpu_ddc) / secs.max(1e-9), 2)
    );
    ExitCode::SUCCESS
}

fn pct(c: &BlockCount) -> String {
    if c.decoded == 0 {
        return format!("{}/0", c.crc_ok);
    }
    format!("{}/{} ({} %)", c.crc_ok, c.decoded, comma(100.0 * c.crc_ok as f64 / c.decoded as f64, 1))
}

fn sysinfo_line(s: &SysInfo) -> String {
    format!(
        "main carrier {}, band {}, offset {} Hz, duplex spacing {}, reverse operation {}, secondary control channels {}, MS_TXPWR_MAX_CELL {}, RXLEV_ACCESS_MIN {}, ACCESS_PARAMETER {}, RADIO_DOWNLINK_TIMEOUT {}, follows {}, location area (LA) {}, subscriber classes {:#06x}, services {:#05x}: registration mandatory {}, voice {}, circuit data {}, SNDCP {}, the cell declares the encryption service: {}",
        s.main_carrier,
        s.band,
        s.offset_hz(),
        s.duplex_spacing,
        yes(s.reverse_operation),
        s.secondary_control_channels,
        s.ms_txpwr_max,
        s.rxlev_access_min,
        s.access_parameter,
        s.radio_downlink_timeout,
        if s.cck_flag { "CCK identifier" } else { "hyperframe number" },
        s.location_area,
        s.subscriber_class,
        s.services,
        yes(s.registration_mandatory()),
        yes(s.voice_service()),
        yes(s.circuit_data_service()),
        yes(s.sndcp_service()),
        yes(s.encryption_service()),
    )
}

fn counts<'a>(items: impl Iterator<Item = (&'a str, u64)>) -> String {
    let v: Vec<String> = items.filter(|x| x.1 > 0).map(|(n, k)| format!("{n} {k}")).collect();
    if v.is_empty() {
        "none".into()
    } else {
        v.join(", ")
    }
}

/// Lower and upper MAC summary; `measured_hz` the carrier the demodulator
/// locked to.
fn mac_report(mac: &LowerMac, measured_hz: f64) {
    let m = &mac.stats;
    println!(
        "bursts to the MAC: normal with sequence 1 {}, with sequence 2 {}, sync {}; discarded before the first valid BSCH {}",
        m.bursts[0], m.bursts[1], m.bursts[2], m.before_identity
    );
    println!(
        "blocks with exact CRC / decoded: BSCH {}, BNCH (SB2) {}, AACH (exact words RM(30,14)) {}, SCH/HD {}, SCH/F {}; AACH with 1-3 errors (not used) {}; traffic left: full slots {}, half slots {}",
        pct(&m.bsch),
        pct(&m.bnch),
        pct(&m.aach),
        pct(&m.sch_hd),
        pct(&m.sch_f),
        m.aach_near,
        m.tch_full,
        m.tch_half
    );
    let u = &mac.upper;
    let total: u64 = u.sysinfo.values().sum();
    println!("SYSINFO (only from blocks with exact CRC): {total} copies, {} different contents", u.sysinfo.len());
    let mut si: Vec<(&SysInfo, &u64)> = u.sysinfo.iter().collect();
    si.sort_by(|a, b| b.1.cmp(a.1));
    for (s, n) in &si {
        println!("  {n} agreeing copies: {}", sysinfo_line(s));
    }
    if let Some((s, _)) = si.first() {
        let nominal = s.main_carrier_hz();
        let d = nominal - measured_hz;
        println!(
            "nominal frequency from SYSINFO {} MHz, measured carrier {} MHz: nominal - measured {:+.0} Hz ({:+.2} ppm)",
            comma(nominal / 1e6, 6),
            comma(measured_hz / 1e6, 6),
            d,
            d / nominal * 1e6
        );
    }
    let us = &m.usage;
    let traffic: u64 = us[4..].iter().sum();
    let markers: Vec<String> = us.iter().enumerate().skip(4).filter(|x| *x.1 > 0).map(|(i, n)| format!("{i}: {n}")).collect();
    println!(
        "downlink channel usage (exact AACH, frames 1-17): unallocated {}, assigned control {}, common control {}, reserved {}, traffic {}{}; exact AACH in frame 18 (uplink only) {}",
        us[0],
        us[1],
        us[2],
        us[3],
        traffic,
        if markers.is_empty() { String::new() } else { format!(" (usage markers {})", markers.join(", ")) },
        m.aach_frame18
    );
    let p = &u.stats;
    println!(
        "MAC PDUs (from blocks with exact CRC, {} blocks): MAC-RESOURCE {} (plus {} null PDUs), MAC-FRAG {}, MAC-END {} (TM-SDUs reassembled {}), MAC-BROADCAST: SYSINFO {}, ACCESS-DEFINE {}, SYSINFO-DA {}, reserved {}; MAC-D-BLCK/supplementary {}",
        p.blocks, p.mac_resource, p.null_pdu, p.mac_frag, p.mac_end, p.reassembled, p.broadcast[0], p.broadcast[1], p.broadcast[2], p.broadcast[3], p.d_blck
    );
    println!(
        "encryption mode of the MAC-RESOURCE: 0 (clear) {}, 1 {}, 2 {}, 3 {}; MAC-FRAG/MAC-END of encrypted PDUs {}",
        p.mode[0], p.mode[1], p.mode[2], p.mode[3], p.encrypted_continuation
    );
    println!(
        "LLC ({} clear TM-SDUs, plus {} MAC PDUs without TM-SDU): {}; FCS exact {}, wrong {}",
        p.tm_sdu,
        p.empty_sdu,
        counts(LLC_NAMES.iter().zip(p.llc.iter()).map(|(n, k)| (*n, *k))),
        p.fcs_ok,
        p.fcs_bad
    );
    println!("MLE: {}", counts(MLE_NAMES.iter().zip(p.mle.iter()).map(|(n, k)| (*n, *k))));
    println!("CMCE: {}", counts(p.cmce.iter().enumerate().map(|(i, k)| (cmce_name(i), *k))));
    if p.not_decoded.is_empty() {
        println!("not decoded: none");
    } else {
        let v: Vec<String> = p.not_decoded.iter().map(|(r, n)| format!("{r} ({n})")).collect();
        println!("not decoded: {}", v.join("; "));
    }
    if !u.encrypted.is_empty() {
        let mut addrs: Vec<String> = u
            .encrypted
            .iter()
            .take(40)
            .map(|e| match e.address {
                Some(a) => format!(
                    "mode {} {} {}{}",
                    e.mode,
                    a.kind_name(),
                    a.value,
                    a.usage_marker.map(|m| format!(" marker {m}")).unwrap_or_default()
                ),
                None => format!("mode {} address not read", e.mode),
            })
            .collect();
        if u.encrypted.len() > 40 {
            addrs.push(format!("... {} more", u.encrypted.len() - 40));
        }
        println!("encrypted PDUs (mode != 0, clear header; the address may be an encrypted identity): {}", addrs.join("; "));
    }
    println!("calls seen in the clear signalling: {}", u.calls.len());
    for c in &u.calls {
        println!("  {}", digitext::tetra_call_text(c));
    }
    println!("status messages (D-STATUS): {}", u.status.len());
    for (from, to, st) in &u.status {
        println!("  {}", digitext::tetra_status_text(*from, *to, *st));
    }
    println!(
        "SDS: type 1 {}, type 2 {}, type 3 {}, type 4 {}",
        p.sds[0], p.sds[1], p.sds[2], p.sds[3]
    );
    for m in &u.sds {
        println!("  {}", digitext::tetra_sds_text(m));
    }
}

#[cfg(feature = "tetra-voice")]
mod voice {
    //! Traffic summary and files of `--tetra-test`.

    use std::io::Write;
    use std::time::Instant;

    use etere_dsp::tetra_mac::LowerMac;
    use etere_dsp::tetra_voice::TchDecoder;
    use etere_dsp::tetra_voice::etere_tetra_codec::refformat::{serial_frame, soft_slot};

    use super::{comma, TchOptions};

    pub struct Writer {
        slot: Option<u8>,
        bits: Option<(std::path::PathBuf, std::io::BufWriter<std::fs::File>)>,
        soft: Option<(std::path::PathBuf, std::io::BufWriter<std::fs::File>)>,
        wav: Option<std::path::PathBuf>,
        decl: Option<std::path::PathBuf>,
        /// Speech frames written so far to `bits` (the time axis).
        written: u64,
        /// Speech period of the first decoded frame (frame 0 of the file).
        first: Option<u64>,
        soft_slots: u64,
        cpu: f64,
        error: Option<String>,
    }

    fn create(p: &Option<std::path::PathBuf>, error: &mut Option<String>) -> Option<(std::path::PathBuf, std::io::BufWriter<std::fs::File>)> {
        let p = p.as_ref()?;
        match std::fs::File::create(p) {
            Ok(f) => Some((p.clone(), std::io::BufWriter::new(f))),
            Err(e) => {
                *error = Some(format!("{}: {e}", p.display()));
                None
            }
        }
    }

    impl Writer {
        pub fn new(o: &TchOptions, mac: &mut LowerMac) -> Self {
            let mut t = TchDecoder::new();
            t.keep_frames = o.bits.is_some();
            t.keep_soft = o.soft.is_some();
            if o.decl.is_some() {
                t.trace = Some(Vec::new());
            }
            mac.tch = Some(t);
            let mut error = None;
            let bits = create(&o.bits, &mut error);
            let soft = create(&o.soft, &mut error);
            Writer { slot: o.slot, bits, soft, wav: o.wav.clone(), decl: o.decl.clone(), written: 0, first: None, soft_slots: 0, cpu: 0.0, error }
        }

        fn chosen(&mut self, tn: u8) -> bool {
            *self.slot.get_or_insert(tn) == tn
        }

        /// Pads the speech frame file with bad frames up to frame `k`.
        fn pad_to(&mut self, k: u64) {
            if let Some((_, w)) = self.bits.as_mut() {
                let blank = serial_frame(true, &[0; 137]);
                while self.written < k {
                    if let Err(e) = w.write_all(&blank) {
                        self.error.get_or_insert(e.to_string());
                    }
                    self.written += 1;
                }
            }
        }

        pub fn drain(&mut self, mac: &mut LowerMac) {
            let t0 = Instant::now();
            let Some(t) = mac.tch.as_mut() else { return };
            let frames = std::mem::take(&mut t.frames);
            let soft = std::mem::take(&mut t.soft);
            for f in frames {
                if f.verdict == etere_dsp::tetra_voice::FrameVerdict::Encrypted || !self.chosen(f.tn) {
                    continue;
                }
                // Frame index on the recording's time axis: speech periods
                // from the first one seen.
                let first = *self.first.get_or_insert(f.period);
                let k = (f.period + f.index as u64).saturating_sub(first);
                if k < self.written {
                    continue;
                }
                self.pad_to(k);
                if let Some((_, w)) = self.bits.as_mut() {
                    if let Err(e) = w.write_all(&serial_frame(f.bfi, &f.bits)) {
                        self.error.get_or_insert(e.to_string());
                    }
                    self.written += 1;
                }
            }
            for (tn, _, s) in soft {
                if !self.chosen(tn) {
                    continue;
                }
                let scale = s.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-9);
                if let Some((_, w)) = self.soft.as_mut() {
                    if let Err(e) = w.write_all(&soft_slot(&s, scale)) {
                        self.error.get_or_insert(e.to_string());
                    }
                    self.soft_slots += 1;
                }
            }
            self.cpu += t0.elapsed().as_secs_f64();
        }

        pub fn finish(mut self, mac: &LowerMac, secs: f64) {
            let Some(t) = mac.tch.as_ref() else { return };
            if let (Some(p), Some(tr)) = (self.decl.as_ref(), t.trace.as_ref()) {
                let mut text = String::from("period;event;timeslot;marker;other\n");
                for l in tr {
                    text.push_str(l);
                    text.push('\n');
                }
                match std::fs::write(p, text) {
                    Ok(()) => println!("traffic assignments and declarations: {} lines in {}", tr.len(), p.display()),
                    Err(e) => println!("assignments and declarations not written: {e}"),
                }
            }
            for (i, s) in t.slots.iter().enumerate() {
                if s.full + s.half + s.stolen_halves == 0 {
                    continue;
                }
                let markers: Vec<String> = s.markers.iter().map(|(m, n)| format!("{m}: {n}")).collect();
                let verdict = if s.slots_encrypted > 0 {
                    format!("encrypted (declared by the network) in {} slots: {}", s.slots_encrypted, s.encrypted_source.as_deref().unwrap_or("?"))
                } else {
                    String::new()
                };
                let clear = if s.slots_clear > 0 { format!("clear (declared) in {} slots: {}", s.slots_clear, s.clear_source.as_deref().unwrap_or("?")) } else { String::new() };
                let undeclared = if s.slots_undeclared > 0 { format!("encryption not declared in {} slots", s.slots_undeclared) } else { String::new() };
                let verdicts: Vec<String> = [verdict, clear, undeclared].into_iter().filter(|x| !x.is_empty()).collect();
                println!(
                    "traffic timeslot {}: full slots {}, half slots (first half stolen) {}, half slots stolen by the signalling {}; usage markers {}; encryption: {}",
                    i + 1,
                    s.full,
                    s.half,
                    s.stolen_halves,
                    markers.join(", "),
                    verdicts.join("; ")
                );
                let bad = if s.frames > 0 { comma(100.0 * s.frames_bfi as f64 / s.frames as f64, 1) } else { "-".into() };
                println!(
                    "  voice frames decoded from the channel {} (bad frame indicator {} = {bad} %); frames given to the decoder: declared clear {}, not declared {}, declared encrypted {}; frames held back as encrypted {}",
                    s.frames, s.frames_bfi, s.frames_to_decoder_clear, s.frames_to_decoder_undeclared, s.frames_to_decoder_encrypted, s.frames_withheld
                );
            }
            if t.slots.iter().all(|s| s.full + s.half + s.stolen_halves == 0) {
                println!("traffic: no traffic slot");
            }
            if let Some((p, mut w)) = self.bits.take() {
                if let Err(e) = w.flush() {
                    self.error.get_or_insert(e.to_string());
                }
                println!(
                    "voice frames of timeslot {} written to {} (input of the reference voice decoder EN 300 395-2: BFI + 137 bits per frame, 16 bit little-endian), from the first traffic frame: {} frames of 30 ms = {} s, bad frames where there is no traffic",
                    self.slot.map_or("-".into(), |s| s.to_string()),
                    p.display(),
                    self.written,
                    comma(self.written as f64 * 0.03, 2)
                );
            }
            if let Some((p, mut w)) = self.soft.take() {
                if let Err(e) = w.flush() {
                    self.error.get_or_insert(e.to_string());
                }
                println!(
                    "full slots of timeslot {} written to {} (input of the reference channel decoder): {}",
                    self.slot.map_or("-".into(), |s| s.to_string()),
                    p.display(),
                    self.soft_slots
                );
            }
            if let Some(p) = &self.wav {
                println!(
                    "WAV not written ({}): this version does not contain the ACELP voice decoder; the frames can be decoded with the reference program (--tch-bits)",
                    p.display()
                );
            }
            if let Some(e) = &self.error {
                println!("ERROR in the traffic files: {e}");
            }
            println!(
                "computing time of the traffic (channel decoding and files) per second of channel: {} ms",
                comma(1000.0 * self.cpu / secs.max(1e-9), 3)
            );
        }
    }
}
