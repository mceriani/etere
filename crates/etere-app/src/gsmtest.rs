//! `--gsm-test`: GSM cell information (timeslot 0 of the cell's
//! information carrier) of a recording, or noise.
//!
//! `etere --gsm-test --iq-file <f.iq> [--vfo MHz] [--seconds N] [--blocks] [--full] [--chunk N]`
//! `etere --gsm-test --noise <s> --rate <MS/s>`
//!
//! Area code, routing area code and cell identity are printed masked
//! (every digit but the last replaced by `*`, short values hidden whole) unless `--full`. Paging
//! requests are only counted. The text and the octets of public messages
//! (cell broadcast) are printed only with `--full`.

use etere_dsp::gsm::msg::{Kind, Si3Rest};
use etere_dsp::gsm::synth::Rng;
use etere_dsp::gsm::{self, GsmConfig, GsmDecoder, GsmEvent, State};
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    seconds: Option<f64>,
    blocks: bool,
    full: bool,
    chunk: usize,
    noise_s: Option<f64>,
    rate: Option<f64>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { chunk: 262_144, ..Default::default() };
    let mut it = args.iter();
    let num = |v: &str, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"));
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--gsm-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(&value("--vfo")?, "--vfo")? * 1e6),
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--blocks" => o.blocks = true,
            "--full" => o.full = true,
            "--chunk" => {
                let c = num(&value("--chunk")?, "--chunk")?;
                if !(1.0..=1e8).contains(&c) {
                    return Err("--chunk: 1 to 100000000 samples".into());
                }
                o.chunk = c as usize;
            }
            "--noise" => o.noise_s = Some(num(&value("--noise")?, "--noise")?),
            "--rate" => o.rate = Some(num(&value("--rate")?, "--rate")? * 1e6),
            other => return Err(format!("invalid option with --gsm-test: {other}")),
        }
    }
    if o.iq.is_none() && o.noise_s.is_none() {
        return Err("--gsm-test wants --iq-file <file.iq> or --noise <s> --rate <MS/s>".into());
    }
    Ok(o)
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    match run_inner(&o) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

const RATES: [f64; 7] = [2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6];

/// Source of interleaved i8 samples.
enum Source {
    File(std::fs::File, u64),
    Noise(Rng, u64),
}

impl Source {
    /// Fills `buf` (even length); returns the bytes written, 0 at the end.
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, String> {
        match self {
            Source::File(f, left) => {
                let want = ((*left).min(buf.len() as u64) as usize) & !1;
                if want == 0 {
                    return Ok(0);
                }
                let mut got = 0;
                while got < want {
                    let n = f.read(&mut buf[got..want]).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    got += n;
                }
                let got = got & !1;
                *left -= got as u64;
                Ok(got)
            }
            Source::Noise(rng, left) => {
                let want = ((*left).min(buf.len() as u64) as usize) & !1;
                for v in buf[..want].chunks_mut(2) {
                    let (a, b) = rng.gauss();
                    v[0] = (a * 10.0).round().clamp(-128.0, 127.0) as i8 as u8;
                    v[1] = (b * 10.0).round().clamp(-128.0, 127.0) as i8 as u8;
                }
                *left -= want as u64;
                Ok(want)
            }
        }
    }
}

fn run_inner(o: &Opts) -> Result<(), String> {
    let (rate, centre, mut src, name) = if let Some(path) = &o.iq {
        let meta_path = path.with_extension("meta");
        let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
        let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
        let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
        (rate, centre, Source::File(f, limit), path.display().to_string())
    } else {
        let rate = o.rate.ok_or("--noise wants --rate <MS/s>")?;
        let secs = o.noise_s.unwrap_or(0.0);
        (rate, 950e6, Source::Noise(Rng(12345), (secs * rate * 2.0) as u64), format!("Gaussian noise (10 RMS counts in each component), {secs:.0} s"))
    };
    if !RATES.iter().any(|&r| (r - rate).abs() < 1.0) {
        return Err(format!("sample rate {rate} not expected"));
    }
    let offset = o.vfo_hz.map(|v| v - centre).unwrap_or(0.0);
    let cfg = GsmConfig::new(rate, centre, offset);
    if (cfg.carrier_hz() - centre).abs() > 0.45 * rate - 150e3 {
        return Err(format!("{:.4} MHz is outside the recording (centre {:.4} MHz)", cfg.carrier_hz() / 1e6, centre / 1e6));
    }
    let mut dec = GsmDecoder::new(cfg);
    let carrier = dec.carrier_hz();
    let chan = dec.arfcn().map(|n| format!("channel {n}")).unwrap_or_else(|| "no channel number".into());
    println!(
        "GSM from {name}: centre {:.4} MHz, {:.1} MS/s; carrier read {:.1} MHz ({chan}), {:+.1} kHz from the centre",
        centre / 1e6,
        rate / 1e6,
        carrier / 1e6,
        (carrier - centre) / 1e3
    );
    let mut buf = vec![0u8; 2 * o.chunk];
    let mut ib: Vec<i8> = Vec::with_capacity(2 * o.chunk);
    let mut out: Vec<GsmEvent> = Vec::new();
    let mut done = 0u64;
    let (mut cpu_search, mut cpu_locked) = (0.0f64, 0.0f64);
    let mut ever_locked = false;
    let mut no_cell = false;
    loop {
        let n = src.read(&mut buf)?;
        let st0 = dec.stats();
        let c0 = thread_cpu_s();
        if n == 0 {
            dec.flush(&mut out);
        } else {
            ib.clear();
            ib.extend(buf[..n].iter().map(|&v| v as i8));
            dec.process_iq(&ib, &mut out);
        }
        let cpu = thread_cpu_s() - c0;
        let st1 = dec.stats();
        // CPU of the call shared by the stream time spent in each state.
        let (ds, dl) = (st1.searching_s - st0.searching_s, st1.locked_s - st0.locked_s);
        if ds + dl > 0.0 {
            cpu_search += cpu * ds / (ds + dl);
            cpu_locked += cpu * dl / (ds + dl);
        } else {
            cpu_search += cpu;
        }
        done += n as u64;
        for e in out.drain(..) {
            match e {
                GsmEvent::State { time, state } => {
                    ever_locked |= state == State::Locked;
                    println!("state {time:.4} s: {}", state.label());
                }
                GsmEvent::NoCell { time } => {
                    no_cell = true;
                    println!("state {time:.4} s: no cell information on this carrier (searching for {:.0} s)", gsm::NO_CELL_S);
                }
                GsmEvent::Sync { .. } | GsmEvent::CbListed(_) => {}
                GsmEvent::CbBlock(b) => {
                    if o.blocks {
                        println!("{}", b.line(o.full));
                    }
                }
                GsmEvent::CbPage(p) => {
                    if o.blocks {
                        println!("{}", p.line(o.full));
                    }
                }
                GsmEvent::Block(b) => {
                    if o.blocks {
                        match (&b.octets, o.full) {
                            (Some(oct), true) => println!("{} {}", b.line(), oct.iter().map(|x| format!("{x:02x}")).collect::<String>()),
                            _ => println!("{}", b.line()),
                        }
                    }
                }
            }
        }
        if n == 0 {
            break;
        }
    }
    let secs = done as f64 / 2.0 / rate;
    report(&dec, o.full, secs, ever_locked, no_cell);
    let st = dec.stats();
    let pc = |c: f64, s: f64| if s > 0.0 { format!("{:.2} % of a core ({:.2} s of CPU for {:.1} s)", 100.0 * c / s, c, s) } else { "-".into() };
    println!("CPU time of the decoder for each second of signal: searching {}; locked {}", pc(cpu_search, st.searching_s), pc(cpu_locked, st.locked_s));
    Ok(())
}

/// Every digit but the last replaced by `*`; a value of one or two digits is hidden whole.
fn mask(v: u32, full: bool) -> String {
    let s = v.to_string();
    if full {
        return s;
    }
    let n = s.len();
    s.chars().enumerate().map(|(i, c)| if i + 1 < n || n < 3 { '*' } else { c }).collect()
}

fn yes(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

fn freqs(list: &[u16]) -> String {
    if list.is_empty() {
        return "none".into();
    }
    list.iter().map(|&n| gsm::channel_text(n).trim_end_matches(" MHz").to_string()).collect::<Vec<_>>().join(", ")
}

fn report(dec: &GsmDecoder, full: bool, secs: f64, ever_locked: bool, no_cell: bool) {
    let st = dec.stats();
    let info = dec.info();
    println!("RESULT");
    println!("read: {secs:.1} s");
    if !ever_locked {
        println!("cell: {}", if no_cell { "no cell information on this carrier" } else { "none found" });
    }
    println!("frequency-correction bursts found while searching: {}", st.tones_found);
    println!("synchronisation bursts: valid {} / tried {}", st.sync_valid, st.sync_tried);
    let pct = |a: u64, b: u64| if b > 0 { format!("{:.1} %", 100.0 * a as f64 / b as f64) } else { "-".into() };
    println!("blocks: valid {} / read {} ({})", st.blocks_valid, st.blocks_read, pct(st.blocks_valid, st.blocks_read));
    println!("training-sequence bit errors: {} / {} ({})", st.train_errors, st.train_bits, pct(st.train_errors, st.train_bits));
    println!("frame-number steps consistent: {} (not consistent {})", st.fn_consistent, st.fn_inconsistent);
    if let Some(s) = &info.sync {
        let (bsic, f) = s.value;
        println!("colour code: {} (network colour {}, station colour {})", bsic, bsic >> 3, bsic & 7);
        println!("frame number (last read): {f}");
    }
    let mut kinds: Vec<(Kind, u64)> = info.kinds.iter().map(|(k, v)| (*k, *v)).collect();
    kinds.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let ks: Vec<String> = kinds.iter().map(|(k, v)| format!("{} x{v}", k.label())).collect();
    println!("messages: {}", if ks.is_empty() { "none".into() } else { ks.join(", ") });
    let band_1800 = dec.arfcn().is_some_and(gsm::is_1800);
    let lai = info.si3.as_ref().map(|s| s.value.lai).or(info.si4.as_ref().map(|s| s.value.lai));
    if let Some(l) = lai {
        let country = gsm::country_name(l.mcc).map(|c| format!(", {c}")).unwrap_or_default();
        let op = gsm::operator_name(l.mcc, l.mnc).map(|c| format!(", {c}")).unwrap_or_default();
        println!("network: {}{country}{op}", l.network());
        println!("area code: {}", mask(l.lac as u32, full));
    }
    if let Some(s) = &info.si3 {
        let v = &s.value;
        println!("cell identity: {}", mask(v.cell_id as u32, full));
        let c = &v.control;
        println!("attach allowed: {}", yes(c.attach));
        println!("MSC release 99 or later: {}", yes(c.mscr));
        println!("access grant blocks: {}", c.ag_blocks);
        println!(
            "CCCH-CONF: {} ({})",
            c.ccch_conf,
            if c.combined() { "timeslot 0 shared with dedicated channels" } else { "timeslot 0 not shared" }
        );
        println!("paging multiframes: {}", c.pa_mfrms + 2);
        println!(
            "periodic update T3212: {}",
            if c.t3212 == 0 { "0 (none)".to_string() } else { format!("{} ({} min)", c.t3212, c.t3212 as u32 * 6) }
        );
        let op = &v.options;
        println!("power control: {}", yes(op.power_control));
        println!(
            "discontinuous transmission: code {} ({})",
            op.dtx,
            ["phones may use it", "phones shall use it", "phones shall not use it", "reserved"][op.dtx as usize & 3]
        );
        println!("link timeout (RADIO_LINK_TIMEOUT): {} blocks", 4 * (op.radio_link_timeout as u32 + 1));
        println!("DN indicator: {}", yes(op.dn_ind));
        print_selection(&v.selection, band_1800, "");
        print_rach(&v.rach, "");
        print_rest(&v.rest);
    }
    if let Some(s) = &info.si4 {
        let v = &s.value;
        if v.selection != info.si3.as_ref().map(|x| x.value.selection).unwrap_or_default() {
            print_selection(&v.selection, band_1800, "SI 4 ");
        }
        match &v.cbch {
            Some(c) => {
                let place = if c.hopping {
                    let (m, h) = c.maio_hsn.unwrap_or_default();
                    format!("hopping (MAIO {m}, HSN {h}), mobile allocation of {} octets", v.cbch_ma_len.unwrap_or(0))
                } else {
                    c.arfcn.map(gsm::channel_text).unwrap_or_default()
                };
                println!("public message channel: announced: {}, timeslot {}, training sequence {}, {place}", c.channel_label(), c.timeslot, c.tsc);
            }
            None => println!("public message channel: not announced"),
        }
    }
    if let Some(s) = &info.si1 {
        let l = &s.value.cells;
        println!("cell carriers (MHz): {} ({})", freqs(&l.arfcns), l.format.map(|f| f.label()).unwrap_or("reserved format"));
        print_rach(&s.value.rach, "SI 1 ");
    }
    let nb = info.neighbours();
    if info.si2.is_some() || info.si2bis.is_some() || info.si2ter.is_some() {
        println!("neighbour carriers: {} (MHz): {}", nb.len(), freqs(&nb));
        for (name, s) in [("SI 2", &info.si2), ("SI 2bis", &info.si2bis), ("SI 2ter", &info.si2ter)] {
            if let Some(s) = s {
                let v = &s.value;
                let mut extra = format!("{} carriers, {}, BA-IND {}", v.neighbours.arfcns.len(), v.neighbours.format.map(|f| f.label()).unwrap_or("reserved format"), v.ba_ind as u8);
                if name != "SI 2ter" {
                    extra += &format!(", EXT-IND {}", v.ext_ind as u8);
                }
                if let Some(m) = v.multiband {
                    extra += &format!(", multiband reporting {m}");
                }
                println!("{name}: {extra}");
            }
        }
        if let Some(n) = info.si2.as_ref().and_then(|s| s.value.ncc_permitted) {
            let list: Vec<String> = (0..8).filter(|i| n >> i & 1 == 1).map(|i| i.to_string()).collect();
            println!("permitted network colours: {}", if list.is_empty() { "none".into() } else { list.join(", ") });
        }
    }
    if let Some(s) = &info.si2quater {
        let v = &s.value;
        println!("SI 2quater: index {} of count {} (BA-IND {}, 3G BA-IND {}, MP change mark {}); lists inside not read", v.index, v.count, v.ba_ind, v.ba_ind_3g, v.mp_change_mark);
    }
    if let Some(s) = &info.si13 {
        let v = &s.value;
        if !v.present {
            println!("SI 13: present, rest octets empty");
        } else {
            let mut t = format!("SI 13: BCCH change mark {}, SI change field {}", v.bcch_change_mark, v.si_change_field);
            if let Some(m) = v.si13_change_mark {
                t += &format!(", SI 13 change mark {m}, GPRS mobile allocation present (not read further)");
            }
            if v.pbcch == Some(true) {
                t += ", PBCCH present (not read further)";
            }
            println!("{t}");
            if let Some(r) = v.rac {
                println!("routing area code: {}", mask(r as u32, full));
            }
            if let Some(x) = v.spgc_ccch_sup {
                println!("SPGC_CCCH_SUP: {}", yes(x));
            }
            if let Some(x) = v.priority_access_thr {
                println!("PRIORITY_ACCESS_THR: {x}");
            }
            if let Some(x) = v.network_control_order {
                println!("NETWORK_CONTROL_ORDER: NC{}", if x == 3 { 0 } else { x });
            }
        }
    }
    let ids = &info.ids;
    println!("identities paged: permanent x{}, temporary x{}, other x{}, none x{}", ids.imsi, ids.tmsi, ids.other, ids.none);
    let asg: Vec<String> = [Kind::ImmAssignment, Kind::ImmAssignmentExt, Kind::ImmAssignmentReject].iter().map(|k| format!("{} x{}", k.label(), info.kinds.get(k).copied().unwrap_or(0))).collect();
    println!("assignments: {} ({})", info.assignments, asg.join(", "));
    if st.locked_s > 0.0 {
        let m = st.locked_s / 60.0;
        println!(
            "activity in each minute (locked time): identities paged permanent {:.1}, temporary {:.1}, other {:.1}; assignments {:.1}",
            ids.imsi as f64 / m,
            ids.tmsi as f64 / m,
            ids.other as f64 / m,
            info.assignments as f64 / m
        );
    }
    match (info.freq_error_hz(), dec.receiver_ppm()) {
        (Some(e), Some(p)) => println!("frequency error of the carrier: {e:+.0} Hz (receiver {p:+.2} ppm, {} measurements)", info.freq_err_n),
        _ => println!("frequency error of the carrier: -"),
    }
    match dec.snr_db() {
        Some(s) => println!("S/N estimate: {s:.1} dB (symbol-rate bandwidth)"),
        None => println!("S/N estimate: -"),
    }
    let ch = dec.cb_channel();
    if ch.is_read() {
        println!(
            "public message channel: {}; blocks valid {} of {}; public-message blocks {}, other protocol {}",
            ch.words(),
            st.cb_valid,
            st.cb_read,
            st.cb_public,
            st.cb_other
        );
    } else {
        println!("public message channel: {}", ch.words());
    }
    for m in info.cb.listed() {
        println!("{}", m.line(full));
    }
}

fn print_selection(s: &etere_dsp::gsm::msg::CellSelection, band_1800: bool, prefix: &str) {
    println!("{prefix}reselection hysteresis: code {} ({} dB)", s.hysteresis, 2 * s.hysteresis as u32);
    println!("{prefix}maximum power code of phones: {} ({} dBm)", s.max_power, gsm::max_power_dbm(s.max_power, band_1800));
    println!("{prefix}ACS: {}; NECI: {}", yes(s.acs), yes(s.neci));
    println!("{prefix}minimum access level code: {} ({} dBm)", s.rxlev_min, gsm::rxlev_dbm(s.rxlev_min));
}

fn print_rach(r: &etere_dsp::gsm::msg::RachControl, prefix: &str) {
    println!("{prefix}maximum retransmissions code: {} ({})", r.max_retrans, r.retransmissions());
    println!("{prefix}tx-integer: {} ({} slots)", r.tx_integer, r.tx_slots());
    println!("{prefix}cell barred: {}", yes(r.barred));
    println!("{prefix}re-establishment allowed: {}", yes(r.reestablishment_allowed));
    println!("{prefix}emergency calls allowed for all: {}", yes(r.emergency_allowed));
    let cl: Vec<String> = (0..16).filter(|&i| i != 10 && r.barred_classes >> i & 1 == 1).map(|i: u32| i.to_string()).collect();
    println!("{prefix}barred access classes: {}", if cl.is_empty() { "none".into() } else { cl.join(", ") });
}

fn print_rest(r: &Si3Rest) {
    let opt = |v: Option<bool>| v.map(yes).unwrap_or("-");
    match r.selection {
        Some(s) => println!(
            "selection parameters: CBQ {}, reselect offset {} ({} dB), temporary offset {}, penalty time {}",
            s.cbq,
            s.reselect_offset,
            2 * s.reselect_offset as u32,
            s.temporary_offset,
            s.penalty_time
        ),
        None => println!("selection parameters: none"),
    }
    match r.power_offset {
        Some(p) => println!("power offset: code {p}"),
        None => println!("power offset: none"),
    }
    println!("SI 2ter indicator: {}", opt(r.si2ter));
    println!("early classmark sending allowed: {}", opt(r.early_classmark));
    match r.scheduling_where {
        Some(Some(w)) => println!("scheduling (SI 9): WHERE {w}"),
        Some(None) => println!("scheduling (SI 9): none"),
        None => println!("scheduling (SI 9): -"),
    }
    match r.gprs {
        Some(Some((c, p))) => println!("GPRS: routing colour {c}, SI 13 position {p}"),
        Some(None) => println!("GPRS: not supported"),
        None => println!("GPRS: -"),
    }
    println!("3G early classmark restriction: {}", opt(r.early_classmark_3g_restriction));
    match r.si2quater {
        Some(Some(p)) => println!("SI 2quater indicator: yes, position {p}"),
        Some(None) => println!("SI 2quater indicator: no"),
        None => println!("SI 2quater indicator: -"),
    }
}

/// CPU time (user + kernel) of the calling thread, in seconds.
#[cfg(windows)]
fn thread_cpu_s() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: four valid out pointers to FILETIME; pseudo-handle of this thread.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    if ok == 0 {
        return 0.0;
    }
    let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 * 1e-7;
    t(k) + t(u)
}

#[cfg(not(windows))]
fn thread_cpu_s() -> f64 {
    0.0
}
