//! Replays a scan dump (`etere --scan-test ... --scan-dump <file>`) through
//! the scanner and prints the resulting log.
//!
//! ```text
//! scan_replay <dump> [--raster <Hz>] [--max-emission <Hz>] [--csv <out>]
//!             [--at <MHz> --span <kHz>]   per-chunk detections near a frequency
//!             [--timing]                  time of every pass (chunks + end_pass)
//!             [--removals]                every entry removed from the log, and why
//!             [--dets <file>]             every detection (pass;tuning;centre;peak;lo;hi;w;w6;snr)
//!             [--class-width <Hz>]        widest emission used for the class column
//! ```

use etere_dsp::scan::{EntryClass, NoiseStructureCriteria, Scanner};
use etere_dsp::scandump::{decode, Record};
use std::io::Write;
use std::time::Instant;

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("read dump");
    let (h, recs) = decode(&bytes).expect("decode");
    let mut cfg = h.config();
    if let Some(r) = arg(&a, "--raster") {
        cfg.channel_raster_hz = Some(r.parse().unwrap());
    }
    if let Some(m) = arg(&a, "--max-emission") {
        cfg.max_emission_hz = Some(m.parse().unwrap());
    }
    let at = arg(&a, "--at").map(|v| v.parse::<f64>().unwrap() * 1e6);
    let span = arg(&a, "--span").map(|v| v.parse::<f64>().unwrap() * 1e3).unwrap_or(100e3);
    let timing = a.iter().any(|x| x == "--timing");
    eprintln!(
        "dump: {:.3}-{:.3} MHz, rate {} , fft {}, max_emission {:?}, raster {:?}, {} records",
        h.start_hz / 1e6,
        h.stop_hz / 1e6,
        h.rate,
        h.fft,
        cfg.max_emission_hz,
        cfg.channel_raster_hz,
        recs.len()
    );
    let mut sc = Scanner::new(cfg);
    let removals = a.iter().any(|x| x == "--removals");
    sc.log_mut().record_removals(removals);
    let mut t_pass = 0.0f64;
    let mut worst = (0.0f64, 0u32, 0usize);
    let mut chunk_idx = 0u64;
    let mut dets = arg(&a, "--dets").map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    let mut worst_end = 0.0f64;
    for r in &recs {
        match r {
            Record::Chunk { centre_hz, gains, spectrum, .. } => {
                let t = Instant::now();
                let det = sc.add_chunk_at(*centre_hz, spectrum, *gains).to_vec();
                t_pass += t.elapsed().as_secs_f64();
                if let Some(w) = dets.as_mut() {
                    for d in &det {
                        writeln!(w, "{};{:.1};{:.1};{:.1};{:.1};{:.1};{:.1};{:.1};{:.1}", sc.pass(), centre_hz, d.centre_hz, d.peak_hz, d.lo_hz, d.hi_hz, d.width_hz, d.width_6db_hz, d.snr_db).unwrap();
                    }
                }
                if let Some(f) = at {
                    for d in det.iter().filter(|d| (d.centre_hz - f).abs() <= span) {
                        println!(
                            "  pass {} chunk {chunk_idx} c {:.3}: det {:.4} pk {:.4} [{:.4}..{:.4}] w {:.1}k w6 {:.1}k snr {:.1} trunc {}",
                            sc.pass(),
                            centre_hz / 1e6,
                            d.centre_hz / 1e6,
                            d.peak_hz / 1e6,
                            d.lo_hz / 1e6,
                            d.hi_hz / 1e6,
                            d.width_hz / 1e3,
                            d.width_6db_hz / 1e3,
                            d.snr_db,
                            d.truncated
                        );
                    }
                }
                chunk_idx += 1;
            }
            Record::EndPass => {
                let t = Instant::now();
                sc.end_pass();
                let te = t.elapsed().as_secs_f64();
                t_pass += te;
                worst_end = worst_end.max(te);
                let n = sc.log().entries().len();
                if let (Some(f), true) = (at, a.iter().any(|x| x == "--trace")) {
                    for e in sc.log().entries().iter().filter(|e| (e.centre_hz - f).abs() <= span) {
                        println!("    after pass {}: id {} {:.4} w {:.1}k w6 {:.1}k pk {:.4} est {} obs {}/{} {:?} +{}/-{}", sc.pass(), e.id, e.centre_hz / 1e6, e.width_hz / 1e3, e.width_6db_hz / 1e3, e.peak_hz / 1e6, e.established(), e.observations, e.looked, e.confidence(), e.corroborated, e.contradicted);
                    }
                }
                if timing {
                    println!("pass {} {:.1} ms entries {n}", sc.pass(), t_pass * 1e3);
                }
                if t_pass > worst.0 {
                    worst = (t_pass, sc.pass(), n);
                }
                t_pass = 0.0;
            }
            Record::Identification { freq_hz, kind, confidence } => {
                if let Some(id) = sc.log().entry_at(*freq_hz).map(|e| e.id) {
                    sc.log_mut().set_identification(
                        id,
                        etere_dsp::scan::Identification { kind: *kind, confidence: *confidence, measured: true },
                    );
                }
            }
            Record::InternalCheck { freq_hz, real } => {
                if removals {
                    println!("check pass {} {:.4} real {real}", sc.pass(), freq_hz / 1e6);
                }
                if let Some(id) = sc.log().entry_at(*freq_hz).map(|e| e.id) {
                    use etere_dsp::scan::InternalCheck;
                    sc.log_mut().set_internal_check(id, if *real { InternalCheck::VerifiedReal } else { InternalCheck::Internal });
                }
            }
        }
    }
    eprintln!("raster phase: {:?}", sc.raster_phase_hz());
    eprintln!("comb: {:?}", sc.log().comb());
    eprintln!("slowest end_pass: {:.2} ms", worst_end * 1e3);
    eprintln!("slowest pass: {:.1} ms (pass {}, {} entries)", worst.0 * 1e3, worst.1, worst.2);
    for r in sc.log().removals() {
        println!(
            "removed pass {} {:?}: {:.4} (centre {:.4}) w {:.1}k obs {} {:?} -> kept {}",
            r.pass,
            r.reason,
            r.removed_peak_hz / 1e6,
            r.removed_centre_hz / 1e6,
            r.removed_width_hz / 1e3,
            r.removed_observations,
            r.removed_confidence,
            match (r.kept_peak_hz, r.kept_width_hz) {
                (Some(p), Some(w)) => format!("{:.4} w {:.1}k", p / 1e6, w / 1e3),
                _ => "-".into(),
            }
        );
    }
    // The app classes with the band plan's width at each entry; without it
    // the whole range's widest emission is used.
    let me = arg(&a, "--class-width").map(|v| Some(v.parse::<f64>().unwrap())).unwrap_or(sc.config().max_emission_hz);
    let nc = NoiseStructureCriteria::default();
    let mut csv = arg(&a, "--csv").map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    for e in sc.log().entries() {
        let class = match e.class(me, &nc) {
            EntryClass::Emission => format!("{:?}", e.confidence()),
            EntryClass::NoiseStructure => "NoiseStructure".into(),
            EntryClass::Artefact(a) => format!("{a:?}"),
        };
        let id = e.identification.map(|i| format!("{:?} {:.2}", i.kind, i.confidence)).unwrap_or_default();
        let line = format!(
            "{:.6};{:.1};{:.1};{:.1};{}/{};{};{};{};{}+/{}-;{:?};{:.6};{:.1}",
            e.centre_hz / 1e6,
            e.width_hz / 1e3,
            e.widest_hz / 1e3,
            e.snr_db,
            e.observations,
            e.looked,
            e.hits,
            class,
            id,
            e.corroborated,
            e.contradicted,
            e.internal_check,
            e.peak_hz / 1e6,
            e.width_6db_hz / 1e3
        );
        if at.is_none() {
            println!("{line}");
        }
        if let Some(w) = csv.as_mut() {
            writeln!(w, "{line}").unwrap();
        }
    }
}
