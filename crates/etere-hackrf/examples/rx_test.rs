//! Hardware smoke test: open, tune to 100 MHz, stream, print statistics.
//!
//! Usage: cargo run --release -p etere-hackrf --example rx_test -- [sample_rate_hz] [seconds]
//! (defaults 10000000 and 5). LNA 16 dB, VGA 20 dB. RF amp and antenna power stay off.

use std::time::{Duration, Instant};

use etere_hackrf::{HackRf, RxError};

const FREQ_HZ: u64 = 100_000_000;
const LNA_DB: u8 = 16;
const VGA_DB: u8 = 20;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let rate: u32 = match std::env::args().nth(1) {
        Some(s) => s.parse()?,
        None => 10_000_000,
    };
    let run_secs: u64 = match std::env::args().nth(2) {
        Some(s) => s.parse()?,
        None => 5,
    };
    let run_for = Duration::from_secs(run_secs);

    let dev = HackRf::open_first()?;
    let info = dev.info();
    println!("board:        {} (id {})", info.board_name, info.board_id);
    println!("firmware:     {}", info.firmware_version);
    println!("USB API:      0x{:04x}", info.usb_api_version);
    println!("serial:       {}", info.serial.as_deref().unwrap_or("(unknown)"));

    dev.set_sample_rate(rate)?;
    dev.set_frequency(FREQ_HZ)?;
    dev.set_lna_gain(LNA_DB)?;
    dev.set_vga_gain(VGA_DB)?;
    println!(
        "tuned:        {} MHz, {} S/s, filter {} Hz, LNA {LNA_DB} dB, VGA {VGA_DB} dB",
        FREQ_HZ / 1_000_000,
        rate,
        etere_hackrf::protocol::baseband_filter_for_sample_rate(rate)
    );

    let stream = dev.start_rx()?;

    // Discard the first blocks (startup transient), then measure.
    let warmup_end = Instant::now() + Duration::from_millis(300);
    while Instant::now() < warmup_end {
        match stream.recv_timeout(Duration::from_millis(500)) {
            Ok(_) | Err(RxError::Timeout) => {}
            Err(e) => return Err(e.into()),
        }
    }

    // Device-side overruns (firmware "shortfalls"), when the firmware reports them.
    let m0_before = dev.m0_state().ok();
    let stats0 = stream.stats();
    let start = Instant::now();
    let mut samples: u64 = 0;
    let (mut sum_i, mut sum_q, mut sq_i, mut sq_q) = (0i64, 0i64, 0u64, 0u64);
    let mut end_error = None;
    while start.elapsed() < run_for {
        match stream.recv_timeout(Duration::from_millis(500)) {
            Ok(block) => {
                samples += block.sample_count() as u64;
                let (mut si, mut sq, mut qi, mut qq) = (0i64, 0i64, 0u64, 0u64);
                for &[i, q] in block.as_chunks::<2>().0 {
                    let (i, q) = (i as i64, q as i64);
                    si += i;
                    sq += q;
                    qi += (i * i) as u64;
                    qq += (q * q) as u64;
                }
                sum_i += si;
                sum_q += sq;
                sq_i += qi;
                sq_q += qq;
            }
            Err(RxError::Timeout) => {}
            Err(e) => {
                end_error = Some(e);
                break;
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let stats1 = stream.stats();
    let m0_after = dev.m0_state().ok();
    drop(stream);

    let n = samples.max(1) as f64;
    let measured = samples as f64 / elapsed;
    println!("elapsed:      {elapsed:.3} s");
    println!("samples:      {samples}");
    println!(
        "rate:         {:.0} S/s ({:+.3}% vs requested)",
        measured,
        (measured / rate as f64 - 1.0) * 100.0
    );
    println!(
        "dropped:      {} blocks during measurement ({} total, {} delivered)",
        stats1.blocks_dropped - stats0.blocks_dropped,
        stats1.blocks_dropped,
        stats1.blocks_delivered
    );
    match (m0_before, m0_after) {
        (Some(a), Some(b)) => println!(
            "overruns:     {} on the device during measurement (longest {} bytes)",
            b.num_shortfalls.wrapping_sub(a.num_shortfalls),
            b.longest_shortfall
        ),
        _ => println!("overruns:     not reported by this firmware"),
    }
    println!(
        "I:            mean {:+.3}  rms {:.3}",
        sum_i as f64 / n,
        (sq_i as f64 / n).sqrt()
    );
    println!(
        "Q:            mean {:+.3}  rms {:.3}",
        sum_q as f64 / n,
        (sq_q as f64 / n).sqrt()
    );
    if let Some(e) = end_error {
        return Err(format!("stream ended early: {e}").into());
    }
    Ok(())
}
