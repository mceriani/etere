//! Soak test with the range scanner's access pattern.
//!
//! Usage: cargo run --release -p etere-hackrf --example soak -- [seconds]
//! (default 300). 20 MS/s with 64 KiB transfers; retune every 40 ms across
//! 118-138 MHz with LNA/VGA changes; every 20 s the scanner's re-observation:
//! stop, 8 MS/s, start, then retune + gains + rate re-set immediately after
//! the start (the sequence that used to wedge the board), 2 s, back to
//! 20 MS/s the same way; for 10 s of every 60 s the consumer is deliberately
//! too slow (host-side drops expected). RF amp and antenna power stay off.

use std::time::{Duration, Instant};

use etere_hackrf::{HackRf, RxConfig, RxError, RxStream};

const RATE: u32 = 20_000_000;
const ALT_RATE: u32 = 8_000_000;
const F_LO: u64 = 118_000_000;
const SPAN: u64 = 20_000_000;
const STEP: u64 = 1_250_000;

fn config() -> RxConfig {
    RxConfig {
        transfer_size: 65_536,
        queue_depth: 64,
        ..RxConfig::default()
    }
}

struct Totals {
    retunes: u64,
    gain_changes: u64,
    restarts: u64,
    samples: u64,
    device_overruns: u64,
    dropped_closed: u64,
}

fn overruns(dev: &HackRf) -> u64 {
    dev.m0_state().map(|s| s.num_shortfalls as u64).unwrap_or(0)
}

/// Stops `s`, sets `rate`, restarts, and immediately reprograms the radio.
fn restart(dev: &HackRf, s: RxStream, rate: u32, freq: u64, tot: &mut Totals) -> Result<RxStream, Box<dyn std::error::Error>> {
    // num_shortfalls is reset by the firmware on every RX start.
    tot.device_overruns += overruns(dev);
    tot.dropped_closed += s.stats().blocks_dropped;
    drop(s);
    dev.set_sample_rate(rate)?;
    let s = dev.start_rx_with(config())?;
    dev.set_frequency(freq)?;
    dev.set_lna_gain(16)?;
    dev.set_vga_gain(20)?;
    dev.set_sample_rate(rate)?;
    tot.restarts += 1;
    Ok(s)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let secs: u64 = std::env::args().nth(1).map(|s| s.parse()).transpose()?.unwrap_or(300);
    let dev = HackRf::open_first()?;
    let info = dev.info();
    println!("board {} firmware {} API 0x{:04x}; soak {secs} s", info.board_name, info.firmware_version, info.usb_api_version);
    dev.set_sample_rate(RATE)?;
    dev.set_frequency(F_LO)?;
    dev.set_lna_gain(16)?;
    dev.set_vga_gain(20)?;

    let mut tot = Totals { retunes: 0, gain_changes: 0, restarts: 0, samples: 0, device_overruns: 0, dropped_closed: 0 };
    let mut s = dev.start_rx_with(config())?;
    let start = Instant::now();
    let mut next_tune = Instant::now();
    let mut next_report = Duration::from_secs(30);
    let mut freq = F_LO;
    let mut idx: u64 = 0;
    let mut next_alt = Duration::from_secs(20);
    let mut alt_until: Option<Instant> = None;
    let mut failure: Option<RxError> = None;

    while start.elapsed() < Duration::from_secs(secs) {
        let t = start.elapsed();
        let slow = t.as_secs() % 60 >= 50;
        match s.recv_timeout(Duration::from_millis(200)) {
            Ok(b) => {
                tot.samples += b.sample_count() as u64;
                if slow {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            Err(RxError::Timeout) => {}
            Err(e) => {
                failure = Some(e);
                break;
            }
        }
        // Re-observation at the alternate rate, like the scanner's checks.
        if alt_until.is_none() && t >= next_alt {
            s = restart(&dev, s, ALT_RATE, freq, &mut tot)?;
            alt_until = Some(Instant::now() + Duration::from_secs(2));
            next_alt += Duration::from_secs(20);
        }
        if alt_until.is_some_and(|u| Instant::now() >= u) {
            s = restart(&dev, s, RATE, freq, &mut tot)?;
            alt_until = None;
        }
        if Instant::now() >= next_tune {
            idx += 1;
            freq = F_LO + (idx * STEP) % SPAN;
            dev.set_frequency(freq)?;
            tot.retunes += 1;
            if idx.is_multiple_of(4) {
                dev.set_lna_gain(((idx / 4) % 6 * 8) as u8)?;
                dev.set_vga_gain(((idx / 4) % 32 * 2) as u8)?;
                tot.gain_changes += 2;
            }
            // Discard what was sampled before the retune (a slow consumer
            // does not get to do even that).
            if !slow {
                while let Ok(Some(_)) = s.try_recv() {}
            }
            next_tune += Duration::from_millis(40);
        }
        if t >= next_report {
            let st = s.stats();
            println!(
                "t={:>3}s retunes {} restarts {} host dropped {} device overruns {}",
                t.as_secs(),
                tot.retunes,
                tot.restarts,
                tot.dropped_closed + st.blocks_dropped,
                tot.device_overruns + overruns(&dev)
            );
            next_report += Duration::from_secs(30);
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    // Alive check: a clean second of streaming at the end.
    let mut alive = failure.is_none();
    if alive {
        let t = Instant::now();
        let mut n = 0u64;
        while t.elapsed() < Duration::from_secs(1) {
            match s.recv_timeout(Duration::from_millis(300)) {
                Ok(b) => n += b.sample_count() as u64,
                Err(RxError::Timeout) => {}
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        alive = failure.is_none() && n > 0;
        println!("final second: {n} samples");
    }
    let st = s.stats();
    tot.device_overruns += overruns(&dev);
    let dropped = tot.dropped_closed + st.blocks_dropped;
    drop(s);
    println!("duration:        {elapsed:.1} s");
    println!("retunes:         {} (+{} gain changes)", tot.retunes, tot.gain_changes);
    println!("stream restarts: {} (stop / rate change / start)", tot.restarts);
    println!("samples read:    {}", tot.samples);
    println!("host dropped:    {dropped} blocks");
    println!("device overruns: {}", tot.device_overruns);
    match failure {
        None => println!("stream alive at end: {}", if alive { "yes" } else { "NO" }),
        Some(e) => println!("stream alive at end: NO ({e})"),
    }
    Ok(())
}
