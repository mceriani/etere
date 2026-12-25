//! `--lora-test`: the LoRa packets of a recording, as fast as it can
//! (command line only), through the engine's own channels, slice and
//! worker part.
//!
//! `etere --lora-test --iq-file <f.iq> --vfo <MHz> [--full] [--seconds s] [--ppm x]`

use std::process::ExitCode;

use crate::engine::digital::DigitalShared;
use crate::engine::lora::{LoraPart, Slicer};
use crate::hfdltest::Recording;

pub fn run(args: &[String]) -> ExitCode {
    match decode(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn decode(args: &[String]) -> Result<(), String> {
    let full = args.iter().any(|a| a == "--full");
    let args: Vec<String> = args.iter().filter(|a| *a != "--full").cloned().collect();
    let mut r = Recording::open(&args, "--lora-test", 62_500.0)?;
    let shared = DigitalShared::new();
    shared.lora.keep_packets(full);
    let (mut slicer, mut part) = (Slicer::default(), LoraPart::default());
    let (rate, centre, vfo) = (r.rate as u32, r.centre.round() as u64, r.vfo);
    while let Some((iq, unix)) = r.next()? {
        let s = slicer.feed(iq, rate, centre, vfo, &shared.lora);
        part.block(&s, unix, &shared);
    }
    part.finish(&shared);
    shared.lora.print();
    Ok(())
}
