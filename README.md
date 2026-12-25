# Etere

**A native software-defined radio receiver for the HackRF One, written in Rust.**

Etere combines a real-time spectrum and waterfall, analogue demodulation, a
range scanner that identifies what it finds, and more than thirty digital
voice, data and picture decoders in a single self-contained executable. The USB
driver, the signal processing, the protocol decoders and the offline map are
all Rust crates in this repository. Receive only.

![Aircraft decoded from 1090 MHz, on the built-in map](docs/img/aircraft.png)

*All screenshots show synthetic signals: the stations, aircraft and ships in
them are invented.*

## Contents

- [Highlights](#highlights)
- [Quick start](#quick-start)
- [Features](#features)
- [Supported systems](#supported-systems)
- [Architecture](#architecture)
- [Performance](#performance)
- [Development](#development)
- [Platform support](#platform-support)
- [Limitations](#limitations)
- [Legal notice](#legal-notice)
- [Licence](#licence)

## Highlights

- **From antenna to content in one process.** No external decoders, virtual
  audio cables or plug-ins: tune a signal and its content appears in the same
  window.
- **Proven before it is shown.** Where a protocol carries a checksum, a value is
  displayed only when the checksum is valid. Systems without one, such as Morse,
  RTTY and SSTV, show what was received. "Encrypted" is written only when the
  transmission itself declares it.
- **Real-time by construction.** The DSP thread does not allocate once warmed
  up and never waits for a decoder or for the interface.
- **Pure Rust.** No C toolchain is needed, and the DSP crate has no I/O and no
  threads, so it can be used and tested on its own.
- **Testable without hardware.** A simulator, IQ playback, and synthetic
  transmitters for nearly every protocol make almost all of the code testable
  without a board.
- **Offline.** No network code, no online services, no telemetry.

## Quick start

Requirements:

- Rust stable, 1.95 or later (developed with 1.100);
- on Windows, the `x86_64-pc-windows-gnu` toolchain and a processor with AVX2
  and FMA (`.cargo/config.toml` builds for `x86-64-v3`);
- a HackRF One, with the WinUSB driver on Windows. It is not needed for the
  simulator or for recordings.

```sh
cargo build --release
target/release/etere                # with the board
target/release/etere --simulate     # without it
```

Optional features, both off by default:

| Feature       | Adds                                                                               | Notes                                                                                                                                                           |
| ------------- | ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `vocoder`     | digital voice for DMR, NXDN, YSF, dPMR and P25, through the `blip25-vocoder` crate | voice codecs may be covered by patents in your country: enabling it is your decision and your responsibility                                                    |
| `tetra-voice` | clear TETRA voice, through the ETSI reference decoder loaded at run time           | the ETSI code is not in this repository: [`tools/tetra-sdec`](tools/tetra-sdec/README.md) is the recipe to build the library from the package published by ETSI |

```sh
cargo build --release --features vocoder,tetra-voice
```

## Features

### Reception

- HackRF One at 8, 10, 12.5, 16 or 20 MS/s; baseband filter, LNA and VGA gains,
  frequency correction in ppm; automatic restart if the board stalls.
- Three interchangeable sources: the board, a real-time simulator, and IQ
  recordings, which play back as if they were live.
- WFM, NFM, AM, USB and LSB, with adjustable channel width, FM de-emphasis and
  click suppression for weak FM.
- Squelch on signal level or on FM hiss, with a manual threshold or an
  automatic one that follows the noise.
- Speech noise reduction: three classic strengths, an adjustable spectral
  method and a neural one (RNNoise).
- RDS: station name, radio text, title and artist, programme type, traffic
  flags, clock, country and alternative frequencies.
- GPU-drawn spectrum and waterfall with zoom and pan; tuning by click, mouse
  wheel or keyboard.

![FM broadcast with its RDS data](docs/img/fm-radio.png)

### Auto

One button measures the signal under the cursor, classifies it, and sets
modulation, width, gains and squelch for the best audio. It keeps your own
setting when it finds nothing better.

The RF amplifier is a separate matter. Only the user switches it on; an option,
off by default, lets Auto and the scan try it after a safety check. The antenna
power is never switched on.

### Range scan

- Every candidate is observed again, at a different sample rate and hardware
  centre, before it is listed as confirmed: images, aliases and receiver spurs are left out.
- Rows are identified by content: FM broadcast, voice, DMR with its colour
  code, TETRA with its network identity, telemetry, data bursts, radiosondes
  and more.
- Results stay in frequency order, rows worth listening to are highlighted, one
  click tunes them, and the list can be exported as CSV.
- The scan can also estimate the board's frequency error and offer the
  correction.

![Range scan with the identified stations](docs/img/scan.png)

### Monitoring and recording

- **Favourites** keep all the settings of a channel.
- **Watch** follows the favourites inside the received band and reports which
  became active, how often and when.
- **Recorder**: audio to WAV from the window, raw IQ with metadata from the
  command line.
- **Decoded data panel** for the tuned frequency, with tables, maps, pictures
  and CSV export.
- **Base map** of the whole world built into the executable (Natural Earth
  1:10m), under aircraft, radiosondes, amateur stations and radio beacons;
  ships are drawn on a plain range chart.
- **Decision log** that explains what Auto and the scan did and why (in
  Italian).

## Supported systems

The *Verified* column states how far each decoder has been proven:

- **on air**: on signals received with a HackRF One;
- **recordings**: on recordings made by others;
- **synthetic**: only on signals generated by the test transmitters in this
  repository.

### Digital voice

| System              | Decoded                                                                                                                                                        | Voice                                         | Verified                |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | ----------------------- |
| DMR                 | colour code, group and radio IDs, call type, talker alias, text messages, GPS positions, declared encryption                                                   | `vocoder`                                     | on air                  |
| TETRA               | network identity, calls, status and text messages (SDS) and positions in clear, declared encryption                                                            | `tetra-voice`                                 | on air                  |
| NXDN (4800 bit/s)   | control channel information, calls, IDs                                                                                                                        | `vocoder`                                     | on air; voice synthetic |
| P25 phase 1         | NAC, calls, emergency, encryption algorithm and key number; on control channels network, sites, channel grants, registrations; type and length of data packets | `vocoder`                                     | recordings, synthetic   |
| YSF (System Fusion) | call signs, repeater, mode, deviation, squelch code                                                                                                            | `vocoder`, DN mode only                       | synthetic               |
| dPMR (446 MHz)      | IDs, channel and group, call type, slow data, status                                                                                                           | `vocoder`, when the frames prove to be AMBE+2 | synthetic               |
| D-STAR              | call signs, repeaters, short text message                                                                                                                      | not supported                                 | synthetic               |

### Aviation

| System                    | Decoded                                                                                                                          | Verified                |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| ADS-B / Mode S (1090 MHz) | identity, position, altitude, speed, tracks on the map, autopilot settings and airspeeds when sent; Mode A/C replies from 8 MS/s | on air                  |
| ACARS                     | VHF aircraft messages                                                                                                            | on air                  |
| VDL Mode 2                | data link frames and their texts                                                                                                 | on air                  |
| HFDL                      | all the published channels within 100 kHz at once: log-ons, positions, performance reports, ACARS messages, ground stations      | on air (a few messages) |
| VOR beacons               | bearing from the beacon with its accuracy, Morse identifier, lines of position on the map                                        | on air (two beacons)    |

### Maritime

| System           | Decoded                                                                                                                                                          | Verified                                             |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| AIS              | identity, position, course, speed                                                                                                                                | synthetic                                            |
| DSC (short wave) | distress, urgency, safety and routine calls on all the channels near the dial at once: caller and called station, country, reason, working frequencies, position | on air for a few safety calls; other kinds synthetic |

### Amateur radio

| System                                     | Decoded                                                                                          | Verified                          |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------ | --------------------------------- |
| APRS (AX.25, 1200 baud)                    | stations, positions, messages                                                                    | on air                            |
| LoRa APRS (433 MHz)                        | stations, positions, messages, also below the noise                                              | on air (two packets)              |
| FT8                                        | messages per slot, stations on the map                                                           | on air                            |
| FT4                                        | messages per slot, stations on the map                                                           | on air (a few messages)           |
| WSPR                                       | spots with locator, power and drift, stations on the map                                         | synthetic                         |
| Morse (CW)                                 | text and speed                                                                                   | on air                            |
| RTTY                                       | text                                                                                             | on air (weaker on fading signals) |
| PSK31                                      | text                                                                                             | synthetic                         |
| SSTV (Martin, Scottie, Robot, PD)          | pictures as they arrive, saved as PNG                                                            | synthetic                         |
| Satellite packets (AX.25, 9600 baud G3RUH) | APRS rows, telemetry in hexadecimal, satellite name; the Doppler shift is followed automatically | synthetic                         |

### Weather

| System                                          | Decoded                                                           | Verified  |
| ----------------------------------------------- | ----------------------------------------------------------------- | --------- |
| RS41 radiosondes                                | position, altitude, temperature and the other sensors, on the map | on air    |
| Meteor-M satellites (LRPT, 137 MHz)             | the picture of the pass as it arrives, in colour or by channel    | synthetic |
| Weather fax (HF, 120 lines per minute, IOC 576) | charts as they arrive, with tuning and slant corrected            | synthetic |

### Broadcast, devices and networks

| System                                      | Decoded                                                                                                                                                         | Verified                                       |
| ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| DAB+ (band III)                             | station list, HE-AAC audio in mono, text, title and artist, pictures                                                                                            | on air                                         |
| ISM devices (169, 433 and 868 MHz)          | weather sensors, tyre pressure sensors of six makes, wireless M-Bus meters that transmit in clear; remote controls named by type only                           | on air                                         |
| LoRa and LoRaWAN (SF 7-12, 125 and 250 kHz) | packets as text or by length; LoRaWAN frames by type                                                                                                            | on air for LoRa; LoRaWAN synthetic             |
| GSM cells (900 and 1800 MHz)                | what the cell broadcasts to every phone: network, access rules, neighbours, activity counts, public warnings. Calls, messages and data of phones are never read | on air                                         |
| POCSAG                                      | pager messages                                                                                                                                                  | synthetic                                      |
| FLEX (1600, 3200 and 6400 bit/s)            | text, numeric and tone-only messages, long messages reassembled                                                                                                 | recording (6400 bit/s), synthetic              |
| 300 baud telemetry                          | polling networks on FM channels: addresses and frame counts                                                                                                     | on air                                         |
| Selective tones                             | CTCSS and five-tone calls (EEA, CCIR, ZVEI); DCS, DTMF and 1750 Hz                                                                                              | on air for the first two; the others synthetic |

Identifiers of private devices (meters, tyre sensors, LoRaWAN nodes) are
shortened, and phone identities are never displayed.

| DSC calls on short wave                                 | LoRa APRS stations                                              |
| ------------------------------------------------------- | --------------------------------------------------------------- |
| ![Digital selective calls of ships](docs/img/ships.png) | ![LoRa APRS stations on the map](docs/img/lora.png)             |
| **A DAB+ multiplex, one station playing**               | **A Meteor-M picture arriving (test pattern)**                  |
| ![A DAB+ multiplex](docs/img/dab.png)                   | ![A weather satellite picture arriving](docs/img/satellite.png) |

## Architecture

### Crates

| Crate               | Role                                                                                                   | Direct dependencies                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| `etere-hackrf`      | receive-only HackRF One driver; transmit, flash and firmware requests are deliberately not implemented | `nusb`                                                                               |
| `etere-dsp`         | all the signal processing and every decoder: no I/O, no threads                                        | `num-complex`, `rustfft`, `png`, `rusty_aac`, `nnnoiseless`                          |
| `etere-map`         | embedded world map and its projection                                                                  | none                                                                                 |
| `etere-tetra-codec` | TETRA speech channel coding (optional)                                                                 | none                                                                                 |
| `etere-app`         | the `etere` executable: engine, audio, window, command line                                            | `eframe` (wgpu), `cpal`, `rtrb`, `serde`, `serde_json`, `png`, `dirs`, `windows-sys` |

### Data flow

```mermaid
flowchart LR
    SRC["Source<br/>HackRF · simulator · IQ file"] -->|8-bit IQ blocks| DSP["DSP thread"]
    DSP --> RX["Down-converter, filter,<br/>demodulator, 48 kHz audio"]
    DSP --> FFT["Spectrum, at display rate"]
    DSP -->|bounded queues| WRK["Decoder threads<br/>digital · ADS-B · DAB+ · GSM · Meteor-M"]
    DSP -->|IQ snapshots| SNAP["Scan identification thread"]
    RX -->|lock-free ring| AUD["Sound card"]
    WRK -->|decoded voice| AUD
    FFT --> UI["Window"]
    WRK -->|reports| UI
    SNAP --> UI
    UI -->|commands| DSP
```

Design rules:

- **One owner.** The DSP thread owns the source, the receiver chain and the
  spectrum. The window reaches it only through a command channel and shared
  values that are lock-free or only swapped.
- **The DSP thread never waits.** Decoders receive recycled buffers through
  bounded queues. If a decoder falls behind, its block is dropped and counted;
  reception and audio go on.
- **One full-rate loop per channel.** The frequency shift is folded into the
  taps of a decimating FIR filter, so the work at the full sample rate is two
  vectorisable dot products per output sample. A second stage decimates by
  four, and the rest of the channel runs at its own low rate.
- **Decoders run where they make sense.** In automatic mode the frequency and
  the modulation decide which decoders are active; an ordinary channel pays for
  none of the others.
- **Evidence before display.** A digital system is named on its sync words and
  valid checksums, not on the shape of its spectrum. Encrypted payloads are
  dropped by the decoder and do not reach the application.

## Performance

Measured on a 2019 four-core laptop with a HackRF One at 98 MHz, demodulation
and audio running:

| Measurement                                     | Result            |
| ----------------------------------------------- | ----------------- |
| DSP thread at 10 MS/s                           | 6.5 % of one core |
| DSP thread at 20 MS/s                           | 8.1 % of one core |
| Whole application with the window open, 10 MS/s | 27 % of one core  |
| Resident memory, same run                       | 125 MB            |
| Lost blocks at 10 MS/s                          | 0                 |

`etere --selftest 8 --rate 10` repeats the DSP measurement on your machine.
Processing load is a product requirement: each new decoder is measured against
the previous version before it is accepted.

## Development

### Source layout

```text
crates/
  etere-hackrf/src/       USB protocol, device, streaming
  etere-dsp/src/          receiver chain, classifier, scanner, one module per system
  etere-dsp/tests/        integration tests
  etere-dsp/examples/     benchmark, offline replay of recordings and scans
  etere-app/src/engine/   DSP thread, decoder threads, Auto, scan
  etere-app/src/source/   board, simulator, IQ files
  etere-app/src/ui/       window, panels, maps
  etere-app/src/*test.rs  command-line test modes
  etere-map/              map data, reader, projection
docs/LINUX.md             notes for Linux
tools/tetra-sdec/         recipe for the TETRA voice library
```

### Tests

```sh
cargo test --workspace --release
cargo clippy --workspace --all-targets
etere --selftest 5 --simulate       # complete chain, without a board
etere --selftest 5                  # the same on the board
```

There are about 1,100 tests. They cover coding and framing against known
vectors, complete decoders against synthetic signals with noise and frequency
error, false detections on noise, and the scanner on whole simulated scenes.
Tests that need real recordings look for them in `catture/`, which is not in
the repository, and skip themselves when it is missing.

### Working without a board

Nearly every decoder has a command-line test mode that reads an IQ recording;
many can also generate their own test signal or measure sensitivity and false
detections.

```sh
# Record 10 s of IQ, with its metadata
etere --capture-iq rec.iq --vfo 145.8 --rate 8 --seconds 10

# Play the recording back in the window
etere --iq-file rec.iq --vfo 145.8 --mode NFM --autostart

# Create a synthetic AIS recording and decode it
etere --data-test --system ais --make-iq ais.iq --ebn0 12
etere --data-test --system ais --iq-file ais.iq --vfo 161.975

# Scan a range without the window
etere --scan-test 88 108 --passes 3 --csv scan.csv
```

A recording is interleaved signed 8-bit I/Q, the HackRF's native format, with a
small text file beside it that holds the centre frequency and the sample rate.
`etere --help` lists all the options, including scripted keys and mouse actions
and automatic screenshots of the window. On Windows the executable is a window
program, so redirect the output of the command-line modes:
`cmd /c "etere --help > out.txt 2>&1"`.

### Adding a decoder

1. Add a module to `etere-dsp` that turns the complex baseband of one channel
   into events. Data systems implement the `DataDecoder` trait (`data.rs`) and
   are registered in `DataSystem` and `decoder()`.
2. Write a synthetic transmitter beside it and test decoding, sensitivity and
   false detections on noise.
3. Make it selectable, and choose where it runs in automatic mode, in
   `etere-app/src/engine/digital.rs`.
4. Present its events in the decoded data panel, `etere-app/src/ui/`.

## Platform support

| Platform                            | State                                                                                                               |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Windows 11, `x86_64-pc-windows-gnu` | developed and tested here                                                                                           |
| Linux                               | an earlier version was built and used; the current one has not been tried yet. See [`docs/LINUX.md`](docs/LINUX.md) |
| macOS                               | never tried                                                                                                         |

## Limitations

- The HackRF One is the only supported board.
- Encrypted systems are recognised and labelled. Etere contains no decryption.
- DAB+ audio is played in mono; old DAB (MP2) and data services are listed
  only.
- DSC on VHF (channel 70), NXDN at 9600 bit/s and P25 phase 2 are not decoded.
- Several decoders have been verified only on synthetic signals, as marked in
  the tables above.
- The decision log is written in Italian; the interface is in English.

The planned feature set is complete and the program is in daily use. Expect
rough edges where a decoder has not met real signals yet.

## Legal notice

Etere is a personal project, provided **as is, without warranty of any kind**.
It only receives; it never transmits.

**What you may lawfully receive, decode, record or disclose depends on the laws
of your country.** In many places it is forbidden to listen to transmissions
that are not addressed to you, or to repeat their content, even when they are
sent in clear. You alone are responsible for how you use this software, for
complying with the law and with licence conditions, and for respecting other
people's privacy.

The authors accept no liability for any use or misuse, or for damage to
equipment. Strong signals can damage a receiver's input: read your board's
documentation before you use its amplifier.

## Licence

Copyright (C) 2026 Marco Ceriani.

Etere is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License, version 3, as published by the Free
Software Foundation. It is distributed in the hope that it will be useful, but
without any warranty; without even the implied warranty of merchantability or
fitness for a particular purpose. See [`LICENSE`](LICENSE) for the full text.

Third-party material:

- Rust crates keep their own licences.
- Map data: Natural Earth, public domain.
- VOR beacon table: made from OurAirports data (22 December 2026), public
  domain.
- The ETSI TETRA codec is not part of this project and is not distributed with
  it.
