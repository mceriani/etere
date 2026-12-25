# Etere on Linux (tried on Arch)

Status: the sources of 6 December 2026 were built and used on a Linux PC.
Everything added after that has been tested only on Windows 11
(`x86_64-pc-windows-gnu`): on Linux it must be tried again. This page lists
what is specific to Windows and what has to be done, in order.

## What is already portable

- `etere-dsp`: pure Rust, no system dependency.
- `etere-hackrf`: USB through `nusb` (pure Rust, uses usbfs on Linux).
- `etere-app`: `eframe`/`wgpu`, `cpal`, `dirs`. The two functions that call
  Win32 already have the `#[cfg(not(windows))]` alternative:
  `applog.rs::timestamp` (on Linux it writes the time in UTC with "Z") and
  `console.rs::attach` (empty).
- Settings and log: `dirs::config_dir()/Etere`, that is
  `~/.config/Etere/` (`settings.json`, `registro.txt`). The scan CSV files
  go to `~/Documents/Etere` (or the localised documents folder).
- `.cargo/config.toml` concerns only the Windows target; on Linux it has no
  effect.

## Expected changes to the code (small)

1. `crates/etere-app/Cargo.toml`: `windows-sys` should move under
   `[target.'cfg(windows)'.dependencies]` (today it is an unconditional
   dependency; on Linux it builds but is not needed).
2. `eframe` is declared with `default-features = false, features = ["wgpu",
   "default_fonts"]`: on Linux `winit` wants at least one of the features
   `wayland` and `x11`, otherwise it does not build or does not open the
   window. Omarchy uses Hyprland (Wayland): add `"wayland"` (and `"x11"` for
   XWayland), if needed in a
   `[target.'cfg(target_os = "linux")'.dependencies]` section.
3. To get AVX2/FMA as on Windows: `RUSTFLAGS="-C target-cpu=x86-64-v3"`
   or a `[target.x86_64-unknown-linux-gnu]` section in
   `.cargo/config.toml` (without touching the Windows one).
4. Texts: the help and some comments mention `%APPDATA%`; the real path comes
   from `dirs`, so it is only documentation.

## System packages (Arch)

- Building: `rustup` (stable), `base-devel` (the `cc` linker is needed),
  `pkgconf`, `alsa-lib` (`cpal` uses ALSA).
- Audio with PipeWire: `pipewire-alsa`, so that ALSA goes out on PipeWire.
- Graphics: a Vulkan driver (`vulkan-intel`, `vulkan-radeon` or the NVIDIA one).
- HackRF: the `hackrf` package installs the udev rule. Without it, create
  `/etc/udev/rules.d/53-hackrf.rules` with
  `SUBSYSTEM=="usb", ATTR{idVendor}=="1d50", ATTR{idProduct}=="6089", MODE="0660", TAG+="uaccess"`
  and plug the board in again. No other program may keep it open
  (`hackrf_info`, GQRX, SDR++).

## Order of verification

1. `cargo test --workspace --release` (the tests that use the recordings in
   `catture/` skip themselves when the folder is missing: the recordings are
   not in the repository).
2. `cargo clippy --workspace --all-targets --release`.
3. `target/release/etere --selftest 5 --simulate` (without the board): it must
   end with `RESULT: OK`.
4. `target/release/etere --selftest 5` with the HackRF connected.
5. Window: `target/release/etere`. Check the audio, the DSP load in the status
   bar, lost blocks at 20 MS/s.

## TETRA voice on Linux (feature `tetra-voice`)

TETRA voice uses the ETSI EN 300 395-2 reference decoder, which is not in
the repository: you build it yourself into `libtetra-sdec.so` with the recipe
`tools/tetra-sdec/build.sh` (instructions in `tools/tetra-sdec/README.md`)
from the package `en_30039502v010303p0.zip` downloaded from ETSI. Etere looks
for it next to the executable or at the path in `ETERE_TETRA_SDEC` (`dlopen`
with `RTLD_LOCAL`). Without the library the tab says `TETRA voice: decoder
not installed (libtetra-sdec.so)` and everything else works.

Status: loading with `dlopen` and the Linux recipe were written and reviewed
on Windows but **never built nor tried on Linux** (there is no Linux
toolchain on the development PC). Test to do on the Linux PC:

1. `sh tools/tetra-sdec/build.sh ~/Downloads/en_30039502v010303p0.zip target/release`
   → `tetra-sdec: written .../target/release/libtetra-sdec.so`
   (check: `nm -D --defined-only target/release/libtetra-sdec.so` lists
   only `Bits2prm_Tetra Decod_Tetra Init_Decod_Tetra Post_Process`).
2. `cargo build --release -p etere-app --features tetra-voice` without errors.
3. `target/release/etere --selftest 5 --simulate --no-log` → `RESULT: OK`.
4. On a TETRA recording with a clear call (frequency `F` in MHz, gains of the
   recording): `target/release/etere --listen-test --vfo F --iq-file rec.iq --mode NFM --digital auto --lna 32 --vga 24 --seconds 60 --wav voice.wav --no-log`.
5. Expected: the line `TETRA voice: voice decoder found (.../libtetra-sdec.so)`,
   `frames received and played` greater than 0 and intelligible voice in
   `voice.wav`; if the same recording is also tried on Windows with
   `ETERE_DETERMINISTIC=1`, the number of frames must be the same. With a
   croaking voice or noise instead of speech, suspect the 64-bit `long`
   (`lp64.h`) and report.

## Rules that also apply on Linux

Receive only. Only the user turns the RF amplifier on (single exception: the
option, off by default, that lets Auto and the scan try it). The antenna power
is never turned on by code. Encrypted systems are only recognised and labelled.
