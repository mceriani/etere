//! Always-on decision log: `registro.txt` next to the settings
//! (`%APPDATA%\Etere`). One line per event, low rate only (never per block
//! or per frame): local date and time with milliseconds, two spaces, text.
//!
//! The logger does nothing until `init` is called from `main` (unit tests
//! never write the user's log). With `ETERE_VERBOSE=1` every line is also
//! printed on stderr. I/O errors are ignored; nothing here panics.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A log larger than this at start-up becomes `registro-precedente.txt`.
const MAX_BYTES: u64 = 1 << 20;

static FILE: Mutex<Option<File>> = Mutex::new(None);

/// Opens the log (rotating a large one). `enabled == false` (`--no-log`)
/// keeps it closed; verbose stderr output still works.
pub fn init(enabled: bool) {
    if !enabled {
        return;
    }
    let Some(dir) = crate::config::config_dir() else { return };
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("registro.txt");
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > MAX_BYTES) {
        let old = dir.join("registro-precedente.txt");
        let _ = std::fs::remove_file(&old);
        let _ = std::fs::rename(&path, &old);
    }
    if let Ok(f) = OpenOptions::new().create(true).append(true).open(&path) {
        *FILE.lock().unwrap_or_else(|p| p.into_inner()) = Some(f);
    }
}

/// Test runs (`--listen-test`) and unit tests: every line written is also
/// kept here (without the time) while this is `Some`.
pub static CAPTURE: Mutex<Option<Vec<String>>> = Mutex::new(None);

/// Writes one line (use the `applog!` macro).
pub fn write(args: std::fmt::Arguments<'_>) {
    let line = format!("{}  {args}\n", timestamp());
    if let Some(v) = CAPTURE.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        v.push(args.to_string());
    }
    if crate::engine::verbose() {
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    let mut g = FILE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(f) = g.as_mut() {
        // One write per line (append mode); File is unbuffered, flush is
        // kept for clarity.
        let _ = f.write_all(line.as_bytes());
        let _ = f.flush();
    }
}

#[cfg(windows)]
fn timestamp() -> String {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    let mut t = SYSTEMTIME { wYear: 0, wMonth: 0, wDayOfWeek: 0, wDay: 0, wHour: 0, wMinute: 0, wSecond: 0, wMilliseconds: 0 };
    // SAFETY: GetLocalTime only writes the SYSTEMTIME it is given.
    unsafe { GetLocalTime(&mut t) };
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds)
}

#[cfg(not(windows))]
fn timestamp() -> String {
    // UTC (civil date from days since the epoch), marked with "Z".
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs();
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}.{:03}Z", rem / 3600, rem / 60 % 60, rem % 60, d.subsec_millis())
}

/// Logs a line: `applog!("formato {}", x)`.
#[macro_export]
macro_rules! applog {
    ($($t:tt)*) => {
        $crate::applog::write(format_args!($($t)*))
    };
}

/// Rate limit for controls the user drags: at most one line per control and
/// `PERIOD`, the final value always logged (call `poll` regularly).
#[derive(Default)]
pub struct Throttle {
    /// Per control: last line written, and the text waiting for its turn.
    slots: HashMap<&'static str, (Instant, Option<String>)>,
}

impl Throttle {
    pub const PERIOD: Duration = Duration::from_secs(1);

    pub fn note(&mut self, key: &'static str, text: String) {
        let now = Instant::now();
        match self.slots.get_mut(key) {
            Some((last, pending)) if now.duration_since(*last) < Self::PERIOD => *pending = Some(text),
            _ => {
                write(format_args!("{text}"));
                self.slots.insert(key, (now, None));
            }
        }
    }

    /// Writes the lines whose turn came.
    pub fn poll(&mut self) {
        let now = Instant::now();
        for (last, pending) in self.slots.values_mut() {
            if pending.is_some() && now.duration_since(*last) >= Self::PERIOD {
                if let Some(t) = pending.take() {
                    write(format_args!("{t}"));
                }
                *last = now;
            }
        }
    }

    /// Writes everything still waiting (at exit).
    pub fn flush(&mut self) {
        for (_, pending) in self.slots.values_mut() {
            if let Some(t) = pending.take() {
                write(format_args!("{t}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_shape() {
        let t = timestamp();
        assert!(t.len() >= 23, "{t}");
        assert_eq!(&t[4..5], "-");
        assert_eq!(&t[10..11], " ");
        assert_eq!(&t[19..20], ".");
    }

    #[test]
    fn throttle_keeps_the_last_value() {
        // The file is not open in tests: only the bookkeeping is checked.
        let mut t = Throttle::default();
        t.note("vfo", "a".into());
        t.note("vfo", "b".into());
        t.note("vfo", "c".into());
        assert_eq!(t.slots["vfo"].1.as_deref(), Some("c"));
        t.flush();
        assert!(t.slots["vfo"].1.is_none());
    }
}
