//! The TETRA speech decoder (feature `tetra-voice`): the official ETSI
//! EN 300 395-2 reference decoder, compiled unmodified into a shared library
//! outside this repository (recipe in `tools/tetra-sdec/`) and loaded at run
//! time: `tetra-sdec.dll` on Windows, `libtetra-sdec.so` on Linux and other
//! Unix systems, `libtetra-sdec.dylib` on macOS. It is looked for in the
//! directory of the running executable, or at the path in the environment
//! variable `ETERE_TETRA_SDEC` when that is set (tests). A missing or
//! incomplete library is a normal state: TETRA voice is then simply not
//! available.
//!
//! The reference decoder keeps its state in global variables: one decoder
//! per process, used by one thread at a time. [`SpeechDecoder`] is the
//! process-wide handle behind a mutex. All `unsafe` code of the TETRA voice
//! is in this module.

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The platforms the library's file name depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    Windows,
    MacOs,
    /// Linux and the other Unix systems.
    Unix,
}

impl Platform {
    /// The platform this program was built for.
    pub const CURRENT: Platform = if cfg!(windows) {
        Platform::Windows
    } else if cfg!(target_os = "macos") {
        Platform::MacOs
    } else {
        Platform::Unix
    };

    /// File name of the decoder library on this platform.
    pub const fn lib_name(self) -> &'static str {
        match self {
            Platform::Windows => "tetra-sdec.dll",
            Platform::MacOs => "libtetra-sdec.dylib",
            Platform::Unix => "libtetra-sdec.so",
        }
    }
}

/// File name of the library on this platform.
pub const LIB_NAME: &str = Platform::CURRENT.lib_name();
/// Environment variable with the library's path (tests).
pub const LIB_ENV: &str = "ETERE_TETRA_SDEC";
/// Serial words per frame: bad frame indicator + 137 bits.
pub const SERIAL_LEN: usize = 138;
/// Samples per frame at 8 kHz (30 ms).
pub const FRAME_SAMPLES: usize = 240;

type InitFn = unsafe extern "C" fn();
type Bits2PrmFn = unsafe extern "C" fn(*mut i16, *mut i16);
type DecodFn = unsafe extern "C" fn(*mut i16, *mut i16);
type PostFn = unsafe extern "C" fn(*mut i16, i16);

/// The four entry points of the reference decoder, as its `main` uses them.
struct Entry {
    init: InitFn,
    bits2prm: Bits2PrmFn,
    decod: DecodFn,
    post: PostFn,
}

/// The loaded decoder (process-wide).
pub struct SpeechDecoder {
    entry: Entry,
}

/// Something that turns a 138-word serial frame into 240 samples at 8 kHz:
/// the reference decoder, or a stub in the tests.
pub trait Synth {
    /// Resets the decoder's state (a new call).
    fn reset(&mut self);
    /// One frame: `serial[0]` = bad frame indicator (0/1), then 137 bits.
    fn frame(&mut self, serial: &mut [i16; SERIAL_LEN], out: &mut [i16; FRAME_SAMPLES]);
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryW(name: *const u16) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_char, c_int, c_void};

    pub const RTLD_NOW: c_int = 2;
    /// Keeps the library's symbols out of the global namespace (0 on Linux
    /// and the BSDs, 4 on macOS).
    pub const RTLD_LOCAL: c_int = if cfg!(target_os = "macos") { 4 } else { 0 };

    #[cfg_attr(all(target_os = "linux", target_env = "gnu"), link(name = "dl"))]
    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlerror() -> *mut c_char;
    }
}

/// Where the library is looked for: `ETERE_TETRA_SDEC`, else beside the exe.
pub fn lib_path() -> Option<std::path::PathBuf> {
    lib_path_from(std::env::var_os(LIB_ENV), std::env::current_exe().ok(), LIB_NAME)
}

/// [`lib_path`] with its inputs given: the environment variable's value,
/// the executable's path, the library's file name.
fn lib_path_from(env: Option<std::ffi::OsString>, exe: Option<std::path::PathBuf>, name: &str) -> Option<std::path::PathBuf> {
    if let Some(p) = env {
        return Some(p.into());
    }
    Some(exe?.parent()?.join(name))
}

/// The phrase of a missing decoder, with this platform's file name.
pub fn not_installed() -> String {
    format!("not installed ({LIB_NAME})")
}

/// Turns the four symbols into the entry points.
///
/// # Safety
/// The pointers must be the exported functions of the reference decoder
/// (EN 300 395-2: `void Init_Decod_Tetra(void)`, `void
/// Bits2prm_Tetra(short*, short*)`, `void Decod_Tetra(short*, short*)`,
/// `void Post_Process(short*, short)`), from a library that is never
/// unloaded.
unsafe fn entry_from(i: *mut c_void, b: *mut c_void, d: *mut c_void, p: *mut c_void) -> Entry {
    // SAFETY: see the function's contract; a function pointer has the size
    // of a data pointer on the supported targets.
    unsafe {
        Entry {
            init: std::mem::transmute::<*mut c_void, InitFn>(i),
            bits2prm: std::mem::transmute::<*mut c_void, Bits2PrmFn>(b),
            decod: std::mem::transmute::<*mut c_void, DecodFn>(d),
            post: std::mem::transmute::<*mut c_void, PostFn>(p),
        }
    }
}

#[cfg(windows)]
fn load_entry(path: &std::path::Path) -> Result<Entry, String> {
    use std::os::windows::ffi::OsStrExt;
    if !path.is_file() {
        return Err(format!("{} not found", path.display()));
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call.
    // The library is never freed: the function pointers below stay valid
    // for the life of the process.
    let module = unsafe { sys::LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err(format!("{}: the DLL does not load", path.display()));
    }
    let sym = |name: &[u8]| -> Result<*mut c_void, String> {
        debug_assert_eq!(name.last(), Some(&0));
        // SAFETY: `module` is a loaded module handle; `name` is a
        // NUL-terminated ASCII string.
        let p = unsafe { sys::GetProcAddress(module, name.as_ptr()) };
        if p.is_null() {
            Err(format!("{}: the function {} is missing", path.display(), String::from_utf8_lossy(&name[..name.len() - 1])))
        } else {
            Ok(p)
        }
    };
    let (i, b, d, p) = (sym(b"Init_Decod_Tetra\0")?, sym(b"Bits2prm_Tetra\0")?, sym(b"Decod_Tetra\0")?, sym(b"Post_Process\0")?);
    // SAFETY: the exported functions of the reference decoder; the DLL is
    // never freed.
    Ok(unsafe { entry_from(i, b, d, p) })
}

#[cfg(unix)]
fn load_entry(path: &std::path::Path) -> Result<Entry, String> {
    use std::ffi::{CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    if !path.is_file() {
        return Err(format!("{} not found", path.display()));
    }
    // An absolute path, so that `dlopen` never searches the system's
    // library directories for a relative name.
    let abs = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let c_path = CString::new(abs.as_os_str().as_bytes()).map_err(|_| format!("{}: invalid path", path.display()))?;
    let last_error = || {
        // SAFETY: `dlerror` returns NULL or a NUL-terminated string valid
        // until the next dl* call on this thread; it is copied at once.
        let e = unsafe { sys::dlerror() };
        if e.is_null() {
            String::new()
        } else {
            // SAFETY: non-null, NUL-terminated (see above).
            format!(" ({})", unsafe { CStr::from_ptr(e) }.to_string_lossy())
        }
    };
    // SAFETY: `c_path` is a NUL-terminated path that outlives the call. The
    // library is never closed: the function pointers below stay valid for
    // the life of the process. RTLD_LOCAL keeps its symbols out of the
    // global namespace.
    let handle = unsafe { sys::dlopen(c_path.as_ptr(), sys::RTLD_NOW | sys::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(format!("{}: the library does not load{}", path.display(), last_error()));
    }
    let sym = |name: &CStr| -> Result<*mut c_void, String> {
        // SAFETY: `handle` is a loaded library handle; `name` is a
        // NUL-terminated ASCII string.
        let p = unsafe { sys::dlsym(handle, name.as_ptr()) };
        if p.is_null() {
            Err(format!("{}: the function {} is missing", path.display(), name.to_string_lossy()))
        } else {
            Ok(p)
        }
    };
    let (i, b, d, p) = (sym(c"Init_Decod_Tetra")?, sym(c"Bits2prm_Tetra")?, sym(c"Decod_Tetra")?, sym(c"Post_Process")?);
    // SAFETY: the exported functions of the reference decoder; the library
    // is never closed.
    Ok(unsafe { entry_from(i, b, d, p) })
}

#[cfg(not(any(windows, unix)))]
fn load_entry(path: &std::path::Path) -> Result<Entry, String> {
    Err(format!("{}: library loading not available on this system", path.display()))
}

/// The process-wide decoder: loaded once (first use); `Err` with the reason
/// when it is not available.
fn global() -> &'static Result<Mutex<SpeechDecoder>, String> {
    static DEC: OnceLock<Result<Mutex<SpeechDecoder>, String>> = OnceLock::new();
    DEC.get_or_init(|| {
        let path = lib_path().ok_or_else(|| "path of the executable not available".to_string())?;
        let entry = load_entry(&path)?;
        let mut d = SpeechDecoder { entry };
        d.reset();
        Ok(Mutex::new(d))
    })
}

/// The decoder, locked for the caller (frames of one call go through one
/// guard at a time), or why it is not available.
pub fn lock() -> Result<MutexGuard<'static, SpeechDecoder>, &'static str> {
    match global() {
        Ok(m) => Ok(m.lock().unwrap_or_else(|p| p.into_inner())),
        Err(e) => Err(e.as_str()),
    }
}

/// Whether the library is available (loads it on first use).
pub fn available() -> Result<(), &'static str> {
    global().as_ref().map(|_| ()).map_err(|e| e.as_str())
}

impl Synth for SpeechDecoder {
    fn reset(&mut self) {
        // SAFETY: `Init_Decod_Tetra` only resets the decoder's globals; the
        // mutex around `SpeechDecoder` makes this the only thread inside
        // the decoder.
        unsafe { (self.entry.init)() }
    }

    fn frame(&mut self, serial: &mut [i16; SERIAL_LEN], out: &mut [i16; FRAME_SAMPLES]) {
        let mut parm = [0i16; 24];
        // SAFETY: the buffers have the sizes the reference `main` gives
        // these functions (serial 138 words, parameters 24, synthesis 240
        // samples, n = 240) and live across the calls; one thread at a time
        // (the mutex).
        unsafe {
            (self.entry.bits2prm)(serial.as_mut_ptr(), parm.as_mut_ptr());
            (self.entry.decod)(parm.as_mut_ptr(), out.as_mut_ptr());
            (self.entry.post)(out.as_mut_ptr(), FRAME_SAMPLES as i16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    #[test]
    fn file_name_per_platform() {
        assert_eq!(Platform::Windows.lib_name(), "tetra-sdec.dll");
        assert_eq!(Platform::MacOs.lib_name(), "libtetra-sdec.dylib");
        assert_eq!(Platform::Unix.lib_name(), "libtetra-sdec.so");
        let expected = if cfg!(windows) {
            "tetra-sdec.dll"
        } else if cfg!(target_os = "macos") {
            "libtetra-sdec.dylib"
        } else {
            "libtetra-sdec.so"
        };
        assert_eq!(LIB_NAME, expected);
        assert_eq!(not_installed(), format!("not installed ({expected})"));
    }

    #[test]
    fn path_env_override_else_beside_the_exe() {
        let exe = PathBuf::from("prog").join("bin").join("etere");
        assert_eq!(lib_path_from(None, Some(exe.clone()), "x.so"), Some(Path::new("prog").join("bin").join("x.so")));
        let env = std::ffi::OsString::from("altrove/lib.so");
        assert_eq!(lib_path_from(Some(env), Some(exe), "x.so"), Some(PathBuf::from("altrove/lib.so")));
        assert_eq!(lib_path_from(None, None, "x.so"), None);
    }

    #[test]
    fn missing_file_is_not_installed() {
        let p = std::env::temp_dir().join("etere-no-such-dir").join(LIB_NAME);
        let e = load_entry(&p).err().expect("a missing library must not load");
        assert!(e.ends_with("not found"), "{e}");
    }
}
