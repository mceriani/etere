//! Release builds use the Windows GUI subsystem (no console window). The
//! command-line modes attach to the console of the parent process when the
//! standard handles are not already redirected to a pipe or file.

#[cfg(windows)]
pub fn attach() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Console::{
        AttachConsole, GetStdHandle, ATTACH_PARENT_PROCESS, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
    };
    // SAFETY: plain Win32 calls without pointers from Rust.
    unsafe {
        let valid = |h: *mut core::ffi::c_void| !h.is_null() && h != INVALID_HANDLE_VALUE;
        if !valid(GetStdHandle(STD_OUTPUT_HANDLE)) && !valid(GetStdHandle(STD_ERROR_HANDLE)) {
            // Rust's stdout/stderr look the handle up on every write, so
            // printing works as soon as the console is attached. If the
            // parent has no console this fails and output is discarded.
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(not(windows))]
pub fn attach() {}
