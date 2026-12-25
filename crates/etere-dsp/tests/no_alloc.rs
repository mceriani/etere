//! `Receiver::process` must not allocate once constructed (the caller's output
//! Vec excepted, which here has enough capacity).

use etere_dsp::synth::{generate, Modulation, SignalSpec};
use etere_dsp::{Mode, Receiver};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn process_does_not_allocate() {
    for fs in [2_000_000u32, 20_000_000] {
        let spec = SignalSpec {
            sample_rate: fs as f64,
            offset_hz: 100_000.0,
            modulation: Modulation::Fm { deviation_hz: 2_500.0 },
            noise_rms: 0.01,
            ..SignalSpec::default()
        };
        let iq = generate(&spec, 600_000);
        for mode in Mode::ALL {
            let mut rx = Receiver::new(fs);
            rx.set_mode(mode);
            rx.set_offset(100_000.0);
            rx.set_squelch(Some(-50.0));
            let mut audio = Vec::with_capacity(1 << 20);
            let before = ALLOCS.load(Ordering::SeqCst);
            for b in iq.chunks(262_143) {
                rx.process(b, &mut audio);
            }
            let after = ALLOCS.load(Ordering::SeqCst);
            assert_eq!(after - before, 0, "{mode:?} @ {fs}: {} allocations", after - before);
            assert!(!audio.is_empty());
        }
    }
}
