//! Heap used by the FT8 receiver (alone in this test binary, so the
//! counting allocator sees only it).

use etere_dsp::ft8::Ft8Receiver;
use etere_dsp::Complex32;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

struct Counting;
static CURRENT: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let c = CURRENT.fetch_add(l.size() as isize, Ordering::Relaxed) + l.size() as isize;
        PEAK.fetch_max(c, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        CURRENT.fetch_sub(l.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn decoder_heap_peak_is_under_4_mb() {
    let rate = 5_000.0;
    // Three slots of a weak tone pattern in low noise (deterministic).
    let x: Vec<Complex32> = (0..(50.0 * rate) as usize)
        .map(|i| {
            let k = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
            Complex32::new((k & 0xFF) as f32 / 256.0 - 0.5, ((k >> 8) & 0xFF) as f32 / 256.0 - 0.5)
        })
        .collect();
    let mut out = Vec::with_capacity(64);
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let mut rx = Ft8Receiver::new(rate, 1_797_000_000.0 - 2.5, 1_500.0);
    for c in x.chunks(1000) {
        rx.process(c, &mut out);
    }
    rx.flush(&mut out);
    let peak = PEAK.load(Ordering::Relaxed) - before;
    assert!(rx.slots_done() >= 3);
    eprintln!("FT8 receiver heap peak {peak} bytes, accounted {} bytes", rx.memory_bytes());
    assert!(peak < 4 << 20, "heap peak {peak} bytes");
}
