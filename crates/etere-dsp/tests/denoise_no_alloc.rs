//! `Denoiser::process` must not allocate once constructed (own test binary:
//! the counting allocator sees every thread).

use etere_dsp::Denoiser;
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
fn denoiser_does_not_allocate() {
    let mut d = Denoiser::new();
    // Noise with gaps of exact zeros and a tone, odd block sizes, switching.
    let mut x: Vec<f32> = (0..48_000 * 4)
        .map(|i| {
            let n = ((i as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let t = (i as f32 * 0.13).sin() * 0.2;
            if (48_000..60_000).contains(&i) { 0.0 } else { 0.1 * n + t }
        })
        .collect();
    let before = ALLOCS.load(Ordering::SeqCst);
    for (k, c) in x.chunks_mut(331).enumerate() {
        if k % 97 == 0 {
            d.set_strength(if k % 2 == 0 { Some(0.7) } else { None });
        }
        d.process(c);
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(after - before, 0, "{} allocations", after - before);
}
