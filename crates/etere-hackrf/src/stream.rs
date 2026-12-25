//! RX streaming: a dedicated USB thread keeps several bulk IN transfers in
//! flight on endpoint 0x81 and hands completed buffers to the consumer through
//! a bounded queue. Buffers come from a pool allocated once at start and are
//! recycled when the consumer drops its [`IqBlock`]; nothing is allocated per
//! block. If the consumer falls behind, blocks are dropped and counted: the
//! USB side never waits for the consumer.
//!
//! nusb 0.2 enables WinUSB RAW_IO on the IN endpoint when it is opened, which
//! keeps IN tokens flowing back-to-back across transfer boundaries (without it
//! the HackRF overruns at 20 MS/s). RAW_IO requires every transfer length to
//! be a multiple of the endpoint's max packet size (512 at high speed).

use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use nusb::transfer::{Buffer, Bulk, In, TransferError};
use nusb::{Endpoint, MaybeFuture};

use crate::device::Ctrl;
use crate::protocol::{request, TransceiverMode, RX_ENDPOINT};
use crate::{Error, RxError};

/// Buffer sizing for [`crate::HackRf::start_rx_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RxConfig {
    /// Bytes per bulk transfer (= per [`IqBlock`]); multiple of 512.
    /// 262144 bytes is 131072 complex samples, 6.5 ms at 20 MS/s.
    pub transfer_size: usize,
    /// Bulk transfers kept in flight.
    pub transfers_in_flight: usize,
    /// Capacity of the queue towards the consumer, in blocks.
    pub queue_depth: usize,
    /// Extra pool buffers the consumer may hold at once besides the queue.
    pub consumer_spare: usize,
}

impl Default for RxConfig {
    fn default() -> Self {
        RxConfig {
            transfer_size: 262_144,
            transfers_in_flight: 8,
            queue_depth: 16,
            consumer_spare: 2,
        }
    }
}

impl RxConfig {
    fn validate(&self) -> Result<(), Error> {
        if self.transfer_size == 0 || !self.transfer_size.is_multiple_of(512) {
            return Err(Error::InvalidParam("transfer_size must be a non-zero multiple of 512"));
        }
        if self.transfer_size > 16 * 1024 * 1024 {
            return Err(Error::InvalidParam("transfer_size too large"));
        }
        if self.transfers_in_flight == 0 || self.queue_depth == 0 {
            return Err(Error::InvalidParam("transfers_in_flight and queue_depth must be >= 1"));
        }
        Ok(())
    }

    fn pool_size(&self) -> usize {
        self.transfers_in_flight + self.queue_depth + self.consumer_spare
    }
}

/// Counters of a running stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RxStats {
    /// Bytes received from USB, including those of dropped blocks.
    pub bytes_received: u64,
    /// Blocks handed to the consumer queue.
    pub blocks_delivered: u64,
    /// Blocks discarded because the consumer queue was full or the consumer
    /// held every pool buffer.
    pub blocks_dropped: u64,
}

#[derive(Default)]
struct Counters {
    bytes: AtomicU64,
    delivered: AtomicU64,
    dropped: AtomicU64,
}

/// Free buffers. Capacity is reserved for the whole pool up front, so pushing
/// a buffer back never allocates.
struct Pool {
    free: Mutex<Vec<Buffer>>,
}

impl Pool {
    fn new(count: usize, size: usize) -> Pool {
        let mut free = Vec::with_capacity(count);
        for _ in 0..count {
            free.push(Buffer::new(size));
        }
        Pool {
            free: Mutex::new(free),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Buffer>> {
        self.free.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn take(&self) -> Option<Buffer> {
        self.lock().pop()
    }

    fn put(&self, buf: Buffer) {
        self.lock().push(buf);
    }
}

/// One block of interleaved signed 8-bit I/Q samples (I0, Q0, I1, Q1, ...).
/// Dropping it returns the buffer to the stream's pool.
pub struct IqBlock {
    buf: ManuallyDrop<Buffer>,
    pool: Arc<Pool>,
}

impl IqBlock {
    /// Number of complex samples in the block.
    pub fn sample_count(&self) -> usize {
        self.buf.len() / 2
    }

    /// The raw bytes as delivered by USB.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }
}

impl Deref for IqBlock {
    type Target = [i8];

    fn deref(&self) -> &[i8] {
        // SAFETY: u8 and i8 have identical size, alignment and validity.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<i8>(), self.buf.len()) }
    }
}

impl std::fmt::Debug for IqBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IqBlock").field("len", &self.buf.len()).finish()
    }
}

impl Drop for IqBlock {
    fn drop(&mut self) {
        // SAFETY: `buf` is not used after this point.
        let buf = unsafe { ManuallyDrop::take(&mut self.buf) };
        self.pool.put(buf);
    }
}

struct Shared {
    stop: AtomicBool,
    counters: Counters,
    end: Mutex<Option<RxError>>,
}

/// A running receive stream. Owns the USB thread; dropping it stops the
/// transfers, switches the transceiver off and joins the thread.
pub struct RxStream {
    rx: Receiver<IqBlock>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl RxStream {
    pub(crate) fn start(ctrl: Arc<Ctrl>, streaming: Arc<AtomicBool>, config: RxConfig) -> Result<RxStream, Error> {
        config.validate()?;
        let pool = Arc::new(Pool::new(config.pool_size(), config.transfer_size));
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            counters: Counters::default(),
            end: Mutex::new(None),
        });
        let (tx, rx) = mpsc::sync_channel::<IqBlock>(config.queue_depth);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), Error>>(1);

        let thread_shared = shared.clone();
        let thread = thread::Builder::new()
            .name("etere-hackrf-usb".into())
            .spawn(move || {
                usb_thread(ctrl, pool, tx, thread_shared, config, ready_tx);
                streaming.store(false, Ordering::Release);
            })
            .map_err(Error::Thread)?;

        let startup = ready_rx
            .recv()
            .unwrap_or_else(|_| Err(Error::Thread(std::io::Error::other("USB thread exited during startup"))));
        let stream = RxStream {
            rx,
            shared,
            thread: Some(thread),
        };
        // On startup failure, dropping `stream` joins the (already ending) thread.
        startup.map(|_| stream)
    }

    /// Waits up to `timeout` for the next block. After a terminal error
    /// (see [`RxError::is_terminal`]) every further call returns it again.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<IqBlock, RxError> {
        match self.rx.recv_timeout(timeout) {
            Ok(b) => Ok(b),
            Err(RecvTimeoutError::Timeout) => Err(RxError::Timeout),
            Err(RecvTimeoutError::Disconnected) => Err(self.end_reason()),
        }
    }

    /// Non-blocking variant of [`Self::recv_timeout`]: `Ok(None)` if no block is ready.
    pub fn try_recv(&self) -> Result<Option<IqBlock>, RxError> {
        match self.rx.try_recv() {
            Ok(b) => Ok(Some(b)),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => Err(self.end_reason()),
        }
    }

    fn end_reason(&self) -> RxError {
        self.shared
            .end
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .unwrap_or(RxError::Stopped)
    }

    pub fn stats(&self) -> RxStats {
        let c = &self.shared.counters;
        RxStats {
            bytes_received: c.bytes.load(Ordering::Relaxed),
            blocks_delivered: c.delivered.load(Ordering::Relaxed),
            blocks_dropped: c.dropped.load(Ordering::Relaxed),
        }
    }
}

impl Drop for RxStream {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Time without any completed transfer after which the stream is declared
/// stalled, whatever the firmware says.
const STALL_TIMEOUT: Duration = Duration::from_secs(5);
/// Fast path (firmware with GET_M0_STATE): after this much silence the M0
/// sample counter is sampled...
const QUIET_BEFORE_M0_CHECK: Duration = Duration::from_millis(500);
/// ...and if it has not advanced this much later (or the M0 left RX mode),
/// the device is not producing samples: stalled. A streaming M0 advances its
/// counter by 32 bytes per 16 samples at any rate, so this cannot misfire on
/// a healthy device; a device whose USB side is stuck sits in a perpetual
/// shortfall with a frozen counter.
const M0_CHECK_GAP: Duration = Duration::from_millis(250);
/// Upper bound on waiting for cancelled transfers at shutdown.
const CANCEL_TIMEOUT: Duration = Duration::from_secs(2);
const PARK_SLICE: Duration = Duration::from_millis(50);

type RxEndpoint = Endpoint<Bulk, In>;

fn usb_thread(
    ctrl: Arc<Ctrl>,
    pool: Arc<Pool>,
    tx: SyncSender<IqBlock>,
    shared: Arc<Shared>,
    config: RxConfig,
    ready: SyncSender<Result<(), Error>>,
) {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    // Opening the endpoint is what enables RAW_IO (nusb 0.2, Windows).
    let mut ep: RxEndpoint = match ctrl.interface().endpoint::<Bulk, In>(RX_ENDPOINT) {
        Ok(ep) => ep,
        Err(e) => {
            let _ = ready.send(Err(Error::Open(e.into())));
            return;
        }
    };
    // Clear a host-side halt a previous, aborted session may have left on the
    // pipe (WinUsb_ResetPipe). Harmless when the pipe is not halted.
    let _ = ep.clear_halt().wait();

    let mut startup_dead = false;
    {
        // The control lock is held from the RX request until the firmware has
        // finished its startup (see `Ctrl::settle_rx_locked`): no other
        // control request may reach the radio while it is being programmed.
        let _g = ctrl.guard();
        // Same order as libhackrf: the firmware enables the bulk IN endpoint
        // only when entering RX mode, so transfers are submitted afterwards.
        let mode = ctrl.out_locked(
            request::SET_TRANSCEIVER_MODE,
            TransceiverMode::Receive as u16,
            0,
            &[],
        );
        if let Err(e) = mode {
            drop(_g);
            shutdown(&ctrl, &mut ep, &mut cx);
            let _ = ready.send(Err(e));
            return;
        }
        for _ in 0..config.transfers_in_flight {
            // The pool holds more buffers than transfers in flight, so this succeeds.
            let buf = pool
                .take()
                .unwrap_or_else(|| Buffer::new(config.transfer_size));
            ep.submit(buf);
        }
        // A firmware that reports its M0 state but never starts counting
        // samples is wedged (see device.rs): report it right away.
        if !ctrl.settle_rx_locked() && ctrl.m0_supported() {
            startup_dead = true;
        }
    }
    let _ = ready.send(Ok(()));
    drop(ready);

    let counters = &shared.counters;
    let mut last_data = Instant::now();
    // (time, m0_count) of the last M0 sample taken during a silence.
    let mut m0_probe: Option<(Instant, u32)> = None;
    let end: Option<RxError> = loop {
        if shared.stop.load(Ordering::Acquire) {
            break None;
        }
        if startup_dead {
            break Some(RxError::Stalled);
        }
        let completion = match ep.poll_next_complete(&mut cx) {
            Poll::Pending => {
                let quiet = last_data.elapsed();
                if quiet > STALL_TIMEOUT {
                    break Some(RxError::Stalled);
                }
                if ctrl.m0_supported() && quiet > QUIET_BEFORE_M0_CHECK {
                    let due = m0_probe.is_none_or(|(t, _)| t.elapsed() >= M0_CHECK_GAP);
                    if due {
                        if let Ok(s) = ctrl.m0_state() {
                            if s.rx_dead(m0_probe.map(|(_, c)| c)) {
                                break Some(RxError::Stalled);
                            }
                            m0_probe = Some((Instant::now(), s.m0_count));
                        }
                    }
                }
                thread::park_timeout(PARK_SLICE);
                continue;
            }
            Poll::Ready(c) => c,
        };
        let data = completion.buffer;
        if let Err(e) = completion.status {
            pool.put(data);
            break Some(match e {
                TransferError::Disconnected => RxError::Disconnected,
                TransferError::Cancelled => RxError::Stopped,
                other => RxError::Usb(other.into()),
            });
        }
        last_data = Instant::now();
        m0_probe = None;
        if data.is_empty() {
            ep.submit(data);
            continue;
        }
        counters.bytes.fetch_add(data.len() as u64, Ordering::Relaxed);

        // Keep the hardware fed first, then hand the filled buffer over.
        // Every pool buffer keeps `requested_len == transfer_size`.
        match pool.take() {
            None => {
                // Consumer holds every buffer: discard this block's data.
                counters.dropped.fetch_add(1, Ordering::Relaxed);
                ep.submit(data);
            }
            Some(fresh) => {
                ep.submit(fresh);
                let block = IqBlock {
                    buf: ManuallyDrop::new(data),
                    pool: pool.clone(),
                };
                match tx.try_send(block) {
                    Ok(()) => {
                        counters.delivered.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(TrySendError::Full(block)) => {
                        // Dropping the block returns its buffer to the pool.
                        drop(block);
                        counters.dropped.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(TrySendError::Disconnected(_)) => break None,
                }
            }
        }
    };

    shutdown(&ctrl, &mut ep, &mut cx);
    *shared.end.lock().unwrap_or_else(|p| p.into_inner()) = end;
    // `tx` drops here: the consumer sees the end after draining queued blocks;
    // `ep` drops here too, releasing the endpoint for the next stream.
}

/// Cancels and reaps all transfers (bounded wait), then switches the
/// transceiver off. Errors are ignored: on unplug there is nothing to talk to.
fn shutdown(ctrl: &Ctrl, ep: &mut RxEndpoint, cx: &mut Context<'_>) {
    ep.cancel_all();
    let deadline = Instant::now() + CANCEL_TIMEOUT;
    while ep.pending() > 0 && Instant::now() < deadline {
        match ep.poll_next_complete(cx) {
            Poll::Ready(_) => {}
            Poll::Pending => thread::park_timeout(PARK_SLICE),
        }
    }
    // Waits for the firmware's shutdown to finish, so that requests sent
    // right after the stream is dropped (e.g. a new sample rate) cannot race it.
    let _ = ctrl.set_off_settled();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq_block_returns_buffer_to_pool() {
        let pool = Arc::new(Pool::new(2, 1024));
        let mut v = pool.take().unwrap();
        let ptr = v.as_ptr();
        v.extend_from_slice(&[0x01, 0xFF, 0x80, 0x7F]);
        let block = IqBlock {
            buf: ManuallyDrop::new(v),
            pool: pool.clone(),
        };
        assert_eq!(&block[..], &[1i8, -1, -128, 127]);
        assert_eq!(block.sample_count(), 2);
        assert_eq!(pool.lock().len(), 1);
        drop(block);
        let free = pool.lock();
        assert_eq!(free.len(), 2);
        assert!(free
            .iter()
            .any(|b| b.as_ptr() == ptr && b.capacity() >= 1024 && b.requested_len() == 1024));
    }

    #[test]
    fn pool_put_does_not_reallocate_free_list() {
        let pool = Pool::new(4, 16);
        let cap = pool.lock().capacity();
        let taken: Vec<_> = (0..4).map(|_| pool.take().unwrap()).collect();
        assert!(pool.take().is_none());
        for b in taken {
            pool.put(b);
        }
        assert_eq!(pool.lock().capacity(), cap);
    }

    #[test]
    fn config_validation() {
        assert!(RxConfig::default().validate().is_ok());
        let bad = RxConfig {
            transfer_size: 1000,
            ..RxConfig::default()
        };
        assert!(bad.validate().is_err());
        let bad = RxConfig {
            queue_depth: 0,
            ..RxConfig::default()
        };
        assert!(bad.validate().is_err());
    }

    fn assert_send<T: Send>() {}

    #[test]
    fn types_are_send() {
        assert_send::<IqBlock>();
        assert_send::<RxStream>();
    }
}
