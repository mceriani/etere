//! Identification snapshots, worker side: a thread that runs
//! [`etere_dsp::snapshot::Snapshotter`] on a raw IQ buffer taken by the scan
//! during its sweep. One buffer only: while the worker holds it the scan
//! takes no snapshot (it never waits for the worker).

use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use etere_dsp::snapshot::{Outcome, Snapshotter, Target};

/// Work for the thread: the buffer (interleaved i8 IQ) and what to look at.
pub struct Job {
    pub buf: Vec<i8>,
    pub rate: u32,
    pub centre_hz: f64,
    pub targets: Vec<Target>,
    pub pass: u32,
    /// Ids of the rows in the scan log when the snapshot was taken: the
    /// speech evidence of any other row is dropped.
    pub live: Vec<u32>,
    /// Taken by a re-observation from the look that just found the row
    /// present (see `Snapshotter::analyse_present`).
    pub proven: bool,
}

/// The buffer back, with the results.
pub struct Done {
    pub buf: Vec<i8>,
    pub pass: u32,
    pub centre_hz: f64,
    pub outcomes: Vec<Outcome>,
    /// Worker time spent on the job, seconds.
    pub seconds: f64,
}

pub struct SnapWorker {
    tx: Option<Sender<Job>>,
    rx: Receiver<Done>,
    /// The buffer, when the worker does not hold it.
    spare: Option<Vec<i8>>,
}

impl SnapWorker {
    pub fn new() -> SnapWorker {
        let (tx, jobs) = mpsc::channel::<Job>();
        let (done, rx) = mpsc::channel::<Done>();
        let spawned = std::thread::Builder::new().name("etere-snapshot".into()).spawn(move || {
            // One snapshotter per input rate (the scan's and the
            // re-observations'): building one plans its FFTs and filter. The
            // speech evidence follows the one in use.
            let mut cache: Vec<Snapshotter> = Vec::new();
            let mut last: Option<usize> = None;
            while let Ok(job) = jobs.recv() {
                let t0 = Instant::now();
                let i = match cache.iter().position(|s| s.input_rate() == job.rate as f64) {
                    Some(i) => i,
                    None => {
                        cache.push(Snapshotter::new(job.rate));
                        cache.len() - 1
                    }
                };
                if let Some(l) = last.filter(|&l| l != i) {
                    let (a, b) = cache.split_at_mut(i.max(l));
                    if i < l {
                        a[i].take_speech_from(&mut b[0]);
                    } else {
                        b[0].take_speech_from(&mut a[l]);
                    }
                }
                last = Some(i);
                let s = &mut cache[i];
                let mut live = job.live.clone();
                live.sort_unstable();
                s.retain_speech(|id| live.binary_search(&id).is_ok());
                let outcomes = if job.proven { s.analyse_present(&job.buf, job.centre_hz, &job.targets) } else { s.analyse(&job.buf, job.centre_hz, &job.targets) };
                let r = Done { buf: job.buf, pass: job.pass, centre_hz: job.centre_hz, outcomes, seconds: t0.elapsed().as_secs_f64() };
                if done.send(r).is_err() {
                    break;
                }
            }
        });
        // Without the thread no buffer is ever lent: no snapshots.
        let spare = spawned.is_ok().then(Vec::new);
        SnapWorker { tx: Some(tx), rx, spare }
    }

    /// The buffer for a new snapshot (cleared), or None while the worker
    /// holds it.
    pub fn take_buffer(&mut self) -> Option<Vec<i8>> {
        let mut b = self.spare.take()?;
        b.clear();
        Some(b)
    }

    /// Returns a buffer taken with [`Self::take_buffer`] but not submitted.
    pub fn give_back(&mut self, buf: Vec<i8>) {
        self.spare = Some(buf);
    }

    pub fn submit(&mut self, job: Job) {
        if let Some(tx) = &self.tx {
            if let Err(e) = tx.send(job) {
                self.spare = Some(e.0.buf);
            }
        }
    }

    /// A finished job, if any (its buffer is kept for the next snapshot).
    pub fn poll(&mut self) -> Option<Done> {
        let mut d = self.rx.try_recv().ok()?;
        self.spare = Some(std::mem::take(&mut d.buf));
        Some(d)
    }
}

impl Drop for SnapWorker {
    fn drop(&mut self) {
        // The thread ends after the job in hand; it is not waited for (the
        // DSP thread must not stall).
        self.tx.take();
    }
}
