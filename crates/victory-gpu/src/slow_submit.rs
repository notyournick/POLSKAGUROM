//! Per-call CPU timings in ordinary release builds. No GPU queries or waits.
//! Enabled by VICTORY_SLOW_SUBMIT_MS; only calls exceeding it are logged.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(crate) struct Trace {
    timing: Option<Timing>,
}

struct Timing {
    began: Instant,
    last: Instant,
    unix_us: u128,
    id: u64,
    frame: u64,
    scope: &'static str,
    lists: usize,
    parts: usize,
    stage: &'static str,
    stages: [(&'static str, u64); 48],
    count: usize,
    threshold: Duration,
}

impl Trace {
    pub(crate) fn new(scope: &'static str, lists: usize, parts: usize, stage: &'static str) -> Self {
        static THRESHOLD: OnceLock<Option<Duration>> = OnceLock::new();
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let threshold = THRESHOLD.get_or_init(|| {
            std::env::var("VICTORY_SLOW_SUBMIT_MS").ok()?.parse::<u64>().ok()
                .filter(|ms| *ms > 0).map(Duration::from_millis)
        });
        Self { timing: threshold.map(|threshold| {
            let began = Instant::now();
            Timing {
                began, last: began,
                unix_us: SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_micros(),
                id: NEXT.fetch_add(1, Ordering::Relaxed), frame: crate::frame::current(), scope, lists, parts, stage,
                stages: [("", 0); 48], count: 0, threshold,
            }
        }) }
    }

    pub(crate) fn next(&mut self, stage: &'static str) {
        if let Some(t) = &mut self.timing {
            let now = Instant::now();
            // Difference cumulative microseconds so stages sum to total_us.
            let us = (now.duration_since(t.began).as_micros()
                - t.last.duration_since(t.began).as_micros()) as u64;
            if let Some((_, sum)) = t.stages[..t.count].iter_mut().find(|(name, _)| *name == t.stage) {
                *sum += us;
            } else if t.count < t.stages.len() - 1 {
                t.stages[t.count] = (t.stage, us);
                t.count += 1;
            } else {
                let last = t.stages.len() - 1;
                t.stages[last].0 = "other_stages";
                t.stages[last].1 += us;
                t.count = t.stages.len();
            }
            t.last = now;
            t.stage = stage;
        }
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        self.next("done");
        let Some(t) = &self.timing else { return };
        let total_us = t.last.duration_since(t.began).as_micros() as u64;
        if Duration::from_micros(total_us) < t.threshold { return; }
        // Fixed storage on the hot path; formatting only for slow calls.
        let stages_us = t.stages[..t.count].iter()
            .map(|(name, us)| format!("{name}:{us}"))
            .collect::<Vec<_>>().join(";");
        let thread = std::thread::current();
        tracing::info!(id = t.id, frame = t.frame, scope = t.scope, start_unix_us = t.unix_us as u64,
            end_unix_us = (t.unix_us + u128::from(total_us)) as u64,
            total_us, lists = t.lists, parts = t.parts,
            thread = thread.name().unwrap_or("unnamed"), stages_us = %stages_us,
            "slow submission trace");
    }
}
