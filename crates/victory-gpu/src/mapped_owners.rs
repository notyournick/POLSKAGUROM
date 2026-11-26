//! Lock-free host allocation owner tracking (off by default).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Category of host GPU/CPU mapped allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum OwnerKind {
    UploadBuffer = 0,
    ReadbackBuffer = 1,
    CardBuffer = 2,
    GpuUploadBuffer = 3,
    TextureStaging = 4,
    DescriptorHeap = 5,
    TitleMemory = 6,
    Other = 7,
}

impl OwnerKind {
    pub const COUNT: usize = 8;

    /// Returns the short identifier used in `ramline` logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UploadBuffer => "upload",
            Self::ReadbackBuffer => "readback",
            Self::CardBuffer => "card",
            Self::GpuUploadBuffer => "gpu_upload",
            Self::TextureStaging => "tex_staging",
            Self::DescriptorHeap => "desc_heap",
            Self::TitleMemory => "title_mem",
            Self::Other => "other",
        }
    }
}

/// Per-owner allocation statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnerStats {
    pub live_count: u64,
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub total_allocs: u64,
    pub total_frees: u64,
}

/// Point-in-time snapshot of all owner categories and totals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnersSnapshot {
    pub by_kind: [OwnerStats; OwnerKind::COUNT],
    pub total_live_bytes: u64,
    pub total_peak_bytes: u64,
}

struct AtomicOwnerStats {
    live_count: AtomicU64,
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    total_allocs: AtomicU64,
    total_frees: AtomicU64,
}

impl AtomicOwnerStats {
    const fn new() -> Self {
        Self {
            live_count: AtomicU64::new(0),
            live_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            total_allocs: AtomicU64::new(0),
            total_frees: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> OwnerStats {
        OwnerStats {
            live_count: self.live_count.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            peak_bytes: self.peak_bytes.load(Ordering::Relaxed),
            total_allocs: self.total_allocs.load(Ordering::Relaxed),
            total_frees: self.total_frees.load(Ordering::Relaxed),
        }
    }

    fn reset(&self) {
        self.live_count.store(0, Ordering::Relaxed);
        self.live_bytes.store(0, Ordering::Relaxed);
        self.peak_bytes.store(0, Ordering::Relaxed);
        self.total_allocs.store(0, Ordering::Relaxed);
        self.total_frees.store(0, Ordering::Relaxed);
    }
}

/// Lock-free tracker for mapped host allocations by owner kind.
pub struct MappedOwnersTracker {
    by_kind: [AtomicOwnerStats; OwnerKind::COUNT],
    total_live_bytes: AtomicU64,
    total_peak_bytes: AtomicU64,
}

impl MappedOwnersTracker {
    /// Creates a zero-initialized tracker.
    pub const fn new() -> Self {
        Self {
            by_kind: [
                AtomicOwnerStats::new(),
                AtomicOwnerStats::new(),
                AtomicOwnerStats::new(),
                AtomicOwnerStats::new(),
                AtomicOwnerStats::new(),
                AtomicOwnerStats::new(),
                AtomicOwnerStats::new(),
                AtomicOwnerStats::new(),
            ],
            total_live_bytes: AtomicU64::new(0),
            total_peak_bytes: AtomicU64::new(0),
        }
    }

    /// Records an allocation of `bytes` under `kind` and updates peak watermarks.
    pub fn record_alloc(&self, kind: OwnerKind, bytes: u64) {
        let entry = &self.by_kind[kind as usize];
        entry.live_count.fetch_add(1, Ordering::Relaxed);
        entry.total_allocs.fetch_add(1, Ordering::Relaxed);
        let new_kind_live = entry.live_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        entry.peak_bytes.fetch_max(new_kind_live, Ordering::Relaxed);

        let new_total_live = self.total_live_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.total_peak_bytes
            .fetch_max(new_total_live, Ordering::Relaxed);
    }

    /// Records a deallocation of `bytes` under `kind` using saturating CAS (never underflows).
    pub fn record_free(&self, kind: OwnerKind, bytes: u64) {
        let entry = &self.by_kind[kind as usize];
        entry.total_frees.fetch_add(1, Ordering::Relaxed);
        saturating_sub_atomic(&entry.live_count, 1);
        saturating_sub_atomic(&entry.live_bytes, bytes);
        saturating_sub_atomic(&self.total_live_bytes, bytes);
    }

    /// Returns a relaxed snapshot of all owner stats and totals.
    pub fn snapshot(&self) -> OwnersSnapshot {
        let mut by_kind = [OwnerStats::default(); OwnerKind::COUNT];
        for (i, slot) in self.by_kind.iter().enumerate() {
            by_kind[i] = slot.snapshot();
        }
        OwnersSnapshot {
            by_kind,
            total_live_bytes: self.total_live_bytes.load(Ordering::Relaxed),
            total_peak_bytes: self.total_peak_bytes.load(Ordering::Relaxed),
        }
    }

    /// Resets all counters and peaks to zero.
    pub fn reset(&self) {
        for slot in &self.by_kind {
            slot.reset();
        }
        self.total_live_bytes.store(0, Ordering::Relaxed);
        self.total_peak_bytes.store(0, Ordering::Relaxed);
    }
}

fn saturating_sub_atomic(atom: &AtomicU64, delta: u64) {
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(delta);
        match atom.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

static GLOBAL_TRACKER: MappedOwnersTracker = MappedOwnersTracker::new();
static AUDIT_ENABLED: OnceLock<bool> = OnceLock::new();
static LAST_LOG_SECS: AtomicU64 = AtomicU64::new(0);

/// Parses an environment variable value to determine whether RAM audit is enabled.
pub fn audit_enabled_from(val: Option<&str>) -> bool {
    match val {
        Some(s) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        None => false,
    }
}

/// Returns `true` if `VICTORY_RAM_AUDIT` or `VICTORY_MAPPED_OWNERS` is enabled.
pub fn is_enabled() -> bool {
    *AUDIT_ENABLED.get_or_init(|| {
        let ram = std::env::var("VICTORY_RAM_AUDIT").ok();
        let owners = std::env::var("VICTORY_MAPPED_OWNERS").ok();
        audit_enabled_from(ram.as_deref()) || audit_enabled_from(owners.as_deref())
    })
}

/// Records an allocation in the global tracker when auditing is enabled.
pub fn record_alloc(kind: OwnerKind, bytes: u64) {
    if !is_enabled() {
        return;
    }
    GLOBAL_TRACKER.record_alloc(kind, bytes);
    maybe_log_ramline();
}

/// Records a deallocation in the global tracker when auditing is enabled.
pub fn record_free(kind: OwnerKind, bytes: u64) {
    if !is_enabled() {
        return;
    }
    GLOBAL_TRACKER.record_free(kind, bytes);
}

/// Returns a snapshot from the global tracker.
pub fn snapshot() -> OwnersSnapshot {
    GLOBAL_TRACKER.snapshot()
}

/// Formats a deterministic single-line `ramline` summary in MiB (1 decimal place).
pub fn format_ramline(snapshot: &OwnersSnapshot) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    let total_mb = snapshot.total_live_bytes as f64 / MIB;
    let peak_mb = snapshot.total_peak_bytes as f64 / MIB;
    let upload_mb = snapshot.by_kind[OwnerKind::UploadBuffer as usize].live_bytes as f64 / MIB;
    let readback_mb = snapshot.by_kind[OwnerKind::ReadbackBuffer as usize].live_bytes as f64 / MIB;
    let card_mb = snapshot.by_kind[OwnerKind::CardBuffer as usize].live_bytes as f64 / MIB;
    let gpu_upload_mb =
        snapshot.by_kind[OwnerKind::GpuUploadBuffer as usize].live_bytes as f64 / MIB;
    let tex_staging_mb =
        snapshot.by_kind[OwnerKind::TextureStaging as usize].live_bytes as f64 / MIB;
    let desc_heap_mb =
        snapshot.by_kind[OwnerKind::DescriptorHeap as usize].live_bytes as f64 / MIB;
    let title_mem_mb = snapshot.by_kind[OwnerKind::TitleMemory as usize].live_bytes as f64 / MIB;
    let other_mb = snapshot.by_kind[OwnerKind::Other as usize].live_bytes as f64 / MIB;

    format!(
        "ramline total_mb={total_mb:.1} peak_mb={peak_mb:.1} upload_mb={upload_mb:.1} \
         readback_mb={readback_mb:.1} card_mb={card_mb:.1} gpu_upload_mb={gpu_upload_mb:.1} \
         tex_staging_mb={tex_staging_mb:.1} desc_heap_mb={desc_heap_mb:.1} \
         title_mem_mb={title_mem_mb:.1} other_mb={other_mb:.1}"
    )
}

fn maybe_log_ramline() {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let prev = LAST_LOG_SECS.load(Ordering::Relaxed);
    if now_secs.saturating_sub(prev) >= 5
        && LAST_LOG_SECS
            .compare_exchange(prev, now_secs, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!("{}", format_ramline(&snapshot()));
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocatorTrimStats {
    pub trim_runs: u64,
    pub lists_dropped: u64,
    pub scratch_bytes_freed: u64,
}

static TRIM_RUNS: AtomicU64 = AtomicU64::new(0);
static LISTS_DROPPED: AtomicU64 = AtomicU64::new(0);
static SCRATCH_BYTES_FREED: AtomicU64 = AtomicU64::new(0);

/// Records an idle command-list/allocator trim pass.
pub fn record_allocator_trim(lists_dropped: u64, scratch_bytes_freed: u64) {
    if lists_dropped > 0 {
        TRIM_RUNS.fetch_add(1, Ordering::Relaxed);
        LISTS_DROPPED.fetch_add(lists_dropped, Ordering::Relaxed);
        SCRATCH_BYTES_FREED.fetch_add(scratch_bytes_freed, Ordering::Relaxed);
    }
}

/// Returns a relaxed snapshot of command-list/allocator trim statistics.
pub fn allocator_trim_stats() -> AllocatorTrimStats {
    AllocatorTrimStats {
        trim_runs: TRIM_RUNS.load(Ordering::Relaxed),
        lists_dropped: LISTS_DROPPED.load(Ordering::Relaxed),
        scratch_bytes_freed: SCRATCH_BYTES_FREED.load(Ordering::Relaxed),
    }
}
