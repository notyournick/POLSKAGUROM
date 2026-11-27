//! Host-memory admission for speculative texture work and reusable upload storage,
//! plus active VRAM residency management (`VICTORY_VRAM_EVICT`).
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows::core::Interface;
use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_RESIDENCY_FLAG_NONE, D3D12_RESIDENCY_PRIORITY,
    D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_NORMAL, ID3D12Device, ID3D12Device1,
    ID3D12Device3, ID3D12Fence, ID3D12Pageable,
};
use windows::Win32::Graphics::Dxgi::IDXGIAdapter3;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

pub(crate) fn free_physical_mib() -> Option<u64> {
    memory_status().map(|status| status.ullAvailPhys / MIB)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn staging_deferred() -> bool {
    STAGING_DEFERRED.get()
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 6 * GIB || commit < 7 * GIB
    } else {
        physical <= 4 * GIB || commit <= 5 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramAction {
    Idle,
    Evict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoMemSnapshot {
    pub local_budget: u64,
    pub local_usage: u64,
    pub shared_budget: u64,
    pub shared_usage: u64,
}

pub fn decode_video_mem_full(video_mem: [u64; 4]) -> VideoMemSnapshot {
    let [local_budget, local_usage, shared_budget, shared_usage] = video_mem;
    VideoMemSnapshot {
        local_budget,
        local_usage,
        shared_budget,
        shared_usage,
    }
}

pub fn parse_shared_vram_cap_mb(env_val: Option<&str>) -> u64 {
    env_val
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|mb| mb.clamp(128, 4096))
        .unwrap_or(512)
}

pub fn parse_async_resident(env_val: Option<&str>) -> bool {
    let Some(val) = env_val else {
        return true;
    };
    !matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

pub fn vram_pressure_action_v2(
    snap: VideoMemSnapshot,
    was_evicting: bool,
    shared_cap_bytes: u64,
) -> VramAction {
    if vram_pressure_action(snap.local_usage, snap.local_budget, was_evicting) == VramAction::Evict {
        return VramAction::Evict;
    }
    if shared_cap_bytes > 0 {
        if !was_evicting && snap.shared_usage >= shared_cap_bytes {
            return VramAction::Evict;
        }
        if was_evicting && snap.shared_usage >= (shared_cap_bytes / 2) {
            return VramAction::Evict;
        }
    }
    VramAction::Idle
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyClass {
    Pinned,
    Evictable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafeEvictCandidateV2 {
    pub id: u64,
    pub last_used_ms: u64,
    pub size_bytes: u64,
    pub evicted: bool,
    pub class: ResidencyClass,
    pub pin_count: u32,
    pub bake_protected: bool,
    pub last_submission: u64,
}

pub fn select_evict_candidates_v2(
    entries: &[SafeEvictCandidateV2],
    now_ms: u64,
    min_idle_ms: u64,
    finished_submission: u64,
    target_free_bytes: u64,
) -> Vec<u64> {
    if target_free_bytes == 0 {
        return Vec::new();
    }
    let mut eligible: Vec<SafeEvictCandidateV2> = entries
        .iter()
        .copied()
        .filter(|e| {
            !e.evicted
                && e.class == ResidencyClass::Evictable
                && e.pin_count == 0
                && !e.bake_protected
                && e.last_submission <= finished_submission
                && now_ms.saturating_sub(e.last_used_ms) >= min_idle_ms
        })
        .collect();
    eligible.sort_unstable_by_key(|e| (e.last_used_ms, e.id));

    let mut selected = Vec::new();
    let mut freed = 0u64;
    for entry in eligible {
        selected.push(entry.id);
        freed = freed.saturating_add(entry.size_bytes);
        if freed >= target_free_bytes {
            break;
        }
    }
    selected
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    pub evictions: u64,
    pub restores: u64,
    pub evicted_bytes: u64,
    pub pinned_count: u64,
    pub evictable_count: u64,
    pub bake_protected_count: u64,
    pub budget_notifications: u64,
    pub async_make_resident_calls: u64,
    pub shared_vram_spill_active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EvictCandidate {
    pub id: u64,
    pub last_used_ms: u64,
    pub size_bytes: u64,
    pub evicted: bool,
}

/// Decodes `(local_usage, local_budget)` from `host::video_memory()` layout
/// `[own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage]`.
pub(crate) fn decode_local_video_mem(video_mem: [u64; 4]) -> (u64, u64) {
    let [local_budget, local_usage, _, _] = video_mem;
    (local_usage, local_budget)
}

/// Evaluates VRAM pressure with entry threshold and exit hysteresis.
pub(crate) fn vram_pressure_action(current_usage: u64, budget: u64, was_evicting: bool) -> VramAction {
    if budget == 0 {
        return VramAction::Idle;
    }
    if was_evicting {
        if current_usage.saturating_mul(100) >= budget.saturating_mul(72)
            || (budget <= 17 * GIB && current_usage > 11_000 * MIB)
        {
            VramAction::Evict
        } else {
            VramAction::Idle
        }
    } else if current_usage.saturating_mul(100) >= budget.saturating_mul(78)
        || (budget <= 17 * GIB && current_usage > 11_800 * MIB)
    {
        VramAction::Evict
    } else {
        VramAction::Idle
    }
}

/// Selects oldest idle, non-evicted candidates until `target_free_bytes` is covered.
pub(crate) fn select_evict_candidates(
    entries: &[EvictCandidate],
    now_ms: u64,
    min_idle_ms: u64,
    target_free_bytes: u64,
) -> Vec<u64> {
    if target_free_bytes == 0 {
        return Vec::new();
    }
    let mut eligible: Vec<EvictCandidate> = entries
        .iter()
        .copied()
        .filter(|e| !e.evicted && now_ms.saturating_sub(e.last_used_ms) >= min_idle_ms)
        .collect();
    eligible.sort_unstable_by_key(|e| (e.last_used_ms, e.id));

    let mut selected = Vec::new();
    let mut freed = 0u64;
    for entry in eligible {
        selected.push(entry.id);
        freed = freed.saturating_add(entry.size_bytes);
        if freed >= target_free_bytes {
            break;
        }
    }
    selected
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SafeEvictCandidate {
    pub id: u64,
    pub last_used_ms: u64,
    pub size_bytes: u64,
    pub evicted: bool,
    pub pinned: bool,
    pub last_submission: u64,
}

/// Selects oldest idle, unpinned, GPU-finished, non-evicted candidates until `target_free_bytes` is covered.
pub(crate) fn select_evict_candidates_safe(
    entries: &[SafeEvictCandidate],
    now_ms: u64,
    min_idle_ms: u64,
    finished_submission: u64,
    target_free_bytes: u64,
) -> Vec<u64> {
    if target_free_bytes == 0 {
        return Vec::new();
    }
    let mut eligible: Vec<SafeEvictCandidate> = entries
        .iter()
        .copied()
        .filter(|e| {
            !e.evicted
                && !e.pinned
                && e.last_submission <= finished_submission
                && now_ms.saturating_sub(e.last_used_ms) >= min_idle_ms
        })
        .collect();
    eligible.sort_unstable_by_key(|e| (e.last_used_ms, e.id));

    let mut selected = Vec::new();
    let mut freed = 0u64;
    for entry in eligible {
        selected.push(entry.id);
        freed = freed.saturating_add(entry.size_bytes);
        if freed >= target_free_bytes {
            break;
        }
    }
    selected
}

struct PageableEntry {
    pageable: ID3D12Pageable,
    last_used_ms: u64,
    size_bytes: u64,
    evicted: bool,
    evicting: bool,
    pinned: bool,
    class: ResidencyClass,
    pin_count: u32,
    bake_protected: bool,
    last_submission: u64,
}

static PAGEABLES: OnceLock<Mutex<HashMap<u64, PageableEntry>>> = OnceLock::new();
static EVICT_RESIDENCY_GATE: OnceLock<Mutex<()>> = OnceLock::new();
static VRAM_EVICTING: AtomicBool = AtomicBool::new(false);
static SHARED_VRAM_SPILL: AtomicBool = AtomicBool::new(false);
static VRAM_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static VRAM_RESTORES: AtomicU64 = AtomicU64::new(0);
static VRAM_EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static BUDGET_NOTIFICATIONS: AtomicU64 = AtomicU64::new(0);
static ASYNC_MAKE_RESIDENT_CALLS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_BAKE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

struct BudgetWatch {
    event: HANDLE,
    _cookie: u32,
}

// SAFETY: Win32 event HANDLE is thread-safe for WaitForSingleObject(0).
unsafe impl Send for BudgetWatch {}
unsafe impl Sync for BudgetWatch {}

static BUDGET_WATCH: OnceLock<BudgetWatch> = OnceLock::new();

struct AsyncResidentFence {
    fence: ID3D12Fence,
    event: HANDLE,
    next_val: u64,
}

// SAFETY: Access is serialized by Mutex.
unsafe impl Send for AsyncResidentFence {}
unsafe impl Sync for AsyncResidentFence {}

static ASYNC_RESIDENT_FENCE: OnceLock<Mutex<Option<AsyncResidentFence>>> = OnceLock::new();

fn async_resident_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let val = std::env::var("VICTORY_ASYNC_RESIDENT").ok();
        parse_async_resident(val.as_deref())
    })
}

fn shared_vram_cap_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let val = std::env::var("VICTORY_SHARED_VRAM_CAP_MB").ok();
        parse_shared_vram_cap_mb(val.as_deref()) * MIB
    })
}

pub fn shared_vram_pressured() -> bool {
    SHARED_VRAM_SPILL.load(Ordering::Relaxed)
}

pub fn residency_stats() -> ResidencyStats {
    let map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    let mut pinned_count = 0u64;
    let mut evictable_count = 0u64;
    let mut bake_protected_count = 0u64;
    for entry in map.values() {
        if entry.class == ResidencyClass::Pinned || entry.pin_count > 0 || entry.pinned {
            pinned_count += 1;
        } else {
            evictable_count += 1;
        }
        if entry.bake_protected {
            bake_protected_count += 1;
        }
    }
    ResidencyStats {
        evictions: VRAM_EVICTIONS.load(Ordering::Relaxed),
        restores: VRAM_RESTORES.load(Ordering::Relaxed),
        evicted_bytes: VRAM_EVICTED_BYTES.load(Ordering::Relaxed),
        pinned_count,
        evictable_count,
        bake_protected_count,
        budget_notifications: BUDGET_NOTIFICATIONS.load(Ordering::Relaxed),
        async_make_resident_calls: ASYNC_MAKE_RESIDENT_CALLS.load(Ordering::Relaxed),
        shared_vram_spill_active: SHARED_VRAM_SPILL.load(Ordering::Relaxed),
    }
}

pub(crate) fn init_budget_watch(adapter: &IDXGIAdapter3) {
    let _ = BUDGET_WATCH.get_or_init(|| {
        let event = unsafe { CreateEventW(None, false, false, None) }.unwrap_or(HANDLE::default());
        let cookie = if !event.is_invalid() {
            unsafe { adapter.RegisterVideoMemoryBudgetChangeNotificationEvent(event) }.unwrap_or(0)
        } else {
            0
        };
        BudgetWatch {
            event,
            _cookie: cookie,
        }
    });
}

pub(crate) fn poll_budget_changed() -> bool {
    let Some(watch) = BUDGET_WATCH.get() else {
        return false;
    };
    if watch.event.is_invalid() {
        return false;
    }
    let signaled = unsafe { WaitForSingleObject(watch.event, 0) } == WAIT_OBJECT_0;
    if signaled {
        BUDGET_NOTIFICATIONS.fetch_add(1, Ordering::Relaxed);
    }
    signaled
}

pub(crate) fn note_async_make_resident() {
    ASYNC_MAKE_RESIDENT_CALLS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_bake_frame_active(frame: u64) {
    ACTIVE_BAKE_FRAME.store(frame, Ordering::Relaxed);
}

pub(crate) fn is_bake_frame_active(frame: u64) -> bool {
    ACTIVE_BAKE_FRAME.load(Ordering::Relaxed) == frame
}

fn pageables() -> &'static Mutex<HashMap<u64, PageableEntry>> {
    PAGEABLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn evict_residency_gate() -> &'static Mutex<()> {
    EVICT_RESIDENCY_GATE.get_or_init(|| Mutex::new(()))
}

fn vram_evict_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_EVICT").is_none_or(|v| v != "0"))
}

/// Registers a D3D12 pageable resource or heap for active VRAM residency tracking with classification.
pub fn register_pageable_classified(
    device: Option<&ID3D12Device>,
    id: u64,
    pageable: ID3D12Pageable,
    size_bytes: u64,
    class: ResidencyClass,
    bake_protected: bool,
) {
    if let Some(dev) = device
        && let Ok(dev1) = dev.cast::<ID3D12Device1>()
    {
        let priority: D3D12_RESIDENCY_PRIORITY = if class == ResidencyClass::Pinned || bake_protected {
            D3D12_RESIDENCY_PRIORITY_HIGH
        } else {
            D3D12_RESIDENCY_PRIORITY_NORMAL
        };
        let objects = [Some(pageable.clone())];
        let priorities = [priority];
        if let Err(err) = unsafe { dev1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) } {
            tracing::debug!(?err, id, "SetResidencyPriority failed; ignoring");
        }
    }

    let now_ms = crate::host::coarse_ms();
    let pin_count = if class == ResidencyClass::Pinned || bake_protected {
        1
    } else {
        0
    };
    let pinned = pin_count > 0 || bake_protected;
    let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    map.insert(
        id,
        PageableEntry {
            pageable,
            last_used_ms: now_ms,
            size_bytes,
            evicted: false,
            evicting: false,
            pinned,
            class,
            pin_count,
            bake_protected,
            last_submission: 0,
        },
    );
}

/// Registers a D3D12 pageable resource or heap for active VRAM residency tracking.
pub fn register_pageable(id: u64, pageable: ID3D12Pageable, size_bytes: u64) {
    register_pageable_classified(None, id, pageable, size_bytes, ResidencyClass::Pinned, false);
}

pub fn pin_bake_pageable(id: u64) {
    let now_ms = crate::host::coarse_ms();
    let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(&id) {
        entry.bake_protected = true;
        entry.class = ResidencyClass::Pinned;
        entry.pin_count = entry.pin_count.saturating_add(1);
        entry.pinned = true;
        entry.last_used_ms = now_ms;
    }
}

pub fn unpin_bake_pageable(id: u64) {
    let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(&id) {
        entry.pin_count = entry.pin_count.saturating_sub(1);
        if entry.pin_count == 0 {
            entry.bake_protected = false;
            entry.pinned = false;
        }
    }
}

pub fn is_bake_pinned(id: u64) -> bool {
    let map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    map.get(&id).is_some_and(|e| e.bake_protected)
}

/// Updates whether a tracked pageable may be evicted and records its last GPU submission.
pub fn set_pageable_evictable(id: u64, evictable: bool, last_submission: u64) {
    let now_ms = crate::host::coarse_ms();
    let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(&id) {
        if evictable {
            if !entry.bake_protected {
                entry.class = ResidencyClass::Evictable;
                entry.pin_count = 0;
                entry.pinned = false;
            }
        } else {
            entry.class = ResidencyClass::Pinned;
            if entry.pin_count == 0 {
                entry.pin_count = 1;
            }
            entry.pinned = true;
        }
        entry.last_submission = last_submission;
        entry.last_used_ms = now_ms;
    }
}

/// Pins a tracked pageable so it cannot be evicted, returning whether it is currently evicted
/// or has an in-flight eviction that requires `touch_and_ensure_resident`.
pub fn pin_pageable(id: u64) -> bool {
    let now_ms = crate::host::coarse_ms();
    let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(&id) {
        entry.pinned = true;
        entry.class = ResidencyClass::Pinned;
        if entry.pin_count == 0 {
            entry.pin_count = 1;
        }
        entry.last_used_ms = now_ms;
        entry.evicted || entry.evicting
    } else {
        false
    }
}

/// Removes a D3D12 pageable resource or heap from VRAM residency tracking.
pub fn unregister_pageable(id: u64) {
    let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(removed) = map.remove(&id)
        && removed.evicted
    {
        let _ = VRAM_EVICTED_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_sub(removed.size_bytes))
        });
    }
}

fn enqueue_make_resident_async(device: &ID3D12Device, pageable: &ID3D12Pageable) -> Option<windows::core::Result<()>> {
    if !async_resident_enabled() {
        return None;
    }
    let dev3 = device.cast::<ID3D12Device3>().ok()?;
    let lock = ASYNC_RESIDENT_FENCE.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let fence: ID3D12Fence = match unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(f) => f,
            Err(_) => return None,
        };
        let event = unsafe { CreateEventW(None, false, false, None) }.ok()?;
        *guard = Some(AsyncResidentFence {
            fence,
            event,
            next_val: 0,
        });
    }
    let state = guard.as_mut()?;
    state.next_val = state.next_val.saturating_add(1);
    let target_val = state.next_val;
    let objects = [Some(pageable.clone())];
    let res = unsafe {
        dev3.EnqueueMakeResident(
            D3D12_RESIDENCY_FLAG_NONE,
            &objects,
            &state.fence,
            target_val,
        )
    };
    if res.is_err() {
        return None;
    }
    note_async_make_resident();
    if unsafe { state.fence.GetCompletedValue() } < target_val {
        if unsafe { state.fence.SetEventOnCompletion(target_val, state.event) }.is_ok() {
            unsafe { WaitForSingleObject(state.event, INFINITE) };
        }
    }
    Some(Ok(()))
}

/// Marks a tracked pageable as recently used and restores residency if it was evicted.
pub fn touch_and_ensure_resident(device: &ID3D12Device, id: u64) -> windows::core::Result<()> {
    let now_ms = crate::host::coarse_ms();
    let _gate = evict_residency_gate().lock().unwrap_or_else(|e| e.into_inner());
    let restore = {
        let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = map.get_mut(&id) else {
            return Ok(());
        };
        entry.pinned = true;
        entry.class = ResidencyClass::Pinned;
        if entry.pin_count == 0 {
            entry.pin_count = 1;
        }
        entry.last_used_ms = now_ms;
        entry.evicted.then(|| entry.pageable.clone())
    };

    if let Some(pageable) = restore {
        if let Some(Ok(())) = enqueue_make_resident_async(device, &pageable) {
            crate::host::mapped(device)?;
        } else {
            // SAFETY: `pageable` is a live COM object cloned under the registry lock; calling
            // `MakeResident` outside the lock avoids holding the mutex across a D3D12 driver call.
            unsafe { device.MakeResident(&[Some(pageable)]) }?;
            crate::host::mapped(device)?;
        }
        let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get_mut(&id)
            && entry.evicted
        {
            entry.evicted = false;
            VRAM_RESTORES.fetch_add(1, Ordering::Relaxed);
            let _ = VRAM_EVICTED_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(entry.size_bytes))
            });
        }
    }
    Ok(())
}

/// Periodic VRAM residency sweep: evicts idle pageables when local or shared VRAM usage exceeds budget thresholds.
pub fn vram_tick(device: &ID3D12Device, video_mem: Option<[u64; 4]>, now_ms: u64) {
    if !vram_evict_enabled() {
        return;
    }
    let Some(video_mem) = video_mem else {
        return;
    };
    let snap = decode_video_mem_full(video_mem);
    let shared_cap = shared_vram_cap_bytes();
    let budget_changed = poll_budget_changed();

    let was_evicting = VRAM_EVICTING.load(Ordering::Relaxed);
    let action = vram_pressure_action_v2(snap, was_evicting, shared_cap);
    VRAM_EVICTING.store(action == VramAction::Evict, Ordering::Relaxed);

    if shared_cap > 0 {
        let was_spill = SHARED_VRAM_SPILL.load(Ordering::Relaxed);
        let next_spill = if was_spill {
            snap.shared_usage >= (shared_cap / 2)
        } else {
            snap.shared_usage >= shared_cap
        };
        SHARED_VRAM_SPILL.store(next_spill, Ordering::Relaxed);
    }

    if action != VramAction::Evict && !budget_changed {
        return;
    }

    let target_cap = if snap.local_budget <= 17 * GIB {
        (snap.local_budget / 100 * 72).min(11_000 * MIB)
    } else {
        snap.local_budget / 100 * 72
    };
    let local_overage = snap.local_usage.saturating_sub(target_cap);
    let shared_overage = if shared_cap > 0 {
        snap.shared_usage.saturating_sub(shared_cap / 2)
    } else {
        0
    };
    let target_free = local_overage.max(shared_overage).max(256 * MIB);
    let (_, finished) = crate::host::submissions();

    let snapshot: Vec<SafeEvictCandidateV2> = {
        let map = pageables().lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        map.iter()
            .map(|(&id, entry)| SafeEvictCandidateV2 {
                id,
                last_used_ms: entry.last_used_ms,
                size_bytes: entry.size_bytes,
                evicted: entry.evicted || entry.evicting,
                class: entry.class,
                pin_count: entry.pin_count,
                bake_protected: entry.bake_protected,
                last_submission: entry.last_submission,
            })
            .collect()
    };

    let selected_ids = select_evict_candidates_v2(&snapshot, now_ms, 2_000, finished, target_free);
    if selected_ids.is_empty() {
        return;
    }

    let (batch_ids, batch, batch_bytes): (Vec<u64>, Vec<Option<ID3D12Pageable>>, u64) = {
        let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
        let mut ids = Vec::with_capacity(selected_ids.len());
        let mut objects = Vec::with_capacity(selected_ids.len());
        let mut total = 0u64;
        for id in selected_ids {
            if let Some(entry) = map.get_mut(&id)
                && !entry.evicted
                && !entry.evicting
                && entry.class == ResidencyClass::Evictable
                && entry.pin_count == 0
                && !entry.bake_protected
                && !entry.pinned
                && entry.last_submission <= finished
            {
                entry.evicting = true;
                ids.push(id);
                objects.push(Some(entry.pageable.clone()));
                total = total.saturating_add(entry.size_bytes);
            }
        }
        (ids, objects, total)
    };

    if batch.is_empty() {
        return;
    }

    // Serialize `Evict` and `MakeResident` so `touch_and_ensure_resident` cannot observe
    // `evicted == false` or bypass `MakeResident` while `Evict` is in flight.
    let _gate = evict_residency_gate().lock().unwrap_or_else(|e| e.into_inner());

    // SAFETY: `batch` holds live `ID3D12Pageable` references cloned under the lock; `Evict` is
    // invoked outside `PAGEABLES` so concurrent `pin_pageable` calls do not deadlock.
    match unsafe { device.Evict(&batch) } {
        Ok(()) => {
            let mut newly_evicted_bytes = 0u64;
            let mut newly_evicted_count = 0u64;
            let mut restore_pinned: Vec<Option<ID3D12Pageable>> = Vec::new();
            {
                let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
                for id in batch_ids {
                    if let Some(entry) = map.get_mut(&id) {
                        entry.evicting = false;
                        if !entry.evicted {
                            if !entry.pinned && entry.pin_count == 0 && !entry.bake_protected {
                                entry.evicted = true;
                                newly_evicted_bytes = newly_evicted_bytes.saturating_add(entry.size_bytes);
                                newly_evicted_count += 1;
                            } else {
                                // Another thread called `pin_pageable` while `Evict` was in flight.
                                restore_pinned.push(Some(entry.pageable.clone()));
                            }
                        }
                    }
                }
            }
            if !restore_pinned.is_empty() {
                // SAFETY: `restore_pinned` holds live `ID3D12Pageable` references cloned under the lock.
                let _ = unsafe { device.MakeResident(&restore_pinned) };
                let _ = crate::host::mapped(device);
            }
            if newly_evicted_count > 0 {
                VRAM_EVICTIONS.fetch_add(newly_evicted_count, Ordering::Relaxed);
                VRAM_EVICTED_BYTES.fetch_add(newly_evicted_bytes, Ordering::Relaxed);
            }
            tracing::info!(
                evicted_mib = newly_evicted_bytes >> 20,
                batch_mib = batch_bytes >> 20,
                evicted_count = newly_evicted_count,
                local_usage_mib = snap.local_usage >> 20,
                local_budget_mib = snap.local_budget >> 20,
                shared_usage_mib = snap.shared_usage >> 20,
                "vram residency evicted idle pageables"
            );
        }
        Err(err) => {
            {
                let mut map = pageables().lock().unwrap_or_else(|e| e.into_inner());
                for id in batch_ids {
                    if let Some(entry) = map.get_mut(&id) {
                        entry.evicting = false;
                    }
                }
            }
            tracing::debug!(
                ?err,
                batch_mib = batch_bytes >> 20,
                local_usage_mib = snap.local_usage >> 20,
                local_budget_mib = snap.local_budget >> 20,
                "vram residency Evict failed; keeping entries resident"
            );
        }
    }
}

pub(crate) fn phase2_cpu_prep_gate_pass(
    cpu_prep_ms: f64,
    peak_game_vram_ded_mb: u64,
    crashes: u32,
) -> bool {
    cpu_prep_ms.is_finite()
        && cpu_prep_ms >= 0.0
        && cpu_prep_ms <= 15.0
        && peak_game_vram_ded_mb <= 12_650
        && crashes == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 5 * GIB));
        assert!(next_pressure(false, 4 * GIB, 16 * GIB));
        assert!(next_pressure(true, 5 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 6 * GIB));
        assert!(!next_pressure(true, 6 * GIB, 7 * GIB));
        assert!(!next_pressure(false, 5 * GIB, 6 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
