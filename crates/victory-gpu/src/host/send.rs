//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

enum MemoryBacking {
    Owned {
        buffer: ID3D12Resource,
        data: usize,
        size: u64,
        is_gpu_upload: bool,
    },
    Ring(crate::wc_ring::RingReservation),
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory(MemoryBacking);

impl Memory {
    fn resource(&self) -> &ID3D12Resource {
        match &self.0 {
            MemoryBacking::Owned { buffer, .. } => buffer,
            MemoryBacking::Ring(res) => &res.resource,
        }
    }

    fn base_offset(&self) -> u64 {
        match &self.0 {
            MemoryBacking::Owned { .. } => 0,
            MemoryBacking::Ring(res) => res.offset,
        }
    }

    fn gpu_va(&self) -> u64 {
        match &self.0 {
            // SAFETY: `buffer` is a valid D3D12 buffer resource.
            MemoryBacking::Owned { buffer, .. } => unsafe { buffer.GetGPUVirtualAddress() },
            MemoryBacking::Ring(res) => res.gpu_va,
        }
    }
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());
static CPU_STAGING: Mutex<crate::wc_ring::CpuCoalescedStaging> =
    Mutex::new(crate::wc_ring::CpuCoalescedStaging::new());
static RING: OnceLock<Option<Mutex<crate::wc_ring::GpuUploadRing>>> = OnceLock::new();
static RING_CAPACITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn rebar_ring_enabled(host: &Host) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::wc_ring::parse_rebar_ring_enabled(
            std::env::var("VICTORY_REBAR_RING").ok().as_deref(),
            host.mapped_card_memory(),
        )
    })
}

fn init_ring(host: &Host) -> Option<Mutex<crate::wc_ring::GpuUploadRing>> {
    let mb = crate::wc_ring::parse_rebar_ring_mb(
        std::env::var("VICTORY_REBAR_RING_MB").ok().as_deref(),
    );
    let capacity = mb << 20;
    let (resource, data, is_gpu_upload, pageable_id) = host.host_upload_ring_buffer(capacity, true)?;
    name(&resource, || "victory: ReBAR WC upload ring".into());
    // SAFETY: `data` is mapped for `capacity` bytes for the lifetime of `resource`.
    let ring = unsafe {
        crate::wc_ring::GpuUploadRing::from_resource(
            resource,
            data,
            capacity,
            is_gpu_upload,
            pageable_id,
        )
    };
    RING_CAPACITY.store(ring.capacity(), Ordering::Relaxed);
    Some(Mutex::new(ring))
}

fn release_ring_lease(token: u64) {
    if let Some(Some(ring)) = RING.get() {
        let mut guard = ring.lock().unwrap_or_else(|e| e.into_inner());
        guard.release_lease(token);
    }
}

pub(crate) fn reclaim_ring(finished_submission: u64) {
    if let Some(Some(ring)) = RING.get() {
        let mut guard = ring.lock().unwrap_or_else(|e| e.into_inner());
        guard.reclaim(finished_submission);
    }
}

pub(crate) fn trim_spare(pressured: bool) -> (usize, u64) {
    let removed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if pressured {
            std::mem::take(&mut *spare)
        } else {
            spare.sort_by_key(|m| std::cmp::Reverse(match &m.0 {
                MemoryBacking::Owned { size, .. } => *size,
                MemoryBacking::Ring(res) => res.size,
            }));
            let limit = kept();
            let mut sum = spare
                .iter()
                .map(|m| match &m.0 {
                    MemoryBacking::Owned { size, .. } => *size,
                    MemoryBacking::Ring(res) => res.size,
                })
                .sum::<u64>();
            let mut dropped = Vec::new();
            while sum > limit && !spare.is_empty() {
                let m = spare.remove(0);
                let sz = match &m.0 {
                    MemoryBacking::Owned { size, .. } => *size,
                    MemoryBacking::Ring(res) => res.size,
                };
                sum = sum.saturating_sub(sz);
                dropped.push(m);
            }
            dropped
        }
    };
    let count = removed.len();
    let mut freed_bytes = 0u64;
    for m in removed {
        if let MemoryBacking::Owned { size, is_gpu_upload, .. } = &m.0 {
            freed_bytes += *size;
            let kind = if *is_gpu_upload {
                crate::mapped_owners::OwnerKind::GpuUploadBuffer
            } else {
                crate::mapped_owners::OwnerKind::UploadBuffer
            };
            crate::mapped_owners::record_free(kind, *size);
        }
        drop(m);
    }
    let mut staging = CPU_STAGING.lock().unwrap_or_else(|e| e.into_inner());
    staging.shrink_if_oversized(if pressured { 8 << 20 } else { 32 << 20 });
    (count, freed_bytes)
}

pub(crate) fn parse_send_own_mb(env_val: Option<&str>, on_card: bool) -> u64 {
    env_val
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(256, |mb| if on_card { mb.clamp(64, 512) } else { mb.clamp(64, 768) })
}

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    static KEPT: OnceLock<u64> = OnceLock::new();
    *KEPT.get_or_init(|| {
        parse_send_own_mb(std::env::var("VICTORY_SEND_OWN_MB").ok().as_deref(), on_card()) << 20
    })
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter_map(|(i, m)| match &m.0 {
                MemoryBacking::Owned { size: s, .. } if *s >= size => Some((i, *s)),
                _ => None,
            })
            .min_by_key(|&(_, s)| s)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data, is_gpu_upload) = match mapped {
        Some((buf, ptr)) => (buf, ptr, true),
        None => {
            let (buf, ptr) = host.upload_buffer(size)?;
            (buf, ptr, false)
        }
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory(MemoryBacking::Owned {
        buffer,
        data: data as usize,
        size,
        is_gpu_upload,
    }))
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    if let MemoryBacking::Ring(ref res) = memory.0 {
        let token = res.lease_token;
        drop(memory);
        if token != 0 {
            release_ring_lease(token);
        } else {
            reclaim_ring(crate::host::submissions().1);
        }
        return;
    }
    let removed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        spare.sort_by_key(|m| {
            std::cmp::Reverse(match &m.0 {
                MemoryBacking::Owned { size, .. } => *size,
                MemoryBacking::Ring(res) => res.size,
            })
        });
        let limit = kept();
        let mut sum = spare
            .iter()
            .map(|m| match &m.0 {
                MemoryBacking::Owned { size, .. } => *size,
                MemoryBacking::Ring(res) => res.size,
            })
            .sum::<u64>();
        let mut dropped = Vec::new();
        while sum > limit && !spare.is_empty() {
            let m = spare.remove(0);
            let sz = match &m.0 {
                MemoryBacking::Owned { size, .. } => *size,
                MemoryBacking::Ring(res) => res.size,
            };
            sum = sum.saturating_sub(sz);
            dropped.push(m);
        }
        dropped
    };
    for m in removed {
        if let MemoryBacking::Owned { size, is_gpu_upload, .. } = &m.0 {
            let kind = if *is_gpu_upload {
                crate::mapped_owners::OwnerKind::GpuUploadBuffer
            } else {
                crate::mapped_owners::OwnerKind::UploadBuffer
            };
            crate::mapped_owners::record_free(kind, *size);
        }
        drop(m);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Gathers all long runs and short `[offset, word]` pairs into `dst_ptr` in parallel.
fn gather_to_ptr(
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    copies: &[Copy],
    dst_ptr: usize,
) {
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for ((shadow, ranges), copy) in dirty.iter().zip(copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, dst_ptr + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = dst_ptr + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    crate::shadow::copy_all(moves);
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut total_words = 0usize;
    let mut copies = Vec::with_capacity(dirty.len());
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        let mut words = 0usize;
        for &(a, b) in ranges {
            if short(&(a, b)) {
                words += (b - a) / 4;
            } else {
                runs.push((a, at, b - a));
                at += ((b - a) as u64).next_multiple_of(16);
            }
        }
        total_words += words;
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    if total_words > 0 {
        pass(host)?;
    }

    if rebar_ring_enabled(host)
        && let Some(ring_mutex) = RING.get_or_init(|| init_ring(host))
        && at <= RING_CAPACITY.load(Ordering::Relaxed) / 2
    {
        let mut staging = CPU_STAGING.lock().unwrap_or_else(|e| e.into_inner());
        staging.clear();
        let (_, buf) = staging.reserve_aligned(at as usize, 16);
        gather_to_ptr(dirty, &copies, buf.as_mut_ptr() as usize);

        let reservation = {
            let mut ring = ring_mutex.lock().unwrap_or_else(|e| e.into_inner());
            ring.stage_copy_leased(staging.as_bytes(), 256)
        };
        if let Some(reservation) = reservation {
            STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            return Some(Own {
                memory: Memory(MemoryBacking::Ring(reservation)),
                copies,
            });
        }

        // Ring full: fall back to owned upload buffer and copy pre-gathered staging in one memcpy.
        let memory = memory(host, at)?;
        let mem_data = match &memory.0 {
            MemoryBacking::Owned { data, .. } => *data,
            MemoryBacking::Ring(_) => unreachable!(),
        };
        let bytes = staging.as_bytes();
        // SAFETY: `mem_data` is mapped for at least `at == bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mem_data as *mut u8, bytes.len());
        }
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Some(Own { memory, copies });
    }

    let memory = memory(host, at)?;
    let mem_data = match &memory.0 {
        MemoryBacking::Owned { data, .. } => *data,
        MemoryBacking::Ring(_) => unreachable!(),
    };
    gather_to_ptr(dirty, &copies, mem_data);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe {
                    list.CopyBufferRegion(
                        &shadow.buffer,
                        a as u64,
                        self.memory.resource(),
                        self.memory.base_offset() + from,
                        n as u64,
                    )
                };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.gpu_va());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}
