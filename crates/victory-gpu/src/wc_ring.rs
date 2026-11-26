//! Write-Combined (WC) ReBAR `GPU_UPLOAD` ring buffer and compile-time
//! write-only slice wrapper.

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::ptr::NonNull;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub const MIN_RING_MB: u64 = 64;
pub const DEFAULT_RING_MB: u64 = 96;
pub const MAX_RING_MB: u64 = 128;

pub fn parse_rebar_ring_mb(env_val: Option<&str>) -> u64 {
    env_val
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_RING_MB, |mb| mb.clamp(MIN_RING_MB, MAX_RING_MB))
}

pub fn parse_rebar_ring_enabled(env_val: Option<&str>, rebar_supported: bool) -> bool {
    match env_val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => false,
        Some("1" | "true" | "on" | "yes") => true,
        _ => rebar_supported,
    }
}

/// Compile-time write-only view over Write-Combined mapped GPU memory.
///
/// Intentionally does NOT implement `Deref`, `DerefMut`, `Index`, `IndexMut`,
/// `AsRef<[u8]>`, `AsMut<[u8]>`, or expose any method that reads from WC memory.
pub struct WcSliceMut<'a> {
    ptr: NonNull<u8>,
    len: usize,
    _marker: PhantomData<&'a mut [u8]>,
}

impl<'a> WcSliceMut<'a> {
    /// # Safety
    /// `ptr` must be valid for sequential writes of `len` bytes for `'a`
    /// (or non-null/dangling when `len == 0`).
    pub unsafe fn from_raw_parts_mut(ptr: *mut u8, len: usize) -> Self {
        let nn = if len == 0 && ptr.is_null() {
            NonNull::dangling()
        } else {
            // SAFETY: caller guarantees `ptr` is non-null when `len > 0`.
            unsafe { NonNull::new_unchecked(ptr) }
        };
        Self {
            ptr: nn,
            len,
            _marker: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Sequential `ptr::copy_nonoverlapping` from cached System RAM into WC memory.
    /// Panics if `offset.checked_add(src.len()).is_none_or(|end| end > self.len)`.
    pub fn write_from_slice(&mut self, offset: usize, src: &[u8]) {
        assert!(
            offset.checked_add(src.len()).is_some_and(|end| end <= self.len),
            "WcSliceMut::write_from_slice out of bounds: offset={offset}, src_len={}, len={}",
            src.len(),
            self.len
        );
        if !src.is_empty() {
            // SAFETY: bounds checked above; `src` is in cached System RAM and
            // does not overlap WC mapped GPU memory.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(offset), src.len());
            }
        }
    }

    /// Sequential `ptr::copy_nonoverlapping` of exact length. Panics if `src.len() != self.len`.
    pub fn write_all(&mut self, src: &[u8]) {
        assert_eq!(
            src.len(),
            self.len,
            "WcSliceMut::write_all length mismatch: src_len={}, len={}",
            src.len(),
            self.len
        );
        self.write_from_slice(0, src);
    }

    /// Splits into two disjoint write-only sub-slices. Panics if `mid > self.len`.
    pub fn split_at_mut(self, mid: usize) -> (WcSliceMut<'a>, WcSliceMut<'a>) {
        assert!(
            mid <= self.len,
            "WcSliceMut::split_at_mut out of bounds: mid={mid}, len={}",
            self.len
        );
        let left = WcSliceMut {
            ptr: self.ptr,
            len: mid,
            _marker: PhantomData,
        };
        // SAFETY: `mid <= self.len`, so `self.ptr.as_ptr().add(mid)` is within
        // the same allocated region and disjoint from `left`.
        let right_ptr = unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(mid)) };
        let right = WcSliceMut {
            ptr: right_ptr,
            len: self.len - mid,
            _marker: PhantomData,
        };
        (left, right)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingSlice {
    pub offset: u64,
    pub size: u64,
    pub submission: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingLease {
    pub offset: u64,
    pub size: u64,
    pub token: u64,
}

struct TrackedSpan {
    slice: RingSlice,
    lease_token: Option<u64>,
    released: bool,
}

#[inline]
fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

/// Fence-tracked contiguous ring-buffer offset allocator (pure Rust, zero COM dependencies).
pub struct RingAllocator {
    capacity: u64,
    head: u64,
    tail: u64,
    wraps_count: u64,
    in_flight: VecDeque<TrackedSpan>,
    next_token: u64,
}

impl RingAllocator {
    /// Rounds `capacity` down to a 256-byte multiple (min 256).
    pub fn new(capacity: u64) -> Self {
        let cap = (capacity & !255).max(256);
        Self {
            capacity: cap,
            head: 0,
            tail: 0,
            wraps_count: 0,
            in_flight: VecDeque::new(),
            next_token: 1,
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn used_bytes(&self) -> u64 {
        if self.in_flight.is_empty() {
            0
        } else if self.head > self.tail {
            self.head - self.tail
        } else {
            (self.capacity - self.tail) + self.head
        }
    }

    pub fn free_bytes(&self) -> u64 {
        self.capacity - self.used_bytes()
    }

    pub fn wraps_count(&self) -> u64 {
        self.wraps_count
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Reclaims oldest in-flight spans whose `submission <= finished_submission` (for unleased spans)
    /// or that have already been released. Never pops an unreleased leased span.
    /// Also advances tail past any padding/wrap gaps. Returns number of reclaimed spans.
    pub fn reclaim(&mut self, finished_submission: u64) -> usize {
        let mut reclaimed = 0usize;
        while self.in_flight.front().is_some_and(|e| {
            e.released || (e.lease_token.is_none() && e.slice.submission <= finished_submission)
        }) {
            self.in_flight.pop_front();
            reclaimed += 1;
        }
        if let Some(front) = self.in_flight.front() {
            self.tail = front.slice.offset;
        } else {
            self.head = 0;
            self.tail = 0;
        }
        reclaimed
    }

    fn allocate_raw(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 || size > self.capacity / 2 {
            return None;
        }
        let align = align.max(16).next_power_of_two();

        if self.in_flight.is_empty() {
            let aligned = align_up_u64(self.head, align)?;
            let end = aligned.checked_add(size)?;
            if end <= self.capacity {
                self.tail = aligned;
                self.head = end;
                return Some(aligned);
            }
            self.wraps_count += 1;
            self.tail = 0;
            self.head = size;
            return Some(0);
        }

        if self.head > self.tail {
            if let Some(aligned) = align_up_u64(self.head, align)
                && let Some(end) = aligned.checked_add(size)
                && end <= self.capacity
            {
                self.head = end;
                return Some(aligned);
            }
            // Wrap around to 0: must not overlap `tail`.
            if size <= self.tail {
                self.wraps_count += 1;
                self.head = size;
                return Some(0);
            }
            None
        } else {
            // Wrapped: `head <= tail`, free region is `[head, tail)`.
            let aligned = align_up_u64(self.head, align)?;
            let end = aligned.checked_add(size)?;
            if end <= self.tail {
                self.head = end;
                return Some(aligned);
            }
            None
        }
    }

    /// Allocates a contiguous `align`-aligned slice of `size` bytes tagged with `submission`.
    pub fn allocate(&mut self, size: u64, align: u64, submission: u64) -> Option<RingSlice> {
        let offset = self.allocate_raw(size, align)?;
        let slice = RingSlice {
            offset,
            size,
            submission,
        };
        self.in_flight.push_back(TrackedSpan {
            slice,
            lease_token: None,
            released: false,
        });
        Some(slice)
    }

    /// Allocates a contiguous `align`-aligned slice of `size` bytes protected by an explicit lease
    /// until `release_lease(token)` is called.
    pub fn allocate_leased(&mut self, size: u64, align: u64) -> Option<RingLease> {
        let offset = self.allocate_raw(size, align)?;
        let token = self.next_token;
        self.next_token += 1;
        let slice = RingSlice {
            offset,
            size,
            submission: u64::MAX,
        };
        self.in_flight.push_back(TrackedSpan {
            slice,
            lease_token: Some(token),
            released: false,
        });
        Some(RingLease {
            offset,
            size,
            token,
        })
    }

    /// Releases a previously allocated lease by `token` and drains any released spans from the front.
    pub fn release_lease(&mut self, token: u64) -> bool {
        if token == 0 {
            return false;
        }
        let Some(entry) = self
            .in_flight
            .iter_mut()
            .find(|e| e.lease_token == Some(token) && !e.released)
        else {
            return false;
        };
        entry.released = true;
        while self.in_flight.front().is_some_and(|e| e.released) {
            self.in_flight.pop_front();
        }
        if let Some(front) = self.in_flight.front() {
            self.tail = front.slice.offset;
        } else {
            self.head = 0;
            self.tail = 0;
        }
        true
    }
}

/// Sorts `(start, end)` byte ranges (ignores empty where `start >= end`) and merges overlapping
/// or adjacent ranges whose gap `next.0 - prev.1 <= max_gap_bytes`.
pub fn coalesce_ranges(ranges: &[(usize, usize)], max_gap_bytes: usize) -> Vec<(usize, usize)> {
    let mut sorted: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    if sorted.is_empty() {
        return sorted;
    }
    sorted.sort_unstable_by_key(|&(a, b)| (a, b));
    let mut out = Vec::with_capacity(sorted.len());
    let mut cur = sorted[0];
    for &(a, b) in &sorted[1..] {
        if a <= cur.1.saturating_add(max_gap_bytes) {
            cur.1 = cur.1.max(b);
        } else {
            out.push(cur);
            cur = (a, b);
        }
    }
    out.push(cur);
    out
}

/// Packs 4-byte aligned ranges `(a, b)` (`a % 4 == 0 && b % 4 == 0 && b > a && b <= src.len()`)
/// from cached `src` into `[offset_u32, value_u32]` little-endian pairs appended to `out`.
/// Returns number of pairs written.
pub fn pack_word_pairs(src: &[u8], ranges: &[(usize, usize)], out: &mut Vec<u8>) -> u32 {
    let mut count = 0u32;
    for &(a, b) in ranges {
        if a % 4 != 0 || b % 4 != 0 || b <= a || b > src.len() {
            continue;
        }
        for offset in (a..b).step_by(4) {
            let word = u32::from_le_bytes([src[offset], src[offset + 1], src[offset + 2], src[offset + 3]]);
            out.extend_from_slice(&(offset as u32).to_le_bytes());
            out.extend_from_slice(&word.to_le_bytes());
            count += 1;
        }
    }
    count
}

/// Reusable cached System RAM staging buffer for sequential assembly before single WC `memcpy`.
pub struct CpuCoalescedStaging {
    buf: Vec<u8>,
}

impl Default for CpuCoalescedStaging {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuCoalescedStaging {
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    fn pad_to(&mut self, align: usize) -> usize {
        let align = align.max(1).next_power_of_two();
        let rem = self.buf.len() & (align - 1);
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
        self.buf.len()
    }

    /// Pads internal buffer with zeros to `align` (power of two >= 1), appends `src`, returns start offset.
    pub fn push_aligned_bytes(&mut self, src: &[u8], align: usize) -> usize {
        let start = self.pad_to(align);
        self.buf.extend_from_slice(src);
        start
    }

    /// Pads to `align`, grows by `len`, returns `(start_offset, &mut [u8])` slice in cached System RAM.
    pub fn reserve_aligned(&mut self, len: usize, align: usize) -> (usize, &mut [u8]) {
        let start = self.pad_to(align);
        self.buf.resize(start + len, 0);
        (start, &mut self.buf[start..start + len])
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Shrinks capacity if `buf.capacity() > max_keep_bytes` (prevents permanent RAM bloat).
    pub fn shrink_if_oversized(&mut self, max_keep_bytes: usize) {
        if self.buf.capacity() > max_keep_bytes {
            self.buf.shrink_to(max_keep_bytes);
        }
    }
}

#[derive(Clone)]
pub struct RingReservation {
    pub resource: ID3D12Resource,
    pub offset: u64,
    pub size: u64,
    pub gpu_va: u64,
    pub is_gpu_upload: bool,
    pub lease_token: u64,
}

pub struct GpuUploadRing {
    resource: ID3D12Resource,
    mapped_ptr: *mut u8,
    allocator: RingAllocator,
    is_gpu_upload: bool,
    pageable_id: u64,
    gpu_va_base: u64,
}

// SAFETY: D3D12 resource is free-threaded and `GpuUploadRing` is owned behind a Mutex.
unsafe impl Send for GpuUploadRing {}

impl GpuUploadRing {
    /// # Safety
    /// `mapped_ptr` must be valid for sequential writes of `capacity` bytes while `resource` lives.
    pub unsafe fn from_resource(
        resource: ID3D12Resource,
        mapped_ptr: *mut u8,
        capacity: u64,
        is_gpu_upload: bool,
        pageable_id: u64,
    ) -> Self {
        // SAFETY: `resource` is a valid D3D12 buffer resource.
        let gpu_va_base = unsafe { resource.GetGPUVirtualAddress() };
        Self {
            resource,
            mapped_ptr,
            allocator: RingAllocator::new(capacity),
            is_gpu_upload,
            pageable_id,
            gpu_va_base,
        }
    }

    pub fn is_gpu_upload(&self) -> bool {
        self.is_gpu_upload
    }

    pub fn capacity(&self) -> u64 {
        self.allocator.capacity()
    }

    pub fn used_bytes(&self) -> u64 {
        self.allocator.used_bytes()
    }

    pub fn wraps_count(&self) -> u64 {
        self.allocator.wraps_count()
    }

    pub fn reclaim(&mut self, finished_submission: u64) -> usize {
        self.allocator.reclaim(finished_submission)
    }

    /// Reclaims spans up to `finished_submission`, allocates a slice aligned to `align.max(256)`
    /// (D3D12 SRV / ByteAddressBuffer GPU VA alignment safety!), and copies `cpu_payload` via a SINGLE
    /// sequential `WcSliceMut::write_from_slice` call into WC memory.
    /// Returns `RingReservation` with `gpu_va = resource.GetGPUVirtualAddress() + slice.offset`.
    pub fn stage_copy(
        &mut self,
        submission: u64,
        finished_submission: u64,
        cpu_payload: &[u8],
        align: u64,
    ) -> Option<RingReservation> {
        self.allocator.reclaim(finished_submission);
        let size = cpu_payload.len() as u64;
        let slice = self.allocator.allocate(size, align.max(256), submission)?;
        // SAFETY: `self.mapped_ptr` is valid for `self.allocator.capacity()` bytes,
        // and `slice.offset + slice.size <= self.allocator.capacity()`.
        let mut wc = unsafe {
            WcSliceMut::from_raw_parts_mut(
                self.mapped_ptr.add(slice.offset as usize),
                slice.size as usize,
            )
        };
        wc.write_from_slice(0, cpu_payload);
        Some(RingReservation {
            resource: self.resource.clone(),
            offset: slice.offset,
            size: slice.size,
            gpu_va: self.gpu_va_base + slice.offset,
            is_gpu_upload: self.is_gpu_upload,
            lease_token: 0,
        })
    }

    /// Allocates a leased slice aligned to `align.max(256)` and copies `cpu_payload` via a SINGLE
    /// sequential `WcSliceMut::write_from_slice` call into WC memory.
    pub fn stage_copy_leased(
        &mut self,
        cpu_payload: &[u8],
        align: u64,
    ) -> Option<RingReservation> {
        if cpu_payload.is_empty() {
            return None;
        }
        let lease = self
            .allocator
            .allocate_leased(cpu_payload.len() as u64, align.max(256))?;
        // SAFETY: `self.mapped_ptr` is valid for `self.allocator.capacity()` bytes,
        // and `lease.offset + lease.size <= self.allocator.capacity()`.
        let mut wc = unsafe {
            WcSliceMut::from_raw_parts_mut(
                self.mapped_ptr.add(lease.offset as usize),
                lease.size as usize,
            )
        };
        wc.write_from_slice(0, cpu_payload);
        Some(RingReservation {
            resource: self.resource.clone(),
            offset: lease.offset,
            size: lease.size,
            gpu_va: self.gpu_va_base + lease.offset,
            is_gpu_upload: self.is_gpu_upload,
            lease_token: lease.token,
        })
    }

    pub fn release_lease(&mut self, token: u64) -> bool {
        self.allocator.release_lease(token)
    }
}

impl Drop for GpuUploadRing {
    fn drop(&mut self) {
        if self.pageable_id != 0 {
            crate::residency::unregister_pageable(self.pageable_id);
        }
    }
}
