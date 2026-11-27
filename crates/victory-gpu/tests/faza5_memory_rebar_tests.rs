#![cfg(windows)]

use std::mem::size_of;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};

use victory_gpu::list::{
    parse_list_decay_frames, parse_list_pool_mb, should_decay_idle_list, ListDecayPolicy,
};
use victory_gpu::mapped_owners::{
    allocator_trim_stats, record_allocator_trim, AllocatorTrimStats, MappedOwnersTracker, OwnerKind,
};
use victory_gpu::parse_cpu_card_staging;
use victory_gpu::pool::{
    default_ripe_blocks, parse_staging_cap_mb, spares_for, staging_spare_limit,
};
use victory_gpu::residency::{
    decode_video_mem_full, is_bake_pinned, parse_async_resident, parse_shared_vram_cap_mb,
    pin_bake_pageable, register_pageable_classified, residency_stats, select_evict_candidates_v2,
    set_pageable_evictable, touch_and_ensure_resident, unpin_bake_pageable, unregister_pageable,
    vram_pressure_action_v2, vram_tick, ResidencyClass, ResidencyStats, SafeEvictCandidateV2,
    VideoMemSnapshot, VramAction,
};
use victory_gpu::wc_ring::{
    coalesce_ranges, pack_word_pairs, parse_rebar_ring_enabled, parse_rebar_ring_mb,
    CpuCoalescedStaging, GpuUploadRing, RingAllocator, RingLease, RingReservation, RingSlice,
    WcSliceMut, DEFAULT_RING_MB, MAX_RING_MB, MIN_RING_MB,
};

// ===========================================================================
// Helpery D3D12 (hardware + WARP fallback)
// ===========================================================================

struct D3d12TestCtx {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_value: u64,
}

impl D3d12TestCtx {
    fn create() -> Option<Self> {
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() {
                    if let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter1>() {
                        let _ = D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_12_0, &mut device);
                    }
                }
            }
            let device = device?;

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .ok()?;
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;

            Some(Self {
                device,
                queue,
                allocator,
                list,
                fence,
                fence_value: 0,
            })
        }
    }

    fn execute_and_wait(&mut self) {
        self.fence_value += 1;
        let target = self.fence_value;
        unsafe {
            self.list.Close().expect("CommandList::Close failed");
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast().expect("cast to ID3D12CommandList"))]);
            self.queue.Signal(&self.fence, target).expect("Signal failed");
            let start = Instant::now();
            while self.fence.GetCompletedValue() < target {
                if start.elapsed() > Duration::from_millis(5000) {
                    panic!("GPU wait timeout (> 5000ms)");
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(
                self.device.GetDeviceRemovedReason().is_ok(),
                "Device removed: {:?}",
                self.device.GetDeviceRemovedReason()
            );
            self.allocator.Reset().expect("CommandAllocator::Reset failed");
            self.list
                .Reset(&self.allocator, None)
                .expect("CommandList::Reset failed");
        }
    }
}

fn create_committed_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    initial_state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device
            .CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                None,
                &mut resource,
            )
            .expect("CreateCommittedResource failed");
    }
    resource.expect("CreateCommittedResource returned None")
}

// ===========================================================================
// Grupa 1: Cięcie RAM — list.rs, pool.rs, mapped_owners.rs (Pakiet 5-1)
// ===========================================================================

#[test]
fn test_list_decay_policy_parsing_and_clamping() {
    assert_eq!(parse_list_pool_mb(None, true), 128);
    assert_eq!(parse_list_pool_mb(None, false), 256);
    assert_eq!(parse_list_pool_mb(Some("1"), true), 32);
    assert_eq!(parse_list_pool_mb(Some("1"), false), 32);
    assert_eq!(parse_list_pool_mb(Some("9999"), true), 512);
    assert_eq!(parse_list_pool_mb(Some("9999"), false), 512);
    assert_eq!(parse_list_pool_mb(Some("bad"), true), 128);
    assert_eq!(parse_list_pool_mb(Some("bad"), false), 256);

    assert_eq!(parse_list_decay_frames(None), 180);
    assert_eq!(parse_list_decay_frames(Some("5")), 60);
    assert_eq!(parse_list_decay_frames(Some("5000")), 600);
    assert_eq!(parse_list_decay_frames(Some("bad")), 180);

    let _ = std::mem::size_of::<ListDecayPolicy>();
}

#[test]
fn test_should_decay_idle_list_normal_and_pressured() {
    let policy = ListDecayPolicy {
        max_idle_lists: 192,
        max_idle_bytes: 128 << 20,
        decay_frames: 180,
        high_water_scratch_bytes: 4 << 20,
    };

    // Normalnie (pressured = false, decay_frames = 180): wiek 179 -> false, wiek 180 -> true
    assert!(!should_decay_idle_list(100, 279, 0, policy, false));
    assert!(should_decay_idle_list(100, 280, 0, policy, false));

    // Pod presją (pressured = true): wiek 60 -> true
    assert!(should_decay_idle_list(100, 160, 0, policy, true));

    // Ciężki high-water mark (>= high_water_scratch_bytes) pod presją już po 1 klatce -> true
    assert!(should_decay_idle_list(
        100,
        101,
        policy.high_water_scratch_bytes,
        policy,
        true
    ));

    // Bezpieczeństwo underflow: current_frame < parked_frame -> false (bez paniki)
    assert!(!should_decay_idle_list(500, 100, 0, policy, false));
    assert!(!should_decay_idle_list(
        500,
        100,
        policy.high_water_scratch_bytes,
        policy,
        true
    ));
}

#[test]
fn test_pool_ripe_blocks_and_shared_vram_spares() {
    assert_eq!(default_ripe_blocks(None, true), 4);
    assert_eq!(default_ripe_blocks(None, false), 12);
    assert_eq!(default_ripe_blocks(Some("0"), true), 0);
    assert_eq!(default_ripe_blocks(Some("0"), false), 0);
    assert_eq!(default_ripe_blocks(Some("99"), true), 16);
    assert_eq!(default_ripe_blocks(Some("99"), false), 16);

    // Brak spillu -> SPARE_KEPT (8)
    assert_eq!(spares_for(Some([16 << 30, 8 << 30, 16 << 30, 0]), true), 8);

    // Shared VRAM >= 512 MiB obcina zapas do SPARE (2)
    assert_eq!(
        spares_for(Some([16 << 30, 8 << 30, 16 << 30, 600 << 20]), true),
        2
    );

    assert_eq!(staging_spare_limit(4, false, false), 4);
    assert_eq!(staging_spare_limit(4, true, false), 1);
    assert_eq!(staging_spare_limit(4, false, true), 0);
}

#[test]
fn test_allocator_trim_stats_and_owner_count_preserved() {
    assert_eq!(OwnerKind::COUNT, 8);
    let _tracker = MappedOwnersTracker::new();

    let before: AllocatorTrimStats = allocator_trim_stats();
    record_allocator_trim(3, 12 << 20);
    let after: AllocatorTrimStats = allocator_trim_stats();

    assert!(after.trim_runs >= before.trim_runs + 1);
    assert!(after.lists_dropped >= before.lists_dropped + 3);
    assert!(after.scratch_bytes_freed >= before.scratch_bytes_freed + (12 << 20));
}

// ===========================================================================
// Grupa 2: Shared VRAM Spill + Dual-Tier Pinned/Evictable LRU + Bake (5-2)
// ===========================================================================

#[test]
fn test_shared_vram_spill_triggers_evict_with_hysteresis() {
    let snap: VideoMemSnapshot =
        decode_video_mem_full([15 << 30, 9 << 30, 16 << 30, 600 << 20]);
    assert_eq!(snap.local_budget, 15 << 30);
    assert_eq!(snap.local_usage, 9 << 30);
    assert_eq!(snap.shared_budget, 16 << 30);
    assert_eq!(snap.shared_usage, 600 << 20);

    assert_eq!(parse_shared_vram_cap_mb(None), 512);
    assert_eq!(parse_shared_vram_cap_mb(Some("10")), 128);
    assert_eq!(parse_shared_vram_cap_mb(Some("99999")), 4096);

    assert!(parse_async_resident(None));
    assert!(!parse_async_resident(Some("0")));
    assert!(!parse_async_resident(Some("false")));
    assert!(parse_async_resident(Some("1")));

    let cap = 512 << 20;
    // Niskie local_usage (9 GiB / 15 GiB), ale shared_usage = 600 MiB > 512 MiB -> Evict
    assert_eq!(
        vram_pressure_action_v2(snap, false, cap),
        VramAction::Evict
    );

    // Histereza: was_evicting = true, shared_usage = 300 MiB -> nadal Evict
    let snap_300 = decode_video_mem_full([15 << 30, 9 << 30, 16 << 30, 300 << 20]);
    assert_eq!(
        vram_pressure_action_v2(snap_300, true, cap),
        VramAction::Evict
    );

    // Histereza: shared_usage = 200 MiB -> powrót do Idle
    let snap_200 = decode_video_mem_full([15 << 30, 9 << 30, 16 << 30, 200 << 20]);
    assert_eq!(
        vram_pressure_action_v2(snap_200, true, cap),
        VramAction::Idle
    );
}

#[test]
fn test_select_evict_candidates_v2_protects_pinned_bake_and_inflight() {
    let finished_sub = 100u64;
    let now = 1000u64;
    let min_idle = 60u64;

    let candidates = vec![
        // (a) Pinned
        SafeEvictCandidateV2 {
            id: 1,
            last_used_ms: 100,
            size_bytes: 1 << 20,
            evicted: false,
            class: ResidencyClass::Pinned,
            pin_count: 0,
            bake_protected: false,
            last_submission: 10,
        },
        // (b) Evictable z pin_count = 1
        SafeEvictCandidateV2 {
            id: 2,
            last_used_ms: 100,
            size_bytes: 1 << 20,
            evicted: false,
            class: ResidencyClass::Evictable,
            pin_count: 1,
            bake_protected: false,
            last_submission: 10,
        },
        // (c) Evictable z bake_protected = true
        SafeEvictCandidateV2 {
            id: 3,
            last_used_ms: 100,
            size_bytes: 1 << 20,
            evicted: false,
            class: ResidencyClass::Evictable,
            pin_count: 0,
            bake_protected: true,
            last_submission: 10,
        },
        // (d) Evictable z last_submission > finished_submission (GPU in-flight)
        SafeEvictCandidateV2 {
            id: 4,
            last_used_ms: 100,
            size_bytes: 1 << 20,
            evicted: false,
            class: ResidencyClass::Evictable,
            pin_count: 0,
            bake_protected: false,
            last_submission: 105,
        },
        // (e) Evictable zbyt świeży (now - last_used_ms < min_idle)
        SafeEvictCandidateV2 {
            id: 5,
            last_used_ms: 960,
            size_bytes: 1 << 20,
            evicted: false,
            class: ResidencyClass::Evictable,
            pin_count: 0,
            bake_protected: false,
            last_submission: 10,
        },
        // (f) Dwa stare, ukończone Evictable (id=20 młodszy, id=10 starszy)
        SafeEvictCandidateV2 {
            id: 20,
            last_used_ms: 300,
            size_bytes: 1 << 20,
            evicted: false,
            class: ResidencyClass::Evictable,
            pin_count: 0,
            bake_protected: false,
            last_submission: 50,
        },
        SafeEvictCandidateV2 {
            id: 10,
            last_used_ms: 200,
            size_bytes: 1 << 20,
            evicted: false,
            class: ResidencyClass::Evictable,
            pin_count: 0,
            bake_protected: false,
            last_submission: 40,
        },
    ];

    let selected = select_evict_candidates_v2(&candidates, now, min_idle, finished_sub, 16 << 20);
    assert_eq!(selected, vec![10, 20]);
}

#[test]
fn test_d3d12_1000_cycles_alloc_evict_restore_and_bake_protection() {
    let ctx = match D3d12TestCtx::create() {
        Some(c) => c,
        None => {
            eprintln!("SKIP: no D3D12 device (hardware or WARP)");
            return;
        }
    };

    const BASE_ID: u64 = 0x8000_0000_0000_0000;
    let pinned_id = BASE_ID + 1;
    let bake_id = BASE_ID + 2;

    let pinned_res = create_committed_buffer(
        &ctx.device,
        D3D12_HEAP_TYPE_DEFAULT,
        64 * 1024,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let bake_res = create_committed_buffer(
        &ctx.device,
        D3D12_HEAP_TYPE_DEFAULT,
        64 * 1024,
        D3D12_RESOURCE_STATE_COMMON,
    );

    let pinned_pag: ID3D12Pageable = pinned_res.cast().expect("cast pinned ID3D12Pageable");
    let bake_pag: ID3D12Pageable = bake_res.cast().expect("cast bake ID3D12Pageable");

    register_pageable_classified(
        Some(&ctx.device),
        pinned_id,
        pinned_pag,
        64 * 1024,
        ResidencyClass::Pinned,
        false,
    );
    register_pageable_classified(
        Some(&ctx.device),
        bake_id,
        bake_pag,
        64 * 1024,
        ResidencyClass::Evictable,
        false,
    );
    pin_bake_pageable(bake_id);
    assert!(is_bake_pinned(bake_id));

    // set_pageable_evictable(bake_id, true, 0) NIE może odpiąć zasobu bake
    set_pageable_evictable(bake_id, true, 0);
    assert!(is_bake_pinned(bake_id));

    let spill_mem = [15 << 30, 9 << 30, 16 << 30, 2 << 30]; // shared_usage = 2 GiB

    for i in 0u64..1000 {
        let evict_id = BASE_ID + 100 + i;
        let evict_res = create_committed_buffer(
            &ctx.device,
            D3D12_HEAP_TYPE_DEFAULT,
            64 * 1024,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let evict_pag: ID3D12Pageable = evict_res.cast().expect("cast evict ID3D12Pageable");
        register_pageable_classified(
            Some(&ctx.device),
            evict_id,
            evict_pag,
            64 * 1024,
            ResidencyClass::Evictable,
            false,
        );
        set_pageable_evictable(evict_id, true, 0);

        vram_tick(&ctx.device, Some(spill_mem), i + 1000);
        assert!(is_bake_pinned(bake_id));

        // Przywrócenie zasobu evictable przed wyrejestrowaniem
        touch_and_ensure_resident(&ctx.device, evict_id)
            .expect("touch_and_ensure_resident failed");
        unregister_pageable(evict_id);
    }

    let stats: ResidencyStats = residency_stats();
    let _ = stats;

    unpin_bake_pageable(bake_id);
    unregister_pageable(bake_id);
    unregister_pageable(pinned_id);
}

// ===========================================================================
// Grupa 3: Write-Only WcSliceMut + RingAllocator + GpuUploadRing (Pakiet 5-3)
// ===========================================================================

#[test]
fn test_wc_slice_mut_sequential_writes_and_split() {
    let mut backing = vec![0u8; 32];
    {
        let wc = unsafe { WcSliceMut::from_raw_parts_mut(backing.as_mut_ptr(), backing.len()) };
        assert_eq!(wc.len(), 32);
        assert!(!wc.is_empty());

        let (mut left, mut right) = wc.split_at_mut(16);
        assert_eq!(left.len(), 16);
        assert_eq!(right.len(), 16);

        left.write_all(&[0xAAu8; 16]);
        right.write_from_slice(4, &[0xBBu8; 8]);
    }

    assert_eq!(&backing[0..16], &[0xAAu8; 16]);
    assert_eq!(&backing[16..20], &[0u8; 4]);
    assert_eq!(&backing[20..28], &[0xBBu8; 8]);
    assert_eq!(&backing[28..32], &[0u8; 4]);
}

#[test]
#[should_panic]
fn test_wc_slice_mut_out_of_bounds_panics() {
    let mut backing = vec![0u8; 16];
    let mut wc = unsafe { WcSliceMut::from_raw_parts_mut(backing.as_mut_ptr(), backing.len()) };
    wc.write_from_slice(12, &[1u8; 8]);
}

#[test]
fn test_ring_allocator_1000_cycles_wrap_alignment_and_overflow() {
    const CAP: u64 = 64 << 20; // 64 MiB
    let mut ring = RingAllocator::new(CAP);

    // Odmowa dla size == 0 oraz size > capacity / 2
    assert!(ring.allocate(0, 16, 1).is_none());
    assert!(ring.allocate((CAP / 2) + 1, 16, 1).is_none());

    let aligns = [16u64, 64, 256];
    let sizes = [64u64, 4096, 65536, 1 << 20, 4 << 20];
    let mut live: Vec<RingSlice> = Vec::new();
    let mut seq = 1u64;

    for i in 0..1000usize {
        let align = aligns[i % aligns.len()];
        let size = sizes[(i * 7) % sizes.len()];
        seq += 1;

        if let Some(span) = ring.allocate(size, align, seq) {
            assert_eq!(span.offset % align, 0, "unaligned offset {}", span.offset);
            assert_eq!(span.size, size);
            let s_start = span.offset;
            let s_end = span.offset + span.size;
            for other in &live {
                let o_start = other.offset;
                let o_end = other.offset + other.size;
                assert!(
                    s_end <= o_start || o_end <= s_start,
                    "Overlap [{s_start}, {s_end}) vs [{o_start}, {o_end})"
                );
            }
            live.push(span);
        } else {
            // Przepełnienie: zwolnij starsze spany przez reclaim i spróbuj ponownie
            let cut = live.len() / 2;
            if cut > 0 {
                let finish_seq = live[cut - 1].submission;
                ring.reclaim(finish_seq);
                live.retain(|s| s.submission > finish_seq);
            }
        }

        if i % 13 == 0 && live.len() > 4 {
            let finish_seq = live[live.len() / 2].submission;
            ring.reclaim(finish_seq);
            live.retain(|s| s.submission > finish_seq);
        }
    }

    assert!(ring.wraps_count() > 0, "Expected ring to wrap at least once");

    // Test przepełnienia bez korupcji stanu
    while ring.allocate(4 << 20, 256, seq).is_some() {
        seq += 1;
    }
    assert!(ring.allocate(4 << 20, 256, seq).is_none());

    ring.reclaim(u64::MAX);
    assert_eq!(ring.used_bytes(), 0);
}

#[test]
fn test_coalesce_ranges_and_pack_word_pairs_and_cpu_staging() {
    // Nieposortowane, puste (a >= b), nakładające się, luka <= max_gap i > max_gap
    let ranges = vec![
        (110usize, 130usize),
        (50, 50),  // puste
        (60, 55),  // puste (a > b)
        (10, 30),
        (25, 40),  // nakładające się -> [10, 40)
        (48, 60),  // luka 8 <= 16 -> scalone [10, 60)
        (80, 90),  // luka 20 > 16 -> rozłączne (90..110)
    ];
    let coalesced = coalesce_ranges(&ranges, 16);
    assert_eq!(coalesced, vec![(10, 60), (80, 90), (110, 130)]);

    // pack_word_pairs: [offset_u32, word_u32] w LE
    let src: Vec<u8> = [0x1122_3344u32, 0xAABB_CCDDu32, 0x5566_7788u32]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mut packed = Vec::new();
    let pairs = pack_word_pairs(&src, &[(0, 4), (8, 12)], &mut packed);
    assert_eq!(pairs, 2);
    let mut expected = Vec::new();
    expected.extend_from_slice(&0u32.to_le_bytes());
    expected.extend_from_slice(&0x1122_3344u32.to_le_bytes());
    expected.extend_from_slice(&8u32.to_le_bytes());
    expected.extend_from_slice(&0x5566_7788u32.to_le_bytes());
    assert_eq!(packed, expected);

    // CpuCoalescedStaging
    let mut staging = CpuCoalescedStaging::new();
    let off1 = staging.push_aligned_bytes(&[1, 2, 3], 16);
    assert_eq!(off1 % 16, 0);
    let (off2, slot) = staging.reserve_aligned(8, 32);
    assert_eq!(off2 % 32, 0);
    slot.copy_from_slice(&[0xDEADBEEF_u32.to_le_bytes(), 0xCAFEBABE_u32.to_le_bytes()].concat());
    assert!(staging.as_bytes().len() >= off2 + 8);
    staging.clear();
    assert!(staging.as_bytes().is_empty());
    staging.shrink_if_oversized(4096);
}

#[test]
fn test_d3d12_gpu_upload_ring_rebar_and_fallback() {
    assert_eq!(MIN_RING_MB, 64);
    assert_eq!(DEFAULT_RING_MB, 96);
    assert_eq!(MAX_RING_MB, 128);
    assert_eq!(parse_rebar_ring_mb(None), 96);
    assert_eq!(parse_rebar_ring_mb(Some("16")), 64);
    assert_eq!(parse_rebar_ring_mb(Some("512")), 128);
    assert!(parse_rebar_ring_enabled(None, true));
    assert!(!parse_rebar_ring_enabled(None, false));
    assert!(!parse_rebar_ring_enabled(Some("0"), true));
    assert!(!parse_rebar_ring_enabled(Some("false"), true));
    assert!(parse_rebar_ring_enabled(Some("1"), false));

    let mut ctx = match D3d12TestCtx::create() {
        Some(c) => c,
        None => {
            eprintln!("SKIP: no D3D12 device (hardware or WARP)");
            return;
        }
    };

    let mut options16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let gpu_upload_supported = unsafe {
        ctx.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                &mut options16 as *mut _ as *mut std::ffi::c_void,
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
            )
            .is_ok()
            && options16.GPUUploadHeapSupported.as_bool()
    };

    let mut heap_modes = vec![(D3D12_HEAP_TYPE_UPLOAD, false)];
    if gpu_upload_supported {
        heap_modes.push((D3D12_HEAP_TYPE_GPU_UPLOAD, true));
    }

    const RING_BYTES: u64 = 256 * 1024;
    const CHUNK_BYTES: usize = 64 * 1024;

    for (heap_type, expect_gpu_upload) in heap_modes {
        let ring_res = create_committed_buffer(
            &ctx.device,
            heap_type,
            RING_BYTES,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let readback_res = create_committed_buffer(
            &ctx.device,
            D3D12_HEAP_TYPE_READBACK,
            CHUNK_BYTES as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let empty_read = D3D12_RANGE { Begin: 0, End: 0 };
        unsafe {
            ring_res
                .Map(0, Some(&empty_read), Some(&mut mapped_ptr))
                .expect("Ring Map failed");
        }
        let mut ring = unsafe {
            GpuUploadRing::from_resource(
                ring_res,
                mapped_ptr as *mut u8,
                RING_BYTES,
                expect_gpu_upload,
                0,
            )
        };

        let mut last_res: Option<RingReservation> = None;
        let mut last_payload = Vec::new();

        // Seria stage_copy z 1-elementowym oknem in-flight wymuszająca zawinięcie ringa
        for step in 0u8..8 {
            let payload: Vec<u8> = (0..CHUNK_BYTES)
                .map(|j| step.wrapping_mul(31).wrapping_add((j & 0xFF) as u8))
                .collect();

            let sub = (step as u64) + 1;
            let finished = sub.saturating_sub(2);
            let res: RingReservation = ring
                .stage_copy(sub, finished, &payload, 256)
                .expect("stage_copy failed");
            assert_eq!(res.gpu_va % 256, 0);
            assert_eq!(res.is_gpu_upload, expect_gpu_upload);

            last_res = Some(res);
            last_payload = payload;
        }

        assert!(
            ring.wraps_count() > 0,
            "Expected GpuUploadRing wraps_count > 0 for heap_type={:?}",
            heap_type
        );

        let res = last_res.expect("missing last reservation");
        unsafe {
            ctx.list.CopyBufferRegion(
                &readback_res,
                0,
                &res.resource,
                res.offset,
                CHUNK_BYTES as u64,
            );
        }
        ctx.execute_and_wait();

        // Weryfikacja bajtów WYŁĄCZNIE z bufora READBACK (NIGDY z GPU_UPLOAD!)
        let mut readback_bytes = vec![0u8; CHUNK_BYTES];
        unsafe {
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let range = D3D12_RANGE {
                Begin: 0,
                End: CHUNK_BYTES,
            };
            readback_res
                .Map(0, Some(&range), Some(&mut ptr))
                .expect("Readback Map failed");
            std::ptr::copy_nonoverlapping(ptr as *const u8, readback_bytes.as_mut_ptr(), CHUNK_BYTES);
            let empty_write = D3D12_RANGE { Begin: 0, End: 0 };
            readback_res.Unmap(0, Some(&empty_write));
        }
        assert_eq!(readback_bytes, last_payload);
    }
}

// ===========================================================================
// Grupa 4: Race-Free Leased ReBAR Ring (Pakiet 5b-T)
// ===========================================================================

#[test]
fn test_ring_allocator_leased_prevents_premature_reclaim_and_out_of_order_release() {
    const CAP: u64 = 64 << 20; // 64 MiB
    let mut alloc = RingAllocator::new(CAP);

    let l1: RingLease = alloc
        .allocate_leased(1 << 20, 256)
        .expect("allocate_leased l1 failed");
    let l2: RingLease = alloc
        .allocate_leased(2 << 20, 256)
        .expect("allocate_leased l2 failed");
    let l3: RingLease = alloc
        .allocate_leased(4 << 20, 256)
        .expect("allocate_leased l3 failed");

    // Distinct non-zero tokens, 256-aligned offsets, exact sizes
    assert!(l1.token >= 1);
    assert!(l2.token >= 1);
    assert!(l3.token >= 1);
    assert_ne!(l1.token, l2.token);
    assert_ne!(l1.token, l3.token);
    assert_ne!(l2.token, l3.token);

    assert_eq!(l1.offset % 256, 0);
    assert_eq!(l2.offset % 256, 0);
    assert_eq!(l3.offset % 256, 0);
    assert_eq!(l1.size, 1 << 20);
    assert_eq!(l2.size, 2 << 20);
    assert_eq!(l3.size, 4 << 20);

    let spans = [&l1, &l2, &l3];
    for i in 0..spans.len() {
        for j in (i + 1)..spans.len() {
            let a_end = spans[i].offset + spans[i].size;
            let b_end = spans[j].offset + spans[j].size;
            assert!(
                a_end <= spans[j].offset || b_end <= spans[i].offset,
                "Overlap between lease {} and {}",
                i,
                j
            );
        }
    }

    // reclaim(u64::MAX) MUST NOT free active leases
    assert_eq!(alloc.reclaim(u64::MAX), 0);
    assert_eq!(alloc.in_flight_count(), 3);
    assert!(alloc.used_bytes() > 0);

    // Out-of-order release of l2: l1 is still unreleased, so head stays protected
    assert!(alloc.release_lease(l2.token));
    assert_eq!(alloc.in_flight_count(), 3);
    assert_eq!(alloc.reclaim(u64::MAX), 0);

    // Double release and token 0 must return false
    assert!(!alloc.release_lease(l2.token));
    assert!(!alloc.release_lease(0));

    // Releasing l1 drains both l1 and l2 from the front; only l3 remains
    assert!(alloc.release_lease(l1.token));
    assert_eq!(alloc.in_flight_count(), 1);
    assert!(alloc.used_bytes() >= l3.size);

    // Releasing l3 leaves the ring completely empty
    assert!(alloc.release_lease(l3.token));
    assert_eq!(alloc.in_flight_count(), 0);
    assert_eq!(alloc.used_bytes(), 0);

    // 500 wrap-around cycles with allocate_leased + out-of-order release_lease
    let aligns = [16u64, 64, 256];
    let sizes = [64u64 << 10, 512 << 10, 2 << 20, 4 << 20];
    let mut active: Vec<RingLease> = Vec::new();

    for i in 0..500usize {
        let align = aligns[i % aligns.len()];
        let size = sizes[(i * 5) % sizes.len()];

        let lease_opt = match alloc.allocate_leased(size, align) {
            Some(lease) => Some(lease),
            None => {
                // Drain half out-of-order (middle/back first, then front) so head advances
                let to_release = (active.len() / 2).max(1).min(active.len());
                for k in 0..to_release {
                    let idx = if k % 2 == 0 && active.len() > 1 {
                        active.len() - 1
                    } else {
                        0
                    };
                    let old = active.remove(idx);
                    assert!(alloc.release_lease(old.token));
                }
                alloc.allocate_leased(size, align)
            }
        };

        if let Some(lease) = lease_opt {
            assert!(lease.token >= 1);
            assert_eq!(lease.offset % align, 0);
            assert_eq!(lease.size, size);
            let l_start = lease.offset;
            let l_end = lease.offset + lease.size;
            for other in &active {
                let o_start = other.offset;
                let o_end = other.offset + other.size;
                assert!(
                    l_end <= o_start || o_end <= l_start,
                    "Overlap [{l_start}, {l_end}) vs [{o_start}, {o_end})"
                );
                assert_ne!(lease.token, other.token);
            }
            active.push(lease);
        }

        if active.len() >= 6 {
            let mid = active.remove(active.len() / 2);
            assert!(alloc.release_lease(mid.token));
            let head = active.remove(0);
            assert!(alloc.release_lease(head.token));
        }
    }

    assert!(
        alloc.wraps_count() > 0,
        "Expected leased RingAllocator to wrap at least once"
    );

    for lease in active.drain(..).rev() {
        assert!(alloc.release_lease(lease.token));
    }
    assert_eq!(alloc.in_flight_count(), 0);
    assert_eq!(alloc.used_bytes(), 0);
}

#[test]
fn test_d3d12_gpu_upload_ring_leased_roundtrip_and_out_of_order() {
    let mut ctx = match D3d12TestCtx::create() {
        Some(c) => c,
        None => {
            eprintln!("SKIP: no D3D12 device (hardware or WARP)");
            return;
        }
    };

    let mut options16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let gpu_upload_supported = unsafe {
        ctx.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                &mut options16 as *mut _ as *mut std::ffi::c_void,
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
            )
            .is_ok()
            && options16.GPUUploadHeapSupported.as_bool()
    };

    let mut heap_modes = vec![(D3D12_HEAP_TYPE_UPLOAD, false)];
    if gpu_upload_supported {
        heap_modes.push((D3D12_HEAP_TYPE_GPU_UPLOAD, true));
    }

    const RING_BYTES: u64 = 4 << 20; // 4 MiB
    const CHUNK_BYTES: usize = 512 * 1024; // 512 KiB

    for (heap_type, expect_gpu_upload) in heap_modes {
        let ring_res = create_committed_buffer(
            &ctx.device,
            heap_type,
            RING_BYTES,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );

        let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let empty_read = D3D12_RANGE { Begin: 0, End: 0 };
        unsafe {
            ring_res
                .Map(0, Some(&empty_read), Some(&mut mapped_ptr))
                .expect("Ring Map failed");
        }
        let mut ring = unsafe {
            GpuUploadRing::from_resource(
                ring_res,
                mapped_ptr as *mut u8,
                RING_BYTES,
                expect_gpu_upload,
                0,
            )
        };

        let mut active: Vec<(RingReservation, Vec<u8>)> = Vec::new();

        // 10 x 512 KiB = 5 MiB staged (> 4 MiB ring), keeping up to 4 active leases
        for step in 0u8..10 {
            if active.len() >= 4 {
                let (old_res, _) = active.remove(0);
                assert!(ring.release_lease(old_res.lease_token));
            }

            let payload: Vec<u8> = (0..CHUNK_BYTES)
                .map(|j| step.wrapping_mul(37).wrapping_add((j & 0xFF) as u8))
                .collect();

            let res: RingReservation = ring
                .stage_copy_leased(&payload, 256)
                .expect("stage_copy_leased failed");
            assert!(res.lease_token >= 1);
            assert_eq!(res.gpu_va % 256, 0);
            assert_eq!(res.is_gpu_upload, expect_gpu_upload);

            assert_eq!(
                ring.reclaim(u64::MAX),
                0,
                "reclaim(u64::MAX) must not free active leased reservations"
            );

            active.push((res, payload));
        }

        assert!(
            ring.wraps_count() > 0,
            "Expected GpuUploadRing wraps_count > 0 for heap_type={:?}",
            heap_type
        );

        // Copy all active reservations to READBACK and verify 100% byte-exact match
        let total_readback_bytes = active.len() * CHUNK_BYTES;
        let readback_res = create_committed_buffer(
            &ctx.device,
            D3D12_HEAP_TYPE_READBACK,
            total_readback_bytes as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        for (idx, (res, _)) in active.iter().enumerate() {
            unsafe {
                ctx.list.CopyBufferRegion(
                    &readback_res,
                    (idx * CHUNK_BYTES) as u64,
                    &res.resource,
                    res.offset,
                    CHUNK_BYTES as u64,
                );
            }
        }
        ctx.execute_and_wait();

        // Verify bytes EXCLUSIVELY from READBACK buffer (NEVER from GPU_UPLOAD!)
        let mut readback_bytes = vec![0u8; total_readback_bytes];
        unsafe {
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let range = D3D12_RANGE {
                Begin: 0,
                End: total_readback_bytes,
            };
            readback_res
                .Map(0, Some(&range), Some(&mut ptr))
                .expect("Readback Map failed");
            std::ptr::copy_nonoverlapping(
                ptr as *const u8,
                readback_bytes.as_mut_ptr(),
                total_readback_bytes,
            );
            let empty_write = D3D12_RANGE { Begin: 0, End: 0 };
            readback_res.Unmap(0, Some(&empty_write));
        }

        for (idx, (_, expected_payload)) in active.iter().enumerate() {
            let start = idx * CHUNK_BYTES;
            let end = start + CHUNK_BYTES;
            assert_eq!(
                &readback_bytes[start..end],
                expected_payload.as_slice(),
                "Readback mismatch for active lease #{} (heap_type={:?})",
                idx,
                heap_type
            );
        }

        // Release all active leases out-of-order and verify ring is empty
        assert!(!ring.release_lease(0));
        for (res, _) in active.drain(..).rev() {
            assert!(ring.release_lease(res.lease_token));
        }
        assert_eq!(ring.used_bytes(), 0);
    }
}

// ===========================================================================
// Grupa 5: Phase 5d — CPU Card Staging, Staging Cap & Balanced Owner Accounting
// ===========================================================================

#[test]
fn test_phase5d_cpu_card_staging_and_staging_cap_parsing() {
    // Default / explicit enablement when safety gates allow (send_own=true, upcheck=false)
    assert!(parse_cpu_card_staging(None, true, false));
    assert!(parse_cpu_card_staging(Some("1"), true, false));
    assert!(!parse_cpu_card_staging(Some("0"), true, false));
    assert!(!parse_cpu_card_staging(Some("false"), true, false));

    // Safety gates: send_own == false OR upcheck == true MUST force false even when env_val == Some("1")
    assert!(!parse_cpu_card_staging(None, false, false));
    assert!(!parse_cpu_card_staging(Some("1"), false, false));
    assert!(!parse_cpu_card_staging(None, true, true));
    assert!(!parse_cpu_card_staging(Some("1"), true, true));
    assert!(!parse_cpu_card_staging(Some("1"), false, true));

    // Staging cap MB parsing, clamping [128, 2048], and fallback defaults
    assert_eq!(parse_staging_cap_mb(None, true), 512);
    assert_eq!(parse_staging_cap_mb(None, false), 1024);
    assert_eq!(parse_staging_cap_mb(Some("32"), true), 128);
    assert_eq!(parse_staging_cap_mb(Some("32"), false), 128);
    assert_eq!(parse_staging_cap_mb(Some("8192"), false), 2048);
    assert_eq!(parse_staging_cap_mb(Some("8192"), true), 2048);
    assert_eq!(parse_staging_cap_mb(Some("768"), true), 768);
    assert_eq!(parse_staging_cap_mb(Some("bad"), true), 512);
    assert_eq!(parse_staging_cap_mb(Some("bad"), false), 1024);
}

#[test]
fn test_phase5d_mapped_owners_balanced_lifecycle_and_no_double_count() {
    let tracker = MappedOwnersTracker::new();
    assert_eq!(OwnerKind::COUNT, 8);

    let tracked_kinds = [
        OwnerKind::TitleMemory,
        OwnerKind::TextureStaging,
        OwnerKind::CardBuffer,
        OwnerKind::UploadBuffer,
    ];

    let mut expected_kind_peak = [0u64; OwnerKind::COUNT];
    let mut expected_kind_allocs = [0u64; OwnerKind::COUNT];
    let mut expected_total_peak = 0u64;

    // Simulate 100 alloc/free cycles across TitleMemory, TextureStaging, CardBuffer, and UploadBuffer
    // (mirroring Shadow::drop, pool::staging, and texture::Staging::drop).
    for cycle in 0..100u64 {
        let sizes = [
            (OwnerKind::TitleMemory, (64 * 1024) + (cycle % 4) * 4096),
            (OwnerKind::TextureStaging, (128 * 1024) + (cycle % 3) * 8192),
            (OwnerKind::CardBuffer, (32 * 1024) + (cycle % 5) * 4096),
            (OwnerKind::UploadBuffer, (256 * 1024) + (cycle % 2) * 16384),
        ];

        let mut cycle_live_total = 0u64;
        for &(kind, bytes) in &sizes {
            tracker.record_alloc(kind, bytes);
            let idx = kind as usize;
            expected_kind_allocs[idx] += 1;
            expected_kind_peak[idx] = expected_kind_peak[idx].max(bytes);
            cycle_live_total += bytes;
        }

        // Every 10th cycle, overlap a second allocation before freeing to exercise multi-live watermarks
        let mut second_live = [0u64; OwnerKind::COUNT];
        if cycle % 10 == 0 {
            for &(kind, bytes) in &sizes {
                let extra = bytes / 2;
                tracker.record_alloc(kind, extra);
                let idx = kind as usize;
                expected_kind_allocs[idx] += 1;
                expected_kind_peak[idx] = expected_kind_peak[idx].max(bytes + extra);
                second_live[idx] = extra;
                cycle_live_total += extra;
            }
        }

        expected_total_peak = expected_total_peak.max(cycle_live_total);

        // Free in reverse order
        for &(kind, bytes) in sizes.iter().rev() {
            let idx = kind as usize;
            if second_live[idx] > 0 {
                tracker.record_free(kind, second_live[idx]);
            }
            tracker.record_free(kind, bytes);
        }
    }

    let snap = tracker.snapshot();
    assert_eq!(snap.total_live_bytes, 0);
    assert_eq!(snap.total_peak_bytes, expected_total_peak);

    for idx in 0..OwnerKind::COUNT {
        assert_eq!(snap.by_kind[idx].live_count, 0, "kind index {idx} live_count != 0");
        assert_eq!(snap.by_kind[idx].live_bytes, 0, "kind index {idx} live_bytes != 0");
        assert_eq!(
            snap.by_kind[idx].peak_bytes, expected_kind_peak[idx],
            "kind index {idx} peak_bytes mismatch"
        );
        assert_eq!(
            snap.by_kind[idx].total_allocs, expected_kind_allocs[idx],
            "kind index {idx} total_allocs mismatch"
        );
        assert_eq!(
            snap.by_kind[idx].total_frees, expected_kind_allocs[idx],
            "kind index {idx} total_frees mismatch"
        );
    }

    // Extra record_free calls must saturate cleanly at 0 without underflow
    for &kind in &tracked_kinds {
        tracker.record_free(kind, 1 << 20);
    }
    tracker.record_free(OwnerKind::Other, 4096);

    let after_extra = tracker.snapshot();
    assert_eq!(after_extra.total_live_bytes, 0);
    assert_eq!(after_extra.total_peak_bytes, expected_total_peak);
    for idx in 0..OwnerKind::COUNT {
        assert_eq!(after_extra.by_kind[idx].live_count, 0);
        assert_eq!(after_extra.by_kind[idx].live_bytes, 0);
    }
}
