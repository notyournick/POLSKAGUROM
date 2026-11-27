#![cfg(windows)]

use std::mem::size_of;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, DXGI_ADAPTER_DESC1,
    DXGI_ADAPTER_FLAG_SOFTWARE,
};

use victory_gpu::ambient::should_run_ambient;
use victory_gpu::dxr::accel::{DxrHostEngine, DxrLease};
use victory_gpu::dxr::rdna_bvh::{
    decode_sideband_entry, decode_triangle_sideband, extract_blas_triangles_with_metadata,
    is_dynamic_bvh, to_d3d12_instance_desc, RdnaBvhHeader, RdnaInstanceNode, RdnaTriangleMetadata,
    RDNA_MARK_BOTTOM_LEVEL, RDNA_MARK_COMPACTED, RDNA_MARK_REHYDRATED,
};
use victory_gpu::dxr::{align_up, DxrConfig, AS_ALIGNMENT};
use victory_gpu::memory_topology;

fn strict_rtx_enabled() -> bool {
    std::env::var("VICTORY_STRICT_RTX")
        .map(|v| {
            let v = v.trim();
            v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
                || v.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

struct DxrTestContext {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_value: u64,
}

impl DxrTestContext {
    fn create(test_name: &str) -> Option<Self> {
        let strict = strict_rtx_enabled();
        unsafe {
            let factory: IDXGIFactory1 = match CreateDXGIFactory1() {
                Ok(f) => f,
                Err(e) => {
                    assert!(
                        !strict,
                        "VICTORY_STRICT_RTX=1: CreateDXGIFactory1 failed in {test_name}: {e:?}"
                    );
                    return None;
                }
            };

            let mut enumerated = Vec::new();
            let mut rtx_candidate: Option<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = None;
            let mut fallback_candidates: Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = Vec::new();

            let mut idx = 0u32;
            while let Ok(adapter) = factory.EnumAdapters1(idx) {
                idx += 1;
                let Ok(desc) = adapter.GetDesc1() else {
                    continue;
                };
                let end = desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..end]);
                let is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
                enumerated.push(format!(
                    "{name} (vendor=0x{:04x}, device=0x{:04x}, sw={is_sw})",
                    desc.VendorId, desc.DeviceId
                ));
                if is_sw {
                    continue;
                }
                if name.to_ascii_lowercase().contains("rtx 5060 ti") {
                    rtx_candidate = Some((adapter, desc));
                    break;
                }
                fallback_candidates.push((adapter, desc));
            }

            let try_create = |adapter: Option<&IDXGIAdapter1>| -> Option<(ID3D12Device, u32)> {
                let mut device: Option<ID3D12Device> = None;
                let unk = adapter.map(|a| a.cast::<windows::core::IUnknown>().ok()).flatten();
                if D3D12CreateDevice(unk.as_ref(), D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                    return None;
                }
                let device = device?;
                let mut options5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
                let hr = device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    &mut options5 as *mut _ as *mut std::ffi::c_void,
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32,
                );
                if hr.is_err() || options5.RaytracingTier.0 < 11 {
                    return None;
                }
                Some((device, options5.RaytracingTier.0 as u32))
            };

            let (device, desc_str, vendor, device_id, vram_mib, rt_tier) =
                if let Some((adapter, desc)) = rtx_candidate {
                    let end = desc
                        .Description
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(desc.Description.len());
                    let name = String::from_utf16_lossy(&desc.Description[..end]);
                    match try_create(Some(&adapter)) {
                        Some((dev, tier)) => (
                            dev,
                            name,
                            desc.VendorId,
                            desc.DeviceId,
                            desc.DedicatedVideoMemory / (1024 * 1024),
                            tier,
                        ),
                        None => {
                            assert!(
                                !strict,
                                "VICTORY_STRICT_RTX=1: RTX 5060 Ti ({name}) failed D3D12/DXR1.1 init in {test_name}"
                            );
                            return None;
                        }
                    }
                } else {
                    assert!(
                        !strict,
                        "VICTORY_STRICT_RTX=1: RTX 5060 Ti adapter not found in {test_name}; enumerated={enumerated:?}"
                    );
                    let mut found = None;
                    for (adapter, desc) in fallback_candidates {
                        if let Some((dev, tier)) = try_create(Some(&adapter)) {
                            let end = desc
                                .Description
                                .iter()
                                .position(|&c| c == 0)
                                .unwrap_or(desc.Description.len());
                            let name = String::from_utf16_lossy(&desc.Description[..end]);
                            found = Some((
                                dev,
                                name,
                                desc.VendorId,
                                desc.DeviceId,
                                desc.DedicatedVideoMemory / (1024 * 1024),
                                tier,
                            ));
                            break;
                        }
                    }
                    match found {
                        Some(v) => v,
                        None => return None,
                    }
                };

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

            eprintln!(
                "AUDIT [{test_name}]: strict={strict} adapter=\"{desc_str}\" vendor=0x{vendor:04x} device=0x{device_id:04x} vram_mib={vram_mib} raytracing_tier={rt_tier}"
            );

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
            self.list.Close().expect("command list Close");
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast().expect("cast to ID3D12CommandList"))]);
            self.queue.Signal(&self.fence, target).expect("fence Signal");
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
        }
    }

    fn reset_list(&self) {
        unsafe {
            self.allocator.Reset().expect("allocator Reset");
            self.list
                .Reset(&self.allocator, None)
                .expect("command list Reset");
        }
    }
}

fn default_test_config() -> DxrConfig {
    DxrConfig {
        enabled: true,
        vram_budget_bytes: 512 * 1024 * 1024,
        use_rebar: true,
        max_proceed_steps: 1024,
    }
}

fn build_synthetic_rdna_blas_header(marks: u16, node_count: u32, element_count: u32) -> Vec<u8> {
    let mut buf = vec![0u8; 64];
    let dword0 = 6u32 | ((marks as u32) << 16);
    buf[0..4].copy_from_slice(&dword0.to_le_bytes());
    buf[4..8].copy_from_slice(&node_count.to_le_bytes());
    buf[12..16].copy_from_slice(&element_count.to_le_bytes());
    buf[52..56].copy_from_slice(&64u32.to_le_bytes()); // leaf_offset = 64
    buf
}

fn two_triangles() -> Vec<[f32; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
    ]
}

fn three_triangles() -> Vec<[f32; 3]> {
    let mut v = two_triangles();
    v.extend_from_slice(&[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]);
    v
}

// ===========================================================================
// Phase 4 Contract Tests — victory-gpu
// ===========================================================================

#[test]
fn test_rdna_sideband_geometry_index_and_flags() {
    // 1. decode_sideband_entry: 24-bit geometry_index + 2-bit geometry_flags
    assert_eq!(
        decode_sideband_entry(0x0000_0000),
        RdnaTriangleMetadata {
            geometry_index: 0x000000,
            geometry_flags: 0,
            is_opaque: true,
        }
    );
    assert_eq!(
        decode_sideband_entry(0x0112_3456),
        RdnaTriangleMetadata {
            geometry_index: 0x123456,
            geometry_flags: 1,
            is_opaque: false,
        }
    );
    assert_eq!(
        decode_sideband_entry(0x02FF_FFFF),
        RdnaTriangleMetadata {
            geometry_index: 0xFFFFFF,
            geometry_flags: 2,
            is_opaque: true,
        }
    );
    assert_eq!(
        decode_sideband_entry(0x03FF_FFFF),
        RdnaTriangleMetadata {
            geometry_index: 0xFFFFFF,
            geometry_flags: 3,
            is_opaque: false,
        }
    );

    // 2. decode_triangle_sideband on 64-byte triangle node words
    let mut words = [0u32; 16];
    // tri 0: legacy zero flags -> is_opaque == true
    // tri 1: high nibble bit 4 set (0x10 << 8) -> non-opaque
    words[15] = (1u32 | (2u32 << 2)) | ((1u32 | (2u32 << 2) | 0x10) << 8);
    let m0 = decode_triangle_sideband(&words, 0);
    assert!(m0.is_opaque, "legacy zero flags must decode as opaque");
    let m1 = decode_triangle_sideband(&words, 1);
    assert!(!m1.is_opaque, "bit 4 set in tri 1 byte must decode as non-opaque");

    // 3. is_dynamic_bvh
    let parse_marks = |marks: u16| {
        let buf = build_synthetic_rdna_blas_header(marks, 1, 1);
        RdnaBvhHeader::parse(&buf).expect("header parse")
    };
    assert!(is_dynamic_bvh(&parse_marks(RDNA_MARK_BOTTOM_LEVEL)));
    assert!(!is_dynamic_bvh(&parse_marks(
        RDNA_MARK_BOTTOM_LEVEL | RDNA_MARK_COMPACTED
    )));
    assert!(!is_dynamic_bvh(&parse_marks(
        RDNA_MARK_BOTTOM_LEVEL | RDNA_MARK_REHYDRATED
    )));
    assert!(!is_dynamic_bvh(&parse_marks(0x0002))); // TLAS

    // 4. extract_blas_triangles_with_metadata preserves geometry and per-triangle meta
    let mut buf = vec![0u8; 128];
    buf[0..64].copy_from_slice(&build_synthetic_rdna_blas_header(
        RDNA_MARK_BOTTOM_LEVEL,
        1,
        1,
    ));
    let mut node_words = [0u32; 16];
    node_words[3] = 1.0f32.to_bits();
    node_words[7] = 1.0f32.to_bits();
    node_words[15] = 1u32 | (2u32 << 2) | 0x10; // non-opaque tri 0
    for (i, w) in node_words.iter().enumerate() {
        buf[64 + i * 4..64 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    let extracted = extract_blas_triangles_with_metadata(&buf).expect("extract with metadata");
    assert_eq!(extracted.triangles.len(), 1);
    assert_eq!(
        extracted.triangles[0].triangle.vertices,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert!(!extracted.triangles[0].meta.is_opaque);
}

#[test]
fn test_dynamic_blas_gpu_refit_and_topology_change_rebuild() {
    let mut ctx = match DxrTestContext::create("test_dynamic_blas_gpu_refit_and_topology_change_rebuild") {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    let guest_addr = 0x1000_0000u64;

    // Step 1: Build dynamic BLAS (2 opaque triangles, frame 1)
    let tris2 = two_triangles();
    let h1 = engine
        .record_build_blas(&ctx.list, guest_addr, &tris2, true, true, 1)
        .expect("Step 1 build");
    ctx.execute_and_wait();
    assert!(!h1.was_refit);
    assert_eq!(engine.stats().blas_builds, 1);
    assert_eq!(engine.stats().blas_refits, 0);
    assert_eq!(engine.topology_rebuilds(), 0);

    // Step 2: Update same guest_addr with 2 moved opaque triangles (frame 2) -> refit
    ctx.reset_list();
    let moved_tris2: Vec<[f32; 3]> = tris2
        .iter()
        .map(|v| [v[0] + 0.25, v[1], v[2] + 0.5])
        .collect();
    let h2 = engine
        .record_build_blas(&ctx.list, guest_addr, &moved_tris2, true, true, 2)
        .expect("Step 2 refit");
    ctx.execute_and_wait();
    assert!(h2.was_refit);
    assert_eq!(engine.stats().blas_refits, 1);
    assert_eq!(engine.topology_rebuilds(), 0);

    // Step 3: Topology change -> 3 opaque triangles (frame 3) -> full rebuild
    ctx.reset_list();
    let tris3 = three_triangles();
    let h3 = engine
        .record_build_blas(&ctx.list, guest_addr, &tris3, true, true, 3)
        .expect("Step 3 topology rebuild");
    ctx.execute_and_wait();
    assert!(!h3.was_refit);
    assert_eq!(engine.topology_rebuilds(), 1);

    // Step 4: Flag change -> 3 non-opaque triangles (frame 4) -> full rebuild
    ctx.reset_list();
    let h4 = engine
        .record_build_blas(&ctx.list, guest_addr, &tris3, true, false, 4)
        .expect("Step 4 flag change rebuild");
    ctx.execute_and_wait();
    assert!(!h4.was_refit);
    assert_eq!(engine.topology_rebuilds(), 2);
    eprintln!(
        "AUDIT [test_dynamic_blas_gpu_refit_and_topology_change_rebuild]: exercised build(2tris)->refit(moved)->rebuild(3tris)->rebuild(non_opaque)"
    );
}

fn measure_multi_geom_scratch_bytes(
    device: &ID3D12Device,
    opaque_vertex_count: u32,
    non_opaque_vertex_count: u32,
    allow_update: bool,
) -> (u64, u64) {
    let device5: ID3D12Device5 = device.cast().expect("ID3D12Device5 cast");
    let make_geom = |vertex_count: u32, is_opaque: bool| D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: if is_opaque {
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
        } else {
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
        },
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                VertexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 0,
                VertexCount: vertex_count,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: 0,
                    StrideInBytes: 12,
                },
            },
        },
    };

    let geometries = [
        make_geom(opaque_vertex_count, true),
        make_geom(non_opaque_vertex_count, false),
    ];
    let flags = if allow_update {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
            | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
    } else {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
    };
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: flags,
        NumDescs: 2,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: geometries.as_ptr(),
        },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe {
        device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
    }
    (
        align_up(info.ScratchDataSizeInBytes, AS_ALIGNMENT).max(AS_ALIGNMENT),
        align_up(info.UpdateScratchDataSizeInBytes, AS_ALIGNMENT).max(AS_ALIGNMENT),
    )
}

#[test]
fn test_multi_geometry_opaque_and_non_opaque_blas_and_vram_trim() {
    let mut ctx = match DxrTestContext::create("test_multi_geometry_opaque_and_non_opaque_blas_and_vram_trim") {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    let guest_addr = 0x2000_0000u64;
    let opaque_verts = two_triangles();
    let non_opaque_verts = vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];

    let (h1_scratch, h2_update_scratch) = measure_multi_geom_scratch_bytes(
        &ctx.device,
        opaque_verts.len() as u32,
        non_opaque_verts.len() as u32,
        true,
    );

    // Build multi-geometry BLAS
    let h1 = engine
        .record_build_blas_geometries(
            &ctx.list,
            guest_addr,
            &opaque_verts,
            &non_opaque_verts,
            true,
            1,
        )
        .expect("multi-geom build");
    ctx.execute_and_wait();
    assert!(!h1.was_refit);
    let h1_staging_bytes = ((opaque_verts.len() + non_opaque_verts.len()) as u64 * 12).max(AS_ALIGNMENT);
    assert_eq!(
        engine.stats().vram_used_bytes,
        h1_scratch + h1.result_bytes + h1_staging_bytes
    );

    // Refit with moved vertices
    ctx.reset_list();
    let moved_opaque: Vec<[f32; 3]> = opaque_verts
        .iter()
        .map(|v| [v[0], v[1] + 0.1, v[2]])
        .collect();
    let moved_non_opaque: Vec<[f32; 3]> = non_opaque_verts
        .iter()
        .map(|v| [v[0], v[1] + 0.1, v[2]])
        .collect();
    let h2 = engine
        .record_build_blas_geometries(
            &ctx.list,
            guest_addr,
            &moved_opaque,
            &moved_non_opaque,
            true,
            2,
        )
        .expect("multi-geom refit");
    ctx.execute_and_wait();
    assert!(h2.was_refit);

    // Change non-opaque triangle count -> must rebuild safely and release prior BLAS buffers
    ctx.reset_list();
    let two_non_opaque = two_triangles();
    let (h3_scratch, _) = measure_multi_geom_scratch_bytes(
        &ctx.device,
        moved_opaque.len() as u32,
        two_non_opaque.len() as u32,
        true,
    );
    let expected_shared_scratch = h1_scratch.max(h2_update_scratch).max(h3_scratch);
    let h3 = engine
        .record_build_blas_geometries(
            &ctx.list,
            guest_addr,
            &moved_opaque,
            &two_non_opaque,
            true,
            3,
        )
        .expect("multi-geom topology rebuild");
    ctx.execute_and_wait();
    assert!(!h3.was_refit);
    let h3_staging_bytes = ((moved_opaque.len() + two_non_opaque.len()) as u64 * 12).max(AS_ALIGNMENT);
    let vram_before_trim = engine.stats().vram_used_bytes;
    assert_eq!(
        vram_before_trim,
        expected_shared_scratch + h3.result_bytes + h3_staging_bytes
    );

    // Trim unused stale BLAS -> evicts BLAS result + staging while retaining engine-wide shared scratch
    let evicted = engine.trim_unused(1000, 600);
    assert_eq!(evicted, 1);
    assert_eq!(engine.stats().blas_count, 0);
    assert_eq!(engine.lookup_blas(guest_addr), None);
    let vram_after_trim = engine.stats().vram_used_bytes;
    assert_eq!(vram_before_trim - vram_after_trim, h3.result_bytes + h3_staging_bytes);
    assert_eq!(vram_after_trim, expected_shared_scratch);
    eprintln!(
        "AUDIT [test_multi_geometry_opaque_and_non_opaque_blas_and_vram_trim]: exercised multi_geom_build->refit->topology_rebuild->trim_unused(evicted={evicted})"
    );
}

#[test]
fn test_frame0_dummy_tlas_and_live_tlas_transition() {
    let mut ctx = match DxrTestContext::create("test_frame0_dummy_tlas_and_live_tlas_transition") {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    assert_eq!(engine.effective_tlas_gpu_va(), None);
    assert!(!engine.is_tlas_live());

    // Ensure dummy TLAS on Frame 0
    let dummy_va = engine
        .ensure_dummy_tlas(&ctx.list)
        .expect("ensure_dummy_tlas");
    ctx.execute_and_wait();
    assert_ne!(dummy_va, 0);
    assert_eq!(dummy_va % 256, 0);
    assert_eq!(engine.effective_tlas_gpu_va(), Some(dummy_va));
    assert_eq!(engine.current_tlas_gpu_va(), None);
    assert!(!engine.is_tlas_live());

    // Idempotent second call without allocating extra VRAM
    let vram_after_first = engine.stats().vram_used_bytes;
    ctx.reset_list();
    let dummy_va2 = engine
        .ensure_dummy_tlas(&ctx.list)
        .expect("ensure_dummy_tlas second call");
    assert_eq!(dummy_va2, dummy_va);
    assert_eq!(engine.stats().vram_used_bytes, vram_after_first);

    // Build real BLAS + TLAS (1 instance) -> live TLAS takes over
    let (blas, blas_lease) = engine
        .record_build_blas_leased(
            &ctx.list,
            0x3000_0000,
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            false,
            true,
            1,
        )
        .expect("record_build_blas");
    let inst = to_d3d12_instance_desc(
        &RdnaInstanceNode {
            transform: [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0,
            ],
            instance_id: 1,
            instance_mask: 0xFF,
            flags: 0,
            root_ptr: 0,
            is_static: true,
            blas_gpu_addr: 0x3000_0000,
        },
        blas.host_gpu_va,
    )
    .expect("to_d3d12_instance_desc");

    let (tlas, tlas_lease) = engine
        .record_build_tlas_leased(&ctx.list, &[inst], true)
        .expect("record_build_tlas");
    ctx.execute_and_wait();
    drop((blas_lease, tlas_lease));

    assert!(engine.is_tlas_live());
    assert_eq!(engine.current_tlas_gpu_va(), Some(tlas.host_gpu_va));
    assert_eq!(engine.effective_tlas_gpu_va(), engine.current_tlas_gpu_va());
    eprintln!(
        "AUDIT [test_frame0_dummy_tlas_and_live_tlas_transition]: exercised dummy_tlas(0x{dummy_va:x})->idempotent->live_tlas(0x{:x})",
        tlas.host_gpu_va
    );
}

#[test]
fn test_ambient_auto_handoff_truth_table() {
    // not configured -> false
    assert!(!should_run_ambient(false, false, false, false));
    assert!(!should_run_ambient(false, false, false, true));

    // configured, RT off -> true
    assert!(should_run_ambient(true, false, false, false));

    // configured, builder active -> false
    assert!(!should_run_ambient(true, true, false, false));

    // configured, DXR TLAS live -> false
    assert!(!should_run_ambient(true, false, true, false));

    // configured, both active -> false
    assert!(!should_run_ambient(true, true, true, false));

    // configured, RT stops (fallback) -> true
    assert!(should_run_ambient(true, false, false, false));

    // configured, force override -> true
    assert!(should_run_ambient(true, true, true, true));
}

// ===========================================================================
// Phase 4 Addendum (Packet 4-TL) — Fence-Backed DXR Allocation Ownership
// ===========================================================================

fn many_triangles(tri_count: usize) -> Vec<[f32; 3]> {
    let mut verts = Vec::with_capacity(tri_count * 3);
    for i in 0..tri_count {
        let x = i as f32;
        verts.push([x, 0.0, 0.0]);
        verts.push([x + 1.0, 0.0, 0.0]);
        verts.push([x, 1.0, 0.0]);
    }
    verts
}

fn make_instance_desc(
    guest_blas_addr: u64,
    host_blas_va: u64,
    instance_id: u32,
    tx: f32,
) -> D3D12_RAYTRACING_INSTANCE_DESC {
    to_d3d12_instance_desc(
        &RdnaInstanceNode {
            transform: [
                1.0, 0.0, 0.0, tx, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0,
            ],
            instance_id,
            instance_mask: 0xFF,
            flags: 0,
            root_ptr: 0,
            is_static: false,
            blas_gpu_addr: guest_blas_addr,
        },
        host_blas_va,
    )
    .expect("to_d3d12_instance_desc")
}

#[test]
fn test_same_list_scratch_growth_and_blas_topology_replacement_leased() {
    let mut ctx = match DxrTestContext::create(
        "test_same_list_scratch_growth_and_blas_topology_replacement_leased",
    ) {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    // Record all operations on a single open command list with zero waits in between.
    let (dummy_va, mut list_lease) = engine
        .ensure_dummy_tlas_leased(&ctx.list)
        .expect("ensure_dummy_tlas_leased");
    assert_ne!(dummy_va, 0);

    let (_h_small, lease_small) = engine
        .record_build_blas_leased(&ctx.list, 0x1000, &two_triangles(), true, true, 1)
        .expect("record_build_blas_leased 0x1000 small");
    list_lease.extend(lease_small);
    let used_after_small = engine.stats().vram_used_bytes;

    let (_h_large, lease_large) = engine
        .record_build_blas_leased(&ctx.list, 0x2000, &many_triangles(256), false, true, 1)
        .expect("record_build_blas_leased 0x2000 large");
    list_lease.extend(lease_large);

    let (_h_rebuilt, lease_rebuild) = engine
        .record_build_blas_leased(&ctx.list, 0x1000, &three_triangles(), true, true, 1)
        .expect("record_build_blas_leased 0x1000 topology rebuild");
    list_lease.extend(lease_rebuild);

    // Verify retained lease and budget BEFORE GPU submission.
    assert!(!list_lease.is_empty());
    assert!(
        list_lease.resource_count() >= 5,
        "expected >= 5 unique retained resources, got {}",
        list_lease.resource_count()
    );
    assert!(list_lease.retained_bytes() > 0);
    assert_eq!(engine.topology_rebuilds(), 1);
    let used_before_drop = engine.stats().vram_used_bytes;
    assert!(
        used_before_drop > used_after_small,
        "expected used_before_drop ({used_before_drop}) > used_after_small ({used_after_small})"
    );

    ctx.execute_and_wait();

    // Simulate HostList::reset after fence completion by dropping the list lease.
    drop(list_lease);
    let used_after_drop = engine.stats().vram_used_bytes;
    assert!(
        used_after_drop < used_before_drop,
        "expected used_after_drop ({used_after_drop}) < used_before_drop ({used_before_drop}) after dropping list_lease"
    );

    assert!(engine.evict_blas(0x1000));
    assert!(engine.evict_blas(0x2000));
    let used_after_evict = engine.stats().vram_used_bytes;
    assert!(
        used_after_evict < used_after_drop,
        "expected used_after_evict ({used_after_evict}) < used_after_drop ({used_after_drop}) after evicting both BLASes"
    );

    eprintln!(
        "AUDIT [test_same_list_scratch_growth_and_blas_topology_replacement_leased]: used_before_drop={used_before_drop} used_after_drop={used_after_drop} used_after_evict={used_after_evict}"
    );
}

#[test]
fn test_overlapping_refit_immutable_staging_and_ordered_updates_leased() {
    let mut ctx = match DxrTestContext::create(
        "test_overlapping_refit_immutable_staging_and_ordered_updates_leased",
    ) {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    // Record build + 2 BLAS refits + TLAS build + TLAS refit on one open list with zero waits.
    let tris = two_triangles();
    let (h_b, lease_build) = engine
        .record_build_blas_leased(&ctx.list, 0x3000, &tris, true, true, 1)
        .expect("build BLAS 0x3000");
    assert!(!h_b.was_refit);

    let moved_a: Vec<[f32; 3]> = tris.iter().map(|v| [v[0] + 0.5, v[1], v[2]]).collect();
    let (h_r1, lease_refit1) = engine
        .record_build_blas_leased(&ctx.list, 0x3000, &moved_a, true, true, 2)
        .expect("refit 1 BLAS 0x3000");
    assert!(h_r1.was_refit);

    let moved_b: Vec<[f32; 3]> = tris
        .iter()
        .map(|v| [v[0] + 1.0, v[1] + 0.25, v[2]])
        .collect();
    let (h_r2, lease_refit2) = engine
        .record_build_blas_leased(&ctx.list, 0x3000, &moved_b, true, true, 3)
        .expect("refit 2 BLAS 0x3000");
    assert!(h_r2.was_refit);

    let inst_build = make_instance_desc(0x3000, h_r2.host_gpu_va, 1, 0.0);
    let (t_b, lease_tlas_build) = engine
        .record_build_tlas_leased(&ctx.list, &[inst_build], true)
        .expect("build TLAS");
    assert!(!t_b.was_refit);

    let inst_refit = make_instance_desc(0x3000, h_r2.host_gpu_va, 1, 2.5);
    let (t_r1, lease_tlas_refit) = engine
        .record_build_tlas_leased(&ctx.list, &[inst_refit], true)
        .expect("refit TLAS");
    assert!(t_r1.was_refit);

    // Verify immutable per-build staging BEFORE GPU submission.
    let vram_with_all_leases = engine.stats().vram_used_bytes;
    let mut combined = DxrLease::default();
    combined.extend(lease_build.clone());
    combined.extend(lease_refit1.clone());
    combined.extend(lease_refit2.clone());
    combined.extend(lease_tlas_build.clone());
    combined.extend(lease_tlas_refit.clone());
    assert!(
        combined.retained_bytes() > lease_build.retained_bytes(),
        "expected combined.retained_bytes() ({}) > lease_build.retained_bytes() ({})",
        combined.retained_bytes(),
        lease_build.retained_bytes()
    );

    ctx.execute_and_wait();
    assert_eq!(engine.stats().blas_refits, 2);
    assert_eq!(engine.stats().tlas_refits, 1);

    drop(lease_build);
    drop(lease_refit1);
    drop(lease_refit2);
    drop(lease_tlas_build);
    drop(lease_tlas_refit);
    drop(combined);

    let vram_after_drop = engine.stats().vram_used_bytes;
    assert!(
        vram_after_drop < vram_with_all_leases,
        "expected vram_after_drop ({vram_after_drop}) < vram_with_all_leases ({vram_with_all_leases}) after dropping all leases"
    );

    eprintln!(
        "AUDIT [test_overlapping_refit_immutable_staging_and_ordered_updates_leased]: vram_with_all_leases={vram_with_all_leases} vram_after_drop={vram_after_drop}"
    );
}

#[test]
fn test_tlas_retains_exact_blas_versions_across_trim_and_rebuild_leased() {
    let mut ctx = match DxrTestContext::create(
        "test_tlas_retains_exact_blas_versions_across_trim_and_rebuild_leased",
    ) {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    let (h4000, l4000) = engine
        .record_build_blas_leased(&ctx.list, 0x4000, &two_triangles(), true, true, 1)
        .expect("build BLAS 0x4000");
    let (h5000, l5000) = engine
        .record_build_blas_leased(&ctx.list, 0x5000, &two_triangles(), false, true, 1)
        .expect("build BLAS 0x5000");
    let inst4000 = make_instance_desc(0x4000, h4000.host_gpu_va, 1, 0.0);
    let inst5000 = make_instance_desc(0x5000, h5000.host_gpu_va, 2, 3.0);
    let (_tlas1, ltlas1) = engine
        .record_build_tlas_leased(&ctx.list, &[inst4000, inst5000], true)
        .expect("build TLAS 1");
    ctx.execute_and_wait();
    drop(l4000);
    drop(l5000);
    drop(ltlas1);
    ctx.reset_list();

    let (tlas_va, tlas_lease) = engine
        .acquire_effective_tlas()
        .expect("effective TLAS lease");
    assert!(tlas_va != 0 && tlas_va % AS_ALIGNMENT == 0);
    assert!(
        tlas_lease.resource_count() >= 3,
        "expected >= 3 retained resources (TLAS + 2 BLAS versions), got {}",
        tlas_lease.resource_count()
    );
    let _vram_with_tlas_and_cache = engine.stats().vram_used_bytes;

    // Topology rebuild on 0x4000, then trim_unused evicting both 0x4000 and 0x5000 from cache.
    let (_h4000_rebuilt, l4000_rebuild) = engine
        .record_build_blas_leased(&ctx.list, 0x4000, &three_triangles(), true, true, 2)
        .expect("rebuild BLAS 0x4000");
    ctx.execute_and_wait();
    drop(l4000_rebuild);
    ctx.reset_list();

    let evicted = engine.trim_unused(1000, 600);
    assert!(evicted >= 1);
    assert_eq!(engine.stats().blas_count, 0);
    assert!(engine.lookup_blas(0x5000).is_none());

    let vram_after_trim = engine.stats().vram_used_bytes;
    assert!(
        vram_after_trim >= tlas_lease.retained_bytes(),
        "expected vram_after_trim ({vram_after_trim}) >= tlas_lease.retained_bytes() ({})",
        tlas_lease.retained_bytes()
    );

    // Verify write_tlas_srv on tlas_va succeeds while pinned.
    let srv_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("CreateDescriptorHeap for TLAS SRV")
    };
    let cpu_handle = unsafe { srv_heap.GetCPUDescriptorHandleForHeapStart() };
    engine
        .write_tlas_srv(tlas_va, cpu_handle)
        .expect("write_tlas_srv while old TLAS is pinned");

    // Part A (live engine reclaim): replace TLAS with fresh BLAS 0x6000 + TLAS 2, then drop old tlas_lease.
    let (h6000, l6000) = engine
        .record_build_blas_leased(&ctx.list, 0x6000, &two_triangles(), false, true, 3)
        .expect("build BLAS 0x6000");
    let inst6000 = make_instance_desc(0x6000, h6000.host_gpu_va, 3, 5.0);
    let (_tlas2, ltlas2) = engine
        .record_build_tlas_leased(&ctx.list, &[inst6000], true)
        .expect("build TLAS 2");
    ctx.execute_and_wait();
    drop(l6000);
    drop(ltlas2);

    let vram_before_old_lease_drop = engine.stats().vram_used_bytes;
    drop(tlas_lease);
    let vram_after_old_lease_drop = engine.stats().vram_used_bytes;
    assert!(
        vram_before_old_lease_drop > vram_after_old_lease_drop,
        "expected vram_before_old_lease_drop ({vram_before_old_lease_drop}) > vram_after_old_lease_drop ({vram_after_old_lease_drop})"
    );

    // Part B (outliving engine drop): acquire new lease, drop engine first, then drop lease cleanly.
    let (_, outlive_lease) = engine
        .acquire_effective_tlas()
        .expect("acquire_effective_tlas for outlive test");
    drop(engine);
    assert!(!outlive_lease.is_empty() && outlive_lease.retained_bytes() > 0);
    drop(outlive_lease);

    eprintln!(
        "AUDIT [test_tlas_retains_exact_blas_versions_across_trim_and_rebuild_leased]: vram_after_trim={vram_after_trim} vram_before_old_lease_drop={vram_before_old_lease_drop} vram_after_old_lease_drop={vram_after_old_lease_drop}"
    );
}
