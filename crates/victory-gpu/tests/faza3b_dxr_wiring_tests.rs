#![cfg(windows)]

use std::mem::size_of;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;

use victory_gpu::dxr::accel::DxrHostEngine;
use victory_gpu::dxr::rdna_bvh::*;
use victory_gpu::dxr::{DxrConfig, DxrError};
use victory_gpu::memory_topology;
use victory_shader::emit::SLOT_TLAS;

struct DxrTestContext {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_value: u64,
}

impl DxrTestContext {
    fn create() -> Option<Self> {
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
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
}

fn default_test_config(vram_budget_bytes: u64) -> DxrConfig {
    DxrConfig {
        enabled: true,
        vram_budget_bytes,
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

fn build_synthetic_rdna_blas_1tri() -> Vec<u8> {
    // 64B header + 64B TriangleNode = 128B
    let mut buf = vec![0u8; 128];
    let header = build_synthetic_rdna_blas_header(0x8002, 1, 1);
    buf[0..64].copy_from_slice(&header);

    let mut words = [0u32; 16];
    // v0 = (0.0, 0.0, 0.0)
    // v1 = (1.0, 0.0, 0.0)
    words[3] = 1.0f32.to_bits();
    // v2 = (0.0, 1.0, 0.0)
    words[7] = 1.0f32.to_bits();
    // triangle 0 valid: i=1, j=2 -> byte0 = 1 | (2 << 2)
    words[15] = 1u32 | (2u32 << 2);

    for (i, w) in words.iter().enumerate() {
        buf[64 + i * 4..64 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    buf
}

fn build_synthetic_rdna_instance_node(
    blas_guest_addr: u64,
    instance_id: u32,
    instance_mask: u8,
) -> [u8; 128] {
    let mut dwords = [0u32; 32];
    let id_matrix: [f32; 12] = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    ];
    for (i, val) in id_matrix.iter().enumerate() {
        dwords[i] = val.to_bits();
    }
    dwords[12] = (instance_id & 0x00FF_FFFF) | ((instance_mask as u32) << 24);
    dwords[13] = 0;
    dwords[14] = 1 << 30;
    let addr_shifted = blas_guest_addr >> 8;
    dwords[15] = (addr_shifted & 0xFFFF_FFFF) as u32;
    dwords[16] = (addr_shifted >> 32) as u32;

    let mut out = [0u8; 128];
    for (i, w) in dwords.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn build_synthetic_rdna_tlas(instances: &[[u8; 128]]) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + instances.len() * 128];
    let header = build_synthetic_rdna_blas_header(0x0002, 1, instances.len() as u32);
    buf[0..64].copy_from_slice(&header);
    for (idx, inst) in instances.iter().enumerate() {
        let off = 64 + idx * 128;
        buf[off..off + 128].copy_from_slice(inst);
    }
    buf
}

#[test]
fn dxr_initial_tlas_is_none_and_stats_line_format() {
    let _ = SLOT_TLAS;
    let ctx = match DxrTestContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(512 * 1024 * 1024),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    assert_eq!(engine.current_tlas_gpu_va(), None);
    assert_eq!(engine.current_tlas_instance_count(), 0);

    let line = engine.format_stats_line();
    assert!(line.contains("dxr:"), "stats line missing 'dxr:': {line}");
    assert!(
        line.contains("blas=0"),
        "stats line missing 'blas=0': {line}"
    );
    assert!(line.contains("vram="), "stats line missing 'vram=': {line}");
    assert!(
        line.contains("rebar="),
        "stats line missing 'rebar=': {line}"
    );
}

#[test]
fn dxr_ingest_packed_and_tlas_headers_skip_gracefully() {
    let ctx = match DxrTestContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(512 * 1024 * 1024),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    // Packed RDNA2 BLAS header (marks = 0x8100) -> Ok(None), vram_used_bytes == 0
    let packed_hdr = build_synthetic_rdna_blas_header(0x8100, 1, 1);
    let res_packed = engine
        .ingest_rdna_blas(&ctx.list, 0x10_0000, &packed_hdr, false, 1)
        .expect("packed header must skip gracefully");
    assert!(res_packed.is_none());
    assert_eq!(engine.stats().vram_used_bytes, 0);

    // TLAS header (marks = 0x0000) passed to ingest_rdna_blas -> Ok(None)
    let tlas_hdr = build_synthetic_rdna_blas_header(0x0000, 1, 1);
    let res_tlas_as_blas = engine
        .ingest_rdna_blas(&ctx.list, 0x20_0000, &tlas_hdr, false, 1)
        .expect("tlas header in ingest_rdna_blas must skip gracefully");
    assert!(res_tlas_as_blas.is_none());
    assert_eq!(engine.stats().vram_used_bytes, 0);
}

#[test]
fn dxr_ingest_rdna_blas_and_tlas_end_to_end_on_gpu() {
    let mut ctx = match DxrTestContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(512 * 1024 * 1024),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    let known_guest_addr = 0x1000_0000u64;
    let unknown_guest_addr = 0x9000_0000u64;
    let blas_buf = build_synthetic_rdna_blas_1tri();

    let blas = engine
        .ingest_rdna_blas(&ctx.list, known_guest_addr, &blas_buf, false, 1)
        .expect("ingest_rdna_blas")
        .expect("expected Some(BlasHandle)");
    assert_eq!(blas.host_gpu_va % 256, 0);

    let inst_known = build_synthetic_rdna_instance_node(known_guest_addr, 42, 0xFF);
    let inst_unknown = build_synthetic_rdna_instance_node(unknown_guest_addr, 99, 0xFF);
    let tlas_buf = build_synthetic_rdna_tlas(&[inst_known, inst_unknown]);

    let tlas = engine
        .ingest_rdna_tlas(&ctx.list, &tlas_buf, true)
        .expect("ingest_rdna_tlas")
        .expect("expected Some(TlasHandle)");

    assert_eq!(engine.current_tlas_gpu_va(), Some(tlas.host_gpu_va));
    assert_eq!(engine.current_tlas_instance_count(), 1);

    ctx.execute_and_wait();
}

#[test]
fn dxr_ingest_tlas_all_unknown_preserves_previous_tlas() {
    let mut ctx = match DxrTestContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(512 * 1024 * 1024),
        memory_topology::supports_gpu_upload_heap(),
    )
    .expect("DxrHostEngine::new");

    let known_guest_addr = 0x2000_0000u64;
    let blas_buf = build_synthetic_rdna_blas_1tri();
    engine
        .ingest_rdna_blas(&ctx.list, known_guest_addr, &blas_buf, false, 1)
        .expect("ingest_rdna_blas")
        .expect("Some(BlasHandle)");

    let inst_known = build_synthetic_rdna_instance_node(known_guest_addr, 1, 0xFF);
    let tlas_buf = build_synthetic_rdna_tlas(&[inst_known]);
    let prev_tlas = engine
        .ingest_rdna_tlas(&ctx.list, &tlas_buf, true)
        .expect("ingest_rdna_tlas")
        .expect("Some(TlasHandle)");
    let prev_va = prev_tlas.host_gpu_va;
    assert_eq!(engine.current_tlas_gpu_va(), Some(prev_va));

    let inst_unknown = build_synthetic_rdna_instance_node(0xDEAD_0000u64, 2, 0xFF);
    let unknown_tlas_buf = build_synthetic_rdna_tlas(&[inst_unknown]);
    let res = engine
        .ingest_rdna_tlas(&ctx.list, &unknown_tlas_buf, true)
        .expect("all-unknown TLAS must not error");
    assert!(res.is_none());
    assert_eq!(engine.current_tlas_gpu_va(), Some(prev_va));
    assert_eq!(engine.current_tlas_instance_count(), 1);

    ctx.execute_and_wait();
}

#[test]
fn dxr_ingest_respects_vram_budget_exceeded() {
    let ctx = match DxrTestContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU available");
            return;
        }
    };

    let mut engine = DxrHostEngine::new(
        &ctx.device,
        default_test_config(128),
        false,
    )
    .expect("DxrHostEngine::new");

    let blas_buf = build_synthetic_rdna_blas_1tri();
    let err = engine
        .ingest_rdna_blas(&ctx.list, 0x3000_0000u64, &blas_buf, false, 1)
        .unwrap_err();
    match err {
        DxrError::BudgetExceeded { .. } => {}
        other => panic!("Expected DxrError::BudgetExceeded, got {:?}", other),
    }
    assert!(engine.stats().budget_rejections >= 1);
}
