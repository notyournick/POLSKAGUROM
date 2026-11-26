#![cfg(windows)]

use std::mem::size_of;
use std::path::Path;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;

use victory_gpu::dxr::accel::DxrHostEngine;
use victory_gpu::dxr::rdna_bvh::{
    decode_triangle_node, decode_triangle_vertex_order, extract_blas_triangles,
    extract_tlas_instances, parse_instance_node, to_d3d12_instance_desc, DxrDecodeError,
    RdnaBvhHeader, RdnaInstanceNode,
};
use victory_gpu::dxr::{align_up, DxrConfig, DxrError, DxrVramBudget};
use victory_gpu::memory_topology::{self, RaytracingTier};

// ===========================================================================
// Grupa 1: victory_gpu::memory_topology — klasyfikacja RaytracingTier
// ===========================================================================

#[test]
fn test_classify_raytracing_tier() {
    let t0 = memory_topology::classify_raytracing_tier(0);
    assert_eq!(t0, RaytracingTier::NotSupported);
    assert_eq!(t0.as_str(), "NotSupported");
    assert!(!t0.supports_ray_query());

    let t10 = memory_topology::classify_raytracing_tier(10);
    assert_eq!(t10, RaytracingTier::Tier1_0);
    assert_eq!(t10.as_str(), "Tier_1_0");
    assert!(!t10.supports_ray_query());

    let t11 = memory_topology::classify_raytracing_tier(11);
    assert_eq!(t11, RaytracingTier::Tier1_1);
    assert_eq!(t11.as_str(), "Tier_1_1");
    assert!(t11.supports_ray_query());

    let t99 = memory_topology::classify_raytracing_tier(99);
    assert_eq!(t99, RaytracingTier::Tier1_1);
    assert_eq!(t99.as_str(), "Tier_1_1");
    assert!(t99.supports_ray_query());

    let t_neg = memory_topology::classify_raytracing_tier(-1);
    assert_eq!(t_neg, RaytracingTier::NotSupported);
    assert_eq!(t_neg.as_str(), "NotSupported");
    assert!(!t_neg.supports_ray_query());

    // Dodatkowe wartości brzegowe
    assert_eq!(
        memory_topology::classify_raytracing_tier(9),
        RaytracingTier::NotSupported
    );
    assert_eq!(
        memory_topology::classify_raytracing_tier(12),
        RaytracingTier::Tier1_1
    );
}

// ===========================================================================
// Grupa 2: victory_gpu::dxr — DxrConfig, align_up, DxrVramBudget
// ===========================================================================

#[test]
fn test_dxr_config_defaults_and_parsing() {
    let def = DxrConfig::default();
    assert!(!def.enabled);
    assert_eq!(def.vram_budget_bytes, 512 * 1024 * 1024);
    assert!(def.use_rebar);
    assert_eq!(def.max_proceed_steps, 1024);

    let empty_lookup = DxrConfig::from_lookup(|_| None);
    assert_eq!(empty_lookup, def);

    // Włączenie VICTORY_DXR_HW = "1", "TRUE", "on", "yes" -> enabled == true
    for val in ["1", "TRUE", "true", "on", "ON", "yes", "YES"] {
        let cfg = DxrConfig::from_lookup(|k| {
            if k == "VICTORY_DXR_HW" {
                Some(val.to_string())
            } else {
                None
            }
        });
        assert!(cfg.enabled, "Expected enabled for {:?}", val);
    }

    // "0", "false", "", "off", "no" -> enabled == false
    for val in ["0", "false", "FALSE", "", "off", "no", "random"] {
        let cfg = DxrConfig::from_lookup(|k| {
            if k == "VICTORY_DXR_HW" {
                Some(val.to_string())
            } else {
                None
            }
        });
        assert!(!cfg.enabled, "Expected disabled for {:?}", val);
    }

    // Clamp VICTORY_DXR_VRAM_MB: "1" -> 64 MiB, "99999" -> 2048 MiB, "256" -> 256 MiB, "garbage" -> 512 MiB
    let cfg_min = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_VRAM_MB" {
            Some("1".to_string())
        } else {
            None
        }
    });
    assert_eq!(cfg_min.vram_budget_bytes, 64 * 1024 * 1024);

    let cfg_max = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_VRAM_MB" {
            Some("99999".to_string())
        } else {
            None
        }
    });
    assert_eq!(cfg_max.vram_budget_bytes, 2048 * 1024 * 1024);

    let cfg_256 = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_VRAM_MB" {
            Some("256".to_string())
        } else {
            None
        }
    });
    assert_eq!(cfg_256.vram_budget_bytes, 256 * 1024 * 1024);

    let cfg_garbage = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_VRAM_MB" {
            Some("garbage".to_string())
        } else {
            None
        }
    });
    assert_eq!(cfg_garbage.vram_budget_bytes, 512 * 1024 * 1024);

    // VICTORY_DXR_REBAR: "0", "false", "off", "no" -> false; "1", brak -> true
    for val in ["0", "false", "FALSE", "off", "OFF", "no", "NO"] {
        let cfg = DxrConfig::from_lookup(|k| {
            if k == "VICTORY_DXR_REBAR" {
                Some(val.to_string())
            } else {
                None
            }
        });
        assert!(!cfg.use_rebar, "Expected use_rebar false for {:?}", val);
    }
    let cfg_rebar_on = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_REBAR" {
            Some("1".to_string())
        } else {
            None
        }
    });
    assert!(cfg_rebar_on.use_rebar);

    // Clamp VICTORY_DXR_MAX_PROCEED: "0" -> 1, "999999" -> 65536, "2048" -> 2048
    let cfg_proc_min = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_MAX_PROCEED" {
            Some("0".to_string())
        } else {
            None
        }
    });
    assert_eq!(cfg_proc_min.max_proceed_steps, 1);

    let cfg_proc_max = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_MAX_PROCEED" {
            Some("999999".to_string())
        } else {
            None
        }
    });
    assert_eq!(cfg_proc_max.max_proceed_steps, 65536);

    let cfg_proc_2048 = DxrConfig::from_lookup(|k| {
        if k == "VICTORY_DXR_MAX_PROCEED" {
            Some("2048".to_string())
        } else {
            None
        }
    });
    assert_eq!(cfg_proc_2048.max_proceed_steps, 2048);
}

#[test]
fn test_align_up_edge_cases() {
    assert_eq!(align_up(0, 256), 0);
    assert_eq!(align_up(1, 256), 256);
    assert_eq!(align_up(256, 256), 256);
    assert_eq!(align_up(257, 256), 512);
    assert_eq!(align_up(17, 16), 32);
    assert_eq!(align_up(42, 0), 42);
    assert_eq!(align_up(42, 1), 42);
}

#[test]
fn test_dxr_vram_budget_limits_and_concurrency() {
    let budget = DxrVramBudget::new(1000);
    assert_eq!(budget.limit_bytes(), 1000);
    assert_eq!(budget.used_bytes(), 0);
    assert_eq!(budget.peak_bytes(), 0);

    // Rezerwacja w limicie (try_reserve) aktualizuje used_bytes() i peak_bytes()
    budget.try_reserve(400).expect("reserve 400");
    assert_eq!(budget.used_bytes(), 400);
    assert_eq!(budget.peak_bytes(), 400);

    budget.try_reserve(300).expect("reserve 300");
    assert_eq!(budget.used_bytes(), 700);
    assert_eq!(budget.peak_bytes(), 700);

    // Rezerwacja ponad limit zwraca Err(DxrError::BudgetExceeded { .. }) bez zmiany used_bytes()
    let err = budget.try_reserve(301).unwrap_err();
    match err {
        DxrError::BudgetExceeded {
            requested,
            used,
            limit,
        } => {
            assert_eq!(requested, 301);
            assert_eq!(used, 700);
            assert_eq!(limit, 1000);
        }
        other => panic!("Expected BudgetExceeded, got {:?}", other),
    }
    assert_eq!(budget.used_bytes(), 700);

    // release zmniejsza used_bytes(), nie obniża peak_bytes()
    budget.release(200);
    assert_eq!(budget.used_bytes(), 500);
    assert_eq!(budget.peak_bytes(), 700);

    // nadmiarowe release saturuje do 0 (bez underflow!)
    budget.release(999_999);
    assert_eq!(budget.used_bytes(), 0);
    assert_eq!(budget.peak_bytes(), 700);

    // Test wielowątkowy (std::thread::scope, 4 wątki x 500 reserve/release) -> końcowe used_bytes() == 0
    let threaded_budget = DxrVramBudget::new(100_000);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..500 {
                    threaded_budget
                        .try_reserve(50)
                        .expect("reserve 50 in thread");
                    threaded_budget.release(50);
                }
            });
        }
    });
    assert_eq!(threaded_budget.used_bytes(), 0);
    assert!(threaded_budget.peak_bytes() > 0);
}

// ===========================================================================
// Grupa 3: victory_gpu::dxr::rdna_bvh — dekoder RDNA2 BVH
// ===========================================================================

#[test]
fn test_rdna_header_parse_valid_and_invalid() {
    // Poprawny 64-bajtowy nagłówek BLAS (version = 6, marks = 0x8002, node_count = 10, element_count = 4, leaf_offset = 64)
    let mut buf = vec![0u8; 64];
    let dword0 = 6u32 | (0x8002u32 << 16);
    buf[0..4].copy_from_slice(&dword0.to_le_bytes());
    buf[4..8].copy_from_slice(&10u32.to_le_bytes()); // node_count = 10
    buf[8..12].copy_from_slice(&0u32.to_le_bytes());
    buf[12..16].copy_from_slice(&4u32.to_le_bytes()); // element_count = 4
    buf[52..56].copy_from_slice(&64u32.to_le_bytes()); // leaf_offset = 64 (dword 13)

    let header = RdnaBvhHeader::parse(&buf).expect("valid header parse");
    assert_eq!(header.version, 6);
    assert_eq!(header.marks, 0x8002);
    assert_eq!(header.node_count, 10);
    assert_eq!(header.element_count, 4);
    assert_eq!(header.leaf_offset, 64);
    assert!(header.is_bottom_level());
    assert!(header.is_rehydrated());
    assert!(!header.is_packed());
    assert_eq!(header.total_bytes(), Ok(11 * 64));

    // Spakowany nagłówek (marks = 0x8100) -> is_packed() == true
    let dword0_packed = 6u32 | (0x8100u32 << 16);
    let mut buf_packed = buf.clone();
    buf_packed[0..4].copy_from_slice(&dword0_packed.to_le_bytes());
    let h_packed = RdnaBvhHeader::parse(&buf_packed).expect("packed header");
    assert!(h_packed.is_packed());

    // Nagłówek TLAS (marks = 0x0002) -> is_bottom_level() == false
    let dword0_tlas = 6u32 | (0x0002u32 << 16);
    let mut buf_tlas = buf.clone();
    buf_tlas[0..4].copy_from_slice(&dword0_tlas.to_le_bytes());
    let h_tlas = RdnaBvhHeader::parse(&buf_tlas).expect("tlas header");
    assert!(!h_tlas.is_bottom_level());

    // Zbyt krótki bufor (< 64 B) -> Err(DxrDecodeError::BufferTooShort { .. })
    let err_short = RdnaBvhHeader::parse(&buf[..63]).unwrap_err();
    match err_short {
        DxrDecodeError::BufferTooShort { expected, actual } => {
            assert_eq!(expected, 64);
            assert_eq!(actual, 63);
        }
        other => panic!("Expected BufferTooShort, got {:?}", other),
    }

    // Błędna wersja (version = 5) -> Err(DxrDecodeError::UnsupportedVersion(5))
    let dword0_v5 = 5u32 | (0x8002u32 << 16);
    let mut buf_v5 = buf.clone();
    buf_v5[0..4].copy_from_slice(&dword0_v5.to_le_bytes());
    assert_eq!(
        RdnaBvhHeader::parse(&buf_v5).unwrap_err(),
        DxrDecodeError::UnsupportedVersion(5)
    );

    // node_count = 0 -> Err(DxrDecodeError::ZeroNodes)
    let mut buf_zero = buf.clone();
    buf_zero[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        RdnaBvhHeader::parse(&buf_zero).unwrap_err(),
        DxrDecodeError::ZeroNodes
    );

    // node_count = u32::MAX -> total_bytes() nie panikuje (zwraca Err(DxrDecodeError::SizeOverflow) na 32-bit lub poprawną wartość, bez paniki!)
    let mut buf_max = buf.clone();
    buf_max[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    if let Ok(h_max) = RdnaBvhHeader::parse(&buf_max) {
        let _ = h_max.total_bytes(); // zero panik
    }
}

#[test]
fn test_decode_triangle_node_permutations() {
    let v: [[f32; 3]; 5] = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
        [10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0],
    ];

    let mut words = [0u32; 16];
    for (i, vert) in v.iter().enumerate() {
        words[3 * i] = vert[0].to_bits();
        words[3 * i + 1] = vert[1].to_bits();
        words[3 * i + 2] = vert[2].to_bits();
    }

    // words[15]:
    // k = 0: i = 1, j = 2 -> first = 0 -> [v0, v1, v2] -> byte0 = 1 | (2 << 2) = 9
    // k = 1: i = 2, j = 0 -> first = 1 -> TRIANGLE_VERTICES[1]=[1, 3, 2] -> [v3, v2, v1] -> byte1 = 2 | (0 << 2) = 2
    // k = 2: i = 0, j = 1 -> byte2 = 0 | (1 << 2) = 4
    // k = 3: i = 1, j = 2 -> byte3 = 1 | (2 << 2) = 9
    let byte0 = 1u32 | (2u32 << 2);
    let byte1 = 2u32 | (0u32 << 2);
    let byte2 = 0u32 | (1u32 << 2);
    let byte3 = 1u32 | (2u32 << 2);
    words[15] = byte0 | (byte1 << 8) | (byte2 << 16) | (byte3 << 24);

    let order0 = decode_triangle_vertex_order(&words, 0);
    assert_eq!(order0, [v[0], v[1], v[2]]);

    let order1 = decode_triangle_vertex_order(&words, 1);
    assert_eq!(order1, [v[3], v[2], v[1]]);

    let order2 = decode_triangle_vertex_order(&words, 2);
    assert_eq!(order2, [v[4], v[2], v[3]]);

    let order3 = decode_triangle_vertex_order(&words, 3);
    assert_eq!(order3, [v[2], v[4], v[0]]);

    // Sprawdź wszystkie 4 trójkąty przez decode_triangle_node
    let decoded = decode_triangle_node(&words, 0x0F, 64);
    assert_eq!(decoded.len(), 4);
    assert_eq!(decoded[0].vertices, order0);
    assert_eq!(decoded[1].vertices, order1);
    assert_eq!(decoded[2].vertices, order2);
    assert_eq!(decoded[3].vertices, order3);

    // Malformed words[15] = 0xFFFF_FFFF (zero panik!)
    let mut malformed_words = words;
    malformed_words[15] = 0xFFFF_FFFF;
    for k in 0..=3 {
        let _ = decode_triangle_vertex_order(&malformed_words, k);
    }
    let _ = decode_triangle_node(&malformed_words, 0x0F, 64);
}

#[test]
fn test_extract_blas_triangles_bounds_safety() {
    // Poprawny syntetyczny bufor BLAS (header 64 B + 2 węzły trójkątów po 64 B = 192 B)
    let mut buf = vec![0u8; 192];
    let dword0 = 6u32 | (0x8002u32 << 16);
    buf[0..4].copy_from_slice(&dword0.to_le_bytes()); // version = 6, marks = 0x8002
    buf[4..8].copy_from_slice(&2u32.to_le_bytes()); // node_count = 2
    buf[12..16].copy_from_slice(&2u32.to_le_bytes()); // element_count = 2
    buf[52..56].copy_from_slice(&64u32.to_le_bytes()); // leaf_offset = 64

    // Node 0 na bajtach 64..128
    let mut node0_words = [0u32; 16];
    node0_words[0] = 1.0f32.to_bits();
    node0_words[15] = 1u32 | (2u32 << 2);
    for (i, w) in node0_words.iter().enumerate() {
        buf[64 + i * 4..64 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    // Node 1 na bajtach 128..192
    let mut node1_words = [0u32; 16];
    node1_words[0] = 2.0f32.to_bits();
    node1_words[15] = 1u32 | (2u32 << 2);
    for (i, w) in node1_words.iter().enumerate() {
        buf[128 + i * 4..128 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    let extracted = extract_blas_triangles(&buf).expect("extract valid BLAS");
    assert_eq!(extracted.header.version, 6);
    assert!(!extracted.triangles.is_empty());

    // Uszkodzony leaf_offset = 10 (< 64) -> Err(DxrDecodeError::InvalidOffset { .. })
    let mut buf_bad_offset = buf.clone();
    buf_bad_offset[52..56].copy_from_slice(&10u32.to_le_bytes());
    match extract_blas_triangles(&buf_bad_offset).unwrap_err() {
        DxrDecodeError::InvalidOffset { offset, len } => {
            assert_eq!(offset, 10);
            assert_eq!(len, 192);
        }
        other => panic!("Expected InvalidOffset, got {:?}", other),
    }

    // Uszkodzony leaf_offset = 99999 -> Err(DxrDecodeError::InvalidOffset { .. })
    let mut buf_oob_offset = buf.clone();
    buf_oob_offset[52..56].copy_from_slice(&99999u32.to_le_bytes());
    match extract_blas_triangles(&buf_oob_offset).unwrap_err() {
        DxrDecodeError::InvalidOffset { offset, len } => {
            assert_eq!(offset, 99999);
            assert_eq!(len, 192);
        }
        other => panic!("Expected InvalidOffset, got {:?}", other),
    }
}

#[test]
fn test_rdna_instance_node_and_d3d12_conversion() {
    let mut buf = vec![0u8; 128];
    let mut dwords = [0u32; 32];

    let id_matrix: [f32; 12] = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    ];
    for (i, val) in id_matrix.iter().enumerate() {
        dwords[i] = val.to_bits();
    }

    dwords[12] = 0x12_3456 | (0xA5u32 << 24);
    dwords[13] = 0x05;
    dwords[14] = (1 << 30) | 7;
    dwords[15] = 0x0010_0000;
    dwords[16] = 0x02; // 40-bit BLAS address: ((0x02 << 32) | 0x0010_0000) << 8 = 0x0200_1000_0000
    let expected_blas_va = ((0x02u64 << 32) | 0x0010_0000u64) << 8;

    for (i, w) in dwords.iter().enumerate() {
        buf[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    let inst = parse_instance_node(&buf).expect("parse_instance_node");
    assert_eq!(inst.transform, id_matrix);
    assert_eq!(inst.instance_id, 0x12_3456);
    assert_eq!(inst.instance_mask, 0xA5);
    assert_eq!(inst.flags, 0x05);
    assert_eq!(inst.root_ptr, (1 << 30) | 7);
    assert!(inst.is_static);
    assert_eq!(inst.blas_gpu_addr, expected_blas_va);

    // to_d3d12_instance_desc(&inst, 0x1000) -> sprawdź size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() == 64, Transform, _bitfield1, _bitfield2, AccelerationStructure
    assert_eq!(size_of::<D3D12_RAYTRACING_INSTANCE_DESC>(), 64);
    let desc = to_d3d12_instance_desc(&inst, 0x1000).expect("to_d3d12_instance_desc");
    assert_eq!(desc.Transform, id_matrix);
    assert_eq!(desc._bitfield1, 0x12_3456 | (0xA5u32 << 24));
    assert_eq!(desc._bitfield2, 0x05u32 << 24);
    assert_eq!(desc.AccelerationStructure, 0x1000);

    // Nie-wyrównany adres to_d3d12_instance_desc(&inst, 0x1004) oraz 0 -> Err(DxrDecodeError::InvalidAlignment { .. })
    match to_d3d12_instance_desc(&inst, 0x1004).unwrap_err() {
        DxrDecodeError::InvalidAlignment { address, required } => {
            assert_eq!(address, 0x1004);
            assert_eq!(required, 256);
        }
        other => panic!("Expected InvalidAlignment, got {:?}", other),
    }
    match to_d3d12_instance_desc(&inst, 0).unwrap_err() {
        DxrDecodeError::InvalidAlignment { address, required } => {
            assert_eq!(address, 0);
            assert_eq!(required, 256);
        }
        other => panic!("Expected InvalidAlignment for 0, got {:?}", other),
    }

    // extract_tlas_instances dla poprawnego TLAS (header + 2 instancje) i uciętego bufora (Err(BufferTooShort))
    let mut tlas_buf = vec![0u8; 64 + 2 * 128]; // 320 B
    let dword0_tlas = 6u32 | (0x0002u32 << 16);
    tlas_buf[0..4].copy_from_slice(&dword0_tlas.to_le_bytes());
    tlas_buf[4..8].copy_from_slice(&1u32.to_le_bytes()); // node_count = 1
    tlas_buf[12..16].copy_from_slice(&2u32.to_le_bytes()); // element_count = 2
    tlas_buf[52..56].copy_from_slice(&64u32.to_le_bytes()); // leaf_offset = 64
    tlas_buf[64..64 + 128].copy_from_slice(&buf);
    tlas_buf[64 + 128..64 + 256].copy_from_slice(&buf);

    let instances = extract_tlas_instances(&tlas_buf).expect("extract_tlas_instances");
    assert_eq!(instances.len(), 2);
    assert_eq!(instances[0], inst);
    assert_eq!(instances[1], inst);

    // Ucięty bufor
    match extract_tlas_instances(&tlas_buf[..200]).unwrap_err() {
        DxrDecodeError::BufferTooShort { expected, actual } => {
            assert_eq!(expected, 320);
            assert_eq!(actual, 200);
        }
        other => panic!("Expected BufferTooShort, got {:?}", other),
    }
}

// ===========================================================================
// Grupa 4: Integracja GPU DXR 1.1 (DxrHostEngine) na prawdziwym D3D12 Device
// ===========================================================================

struct DxrTestContext {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_value: u64,
}

impl DxrTestContext {
    fn wait_gpu(&mut self) {
        self.fence_value += 1;
        let target = self.fence_value;
        unsafe {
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
        }
    }
}

fn create_dxr_test_device() -> Option<DxrTestContext> {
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
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .ok()?;

        Some(DxrTestContext {
            device,
            queue,
            allocator,
            list,
            fence,
            fence_value: 0,
        })
    }
}

#[test]
fn test_dxr_host_engine_blas_tlas_roundtrip_on_gpu() {
    let mut ctx = match create_dxr_test_device() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU");
            return;
        }
    };

    let cfg = DxrConfig {
        enabled: true,
        vram_budget_bytes: 512 * 1024 * 1024,
        use_rebar: true,
        max_proceed_steps: 1024,
    };
    let gpu_upload_supported = memory_topology::supports_gpu_upload_heap();
    let mut engine =
        DxrHostEngine::new(&ctx.device, cfg, gpu_upload_supported).expect("engine creation");

    // query_blas_prebuild(3, 0, true) -> result_bytes > 0 && result_bytes % 256 == 0, scratch_bytes > 0
    let pre = engine.query_blas_prebuild(3, 0, true).expect("prebuild sizes");
    assert!(pre.result_bytes > 0);
    assert_eq!(pre.result_bytes % 256, 0);
    assert!(pre.scratch_bytes > 0);

    // query_blas_prebuild(2, 0, false) -> Err(DxrError::InvalidGeometry(_))
    match engine.query_blas_prebuild(2, 0, false).unwrap_err() {
        DxrError::InvalidGeometry(_) => {}
        other => panic!("Expected InvalidGeometry, got {:?}", other),
    }

    // Dekoduje 1 trójkąt przez decode_triangle_node
    let mut words = [0u32; 16];
    words[0] = 0.0f32.to_bits();
    words[1] = 0.0f32.to_bits();
    words[2] = 0.0f32.to_bits();

    words[3] = 1.0f32.to_bits();
    words[4] = 0.0f32.to_bits();
    words[5] = 0.0f32.to_bits();

    words[6] = 0.0f32.to_bits();
    words[7] = 1.0f32.to_bits();
    words[8] = 0.0f32.to_bits();

    words[15] = 1u32 | (2u32 << 2); // k=0 valid
    let decoded = decode_triangle_node(&words, 0x1, 0);
    assert_eq!(decoded.len(), 1);
    let tri_verts: Vec<[f32; 3]> = decoded[0].vertices.to_vec();

    // woła record_build_blas(..., guest_addr = 0x1_0000, allow_update = true, is_opaque = true, frame_index = 1)
    let blas = engine
        .record_build_blas(&ctx.list, 0x1_0000, &tri_verts, true, true, 1)
        .expect("record_build_blas");
    assert_eq!(blas.guest_addr, 0x1_0000);
    assert_eq!(blas.host_gpu_va % 256, 0);
    assert!(!blas.was_refit);
    assert_eq!(blas.triangle_count, 1);

    // Tworzy D3D12_RAYTRACING_INSTANCE_DESC przez to_d3d12_instance_desc
    let inst_node = RdnaInstanceNode {
        transform: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ],
        instance_id: 1,
        instance_mask: 0xFF,
        flags: 0,
        root_ptr: 0,
        is_static: true,
        blas_gpu_addr: 0x1_0000,
    };
    let desc =
        to_d3d12_instance_desc(&inst_node, blas.host_gpu_va).expect("to_d3d12_instance_desc");

    // woła record_build_tlas(..., &[inst], true) -> TlasHandle z host_gpu_va % 256 == 0
    let tlas = engine
        .record_build_tlas(&ctx.list, &[desc], true)
        .expect("record_build_tlas");
    assert_eq!(tlas.host_gpu_va % 256, 0);
    assert!(!tlas.was_refit);
    assert_eq!(tlas.instance_count, 1);

    // Zamyka listę, wykonuje na kolejce GPU i czeka na ID3D12Fence
    unsafe {
        ctx.list.Close().expect("list close");
        ctx.queue
            .ExecuteCommandLists(&[Some(ctx.list.cast().expect("cast to command list"))]);
    }
    ctx.wait_gpu();

    // Tworzy 1-elementowy D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV i woła write_tlas_srv(tlas.host_gpu_va, handle) -> Ok(())
    let srv_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("CreateDescriptorHeap")
    };
    let srv_handle = unsafe { srv_heap.GetCPUDescriptorHandleForHeapStart() };
    engine
        .write_tlas_srv(tlas.host_gpu_va, srv_handle)
        .expect("write_tlas_srv");

    // Resetuje listę, woła ponownie record_build_blas dla tego samego guest_addr z przesuniętym trójkątem
    unsafe {
        ctx.allocator.Reset().expect("allocator reset");
        ctx.list.Reset(&ctx.allocator, None).expect("list reset");
    }
    let moved_tri: Vec<[f32; 3]> = tri_verts
        .iter()
        .map(|v| [v[0] + 0.1, v[1] + 0.1, v[2]])
        .collect();
    let blas_refit = engine
        .record_build_blas(&ctx.list, 0x1_0000, &moved_tri, true, true, 2)
        .expect("record_build_blas refit");
    assert!(blas_refit.was_refit);
    assert_eq!(engine.stats().blas_refits, 1);

    unsafe {
        ctx.list.Close().expect("list close after refit");
        ctx.queue
            .ExecuteCommandLists(&[Some(ctx.list.cast().expect("cast to command list"))]);
    }
    ctx.wait_gpu();

    // Woła evict_blas(0x1_0000) -> zwraca true, stats().blas_count == 0, vram_used_bytes spada!
    let vram_before = engine.stats().vram_used_bytes;
    assert!(vram_before > 0);
    assert!(engine.evict_blas(0x1_0000));
    assert_eq!(engine.stats().blas_count, 0);
    assert!(engine.stats().vram_used_bytes < vram_before);
    assert_eq!(engine.lookup_blas(0x1_0000), None);
}

#[test]
fn test_dxr_host_engine_budget_enforcement() {
    let mut ctx = match create_dxr_test_device() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no DXR 1.1 GPU");
            return;
        }
    };

    let cfg = DxrConfig {
        enabled: true,
        vram_budget_bytes: 64, // celowo mniejszy niż jakikolwiek BLAS
        use_rebar: true,
        max_proceed_steps: 1024,
    };
    let mut engine = DxrHostEngine::new(&ctx.device, cfg, false).expect("engine creation");

    let verts = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let res = engine.record_build_blas(&ctx.list, 0x2_0000, &verts, false, true, 1);
    match res {
        Err(DxrError::BudgetExceeded {
            requested,
            used,
            limit,
        }) => {
            assert!(requested > 64);
            assert_eq!(used, 0);
            assert_eq!(limit, 64);
        }
        other => panic!("Expected BudgetExceeded, got {:?}", other),
    }

    assert_eq!(engine.stats().budget_rejections, 1);
    assert_eq!(engine.stats().blas_count, 0);
    assert_eq!(engine.stats().vram_used_bytes, 0);
}

// ===========================================================================
// Grupa 5: Regresja tools/Measure-HostAllocations.ps1
// ===========================================================================

#[test]
fn test_measure_host_allocations_script_no_pid_collision() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let script_path = Path::new(&manifest_dir).join("../../tools/Measure-HostAllocations.ps1");
    let content = std::fs::read_to_string(&script_path)
        .unwrap_or_else(|e| panic!("Failed to read {:?}: {}", script_path, e));

    assert!(
        content.contains("[int]$TargetPid"),
        "Measure-HostAllocations.ps1 must declare [int]$TargetPid"
    );
    assert!(
        !content.contains("[int]$Pid"),
        "Measure-HostAllocations.ps1 must NOT declare [int]$Pid (collision with built-in $PID)"
    );
}
