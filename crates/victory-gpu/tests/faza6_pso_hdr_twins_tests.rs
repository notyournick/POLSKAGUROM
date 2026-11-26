use victory_gpu::device::{classify_blob_magic, parse_slot_blob_refs, SlotBlobRef};
use victory_gpu::external::{
    depth_plane_srv_format, hdr_view_format, sanitize_hdr_pixel, HDR_DEFAULT_MAX,
};
use victory_gpu::pipeline::{
    format_drop_summary, is_valid_dxbc_bytecode, pso_heavy_concurrency_cap,
};

#[test]
fn slot_0x1c8_and_0x218_blob_ref_parser() {
    let words_1c8: [u64; 16] = [
        0x2376ec78040,
        0x904b186f4,
        0x184,
        0x904b18878,
        0xbc,
        0x948a27300,
        0x200,
        0x904b18934,
        0xd0,
        0x948a27500,
        0x200,
        0x904b18a04,
        0xb0,
        0,
        0,
        0,
    ];
    let refs_1c8: Vec<SlotBlobRef> = parse_slot_blob_refs(0x1c8, &words_1c8);
    assert_eq!(refs_1c8.len(), 6, "slot 0x1c8 should extract 6 blob refs");
    let expected_1c8 = [
        (0x904b186f4_u64, 0x184_u64),
        (0x904b18878, 0xbc),
        (0x948a27300, 0x200),
        (0x904b18934, 0xd0),
        (0x948a27500, 0x200),
        (0x904b18a04, 0xb0),
    ];
    for (r, (ptr, size)) in refs_1c8.iter().zip(expected_1c8.iter()) {
        assert_eq!(r.ptr, *ptr);
        assert_eq!(r.size, *size);
    }

    let words_218: [u64; 16] = [
        0x2376ec77830,
        0x904b147c0,
        0x1c,
        0x904b147dc,
        0x14,
        0x948a20000,
        0x180,
        0x904b147f0,
        0x118,
        0xdeadbeef_cafebabe,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let refs_218: Vec<SlotBlobRef> = parse_slot_blob_refs(0x218, &words_218);
    assert_eq!(refs_218.len(), 4, "slot 0x218 should extract 4 blob refs");
    let expected_218 = [
        (0x904b147c0_u64, 0x1c_u64),
        (0x904b147dc, 0x14),
        (0x948a20000, 0x180),
        (0x904b147f0, 0x118),
    ];
    for (r, (ptr, size)) in refs_218.iter().zip(expected_218.iter()) {
        assert_eq!(r.ptr, *ptr);
        assert_eq!(r.size, *size);
    }

    // Unknown slots must return empty.
    assert!(parse_slot_blob_refs(0x999, &words_1c8).is_empty());

    // Null/tiny pointers (< 0x10000) and invalid sizes (0 or > 64 MiB) must be rejected.
    let invalid_words: [u64; 9] = [
        0x2376ec78040,
        0x0,
        0x100,
        0xFFFF,
        0x100,
        0x904b186f4,
        0,
        0x904b186f4,
        (64 * 1024 * 1024) + 1,
    ];
    assert!(parse_slot_blob_refs(0x1c8, &invalid_words).is_empty());
}

#[test]
fn classify_blob_magic_dxbc_vs_raw() {
    assert_eq!(classify_blob_magic(b"DXBC\x01\x02"), (Some(*b"DXBC"), true));
    assert_eq!(
        classify_blob_magic(b"ACCC\x00\x00"),
        (Some(*b"ACCC"), false)
    );
    assert_eq!(classify_blob_magic(b"DX"), (None, false));
    assert_eq!(classify_blob_magic(b""), (None, false));
}

#[test]
fn dxbc_bytecode_validator_rejects_raw_and_truncated() {
    assert!(!is_valid_dxbc_bytecode(&[]));

    // Raw console/random 64 bytes without "DXBC"
    let raw = [0xAA_u8; 64];
    assert!(!is_valid_dxbc_bytecode(&raw));

    // "DXBC" shorter than 32 bytes
    let mut short = [0u8; 28];
    short[..4].copy_from_slice(b"DXBC");
    assert!(!is_valid_dxbc_bytecode(&short));

    // 32-byte "DXBC" header declaring total_size = 64 when slice is only 32 bytes
    let mut truncated = [0u8; 32];
    truncated[..4].copy_from_slice(b"DXBC");
    truncated[24..28].copy_from_slice(&64_u32.to_le_bytes());
    assert!(!is_valid_dxbc_bytecode(&truncated));

    // 32-byte "DXBC" header declaring total_size = 16 (< 32)
    let mut too_small_declared = [0u8; 32];
    too_small_declared[..4].copy_from_slice(b"DXBC");
    too_small_declared[24..28].copy_from_slice(&16_u32.to_le_bytes());
    assert!(!is_valid_dxbc_bytecode(&too_small_declared));

    // Valid 64-byte "DXBC" container header with total_size = 64 at offset 24..28
    let mut valid = [0u8; 64];
    valid[..4].copy_from_slice(b"DXBC");
    valid[24..28].copy_from_slice(&64_u32.to_le_bytes());
    assert!(is_valid_dxbc_bytecode(&valid));
}

#[test]
fn pso_heavy_concurrency_cap_matches_xcl_2088() {
    for cpus in 1..=7 {
        assert_eq!(pso_heavy_concurrency_cap(cpus), 1, "cpus={cpus}");
    }
    assert_eq!(pso_heavy_concurrency_cap(8), 2);
    assert_eq!(pso_heavy_concurrency_cap(16), 4);
    assert_eq!(pso_heavy_concurrency_cap(20), 5);
    assert_eq!(pso_heavy_concurrency_cap(24), 6);
    assert_eq!(pso_heavy_concurrency_cap(28), 7);
    assert_eq!(pso_heavy_concurrency_cap(32), 7);
    assert_eq!(pso_heavy_concurrency_cap(64), 7);
}

#[test]
fn drop_summary_orders_descending_with_deterministic_ties() {
    assert_eq!(format_drop_summary(&[], 10), "none");
    let counts = vec![
        ("zeta".to_string(), 5),
        ("alpha".to_string(), 10),
        ("beta".to_string(), 10),
        ("gamma".to_string(), 1),
    ];
    assert_eq!(format_drop_summary(&counts, 0), "none");

    let summary = format_drop_summary(&counts, 3);
    let pos_alpha = summary.find("alpha").expect("alpha present");
    let pos_beta = summary.find("beta").expect("beta present");
    let pos_zeta = summary.find("zeta").expect("zeta present");
    assert!(pos_alpha < pos_beta, "tie-break ascending by name: {summary}");
    assert!(pos_beta < pos_zeta, "descending by count: {summary}");
    assert!(
        !summary.contains("gamma"),
        "must truncate to limit=3: {summary}"
    );
}

#[test]
fn hdr_sanitize_pixel_eliminates_nan_inf_negative_and_overflow() {
    assert_eq!(HDR_DEFAULT_MAX, 65000.0);

    let non_finite = sanitize_hdr_pixel(
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        HDR_DEFAULT_MAX,
    );
    assert_eq!(non_finite, [0.0, 0.0, 0.0, 1.0]);

    let clamped = sanitize_hdr_pixel([-0.0, -42.5, 70000.0, -0.5], HDR_DEFAULT_MAX);
    assert_eq!(clamped, [0.0, 0.0, 65000.0, 0.0]);
    assert!(
        !clamped[0].is_sign_negative(),
        "-0.0 must be normalized to +0.0"
    );

    let preserved = sanitize_hdr_pixel([1.25, 100.0, 65000.0, 0.75], HDR_DEFAULT_MAX);
    assert_eq!(preserved, [1.25, 100.0, 65000.0, 0.75]);

    // Invalid max_hdr falls back to HDR_DEFAULT_MAX (65000.0).
    assert_eq!(
        sanitize_hdr_pixel([70000.0, 1.0, 2.0, 1.0], f32::NAN),
        [65000.0, 1.0, 2.0, 1.0]
    );
    assert_eq!(
        sanitize_hdr_pixel([70000.0, 1.0, 2.0, 1.0], -1.0),
        [65000.0, 1.0, 2.0, 1.0]
    );
}

#[test]
fn hdr_view_format_classification() {
    assert_eq!(hdr_view_format(10), Some((10, 65000.0)));
    assert_eq!(hdr_view_format(9), Some((10, 65000.0)));
    assert_eq!(hdr_view_format(26), Some((26, 65000.0)));
    assert_eq!(hdr_view_format(2), Some((2, 65000.0)));
    assert_eq!(hdr_view_format(1), Some((2, 65000.0)));
    assert_eq!(hdr_view_format(28), None); // R8G8B8A8_UNORM
    assert_eq!(hdr_view_format(45), None); // D24_UNORM_S8_UINT
}

#[test]
fn depth_plane_srv_format_never_uses_r32_float_on_r32g8x24() {
    // R32G8X24_TYPELESS (19) and D32_FLOAT_S8X24_UINT (20) -> R32_FLOAT_X8X24_TYPELESS (21), NEVER 41!
    assert_eq!(depth_plane_srv_format(19), Some(21));
    assert_eq!(depth_plane_srv_format(20), Some(21));
    // R24G8_TYPELESS (44) / D24_UNORM_S8_UINT (45) -> R24_UNORM_X8_TYPELESS (46)
    assert_eq!(depth_plane_srv_format(44), Some(46));
    assert_eq!(depth_plane_srv_format(45), Some(46));
    // R32_TYPELESS (39) / D32_FLOAT (40) -> R32_FLOAT (41)
    assert_eq!(depth_plane_srv_format(39), Some(41));
    assert_eq!(depth_plane_srv_format(40), Some(41));
    // R16_TYPELESS (53) / D16_UNORM (55) -> R16_UNORM (56)
    assert_eq!(depth_plane_srv_format(53), Some(56));
    assert_eq!(depth_plane_srv_format(55), Some(56));
    // R8G8B8A8_UNORM (28) -> None
    assert_eq!(depth_plane_srv_format(28), None);
}
