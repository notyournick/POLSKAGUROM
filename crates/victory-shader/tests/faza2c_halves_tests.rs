use victory_shader::emit::halves::{
    f16_to_f32_exact, f32_to_f16_rne, merge_half_word, pack_half_masks, resolve_dst_half,
    resolve_src_half, HalfDstPlan, HalfLane,
};

#[test]
fn test_resolve_src_half_opsel() {
    // opsel = 0, sdwa = None -> Low; opsel = 1 << k -> High (for k = 0, 1, 2, 3)
    for k in 0..=3 {
        assert_eq!(
            resolve_src_half(0, k, None),
            Ok(HalfLane::Low),
            "opsel=0, k={} should be Low",
            k
        );
        assert_eq!(
            resolve_src_half(1 << k, k, None),
            Ok(HalfLane::High),
            "opsel=1<<{}, k={} should be High",
            k,
            k
        );
        assert_eq!(
            resolve_src_half(!(1 << k), k, None),
            Ok(HalfLane::Low),
            "opsel=!(1<<{}), k={} should be Low",
            k,
            k
        );
    }
}

#[test]
fn test_resolve_src_half_sdwa() {
    // sdwa = Some(4) (WORD_0) forces Low even if opsel bit is 1
    assert_eq!(resolve_src_half(0xFF, 0, Some(4)), Ok(HalfLane::Low));
    assert_eq!(resolve_src_half(0x01, 0, Some(4)), Ok(HalfLane::Low));
    assert_eq!(resolve_src_half(0x02, 1, Some(4)), Ok(HalfLane::Low));

    // sdwa = Some(5) (WORD_1) forces High even if opsel bit is 0
    assert_eq!(resolve_src_half(0x00, 0, Some(5)), Ok(HalfLane::High));
    assert_eq!(resolve_src_half(0x00, 1, Some(5)), Ok(HalfLane::High));

    // sdwa = Some(6) (DWORD) respects opsel
    assert_eq!(resolve_src_half(0x00, 0, Some(6)), Ok(HalfLane::Low));
    assert_eq!(resolve_src_half(0x01, 0, Some(6)), Ok(HalfLane::High));
    assert_eq!(resolve_src_half(0x02, 1, Some(6)), Ok(HalfLane::High));
    assert_eq!(resolve_src_half(0x00, 1, Some(6)), Ok(HalfLane::Low));

    // sdwa = Some(0..=3) (byte select) or Some(7) -> Err
    for invalid in [0, 1, 2, 3, 7] {
        assert!(
            resolve_src_half(0, 0, Some(invalid)).is_err(),
            "sdwa {} should be Err",
            invalid
        );
    }
}

#[test]
fn test_resolve_src_half_invalid_src_index() {
    // src_index >= 4 -> Err
    assert!(resolve_src_half(0, 4, None).is_err());
    assert!(resolve_src_half(0, 5, None).is_err());
    assert!(resolve_src_half(0, 10, None).is_err());
}

#[test]
fn test_resolve_dst_half_and_masks_and_merge() {
    // Default GFX10 (opsel = 0, sdwa = None): Low, preserve_other = true
    let plan_low = resolve_dst_half(0, None).expect("default dst half");
    assert_eq!(
        plan_low,
        HalfDstPlan {
            lane: HalfLane::Low,
            preserve_other: true,
        }
    );
    let (keep_mask_low, shift_low) = pack_half_masks(plan_low);
    assert_eq!(keep_mask_low, 0xFFFF_0000);
    assert_eq!(shift_low, 0);

    // merge_half_word(0xDEAD_BEEF, 0x3C00, plan) == 0xDEAD_3C00 (upper 0xDEAD preserved!)
    assert_eq!(
        merge_half_word(0xDEAD_BEEF, 0x3C00, plan_low),
        0xDEAD_3C00
    );

    // opsel = 1 << 3, sdwa = None: High, preserve_other = true
    let plan_high = resolve_dst_half(1 << 3, None).expect("high dst half");
    assert_eq!(
        plan_high,
        HalfDstPlan {
            lane: HalfLane::High,
            preserve_other: true,
        }
    );
    let (keep_mask_high, shift_high) = pack_half_masks(plan_high);
    assert_eq!(keep_mask_high, 0x0000_FFFF);
    assert_eq!(shift_high, 16);

    // merge_half_word(0xDEAD_BEEF, 0x3C00, plan) == 0x3C00_BEEF (lower 0xBEEF preserved!)
    assert_eq!(
        merge_half_word(0xDEAD_BEEF, 0x3C00, plan_high),
        0x3C00_BEEF
    );

    // SDWA (4, 2) -> (Low, true)
    let sdwa_4_2 = resolve_dst_half(0, Some((4, 2))).expect("sdwa (4,2)");
    assert_eq!(
        sdwa_4_2,
        HalfDstPlan {
            lane: HalfLane::Low,
            preserve_other: true,
        }
    );

    // SDWA (5, 2) -> (High, true)
    let sdwa_5_2 = resolve_dst_half(0, Some((5, 2))).expect("sdwa (5,2)");
    assert_eq!(
        sdwa_5_2,
        HalfDstPlan {
            lane: HalfLane::High,
            preserve_other: true,
        }
    );

    // SDWA (4, 0) / (6, 0) -> (Low, false) (merge_half_word zeroes upper half)
    let sdwa_4_0 = resolve_dst_half(0, Some((4, 0))).expect("sdwa (4,0)");
    assert_eq!(
        sdwa_4_0,
        HalfDstPlan {
            lane: HalfLane::Low,
            preserve_other: false,
        }
    );
    let (keep_0, shift_0) = pack_half_masks(sdwa_4_0);
    assert_eq!(keep_0, 0);
    assert_eq!(shift_0, 0);
    assert_eq!(
        merge_half_word(0xDEAD_BEEF, 0x3C00, sdwa_4_0),
        0x0000_3C00
    );

    let sdwa_6_0 = resolve_dst_half(0, Some((6, 0))).expect("sdwa (6,0)");
    assert_eq!(
        sdwa_6_0,
        HalfDstPlan {
            lane: HalfLane::Low,
            preserve_other: false,
        }
    );
    assert_eq!(
        merge_half_word(0xDEAD_BEEF, 0x3C00, sdwa_6_0),
        0x0000_3C00
    );

    // SDWA (5, 0) -> (High, false) (merge_half_word zeroes lower half)
    let sdwa_5_0 = resolve_dst_half(0, Some((5, 0))).expect("sdwa (5,0)");
    assert_eq!(
        sdwa_5_0,
        HalfDstPlan {
            lane: HalfLane::High,
            preserve_other: false,
        }
    );
    let (keep_5_0, shift_5_0) = pack_half_masks(sdwa_5_0);
    assert_eq!(keep_5_0, 0);
    assert_eq!(shift_5_0, 16);
    assert_eq!(
        merge_half_word(0xDEAD_BEEF, 0x3C00, sdwa_5_0),
        0x3C00_0000
    );

    // Invalid SDWA dst (e.g. (0, 2)) -> Err
    assert!(resolve_dst_half(0, Some((0, 2))).is_err());
    assert!(resolve_dst_half(0, Some((1, 2))).is_err());
    assert!(resolve_dst_half(0, Some((2, 2))).is_err());
    assert!(resolve_dst_half(0, Some((3, 2))).is_err());
    assert!(resolve_dst_half(0, Some((7, 2))).is_err());
}

#[test]
fn test_f16_f32_zeros() {
    // +0.0 (0x0000)
    let p_zero = f16_to_f32_exact(0x0000);
    assert_eq!(p_zero, 0.0);
    assert!(p_zero.is_sign_positive());
    assert_eq!(f32_to_f16_rne(0.0), 0x0000);

    // -0.0 (0x8000)
    let n_zero = f16_to_f32_exact(0x8000);
    assert_eq!(n_zero, 0.0);
    assert!(n_zero.is_sign_negative());
    assert_eq!(f32_to_f16_rne(-0.0), 0x8000);
}

#[test]
fn test_f16_f32_normals_and_face_deformation_weights() {
    // 1.0 (0x3C00)
    assert_eq!(f16_to_f32_exact(0x3C00), 1.0);
    assert_eq!(f32_to_f16_rne(1.0), 0x3C00);

    // -1.0 (0xBC00)
    assert_eq!(f16_to_f32_exact(0xBC00), -1.0);
    assert_eq!(f32_to_f16_rne(-1.0), 0xBC00);

    // 0.5 (0x3800)
    assert_eq!(f16_to_f32_exact(0x3800), 0.5);
    assert_eq!(f32_to_f16_rne(0.5), 0x3800);

    // 0.25 (0x3400)
    assert_eq!(f16_to_f32_exact(0x3400), 0.25);
    assert_eq!(f32_to_f16_rne(0.25), 0x3400);

    // 65504.0 (0x7BFF max f16)
    assert_eq!(f16_to_f32_exact(0x7BFF), 65504.0);
    assert_eq!(f32_to_f16_rne(65504.0), 0x7BFF);
}

#[test]
fn test_f16_f32_subnormals() {
    // Smallest positive subnormal: 0x0001 = 2^-24
    let min_sub = f16_to_f32_exact(0x0001);
    let expected_min_sub = 2.0f32.powi(-24);
    assert_eq!(min_sub, expected_min_sub);
    assert_eq!(f32_to_f16_rne(expected_min_sub), 0x0001);

    // Largest subnormal: 0x03FF = (1023 / 1024) * 2^-14
    let max_sub = f16_to_f32_exact(0x03FF);
    let expected_max_sub = (1023.0 / 1024.0) * 2.0f32.powi(-14);
    assert_eq!(max_sub, expected_max_sub);
    assert_eq!(f32_to_f16_rne(expected_max_sub), 0x03FF);

    // Transition to min normal: 0x0400 = 2^-14
    let min_norm = f16_to_f32_exact(0x0400);
    let expected_min_norm = 2.0f32.powi(-14);
    assert_eq!(min_norm, expected_min_norm);
    assert_eq!(f32_to_f16_rne(expected_min_norm), 0x0400);

    // Tie-to-even on subnormal:
    // 2^-25 is exactly half of 2^-24. Between 0 (even) and 0x0001 (odd).
    // Ties to even (0x0000):
    let half_min_sub = 2.0f32.powi(-25);
    assert_eq!(f32_to_f16_rne(half_min_sub), 0x0000);

    // 2^-24 + 2^-25 is midway between 0x0001 (odd) and 0x0002 (even).
    // Ties to even (0x0002):
    let midway_1_2 = 2.0f32.powi(-24) + 2.0f32.powi(-25);
    assert_eq!(f32_to_f16_rne(midway_1_2), 0x0002);
}

#[test]
fn test_f16_f32_round_to_nearest_even() {
    // 1.0 is 0x3C00 (even last bit 0)
    // 0x3C01 is 1.0 + 2^-10 = 1.0009765625
    // Midpoint: 1.0 + 2^-11 = 1.00048828125
    let mid_0_1 = 1.0f32 + 2.0f32.powi(-11);
    assert_eq!(f32_to_f16_rne(mid_0_1), 0x3C00);

    // Midpoint between 0x3C01 (odd, 1.0 + 2^-10) and 0x3C02 (even, 1.0 + 2 * 2^-10)
    // Midpoint: 1.0 + 2^-10 + 2^-11 = 1.00146484375
    let mid_1_2 = 1.0f32 + 2.0f32.powi(-10) + 2.0f32.powi(-11);
    assert_eq!(f32_to_f16_rne(mid_1_2), 0x3C02);
}

#[test]
fn test_f16_f32_overflow_and_special() {
    // Overflow: 65520.0 -> +Inf (0x7C00)
    assert_eq!(f32_to_f16_rne(65520.0), 0x7C00);
    assert_eq!(f32_to_f16_rne(-65520.0), 0xFC00);

    // ±Inf
    assert_eq!(f32_to_f16_rne(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_rne(f32::NEG_INFINITY), 0xFC00);
    assert!(f16_to_f32_exact(0x7C00).is_infinite() && f16_to_f32_exact(0x7C00) > 0.0);
    assert!(f16_to_f32_exact(0xFC00).is_infinite() && f16_to_f32_exact(0xFC00) < 0.0);

    // NaN
    assert!(f16_to_f32_exact(0x7E00).is_nan());
    assert!(f16_to_f32_exact(0xFE00).is_nan());
    let nan_f16 = f32_to_f16_rne(f32::NAN);
    assert_eq!(nan_f16 & 0x7C00, 0x7C00, "NaN must have exponent bits set");
    assert_ne!(nan_f16 & 0x03FF, 0, "NaN must have non-zero mantissa");
}

#[test]
fn test_f16_f32_roundtrip_all_non_nan() {
    for h in 0u16..=0xFFFF {
        // Exponent == 0x1F and mantissa != 0 is NaN
        if (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0 {
            assert!(f16_to_f32_exact(h).is_nan());
            continue;
        }
        let f = f16_to_f32_exact(h);
        let back = f32_to_f16_rne(f);
        assert_eq!(back, h, "round-trip failed for 0x{:04X} (f32 = {:?})", h, f);
    }
}
