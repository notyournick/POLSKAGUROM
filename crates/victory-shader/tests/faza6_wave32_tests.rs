use victory_shader::emit::{
    check_lds_budget, lower_program_for_host_wave, mask_lane_index, mbcnt_mask_for_lane,
    rdna2_permute_lane, validator, MAX_HOST_LDS_DWORDS,
};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::Container;

const S_ENDPGM: u32 = 0xBF81_0000;

/// Builds a synthetic Wave64 compute program of 64 threads (`[64, 1, 1]`) with
/// 4 root constants (`s0..s3`) and a descriptor table for a raw UAV at `s[8:11]`,
/// followed by `body` and `S_ENDPGM`.
fn build_wave64_cs(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);

    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn validate_dxbc_and_dxil(dxil: &[u8]) {
    assert!(dxil.len() >= 32, "lowered DXIL container too short");
    assert_eq!(&dxil[..4], b"DXBC", "expected DXBC magic");
    assert!(
        Container::parse(dxil).is_ok(),
        "lowered output must parse as a valid DXBC container"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = dxil.to_vec();
        v.validate(&mut copy)
            .expect("dxil.dll validation failed for lowered Wave32 shader");
    }
}

#[test]
fn rdna2_permute_lane_intra_half_rule() {
    // Wave64: low-half lane 0 with addr=128 (128 >> 2 = 32) stays in low half (0),
    // never crossing into high half (32).
    assert_eq!(rdna2_permute_lane(0, 128, 0, 64), 0);
    // Wave64: high-half lane 35 with addr=12 (12 >> 2 = 3) stays in high half (32 | 3 = 35).
    assert_eq!(rdna2_permute_lane(35, 12, 0, 64), 35);
    // Wrapping addr + offset stays within the console lane's half.
    assert_eq!(rdna2_permute_lane(5, 4, 8, 64), 3);
    assert_eq!(rdna2_permute_lane(32, 0xFFFF_FFFC, 8, 64), 33);
    assert_eq!(rdna2_permute_lane(10, 12, 128, 64), 3);
    // Wave32: masks to 5 bits (0..31).
    assert_eq!(rdna2_permute_lane(0, 128, 0, 32), 0);
    assert_eq!(rdna2_permute_lane(31, 12, 4, 32), 4);
}

#[test]
fn mask_lane_index_wave64_and_wave32() {
    assert_eq!(mask_lane_index(64, true), 0);
    assert_eq!(mask_lane_index(63, true), 63);
    assert_eq!(mask_lane_index(127, true), 63);
    assert_eq!(mask_lane_index(u32::MAX, true), 63);
    assert_eq!(mask_lane_index(33, false), 1);
    assert_eq!(mask_lane_index(31, false), 31);
    assert_eq!(mask_lane_index(32, false), 0);
    assert_eq!(mask_lane_index(0, true), 0);
}

#[test]
fn mbcnt_mask_for_lane_64bit_boundary() {
    // Low 32-bit mask (hi = false)
    assert_eq!(mbcnt_mask_for_lane(0, false), 0);
    assert_eq!(mbcnt_mask_for_lane(1, false), 1);
    assert_eq!(mbcnt_mask_for_lane(31, false), 0x7FFF_FFFF);
    assert_eq!(mbcnt_mask_for_lane(32, false), 0xFFFF_FFFF);
    assert_eq!(mbcnt_mask_for_lane(63, false), 0xFFFF_FFFF);

    // High 32-bit mask (hi = true)
    assert_eq!(mbcnt_mask_for_lane(0, true), 0);
    assert_eq!(mbcnt_mask_for_lane(31, true), 0);
    assert_eq!(mbcnt_mask_for_lane(32, true), 0);
    assert_eq!(mbcnt_mask_for_lane(33, true), 1);
    assert_eq!(mbcnt_mask_for_lane(63, true), 0x7FFF_FFFF);
}

#[test]
fn lds_budget_enforces_32kib_hard_limit() {
    assert_eq!(MAX_HOST_LDS_DWORDS, 8192);
    assert_eq!(check_lds_budget(8192, 0), Ok(8192));
    assert!(check_lds_budget(8192, 1).is_err());
    assert_eq!(check_lds_budget(8189, 3), Ok(8192));
    assert!(check_lds_budget(8189, 4).is_err());
    assert!(check_lds_budget(8193, 0).is_err());
    assert!(check_lds_budget(u32::MAX, 1).is_err());
}

#[test]
fn wave64_ds_bpermute_lowers_to_wave32_for_group_64() {
    // v_mov_b32 v2, 11
    // ds_bpermute_b32 v1, v0, v2
    // v_lshlrev_b32 v3, 2, v0
    // buffer_store_dword v1, v3, s[8:11], 0 offen
    let native = build_wave64_cs(&[
        0x7E04_028B,
        0xDACC_0000,
        0x0100_0200,
        0x3406_0082,
        0xE070_1000,
        0x8002_0103,
    ]);

    let (host_shader, wave) = lower_program_for_host_wave(&native, 32)
        .expect("ds_bpermute_b32 in 64-thread Wave64 group must lower for host Wave32");
    assert_ne!(wave, Some(64), "must not require Wave64 on Wave32 host");
    assert!(matches!(wave, Some(32) | None));
    validate_dxbc_and_dxil(&host_shader.dxil);
}

#[test]
fn wave64_v_writelane_under_exec_guard_lowers_to_wave32() {
    // v_mov_b32 v1, 7
    // v_cmp_gt_u32 vcc, s0, v0
    // s_and_saveexec_b64 s[12:13], vcc
    // v_writelane_b32 v1, 42, s0
    // s_mov_b64 exec, s[12:13]
    // v_lshlrev_b32 v3, 2, v0
    // buffer_store_dword v1, v3, s[8:11], 0 offen
    let native = build_wave64_cs(&[
        0x7E02_0287,
        0x7D88_0000,
        0xBE8C_246A,
        0xD761_0001,
        0x0000_00AA,
        0xBEFE_040C,
        0x3406_0082,
        0xE070_1000,
        0x8002_0103,
    ]);

    let (host_shader, wave) = lower_program_for_host_wave(&native, 32)
        .expect("v_writelane_b32 under EXEC guard must lower for host Wave32");
    assert_ne!(wave, Some(64), "must not require Wave64 on Wave32 host");
    assert!(matches!(wave, Some(32) | None));
    validate_dxbc_and_dxil(&host_shader.dxil);
}

#[test]
fn wave64_ds_permute_lowers_to_wave32_for_group_64() {
    // v_mov_b32 v2, 11
    // ds_permute_b32 v1, v0, v2
    // v_lshlrev_b32 v3, 2, v0
    // buffer_store_dword v1, v3, s[8:11], 0 offen
    let native = build_wave64_cs(&[
        0x7E04_028B,
        0xDAC8_0000,
        0x0100_0200,
        0x3406_0082,
        0xE070_1000,
        0x8002_0103,
    ]);

    let (host_shader, wave) = lower_program_for_host_wave(&native, 32)
        .expect("ds_permute_b32 in 64-thread Wave64 group must lower for host Wave32");
    assert_ne!(wave, Some(64), "must not require Wave64 on Wave32 host");
    assert!(matches!(wave, Some(32) | None));
    validate_dxbc_and_dxil(&host_shader.dxil);
}
