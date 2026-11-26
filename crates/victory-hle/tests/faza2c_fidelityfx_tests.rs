#![cfg(windows)]

use victory_hle::modules::fidelityfx::{map_ffx_state_to_d3d12, replaces_when};

#[test]
fn test_fidelityfx_replaces_when() {
    // 1. replaces_when(false, "amd_fidelityfx_loader_xbox.dll") == false
    assert!(!replaces_when(false, "amd_fidelityfx_loader_xbox.dll"));
    assert!(!replaces_when(false, "AMD_FIDELITYFX_UPSCALER_XBOX.DLL"));
    assert!(!replaces_when(false, "amd_fidelityfx_framegeneration_xbox.dll"));

    // 2. replaces_when(true, "amd_fidelityfx_loader_xbox.dll") == true
    assert!(replaces_when(true, "amd_fidelityfx_loader_xbox.dll"));

    // 3. replaces_when(true, "AMD_FIDELITYFX_UPSCALER_XBOX.DLL") == true (case-insensitive)
    assert!(replaces_when(true, "AMD_FIDELITYFX_UPSCALER_XBOX.DLL"));
    assert!(replaces_when(true, "amd_fidelityfx_upscaler_xbox.dll"));

    // 4. replaces_when(true, "amd_fidelityfx_framegeneration_xbox.dll") == true
    assert!(replaces_when(true, "amd_fidelityfx_framegeneration_xbox.dll"));
    assert!(replaces_when(true, "AMD_FIDELITYFX_FRAMEGENERATION_XBOX.DLL"));

    // 5. replaces_when(true, "amd_fidelityfx_upscaler_dx12.dll") == false (PC DLL nie jest przechwytywany!)
    assert!(!replaces_when(true, "amd_fidelityfx_upscaler_dx12.dll"));

    // 6. replaces_when(true, "kernel32.dll") == false
    assert!(!replaces_when(true, "kernel32.dll"));
    assert!(!replaces_when(true, "d3d12.dll"));
}

#[test]
fn test_map_ffx_state_to_d3d12_single_bits() {
    // 0 -> 0
    assert_eq!(map_ffx_state_to_d3d12(0), 0);
    // 1 << 0 -> 0x8
    assert_eq!(map_ffx_state_to_d3d12(1 << 0), 0x8);
    // 1 << 1 -> 0x40
    assert_eq!(map_ffx_state_to_d3d12(1 << 1), 0x40);
    // 1 << 2 -> 0x80
    assert_eq!(map_ffx_state_to_d3d12(1 << 2), 0x80);
    // 1 << 3 -> 0x800
    assert_eq!(map_ffx_state_to_d3d12(1 << 3), 0x800);
    // 1 << 4 -> 0x400
    assert_eq!(map_ffx_state_to_d3d12(1 << 4), 0x400);
    // 1 << 5 -> 0x200
    assert_eq!(map_ffx_state_to_d3d12(1 << 5), 0x200);
    // 1 << 7 -> 0x4
    assert_eq!(map_ffx_state_to_d3d12(1 << 7), 0x4);
}

#[test]
fn test_map_ffx_state_to_d3d12_combinations_and_unknown_bits() {
    // (1 << 1) | (1 << 2) -> 0xC0 (0x40 | 0x80)
    assert_eq!(map_ffx_state_to_d3d12((1 << 1) | (1 << 2)), 0xC0);

    // (1 << 3) | (1 << 1) -> 0x840 (0x800 | 0x40)
    assert_eq!(map_ffx_state_to_d3d12((1 << 3) | (1 << 1)), 0x840);

    // Nieznane bity ignorowane
    assert_eq!(map_ffx_state_to_d3d12(1 << 6), 0);
    assert_eq!(map_ffx_state_to_d3d12(1 << 8), 0);
    assert_eq!(map_ffx_state_to_d3d12(0x8000_0000), 0);

    // Kombinacja znanych i nieznanych
    assert_eq!(map_ffx_state_to_d3d12((1 << 0) | (1 << 6) | (1 << 7)), 0x8 | 0x4);
}
