#![cfg(windows)]

//! Niezależne testy kontraktowe i regresyjne Fazy 2 (`faza2_tests`).
//!
//! Zgodne z zamrożonym kontraktem Fazy 2 (Baton-Pass):
//! 1. Kontrakt 3-Tier Non-UMA (`crate::shadow`).
//! 2. Gap Coalescing dla `Tier2Upload` (`crate::shadow`).
//! 3. Budżet `send.rs` (`crate::host::send`) i `land.rs` (`crate::land`).
//! 4. Descriptor sync & Fingerprint Cache (`crate::descriptor`, `crate::descriptor::host`).
//! 5. Heap rescan & texture budget (`crate::draw`).
//! 6. Batching `WAIT_RESIDENT` (`crate::host`) i bramka Fazy 2 (`crate::residency`).

use std::sync::Mutex;

use crate::descriptor::host::{descriptor_fingerprint, null_template_on};
use crate::descriptor::{coalesce_sync_done, parse_sync_early_ms};
use crate::draw::{parse_heap_round, parse_heap_tex_budget};
use crate::host::send::parse_send_own_mb;
use crate::host::{parse_async_bury, parse_merge_card_before, parse_wait_resident_batch};
use crate::land::parse_land_skip;
use crate::residency::phase2_cpu_prep_gate_pass;
use crate::shadow::{
    classify_non_uma_range, clear_non_uma_ranges, coalesce_upload_ranges, merge_dirty_runs_local,
    parse_take_parallel_kb, parse_take_part_kb, parse_upload_gap, register_non_uma_range,
    unregister_non_uma_range, BufferTier, RangeTag,
};

/// Mutex synchronizujący dostęp do współdzielonego globalnego rejestru Non-UMA
/// w testach wielowątkowych `cargo test`.
static NON_UMA_TEST_MUTEX: Mutex<()> = Mutex::new(());

// =========================================================================
// 1. Kontrakt 3-Tier Non-UMA (`crate::shadow`)
// =========================================================================

#[test]
fn test_non_uma_empty_registry_defaults() {
    let _guard = NON_UMA_TEST_MUTEX.lock().unwrap();
    clear_non_uma_ranges();

    // Brak wpisów w rejestrze:
    // has_gpu_writes == false -> Tier2Upload
    // has_gpu_writes == true  -> Tier3Coherent
    assert_eq!(
        classify_non_uma_range(0x1000, 1024, false),
        BufferTier::Tier2Upload
    );
    assert_eq!(
        classify_non_uma_range(0x1000, 1024, true),
        BufferTier::Tier3Coherent
    );

    assert_eq!(
        classify_non_uma_range(0, 4096, false),
        BufferTier::Tier2Upload
    );
    assert_eq!(
        classify_non_uma_range(0xDEAD_BEEF_0000, 65536, true),
        BufferTier::Tier3Coherent
    );

    clear_non_uma_ranges();
}

#[test]
fn test_non_uma_bvh_arena_gpu_private() {
    let _guard = NON_UMA_TEST_MUTEX.lock().unwrap();
    clear_non_uma_ranges();

    // Rejestracja areny BVH (Tier1GpuPrivate, BvhArena) na zakresie 0x10000..0x20000 (len 0x10000)
    register_non_uma_range(0x10000, 0x10000, BufferTier::Tier1GpuPrivate, RangeTag::BvhArena);

    // Klasyfikacja zakresu całkowicie w środku zwraca Tier1GpuPrivate nawet przy has_gpu_writes == true
    assert_eq!(
        classify_non_uma_range(0x12000, 0x1000, true),
        BufferTier::Tier1GpuPrivate
    );
    assert_eq!(
        classify_non_uma_range(0x12000, 0x1000, false),
        BufferTier::Tier1GpuPrivate
    );

    // Dokładne dopasowanie granic areny
    assert_eq!(
        classify_non_uma_range(0x10000, 0x10000, true),
        BufferTier::Tier1GpuPrivate
    );

    // Częściowe nakładanie się: start przed areną, koniec w środku
    assert_eq!(
        classify_non_uma_range(0xF000, 0x2000, true),
        BufferTier::Tier1GpuPrivate
    );

    // Częściowe nakładanie się: start w środku, koniec za areną
    assert_eq!(
        classify_non_uma_range(0x1F000, 0x2000, true),
        BufferTier::Tier1GpuPrivate
    );

    // Całkowite objęcie areny przez badany zakres
    assert_eq!(
        classify_non_uma_range(0x8000, 0x20000, true),
        BufferTier::Tier1GpuPrivate
    );

    // Zakres całkowicie poza zarejestrowaną areną (przed)
    assert_eq!(
        classify_non_uma_range(0x0000, 0x1000, false),
        BufferTier::Tier2Upload
    );
    // Zakres całkowicie poza zarejestrowaną areną (za)
    assert_eq!(
        classify_non_uma_range(0x30000, 0x1000, true),
        BufferTier::Tier3Coherent
    );

    clear_non_uma_ranges();
}

#[test]
fn test_non_uma_critical_priority_readback_wins() {
    let _guard = NON_UMA_TEST_MUTEX.lock().unwrap();
    clear_non_uma_ranges();

    // KRYTYCZNY PRIORYTET BEZPIECZEŃSTWA (fizyka wody / indirect / BVH sizes):
    // Gdy zakres nakłada się jednocześnie na BvhArena (Tier1GpuPrivate) ORAZ ReadbackRequired (Tier3Coherent)
    // -> ZAWSZE wygrywa Tier3Coherent!
    register_non_uma_range(0x10000, 0x10000, BufferTier::Tier1GpuPrivate, RangeTag::BvhArena);
    register_non_uma_range(0x18000, 0x10000, BufferTier::Tier3Coherent, RangeTag::ReadbackRequired);

    // Zakres nakładający się na oba (np. 0x18000..0x19000 jest w obu)
    assert_eq!(
        classify_non_uma_range(0x18000, 0x1000, false),
        BufferTier::Tier3Coherent
    );
    assert_eq!(
        classify_non_uma_range(0x18000, 0x1000, true),
        BufferTier::Tier3Coherent
    );

    // Zakres rozciągający się od czystej areny BVH aż po obszar readback
    assert_eq!(
        classify_non_uma_range(0x12000, 0x10000, false),
        BufferTier::Tier3Coherent
    );
    assert_eq!(
        classify_non_uma_range(0x12000, 0x10000, true),
        BufferTier::Tier3Coherent
    );

    // Zakres wyłącznie w obszarze BVH arena (przed nakładaniem z ReadbackRequired)
    assert_eq!(
        classify_non_uma_range(0x11000, 0x2000, true),
        BufferTier::Tier1GpuPrivate
    );

    // Zakres wyłącznie w obszarze ReadbackRequired (za BVH arena)
    assert_eq!(
        classify_non_uma_range(0x22000, 0x2000, false),
        BufferTier::Tier3Coherent
    );

    clear_non_uma_ranges();
}

#[test]
fn test_non_uma_zero_len_handling() {
    let _guard = NON_UMA_TEST_MUTEX.lock().unwrap();
    clear_non_uma_ranges();

    // len == 0 w register_non_uma_range jest ignorowane (no-op)
    register_non_uma_range(0x5000, 0, BufferTier::Tier1GpuPrivate, RangeTag::BvhArena);

    // Zakres 0x5000..0x6000 nie powinien być dopasowany do areny
    assert_eq!(
        classify_non_uma_range(0x5000, 1024, false),
        BufferTier::Tier2Upload
    );
    assert_eq!(
        classify_non_uma_range(0x5000, 1024, true),
        BufferTier::Tier3Coherent
    );

    // Zarejestrujmy poprawny zakres
    register_non_uma_range(0x10000, 0x1000, BufferTier::Tier1GpuPrivate, RangeTag::BvhArena);

    // len == 0 w classify_non_uma_range nie dopasowuje zakresów
    assert_eq!(
        classify_non_uma_range(0x10000, 0, false),
        BufferTier::Tier2Upload
    );
    assert_eq!(
        classify_non_uma_range(0x10000, 0, true),
        BufferTier::Tier3Coherent
    );

    clear_non_uma_ranges();
}

#[test]
fn test_non_uma_unregister_and_overwrite() {
    let _guard = NON_UMA_TEST_MUTEX.lock().unwrap();
    clear_non_uma_ranges();

    // Rejestracja początkowa
    register_non_uma_range(0x20000, 0x1000, BufferTier::Tier1GpuPrivate, RangeTag::BvhArena);
    assert_eq!(
        classify_non_uma_range(0x20000, 0x1000, true),
        BufferTier::Tier1GpuPrivate
    );

    // Nadpisanie tym samym start aktualizuje tier/tag
    register_non_uma_range(0x20000, 0x2000, BufferTier::Tier3Coherent, RangeTag::ReadbackRequired);
    assert_eq!(
        classify_non_uma_range(0x20000, 0x1000, false),
        BufferTier::Tier3Coherent
    );

    // Wyrejestrowanie (unregister_non_uma_range) przywraca domyślną klasyfikację
    unregister_non_uma_range(0x20000);
    assert_eq!(
        classify_non_uma_range(0x20000, 0x1000, false),
        BufferTier::Tier2Upload
    );
    assert_eq!(
        classify_non_uma_range(0x20000, 0x1000, true),
        BufferTier::Tier3Coherent
    );

    clear_non_uma_ranges();
}

#[test]
fn test_non_uma_overflow_safety() {
    let _guard = NON_UMA_TEST_MUTEX.lock().unwrap();
    clear_non_uma_ranges();

    // start = u64::MAX - 16, len = 1024 nie panikuje
    let start = u64::MAX - 16;
    let len = 1024;
    register_non_uma_range(start, len, BufferTier::Tier1GpuPrivate, RangeTag::Generic);

    let tier = classify_non_uma_range(start, len, false);
    assert!(tier == BufferTier::Tier1GpuPrivate || tier == BufferTier::Tier2Upload);

    unregister_non_uma_range(start);
    clear_non_uma_ranges();
}

// =========================================================================
// 2. Gap Coalescing dla `Tier2Upload` (`crate::shadow`)
// =========================================================================

#[test]
fn test_parse_upload_gap_contract() {
    assert_eq!(parse_upload_gap(None), 256);
    assert_eq!(parse_upload_gap(Some("")), 256);
    assert_eq!(parse_upload_gap(Some("abc")), 256);
    assert_eq!(parse_upload_gap(Some("0")), 0);
    assert_eq!(parse_upload_gap(Some("128")), 128);
    assert_eq!(parse_upload_gap(Some(" 512 ")), 512);
    assert_eq!(parse_upload_gap(Some("99999")), 4096);
}

#[test]
fn test_coalesce_upload_ranges_contract() {
    // Pusta lista -> pusta lista
    assert_eq!(coalesce_upload_ranges(vec![], 256), vec![]);

    // Zdegenerowane zakresy (10, 10), (30, 20) -> odrzucone
    assert_eq!(
        coalesce_upload_ranges(vec![(10, 10), (30, 20)], 256),
        vec![]
    );

    // Pojedynczy poprawny zakres z degeneratem
    assert_eq!(
        coalesce_upload_ranges(vec![(5, 5), (10, 50), (60, 40)], 256),
        vec![(10, 50)]
    );

    // Zakresy nieposortowane i nachodzące na siebie -> poprawnie złączone
    assert_eq!(
        coalesce_upload_ranges(vec![(100, 200), (50, 120)], 256),
        vec![(50, 200)]
    );

    // Dokładna granica luki:
    // [(0, 64), (320, 400)] z max_gap = 256 -> [(0, 400)] (luka = 320 - 64 = 256 <= 256)
    assert_eq!(
        coalesce_upload_ranges(vec![(0, 64), (320, 400)], 256),
        vec![(0, 400)]
    );

    // [(0, 64), (321, 400)] z max_gap = 256 -> [(0, 64), (321, 400)] (luka = 321 - 64 = 257 > 256)
    assert_eq!(
        coalesce_upload_ranges(vec![(0, 64), (321, 400)], 256),
        vec![(0, 64), (321, 400)]
    );

    // max_gap = 0: łączy wyłącznie stykające się lub nakładające się zakresy
    assert_eq!(
        coalesce_upload_ranges(vec![(0, 64), (64, 128)], 0),
        vec![(0, 128)]
    );
    assert_eq!(
        coalesce_upload_ranges(vec![(0, 64), (65, 128)], 0),
        vec![(0, 64), (65, 128)]
    );
    assert_eq!(
        coalesce_upload_ranges(vec![(0, 64), (32, 96)], 0),
        vec![(0, 96)]
    );

    // Overflow safety: max_gap = usize::MAX nie panikuje
    assert_eq!(
        coalesce_upload_ranges(vec![(0, 64), (1000, 2000)], usize::MAX),
        vec![(0, 2000)]
    );

    let max_sub_100 = usize::MAX - 100;
    let max_sub_50 = usize::MAX - 50;
    let max_sub_40 = usize::MAX - 40;
    let max_sub_10 = usize::MAX - 10;
    let res = coalesce_upload_ranges(
        vec![(max_sub_100, max_sub_50), (max_sub_40, max_sub_10)],
        usize::MAX,
    );
    assert_eq!(res, vec![(max_sub_100, max_sub_10)]);
}

// =========================================================================
// 3. Budżet `send.rs` i `land.rs`
// =========================================================================

#[test]
fn test_parse_send_own_mb_contract() {
    // Domyślne wartości przy braku zmiennej środowiskowej
    assert_eq!(parse_send_own_mb(None, false), 256);
    assert_eq!(parse_send_own_mb(None, true), 256);

    // Clamp on_card == false (zakres 64..=768, default 256)
    assert_eq!(parse_send_own_mb(Some("16"), false), 64);
    assert_eq!(parse_send_own_mb(Some("512"), false), 512);
    assert_eq!(parse_send_own_mb(Some("2048"), false), 768);
    assert_eq!(parse_send_own_mb(Some("bad"), false), 256);

    // Clamp on_card == true (zakres 64..=512, default 256)
    assert_eq!(parse_send_own_mb(Some("16"), true), 64);
    assert_eq!(parse_send_own_mb(Some("1024"), true), 512);
    assert_eq!(parse_send_own_mb(Some("bad"), true), 256);
}

#[test]
fn test_parse_land_skip_contract() {
    assert_eq!(parse_land_skip(None), true);
    assert_eq!(parse_land_skip(Some("1")), true);
    assert_eq!(parse_land_skip(Some("")), true);
    assert_eq!(parse_land_skip(Some("0")), false);
    assert_eq!(parse_land_skip(Some(" 0 ")), false);
}

// =========================================================================
// 4. Descriptor sync & Fingerprint Cache (`crate::descriptor`, `crate::descriptor::host`)
// =========================================================================

#[test]
fn test_parse_sync_early_ms_contract() {
    assert_eq!(parse_sync_early_ms(None), Some(6));
    assert_eq!(parse_sync_early_ms(Some("0")), None);
    assert_eq!(parse_sync_early_ms(Some(" 0 ")), None);
    assert_eq!(parse_sync_early_ms(Some("1")), Some(1));
    assert_eq!(parse_sync_early_ms(Some("100")), Some(50));
    assert_eq!(parse_sync_early_ms(Some("invalid")), Some(6));
}

#[test]
fn test_descriptor_fingerprint_contract() {
    // Zawsze != 0 (nawet dla samych zer i false!)
    let fp_zero = descriptor_fingerprint(0, 0, 0, 0, 0, false);
    assert_ne!(fp_zero, 0);

    // Deterministyczne (dwa identyczne wywołania dają identyczny wynik)
    let fp1 = descriptor_fingerprint(1, 0x1000, 4, 64, 2, false);
    let fp2 = descriptor_fingerprint(1, 0x1000, 4, 64, 2, false);
    assert_eq!(fp1, fp2);

    // Wrażliwe na zmianę każdego pojedynczego z 6 parametrów:
    let base = descriptor_fingerprint(1, 0x1000, 4, 64, 2, false);

    // 1. Zmiana kind
    assert_ne!(
        descriptor_fingerprint(2, 0x1000, 4, 64, 2, false),
        base,
        "Fingerprint musi reagować na zmianę kind"
    );

    // 2. Zmiana resource_key
    assert_ne!(
        descriptor_fingerprint(1, 0x2000, 4, 64, 2, false),
        base,
        "Fingerprint musi reagować na zmianę resource_key"
    );

    // 3. Zmiana offset_or_format
    assert_ne!(
        descriptor_fingerprint(1, 0x1000, 8, 64, 2, false),
        base,
        "Fingerprint musi reagować na zmianę offset_or_format"
    );

    // 4. Zmiana size_or_stride
    assert_ne!(
        descriptor_fingerprint(1, 0x1000, 4, 128, 2, false),
        base,
        "Fingerprint musi reagować na zmianę size_or_stride"
    );

    // 5. Zmiana flags
    assert_ne!(
        descriptor_fingerprint(1, 0x1000, 4, 64, 3, false),
        base,
        "Fingerprint musi reagować na zmianę flags"
    );

    // 6. Zmiana has_twin
    assert_ne!(
        descriptor_fingerprint(1, 0x1000, 4, 64, 2, true),
        base,
        "Fingerprint musi reagować na zmianę has_twin"
    );
}

// =========================================================================
// 5. Heap rescan & texture budget (`crate::draw`)
// =========================================================================

#[test]
fn test_parse_heap_round_contract() {
    assert_eq!(parse_heap_round(None), 64);
    assert_eq!(parse_heap_round(Some("8")), 16);
    assert_eq!(parse_heap_round(Some("128")), 128);
    assert_eq!(parse_heap_round(Some("1000")), 256);
    assert_eq!(parse_heap_round(Some("nope")), 64);
}

#[test]
fn test_parse_heap_tex_budget_contract() {
    // baking == true ignoruje niższy limit i zawsze daje 65536
    assert_eq!(parse_heap_tex_budget(None, true), 65536);
    assert_eq!(parse_heap_tex_budget(Some("512"), true), 65536);

    // baking == false podlega clampowaniu (256..=16384, domyślnie 2048)
    assert_eq!(parse_heap_tex_budget(None, false), 2048);
    assert_eq!(parse_heap_tex_budget(Some("100"), false), 256);
    assert_eq!(parse_heap_tex_budget(Some("50000"), false), 16384);
    assert_eq!(parse_heap_tex_budget(Some("bad"), false), 2048);
}

// =========================================================================
// 6. Batching `WAIT_RESIDENT` i bramka Fazy 2
// =========================================================================

#[test]
fn test_parse_wait_resident_batch_contract() {
    assert_eq!(parse_wait_resident_batch(None), true);
    assert_eq!(parse_wait_resident_batch(Some("1")), true);
    assert_eq!(parse_wait_resident_batch(Some("0")), false);
    assert_eq!(parse_wait_resident_batch(Some(" 0 ")), false);
}

#[test]
fn test_phase2_cpu_prep_gate_pass_contract() {
    // Wartości spełniające bramkę (frame_time <= 15.0 ms, vram <= 12_650 MB, crashes == 0)
    assert_eq!(phase2_cpu_prep_gate_pass(15.0, 12_650, 0), true);
    assert_eq!(phase2_cpu_prep_gate_pass(14.9, 12_500, 0), true);
    assert_eq!(phase2_cpu_prep_gate_pass(10.0, 8_000, 0), true);

    // Granice negatywne:
    // 1. Czas klatki przekroczony (15.01 ms)
    assert_eq!(phase2_cpu_prep_gate_pass(15.01, 12_650, 0), false);

    // 2. VRAM przekroczony (12_651 MB)
    assert_eq!(phase2_cpu_prep_gate_pass(15.0, 12_651, 0), false);

    // 3. Wystąpienie crashy (crashes > 0)
    assert_eq!(phase2_cpu_prep_gate_pass(15.0, 12_650, 1), false);
    assert_eq!(phase2_cpu_prep_gate_pass(14.0, 10_000, 2), false);

    // 4. Wartości niefizyczne / specjalne f64
    assert_eq!(phase2_cpu_prep_gate_pass(f64::NAN, 12_650, 0), false);
    assert_eq!(phase2_cpu_prep_gate_pass(f64::INFINITY, 12_650, 0), false);
    assert_eq!(phase2_cpu_prep_gate_pass(f64::NEG_INFINITY, 12_650, 0), false);
    assert_eq!(phase2_cpu_prep_gate_pass(-0.1, 12_650, 0), false);
}

// =========================================================================
// 7. Kontrakt Fazy 2b
// =========================================================================

#[test]
fn test_parse_take_parallel_kb_contract() {
    assert_eq!(parse_take_parallel_kb(None), 256);
    assert_eq!(parse_take_parallel_kb(Some("")), 256);
    assert_eq!(parse_take_parallel_kb(Some("bad")), 256);
    assert_eq!(parse_take_parallel_kb(Some("16")), 64);
    assert_eq!(parse_take_parallel_kb(Some("512")), 512);
    assert_eq!(parse_take_parallel_kb(Some(" 1024 ")), 1024);
    assert_eq!(parse_take_parallel_kb(Some("99999")), 4096);
}

#[test]
fn test_parse_take_part_kb_contract() {
    assert_eq!(parse_take_part_kb(None), 64);
    assert_eq!(parse_take_part_kb(Some("")), 64);
    assert_eq!(parse_take_part_kb(Some("bad")), 64);
    assert_eq!(parse_take_part_kb(Some("4")), 16);
    assert_eq!(parse_take_part_kb(Some("128")), 128);
    assert_eq!(parse_take_part_kb(Some("2048")), 512);
}

#[test]
fn test_merge_dirty_runs_local_contract() {
    // Ignoruje zdegenerowane ((10, 10), (20, 15))
    let mut runs = Vec::new();
    merge_dirty_runs_local(&mut runs, 10, 10);
    assert_eq!(runs, vec![]);
    merge_dirty_runs_local(&mut runs, 20, 15);
    assert_eq!(runs, vec![]);

    // Scala stykające się ((0, 16) + (16, 32) -> [(0, 32)])
    let mut runs = vec![(0, 16)];
    merge_dirty_runs_local(&mut runs, 16, 32);
    assert_eq!(runs, vec![(0, 32)]);

    // Scala nakładające się ((10, 30) + (20, 45) -> [(10, 45)]; (10, 30) + (5, 15) -> [(5, 30)])
    let mut runs1 = vec![(10, 30)];
    merge_dirty_runs_local(&mut runs1, 20, 45);
    assert_eq!(runs1, vec![(10, 45)]);

    let mut runs2 = vec![(10, 30)];
    merge_dirty_runs_local(&mut runs2, 5, 15);
    assert_eq!(runs2, vec![(5, 30)]);

    // Zostawia rozłączne osobno ((0, 16) + (20, 32) -> [(0, 16), (20, 32)])
    let mut runs = vec![(0, 16)];
    merge_dirty_runs_local(&mut runs, 20, 32);
    assert_eq!(runs, vec![(0, 16), (20, 32)]);
}

#[test]
fn test_coalesce_sync_done_contract() {
    assert_eq!(coalesce_sync_done(0, 0), 0);
    assert_eq!(coalesce_sync_done(5, 8), 8);
    assert_eq!(coalesce_sync_done(8, 5), 8);
    assert_eq!(coalesce_sync_done(u64::MAX, 1), u64::MAX);
}

#[test]
fn test_null_template_on_contract() {
    // Domyślnie true (gdy zmienna VICTORY_NULL_TEMPLATE nie jest ustawiona na "0")
    assert_eq!(null_template_on(), true);
}

#[test]
fn test_parse_merge_card_before_contract() {
    assert_eq!(parse_merge_card_before(None), true);
    assert_eq!(parse_merge_card_before(Some("1")), true);
    assert_eq!(parse_merge_card_before(Some("")), true);
    assert_eq!(parse_merge_card_before(Some("0")), false);
    assert_eq!(parse_merge_card_before(Some(" 0 ")), false);
}

#[test]
fn test_parse_async_bury_contract() {
    assert_eq!(parse_async_bury(None), true);
    assert_eq!(parse_async_bury(Some("1")), true);
    assert_eq!(parse_async_bury(Some("")), true);
    assert_eq!(parse_async_bury(Some("0")), false);
    assert_eq!(parse_async_bury(Some(" 0 ")), false);
}
