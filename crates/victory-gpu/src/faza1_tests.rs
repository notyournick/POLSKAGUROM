#![cfg(windows)]

use crate::host::vram_keep;
use crate::inplace;
use crate::land::parse_land_threads;
use crate::pool::{spares_for, staging_spare_limit};
use crate::residency::{
    decode_local_video_mem, select_evict_candidates, select_evict_candidates_safe,
    vram_pressure_action, EvictCandidate, SafeEvictCandidate, VramAction,
};
use crate::resource::{parse_room_percent, parse_targets_room_mb};
use crate::shadow::{default_card_limits_mb, parse_memory_card_mb, trim_snapshot_pool};
use crate::texture::staging_effective_idle_ms;

const KIB: usize = 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

// --- 1. Blokada VICTORY_INPLACE ---

#[test]
fn inplace_is_always_disabled() {
    assert_eq!(inplace::level(), 0);
    assert!(inplace::place_for(0x1000_0000, 4096, false).is_none());
    assert!(inplace::place_for(0x2000_0000, 65536, true).is_none());
}

// --- 2. Skalowanie wątków copybacku ---

#[test]
fn land_threads_scaling_and_clamping() {
    assert_eq!(parse_land_threads(None, 16), 4);
    assert_eq!(parse_land_threads(None, 4), 1);
    assert_eq!(parse_land_threads(None, 0), 1);
    assert_eq!(parse_land_threads(Some("6"), 16), 6);
    assert_eq!(parse_land_threads(Some("8"), 16), 8);
    assert_eq!(parse_land_threads(Some("0"), 16), 1);
    assert_eq!(parse_land_threads(Some("99"), 16), 16);
    assert_eq!(parse_land_threads(Some("not_a_number"), 16), 4);
}

// --- 3. Limity VRAM ---

#[test]
fn card_limits_scale_by_vram_budget() {
    assert_eq!(default_card_limits_mb(None), (16, 512));
    assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));
    assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 1024));
    assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
}

#[test]
fn targets_room_mb_defaults_and_clamps() {
    assert_eq!(parse_targets_room_mb(None), 3072);
    assert_eq!(parse_targets_room_mb(Some("2048")), 2048);
    assert_eq!(parse_targets_room_mb(Some("99999")), 8192);
    assert_eq!(parse_targets_room_mb(Some("invalid")), 3072);
}

// --- 4. Wzorzec #472 — pula snapshotów ---

#[test]
fn trim_snapshot_pool_empty() {
    let mut pool: Vec<Vec<u8>> = Vec::new();
    let gone = trim_snapshot_pool(&mut pool, 8, 256 * KIB);
    assert!(pool.is_empty());
    assert!(gone.is_empty());
}

#[test]
fn trim_snapshot_pool_zero_max_count_evicts_all() {
    let mut pool = vec![Vec::with_capacity(100 * KIB), Vec::with_capacity(200 * KIB)];
    let gone = trim_snapshot_pool(&mut pool, 0, 256 * KIB);
    assert!(pool.is_empty());
    assert_eq!(gone.len(), 2);
}

#[test]
fn trim_snapshot_pool_keeps_single_largest_above_rest_budget() {
    let mut pool = vec![Vec::with_capacity(300 * KIB)];
    let gone = trim_snapshot_pool(&mut pool, 8, 256 * KIB);
    assert_eq!(pool.len(), 1);
    assert_eq!(pool[0].capacity(), 300 * KIB);
    assert!(gone.is_empty());
}

#[test]
fn trim_snapshot_pool_enforces_rest_budget() {
    let mut pool = vec![
        Vec::with_capacity(300 * KIB),
        Vec::with_capacity(100 * KIB),
        Vec::with_capacity(100 * KIB),
        Vec::with_capacity(100 * KIB),
    ];
    let gone = trim_snapshot_pool(&mut pool, 8, 256 * KIB);
    assert_eq!(pool.len(), 3);
    assert_eq!(gone.len(), 1);
    assert_eq!(pool[0].capacity(), 300 * KIB);
    assert_eq!(pool[1].capacity(), 100 * KIB);
    assert_eq!(pool[2].capacity(), 100 * KIB);
    assert_eq!(gone[0].capacity(), 100 * KIB);
}

#[test]
fn trim_snapshot_pool_enforces_max_count() {
    let mut pool: Vec<Vec<u8>> = (0..20).map(|_| Vec::with_capacity(1 * KIB)).collect();
    let gone = trim_snapshot_pool(&mut pool, 8, 256 * KIB);
    assert_eq!(pool.len(), 8);
    assert_eq!(gone.len(), 12);
}

#[test]
fn trim_snapshot_pool_sorts_descending_and_keeps_largest() {
    let mut pool = vec![
        Vec::with_capacity(10 * KIB),
        Vec::with_capacity(300 * KIB),
        Vec::with_capacity(50 * KIB),
        Vec::with_capacity(100 * KIB),
        Vec::with_capacity(80 * KIB),
    ];
    let gone = trim_snapshot_pool(&mut pool, 3, 256 * KIB);
    let kept_caps: Vec<usize> = pool.iter().map(Vec::capacity).collect();
    let gone_caps: Vec<usize> = gone.iter().map(Vec::capacity).collect();
    assert_eq!(kept_caps, vec![300 * KIB, 100 * KIB, 80 * KIB]);
    assert_eq!(gone_caps.len(), 2);
    assert!(gone_caps.contains(&(50 * KIB)));
    assert!(gone_caps.contains(&(10 * KIB)));
}

// --- 5. Polityka rezydencji VRAM ---

#[test]
fn vram_pressure_action_thresholds_and_hysteresis() {
    assert_eq!(vram_pressure_action(0, 0, false), VramAction::Idle);
    assert_eq!(vram_pressure_action(10 * GIB, 0, true), VramAction::Idle);

    assert_eq!(vram_pressure_action(10 * GIB, 16 * GIB, false), VramAction::Idle);
    assert_eq!(vram_pressure_action(11_800 * MIB, 16 * GIB, false), VramAction::Idle);
    assert_eq!(vram_pressure_action(11_801 * MIB, 16 * GIB, false), VramAction::Evict);
    assert_eq!(vram_pressure_action(13 * GIB, 16 * GIB, false), VramAction::Evict);

    let budget = 1000 * MIB;
    assert_eq!(vram_pressure_action(770 * MIB, budget, false), VramAction::Idle);
    assert_eq!(vram_pressure_action(780 * MIB, budget, false), VramAction::Evict);
    assert_eq!(vram_pressure_action(720 * MIB, budget, true), VramAction::Evict);
    assert_eq!(vram_pressure_action(710 * MIB, budget, true), VramAction::Idle);

    assert_eq!(vram_pressure_action(11_100 * MIB, 16 * GIB, true), VramAction::Evict);
    assert_eq!(vram_pressure_action(11_000 * MIB, 16 * GIB, true), VramAction::Idle);
}

#[test]
fn select_evict_candidates_filters_and_orders_lru() {
    let entries = [
        EvictCandidate { id: 1, last_used_ms: 100, size_bytes: 500, evicted: true },
        EvictCandidate { id: 2, last_used_ms: 9000, size_bytes: 500, evicted: false },
        EvictCandidate { id: 3, last_used_ms: 500, size_bytes: 300, evicted: false },
        EvictCandidate { id: 4, last_used_ms: 500, size_bytes: 400, evicted: false },
        EvictCandidate { id: 5, last_used_ms: 1000, size_bytes: 600, evicted: false },
    ];

    // now_ms = 10000, min_idle_ms = 2000:
    // - id 1 skipped (evicted)
    // - id 2 skipped (10000 - 9000 = 1000 < 2000)
    // - remaining sorted by (last_used_ms, id): id 3 (500, 300B), id 4 (500, 400B), id 5 (1000, 600B)
    // target = 650B -> id 3 (300) + id 4 (400) = 700 >= 650
    let picked = select_evict_candidates(&entries, 10_000, 2000, 650);
    assert_eq!(picked, vec![3, 4]);

    let empty = select_evict_candidates(&entries, 10_000, 2000, 0);
    assert!(empty.is_empty());
}

// --- 6. Kontrakty Fazy 1b ---

#[test]
fn decode_local_video_mem_preserves_budget_usage_order() {
    assert_eq!(
        decode_local_video_mem([15_282 * MIB, 12_400 * MIB, 17_547 * MIB, 500 * MIB]),
        (12_400 * MIB, 15_282 * MIB)
    );
}

#[test]
fn select_evict_candidates_safe_skips_pinned_and_in_flight() {
    let entries = [
        SafeEvictCandidate {
            id: 1,
            last_used_ms: 100,
            size_bytes: 500,
            evicted: true,
            pinned: false,
            last_submission: 40,
        },
        SafeEvictCandidate {
            id: 2,
            last_used_ms: 200,
            size_bytes: 500,
            evicted: false,
            pinned: true,
            last_submission: 40,
        },
        SafeEvictCandidate {
            id: 3,
            last_used_ms: 300,
            size_bytes: 500,
            evicted: false,
            pinned: false,
            last_submission: 51,
        },
        SafeEvictCandidate {
            id: 4,
            last_used_ms: 9_000,
            size_bytes: 500,
            evicted: false,
            pinned: false,
            last_submission: 40,
        },
        SafeEvictCandidate {
            id: 5,
            last_used_ms: 500,
            size_bytes: 300,
            evicted: false,
            pinned: false,
            last_submission: 40,
        },
        SafeEvictCandidate {
            id: 6,
            last_used_ms: 1_000,
            size_bytes: 400,
            evicted: false,
            pinned: false,
            last_submission: 50,
        },
    ];

    // now_ms = 10_000, min_idle_ms = 2_000, finished_submission = 50:
    // - id 1 skipped (evicted == true)
    // - id 2 skipped (pinned == true)
    // - id 3 skipped (last_submission 51 > 50)
    // - id 4 skipped (10_000 - 9_000 = 1_000 < 2_000)
    // - remaining: id 5 (500ms, 300B), id 6 (1000ms, 400B)
    // target = 650B -> id 5 (300) + id 6 (400) = 700 >= 650
    let picked = select_evict_candidates_safe(&entries, 10_000, 2_000, 50, 650);
    assert_eq!(picked, vec![5, 6]);

    let empty = select_evict_candidates_safe(&entries, 10_000, 2_000, 50, 0);
    assert!(empty.is_empty());
}

#[test]
fn pool_spare_and_staging_limits_prevent_ram_bloat() {
    assert_eq!(spares_for(Some([100, 74, 0, 0]), true), 8);
    assert_eq!(spares_for(Some([100, 75, 0, 0]), true), 2);
    assert_eq!(spares_for(Some([100, 10, 0, 0]), false), 2);
    assert_eq!(staging_spare_limit(64, false, false), 4);
    assert_eq!(staging_spare_limit(8, false, false), 4);
    assert_eq!(staging_spare_limit(2, false, false), 2);
    assert_eq!(staging_spare_limit(8, true, false), 1);
    assert_eq!(staging_spare_limit(8, false, true), 0);
}

#[test]
fn vram_keep_enforces_16gb_budget_ceiling() {
    assert_eq!(vram_keep(100 * GIB, 75 * GIB), (30_000, u64::MAX));
    assert_eq!(vram_keep(100 * GIB, 80 * GIB), (5_000, 8 * GIB));
    assert_eq!(vram_keep(100 * GIB, 90 * GIB), (1_500, 18 * GIB));
    assert_eq!(vram_keep(16 * GIB, 11_700 * MIB), (30_000, u64::MAX));
    assert_eq!(vram_keep(16 * GIB, 12_000 * MIB), (5_000, 1_000 * MIB));
    assert_eq!(vram_keep(16 * GIB, 12_500 * MIB), (1_500, 1_500 * MIB));
    assert_eq!(vram_keep(0, 7), (5_000, u64::MAX));
}

#[test]
fn resource_room_percent_defaults_and_clamps() {
    assert_eq!(parse_room_percent(None), 78);
    assert_eq!(parse_room_percent(Some("82")), 82);
    assert_eq!(parse_room_percent(Some("10")), 50);
    assert_eq!(parse_room_percent(Some("100")), 97);
    assert_eq!(parse_room_percent(Some("bad")), 78);
}

#[test]
fn texture_staging_effective_idle_ms_caps_ram() {
    assert_eq!(staging_effective_idle_ms(8_000, 100 * MIB, false), 8_000);
    assert_eq!(staging_effective_idle_ms(8_000, 256 * MIB, false), 4_000);
    assert_eq!(staging_effective_idle_ms(8_000, 512 * MIB, false), 2_000);
    assert_eq!(staging_effective_idle_ms(8_000, 10 * MIB, true), 2_000);
    assert_eq!(staging_effective_idle_ms(1_500, 600 * MIB, true), 1_500);
}

#[test]
fn shadow_memory_card_mb_scales_for_16gb() {
    assert_eq!(parse_memory_card_mb(None, Some(16 * GIB)), 2048);
    assert_eq!(parse_memory_card_mb(None, Some(24 * GIB)), 4096);
    assert_eq!(parse_memory_card_mb(None, None), 4096);
    assert_eq!(parse_memory_card_mb(Some("1024"), Some(16 * GIB)), 1024);
    assert_eq!(parse_memory_card_mb(Some("99999"), Some(24 * GIB)), 16384);
}
