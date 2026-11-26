#![cfg(windows)]

use std::time::{Duration, Instant};
use victory_gpu::ambient::{self, AmbientConfig, AmbientMode, AmbientReloader};
use victory_gpu::mapped_owners::{self, MappedOwnersTracker, OwnerKind};
use victory_gpu::memory_topology::{self, MemoryTopology};

// ---------------------------------------------------------------------------
// 1. victory_gpu::memory_topology
// ---------------------------------------------------------------------------

#[test]
fn test_classify_topology_all_branches() {
    let gib16 = 16 * 1024 * 1024 * 1024;

    // 1. RTX 5060 Ti ReBAR (uma=false, gpu_upload_heap=true, vram=16GiB, sw=false)
    let rebar = memory_topology::classify_topology(false, true, gib16, false);
    assert_eq!(rebar, MemoryTopology::DiscreteRebar);
    assert_eq!(rebar.as_str(), "Discrete_ReBAR");

    // 2. Discrete without ReBAR (uma=false, gpu_upload_heap=false, vram=16GiB, sw=false)
    let no_rebar = memory_topology::classify_topology(false, false, gib16, false);
    assert_eq!(no_rebar, MemoryTopology::DiscreteNoRebar);
    assert_eq!(no_rebar.as_str(), "Discrete_NoReBAR");

    // 3. Integrated UMA (uma=true, gpu_upload_heap=true/false, vram=0, sw=false)
    let uma_no_heap = memory_topology::classify_topology(true, false, 0, false);
    assert_eq!(uma_no_heap, MemoryTopology::IntegratedUma);
    assert_eq!(uma_no_heap.as_str(), "Integrated_UMA");

    let uma_with_heap = memory_topology::classify_topology(true, true, 0, false);
    assert_eq!(uma_with_heap, MemoryTopology::IntegratedUma);

    // 4. Software WARP (sw=true takes precedence over uma and vram)
    let warp_discrete = memory_topology::classify_topology(false, false, gib16, true);
    assert_eq!(warp_discrete, MemoryTopology::SoftwareWarp);
    assert_eq!(warp_discrete.as_str(), "Software_WARP");

    let warp_uma = memory_topology::classify_topology(true, true, 0, true);
    assert_eq!(warp_uma, MemoryTopology::SoftwareWarp);

    let warp_zero = memory_topology::classify_topology(false, false, 0, true);
    assert_eq!(warp_zero, MemoryTopology::SoftwareWarp);

    // 5. Unknown (uma=false, gpu_upload_heap=false, vram=0, sw=false)
    let unknown = memory_topology::classify_topology(false, false, 0, false);
    assert_eq!(unknown, MemoryTopology::Unknown);
    assert_eq!(unknown.as_str(), "Unknown");
}

// ---------------------------------------------------------------------------
// 2. victory_gpu::mapped_owners
// ---------------------------------------------------------------------------

#[test]
fn test_audit_enabled_from() {
    assert!(!mapped_owners::audit_enabled_from(None));
    assert!(!mapped_owners::audit_enabled_from(Some("")));
    assert!(!mapped_owners::audit_enabled_from(Some("0")));
    assert!(!mapped_owners::audit_enabled_from(Some("false")));
    assert!(!mapped_owners::audit_enabled_from(Some("FALSE")));
    assert!(!mapped_owners::audit_enabled_from(Some("off")));
    assert!(!mapped_owners::audit_enabled_from(Some("no")));

    assert!(mapped_owners::audit_enabled_from(Some("1")));
    assert!(mapped_owners::audit_enabled_from(Some("TRUE")));
    assert!(mapped_owners::audit_enabled_from(Some("true")));
    assert!(mapped_owners::audit_enabled_from(Some(" on ")));
    assert!(mapped_owners::audit_enabled_from(Some("yes")));
    assert!(mapped_owners::audit_enabled_from(Some("YES")));
}

#[test]
fn test_mapped_owners_tracker_lifecycle_and_underflow() {
    let tracker = MappedOwnersTracker::new();

    let init = tracker.snapshot();
    assert_eq!(init.total_live_bytes, 0);
    assert_eq!(init.total_peak_bytes, 0);

    // record_alloc increases live_count, live_bytes, peak_bytes, total_allocs, total_live_bytes, total_peak_bytes
    tracker.record_alloc(OwnerKind::UploadBuffer, 1024);
    let s1 = tracker.snapshot();
    let up1 = &s1.by_kind[OwnerKind::UploadBuffer as usize];
    assert_eq!(up1.live_count, 1);
    assert_eq!(up1.live_bytes, 1024);
    assert_eq!(up1.peak_bytes, 1024);
    assert_eq!(up1.total_allocs, 1);
    assert_eq!(s1.total_live_bytes, 1024);
    assert_eq!(s1.total_peak_bytes, 1024);

    tracker.record_alloc(OwnerKind::GpuUploadBuffer, 2048);
    let s2 = tracker.snapshot();
    assert_eq!(s2.total_live_bytes, 3072);
    assert_eq!(s2.total_peak_bytes, 3072);

    // record_free decreases live_count/live_bytes, but does NOT lower peak_bytes/total_peak_bytes
    tracker.record_free(OwnerKind::UploadBuffer, 512);
    let s3 = tracker.snapshot();
    let up3 = &s3.by_kind[OwnerKind::UploadBuffer as usize];
    assert_eq!(up3.live_bytes, 512);
    assert_eq!(up3.peak_bytes, 1024);
    assert_eq!(s3.total_live_bytes, 2560);
    assert_eq!(s3.total_peak_bytes, 3072);

    // Underflow safety: freeing more than live_bytes saturates to 0 (no integer wrap-around)
    tracker.record_free(OwnerKind::UploadBuffer, 999_999);
    let s4 = tracker.snapshot();
    let up4 = &s4.by_kind[OwnerKind::UploadBuffer as usize];
    assert_eq!(up4.live_bytes, 0);
    assert_eq!(up4.live_count, 0);
    assert_eq!(up4.peak_bytes, 1024);
    assert_eq!(s4.total_live_bytes, 0); // saturates to 0 without wrap-around!
    assert_eq!(s4.total_peak_bytes, 3072); // peak stays intact!

    // Allocating again after underflow works cleanly
    tracker.record_alloc(OwnerKind::CardBuffer, 500);
    let s5 = tracker.snapshot();
    let card5 = &s5.by_kind[OwnerKind::CardBuffer as usize];
    assert_eq!(card5.live_bytes, 500);
    assert_eq!(card5.live_count, 1);
    assert_eq!(s5.total_live_bytes, 500);

    // Free on empty kind saturates to 0
    tracker.record_free(OwnerKind::TextureStaging, 5000);
    let s6 = tracker.snapshot();
    let tex6 = &s6.by_kind[OwnerKind::TextureStaging as usize];
    assert_eq!(tex6.live_bytes, 0);
    assert_eq!(tex6.live_count, 0);
}

#[test]
fn test_mapped_owners_multithreaded() {
    let tracker = MappedOwnersTracker::new();

    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..1000 {
                    tracker.record_alloc(OwnerKind::UploadBuffer, 128);
                    tracker.record_free(OwnerKind::UploadBuffer, 128);
                }
            });
        }
    });

    let snap = tracker.snapshot();
    let up = &snap.by_kind[OwnerKind::UploadBuffer as usize];
    assert_eq!(up.live_bytes, 0);
    assert_eq!(up.live_count, 0);
    assert_eq!(up.total_allocs, 4000);
    assert_eq!(up.total_frees, 4000);
    assert_eq!(snap.total_live_bytes, 0);
    assert!(snap.total_peak_bytes > 0);
}

#[test]
fn test_format_ramline() {
    let tracker = MappedOwnersTracker::new();
    tracker.record_alloc(OwnerKind::UploadBuffer, 4 * 1024 * 1024);
    tracker.record_alloc(OwnerKind::GpuUploadBuffer, 8 * 1024 * 1024);
    tracker.record_alloc(OwnerKind::CardBuffer, 16 * 1024 * 1024);

    let snap = tracker.snapshot();
    let line = mapped_owners::format_ramline(&snap);

    assert!(line.starts_with("ramline "), "line should start with 'ramline ': {}", line);
    assert!(line.contains("total_mb="), "missing total_mb=: {}", line);
    assert!(line.contains("peak_mb="), "missing peak_mb=: {}", line);
    assert!(line.contains("upload_mb="), "missing upload_mb=: {}", line);
    assert!(line.contains("gpu_upload_mb="), "missing gpu_upload_mb=: {}", line);
    assert!(line.contains("card_mb="), "missing card_mb=: {}", line);
}

// ---------------------------------------------------------------------------
// 3. victory_gpu::ambient
// ---------------------------------------------------------------------------

#[test]
fn test_ambient_parse_mode() {
    // Off variations
    for s in ["", "off", "OFF", "0", "-0.5", "nan", "inf", "constant:0", "constant:nan"] {
        assert_eq!(ambient::parse_mode(s), AmbientMode::Off, "failed for {:?}", s);
    }

    // Estimate
    match ambient::parse_mode("0.65") {
        AmbientMode::Estimate(v) => assert!((v - 0.65).abs() < 1e-4),
        other => panic!("expected Estimate(0.65), got {:?}", other),
    }

    // Constant
    match ambient::parse_mode("constant:0.45") {
        AmbientMode::Constant(v) => assert!((v - 0.45).abs() < 1e-4),
        other => panic!("expected Constant(0.45), got {:?}", other),
    }

    match ambient::parse_mode("CONSTANT: 0.45") {
        AmbientMode::Constant(v) => assert!((v - 0.45).abs() < 1e-4),
        other => panic!("expected Constant(0.45), got {:?}", other),
    }
}

#[test]
fn test_ambient_parse_shade() {
    let def = [1.0, 0.6];
    assert_eq!(ambient::parse_shade("0.8, 0.5", def), [0.8, 0.5]);
    assert_eq!(ambient::parse_shade("", def), def);

    // Partial / broken input retains default for invalid field
    let p1 = ambient::parse_shade("0.8, invalid", def);
    assert_eq!(p1[0], 0.8);
    assert_eq!(p1[1], def[1]);

    let p2 = ambient::parse_shade("bad, 0.5", def);
    assert_eq!(p2[0], def[0]);
    assert_eq!(p2[1], 0.5);
}

#[test]
fn test_ambient_parse_file() {
    let base = AmbientConfig::default();

    // key=value format with comments and CRLF
    let text = "# comment\r\n// another comment\r\nambient=constant:0.35\r\nair=1.2\r\nshade=0.9,0.4\r\n";
    let cfg = ambient::parse_ambient_file(text, base).expect("valid key=value");
    assert_eq!(cfg.mode, AmbientMode::Constant(0.35));
    assert_eq!(cfg.air, 1.2);
    assert_eq!(cfg.shade, [0.9, 0.4]);

    // Single-line format without '='
    let cfg_c = ambient::parse_ambient_file("constant:0.4", base).expect("single line constant");
    assert_eq!(cfg_c.mode, AmbientMode::Constant(0.4));
    assert_eq!(cfg_c.air, base.air);
    assert_eq!(cfg_c.shade, base.shade);

    let cfg_est = ambient::parse_ambient_file("0.7", base).expect("single line estimate");
    assert_eq!(cfg_est.mode, AmbientMode::Estimate(0.7));

    let cfg_off = ambient::parse_ambient_file("off", base).expect("single line off");
    assert_eq!(cfg_off.mode, AmbientMode::Off);

    // Empty file or only comments -> Err
    assert!(ambient::parse_ambient_file("", base).is_err());
    assert!(ambient::parse_ambient_file("# only\n// comments", base).is_err());

    // Corrupted values -> Err
    assert!(ambient::parse_ambient_file("ambient=garbage", base).is_err());
    assert!(ambient::parse_ambient_file("air=-5", base).is_err());
    assert!(ambient::parse_ambient_file("constant:xyz", base).is_err());

    // Omitted keys inherit from base
    let partial = ambient::parse_ambient_file("air=2.5", base).expect("partial air");
    assert_eq!(partial.air, 2.5);
    assert_eq!(partial.mode, base.mode);
    assert_eq!(partial.shade, base.shade);
}

#[test]
fn test_ambient_reloader() {
    let temp_dir = std::env::temp_dir();
    let temp_file = temp_dir.join(format!("test_ambient_reloader_{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&temp_file);

    let base = AmbientConfig::default();
    let min_interval = Duration::from_secs(1);
    let mut reloader = AmbientReloader::new(temp_file.clone(), base, min_interval);

    // 1. File does not exist -> current() == base
    assert_eq!(reloader.current(), base);

    // 2. Create file + poll(t0) -> loads new configuration
    std::fs::write(&temp_file, "ambient=constant:0.45\nair=1.0\n").unwrap();
    let t0 = Instant::now();
    let polled = reloader.poll(t0);
    assert!(polled.is_some(), "poll at t0 after file creation should succeed");
    assert_eq!(reloader.current().mode, AmbientMode::Constant(0.45));
    assert_eq!(reloader.current().air, 1.0);

    // 3. poll(t0 + 200ms) (before min_interval = 1s) -> None (even after editing the file!)
    std::fs::write(&temp_file, "ambient=0.8\nair=2.0\n").unwrap();
    let polled_early = reloader.poll(t0 + Duration::from_millis(200));
    assert_eq!(polled_early, None, "poll before min_interval must return None");
    assert_eq!(reloader.current().mode, AmbientMode::Constant(0.45)); // retains previous

    // 4. poll(t0 + 1100ms) without changing file again -> returns Some(new) because file was edited earlier
    let polled_updated = reloader.poll(t0 + Duration::from_millis(1100));
    assert!(polled_updated.is_some(), "poll after min_interval should pick up modified file");
    assert_eq!(reloader.current().mode, AmbientMode::Estimate(0.8));
    assert_eq!(reloader.current().air, 2.0);

    // 5. poll(t0 + 2200ms) without file change -> None
    let polled_no_change = reloader.poll(t0 + Duration::from_millis(2200));
    assert_eq!(polled_no_change, None, "poll without file change must return None");

    // 6. Write corrupted file + poll(t0 + 3300ms) -> None, current() still retains last good config
    std::fs::write(&temp_file, "ambient=invalid_garbage_mode\n").unwrap();
    let polled_corrupt = reloader.poll(t0 + Duration::from_millis(3300));
    assert_eq!(polled_corrupt, None, "corrupt file poll must return None");
    assert_eq!(reloader.current().mode, AmbientMode::Estimate(0.8)); // retains valid config!

    let _ = std::fs::remove_file(&temp_file);
}

// ---------------------------------------------------------------------------
// 4. victory_gpu::external (Pakiet 2c-3, Fala 2)
// ---------------------------------------------------------------------------

#[test]
fn test_external_null_safety() {
    use std::ptr;
    assert!(!victory_gpu::external::is_title_device(ptr::null()));
    assert!(!victory_gpu::external::is_title_list(ptr::null()));
    assert!(!victory_gpu::external::is_title_texture(ptr::null()));
    assert!(!victory_gpu::external::record(ptr::null(), |_| panic!("should not run")));
}
