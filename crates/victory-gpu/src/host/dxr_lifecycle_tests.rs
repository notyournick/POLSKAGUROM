//! Reconciled candidate from the separately preserved 11-test and 18-test suites.
//! Guest, native admission and raw compatibility coverage uses supplied private declarations.
//! The nested suite preserves the independent DXC RayQuery oracle and exact lifetime checks.
//! This candidate has not been compiled against the integrated crate or executed on a GPU.

#[test]
fn budget_rejection_preserves_retired_scene() {
    isolated(false, |h| {
        let engine = DxrHostEngine::new(
            &h.device,
            crate::dxr::DxrConfig {
                enabled: true,
                vram_budget_bytes: 1024 * 1024,
                ..Default::default()
            },
            false,
        )
        .unwrap();
        assert!(h.dxr.set(Some(Mutex::new(engine))).is_ok());
        let original = h.new_list().unwrap();
        let old_blas = blas(h, &original, X, 0.0);
        let old_scene = tlas(h, &original, X).unwrap();
        submit(h, &original);
        original.reset();
        let base = charged(h);
        let small = triangle(4.0);
        let mut large = small[..64].to_vec();
        let count = 32768u32;
        large[4..8].copy_from_slice(&count.to_le_bytes());
        large[12..16].copy_from_slice(&count.to_le_bytes());
        for _ in 0..count {
            large.extend_from_slice(&small[64..]);
        }
        let candidate = h.new_list().unwrap();
        let result = recorded(h, &candidate, |e, r| {
            e.ingest_rdna_blas_recorded(r, &candidate.list, X, &large, true, FRAME + 1)
        });
        assert!(
            matches!(result, Err(crate::dxr::DxrError::BudgetExceeded { .. })),
            "{result:?}"
        );
        assert_eq!(view(h, &candidate).unwrap().0, old_scene.host_gpu_va);
        assert_eq!(
            h.dxr()
                .unwrap()
                .lock()
                .unwrap()
                .lookup_blas(X)
                .unwrap()
                .host_gpu_va,
            old_blas.host_gpu_va
        );
        let output = trace(h, &candidate);
        submit(h, &candidate);
        check_hits(&output, [Some(X), None]);
        candidate.reset();
        assert_eq!(charged(h), base);
    });
}

fn raw_instance(key: u64, blas: BlasHandle) -> D3D12_RAYTRACING_INSTANCE_DESC {
    let raw = instance(key);
    let inst = crate::dxr::rdna_bvh::parse_instance_node(&raw[64..]).unwrap();
    crate::dxr::rdna_bvh::to_d3d12_instance_desc(&inst, blas.host_gpu_va).unwrap()
}

#[test]
fn raw_refit_preserves_old_owned_blas_and_external_owner() {
    isolated(false, |h| {
        let cfg = crate::dxr::DxrConfig {
            enabled: true,
            ..Default::default()
        };
        let mut own = DxrHostEngine::new(&h.device, cfg, false).unwrap();
        let mut external = DxrHostEngine::new(&h.device, cfg, false).unwrap();
        let list = h.new_list().unwrap();
        let build = |engine: &mut DxrHostEngine, key, x: f32, update| {
            let verts = [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]];
            let handle = engine
                .record_build_blas(&list.list, key, &verts, update, true, FRAME)
                .unwrap();
            submit(h, &list);
            list.reset();
            handle
        };
        build(&mut own, X, 0.0, true);
        let count = own.topology_rebuilds();
        let x = build(&mut own, X, 0.0, false);
        assert!(!x.was_refit);
        assert_eq!(own.topology_rebuilds(), count + 1);
        let y = build(&mut external, Y, 4.0, false);
        let first = own
            .record_build_tlas(&list.list, &[raw_instance(X, x)], true)
            .unwrap();
        let x_hits = rays_at(h, &list, first.host_gpu_va);
        submit(h, &list);
        check_hits(&x_hits, [Some(X), None]);
        list.reset();
        assert!(own.evict_blas(X));
        // X is now held solely by the old TLAS. Y belongs to the external engine.
        let y_inst = raw_instance(Y, y);
        let next = own.record_build_tlas(&list.list, &[y_inst], true).unwrap();
        assert!(next.was_refit);
        let charged_during_refit = own.stats().vram_used_bytes;
        let y_hits = rays_at(h, &list, next.host_gpu_va);
        submit(h, &list);
        check_hits(&y_hits, [None, Some(Y)]);
        list.reset();
        // At a caller-safe mutation, X's result must be exactly the charge
        // released; staging and scratch are the same size for both refits.
        own.record_build_tlas(&list.list, &[y_inst], true).unwrap();
        assert_eq!(
            own.stats().vram_used_bytes + x.result_bytes,
            charged_during_refit
        );
        submit(h, &list);
        drop(list);
        drop(external);
    });
}

// Production chooses Windows' default adapter, which can be the integrated GPU.
// Initialize the process singleton on the requested physical adapter before guest lists use it.
fn fixture_host(strict: bool) -> Option<Host> {
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut adapters = Vec::new();
        let mut i = 0;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let desc = adapter.GetDesc1().unwrap();
            let name = String::from_utf16_lossy(&desc.Description);
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                let target = desc.VendorId == 0x10de && name.contains("RTX 5060 Ti");
                if target || !strict {
                    adapters.push((!target, adapter));
                }
            }
        }
        adapters.sort_by_key(|(other, _)| *other);
        let (_, adapter) = adapters.into_iter().next()?;
        let mut debug: Option<ID3D12Debug> = None;
        if cfg!(feature = "diagnostics") && D3D12GetDebugInterface(&mut debug).is_ok() {
            if let Some(layer) = &debug {
                layer.EnableDebugLayer();
            }
        }
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let adapter: IDXGIAdapter3 = adapter.cast().unwrap();
        crate::memory_topology::detect_and_store(&device, Some(&adapter));
        let heap = |kind| {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: RTV_RING,
                    ..Default::default()
                })
                .unwrap()
        };
        Some(Host {
            queue: device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap(),
            fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
            event: CreateEventW(None, false, false, None).unwrap(),
            rtvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
            dsvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV),
            rtv_size: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
            dsv_size: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV),
            messages: debug.and_then(|_| device.cast().ok()),
            device,
            adapter: Some(adapter),
            submitted: Default::default(),
            next_dsv: Default::default(),
            next_rtv: Default::default(),
            presenter: Default::default(),
            fallback_view: Default::default(),
            fallback_sampler: Default::default(),
            dxr: Default::default(),
        })
    }
}

fn id(l: &HostList) -> u64 {
    l.dxr_state.lock().unwrap().identity
}

fn receipt(l: &HostList) -> Option<crate::dxr::accel::DxrSubmissionOrder> {
    l.dxr_state.lock().unwrap().receipt
}

// Ensure fixture resources survive even if a negative assertion panics while the
// direct queue is stalled. The cleanup fence belongs exclusively to this fixture.
fn stalled<T>(h: &Host, action: impl FnOnce() -> T) -> T {
    let gate: ID3D12Fence = unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
    let drained: ID3D12Fence = unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
    unsafe { h.queue.Wait(&gate, 1).unwrap() };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(action));
    unsafe {
        gate.Signal(1).unwrap();
        h.queue.Signal(&drained, 1).unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let done = unsafe { drained.GetCompletedValue() };
        assert_ne!(done, u64::MAX, "device removed draining fixture");
        if done >= 1 {
            break;
        }
        assert!(Instant::now() < deadline, "stalled fixture did not drain");
        std::thread::yield_now();
    }
    result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

#[test]
fn replay_admission_and_latest_fence() {
    isolated(false, |h| {
        let a = h.new_list().unwrap();
        let watcher = h.new_list().unwrap();
        let handle = blas(h, &a, X, 0.0);
        a.close();
        let identity = id(&a);
        assert!(!a.dxr_retirement_eligible());
        let (first, first_resources) = stalled(h, || {
            let (guard, resources) = h.submit(&[&a], &[], true).expect("initial late submission");
            let first = receipt(&a).unwrap();
            assert_eq!(first.fence_value, *guard);
            drop(guard);
            assert!(!a.dxr_retirement_eligible());
            let before = STARTED.load(Ordering::Acquire);
            assert_inflight_replay_rejected(h, &a);
            assert_eq!(
                STARTED.load(Ordering::Acquire),
                before,
                "in-flight call reached submission"
            );
            assert_eq!(*h.submitted.lock().unwrap(), first.fence_value);
            assert_eq!(receipt(&a), Some(first));
            assert!(!reuse(h, &watcher, X));
            (first, resources)
        });
        drop(first_resources);
        assert!(a.dxr_retirement_eligible());
        assert!(!reuse(h, &watcher, X));
        let (last, replay_resources) = stalled(h, || {
            let (guard, resources) = h.submit(&[&a], &[], true).expect("legal replay");
            let last = receipt(&a).unwrap();
            assert_eq!(last.fence_value, *guard);
            drop(guard);
            assert_eq!(id(&a), identity);
            assert!(last.fence_value > first.fence_value && a.dxr_completed(first));
            assert!(
                !a.dxr_retirement_eligible(),
                "old completion authorized latest execution"
            );
            assert!(!reuse(h, &watcher, X));
            (last, resources)
        });
        drop(replay_resources);
        assert_eq!(receipt(&a), Some(last));
        assert!(a.dxr_retirement_eligible());
        assert!(!reuse(h, &watcher, X));
        a.reset();
        assert_ne!(id(&a), identity);
        assert!(receipt(&a).is_none());
        assert!(reuse(h, &watcher, X));
        assert_eq!(
            h.dxr()
                .unwrap()
                .lock()
                .unwrap()
                .lookup_blas(X)
                .unwrap()
                .host_gpu_va,
            handle.host_gpu_va
        );
        eprintln!(
            "replay recording={identity} first={} latest={}",
            first.fence_value, last.fence_value
        );
    });
}

#[test]
fn missing_proof_and_removed_fence_value() {
    isolated(false, |h| {
        // Separate non-executing fixture fence; UINT64_MAX exercises the exact
        // production sentinel branch without deliberately removing the adapter.
        let mut list = h.new_list().unwrap();
        let independent: ID3D12Fence =
            unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        list.dxr_fence = independent.clone();
        let built = blas(h, &list, X, 0.0);
        assert_ne!(built.host_gpu_va, 0);
        assert!(!list.dxr_retirement_eligible());
        let order = crate::dxr::accel::DxrSubmissionOrder {
            fence_value: 7,
            list_index: 0,
        };
        list.dxr_state.lock().unwrap().receipt = Some(order);
        assert!(!list.dxr_retirement_eligible());
        unsafe { independent.Signal(u64::MAX).unwrap() };
        assert_eq!(unsafe { independent.GetCompletedValue() }, u64::MAX);
        assert!(!list.dxr_retirement_eligible());
        list.close();
        drop(list);
        assert!(h.dxr().unwrap().lock().unwrap().lookup_blas(X).is_none());
    });
}

use crate::object::{IUNKNOWN, S_OK, This};

struct Guest {
    list: This,
    allocator: This,
}

impl Guest {
    fn new() -> Self {
        let null = std::ptr::null();
        let (mut list, mut allocator) = (null, null);
        assert_eq!(
            crate::list::create_allocator(null, 0, &IUNKNOWN, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &IUNKNOWN, &mut list),
            S_OK
        );
        Self { list, allocator }
    }

    fn close(&self) {
        let close: extern "system" fn(This) -> i32 =
            unsafe { std::mem::transmute(slot(self.list, 9)) };
        assert_eq!(close(self.list), S_OK);
    }

    fn reset(&self) {
        let reset: extern "system" fn(This, This, This) -> i32 =
            unsafe { std::mem::transmute(slot(self.list, 10)) };
        assert_eq!(reset(self.list, self.allocator, std::ptr::null()), S_OK);
    }

    fn with(&self, f: impl FnOnce(&HostList)) {
        assert!(crate::list::with_host(self.list, |list, _| f(list)));
    }
}

// All callers supply a live guest object and a slot in its production vtable.
fn slot(obj: This, index: usize) -> *const () {
    unsafe { *(*obj.cast::<*const *const ()>()).add(index) }
}

impl Drop for Guest {
    fn drop(&mut self) {
        for obj in [self.list, self.allocator] {
            let release: extern "system" fn(This) -> u32 =
                unsafe { std::mem::transmute(slot(obj, 2)) };
            release(obj);
        }
    }
}

#[test]
fn guest_reset_and_detached_ownership() {
    isolated(false, |h| {
        let guest = Guest::new();
        let baseline = charged(h);
        let mut physical = std::ptr::null_mut();
        let mut original = 0;
        guest.with(|l| {
            physical = l.list.as_raw();
            original = id(l);
            blas(h, l, X, 0.0);
        });
        guest.close();
        guest.reset();
        assert_eq!(charged(h), baseline);
        guest.with(|l| {
            assert_eq!(l.list.as_raw(), physical);
            assert_ne!(id(l), original);
            assert!(!reuse(h, l, X));
            blas(h, l, X, 0.0);
        });
        guest.close();
        let (detached, order) = crate::list::detach(&[guest.list]);
        assert_eq!(order, [0]);
        assert_eq!(detached[0].host().list.as_raw(), physical);
        guest.reset();
        guest.with(|l| assert!(!reuse(h, l, X)));
        execute(h, &[detached[0].host()], &[], false);
        guest.with(|l| assert!(!reuse(h, l, X)));
        drop(detached);
        guest.with(|l| assert!(reuse(h, l, X)));
    });
}

// Native timing disables late_free_present(), which the thin frontend requires.
// This route is exercised by the standard strict gate.
#[cfg(not(feature = "diagnostics"))]
#[test]
fn thin_reset_abandons_back_and_earlier_wait_part() {
    isolated(true, |h| {
        assert!(crate::list::thin::on() && crate::queue::cuts());
        let guest = Guest::new();
        let baseline = charged(h);
        let mut earlier = 0;
        guest.with(|l| {
            earlier = id(l);
            blas(h, l, X, 0.0);
            l.keep(&h.fence); // mark host work for the production wait splitter
        });
        let word = 1u32;
        let split: extern "system" fn(This, u64, u32, u64) =
            unsafe { std::mem::transmute(slot(guest.list, 71)) };
        split(guest.list, (&raw const word) as u64, 0, 1);
        guest.with(|l| {
            assert_ne!(
                id(l),
                earlier,
                "fixture must exercise a wait-separated part"
            );
            assert!(!reuse(h, l, X));
            blas(h, l, Y, 4.0);
        });
        guest.reset();
        let deadline = Instant::now() + Duration::from_secs(5);
        while charged(h) != baseline && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(
            charged(h),
            baseline,
            "abandoned backing parts are parked with pins"
        );
        guest.with(|l| {
            assert!(!reuse(h, l, X) && !reuse(h, l, Y));
            blas(h, l, X, 0.0);
        });
    });
}
use super::*;
use crate::dxr::accel::{BlasHandle, DxrHostEngine, DxrLease, DxrRecording, TlasHandle};
use crate::dxr::rdna_bvh::RDNA_MARK_BOTTOM_LEVEL;
use std::process::Command;
use std::time::{Duration, Instant};
use victory_shader::emit::rayquery::{
    RAY_OUTPUT_STRIDE_BYTES, RayQueryConfig, emit_rayquery_compute_shader,
};
use victory_shader::emit::{ROOT_CBV_SPACE, SLOT_TLAS};

const X: u64 = 0x10000;
const Y: u64 = 0x20000;
const FRAME: u64 = 7;

// Host, queue, thin translators and DXR caches are process singletons. Start each
// scenario with a fresh cache without mutating the environment of other Rust tests.
fn isolated(thin: bool, test: impl FnOnce(&'static Host)) {
    let thread = std::thread::current();
    let name = thread.name().expect("libtest thread");
    let args: Vec<_> = std::env::args().collect();
    if !args.windows(2).any(|a| a[0] == "--exact" && a[1] == name)
        || std::env::var_os("VICTORY_DXR_HW").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        let result = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env("VICTORY_DXR_HW", "1")
            .env("VICTORY_THIN", if thin { "1" } else { "0" })
            .env("VICTORY_CUT_WAITS", "1")
            .env("VICTORY_ASYNC_SUBMIT", "1")
            .env("VICTORY_LATE_WAIT", if thin { "3" } else { "0" })
            .output()
            .expect("run isolated hardware test");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        eprintln!("{stdout}{stderr}");
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{name}: {stdout}{stderr}"
        );
        return;
    }
    let strict =
        std::env::var_os("VICTORY_STRICT_RTX").as_deref() == Some(std::ffi::OsStr::new("1"));
    let Some(host) = HOST.get_or_init(|| fixture_host(strict)).as_ref() else {
        assert!(!strict, "strict RTX gate requires a native D3D12 device");
        eprintln!("Skipping hardware test: D3D12 unavailable");
        return;
    };
    let desc = unsafe {
        host.adapter
            .as_ref()
            .expect("host adapter LUID")
            .GetDesc1()
            .unwrap()
    };
    let end = desc
        .Description
        .iter()
        .position(|&ch| ch == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..end]);
    let mut caps = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    unsafe {
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut caps).cast(),
                size_of_val(&caps) as u32,
            )
            .unwrap()
    };
    eprintln!(
        "adapter={name} vendor={:#x} tier={} host_debug_info_queue={}",
        desc.VendorId,
        caps.RaytracingTier.0,
        host.messages.is_some()
    );
    let hardware = desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0;
    assert!(
        !strict
            || (hardware
                && desc.VendorId == 0x10de
                && name.contains("RTX 5060 Ti")
                && caps.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0),
        "strict adapter/tier requirement failed"
    );
    if hardware && caps.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0 {
        test(host);
        unsafe {
            host.device
                .GetDeviceRemovedReason()
                .expect("device remained healthy")
        };
    } else {
        eprintln!("Skipping hardware test: requires a hardware DXR Tier 1.1 adapter");
    }
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn triangle(x: f32) -> Vec<u8> {
    let mut data = [0u32; 32];
    data[0] = 6 | (u32::from(RDNA_MARK_BOTTOM_LEVEL) << 16);
    data[1] = 1;
    data[3] = 1;
    data[13] = 64;
    data[16] = x.to_bits();
    data[19] = (x + 1.0).to_bits();
    data[22] = x.to_bits();
    data[23] = 1.0f32.to_bits();
    data[31] = 1 | (2 << 2);
    words(&data)
}

fn instance(key: u64) -> Vec<u8> {
    let mut data = [0u32; 48];
    data[0] = 6;
    data[1] = 2;
    data[3] = 1;
    data[13] = 64;
    for i in [16, 21, 26] {
        data[i] = 1.0f32.to_bits();
    }
    data[28] = 0xff00_0000 | (key >> 8) as u32;
    data[31] = (key >> 8) as u32;
    words(&data)
}

fn recorded<R>(
    h: &Host,
    l: &HostList,
    f: impl FnOnce(&mut DxrHostEngine, &mut DxrRecording) -> R,
) -> R {
    let mut engine = h.dxr().unwrap().lock().unwrap();
    l.with_dxr_recording(|r| f(&mut engine, r))
}

fn blas(h: &Host, l: &HostList, key: u64, x: f32) -> BlasHandle {
    recorded(h, l, |e, r| {
        e.ingest_rdna_blas_recorded(r, &l.list, key, &triangle(x), true, FRAME)
    })
    .unwrap()
    .unwrap()
}

fn tlas(h: &Host, l: &HostList, key: u64) -> Option<TlasHandle> {
    recorded(h, l, |e, r| {
        e.ingest_rdna_tlas_recorded(r, &l.list, &instance(key), true)
    })
    .unwrap()
}

fn view(h: &Host, l: &HostList) -> Option<(u64, DxrLease)> {
    recorded(h, l, |e, r| e.acquire_tlas_recorded(r))
}

fn reuse(h: &Host, l: &HostList, key: u64) -> bool {
    recorded(h, l, |e, r| e.reuse_blas_recorded(r, key, FRAME, true))
}

fn charged(h: &Host) -> u64 {
    h.dxr().unwrap().lock().unwrap().stats().vram_used_bytes
}

fn wait(h: &Host, value: u64) {
    let end = Instant::now() + Duration::from_secs(10);
    loop {
        let completed = unsafe { h.fence.GetCompletedValue() };
        assert_ne!(completed, u64::MAX, "device removed");
        if completed >= value {
            break;
        }
        assert!(
            Instant::now() < end,
            "fence {value} timed out at {completed}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn execute(h: &Host, lists: &[&HostList], parts: &[usize], late: bool) {
    let before = *h.submitted.lock().unwrap();
    if let Some((guard, resources)) = h.submit(lists, parts, late) {
        let fence = *guard;
        drop(guard);
        wait(h, fence);
        drop(resources);
    }
    // The observed synchronous Host path returns None after executing and
    // waiting. Distinguish that from rejection by actual host fence progress;
    // only late admission rejection is asserted via a None return alone.
    let last = *h.submitted.lock().unwrap();
    assert!(last > before, "native submission issued no fence");
    wait(h, last);
}

fn submit(h: &Host, list: &HostList) {
    list.close();
    execute(h, &[list], &[], false);
}

fn buffer(
    h: &Host,
    size: u64,
    heap: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut resource = None;
    unsafe {
        h.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut resource,
            )
            .unwrap()
    };
    resource.unwrap()
}

fn ray_root(h: &Host) -> ID3D12RootSignature {
    let params = [
        (D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, u32::from(SLOT_TLAS)),
        (D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
    ]
    .map(|(kind, register)| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: ROOT_CBV_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
    });
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                ..Default::default()
            },
        },
    };
    unsafe {
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
        h.device.CreateRootSignature(0, bytes).unwrap()
    }
}

fn transition(
    list: &HostList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let change = D3D12_RESOURCE_TRANSITION_BARRIER {
        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        StateBefore: before,
        StateAfter: after,
    };
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(change),
        },
    };
    unsafe {
        list.list.ResourceBarrier(std::slice::from_ref(&barrier));
        std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
    }
}

// Each dispatched lane looks at a different triangle position. Seed the
// output and readback so omitting the dispatch or copy cannot count as a miss.
fn rays_at(h: &Host, list: &HostList, va: u64) -> ID3D12Resource {
    let root = ray_root(h);
    let shader = emit_rayquery_compute_shader(RayQueryConfig::default(), 1);
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: shader.dxil.as_ptr().cast(),
            BytecodeLength: shader.dxil.len(),
        },
        ..Default::default()
    };
    let result = unsafe { h.device.CreateComputePipelineState(&desc) };
    unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
    let pso: ID3D12PipelineState = result.unwrap();
    let input = [
        [0.25f32, 0.25, -2.0, 0.001, 0.0, 0.0, 1.0, 10.0],
        [4.25, 0.25, -2.0, 0.001, 0.0, 0.0, 1.0, 10.0],
    ];
    let bytes = u64::from(RAY_OUTPUT_STRIDE_BYTES) * 2;
    let input_bytes = size_of_val(&input);
    let upload = buffer(
        h,
        input_bytes as u64 + bytes,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let out = buffer(
        h,
        bytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let readback = buffer(
        h,
        bytes,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    unsafe {
        let mut ptr = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut ptr)).unwrap();
        ptr.cast::<[f32; 8]>()
            .copy_from_nonoverlapping(input.as_ptr(), input.len());
        ptr.cast::<u8>()
            .add(input_bytes)
            .write_bytes(0xcd, bytes as usize);
        upload.Unmap(0, None);
        readback.Map(0, None, Some(&mut ptr)).unwrap();
        ptr.cast::<u8>().write_bytes(0xcd, bytes as usize);
        readback.Unmap(0, None);
        list.list
            .CopyBufferRegion(&out, 0, &upload, input_bytes as u64, bytes);
        transition(
            list,
            &out,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pso);
        list.list
            .SetComputeRootShaderResourceView(0, upload.GetGPUVirtualAddress());
        list.list.SetComputeRootShaderResourceView(1, va);
        list.list
            .SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
        list.list.Dispatch(2, 1, 1);
        transition(
            list,
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        list.list.CopyBufferRegion(&readback, 0, &out, 0, bytes);
        transition(
            list,
            &out,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
    }
    list.keep(&root);
    list.keep(&pso);
    list.keep(&upload);
    list.keep(&out);
    list.keep(&readback);
    readback
}

fn trace(h: &Host, l: &HostList) -> ID3D12Resource {
    let (va, lease) = view(h, l).expect("managed scene or dummy");
    l.keep_dxr(lease);
    rays_at(h, l, va)
}

fn check_hits(result: &ID3D12Resource, expected: [Option<u64>; 2]) {
    let mut data = [0u32; 18];
    assert_eq!(size_of_val(&data), 2 * RAY_OUTPUT_STRIDE_BYTES as usize);
    unsafe {
        let mut ptr = std::ptr::null_mut();
        result.Map(0, None, Some(&mut ptr)).unwrap();
        data.as_mut_ptr()
            .copy_from_nonoverlapping(ptr.cast(), data.len());
        result.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
    eprintln!("gpu_ray_outputs expected={expected:?} actual_u32={data:?}");
    for (hit, words) in expected.into_iter().zip(data.chunks_exact(9)) {
        assert_eq!(words[0], u32::from(hit.is_some()), "hit status: {words:?}");
        if let Some(key) = hit {
            assert_eq!(words[4], (key >> 8) as u32, "instance ID");
            assert_eq!((words[2], words[3]), (0, 0), "primitive and geometry index");
            assert!(
                (f32::from_bits(words[1]) - 2.0).abs() < 0.001,
                "hit distance"
            );
        }
    }
}

#[test]
fn local_build_cancel_and_com_reuse() {
    isolated(false, |h| {
        let a = h.new_list().unwrap();
        let b = h.new_list().unwrap();
        let base = charged(h);
        recorded(h, &a, |e, r| e.ensure_dummy_tlas_recorded(r, &a.list)).unwrap();
        assert!(view(h, &a).is_some() && view(h, &b).is_none());
        blas(h, &a, X, 0.0);
        assert!(reuse(h, &a, X));
        assert!(!reuse(h, &b, X));
        assert!(tlas(h, &b, X).is_none());
        let scene = tlas(h, &a, X).unwrap();
        assert_eq!(view(h, &a).unwrap().0, scene.host_gpu_va);
        assert!(view(h, &b).is_none());
        let original = a.list.as_raw();
        a.close();
        a.reset();
        assert_eq!(original, a.list.as_raw());
        assert!(view(h, &a).is_none());
        assert_eq!(charged(h), base);
        blas(h, &b, X, 0.0);
        drop(b);
        assert_eq!(charged(h), base);
    });
}

#[test]
fn cross_list_visibility_and_dummy_miss() {
    isolated(false, |h| {
        let producer = h.new_list().unwrap();
        blas(h, &producer, X, 0.0);
        producer.close();
        let consumer = h.new_list().unwrap();
        assert!(tlas(h, &consumer, X).is_none());
        recorded(h, &consumer, |e, r| {
            e.ensure_dummy_tlas_recorded(r, &consumer.list)
        })
        .unwrap();
        let misses = trace(h, &consumer);
        submit(h, &consumer);
        check_hits(&misses, [None, None]);
        execute(h, &[&producer], &[], true);
        assert!(tlas(h, &h.new_list().unwrap(), X).is_none());
        producer.reset();
        let later = h.new_list().unwrap();
        tlas(h, &later, X).expect("retired BLAS usable in another list");
        let hits = trace(h, &later);
        submit(h, &later);
        check_hits(&hits, [Some(X), None]);
    });
}

#[test]
fn canceled_refit_and_superseded_consumer_preserve_geometry() {
    isolated(false, |h| {
        let original = h.new_list().unwrap();
        blas(h, &original, X, 0.0);
        let old = tlas(h, &original, X).unwrap();
        submit(h, &original);
        original.reset();
        let reader = h.new_list().unwrap();
        let old_hits = trace(h, &reader);
        reader.close();
        let before = charged(h);
        let candidate = h.new_list().unwrap();
        let initial = tlas(h, &candidate, X).unwrap();
        assert_ne!(initial.host_gpu_va, old.host_gpu_va);
        let _canceled_x_readback = trace(h, &candidate);
        blas(h, &candidate, Y, 4.0);
        let changed = tlas(h, &candidate, Y).unwrap();
        assert!(changed.was_refit);
        let _canceled_y_readback = trace(h, &candidate);
        candidate.close();
        drop(candidate);
        assert_eq!(charged(h), before, "canceled candidate retained memory");
        let check = h.new_list().unwrap();
        let old_again = trace(h, &check);
        submit(h, &check);
        check_hits(&old_again, [Some(X), None]);
        drop(check);
        let replacement = h.new_list().unwrap();
        let before_refit = tlas(h, &replacement, X).unwrap();
        let x_hits = trace(h, &replacement);
        blas(h, &replacement, Y, 4.0);
        let after_refit = tlas(h, &replacement, Y).unwrap();
        assert_ne!(before_refit.host_gpu_va, old.host_gpu_va);
        assert!(after_refit.was_refit);
        let y_hits = trace(h, &replacement);
        submit(h, &replacement);
        check_hits(&x_hits, [Some(X), None]);
        check_hits(&y_hits, [None, Some(Y)]);
        replacement.reset();
        let third = h.new_list().unwrap();
        tlas(h, &third, Y).unwrap();
        submit(h, &third);
        drop(third);
        h.dxr().unwrap().lock().unwrap().trim_unused(FRAME + 100, 0);
        let pinned = charged(h);
        execute(h, &[&reader], &[], false);
        check_hits(&old_hits, [Some(X), None]);
        drop(reader);
        assert!(
            charged(h) <= pinned - old.result_bytes,
            "old immutable TLAS still charged after its last owner retired"
        );
    });
}

#[test]
fn out_of_order_retirement_after_trim() {
    isolated(false, |h| {
        let older = h.new_list().unwrap();
        let newer = h.new_list().unwrap();
        blas(h, &newer, X, 4.0);
        let latest = tlas(h, &newer, X).unwrap();
        blas(h, &older, X, 0.0);
        tlas(h, &older, X).unwrap();
        older.close();
        newer.close();
        execute(h, &[&older, &newer], &[1], true);
        let first = receipt(&older).unwrap();
        let last = receipt(&newer).unwrap();
        assert_eq!(first.fence_value, last.fence_value);
        assert!(
            first.list_index < last.list_index,
            "actual order within one cut fence"
        );
        newer.reset();
        h.dxr().unwrap().lock().unwrap().trim_unused(FRAME + 100, 0);
        older.reset();
        let check = h.new_list().unwrap();
        assert!(
            !reuse(h, &check, X),
            "retired stale BLAS reappeared after trim"
        );
        assert_eq!(view(h, &check).unwrap().0, latest.host_gpu_va);
        let hits = trace(h, &check);
        submit(h, &check);
        check_hits(&hits, [None, Some(X)]);
    });
}

// Independent observations originate at the declared native Execute/Signal
// trace sites; receipt stamping is never used to manufacture these observations.
#[derive(Clone, Debug)]
struct ObservedNativeGroup {
    fence: u64,
    members: Vec<usize>,
}

#[derive(Default)]
struct NativeObservations {
    enqueued: Vec<ObservedNativeGroup>,
    signalled: Vec<u64>,
    malformed: Vec<String>,
}

struct NativeTrace(std::sync::Arc<Mutex<NativeObservations>>);

#[derive(Default)]
struct NativeFields {
    message: String,
    fence: Option<u64>,
    native_lists: Option<String>,
}

impl tracing::field::Visit for NativeFields {
    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        if field.name() == "fence" {
            self.fence = Some(value);
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "message" => self.message = format!("{value:?}"),
            "native_lists" => self.native_lists = Some(format!("{value:?}")),
            _ => {}
        }
    }
}

fn debug_native_pointers(debug: &str) -> Result<Vec<usize>, String> {
    if debug.contains("None") {
        return Err(format!("unmaterialized native member: {debug}"));
    }
    let mut pointers = Vec::new();
    let mut tail = debug;
    while let Some(start) = tail.find("0x") {
        tail = &tail[start + 2..];
        let digits = tail.bytes().take_while(u8::is_ascii_hexdigit).count();
        if digits == 0 {
            return Err(format!("invalid native pointer: {debug}"));
        }
        let pointer = usize::from_str_radix(&tail[..digits], 16).map_err(|e| e.to_string())?;
        if pointer == 0 {
            return Err(format!("null native list: {debug}"));
        }
        pointers.push(pointer);
        tail = &tail[digits..];
    }
    if pointers.is_empty() {
        return Err(format!(
            "native debug format contains no observable COM pointers: {debug}"
        ));
    }
    Ok(pointers)
}

impl tracing::Subscriber for NativeTrace {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        tracing::span::Id::from_u64(NEXT.fetch_add(1, Ordering::Relaxed))
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = NativeFields::default();
        event.record(&mut fields);
        let enqueued = fields.message.contains("native DXR group enqueued");
        let signalled = fields.message.contains("native DXR groups signalled");
        if !enqueued && !signalled {
            return;
        }
        let mut observations = self.0.lock().unwrap();
        let Some(fence) = fields.fence else {
            observations
                .malformed
                .push(format!("missing fence: {}", fields.message));
            return;
        };
        if signalled {
            observations.signalled.push(fence);
        }
        if enqueued {
            let members = fields
                .native_lists
                .as_deref()
                .ok_or_else(|| "native enqueue omitted native_lists".to_owned())
                .and_then(debug_native_pointers);
            match members {
                Ok(members) => observations
                    .enqueued
                    .push(ObservedNativeGroup { fence, members }),
                Err(error) => observations.malformed.push(error),
            }
        }
    }
}

fn native_group_tuple(list: &HostList) -> Option<(u64, usize, usize, usize)> {
    list.dxr_state
        .lock()
        .unwrap()
        .native_group
        .as_ref()
        .map(|group| {
            (
                group.fence_value,
                group.first_native,
                group.native_count,
                group.native_index,
            )
        })
}

fn assert_inflight_replay_rejected(h: &Host, list: &HostList) {
    let original_receipt = receipt(list).expect("first native submission receipt");
    let original_identity = id(list);
    let original_group = native_group_tuple(list);
    let original_started = STARTED.load(Ordering::Acquire);
    let original_submitted = *h.submitted.lock().unwrap();
    assert!(!list.dxr_completed(original_receipt));
    let observed = std::sync::Arc::new(Mutex::new(NativeObservations::default()));
    tracing::subscriber::with_default(NativeTrace(observed.clone()), || {
        assert!(
            h.submit(&[list], &[], true).is_none(),
            "in-flight replay was admitted"
        );
    });
    assert_eq!(receipt(list), Some(original_receipt));
    assert_eq!(id(list), original_identity);
    assert_eq!(native_group_tuple(list), original_group);
    assert_eq!(STARTED.load(Ordering::Acquire), original_started);
    assert_eq!(*h.submitted.lock().unwrap(), original_submitted);
    assert!(!list.dxr_retirement_eligible());
    let trace = observed.lock().unwrap();
    assert!(
        trace.enqueued.is_empty(),
        "rejected replay reached native ExecuteCommandLists"
    );
    assert!(
        trace.signalled.is_empty(),
        "rejected replay created a new queue signal"
    );
    assert!(trace.malformed.is_empty());
}

#[test]
fn duplicate_dxr_recording_across_late_cut_slices_is_rejected_before_enqueue() {
    isolated(false, |h| {
        let a = h.new_list().unwrap();
        let b = h.new_list().unwrap();
        blas(h, &a, X, 0.0);
        tlas(h, &a, X).unwrap();
        blas(h, &b, Y, 4.0);
        a.close();
        b.close();
        assert_ne!(a.list.as_raw(), b.list.as_raw());
        let identities = [id(&a), id(&b)];
        assert_ne!(identities[0], identities[1]);
        assert!(receipt(&a).is_none() && receipt(&b).is_none());
        assert!(native_group_tuple(&a).is_none() && native_group_tuple(&b).is_none());
        let before_started = STARTED.load(Ordering::Acquire);
        let before_submitted = *h.submitted.lock().unwrap();
        let before_bytes = charged(h);
        assert!(h.dxr().unwrap().lock().unwrap().current_tlas_gpu_va().is_none());

        // The same physical command list appears in the first and third actual
        // late slices; the middle slice has a distinct DXR recording.
        let observed = std::sync::Arc::new(Mutex::new(NativeObservations::default()));
        tracing::subscriber::with_default(NativeTrace(observed.clone()), || {
            assert!(h.submit(&[&a, &b, &a], &[1, 2], true).is_none(),
                "duplicate physical DXR recording was admitted");
        });
        assert_eq!(STARTED.load(Ordering::Acquire), before_started);
        assert_eq!(*h.submitted.lock().unwrap(), before_submitted);
        assert_eq!([id(&a), id(&b)], identities);
        assert!(receipt(&a).is_none() && receipt(&b).is_none());
        assert!(native_group_tuple(&a).is_none() && native_group_tuple(&b).is_none());
        assert_eq!(charged(h), before_bytes);
        {
            let trace = observed.lock().unwrap();
            assert!(trace.enqueued.is_empty(), "rejected call enqueued native work");
            assert!(trace.signalled.is_empty(), "rejected call signalled the queue");
            assert!(trace.malformed.is_empty());
        }
        assert!(h.dxr().unwrap().lock().unwrap().current_tlas_gpu_va().is_none());
        a.reset();
        b.reset();
        let engine = h.dxr().unwrap().lock().unwrap();
        assert!(engine.current_tlas_gpu_va().is_none());
        assert!(engine.lookup_blas(X).is_none() && engine.lookup_blas(Y).is_none());
    });
}

#[test]
fn duplicate_dxr_recording_preserves_completed_receipt_in_each_submit_route() {
    isolated(false, |h| {
        let list = h.new_list().unwrap();
        blas(h, &list, X, 0.0);
        tlas(h, &list, X).unwrap();
        list.close();
        execute(h, &[&list], &[], true);
        let original = receipt(&list).expect("completed submission receipt");
        assert!(list.dxr_completed(original));
        let original_group = native_group_tuple(&list);
        let identity = id(&list);
        let before_started = STARTED.load(Ordering::Acquire);
        let before_submitted = *h.submitted.lock().unwrap();
        let before_bytes = charged(h);
        for late in [true, false] {
            let observed = std::sync::Arc::new(Mutex::new(NativeObservations::default()));
            tracing::subscriber::with_default(NativeTrace(observed.clone()), || {
                assert!(h.submit(&[&list, &list], &[1], late).is_none());
            });
            assert_eq!(receipt(&list), Some(original));
            assert_eq!(native_group_tuple(&list), original_group);
            assert_eq!(id(&list), identity);
            assert_eq!(STARTED.load(Ordering::Acquire), before_started);
            assert_eq!(*h.submitted.lock().unwrap(), before_submitted);
            assert_eq!(charged(h), before_bytes);
            let trace = observed.lock().unwrap();
            assert!(trace.enqueued.is_empty() && trace.signalled.is_empty());
            assert!(trace.malformed.is_empty());
            assert!(h.dxr().unwrap().lock().unwrap().current_tlas_gpu_va().is_none());
        }
        list.reset();
        assert!(h.dxr().unwrap().lock().unwrap().current_tlas_gpu_va().is_some());
    });
}

#[cfg(feature = "diagnostics")]
#[test]
fn timing_groups_match_native_call_site_membership_and_receipts_by_identity() {
    isolated(false, |h| {
        assert!(
            timing(),
            "use the separate VICTORY_GPU_TIMING=1 diagnostics gate"
        );
        let a = h.new_list().unwrap();
        let b = h.new_list().unwrap();
        // Reverse recording order; array position is never used as identity.
        blas(h, &b, Y, 4.0);
        blas(h, &a, X, 0.0);
        let identities = [id(&a), id(&b)];
        assert_ne!(identities[0], identities[1]);
        a.close();
        b.close();
        for list in [&a, &b] {
            assert!(list.dxr_state.lock().unwrap().closed);
            assert_eq!(list.dxr_fence.as_raw(), h.fence.as_raw());
            assert_eq!(list.dxr_device.as_raw(), h.device.as_raw());
            assert!(std::sync::Arc::ptr_eq(&list.dxr_engine, &h.dxr));
        }
        let observed = std::sync::Arc::new(Mutex::new(NativeObservations::default()));
        tracing::subscriber::with_default(NativeTrace(observed.clone()), || {
            execute(h, &[&a, &b], &[], false);
        });
        let trace = observed.lock().unwrap();
        assert!(
            trace.malformed.is_empty(),
            "native trace capture: {:?}",
            trace.malformed
        );
        assert!(
            trace.enqueued.len() >= 2,
            "fixture must execute distinct native timing groups"
        );
        let mut fences = Vec::new();
        for (list, identity) in [(&a, identities[0]), (&b, identities[1])] {
            assert_eq!(id(list), identity);
            let native = list.list.cast::<ID3D12CommandList>().unwrap();
            let pointer = native.as_raw() as usize;
            let matches: Vec<_> = trace
                .enqueued
                .iter()
                .filter(|group| group.members.contains(&pointer))
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "recording {identity} belongs to exactly one observed native group"
            );
            let actual = matches[0];
            let actual_index = actual
                .members
                .iter()
                .position(|&member| member == pointer)
                .unwrap();
            assert!(
                trace.signalled.contains(&actual.fence),
                "actual group's signal was independently observed"
            );
            let stamped = receipt(list).unwrap();
            assert_eq!(
                stamped.fence_value, actual.fence,
                "receipt for recording {identity}"
            );
            assert_eq!(
                stamped.list_index, actual_index,
                "native position for recording {identity}"
            );
            assert_eq!(
                native_group_tuple(list),
                Some((
                    actual.fence,
                    actual.members[0],
                    actual.members.len(),
                    actual_index
                ))
            );
            assert!(list.dxr_completed(stamped));
            assert!(list.dxr_retirement_eligible());
            eprintln!(
                "native_group recording={identity} members={:?} fence={} receipt={stamped:?} host_fence={:?}",
                actual.members,
                actual.fence,
                h.fence.as_raw()
            );
            fences.push(actual.fence);
        }
        assert_ne!(
            fences[0], fences[1],
            "distinct timing groups require distinct fences"
        );
        assert!(h.dxr().unwrap().lock().unwrap().lookup_blas(X).is_none());
        assert!(h.dxr().unwrap().lock().unwrap().lookup_blas(Y).is_none());
        a.reset();
        b.reset();
        assert!(h.dxr().unwrap().lock().unwrap().lookup_blas(X).is_some());
        assert!(h.dxr().unwrap().lock().unwrap().lookup_blas(Y).is_some());
    });
}

#[test]
fn raw_leases_keep_external_builds_alive_after_both_engines_drop() {
    isolated(false, |h| {
        let config = crate::dxr::DxrConfig {
            enabled: true,
            use_rebar: false,
            ..Default::default()
        };
        let mut external = DxrHostEngine::new(&h.device, config, false).unwrap();
        let mut top = DxrHostEngine::new(&h.device, config, false).unwrap();
        let list = h.new_list().unwrap();
        let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (blas, blas_lease) = external
            .record_build_blas_leased(&list.list, X, &vertices, true, true, FRAME)
            .unwrap();
        assert!(!blas_lease.is_empty());
        assert!(blas_lease.resource_count() > 0);
        assert!(blas_lease.retained_bytes() >= blas.result_bytes);
        let (scene, tlas_lease) = top
            .record_build_tlas_leased(&list.list, &[raw_instance(X, blas)], true)
            .unwrap();
        assert!(!tlas_lease.is_empty());
        assert!(tlas_lease.resource_count() > 0);
        assert!(tlas_lease.retained_bytes() >= scene.result_bytes);
        list.keep_dxr(blas_lease);
        list.keep_dxr(tlas_lease);
        drop(external);
        drop(top);
        let output = rays_at(h, &list, scene.host_gpu_va);
        submit(h, &list);
        check_hits(&output, [Some(X), None]);
        list.reset();
        assert!(
            h.dxr()
                .unwrap()
                .lock()
                .unwrap()
                .current_tlas_gpu_va()
                .is_none()
        );
    });
}

mod independent_oracle {
    use super::*;
    use crate::dxr::accel::{BlasHandle, DxrHostEngine, TlasHandle};
    use crate::dxr::{DxrConfig, DxrError};
    use std::mem::{ManuallyDrop, size_of_val};
    use std::sync::{Arc, MutexGuard};

    static SERIAL: Mutex<()> = Mutex::new(());
    const X: u64 = 0x10_0000;
    const Y: u64 = 0x20_0000;
    const Z: u64 = 0x30_0000;
    const INSTANCE_ID: u32 = 73;

    struct Fixture {
        host: &'static Host,
        _serial: MutexGuard<'static, ()>,
    }

    impl Fixture {
        fn new() -> Option<Self> {
            Self::with_budget(64 << 20)
        }

        fn with_budget(bytes: u64) -> Option<Self> {
            let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let strict = std::env::var_os("VICTORY_STRICT_RTX").is_some_and(|v| v == "1");
            let Some(host) = host() else {
                assert!(!strict, "strict RTX requires an actual D3D12 host");
                eprintln!("SKIP dxr_lifecycle_tests: no D3D12 host (strict gate disabled)");
                return None;
            };
            let desc = unsafe {
                host.adapter
                    .as_ref()
                    .expect("host adapter identity")
                    .GetDesc1()
            }
            .expect("adapter description");
            let end = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..end]);
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            let supported = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            }
            .is_ok()
                && options.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
            let hardware = desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0;
            if strict {
                assert!(
                    hardware && desc.VendorId == 0x10de && name.contains("RTX 5060 Ti"),
                    "strict RTX requires the NVIDIA RTX 5060 Ti, found {name}"
                );
                assert!(supported, "strict RTX requires DXR Tier 1.1 on {name}");
            } else if !hardware || !supported {
                eprintln!("SKIP dxr_lifecycle_tests: {name} is not hardware DXR 1.1");
                return None;
            }
            eprintln!(
                "dxr_lifecycle_tests adapter={name}; tier=1.1; strict={strict}; debug_info_queue={}",
                host.messages.is_some()
            );
            let config = DxrConfig {
                enabled: true,
                use_rebar: false,
                vram_budget_bytes: bytes,
                ..DxrConfig::default()
            };
            // Initialize explicitly without changing process flags. Retirement uses
            // the real originating host's engine, not a fixture-local substitute.
            let engine = host
                .dxr
                .get_or_init(|| {
                    Some(Mutex::new(
                        DxrHostEngine::new(&host.device, config, false).expect("DXR engine"),
                    ))
                })
                .as_ref()
                .expect("DXR engine was disabled before this isolated test gate");
            *engine.lock().unwrap_or_else(|e| e.into_inner()) =
                DxrHostEngine::new(&host.device, config, false).expect("fresh isolated DXR engine");
            Some(Self {
                host,
                _serial: serial,
            })
        }

        fn engine(&self) -> MutexGuard<'_, DxrHostEngine> {
            self.host
                .dxr()
                .expect("fixture engine")
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        }

        fn list(&self) -> HostList {
            self.host.new_list().expect("actual HostList")
        }

        fn bytes(&self) -> u64 {
            self.engine().stats().vram_used_bytes
        }

        fn ready(&self) -> Option<u64> {
            self.engine().current_tlas_gpu_va()
        }

        fn view(&self, list: &HostList) -> Option<u64> {
            let engine = self.engine();
            list.with_dxr_recording(|recording| {
                engine.acquire_tlas_recorded(recording).map(|(va, _)| va)
            })
        }

        fn blas(&self, list: &HostList, key: u64, x: f32, update: bool, frame: u64) -> BlasHandle {
            let bytes = rdna_blas(x, 1);
            let mut engine = self.engine();
            list.with_dxr_recording(|recording| {
                engine.ingest_rdna_blas_recorded(recording, &list.list, key, &bytes, update, frame)
            })
            .expect("record managed BLAS")
            .expect("one decoded triangle")
        }

        fn tlas(&self, list: &HostList, key: u64, update: bool) -> Option<TlasHandle> {
            let bytes = rdna_tlas(key);
            let mut engine = self.engine();
            list.with_dxr_recording(|recording| {
                engine.ingest_rdna_tlas_recorded(recording, &list.list, &bytes, update)
            })
            .expect("record managed TLAS")
        }

        fn scene(&self, list: &HostList, key: u64, x: f32, frame: u64) -> (BlasHandle, TlasHandle) {
            let blas = self.blas(list, key, x, true, frame);
            let tlas = self.tlas(list, key, true).expect("resolved owned BLAS");
            assert_eq!(blas.host_gpu_va & 255, 0);
            assert_eq!(tlas.host_gpu_va & 255, 0);
            (blas, tlas)
        }

        fn dummy(&self, list: &HostList) -> u64 {
            let mut engine = self.engine();
            list.with_dxr_recording(|recording| {
                engine.ensure_dummy_tlas_recorded(recording, &list.list)
            })
            .expect("record or reuse owned dummy")
        }

        fn reuse(&self, list: &HostList, key: u64, update: bool, frame: u64) -> bool {
            let mut engine = self.engine();
            list.with_dxr_recording(|recording| {
                engine.reuse_blas_recorded(recording, key, frame, update)
            })
        }

        /// Drive Host::submit, including its late/cut route. Callers close every
        /// list first and retain all recordings and ray resources until completion.
        fn submit(&self, runs: &[&HostList], parts: &[usize], late: bool) -> (u64, Option<Sent>) {
            let before = *self
                .host
                .submitted
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let submitted = self.host.submit(runs, parts, late);
            let (after, resources) = if let Some((guard, resources)) = submitted {
                let after = *guard;
                drop(guard);
                (after, Some(resources))
            } else {
                let after = *self
                    .host
                    .submitted
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                (after, None)
            };
            assert!(
                after > before,
                "fixture must actually enqueue and signal native work"
            );
            (after, resources)
        }

        fn complete(&self, target: u64) {
            // Test-only completion wait; no production waits or queue reordering.
            unsafe {
                let event = CreateEventW(None, false, false, None).expect("test completion event");
                self.host
                    .fence
                    .SetEventOnCompletion(target, event)
                    .expect("track host completion");
                let waited = WaitForSingleObject(event, 30_000);
                windows::Win32::Foundation::CloseHandle(event).expect("close test event");
                assert_eq!(
                    waited,
                    windows::Win32::Foundation::WAIT_OBJECT_0,
                    "GPU completion timeout"
                );
                let completed = self.host.fence.GetCompletedValue();
                assert_ne!(
                    completed,
                    u64::MAX,
                    "removed-device sentinel is not completion"
                );
                assert!(
                    completed >= target,
                    "originating host fence must reach the submitted value"
                );
                self.host
                    .device
                    .GetDeviceRemovedReason()
                    .expect("healthy host GPU");
            }
        }

        fn run(&self, runs: &[&HostList], parts: &[usize], late: bool) -> u64 {
            let (fence, resources) = self.submit(runs, parts, late);
            self.complete(fence);
            drop(resources);
            fence
        }
    }

    fn put_word(bytes: &mut [u8], word: usize, value: u32) {
        bytes[word * 4..word * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// A deliberately small unpacked RDNA fixture, independently encoded from
    /// the committed decoder's wire layout. Triangle zero selects vertices 0,1,2.
    fn rdna_blas(x: f32, triangles: usize) -> Vec<u8> {
        let mut bytes = vec![0; 64 + triangles * 64];
        put_word(&mut bytes, 0, 6 | (0x8000 << 16));
        put_word(&mut bytes, 1, triangles as u32);
        put_word(&mut bytes, 3, triangles as u32);
        put_word(&mut bytes, 13, 64);
        for triangle in 0..triangles {
            for (index, value) in [x - 1.0, -1.0, 2.0, x + 1.0, -1.0, 2.0, x, 1.0, 2.0]
                .into_iter()
                .enumerate()
            {
                put_word(&mut bytes, 16 + triangle * 16 + index, value.to_bits());
            }
            put_word(&mut bytes, 16 + triangle * 16 + 15, 9); // i=1, j=2, first=0
        }
        bytes
    }

    fn rdna_tlas(key: u64) -> Vec<u8> {
        assert_eq!(key & 255, 0);
        let mut bytes = vec![0; 192];
        put_word(&mut bytes, 0, 6);
        put_word(&mut bytes, 1, 2);
        put_word(&mut bytes, 3, 1);
        put_word(&mut bytes, 13, 64);
        for diagonal in [0, 5, 10] {
            put_word(&mut bytes, 16 + diagonal, 1.0_f32.to_bits());
        }
        put_word(&mut bytes, 16 + 12, INSTANCE_ID | (255 << 24));
        put_word(&mut bytes, 16 + 15, (key >> 8) as u32);
        put_word(&mut bytes, 16 + 16, (key >> 40) as u32);
        bytes
    }

    const QUERY: &str = r#"
#define RS "SRV(t0), UAV(u0)"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint4> answers : register(u0);
[RootSignature(RS)]
[numthreads(3, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayDesc ray;
    ray.Origin = float3(float(tid.x) * 4.0, 0, 0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0.001;
    ray.TMax = 10;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    while (query.Proceed()) {}
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        answers[tid.x] = uint4(1, asuint(query.CommittedRayT()),
            query.CommittedInstanceID(), query.CommittedPrimitiveIndex());
    } else {
        answers[tid.x] = uint4(0, 0, 0, 0);
    }
}
"#;

    struct RayReadback {
        _root: ID3D12RootSignature,
        _pipeline: ID3D12PipelineState,
        _output: ID3D12Resource,
        _seed: ID3D12Resource,
        readback: ID3D12Resource,
    }

    fn buffer(
        host: &Host,
        heap: D3D12_HEAP_TYPE,
        state: D3D12_RESOURCE_STATES,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> ID3D12Resource {
        let mut resource = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut resource,
                )
                .expect("test ray buffer");
        }
        resource.expect("created buffer")
    }

    impl RayReadback {
        fn record(f: &Fixture, list: &HostList) -> Self {
            Self::record_with_va(f, list, None)
        }

        /// Explicit VA is used only for a recording-owned dummy or a raw fixture
        /// whose external owner is retained by the caller through completion.
        fn record_with_va(f: &Fixture, list: &HostList, explicit_va: Option<u64>) -> Self {
            // Compile an independent oracle. No translated shader, application PSO,
            // shader cache, or pre-existing test implementation is used or edited.
            let temp = tempfile::tempdir().expect("ray fixture directory");
            let source = temp.path().join("lifecycle.hlsl");
            std::fs::write(&source, QUERY).expect("write test-only RayQuery oracle");
            let compile = |target: &str, entry: &str, filename: &str| {
                let output = temp.path().join(filename);
                let result = std::process::Command::new("dxc")
                    .arg(&source)
                    .args(["-T", target, "-E", entry, "-Fo"])
                    .arg(&output)
                    .output()
                    .expect("DXC on PATH is required for the independent GPU ray oracle");
                assert!(
                    result.status.success(),
                    "DXC {target}: {}",
                    String::from_utf8_lossy(&result.stderr)
                );
                std::fs::read(output).expect("compiled ray oracle")
            };
            let rootsig = compile("rootsig_1_1", "RS", "root.bin");
            let shader = compile("cs_6_5", "main", "query.dxil");
            let root: ID3D12RootSignature =
                unsafe { f.host.device.CreateRootSignature(0, &rootsig) }
                    .expect("independent ray root signature");
            let mut pipeline_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: shader.as_ptr().cast(),
                    BytecodeLength: shader.len(),
                },
                ..Default::default()
            };
            let pipeline_result = unsafe {
                f.host
                    .device
                    .CreateComputePipelineState::<ID3D12PipelineState>(&pipeline_desc)
            };
            unsafe { ManuallyDrop::drop(&mut pipeline_desc.pRootSignature) };
            let pipeline = pipeline_result.expect("independent ray compute pipeline");
            let output = buffer(
                f.host,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            );
            let readback = buffer(
                f.host,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_FLAG_NONE,
            );
            let seed = buffer(
                f.host,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                D3D12_RESOURCE_FLAG_NONE,
            );
            unsafe {
                for resource in [&seed, &readback] {
                    let mut mapped = std::ptr::null_mut();
                    resource
                        .Map(
                            0,
                            Some(&D3D12_RANGE { Begin: 0, End: 0 }),
                            Some(&mut mapped),
                        )
                        .unwrap();
                    mapped.cast::<u8>().write_bytes(0xcd, 48);
                    resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 48 }));
                }
            }
            let va = if let Some(va) = explicit_va {
                assert_ne!(va, 0);
                va
            } else {
                let engine = f.engine();
                let (va, lease) = list
                    .with_dxr_recording(|recording| engine.acquire_tlas_recorded(recording))
                    .expect("ray must bind a selected local or retired owned scene");
                drop(engine);
                list.keep_dxr(lease);
                va
            };
            unsafe {
                list.list.CopyBufferRegion(&output, 0, &seed, 0, 48);
                super::transition(
                    list,
                    &output,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pipeline);
                list.list.SetComputeRootShaderResourceView(0, va);
                list.list
                    .SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
                let mut barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: ManuallyDrop::new(Some(output.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        }),
                    },
                    ..Default::default()
                };
                list.list.ResourceBarrier(std::slice::from_ref(&barrier));
                ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
                list.list.CopyBufferRegion(&readback, 0, &output, 0, 48);
                // Restore the initial state so this executable list can replay.
                let mut barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: ManuallyDrop::new(Some(output.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                        }),
                    },
                    ..Default::default()
                };
                list.list.ResourceBarrier(std::slice::from_ref(&barrier));
                ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
            }
            list.keep(&root);
            list.keep(&pipeline);
            list.keep(&output);
            list.keep(&seed);
            list.keep(&readback);
            Self {
                _root: root,
                _pipeline: pipeline,
                _output: output,
                _seed: seed,
                readback,
            }
        }

        /// Must be called after the originating host's submitted fence completes.
        fn expect(&self, hits: [bool; 3]) {
            unsafe {
                let mut mapped = std::ptr::null_mut();
                self.readback
                    .Map(
                        0,
                        Some(&D3D12_RANGE { Begin: 0, End: 48 }),
                        Some(&mut mapped),
                    )
                    .expect("map completed ray result");
                let result = std::slice::from_raw_parts(mapped.cast::<u32>(), 12).to_vec();
                self.readback
                    .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                eprintln!("independent_gpu_ray_outputs expected={hits:?} actual_u32={result:?}");
                for (index, hit) in hits.into_iter().enumerate() {
                    let words = &result[index * 4..index * 4 + 4];
                    if hit {
                        assert_eq!(
                            words,
                            &[1, 2.0_f32.to_bits(), INSTANCE_ID, 0],
                            "ray at x={}",
                            index * 4
                        );
                    } else {
                        assert_eq!(words, &[0, 0, 0, 0], "ray at x={} must miss", index * 4);
                    }
                }
            }
        }
    }

    #[test]
    fn pending_journals_are_local_and_cancellation_allows_same_frame_rebuild() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let a = f.list();
            let b = f.list();
            let baseline = f.bytes();
            let dummy = f.dummy(&a);
            assert_ne!(dummy, 0);
            assert_eq!(
                f.dummy(&a),
                dummy,
                "same recording can reuse its preceding dummy build"
            );
            assert_eq!(
                f.view(&b),
                None,
                "a foreign recording cannot borrow a pending dummy"
            );
            let (first, scene) = f.scene(&a, X, 0.0, 7);
            assert_eq!(f.view(&a), Some(scene.host_gpu_va));
            assert_eq!(f.ready(), None);
            assert!(
                !f.reuse(&b, X, true, 7),
                "pending same-frame build cannot suppress another recording"
            );
            assert!(
                f.tlas(&b, X, true).is_none(),
                "all unresolved instances yield no live TLAS"
            );
            let second = f.blas(&b, X, 4.0, true, 7);
            assert_ne!(second.host_gpu_va, first.host_gpu_va);
            a.close();
            b.close();
            a.cancel_dxr_recording();
            b.cancel_dxr_recording();
            drop((a, b));
            assert_eq!(f.ready(), None);
            assert_eq!(
                f.bytes(),
                baseline,
                "cancelled recordings release all charged pins"
            );
            let rebuilt = f.list();
            assert!(!f.reuse(&rebuilt, X, true, 7));
            assert!(!f.blas(&rebuilt, X, 0.0, true, 7).was_refit);
            rebuilt.close();
        });
    }

    #[test]
    fn unsubmitted_reset_and_final_drop_do_not_publish_and_com_reuse_is_fresh() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let list = f.list();
            let pointer = list.list.as_raw();
            f.scene(&list, X, 0.0, 1);
            list.close();
            list.reset();
            assert_eq!(
                list.list.as_raw(),
                pointer,
                "exercise reuse of the physical COM list"
            );
            assert_eq!(
                f.view(&list),
                None,
                "reset creates an empty recording scope"
            );
            assert_eq!(f.bytes(), 0);
            assert!(!f.reuse(&list, X, true, 1));
            f.scene(&list, X, 4.0, 1);
            list.close();
            drop(list);
            assert_eq!(
                f.ready(),
                None,
                "close and exclusive unsubmitted destruction prove nothing"
            );
            assert!(f.engine().lookup_blas(X).is_none());
            assert_eq!(f.bytes(), 0);
        });
    }

    #[test]
    fn local_build_precedes_ray_and_only_real_reset_publishes_persistent_bytes() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let list = f.list();
            let (blas, tlas) = f.scene(&list, X, 0.0, 1);
            let ray = RayReadback::record(&f, &list);
            let recording_bytes = f.bytes();
            list.close();
            f.run(&[&list], &[], false);
            ray.expect([true, false, false]);
            assert_eq!(
                f.ready(),
                None,
                "completion alone leaves an executable recording private"
            );
            let observer = f.list();
            assert_eq!(f.view(&observer), None);
            list.reset();
            assert_eq!(f.ready(), Some(tlas.host_gpu_va));
            assert_eq!(f.view(&observer), Some(tlas.host_gpu_va));
            assert_eq!(
                f.bytes(),
                blas.result_bytes + tlas.result_bytes,
                "retirement retains persistent results exactly once, with no staging or scratch"
            );
            assert!(recording_bytes > f.bytes());
            observer.close();
            list.close();
        });
    }

    #[test]
    fn retired_blas_is_ingested_by_later_tlas_and_known_ray_hits() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let producer = f.list();
            let blas = f.blas(&producer, X, 0.0, true, 1);
            producer.close();
            f.run(&[&producer], &[], false);
            assert!(f.engine().lookup_blas(X).is_none());
            producer.reset();
            assert_eq!(
                f.engine().lookup_blas(X).unwrap().host_gpu_va,
                blas.host_gpu_va
            );
            let consumer = f.list();
            assert!(f.tlas(&consumer, X, true).is_some());
            let ray = RayReadback::record(&f, &consumer);
            consumer.close();
            f.run(&[&consumer], &[], true);
            ray.expect([true, false, false]);
            consumer.reset();
            assert!(f.ready().is_some());
            producer.close();
            consumer.close();
        });
    }

    #[test]
    fn retired_dummy_is_reused_and_gpu_rays_all_miss() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let producer = f.list();
            let dummy = f.dummy(&producer);
            producer.close();
            f.run(&[&producer], &[], true);
            producer.reset();
            assert_eq!(f.ready(), None, "dummy never becomes ambient's live scene");
            let consumer = f.list();
            let selected_dummy = f.dummy(&consumer);
            assert_eq!(selected_dummy, dummy, "at most one retired dummy is needed");
            let ray = RayReadback::record_with_va(&f, &consumer, Some(selected_dummy));
            consumer.close();
            f.run(&[&consumer], &[], false);
            ray.expect([false, false, false]);
            producer.close();
        });
    }

    #[test]
    fn early_consumer_executes_before_pending_producer_and_keeps_its_dummy() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let producer = f.list();
            f.scene(&producer, X, 0.0, 1);
            producer.close();
            let consumer = f.list();
            assert!(
                f.tlas(&consumer, X, true).is_none(),
                "an already recorded foreign producer is still pending"
            );
            let dummy = f.dummy(&consumer);
            let miss = RayReadback::record_with_va(&f, &consumer, Some(dummy));
            consumer.close();
            assert_eq!(f.ready(), None);
            f.run(&[&consumer], &[], true);
            miss.expect([false, false, false]);
            f.run(&[&producer], &[], true);
            producer.reset();
            f.run(&[&consumer], &[], true);
            miss.expect([false, false, false]);
            let later = f.list();
            let hit = RayReadback::record(&f, &later);
            later.close();
            f.run(&[&later], &[], false);
            hit.expect([true, false, false]);
            producer.close();
        });
    }

    #[test]
    fn detached_host_owner_survives_replacement_and_publishes_on_completed_final_drop() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            // This models ownership transfer at the HostList boundary. It deliberately
            // does not claim coverage of the guest wrapper's actual detach/reset API.
            let mut attached = Some(Arc::new(f.list()));
            let scene = f.scene(attached.as_ref().unwrap(), X, 0.0, 1).1;
            attached.as_ref().unwrap().close();
            let detached = attached.take().unwrap();
            attached = Some(Arc::new(f.list()));
            assert_eq!(f.view(attached.as_ref().unwrap()), None);
            f.run(&[&detached], &[], true);
            assert_eq!(f.ready(), None);
            assert!(f.bytes() > 0);
            drop(detached);
            assert_eq!(
                f.ready(),
                Some(scene.host_gpu_va),
                "exclusive completed destruction retires producer"
            );
            let replacement = attached.take().unwrap();
            let ray = RayReadback::record(&f, &replacement);
            replacement.close();
            f.run(&[&replacement], &[], false);
            ray.expect([true, false, false]);
        });
    }

    #[test]
    fn reverse_recording_order_uses_actual_late_cut_execution_order_at_retirement() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let recorded_first = f.list();
            let (new_blas, new_scene) = f.scene(&recorded_first, X, 4.0, 2);
            let recorded_second = f.list();
            let (old_blas, _) = f.scene(&recorded_second, X, 0.0, 1);
            assert_ne!(old_blas.host_gpu_va, new_blas.host_gpu_va);
            recorded_first.close();
            recorded_second.close();
            // Cuts force two actual ExecuteCommandLists calls in the late route.
            f.run(&[&recorded_second, &recorded_first], &[1], true);
            assert_eq!(f.ready(), None);
            recorded_first.reset();
            recorded_second.reset();
            assert_eq!(f.ready(), Some(new_scene.host_gpu_va));
            assert_eq!(
                f.engine().lookup_blas(X).unwrap().host_gpu_va,
                new_blas.host_gpu_va
            );
            let consumer = f.list();
            let ray = RayReadback::record(&f, &consumer);
            consumer.close();
            f.run(&[&consumer], &[], false);
            ray.expect([false, true, false]);
            recorded_first.close();
            recorded_second.close();
        });
    }

    #[test]
    fn trim_cannot_allow_an_older_outstanding_producer_to_resurrect_a_blas() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let old = f.list();
            f.blas(&old, X, 0.0, true, 1);
            let new = f.list();
            f.blas(&new, X, 4.0, true, 2);
            old.close();
            new.close();
            f.run(&[&old, &new], &[1], true);
            new.reset();
            assert!(f.engine().lookup_blas(X).is_some());
            assert_eq!(f.engine().trim_unused(100, 0), 1);
            assert!(f.engine().lookup_blas(X).is_none());
            old.reset();
            assert!(
                f.engine().lookup_blas(X).is_none(),
                "trim does not erase the supersession watermark"
            );
            assert_eq!(f.bytes(), 0);
            old.close();
            new.close();
        });
    }

    #[test]
    fn legal_completed_replay_stays_private_until_final_reset() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let producer = f.list();
            let scene = f.scene(&producer, X, 0.0, 1).1;
            let ray = RayReadback::record(&f, &producer);
            producer.close();
            let first = f.run(&[&producer], &[], true);
            ray.expect([true, false, false]);
            assert_eq!(f.ready(), None);
            let replay = f.run(&[&producer], &[], true);
            assert!(
                replay > first,
                "legal replay actually gets a newer host fence"
            );
            ray.expect([true, false, false]);
            assert_eq!(f.ready(), None, "a completed replay is still executable");
            producer.reset();
            assert_eq!(f.ready(), Some(scene.host_gpu_va));
            producer.close();
        });
    }

    #[test]
    fn cancelled_candidate_refit_releases_y_and_preserves_exact_x_scene() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let source = f.list();
            let published = f.scene(&source, X, 0.0, 1).1;
            source.close();
            f.run(&[&source], &[], false);
            source.reset();
            let baseline = f.bytes();
            let candidate = f.list();
            let first = f.tlas(&candidate, X, true).unwrap();
            assert_ne!(
                first.host_gpu_va, published.host_gpu_va,
                "published TLAS is immutable"
            );
            // Acquire both dependency views, as geometry bindings can bracket a refit.
            let before = RayReadback::record(&f, &candidate);
            f.blas(&candidate, Y, 4.0, true, 2);
            let changed = f.tlas(&candidate, Y, true).unwrap();
            assert!(
                changed.was_refit,
                "compatible local TLAS uses the update path"
            );
            let after = RayReadback::record(&f, &candidate);
            assert_eq!(f.ready(), Some(published.host_gpu_va));
            assert!(f.bytes() > baseline);
            candidate.close();
            candidate.cancel_dxr_recording();
            drop(candidate);
            drop((before, after));
            assert_eq!(
                f.bytes(),
                baseline,
                "candidate and both dependency sets lose their final pins"
            );
            assert!(f.engine().lookup_blas(Y).is_none());
            let consumer = f.list();
            let ray = RayReadback::record(&f, &consumer);
            consumer.close();
            f.run(&[&consumer], &[], false);
            ray.expect([true, false, false]);
            source.close();
        });
    }

    #[test]
    fn old_recorded_x_consumer_survives_y_then_z_supersession_with_exact_pin_bytes() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let source = f.list();
            let (x_blas, x_tlas) = f.scene(&source, X, 0.0, 1);
            source.close();
            f.run(&[&source], &[], false);
            source.reset();
            let old_consumer = f.list();
            let old_ray = RayReadback::record(&f, &old_consumer);
            old_consumer.close();
            let replacement = f.list();
            let y = f.scene(&replacement, Y, 4.0, 2).1;
            replacement.close();
            f.run(&[&replacement], &[], true);
            replacement.reset();
            assert_eq!(f.ready(), Some(y.host_gpu_va));
            let next = f.list();
            let (z_blas, z_tlas) = f.scene(&next, Z, 8.0, 3);
            next.close();
            f.run(&[&next], &[], false);
            next.reset();
            assert!(f.engine().evict_blas(X));
            assert!(f.engine().evict_blas(Y));
            assert_eq!(
                f.bytes(),
                x_blas.result_bytes
                    + x_tlas.result_bytes
                    + z_blas.result_bytes
                    + z_tlas.result_bytes,
                "only the old executable bind and latest scene own these persistent allocations"
            );
            f.run(&[&old_consumer], &[], true);
            old_ray.expect([true, false, false]);
            old_consumer.reset();
            assert_eq!(
                f.bytes(),
                z_blas.result_bytes + z_tlas.result_bytes,
                "X releases only after its consumer retires"
            );
            let latest = f.list();
            let ray = RayReadback::record(&f, &latest);
            latest.close();
            f.run(&[&latest], &[], false);
            ray.expect([false, false, true]);
            source.close();
            replacement.close();
            next.close();
            old_consumer.close();
        });
    }

    #[test]
    fn managed_blas_refit_uses_distinct_destination_and_old_scene_remains_immutable() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let source = f.list();
            let (x, original_scene) = f.scene(&source, X, 0.0, 1);
            source.close();
            f.run(&[&source], &[], false);
            source.reset();
            let old = f.list();
            let old_ray = RayReadback::record(&f, &old);
            old.close();
            let changed = f.list();
            let y = f.blas(&changed, X, 4.0, true, 2);
            assert!(y.was_refit);
            assert_ne!(
                y.host_gpu_va, x.host_gpu_va,
                "managed BLAS refit is out of place"
            );
            let updated_scene = f.tlas(&changed, X, true).unwrap();
            assert_ne!(updated_scene.host_gpu_va, original_scene.host_gpu_va);
            let new_ray = RayReadback::record(&f, &changed);
            changed.close();
            f.run(&[&changed], &[], true);
            new_ray.expect([false, true, false]);
            changed.reset();
            f.run(&[&old], &[], false);
            old_ray.expect([true, false, false]);
            source.close();
            changed.close();
        });
    }

    #[test]
    fn budget_rejection_preserves_prior_ready_view_and_releases_failed_candidate_pins() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::with_budget(1 << 20) else {
                return;
            };
            let source = f.list();
            let scene = f.scene(&source, X, 0.0, 1).1;
            source.close();
            f.run(&[&source], &[], false);
            source.reset();
            let baseline = f.bytes();
            let candidate = f.list();
            let raw = rdna_blas(4.0, 65_536);
            let result = {
                let mut engine = f.engine();
                candidate.with_dxr_recording(|recording| {
                    engine.ingest_rdna_blas_recorded(recording, &candidate.list, X, &raw, true, 2)
                })
            };
            assert!(
                matches!(result, Err(DxrError::BudgetExceeded { .. })),
                "oversized replacement must hit budget"
            );
            assert_eq!(f.ready(), Some(scene.host_gpu_va));
            assert_eq!(f.view(&candidate), Some(scene.host_gpu_va));
            candidate.close();
            candidate.cancel_dxr_recording();
            drop(candidate);
            assert_eq!(f.bytes(), baseline);
            let consumer = f.list();
            let ray = RayReadback::record(&f, &consumer);
            consumer.close();
            f.run(&[&consumer], &[], false);
            ray.expect([true, false, false]);
            source.close();
        });
    }

    #[test]
    fn disabling_dynamic_updates_requires_a_fresh_full_build() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let dynamic = f.list();
            let original = f.blas(&dynamic, X, 0.0, true, 1);
            dynamic.close();
            f.run(&[&dynamic], &[], false);
            dynamic.reset();
            let next = f.list();
            assert!(
                !f.reuse(&next, X, false, 1),
                "same-frame dedup respects the changed update policy"
            );
            let before = f.engine().stats().blas_builds;
            let rebuilt = f.blas(&next, X, 4.0, false, 1);
            assert!(!rebuilt.was_refit);
            assert_ne!(rebuilt.host_gpu_va, original.host_gpu_va);
            assert_eq!(f.engine().stats().blas_builds, before + 1);
            f.tlas(&next, X, false).unwrap();
            let ray = RayReadback::record(&f, &next);
            next.close();
            f.run(&[&next], &[], false);
            ray.expect([false, true, false]);
            dynamic.close();
        });
    }

    #[test]
    fn submitted_local_tlas_refit_has_exact_x_then_y_ray_results() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let source = f.list();
            let old_scene = f.scene(&source, X, 0.0, 1).1;
            source.close();
            f.run(&[&source], &[], false);
            source.reset();
            let candidate = f.list();
            let first = f.tlas(&candidate, X, true).unwrap();
            assert_ne!(first.host_gpu_va, old_scene.host_gpu_va);
            let x_ray = RayReadback::record(&f, &candidate);
            f.blas(&candidate, Y, 4.0, true, 2);
            let final_scene = f.tlas(&candidate, Y, true).unwrap();
            assert!(final_scene.was_refit);
            let y_ray = RayReadback::record(&f, &candidate);
            candidate.close();
            f.run(&[&candidate], &[], false);
            x_ray.expect([true, false, false]);
            y_ray.expect([false, true, false]);
            assert_eq!(f.ready(), Some(old_scene.host_gpu_va));
            candidate.reset();
            assert_eq!(f.ready(), Some(final_scene.host_gpu_va));
            let later = f.list();
            let ray = RayReadback::record(&f, &later);
            later.close();
            f.run(&[&later], &[], true);
            ray.expect([false, true, false]);
            source.close();
            candidate.close();
        });
    }

    #[test]
    fn raw_external_blas_owners_are_retained_through_ordered_build_trace_and_safe_refit() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            let config = DxrConfig {
                enabled: true,
                use_rebar: false,
                ..DxrConfig::default()
            };
            // External BLAS ownership is deliberately separate from the raw TLAS
            // engine. The raw signature never implies ownership of an arbitrary VA.
            let mut external = DxrHostEngine::new(&f.host.device, config, false).unwrap();
            let mut raw = DxrHostEngine::new(&f.host.device, config, false).unwrap();
            let first = f.list();
            let vertices_x = [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]];
            let x = external
                .record_build_blas(&first.list, X, &vertices_x, true, true, 1)
                .unwrap();
            let instance = |va| D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _bitfield1: INSTANCE_ID | (255 << 24),
                AccelerationStructure: va,
                ..Default::default()
            };
            let scene = raw
                .record_build_tlas(&first.list, &[instance(x.host_gpu_va)], true)
                .unwrap();
            let x_ray = RayReadback::record_with_va(&f, &first, Some(scene.host_gpu_va));
            first.close();
            f.run(&[&first], &[], false);
            x_ray.expect([true, false, false]);
            let second = f.list();
            let vertices_y = [[3.0, -1.0, 2.0], [5.0, -1.0, 2.0], [4.0, 1.0, 2.0]];
            let y = external
                .record_build_blas(&second.list, Y, &vertices_y, true, true, 2)
                .unwrap();
            // The earlier TLAS execution is complete before its caller-safe mutation.
            let changed = raw
                .record_build_tlas(&second.list, &[instance(y.host_gpu_va)], true)
                .unwrap();
            assert!(changed.was_refit);
            let y_ray = RayReadback::record_with_va(&f, &second, Some(changed.host_gpu_va));
            second.close();
            f.run(&[&second], &[], true);
            y_ray.expect([false, true, false]);
            // Drop executable native lists before their explicit raw external owners.
            drop((first, second, x_ray, y_ray));
            drop(raw);
            drop(external);
            assert_eq!(
                f.ready(),
                None,
                "unmanaged raw builds do not publish managed runtime scenes"
            );
        });
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn diagnostics_two_dxr_recordings_execute_in_distinct_native_timing_groups() {
        super::isolated(false, |_| {
            let Some(f) = Fixture::new() else { return };
            if !timing() {
                eprintln!(
                    "SKIP timing-group execution: run the separate VICTORY_GPU_TIMING=1 diagnostics gate"
                );
                return;
            }
            let first = f.list();
            f.scene(&first, X, 0.0, 1);
            let x_ray = RayReadback::record(&f, &first);
            first.close();
            let second = f.list();
            let final_scene = f.scene(&second, Y, 4.0, 2).1;
            let y_ray = RayReadback::record(&f, &second);
            second.close();
            assert_ne!(first.list.as_raw(), second.list.as_raw());
            let before = *f.host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let completed = f.run(&[&first, &second], &[], false);
            assert_eq!(
                completed - before,
                2,
                "two native timing groups each signal the originating host fence"
            );
            x_ray.expect([true, false, false]);
            y_ray.expect([false, true, false]);
            assert_eq!(f.ready(), None);
            second.reset();
            first.reset();
            assert_eq!(f.ready(), Some(final_scene.host_gpu_va));
            first.close();
            second.close();
            // This aggregate fence/execute check does NOT establish acceptance 7:
            // independently captured group membership and each recording's own receipt
            // must still be compared by recording identity once declarations exist.
        });
    }
}

#[test]
fn guest_wait_blocked_detached_producer_cannot_serve_earlier_consumer() {
    isolated(false, |h| {
        let ready = AtomicU32::new(0);
        let guest = Guest::new();
        // Guest WaitValue(address, EQUAL, 1) before any work puts all of
        // this producer's geometry in the blocked part of the actual list.
        let wait_value: extern "system" fn(This, u64, u32, u64) =
            unsafe { std::mem::transmute(slot(guest.list, 71)) };
        wait_value(guest.list, ready.as_ptr() as u64, 3, 1);
        guest.with(|producer| {
            blas(h, producer, X, 0.0);
        });
        guest.close();
        let parts = crate::list::detach_parts(&[guest.list]);
        assert_eq!(parts.len(), 1);
        let (waits, recordings, order) = &parts[0];
        assert_eq!(order, &[0]);
        assert_eq!(waits.len(), 1);
        assert!(!waits[0].met());
        guest.reset();
        let consumer = h.new_list().unwrap();
        assert!(tlas(h, &consumer, X).is_none());
        recorded(h, &consumer, |e, r| {
            e.ensure_dummy_tlas_recorded(r, &consumer.list)
        })
        .unwrap();
        let misses = trace(h, &consumer);
        submit(h, &consumer);
        check_hits(&misses, [None, None]);
        ready.store(1, Ordering::SeqCst);
        assert!(waits[0].met());
        execute(h, &[recordings[0].host()], &[], true);
        assert!(tlas(h, &h.new_list().unwrap(), X).is_none());
        drop(parts);
        let later = h.new_list().unwrap();
        tlas(h, &later, X).expect("retired BLAS usable in another list");
        let hits = trace(h, &later);
        submit(h, &later);
        check_hits(&hits, [Some(X), None]);
    });
}
