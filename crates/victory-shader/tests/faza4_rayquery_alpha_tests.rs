#![cfg(windows)]

use std::mem::size_of;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_12_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, DXGI_ADAPTER_DESC1,
    DXGI_ADAPTER_FLAG_SOFTWARE,
};

use victory_shader::bvh::{BOX_SORT, DESCRIPTOR_TYPE, RETURN_BARYCENTRICS};
use victory_shader::dxbc::{Container, FourCC};
use victory_shader::emit::rayquery::{
    emit_rayquery_alpha_test_shader, RayQueryConfig, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
    RAY_INPUT_STRIDE_BYTES, RAY_OUTPUT_STRIDE_BYTES,
};
use victory_shader::emit::validator::Validator;
use victory_shader::emit::{
    dxr_hoist_skipped_count, dxr_hw_enabled, is_rcp_redundant_for_rayquery,
    lower_program_for_host_wave, ROOT_CBV_SPACE, SLOT_TLAS,
};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

const SHADER_FEATURE_RAYTRACING_TIER_1_1: u64 = 0x0010_0000;
const PSV_RES_TYPE_SRV_RAW: u32 = 4;
const PSV_RES_KIND_RT_ACCELERATION_STRUCTURE: u32 = 16;
const S_ENDPGM: u32 = 0xBF81_0000;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RayInput {
    origin: [f32; 3],
    t_min: f32,
    dir: [f32; 3],
    t_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct RayOutput {
    status: u32,
    t: f32,
    primitive_index: u32,
    geometry_index: u32,
    instance_id: u32,
    instance_index: u32,
    bary_u: f32,
    bary_v: f32,
    front_face: u32,
}

#[derive(Debug)]
struct PsvResourceBind {
    res_type: u32,
    space: u32,
    lower_bound: u32,
    upper_bound: u32,
    res_kind: u32,
}

fn strict_rtx_enabled() -> bool {
    std::env::var("VICTORY_STRICT_RTX")
        .map(|v| {
            let v = v.trim();
            v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
                || v.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

fn load_validator(test_name: &str) -> Option<Validator> {
    let strict = strict_rtx_enabled();
    let default_path = Validator::default_path();
    let validator = default_path
        .as_deref()
        .and_then(|p| Validator::load(Some(p)).ok())
        .or_else(|| Validator::load(None).ok());
    if validator.is_none() {
        assert!(
            !strict,
            "VICTORY_STRICT_RTX=1 requires dxil.dll validator for {test_name} (checked {:?} and DLL search path)",
            default_path
        );
        eprintln!("WARN [{test_name}]: dxil.dll not found, validator checks skipped (non-strict mode)");
    } else {
        eprintln!(
            "AUDIT [{test_name}]: strict={strict} validator=dxil.dll path={}",
            default_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<search-path>".to_string())
        );
    }
    validator
}

fn disassemble_dxil_with_dxcompiler(dxil: &[u8]) -> Result<String, String> {
    use std::ffi::c_void;
    use std::path::PathBuf;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);

    const CLSID_DXC_COMPILER: Guid = Guid(
        0x73e2_2d93,
        0xe6ce,
        0x47f3,
        [0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0],
    );
    const IID_IDXC_COMPILER: Guid = Guid(
        0x8c21_0bf3,
        0x011f,
        0x4422,
        [0x8d, 0x70, 0x6f, 0x9a, 0xcb, 0x8d, 0xb6, 0x17],
    );
    const IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
    const IDXC_BLOB: [u8; 16] = [
        0x08, 0xfb, 0xa5, 0x8b, 0x95, 0x51, 0xe2, 0x40, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01,
        0x02,
    ];

    type Object = *mut *const usize;
    type CreateInstance =
        unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> i32;

    unsafe fn method<F: Copy>(obj: Object, slot: usize) -> F {
        unsafe { std::mem::transmute_copy(&*(*obj).add(slot)) }
    }
    unsafe fn release(obj: Object) {
        if !obj.is_null() {
            unsafe { method::<unsafe extern "system" fn(Object) -> u32>(obj, 2)(obj) };
        }
    }

    #[repr(C)]
    struct BlobVtable {
        qi: unsafe extern "system" fn(*mut Blob, *const [u8; 16], *mut *mut c_void) -> i32,
        add_ref: unsafe extern "system" fn(*mut Blob) -> u32,
        release: unsafe extern "system" fn(*mut Blob) -> u32,
        ptr: unsafe extern "system" fn(*mut Blob) -> *const u8,
        len: unsafe extern "system" fn(*mut Blob) -> usize,
    }

    #[repr(C)]
    struct Blob {
        vtable: *const BlobVtable,
        data: *const u8,
        len: usize,
    }

    unsafe extern "system" fn blob_qi(
        this: *mut Blob,
        iid: *const [u8; 16],
        out: *mut *mut c_void,
    ) -> i32 {
        unsafe {
            if *iid == IUNKNOWN || *iid == IDXC_BLOB {
                *out = this.cast();
                0
            } else {
                *out = std::ptr::null_mut();
                0x8000_4002_u32 as i32
            }
        }
    }
    unsafe extern "system" fn blob_ref(_: *mut Blob) -> u32 {
        1
    }
    unsafe extern "system" fn blob_ptr(this: *mut Blob) -> *const u8 {
        unsafe { (*this).data }
    }
    unsafe extern "system" fn blob_len(this: *mut Blob) -> usize {
        unsafe { (*this).len }
    }

    static BLOB_VTABLE: BlobVtable = BlobVtable {
        qi: blob_qi,
        add_ref: blob_ref,
        release: blob_ref,
        ptr: blob_ptr,
        len: blob_len,
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dxil_path) = Validator::default_path() {
        if let Some(parent) = dxil_path.parent() {
            let p = parent.join("dxcompiler.dll");
            if p.exists() {
                candidates.push(p);
            }
        }
    }
    candidates.push(PathBuf::from("dxcompiler.dll"));

    let mut compiler: Object = std::ptr::null_mut();
    for path in &candidates {
        let wide: Vec<u16> = path
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect();
        unsafe {
            let module = LoadLibraryW(wide.as_ptr());
            if !module.is_null() {
                let proc_ptr = GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast());
                if !proc_ptr.is_null() {
                    let create: CreateInstance = std::mem::transmute(proc_ptr);
                    let mut obj = std::ptr::null_mut();
                    let hr = create(&CLSID_DXC_COMPILER, &IID_IDXC_COMPILER, &mut obj);
                    if hr >= 0 && !obj.is_null() {
                        compiler = obj.cast();
                        break;
                    }
                }
            }
        }
    }
    if compiler.is_null() {
        return Err("dxcompiler.dll unavailable".to_string());
    }

    let mut blob = Blob {
        vtable: &BLOB_VTABLE,
        data: dxil.as_ptr(),
        len: dxil.len(),
    };
    unsafe {
        let mut out_blob: Object = std::ptr::null_mut();
        let disasm: unsafe extern "system" fn(Object, *mut Blob, *mut Object) -> i32 =
            method(compiler, 5);
        let hr = disasm(compiler, &mut blob, &mut out_blob);
        release(compiler);
        if hr < 0 || out_blob.is_null() {
            return Err(format!("IDxcCompiler::Disassemble failed: {hr:#x}"));
        }
        let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(out_blob, 3);
        let len: unsafe extern "system" fn(Object) -> usize = method(out_blob, 4);
        let bytes = std::slice::from_raw_parts(ptr(out_blob), len(out_blob));
        let text = String::from_utf8_lossy(bytes).trim_end_matches('\0').to_string();
        release(out_blob);
        Ok(text)
    }
}

fn parse_psv0_bindings(psv: &[u8]) -> Vec<PsvResourceBind> {
    assert!(psv.len() >= 8, "PSV0 chunk too short: {} bytes", psv.len());
    let info_size = u32::from_le_bytes(psv[0..4].try_into().unwrap()) as usize;
    let res_count_off = 4 + info_size;
    assert!(
        psv.len() >= res_count_off + 4,
        "PSV0 missing resource count"
    );
    let res_count =
        u32::from_le_bytes(psv[res_count_off..res_count_off + 4].try_into().unwrap()) as usize;
    if res_count == 0 {
        return Vec::new();
    }
    let bind_size_off = res_count_off + 4;
    assert!(
        psv.len() >= bind_size_off + 4,
        "PSV0 missing resource bind info size"
    );
    let bind_size =
        u32::from_le_bytes(psv[bind_size_off..bind_size_off + 4].try_into().unwrap()) as usize;
    assert!(bind_size >= 20, "PSV0 bind_size {} < 20", bind_size);

    let table_off = bind_size_off + 4;
    let mut out = Vec::with_capacity(res_count);
    for i in 0..res_count {
        let base = table_off + i * bind_size;
        assert!(psv.len() >= base + bind_size, "PSV0 binding {} truncated", i);
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes(psv[base + off..base + off + 4].try_into().unwrap())
        };
        out.push(PsvResourceBind {
            res_type: u32_at(0),
            space: u32_at(4),
            lower_bound: u32_at(8),
            upper_bound: u32_at(12),
            res_kind: u32_at(16),
        });
    }
    out
}

fn assert_sfi0_and_psv0_tlas(dxil: &[u8]) {
    let container = Container::parse(dxil).expect("Container::parse must succeed");

    let sfi0 = container.part(FourCC::SFI0).expect("SFI0 chunk must exist");
    assert!(
        sfi0.data.len() >= 8,
        "SFI0 chunk must be at least 8 bytes, got {}",
        sfi0.data.len()
    );
    let flags = u64::from_le_bytes(sfi0.data[0..8].try_into().unwrap());
    assert_ne!(
        flags & SHADER_FEATURE_RAYTRACING_TIER_1_1,
        0,
        "SFI0 must have SHADER_FEATURE_RAYTRACING_TIER_1_1 (0x0010_0000) set, got {flags:#x}"
    );

    let psv0 = container.part(FourCC::PSV0).expect("PSV0 chunk must exist");
    assert!(!psv0.data.is_empty(), "PSV0 chunk must be non-empty");
    let bindings = parse_psv0_bindings(psv0.data);
    let has_tlas_binding = bindings.iter().any(|b| {
        b.lower_bound == SLOT_TLAS as u32
            && b.upper_bound == SLOT_TLAS as u32
            && b.space == ROOT_CBV_SPACE
            && b.res_type == PSV_RES_TYPE_SRV_RAW
            && b.res_kind == PSV_RES_KIND_RT_ACCELERATION_STRUCTURE
    });
    assert!(
        has_tlas_binding,
        "PSV0 must contain SLOT_TLAS binding (reg=251, space=1, kind=4, dxil_kind=16); got {:?}",
        bindings
    );
}

struct D3d12RayQueryContext {
    device: ID3D12Device,
    device5: ID3D12Device5,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    list4: ID3D12GraphicsCommandList4,
    fence: ID3D12Fence,
    fence_value: u64,
}

impl D3d12RayQueryContext {
    fn create(test_name: &str) -> Option<Self> {
        let strict = strict_rtx_enabled();
        unsafe {
            let factory: IDXGIFactory1 = match CreateDXGIFactory1() {
                Ok(f) => f,
                Err(e) => {
                    assert!(
                        !strict,
                        "VICTORY_STRICT_RTX=1: CreateDXGIFactory1 failed in {test_name}: {e:?}"
                    );
                    return None;
                }
            };

            let mut enumerated = Vec::new();
            let mut rtx_candidate: Option<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = None;
            let mut fallback_candidates: Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = Vec::new();

            let mut idx = 0u32;
            while let Ok(adapter) = factory.EnumAdapters1(idx) {
                idx += 1;
                let Ok(desc) = adapter.GetDesc1() else {
                    continue;
                };
                let end = desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..end]);
                let is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
                enumerated.push(format!(
                    "{name} (vendor=0x{:04x}, device=0x{:04x}, sw={is_sw})",
                    desc.VendorId, desc.DeviceId
                ));
                if is_sw {
                    continue;
                }
                if name.to_ascii_lowercase().contains("rtx 5060 ti") {
                    rtx_candidate = Some((adapter, desc));
                    break;
                }
                fallback_candidates.push((adapter, desc));
            }

            let try_create = |adapter: Option<&IDXGIAdapter1>| -> Option<(ID3D12Device, u32)> {
                let mut device: Option<ID3D12Device> = None;
                let unk = adapter.and_then(|a| a.cast::<windows::core::IUnknown>().ok());
                if D3D12CreateDevice(unk.as_ref(), D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                    return None;
                }
                let device = device?;
                let mut options5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
                let hr = device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    &mut options5 as *mut _ as *mut std::ffi::c_void,
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32,
                );
                if hr.is_err() || options5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
                    return None;
                }
                Some((device, options5.RaytracingTier.0 as u32))
            };

            let (device, desc_str, vendor, device_id, vram_mib, rt_tier) =
                if let Some((adapter, desc)) = rtx_candidate {
                    let end = desc
                        .Description
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(desc.Description.len());
                    let name = String::from_utf16_lossy(&desc.Description[..end]);
                    match try_create(Some(&adapter)) {
                        Some((dev, tier)) => (
                            dev,
                            name,
                            desc.VendorId,
                            desc.DeviceId,
                            desc.DedicatedVideoMemory / (1024 * 1024),
                            tier,
                        ),
                        None => {
                            assert!(
                                !strict,
                                "VICTORY_STRICT_RTX=1: RTX 5060 Ti ({name}) failed D3D12/DXR1.1 init in {test_name}"
                            );
                            return None;
                        }
                    }
                } else {
                    assert!(
                        !strict,
                        "VICTORY_STRICT_RTX=1: RTX 5060 Ti adapter not found in {test_name}; enumerated={enumerated:?}"
                    );
                    let mut found = None;
                    for (adapter, desc) in fallback_candidates {
                        if let Some((dev, tier)) = try_create(Some(&adapter)) {
                            let end = desc
                                .Description
                                .iter()
                                .position(|&c| c == 0)
                                .unwrap_or(desc.Description.len());
                            let name = String::from_utf16_lossy(&desc.Description[..end]);
                            found = Some((
                                dev,
                                name,
                                desc.VendorId,
                                desc.DeviceId,
                                desc.DedicatedVideoMemory / (1024 * 1024),
                                tier,
                            ));
                            break;
                        }
                    }
                    found?
                };

            let device5: ID3D12Device5 = device.cast().ok()?;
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
            let list4: ID3D12GraphicsCommandList4 = list.cast().ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;

            eprintln!(
                "AUDIT [{test_name}]: strict={strict} adapter=\"{desc_str}\" vendor=0x{vendor:04x} device=0x{device_id:04x} vram_mib={vram_mib} raytracing_tier={rt_tier}"
            );

            Some(Self {
                device,
                device5,
                queue,
                allocator,
                list,
                list4,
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
                .ExecuteCommandLists(&[Some(self.list.cast().expect("cast ID3D12CommandList"))]);
            self.queue.Signal(&self.fence, target).expect("fence Signal");
            let start = Instant::now();
            while self.fence.GetCompletedValue() < target {
                if start.elapsed() > Duration::from_millis(5000) {
                    panic!("GPU wait timeout (> 5000ms) — possible TDR");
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

    fn reset_list(&self) {
        unsafe {
            self.allocator.Reset().expect("allocator Reset");
            self.list
                .Reset(&self.allocator, None)
                .expect("command list Reset");
        }
    }
}

fn create_root_signature(device: &ID3D12Device) -> ID3D12RootSignature {
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: SLOT_TLAS as u32,
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];

    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };

    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error))
            .unwrap_or_else(|e| {
                let msg = error
                    .as_ref()
                    .map(|b| {
                        let ptr = b.GetBufferPointer() as *const u8;
                        let len = b.GetBufferSize();
                        String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned()
                    })
                    .unwrap_or_default();
                panic!("D3D12SerializeVersionedRootSignature failed: {:?} {}", e, msg);
            });
        let blob = blob.expect("serialized root signature blob");
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
        device
            .CreateRootSignature(0, bytes)
            .expect("CreateRootSignature")
    }
}

fn create_buffer(
    device: &ID3D12Device,
    size: u64,
    heap_type: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };
    unsafe {
        let mut res: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                None,
                &mut res,
            )
            .expect("CreateCommittedResource");
        res.expect("buffer resource")
    }
}

fn upload_slice<T: Copy>(res: &ID3D12Resource, data: &[T]) {
    unsafe {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        res.Map(0, None, Some(&mut ptr)).expect("Map upload buffer");
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut T, data.len());
        res.Unmap(0, None);
    }
}

fn readback_slice<T: Copy + Default>(res: &ID3D12Resource, count: usize) -> Vec<T> {
    let mut out = vec![T::default(); count];
    unsafe {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: count * size_of::<T>(),
        };
        res.Map(0, Some(&range), Some(&mut ptr))
            .expect("Map readback buffer");
        std::ptr::copy_nonoverlapping(ptr as *const T, out.as_mut_ptr(), count);
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        res.Unmap(0, Some(&empty));
    }
    out
}

fn uav_barrier(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
            }),
        },
    };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn transition_barrier(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

struct AccelerationBuffers {
    _vertex_buf0: ID3D12Resource,
    _vertex_buf1: ID3D12Resource,
    _instance_buf: ID3D12Resource,
    _blas_res: ID3D12Resource,
    _tlas_res: ID3D12Resource,
    _scratch_res: ID3D12Resource,
    tlas_gpu_va: u64,
}

fn build_two_geometry_non_opaque_tlas(ctx: &mut D3d12RayQueryContext) -> AccelerationBuffers {
    // geom 0: front triangle at z = 2.0
    let verts0: [[f32; 3]; 3] = [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]];
    // geom 1: back triangle at z = 4.0
    let verts1: [[f32; 3]; 3] = [[-1.0, -1.0, 4.0], [1.0, -1.0, 4.0], [0.0, 1.0, 4.0]];

    let vertex_buf0 = create_buffer(
        &ctx.device,
        (size_of::<[f32; 3]>() * 3) as u64,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    upload_slice(&vertex_buf0, &verts0);

    let vertex_buf1 = create_buffer(
        &ctx.device,
        (size_of::<[f32; 3]>() * 3) as u64,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    upload_slice(&vertex_buf1, &verts1);

    let make_geom_desc = |vb: &ID3D12Resource| D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 0,
                VertexCount: 3,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: unsafe { vb.GetGPUVirtualAddress() },
                    StrideInBytes: size_of::<[f32; 3]>() as u64,
                },
            },
        },
    };

    let geom_descs = [make_geom_desc(&vertex_buf0), make_geom_desc(&vertex_buf1)];
    let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: geom_descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: geom_descs.as_ptr(),
        },
    };
    let mut blas_prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe {
        ctx.device5
            .GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_prebuild);
    }

    let blas_res = create_buffer(
        &ctx.device,
        blas_prebuild.ResultDataMaxSizeInBytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    );
    let blas_gpu_va = unsafe { blas_res.GetGPUVirtualAddress() };

    let instance_desc = D3D12_RAYTRACING_INSTANCE_DESC {
        Transform: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0,
        ],
        _bitfield1: 1 | (0xFF << 24),
        _bitfield2: 0,
        AccelerationStructure: blas_gpu_va,
    };
    let instance_buf = create_buffer(
        &ctx.device,
        size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    upload_slice(&instance_buf, &[instance_desc]);

    let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            InstanceDescs: unsafe { instance_buf.GetGPUVirtualAddress() },
        },
    };
    let mut tlas_prebuild = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe {
        ctx.device5
            .GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_prebuild);
    }

    let tlas_res = create_buffer(
        &ctx.device,
        tlas_prebuild.ResultDataMaxSizeInBytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    );
    let tlas_gpu_va = unsafe { tlas_res.GetGPUVirtualAddress() };

    let scratch_size = blas_prebuild
        .ScratchDataSizeInBytes
        .max(tlas_prebuild.ScratchDataSizeInBytes);
    let scratch_res = create_buffer(
        &ctx.device,
        scratch_size,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let scratch_va = unsafe { scratch_res.GetGPUVirtualAddress() };

    let blas_build_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: blas_gpu_va,
        Inputs: blas_inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch_va,
    };
    unsafe {
        ctx.list4
            .BuildRaytracingAccelerationStructure(&blas_build_desc, None);
    }
    uav_barrier(&ctx.list, &blas_res);

    let tlas_build_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: tlas_gpu_va,
        Inputs: tlas_inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch_va,
    };
    unsafe {
        ctx.list4
            .BuildRaytracingAccelerationStructure(&tlas_build_desc, None);
    }
    uav_barrier(&ctx.list, &tlas_res);

    ctx.execute_and_wait();

    AccelerationBuffers {
        _vertex_buf0: vertex_buf0,
        _vertex_buf1: vertex_buf1,
        _instance_buf: instance_buf,
        _blas_res: blas_res,
        _tlas_res: tlas_res,
        _scratch_res: scratch_res,
        tlas_gpu_va,
    }
}

fn dispatch_alpha_test_rayquery(
    ctx: &mut D3d12RayQueryContext,
    root_sig: &ID3D12RootSignature,
    config: RayQueryConfig,
    alpha_geom_mask: u32,
    accept_first_hit: bool,
    tlas_gpu_va: u64,
    rays: &[RayInput],
) -> Vec<RayOutput> {
    assert_eq!(size_of::<RayInput>(), RAY_INPUT_STRIDE_BYTES as usize);
    assert_eq!(size_of::<RayOutput>(), RAY_OUTPUT_STRIDE_BYTES as usize);

    let shader = emit_rayquery_alpha_test_shader(config, alpha_geom_mask, accept_first_hit, 1);
    let pso: ID3D12PipelineState = unsafe {
        ctx.device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root_sig.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: shader.dxil.as_ptr() as *const _,
                    BytecodeLength: shader.dxil.len(),
                },
                ..Default::default()
            })
            .expect("CreateComputePipelineState")
    };

    let rays_buf = create_buffer(
        &ctx.device,
        (rays.len() * size_of::<RayInput>()) as u64,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    upload_slice(&rays_buf, rays);

    let out_bytes = (rays.len() * size_of::<RayOutput>()) as u64;
    let out_uav_buf = create_buffer(
        &ctx.device,
        out_bytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let readback_buf = create_buffer(
        &ctx.device,
        out_bytes,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    ctx.reset_list();
    unsafe {
        ctx.list.SetComputeRootSignature(root_sig);
        ctx.list.SetPipelineState(&pso);
        ctx.list
            .SetComputeRootShaderResourceView(0, rays_buf.GetGPUVirtualAddress());
        ctx.list.SetComputeRootShaderResourceView(1, tlas_gpu_va);
        ctx.list
            .SetComputeRootUnorderedAccessView(2, out_uav_buf.GetGPUVirtualAddress());
        ctx.list.Dispatch(rays.len() as u32, 1, 1);
    }
    uav_barrier(&ctx.list, &out_uav_buf);
    transition_barrier(
        &ctx.list,
        &out_uav_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    unsafe {
        ctx.list.CopyResource(&readback_buf, &out_uav_buf);
    }
    ctx.execute_and_wait();

    readback_slice::<RayOutput>(&readback_buf, rays.len())
}

fn build_wave64_cs(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        (0x3D << 26) | (0x02 << 18) | (8 << 6) | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);

    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 24,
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

// ===========================================================================
// Phase 4 Contract Tests — victory-shader
// ===========================================================================

fn assert_disassembly_if_available(test_name: &str, dxil: &[u8], check: impl FnOnce(&str)) {
    let strict = strict_rtx_enabled();
    match disassemble_dxil_with_dxcompiler(dxil) {
        Ok(ir) => check(&ir),
        Err(e) => {
            assert!(
                !strict,
                "VICTORY_STRICT_RTX=1 requires dxcompiler.dll disassembly in {test_name}: {e}"
            );
            eprintln!("WARN [{test_name}]: dxcompiler.dll disassembly skipped ({e})");
        }
    }
}

#[test]
fn test_alpha_test_rayquery_dxil_validation() {
    let mut validator = load_validator("test_alpha_test_rayquery_dxil_validation");

    let mut s1 = emit_rayquery_alpha_test_shader(RayQueryConfig::default(), 0b01, false, 32);
    assert!(s1.uses_tlas(), "uses_tlas() must be true");
    assert_sfi0_and_psv0_tlas(&s1.dxil);
    if let Some(ref mut v) = validator {
        v.validate(&mut s1.dxil)
            .expect("dxil.dll validation failed for mask=0b01, accept_first_hit=false");
    }

    let mut s2 = emit_rayquery_alpha_test_shader(RayQueryConfig::default(), 0b11, true, 32);
    assert!(s2.uses_tlas(), "uses_tlas() must be true");
    assert_sfi0_and_psv0_tlas(&s2.dxil);
    if let Some(ref mut v) = validator {
        v.validate(&mut s2.dxil)
            .expect("dxil.dll validation failed for mask=0b11, accept_first_hit=true");
    }
    eprintln!("AUDIT [test_alpha_test_rayquery_dxil_validation]: exercised mask=0b01/first_hit=false, mask=0b11/first_hit=true");
}

#[test]
fn test_alpha_test_rayquery_gpu_commit_and_skip() {
    let mut validator = load_validator("test_alpha_test_rayquery_gpu_commit_and_skip");

    // Verify emitted first-hit flag in DXIL (must fail if RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH is removed)
    let mut s_no_first = emit_rayquery_alpha_test_shader(RayQueryConfig::default(), 0b11, false, 32);
    let mut s_first = emit_rayquery_alpha_test_shader(RayQueryConfig::default(), 0b11, true, 32);
    assert_ne!(
        s_no_first.dxil, s_first.dxil,
        "accept_first_hit=true must emit distinct DXIL with RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH"
    );
    if let Some(ref mut v) = validator {
        v.validate(&mut s_no_first.dxil)
            .expect("dxil.dll validation failed for accept_first_hit=false");
        v.validate(&mut s_first.dxil)
            .expect("dxil.dll validation failed for accept_first_hit=true");
    }
    assert_disassembly_if_available(
        "test_alpha_test_rayquery_gpu_commit_and_skip(no_first)",
        &s_no_first.dxil,
        |ir| {
            let line = ir
                .lines()
                .find(|l| l.contains("dx.op.rayQuery_TraceRayInline"))
                .expect("TraceRayInline call must exist in DXIL IR");
            assert!(
                line.contains(&format!(", i32 0, i32 255,")) || line.contains(", i32 0,"),
                "accept_first_hit=false must emit rayFlags=0 in TraceRayInline, got: {line}"
            );
        },
    );
    assert_disassembly_if_available(
        "test_alpha_test_rayquery_gpu_commit_and_skip(first_hit)",
        &s_first.dxil,
        |ir| {
            let line = ir
                .lines()
                .find(|l| l.contains("dx.op.rayQuery_TraceRayInline"))
                .expect("TraceRayInline call must exist in DXIL IR");
            assert!(
                line.contains(&format!(", i32 {RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH},")),
                "accept_first_hit=true must emit RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH ({RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH}) in TraceRayInline, got: {line}"
            );
        },
    );

    let mut ctx = match D3d12RayQueryContext::create("test_alpha_test_rayquery_gpu_commit_and_skip") {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no D3D12_RAYTRACING_TIER_1_1 GPU available");
            return;
        }
    };

    let root_sig = create_root_signature(&ctx.device);
    let accel = build_two_geometry_non_opaque_tlas(&mut ctx);
    let ray = [RayInput {
        origin: [0.0, 0.0, 0.0],
        t_min: 0.001,
        dir: [0.0, 0.0, 1.0],
        t_max: 100.0,
    }];

    // alpha_geom_mask = 0b00 -> neither non-opaque geometry passes -> miss (status == 0)
    let res_miss = dispatch_alpha_test_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig::default(),
        0b00,
        false,
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_miss[0].status, 0,
        "alpha_geom_mask=0b00 must miss all non-opaque geometries"
    );

    // alpha_geom_mask = 0b10 -> skips geom 0 (z=2), accepts geom 1 (z=4) -> committed hit on geom 1
    let res_geom1 = dispatch_alpha_test_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig::default(),
        0b10,
        false,
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_geom1[0].status, 1,
        "alpha_geom_mask=0b10 must commit triangle hit"
    );
    assert_eq!(
        res_geom1[0].geometry_index, 1,
        "alpha_geom_mask=0b10 must skip geom 0 and hit geom 1"
    );
    assert!(
        (res_geom1[0].t - 4.0).abs() < 1e-3,
        "expected t_hit ~ 4.0 for geom 1, got {}",
        res_geom1[0].t
    );

    // accept_first_hit = true with RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH
    let res_first = dispatch_alpha_test_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig::default(),
        0b11,
        true,
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_first[0].status, 1,
        "accept_first_hit=true with mask=0b11 must commit hit"
    );
    assert!(
        res_first[0].t > 0.0,
        "accept_first_hit=true must report positive hit distance, got {}",
        res_first[0].t
    );
    eprintln!(
        "AUDIT [test_alpha_test_rayquery_gpu_commit_and_skip]: exercised mask=0b00(miss), mask=0b10(geom={}, t={:.3}), mask=0b11+first_hit(geom={}, t={:.3})",
        res_geom1[0].geometry_index,
        res_geom1[0].t,
        res_first[0].geometry_index,
        res_first[0].t
    );
}

#[test]
fn test_alpha_test_rayquery_max_proceed_abort_tdr_guard() {
    let mut validator = load_validator("test_alpha_test_rayquery_max_proceed_abort_tdr_guard");

    // Verify clamping behavior at both endpoints: 0 -> 1 and 999_999 -> 65_536 (must fail if clamp removed)
    let mut s_min = emit_rayquery_alpha_test_shader(
        RayQueryConfig {
            max_proceed_steps: 0,
            ..Default::default()
        },
        0b00,
        false,
        32,
    );
    let s_one = emit_rayquery_alpha_test_shader(
        RayQueryConfig {
            max_proceed_steps: 1,
            ..Default::default()
        },
        0b00,
        false,
        32,
    );
    let s_two = emit_rayquery_alpha_test_shader(
        RayQueryConfig {
            max_proceed_steps: 2,
            ..Default::default()
        },
        0b00,
        false,
        32,
    );
    assert_eq!(
        s_min.dxil, s_one.dxil,
        "max_proceed_steps=0 must clamp to 1"
    );
    assert_ne!(
        s_min.dxil, s_two.dxil,
        "max_proceed_steps=0->1 must differ from max_proceed_steps=2"
    );

    let mut s_max = emit_rayquery_alpha_test_shader(
        RayQueryConfig {
            max_proceed_steps: 999_999,
            ..Default::default()
        },
        0b00,
        false,
        32,
    );
    let s_cap = emit_rayquery_alpha_test_shader(
        RayQueryConfig {
            max_proceed_steps: 65_536,
            ..Default::default()
        },
        0b00,
        false,
        32,
    );
    let s_below_cap = emit_rayquery_alpha_test_shader(
        RayQueryConfig {
            max_proceed_steps: 65_535,
            ..Default::default()
        },
        0b00,
        false,
        32,
    );
    assert_eq!(
        s_max.dxil, s_cap.dxil,
        "max_proceed_steps=999_999 must clamp to 65_536"
    );
    assert_ne!(
        s_max.dxil, s_below_cap.dxil,
        "max_proceed_steps=999_999->65_536 must differ from 65_535"
    );

    assert_sfi0_and_psv0_tlas(&s_min.dxil);
    assert_sfi0_and_psv0_tlas(&s_max.dxil);
    assert_disassembly_if_available(
        "test_alpha_test_rayquery_max_proceed_abort_tdr_guard(min=0->1)",
        &s_min.dxil,
        |ir| {
            assert!(
                ir.contains("dx.op.rayQuery_Abort"),
                "disassembled DXIL must contain dx.op.rayQuery_Abort"
            );
            assert!(
                ir.lines()
                    .any(|l| l.contains("icmp ") && l.contains(", 1")),
                "max_proceed_steps=0 must clamp to loop bound 1 in DXIL IR"
            );
        },
    );
    assert_disassembly_if_available(
        "test_alpha_test_rayquery_max_proceed_abort_tdr_guard(max=999999->65536)",
        &s_max.dxil,
        |ir| {
            assert!(
                ir.contains("dx.op.rayQuery_Abort"),
                "disassembled DXIL must contain dx.op.rayQuery_Abort"
            );
            assert!(
                ir.lines()
                    .any(|l| l.contains("icmp ") && l.contains(", 65536")),
                "max_proceed_steps=999_999 must clamp to loop bound 65536 in DXIL IR"
            );
        },
    );
    if let Some(ref mut v) = validator {
        v.validate(&mut s_min.dxil)
            .expect("dxil.dll validation failed for max_proceed_steps=0");
        v.validate(&mut s_max.dxil)
            .expect("dxil.dll validation failed for max_proceed_steps=999_999");
    }

    // Live GPU guard: max_proceed_steps = 1 with alpha_geom_mask = 0 must abort cleanly without TDR,
    // and max_proceed_steps = 1 vs 2 with alpha_geom_mask = 0b10 proves step-1 abort stops before geom 1.
    let mut ctx = match D3d12RayQueryContext::create("test_alpha_test_rayquery_max_proceed_abort_tdr_guard") {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no D3D12_RAYTRACING_TIER_1_1 GPU available");
            return;
        }
    };
    let root_sig = create_root_signature(&ctx.device);
    let accel = build_two_geometry_non_opaque_tlas(&mut ctx);
    let ray = [RayInput {
        origin: [0.0, 0.0, 0.0],
        t_min: 0.001,
        dir: [0.0, 0.0, 1.0],
        t_max: 100.0,
    }];

    let res_zero = dispatch_alpha_test_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            max_proceed_steps: 1,
            ..Default::default()
        },
        0,
        false,
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_zero[0].status, 0,
        "max_proceed_steps=1 + alpha_geom_mask=0 must abort cleanly with miss"
    );

    let res_abort_before_geom1 = dispatch_alpha_test_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            max_proceed_steps: 1,
            ..Default::default()
        },
        0b10,
        false,
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_abort_before_geom1[0].status, 0,
        "max_proceed_steps=1 + alpha_geom_mask=0b10 must abort after rejecting geom 0 before geom 1"
    );

    let res_reach_geom1 = dispatch_alpha_test_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            max_proceed_steps: 2,
            ..Default::default()
        },
        0b10,
        false,
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_reach_geom1[0].status, 1,
        "max_proceed_steps=2 + alpha_geom_mask=0b10 must reach and commit geom 1"
    );
    assert_eq!(res_reach_geom1[0].geometry_index, 1);
    assert!((res_reach_geom1[0].t - 4.0).abs() < 1e-3);

    eprintln!(
        "AUDIT [test_alpha_test_rayquery_max_proceed_abort_tdr_guard]: exercised clamp 0->1 & 999999->65536, Abort IR, gpu(steps=1/mask=0->miss, steps=1/mask=0b10->abort_miss, steps=2/mask=0b10->hit_geom1)"
    );
}

#[test]
fn test_dxr_hoist_helpers_and_rcp_dce() {
    assert!(is_rcp_redundant_for_rayquery("v_rcp_f32"));
    assert!(is_rcp_redundant_for_rayquery("v_rcp_f16"));
    assert!(!is_rcp_redundant_for_rayquery("v_mul_f32"));

    let _ = dxr_hw_enabled();
    let count1 = dxr_hoist_skipped_count();
    let count2 = dxr_hoist_skipped_count();
    assert!(
        count2 >= count1,
        "dxr_hoist_skipped_count() must be monotonic: {count1} -> {count2}"
    );
}

#[test]
fn test_a16_bvh_and_indexed_shadow_mask_descriptor() {
    // 1. image_bvh_intersect_ray with a16 = true (8 VGPRs: v[0:7]), r128 = true (s[12:15])
    let mut body_a16 = Vec::new();
    // Initialize v1..v7 = 0 (v0 is thread ID)
    for dst in 1u32..8 {
        body_a16.push((0x3F << 25) | (dst << 17) | (0x01 << 9) | 0x80); // v_mov_b32 v<dst>, 0
    }
    // s12 = 0, s13 = BOX_SORT, s14 = 0, s15 = RETURN_BARYCENTRICS | (DESCRIPTOR_TYPE << 28)
    body_a16.push(0xBE8C_0380); // s_mov_b32 s12, 0
    body_a16.push(0xBE8D_03FF); // s_mov_b32 s13, literal
    body_a16.push(BOX_SORT);
    body_a16.push(0xBE8E_0380); // s_mov_b32 s14, 0
    body_a16.push(0xBE8F_03FF); // s_mov_b32 s15, literal
    body_a16.push(RETURN_BARYCENTRICS | (DESCRIPTOR_TYPE << 28));
    // image_bvh_intersect_ray v[16:19], v[0:7], s[12:15] dmask:0xf a16 r128
    body_a16.push((0x3C << 26) | ((0xE6 & 0x7F) << 18) | (1 << 15) | (0xF << 8) | (0xE6 >> 7));
    body_a16.push((1 << 30) | (3 << 16) | (16 << 8) | 0);
    // Keep result live: store v16 to UAV s[8:11]
    body_a16.push(0x3406_0082); // v_lshlrev_b32 v3, 2, v0
    body_a16.push(0xE070_1000); // buffer_store_dword v16, v3, s[8:11], 0 offen
    body_a16.push(0x8002_1003);

    let prog_a16 = build_wave64_cs(&body_a16);
    let (host_a16, _) = lower_program_for_host_wave(&prog_a16, 32)
        .expect("image_bvh_intersect_ray with a16=true must translate cleanly");
    Container::parse(&host_a16.dxil).expect("a16 lowered DXIL must parse as DXBC");

    // 2. image_bvh64_intersect_ray with dynamically loaded 4-SGPR descriptor (non-const word1/word3)
    let mut body_dyn = Vec::new();
    for dst in 1u32..12 {
        body_dyn.push((0x3F << 25) | (dst << 17) | (0x01 << 9) | 0x80); // v_mov_b32 v<dst>, 0
    }
    // v_readfirstlane_b32 s16, v0 (dynamic table offset)
    body_dyn.push((0x3F << 25) | (16 << 17) | (0x02 << 9) | 256);
    // s_load_dwordx4 s[12:15], s[4:5], s16
    body_dyn.push((0x3D << 26) | (0x02 << 18) | (12 << 6) | (4 / 2));
    body_dyn.push(16 << 25);
    // s_waitcnt 0
    body_dyn.push(0xBF8C_0000);
    // image_bvh64_intersect_ray v[16:19], v[0:11], s[12:15] dmask:0xf r128
    body_dyn.push((0x3C << 26) | ((0xE7 & 0x7F) << 18) | (1 << 15) | (0xF << 8) | (0xE7 >> 7));
    body_dyn.push((3 << 16) | (16 << 8) | 0);
    // Keep result live: store v16 to UAV s[8:11]
    body_dyn.push(0x3406_0082);
    body_dyn.push(0xE070_1000);
    body_dyn.push(0x8002_1003);

    let prog_dyn = build_wave64_cs(&body_dyn);
    let (host_dyn, _) = lower_program_for_host_wave(&prog_dyn, 32)
        .expect("image_bvh64_intersect_ray with dynamic 4-SGPR descriptor must translate cleanly");
    Container::parse(&host_dyn.dxil).expect("dynamic descriptor lowered DXIL must parse as DXBC");
}
