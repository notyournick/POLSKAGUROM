#![cfg(windows)]

use std::mem::size_of;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_12_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT;

use victory_shader::dxbc::{Container, FourCC};
use victory_shader::emit::rayquery::{
    emit_rayquery_compute_shader, RayQueryConfig, DEFAULT_MAX_PROCEED_STEPS,
    RAY_INPUT_STRIDE_BYTES, RAY_OUTPUT_STRIDE_BYTES,
};
use victory_shader::emit::validator::Validator;
use victory_shader::emit::{ROOT_CBV_SPACE, SLOT_TLAS};

const SHADER_FEATURE_RAYTRACING_TIER_1_1: u64 = 0x0010_0000;
const PSV_RES_TYPE_SRV_RAW: u32 = 4;
const PSV_RES_KIND_RT_ACCELERATION_STRUCTURE: u32 = 16;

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

fn load_validator() -> Option<Validator> {
    Validator::default_path()
        .and_then(|p| Validator::load(Some(&p)).ok())
        .or_else(|| Validator::load(None).ok())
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
    fn create() -> Option<Self> {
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
            if hr.is_err() || options5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
                return None;
            }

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
        // Param 0: t0, space1 (rays SRV)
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
        // Param 1: t251, space1 (SLOT_TLAS)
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
        // Param 2: u0, space1 (output UAV)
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
    _vertex_buf: ID3D12Resource,
    _instance_buf: ID3D12Resource,
    _blas_res: ID3D12Resource,
    _tlas_res: ID3D12Resource,
    _scratch_res: ID3D12Resource,
    tlas_gpu_va: u64,
}

fn build_single_triangle_tlas(
    ctx: &mut D3d12RayQueryContext,
    opaque: bool,
    instance_id: u32,
    instance_mask: u8,
) -> AccelerationBuffers {
    let vertices: [[f32; 3]; 3] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let vertex_buf = create_buffer(
        &ctx.device,
        (size_of::<[f32; 3]>() * 3) as u64,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    upload_slice(&vertex_buf, &vertices);

    let geom_flags = if opaque {
        D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
    } else {
        D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
    };
    let geom_desc = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: geom_flags,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 0,
                VertexCount: 3,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: unsafe { vertex_buf.GetGPUVirtualAddress() },
                    StrideInBytes: size_of::<[f32; 3]>() as u64,
                },
            },
        },
    };

    let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: &geom_desc,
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
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ],
        _bitfield1: (instance_id & 0x00FF_FFFF) | ((instance_mask as u32) << 24),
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
        _vertex_buf: vertex_buf,
        _instance_buf: instance_buf,
        _blas_res: blas_res,
        _tlas_res: tlas_res,
        _scratch_res: scratch_res,
        tlas_gpu_va,
    }
}

fn dispatch_rayquery(
    ctx: &mut D3d12RayQueryContext,
    root_sig: &ID3D12RootSignature,
    config: RayQueryConfig,
    tlas_gpu_va: u64,
    rays: &[RayInput],
) -> Vec<RayOutput> {
    assert_eq!(size_of::<RayInput>(), RAY_INPUT_STRIDE_BYTES as usize);
    assert_eq!(size_of::<RayOutput>(), RAY_OUTPUT_STRIDE_BYTES as usize);

    let shader = emit_rayquery_compute_shader(config, 1);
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

// ===========================================================================
// Testy kontraktowe victory-shader::emit::rayquery
// ===========================================================================

#[test]
fn rq_container_has_sfi0_and_psv0_rtas() {
    let shader = emit_rayquery_compute_shader(RayQueryConfig::default(), 1);
    assert!(shader.uses_tlas(), "uses_tlas() must be true");
    assert!(
        shader.root_srvs.contains(&SLOT_TLAS),
        "root_srvs must contain SLOT_TLAS ({})",
        SLOT_TLAS
    );
    assert_eq!(shader.root_uavs, vec![0], "root_uavs must be [0]");

    let container = Container::parse(&shader.dxil).expect("Container::parse must succeed");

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

#[test]
fn rq_dxil_validator_accepts_default_and_opaque_variants() {
    let mut validator = match load_validator() {
        Some(v) => v,
        None => {
            eprintln!("SKIP: dxil.dll not found");
            return;
        }
    };

    let variants = [
        (
            RayQueryConfig {
                commit_non_opaque: true,
                ..Default::default()
            },
            1,
            "commit_non_opaque=true, threads=1",
        ),
        (
            RayQueryConfig {
                commit_non_opaque: false,
                ..Default::default()
            },
            1,
            "commit_non_opaque=false, threads=1",
        ),
        (
            RayQueryConfig {
                commit_non_opaque: true,
                ..Default::default()
            },
            64,
            "commit_non_opaque=true, threads=64",
        ),
    ];

    for (cfg, threads_x, label) in variants {
        let mut shader = emit_rayquery_compute_shader(cfg, threads_x);
        Container::parse(&shader.dxil).expect("Container::parse");
        validator
            .validate(&mut shader.dxil)
            .unwrap_or_else(|e| panic!("DXIL validator rejected {}: {}", label, e));
    }
}

#[test]
fn rq_clamps_proceed_steps_and_threads_safely() {
    let mut validator = load_validator();
    let cases = [
        (0u32, 1u32, "max_proceed_steps=0"),
        (u32::MAX, 1u32, "max_proceed_steps=u32::MAX"),
        (DEFAULT_MAX_PROCEED_STEPS, 0u32, "threads_x=0"),
        (DEFAULT_MAX_PROCEED_STEPS, 1024u32, "threads_x=1024"),
    ];

    for (steps, threads_x, label) in cases {
        let cfg = RayQueryConfig {
            max_proceed_steps: steps,
            ..Default::default()
        };
        let mut shader = emit_rayquery_compute_shader(cfg, threads_x);
        assert!(shader.uses_tlas(), "{label}: uses_tlas() must be true");
        Container::parse(&shader.dxil)
            .unwrap_or_else(|e| panic!("{label}: Container::parse failed: {e:?}"));
        if let Some(ref mut val) = validator {
            val.validate(&mut shader.dxil)
                .unwrap_or_else(|e| panic!("{label}: validator failed: {e}"));
        }
    }
}

#[test]
fn rq_d3d12_create_compute_pso_on_rtx_gpu() {
    let ctx = match D3d12RayQueryContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no D3D12_RAYTRACING_TIER_1_1 GPU available");
            return;
        }
    };

    let root_sig = create_root_signature(&ctx.device);
    let shader = emit_rayquery_compute_shader(RayQueryConfig::default(), 1);

    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root_sig)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: shader.dxil.as_ptr() as *const _,
            BytecodeLength: shader.dxil.len(),
        },
        ..Default::default()
    };

    let pso: Result<ID3D12PipelineState, _> =
        unsafe { ctx.device.CreateComputePipelineState(&pso_desc) };
    assert!(
        pso.is_ok(),
        "CreateComputePipelineState must succeed on RTX GPU: {:?}",
        pso.err()
    );
}

#[test]
fn rq_real_gpu_tracerayinline_hit_miss_and_instance_mask() {
    let mut ctx = match D3d12RayQueryContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no D3D12_RAYTRACING_TIER_1_1 GPU available");
            return;
        }
    };

    let root_sig = create_root_signature(&ctx.device);
    let accel = build_single_triangle_tlas(&mut ctx, true, 42, 0x01);

    let rays = [
        // Ray 0: HIT center of triangle from z = -2.0 -> t = 2.0
        RayInput {
            origin: [0.0, 0.0, -2.0],
            t_min: 0.001,
            dir: [0.0, 0.0, 1.0],
            t_max: 100.0,
        },
        // Ray 1: MISS outside triangle
        RayInput {
            origin: [10.0, 10.0, -2.0],
            t_min: 0.001,
            dir: [0.0, 0.0, 1.0],
            t_max: 100.0,
        },
        // Ray 2: HIT from z = -5.0 -> t = 5.0
        RayInput {
            origin: [0.0, -0.25, -5.0],
            t_min: 0.001,
            dir: [0.0, 0.0, 1.0],
            t_max: 100.0,
        },
    ];

    let results = dispatch_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            instance_mask: 0x01,
            ..Default::default()
        },
        accel.tlas_gpu_va,
        &rays,
    );

    // Ray 0: COMMITTED_TRIANGLE_HIT
    assert_eq!(results[0].status, 1, "Ray 0 must hit");
    assert!(
        (results[0].t - 2.0).abs() < 1e-3,
        "Ray 0 t expected ~2.0, got {}",
        results[0].t
    );
    assert_eq!(results[0].primitive_index, 0);
    assert_eq!(results[0].geometry_index, 0);
    assert_eq!(results[0].instance_id, 42);
    assert_eq!(results[0].instance_index, 0);
    assert!(
        results[0].bary_u >= 0.0
            && results[0].bary_v >= 0.0
            && results[0].bary_u + results[0].bary_v <= 1.0 + 1e-4,
        "Ray 0 invalid barycentrics: ({}, {})",
        results[0].bary_u,
        results[0].bary_v
    );

    // Ray 1: COMMITTED_NOTHING
    assert_eq!(results[1].status, 0, "Ray 1 must miss");

    // Ray 2: COMMITTED_TRIANGLE_HIT at t = 5.0
    assert_eq!(results[2].status, 1, "Ray 2 must hit");
    assert!(
        (results[2].t - 5.0).abs() < 1e-3,
        "Ray 2 t expected ~5.0, got {}",
        results[2].t
    );
    assert_eq!(results[2].instance_id, 42);

    // Mismatched instance_mask = 0x02 vs InstanceMask = 0x01 -> Ray 0 must miss
    let masked_results = dispatch_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            instance_mask: 0x02,
            ..Default::default()
        },
        accel.tlas_gpu_va,
        &rays[..1],
    );
    assert_eq!(
        masked_results[0].status, 0,
        "Ray 0 with mismatched instance_mask 0x02 must miss"
    );
}

#[test]
fn rq_real_gpu_non_opaque_commit_vs_skip() {
    let mut ctx = match D3d12RayQueryContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no D3D12_RAYTRACING_TIER_1_1 GPU available");
            return;
        }
    };

    let root_sig = create_root_signature(&ctx.device);
    let accel = build_single_triangle_tlas(&mut ctx, false, 42, 0xFF);
    let ray = [RayInput {
        origin: [0.0, 0.0, -2.0],
        t_min: 0.001,
        dir: [0.0, 0.0, 1.0],
        t_max: 100.0,
    }];

    // commit_non_opaque = true -> HIT
    let res_commit = dispatch_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            commit_non_opaque: true,
            ..Default::default()
        },
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_commit[0].status, 1,
        "non-opaque with commit_non_opaque=true must hit"
    );
    assert!((res_commit[0].t - 2.0).abs() < 1e-3);

    // commit_non_opaque = false -> MISS (no TDR)
    let res_skip = dispatch_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            commit_non_opaque: false,
            ..Default::default()
        },
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(
        res_skip[0].status, 0,
        "non-opaque with commit_non_opaque=false must miss"
    );
}

#[test]
fn rq_max_proceed_steps_guard_no_tdr() {
    let mut ctx = match D3d12RayQueryContext::create() {
        Some(ctx) => ctx,
        None => {
            eprintln!("SKIP: no D3D12_RAYTRACING_TIER_1_1 GPU available");
            return;
        }
    };

    let root_sig = create_root_signature(&ctx.device);
    let accel = build_single_triangle_tlas(&mut ctx, false, 7, 0xFF);
    let ray = [RayInput {
        origin: [0.0, 0.0, -2.0],
        t_min: 0.001,
        dir: [0.0, 0.0, 1.0],
        t_max: 100.0,
    }];

    let res = dispatch_rayquery(
        &mut ctx,
        &root_sig,
        RayQueryConfig {
            max_proceed_steps: 1,
            commit_non_opaque: false,
            ..Default::default()
        },
        accel.tlas_gpu_va,
        &ray,
    );
    assert_eq!(res[0].status, 0);
}
