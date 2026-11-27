//! Host objects for PC libraries the title's calls are redirected to (the
//! FidelityFX upscaler of the PC). The title holds our console objects; a
//! PC library needs the host device, the host command list the title's list
//! records onto, and the host textures behind the title's.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::object::This;

/// The host `ID3D12Device` (no reference taken), if there is a host GPU.
pub fn host_device() -> Option<*mut c_void> {
    crate::host::host().map(|h| windows::core::Interface::as_raw(&h.device))
}

/// Whether `object` is the device the title created.
pub fn is_title_device(object: *const c_void) -> bool {
    std::ptr::eq(object, (&raw const crate::device::DEVICE).cast())
}

/// Whether `object` is a command list of ours.
pub fn is_title_list(object: *const c_void) -> bool {
    crate::list::is_list(object.cast())
}

/// Whether `object` is a live title texture.
pub fn is_title_texture(object: *const c_void) -> bool {
    crate::resource::is_texture(object.cast())
}

/// One title list's host list, open for a PC library to record onto.
pub struct Pass<'a> {
    list: &'a crate::host::HostList,
}

impl Pass<'_> {
    /// The host `ID3D12GraphicsCommandList` (no reference taken).
    pub fn command_list(&self) -> *mut c_void {
        windows::core::Interface::as_raw(&self.list.list)
    }

    /// The host texture behind title texture `texture`, moved to the host
    /// resource state `state` (a D3D12 state, as the library will see it)
    /// on this list; `write` if the library writes it. `None` if the title
    /// has no texture there or the host refuses it.
    pub fn texture(&mut self, texture: *const c_void, state: u32, write: bool) -> Option<*mut c_void> {
        let title: This = texture.cast();
        if !crate::resource::is_texture(title) {
            return None;
        }
        let host = crate::resource::host_resource(title)?;
        // What the title fills itself is uploaded first, as for a copy.
        if !write && crate::texture::title_written(host) {
            crate::texture::upload(self.list, title, host);
        }
        // Depth textures shaders also write: what they wrote, first.
        self.list.twin_use_sync(title, false, write);
        crate::list::ensure_state(self.list, title, state);
        if write && crate::texture::title_written(host) {
            crate::texture::host_written(title);
        }
        Some(windows::core::Interface::as_raw(host))
    }

    /// Returns the host texture behind `texture` in `state`, running the HDR NaN/Inf/black-sun
    /// sanitization compute pass first when `VICTORY_HDR_SANITIZE != "0"` and the format is HDR float.
    pub fn hdr_color_texture(&mut self, texture: *const c_void, state: u32) -> Option<*mut c_void> {
        let host_ptr = self.texture(texture, state, false)?;
        if !hdr_sanitize_enabled() {
            return Some(host_ptr);
        }
        let title: This = texture.cast();
        let host = crate::resource::host_resource(title)?;
        // SAFETY: `host` is a live `ID3D12Resource`.
        let desc = unsafe { host.GetDesc() };
        let Some((typed_fmt, default_max)) = hdr_view_format(desc.Format.0 as u32) else {
            return Some(host_ptr);
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count > 1 {
            return Some(host_ptr);
        }
        let max_hdr = hdr_max_override().unwrap_or(default_max);
        let in_place = (desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0;
        if let Some(sanitized) = sanitize_hdr_on_list(
            &self.list.list,
            host,
            &desc,
            typed_fmt,
            state,
            max_hdr,
            in_place,
        ) {
            return Some(sanitized);
        }
        Some(host_ptr)
    }
}

pub const HDR_DEFAULT_MAX: f32 = 65000.0;

/// Maps a DXGI_FORMAT u32 to `(typed_uav_srv_format, max_hdr_clamp)` if it is a
/// supported floating-point HDR color format, or `None` otherwise.
/// Supported formats:
/// - `10` (`R16G16B16A16_FLOAT`) / `9` (`R16G16B16A16_TYPELESS`) -> `Some((10, 65000.0))`
/// - `26` (`R11G11B10_FLOAT`) -> `Some((26, 65000.0))`
/// - `2` (`R32G32B32A32_FLOAT`) / `1` (`R32G32B32A32_TYPELESS`) -> `Some((2, 65000.0))`
pub fn hdr_view_format(dxgi_format: u32) -> Option<(u32, f32)> {
    match dxgi_format {
        9 | 10 => Some((10, HDR_DEFAULT_MAX)),
        26 => Some((26, HDR_DEFAULT_MAX)),
        1 | 2 => Some((2, HDR_DEFAULT_MAX)),
        _ => None,
    }
}

/// Pure reference HDR sanitizer matching the GPU compute shader:
/// - RGB: `NaN` or `+/-Inf` or `< 0.0` -> `0.0`; `> max_hdr` -> `max_hdr` (also normalizes `-0.0` -> `+0.0`).
/// - Alpha: `NaN` or `+/-Inf` -> `1.0`; else `clamp(a, 0.0, 1.0)`.
pub fn sanitize_hdr_pixel(rgba: [f32; 4], max_hdr: f32) -> [f32; 4] {
    let max_hdr = if max_hdr.is_finite() && max_hdr > 0.0 {
        max_hdr
    } else {
        HDR_DEFAULT_MAX
    };
    let clean_rgb = |v: f32| -> f32 {
        if !v.is_finite() || v <= 0.0 {
            0.0
        } else if v > max_hdr {
            max_hdr
        } else {
            v
        }
    };
    let a = rgba[3];
    let clean_a = if !a.is_finite() {
        1.0
    } else if a <= 0.0 {
        0.0
    } else if a >= 1.0 {
        1.0
    } else {
        a
    };
    [
        clean_rgb(rgba[0]),
        clean_rgb(rgba[1]),
        clean_rgb(rgba[2]),
        clean_a,
    ]
}

/// Maps a depth texture's DXGI_FORMAT u32 to the valid D3D12 depth-plane SRV format
/// (NEVER `R32_FLOAT` (41) on `R32G8X24_TYPELESS` (19)!):
/// - `19` (`R32G8X24_TYPELESS`) | `20` (`D32_FLOAT_S8X24_UINT`) -> `Some(21)` (`R32_FLOAT_X8X24_TYPELESS`)
/// - `44` (`R24G8_TYPELESS`) | `45` (`D24_UNORM_S8_UINT`) -> `Some(46)` (`R24_UNORM_X8_TYPELESS`)
/// - `39` (`R32_TYPELESS`) | `40` (`D32_FLOAT`) -> `Some(41)` (`R32_FLOAT`)
/// - `53` (`R16_TYPELESS`) | `55` (`D16_UNORM`) -> `Some(56)` (`R16_UNORM`)
/// - anything else -> `None`
pub fn depth_plane_srv_format(depth_dxgi_format: u32) -> Option<u32> {
    match depth_dxgi_format {
        19 | 20 => Some(21),
        44 | 45 => Some(46),
        39 | 40 => Some(41),
        53 | 55 => Some(56),
        _ => None,
    }
}

fn hdr_sanitize_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VICTORY_HDR_SANITIZE").as_deref() != Ok("0"))
}

fn hdr_max_override() -> Option<f32> {
    static OVERRIDE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_HDR_MAX")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(1.0, HDR_DEFAULT_MAX))
    })
}

const HDR_SANITIZE_INPLACE_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    float max_hdr;
};
RWTexture2D<float4> tex : register(u0);

[RootSignature("RootConstants(num32BitConstants=3, b0), DescriptorTable(UAV(u0))")]
[numthreads(8, 8, 1)]
void sanitize_hdr(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) return;
    float4 c = tex[dtid.xy];
    c.r = (isnan(c.r) || isinf(c.r) || c.r <= 0.0) ? 0.0 : min(c.r, max_hdr);
    c.g = (isnan(c.g) || isinf(c.g) || c.g <= 0.0) ? 0.0 : min(c.g, max_hdr);
    c.b = (isnan(c.b) || isinf(c.b) || c.b <= 0.0) ? 0.0 : min(c.b, max_hdr);
    c.a = (isnan(c.a) || isinf(c.a)) ? 1.0 : saturate(c.a);
    tex[dtid.xy] = c;
}
"#;

const HDR_SANITIZE_COPY_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    float max_hdr;
};
Texture2D<float4> src_tex : register(t0);
RWTexture2D<float4> dst_tex : register(u0);

[RootSignature("RootConstants(num32BitConstants=3, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))")]
[numthreads(8, 8, 1)]
void sanitize_hdr(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) return;
    float4 c = src_tex[dtid.xy];
    c.r = (isnan(c.r) || isinf(c.r) || c.r <= 0.0) ? 0.0 : min(c.r, max_hdr);
    c.g = (isnan(c.g) || isinf(c.g) || c.g <= 0.0) ? 0.0 : min(c.g, max_hdr);
    c.b = (isnan(c.b) || isinf(c.b) || c.b <= 0.0) ? 0.0 : min(c.b, max_hdr);
    c.a = (isnan(c.a) || isinf(c.a)) ? 1.0 : saturate(c.a);
    dst_tex[dtid.xy] = c;
}
"#;

struct HdrScratch {
    resource: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    width: u64,
    height: u32,
    format: u32,
    state: u32,
}

struct HdrSanitizePass {
    views: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: std::sync::atomic::AtomicU32,
    inplace_root: windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
    inplace_pso: windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    copy_root: windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
    copy_pso: windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    scratch: std::sync::Mutex<Option<HdrScratch>>,
}

// SAFETY: D3D12 objects are free-threaded; scratch is behind a Mutex.
unsafe impl Send for HdrSanitizePass {}
// SAFETY: as above.
unsafe impl Sync for HdrSanitizePass {}

const HDR_VIEWS: u32 = 256;

fn hdr_sanitize_pass() -> Option<&'static HdrSanitizePass> {
    static PASS: std::sync::OnceLock<Option<HdrSanitizePass>> = std::sync::OnceLock::new();
    PASS.get_or_init(|| {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::s;
        let host = crate::host::host()?;
        let inplace_cs = match crate::host::compile(HDR_SANITIZE_INPLACE_HLSL, s!("sanitize_hdr"), s!("cs_5_1")) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(error = %e, "HDR sanitize in-place shader compile failed");
                return None;
            }
        };
        let copy_cs = match crate::host::compile(HDR_SANITIZE_COPY_HLSL, s!("sanitize_hdr"), s!("cs_5_1")) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(error = %e, "HDR sanitize copy shader compile failed");
                return None;
            }
        };
        // SAFETY: valid device, descriptor heap, root signatures, and compute PSOs.
        unsafe {
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: HDR_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            let make_pipe = |bytes: &[u8]| -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes)?;
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&desc)?;
                Ok((root, pso))
            };
            let (inplace_root, inplace_pso) = match make_pipe(&inplace_cs) {
                Ok(p) => p,
                Err(e) => {
                    tracing::warn!(error = %e, "HDR sanitize in-place PSO creation failed");
                    return None;
                }
            };
            let (copy_root, copy_pso) = match make_pipe(&copy_cs) {
                Ok(p) => p,
                Err(e) => {
                    tracing::warn!(error = %e, "HDR sanitize copy PSO creation failed");
                    return None;
                }
            };
            Some(HdrSanitizePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: std::sync::atomic::AtomicU32::new(0),
                inplace_root,
                inplace_pso,
                copy_root,
                copy_pso,
                scratch: std::sync::Mutex::new(None),
            })
        }
    })
    .as_ref()
}

fn transition_barrier(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    resource: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    before: u32,
    after: u32,
) {
    if before == after {
        return;
    }
    use windows::Win32::Graphics::Direct3D12::*;
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATES(before as i32),
                StateAfter: D3D12_RESOURCE_STATES(after as i32),
            }),
        },
    };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn uav_barrier(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    resource: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn sanitize_hdr_on_list(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    host_res: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    typed_fmt: u32,
    state: u32,
    max_hdr: f32,
    in_place: bool,
) -> Option<*mut c_void> {
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    let host = crate::host::host()?;
    let pass = hdr_sanitize_pass()?;
    let width = (desc.Width as u32).max(1);
    let height = desc.Height.max(1);
    let gx = width.div_ceil(8);
    let gy = height.div_ceil(8);
    let constants = [width, height, max_hdr.to_bits()];

    if in_place {
        let slot = pass.next.fetch_add(1, Ordering::Relaxed) % HDR_VIEWS;
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: pass.cpu + (slot * pass.step) as usize,
        };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: pass.gpu + u64::from(slot * pass.step),
        };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT(typed_fmt as i32),
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: 0,
                    PlaneSlice: 0,
                },
            },
        };
        transition_barrier(list, host_res, state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
        // SAFETY: open command list, live resource, valid descriptor slot.
        unsafe {
            host.device.CreateUnorderedAccessView(host_res, None, Some(&uav_desc), cpu);
            list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            list.SetComputeRootSignature(&pass.inplace_root);
            list.SetPipelineState(&pass.inplace_pso);
            list.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            list.Dispatch(gx, gy, 1);
        }
        uav_barrier(list, host_res);
        transition_barrier(list, host_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, state);
        return Some(windows::core::Interface::as_raw(host_res));
    }

    // Non-UAV texture: sanitize into a cached matching scratch UAV texture.
    let mut scratch_guard = pass.scratch.lock().unwrap_or_else(|e| e.into_inner());
    let needs_new = match scratch_guard.as_ref() {
        Some(s) => s.width != desc.Width || s.height != desc.Height || s.format != typed_fmt,
        None => true,
    };
    if needs_new {
        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let scratch_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: desc.Width,
            Height: desc.Height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(typed_fmt as i32),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid device and resource description.
        if let Err(e) = unsafe {
            host.device.CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &scratch_desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut res,
            )
        } {
            tracing::warn!(error = %e, "HDR sanitize scratch allocation failed");
            return None;
        }
        let res = res?;
        *scratch_guard = Some(HdrScratch {
            resource: res,
            width: desc.Width,
            height: desc.Height,
            format: typed_fmt,
            state: D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
        });
    }
    let scratch = scratch_guard.as_mut()?;

    let slot_srv = pass.next.fetch_add(1, Ordering::Relaxed) % HDR_VIEWS;
    let slot_uav = pass.next.fetch_add(1, Ordering::Relaxed) % HDR_VIEWS;
    let cpu_srv = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: pass.cpu + (slot_srv * pass.step) as usize,
    };
    let gpu_srv = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: pass.gpu + u64::from(slot_srv * pass.step),
    };
    let cpu_uav = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: pass.cpu + (slot_uav * pass.step) as usize,
    };
    let gpu_uav = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: pass.gpu + u64::from(slot_uav * pass.step),
    };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(typed_fmt as i32),
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT(typed_fmt as i32),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    transition_barrier(list, host_res, state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32);
    transition_barrier(list, &scratch.resource, scratch.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
    // SAFETY: open command list, live resources, valid descriptor slots.
    unsafe {
        host.device.CreateShaderResourceView(host_res, Some(&srv_desc), cpu_srv);
        host.device.CreateUnorderedAccessView(&scratch.resource, None, Some(&uav_desc), cpu_uav);
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetComputeRootSignature(&pass.copy_root);
        list.SetPipelineState(&pass.copy_pso);
        list.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, gpu_srv);
        list.SetComputeRootDescriptorTable(2, gpu_uav);
        list.Dispatch(gx, gy, 1);
    }
    uav_barrier(list, &scratch.resource);
    transition_barrier(list, &scratch.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, state);
    scratch.state = state;
    transition_barrier(list, host_res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32, state);
    Some(windows::core::Interface::as_raw(&scratch.resource))
}

/// Runs `f` with title list `list`'s host list; afterwards the title's
/// bindings are set again on it (the library set its own). `false` if
/// `list` is not a list of ours with a host list.
pub fn record(list: *const c_void, f: impl FnOnce(&mut Pass)) -> bool {
    crate::list::with_host(list.cast(), |host, state| {
        f(&mut Pass { list: host });
        state.after_external(host);
    })
}
