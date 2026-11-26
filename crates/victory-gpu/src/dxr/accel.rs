//! Host DXR 1.1 acceleration structure engine (BLAS/TLAS build, refit, scratch pool, ReBAR staging).

use std::collections::HashMap;
use std::mem::size_of_val;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
    D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_FEATURE_D3D12_OPTIONS5,
    D3D12_FEATURE_DATA_D3D12_OPTIONS5,
    D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE,
    D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_GPU_UPLOAD,
    D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RANGE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
    D3D12_RAYTRACING_GEOMETRY_DESC,
    D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
    D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
    D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
    D3D12_RAYTRACING_INSTANCE_DESC,
    D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_FLAG_NONE,
    D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_UAV_BARRIER,
    D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Device,
    ID3D12Device5,
    ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList4,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G32B32_FLOAT,
    DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC,
};
use windows::core::Interface;

use super::{AS_ALIGNMENT, DxrConfig, DxrError, DxrVramBudget, align_up};
use crate::mapped_owners::{OwnerKind, record_alloc, record_free};
use crate::memory_topology::{RaytracingTier, classify_raytracing_tier};

/// Aligned prebuild size requirements for an acceleration structure build or refit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrebuildSizes {
    pub result_bytes: u64,
    pub scratch_bytes: u64,
    pub update_scratch_bytes: u64,
}

/// Handle to a built or refitted bottom-level acceleration structure (BLAS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlasHandle {
    pub guest_addr: u64,
    pub host_gpu_va: u64,
    pub result_bytes: u64,
    pub triangle_count: u32,
    pub was_refit: bool,
}

/// Handle to a built or refitted top-level acceleration structure (TLAS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlasHandle {
    pub host_gpu_va: u64,
    pub result_bytes: u64,
    pub instance_count: u32,
    pub was_refit: bool,
}

/// Runtime statistics for [`DxrHostEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxrStats {
    pub blas_count: usize,
    pub blas_builds: u64,
    pub blas_refits: u64,
    pub tlas_builds: u64,
    pub tlas_refits: u64,
    pub budget_rejections: u64,
    pub vram_used_bytes: u64,
    pub vram_peak_bytes: u64,
    pub vram_limit_bytes: u64,
    pub rebar_staging_active: bool,
}

struct TrackedBuffer {
    resource: ID3D12Resource,
    gpu_va: u64,
    size_bytes: u64,
    owner: OwnerKind,
}

struct CachedBlas {
    result: TrackedBuffer,
    staging: TrackedBuffer,
    triangle_count: u32,
    allow_update: bool,
    last_used_frame: u64,
}

struct CachedTlas {
    result: TrackedBuffer,
    staging: TrackedBuffer,
    instance_count: u32,
    allow_update: bool,
}

/// Host DXR 1.1 acceleration structure engine managing BLAS/TLAS builds, refits,
/// shared scratch memory, and optional ReBAR `GPU_UPLOAD` staging.
pub struct DxrHostEngine {
    device5: ID3D12Device5,
    config: DxrConfig,
    rebar_staging_active: bool,
    budget: DxrVramBudget,
    blas_cache: HashMap<u64, CachedBlas>,
    tlas: Option<CachedTlas>,
    scratch: Option<TrackedBuffer>,
    blas_builds: u64,
    blas_refits: u64,
    tlas_builds: u64,
    tlas_refits: u64,
    budget_rejections: u64,
}

// SAFETY: `ID3D12Device5` and `ID3D12Resource` are free-threaded in D3D12;
// all engine state mutations require `&mut self`.
unsafe impl Send for DxrHostEngine {}
// SAFETY: `ID3D12Device5` and `ID3D12Resource` are free-threaded in D3D12;
// shared references only perform thread-safe COM queries/descriptor writes.
unsafe impl Sync for DxrHostEngine {}

impl DxrHostEngine {
    /// Creates a new DXR 1.1 host engine after verifying Tier 1.1 support on `device`.
    pub fn new(
        device: &ID3D12Device,
        config: DxrConfig,
        gpu_upload_supported: bool,
    ) -> Result<Self, DxrError> {
        let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: `opts5` is a valid `D3D12_FEATURE_DATA_D3D12_OPTIONS5` struct.
        let check_res = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut opts5).cast(),
                size_of_val(&opts5) as u32,
            )
        };
        if check_res.is_err() {
            return Err(DxrError::UnsupportedTier(RaytracingTier::NotSupported));
        }

        let tier = classify_raytracing_tier(opts5.RaytracingTier.0);
        if tier != RaytracingTier::Tier1_1 {
            return Err(DxrError::UnsupportedTier(tier));
        }

        let device5: ID3D12Device5 = device.cast().map_err(|_| DxrError::DeviceCastFailed)?;
        let rebar_staging_active = config.use_rebar && gpu_upload_supported;

        Ok(Self {
            device5,
            config,
            rebar_staging_active,
            budget: DxrVramBudget::new(config.vram_budget_bytes),
            blas_cache: HashMap::new(),
            tlas: None,
            scratch: None,
            blas_builds: 0,
            blas_refits: 0,
            tlas_builds: 0,
            tlas_refits: 0,
            budget_rejections: 0,
        })
    }

    /// Returns the engine configuration.
    pub fn config(&self) -> DxrConfig {
        self.config
    }

    /// Returns `true` when ReBAR `GPU_UPLOAD` staging is active.
    pub fn rebar_staging_active(&self) -> bool {
        self.rebar_staging_active
    }

    /// Queries aligned prebuild sizes for a triangle BLAS.
    pub fn query_blas_prebuild(
        &self,
        vertex_count: u32,
        index_count: u32,
        allow_update: bool,
    ) -> Result<PrebuildSizes, DxrError> {
        if vertex_count < 3 || (index_count == 0 && vertex_count % 3 != 0) {
            return Err(DxrError::InvalidGeometry(
                "vertex_count must be a non-zero multiple of 3",
            ));
        }

        let geom_desc = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: if index_count == 0 {
                        DXGI_FORMAT_UNKNOWN
                    } else {
                        DXGI_FORMAT_R32_UINT
                    },
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: index_count,
                    VertexCount: vertex_count,
                    IndexBuffer: 0,
                    VertexBuffer: windows::Win32::Graphics::Direct3D12::D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: 0,
                        StrideInBytes: 12,
                    },
                },
            },
        };

        let mut flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        if allow_update {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        } else {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
        }

        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: flags,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &geom_desc,
            },
        };

        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: `inputs` points to a valid `geom_desc` for the duration of this call.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        }

        Ok(PrebuildSizes {
            result_bytes: align_up(info.ResultDataMaxSizeInBytes, AS_ALIGNMENT),
            scratch_bytes: align_up(info.ScratchDataSizeInBytes, AS_ALIGNMENT),
            update_scratch_bytes: align_up(info.UpdateScratchDataSizeInBytes, AS_ALIGNMENT),
        })
    }

    /// Queries aligned prebuild sizes for a TLAS.
    pub fn query_tlas_prebuild(
        &self,
        instance_count: u32,
        allow_update: bool,
    ) -> Result<PrebuildSizes, DxrError> {
        let mut flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        if allow_update {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        } else {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
        }

        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: flags,
            NumDescs: instance_count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: Default::default(),
        };

        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: `inputs` is valid for a top-level prebuild query.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        }

        Ok(PrebuildSizes {
            result_bytes: align_up(info.ResultDataMaxSizeInBytes, AS_ALIGNMENT),
            scratch_bytes: align_up(info.ScratchDataSizeInBytes, AS_ALIGNMENT),
            update_scratch_bytes: align_up(info.UpdateScratchDataSizeInBytes, AS_ALIGNMENT),
        })
    }

    /// Records a BLAS build or refit on `list` for the given `guest_addr` and triangle vertices.
    pub fn record_build_blas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        vertices: &[[f32; 3]],
        allow_update: bool,
        is_opaque: bool,
        frame_index: u64,
    ) -> Result<BlasHandle, DxrError> {
        if vertices.is_empty() || vertices.len() % 3 != 0 || vertices.len() > u32::MAX as usize {
            return Err(DxrError::InvalidGeometry(
                "vertices must be a non-empty multiple of 3",
            ));
        }

        let list4: ID3D12GraphicsCommandList4 =
            list.cast().map_err(|_| DxrError::CommandListCastFailed)?;
        let vertex_count = vertices.len() as u32;
        let triangle_count = vertex_count / 3;
        let prebuild = self.query_blas_prebuild(vertex_count, 0, allow_update)?;

        let can_refit = self.blas_cache.get(&guest_addr).is_some_and(|cached| {
            cached.allow_update
                && allow_update
                && cached.triangle_count == triangle_count
                && cached.result.size_bytes >= prebuild.result_bytes
        });

        let scratch_needed = if can_refit {
            prebuild.update_scratch_bytes.max(AS_ALIGNMENT)
        } else {
            prebuild.scratch_bytes.max(AS_ALIGNMENT)
        };
        self.ensure_scratch(scratch_needed)?;

        let upload_bytes = (size_of_val(vertices) as u64).max(AS_ALIGNMENT);

        if can_refit {
            let need_new_staging = self
                .blas_cache
                .get(&guest_addr)
                .is_some_and(|c| c.staging.size_bytes < upload_bytes);
            if need_new_staging {
                let new_staging = self.alloc_staging_buffer(upload_bytes)?;
                if let Some(cached) = self.blas_cache.get_mut(&guest_addr) {
                    let old_staging = std::mem::replace(&mut cached.staging, new_staging);
                    self.free_buffer(old_staging);
                }
            }
        } else {
            let new_result = self.alloc_as_buffer(prebuild.result_bytes)?;
            let new_staging = match self.alloc_staging_buffer(upload_bytes) {
                Ok(buf) => buf,
                Err(err) => {
                    self.free_buffer(new_result);
                    return Err(err);
                }
            };
            if let Some(old) = self.blas_cache.insert(
                guest_addr,
                CachedBlas {
                    result: new_result,
                    staging: new_staging,
                    triangle_count,
                    allow_update,
                    last_used_frame: frame_index,
                },
            ) {
                self.free_buffer(old.result);
                self.free_buffer(old.staging);
            }
        }

        let cached = self
            .blas_cache
            .get_mut(&guest_addr)
            .expect("cached BLAS must exist");
        upload_slice(&cached.staging.resource, vertices)?;
        cached.last_used_frame = frame_index;

        let geom_desc = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: if is_opaque {
                D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
            } else {
                D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
            },
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: vertex_count,
                    IndexBuffer: 0,
                    VertexBuffer: windows::Win32::Graphics::Direct3D12::D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: cached.staging.gpu_va,
                        StrideInBytes: 12,
                    },
                },
            },
        };

        let mut flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        if allow_update {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        }
        if can_refit {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }

        let scratch_va = self.scratch.as_ref().expect("scratch allocated").gpu_va;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: cached.result.gpu_va,
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: flags,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: &geom_desc,
                },
            },
            SourceAccelerationStructureData: if can_refit { cached.result.gpu_va } else { 0 },
            ScratchAccelerationStructureData: scratch_va,
        };

        let barrier = uav_barrier(&cached.result.resource);
        // SAFETY: `desc` and `barrier` reference live resources owned by `self` until command list execution.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&desc, None);
            list4.ResourceBarrier(&[barrier]);
        }

        if can_refit {
            self.blas_refits += 1;
        } else {
            self.blas_builds += 1;
        }

        Ok(BlasHandle {
            guest_addr,
            host_gpu_va: cached.result.gpu_va,
            result_bytes: cached.result.size_bytes,
            triangle_count,
            was_refit: can_refit,
        })
    }

    /// Records a TLAS build or refit on `list` for the given `instances`.
    pub fn record_build_tlas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        instances: &[D3D12_RAYTRACING_INSTANCE_DESC],
        allow_update: bool,
    ) -> Result<TlasHandle, DxrError> {
        if instances.is_empty() {
            return Err(DxrError::InvalidGeometry(
                "TLAS requires at least one instance",
            ));
        }

        for inst in instances {
            if inst.AccelerationStructure == 0 || (inst.AccelerationStructure & (AS_ALIGNMENT - 1)) != 0 {
                return Err(DxrError::InvalidAlignment {
                    value: inst.AccelerationStructure,
                    required: AS_ALIGNMENT,
                });
            }
        }

        let list4: ID3D12GraphicsCommandList4 =
            list.cast().map_err(|_| DxrError::CommandListCastFailed)?;
        let instance_count = instances.len() as u32;
        let prebuild = self.query_tlas_prebuild(instance_count, allow_update)?;

        let can_refit = self.tlas.as_ref().is_some_and(|cached| {
            cached.allow_update
                && allow_update
                && cached.instance_count == instance_count
                && cached.result.size_bytes >= prebuild.result_bytes
        });

        let scratch_needed = if can_refit {
            prebuild.update_scratch_bytes.max(AS_ALIGNMENT)
        } else {
            prebuild.scratch_bytes.max(AS_ALIGNMENT)
        };
        self.ensure_scratch(scratch_needed)?;

        let upload_bytes = (size_of_val(instances) as u64).max(AS_ALIGNMENT);

        if can_refit {
            let need_new_staging = self
                .tlas
                .as_ref()
                .is_some_and(|c| c.staging.size_bytes < upload_bytes);
            if need_new_staging {
                let new_staging = self.alloc_staging_buffer(upload_bytes)?;
                if let Some(cached) = self.tlas.as_mut() {
                    let old_staging = std::mem::replace(&mut cached.staging, new_staging);
                    self.free_buffer(old_staging);
                }
            }
        } else {
            let new_result = self.alloc_as_buffer(prebuild.result_bytes)?;
            let new_staging = match self.alloc_staging_buffer(upload_bytes) {
                Ok(buf) => buf,
                Err(err) => {
                    self.free_buffer(new_result);
                    return Err(err);
                }
            };
            if let Some(old) = self.tlas.replace(CachedTlas {
                result: new_result,
                staging: new_staging,
                instance_count,
                allow_update,
            }) {
                self.free_buffer(old.result);
                self.free_buffer(old.staging);
            }
        }

        let cached = self.tlas.as_mut().expect("cached TLAS must exist");
        upload_slice(&cached.staging.resource, instances)?;

        let mut flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        if allow_update {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        }
        if can_refit {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }

        let scratch_va = self.scratch.as_ref().expect("scratch allocated").gpu_va;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: cached.result.gpu_va,
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: instance_count,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: cached.staging.gpu_va,
                },
            },
            SourceAccelerationStructureData: if can_refit { cached.result.gpu_va } else { 0 },
            ScratchAccelerationStructureData: scratch_va,
        };

        let barrier = uav_barrier(&cached.result.resource);
        // SAFETY: `desc` and `barrier` reference live resources owned by `self`.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&desc, None);
            list4.ResourceBarrier(&[barrier]);
        }

        if can_refit {
            self.tlas_refits += 1;
        } else {
            self.tlas_builds += 1;
        }

        Ok(TlasHandle {
            host_gpu_va: cached.result.gpu_va,
            result_bytes: cached.result.size_bytes,
            instance_count,
            was_refit: can_refit,
        })
    }

    /// Writes a raytracing acceleration structure SRV for `tlas_gpu_va` into `cpu_descriptor`.
    pub fn write_tlas_srv(
        &self,
        tlas_gpu_va: u64,
        cpu_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<(), DxrError> {
        if tlas_gpu_va == 0 || (tlas_gpu_va & (AS_ALIGNMENT - 1)) != 0 {
            return Err(DxrError::InvalidAlignment {
                value: tlas_gpu_va,
                required: AS_ALIGNMENT,
            });
        }

        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                    Location: tlas_gpu_va,
                },
            },
        };

        // SAFETY: `cpu_descriptor` is caller-provided valid descriptor handle.
        unsafe {
            self.device5
                .CreateShaderResourceView(None, Some(&srv_desc), cpu_descriptor);
        }
        Ok(())
    }

    /// Looks up a cached BLAS by its guest address.
    pub fn lookup_blas(&self, guest_addr: u64) -> Option<BlasHandle> {
        self.blas_cache.get(&guest_addr).map(|cached| BlasHandle {
            guest_addr,
            host_gpu_va: cached.result.gpu_va,
            result_bytes: cached.result.size_bytes,
            triangle_count: cached.triangle_count,
            was_refit: false,
        })
    }

    /// Evicts a cached BLAS and releases its VRAM budget and owner tracking.
    pub fn evict_blas(&mut self, guest_addr: u64) -> bool {
        if let Some(old) = self.blas_cache.remove(&guest_addr) {
            self.free_buffer(old.result);
            self.free_buffer(old.staging);
            true
        } else {
            false
        }
    }

    /// Trims cached BLAS entries unused for more than `max_idle_frames`.
    pub fn trim_unused(&mut self, current_frame: u64, max_idle_frames: u64) -> usize {
        let to_evict: Vec<u64> = self
            .blas_cache
            .iter()
            .filter_map(|(&addr, cached)| {
                if current_frame.saturating_sub(cached.last_used_frame) > max_idle_frames {
                    Some(addr)
                } else {
                    None
                }
            })
            .collect();

        let count = to_evict.len();
        for addr in to_evict {
            self.evict_blas(addr);
        }
        count
    }

    /// Returns a snapshot of current DXR engine statistics.
    pub fn stats(&self) -> DxrStats {
        DxrStats {
            blas_count: self.blas_cache.len(),
            blas_builds: self.blas_builds,
            blas_refits: self.blas_refits,
            tlas_builds: self.tlas_builds,
            tlas_refits: self.tlas_refits,
            budget_rejections: self.budget_rejections,
            vram_used_bytes: self.budget.used_bytes(),
            vram_peak_bytes: self.budget.peak_bytes(),
            vram_limit_bytes: self.budget.limit_bytes(),
            rebar_staging_active: self.rebar_staging_active,
        }
    }

    /// Returns the 256-byte-aligned GPU VA of the currently built host TLAS, if any.
    pub fn current_tlas_gpu_va(&self) -> Option<u64> {
        self.tlas.as_ref().map(|t| t.result.gpu_va)
    }

    /// Returns the number of instances in the currently built host TLAS (0 if none).
    pub fn current_tlas_instance_count(&self) -> u32 {
        self.tlas.as_ref().map_or(0, |t| t.instance_count)
    }

    /// Formats a concise one-line diagnostic string parsed by `bench_diag.ps1`.
    pub fn format_stats_line(&self) -> String {
        let s = self.stats();
        format!(
            "dxr: blas={} builds={} refits={} tlas_builds={} tlas_refits={} tlas_inst={} vram={:.1}/{:.1}MB peak={:.1}MB rejects={} rebar={}",
            s.blas_count,
            s.blas_builds,
            s.blas_refits,
            s.tlas_builds,
            s.tlas_refits,
            self.current_tlas_instance_count(),
            s.vram_used_bytes as f64 / (1024.0 * 1024.0),
            s.vram_limit_bytes as f64 / (1024.0 * 1024.0),
            s.vram_peak_bytes as f64 / (1024.0 * 1024.0),
            s.budget_rejections,
            s.rebar_staging_active,
        )
    }

    /// Parses an unpacked RDNA2/Scarlett BLAS byte slice and builds/refits a host DXR BLAS.
    pub fn ingest_rdna_blas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        raw_bvh_bytes: &[u8],
        allow_update: bool,
        frame_index: u64,
    ) -> Result<Option<BlasHandle>, DxrError> {
        let header = crate::dxr::rdna_bvh::RdnaBvhHeader::parse(raw_bvh_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 BLAS header"))?;
        if header.is_packed() || !header.is_bottom_level() {
            return Ok(None);
        }

        let extracted = crate::dxr::rdna_bvh::extract_blas_triangles(raw_bvh_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 BLAS triangles"))?;
        if extracted.triangles.is_empty() {
            return Ok(None);
        }

        let mut vertices = Vec::with_capacity(extracted.triangles.len() * 3);
        for tri in &extracted.triangles {
            vertices.extend_from_slice(&tri.vertices);
        }

        self.record_build_blas(list, guest_addr, &vertices, allow_update, true, frame_index)
            .map(Some)
    }

    /// Parses an unpacked RDNA2/Scarlett TLAS byte slice, resolves each instance's
    /// `blas_guest_addr` against the host `blas_cache`, and builds/refits the host DXR TLAS.
    pub fn ingest_rdna_tlas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        raw_tlas_bytes: &[u8],
        allow_update: bool,
    ) -> Result<Option<TlasHandle>, DxrError> {
        let header = crate::dxr::rdna_bvh::RdnaBvhHeader::parse(raw_tlas_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 TLAS header"))?;
        if header.is_packed() || header.is_bottom_level() {
            return Ok(None);
        }

        let instances = crate::dxr::rdna_bvh::extract_tlas_instances(raw_tlas_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 TLAS instances"))?;
        if instances.is_empty() {
            return Ok(None);
        }

        let mut d3d_instances = Vec::with_capacity(instances.len());
        for inst in &instances {
            let Some(blas) = self.lookup_blas(inst.blas_gpu_addr) else {
                continue;
            };
            if let Ok(desc) = crate::dxr::rdna_bvh::to_d3d12_instance_desc(inst, blas.host_gpu_va)
            {
                d3d_instances.push(desc);
            }
        }
        if d3d_instances.is_empty() {
            return Ok(None);
        }

        self.record_build_tlas(list, &d3d_instances, allow_update)
            .map(Some)
    }

    fn ensure_scratch(&mut self, needed_bytes: u64) -> Result<(), DxrError> {
        let aligned = align_up(needed_bytes.max(AS_ALIGNMENT), AS_ALIGNMENT);
        if self
            .scratch
            .as_ref()
            .is_some_and(|buf| buf.size_bytes >= aligned)
        {
            return Ok(());
        }

        let new_scratch = self.alloc_uav_buffer(
            aligned,
            D3D12_RESOURCE_STATE_COMMON,
            OwnerKind::CardBuffer,
        )?;
        if let Some(old) = self.scratch.replace(new_scratch) {
            self.free_buffer(old);
        }
        Ok(())
    }

    fn alloc_as_buffer(&mut self, size_bytes: u64) -> Result<TrackedBuffer, DxrError> {
        self.alloc_uav_buffer(
            size_bytes,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            OwnerKind::CardBuffer,
        )
    }

    fn alloc_uav_buffer(
        &mut self,
        size_bytes: u64,
        initial_state: D3D12_RESOURCE_STATES,
        owner: OwnerKind,
    ) -> Result<TrackedBuffer, DxrError> {
        self.reserve_budget(size_bytes)?;
        match create_committed_buffer(
            &self.device5,
            D3D12_HEAP_TYPE_DEFAULT,
            size_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            initial_state,
            owner,
        ) {
            Ok(buf) => Ok(buf),
            Err(err) => {
                self.budget.release(size_bytes);
                Err(err)
            }
        }
    }

    fn alloc_staging_buffer(&mut self, size_bytes: u64) -> Result<TrackedBuffer, DxrError> {
        self.reserve_budget(size_bytes)?;
        if self.rebar_staging_active {
            if let Ok(buf) = create_committed_buffer(
                &self.device5,
                D3D12_HEAP_TYPE_GPU_UPLOAD,
                size_bytes,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COMMON,
                OwnerKind::GpuUploadBuffer,
            ) {
                return Ok(buf);
            }
        }

        match create_committed_buffer(
            &self.device5,
            D3D12_HEAP_TYPE_UPLOAD,
            size_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            OwnerKind::UploadBuffer,
        ) {
            Ok(buf) => Ok(buf),
            Err(err) => {
                self.budget.release(size_bytes);
                Err(err)
            }
        }
    }

    fn reserve_budget(&mut self, bytes: u64) -> Result<(), DxrError> {
        if let Err(e) = self.budget.try_reserve(bytes) {
            self.budget_rejections += 1;
            return Err(e);
        }
        Ok(())
    }

    fn free_buffer(&mut self, buf: TrackedBuffer) {
        self.budget.release(buf.size_bytes);
        record_free(buf.owner, buf.size_bytes);
    }
}

impl Drop for DxrHostEngine {
    fn drop(&mut self) {
        let entries: Vec<CachedBlas> = self.blas_cache.drain().map(|(_, v)| v).collect();
        for entry in entries {
            self.free_buffer(entry.result);
            self.free_buffer(entry.staging);
        }
        if let Some(tlas) = self.tlas.take() {
            self.free_buffer(tlas.result);
            self.free_buffer(tlas.staging);
        }
        if let Some(scratch) = self.scratch.take() {
            self.free_buffer(scratch);
        }
    }
}

fn create_committed_buffer(
    device5: &ID3D12Device5,
    heap_type: D3D12_HEAP_TYPE,
    size_bytes: u64,
    flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
    owner: OwnerKind,
) -> Result<TrackedBuffer, DxrError> {
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size_bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };

    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: `heap_props` and `desc` are valid committed buffer descriptors.
    unsafe {
        device5
            .CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                None,
                &mut resource,
            )
            .map_err(|e| DxrError::D3d12CallFailed("CreateCommittedResource", e.code().0))?;
    }

    let resource = resource
        .ok_or_else(|| DxrError::D3d12CallFailed("CreateCommittedResource(null)", windows::Win32::Foundation::E_FAIL.0))?;
    // SAFETY: `resource` is a valid buffer resource.
    let gpu_va = unsafe { resource.GetGPUVirtualAddress() };
    record_alloc(owner, size_bytes);

    Ok(TrackedBuffer {
        resource,
        gpu_va,
        size_bytes,
        owner,
    })
}

fn upload_slice<T: Copy>(resource: &ID3D12Resource, data: &[T]) -> Result<(), DxrError> {
    let mut ptr = std::ptr::null_mut();
    let read_range = D3D12_RANGE { Begin: 0, End: 0 };
    // SAFETY: `resource` is a CPU-visible upload/GPU_UPLOAD buffer.
    unsafe {
        resource
            .Map(0, Some(&read_range), Some(&mut ptr))
            .map_err(|e| DxrError::D3d12CallFailed("ID3D12Resource::Map", e.code().0))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<T>(), data.len());
        resource.Unmap(0, None);
    }
    Ok(())
}

fn uav_barrier(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        ..Default::default()
    };
    barrier.Anonymous.UAV = std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
    });
    barrier
}
