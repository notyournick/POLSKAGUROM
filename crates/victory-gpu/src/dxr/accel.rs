//! Host DXR 1.1 acceleration structure engine (BLAS/TLAS build, refit, scratch pool, ReBAR staging).

use std::collections::HashMap;
use std::mem::size_of_val;
use std::sync::{Arc, Weak};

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
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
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
    budget: Arc<DxrVramBudget>,
}

impl Drop for TrackedBuffer {
    fn drop(&mut self) {
        self.budget.release(self.size_bytes);
        record_free(self.owner, self.size_bytes);
    }
}

/// Pins DXR allocations and their budget charges through GPU completion.
#[derive(Clone, Default)]
pub struct DxrLease {
    buffers: Vec<Arc<TrackedBuffer>>,
}

// SAFETY: D3D12 resources are free-threaded; leases retain immutable allocation
// metadata and release atomically accounted budget on final drop.
unsafe impl Send for DxrLease {}
// SAFETY: shared leases never map or mutate resources; Arc and budget accounting
// support concurrent retention and release of free-threaded D3D12 resources.
unsafe impl Sync for DxrLease {}

impl std::fmt::Debug for DxrLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DxrLease")
            .field("resource_count", &self.resource_count())
            .field("retained_bytes", &self.retained_bytes())
            .finish()
    }
}

impl DxrLease {
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    pub fn resource_count(&self) -> usize {
        self.buffers.len()
    }

    pub fn retained_bytes(&self) -> u64 {
        self.buffers.iter().map(|buffer| buffer.size_bytes).sum()
    }

    pub fn extend(&mut self, other: Self) {
        for buffer in other.buffers {
            self.pin(buffer);
        }
    }

    fn pin(&mut self, buffer: Arc<TrackedBuffer>) {
        if !self.buffers.iter().any(|existing| Arc::ptr_eq(existing, &buffer)) {
            self.buffers.push(buffer);
        }
    }
}

type PublicationRegistry = std::sync::Mutex<HashMap<u64, Weak<PublicationKey>>>;
struct PublicationKey {
    key: u64,
    latest: std::sync::Mutex<Option<DxrSubmissionOrder>>,
    registry: Weak<PublicationRegistry>,
}
impl Drop for PublicationKey {
    fn drop(&mut self) {
        if let Some(registry) = self.registry.upgrade() {
            let mut registry = registry.lock().unwrap_or_else(|e| e.into_inner());
            if registry.get(&self.key).is_some_and(|entry| std::ptr::eq(entry.as_ptr(), self)) {
                registry.remove(&self.key);
            }
        }
    }
}

#[derive(Clone)]
struct CachedBlas {
    result: Arc<TrackedBuffer>,
    publication_order: Option<Arc<PublicationKey>>,
    // Retained solely for legacy raw-list callers until their next completed build.
    #[allow(dead_code)]
    legacy_staging: Option<Arc<TrackedBuffer>>,
    triangle_count: u32,
    geometry_count: u32,
    opaque_triangle_count: u32,
    non_opaque_triangle_count: u32,
    is_opaque: bool,
    allow_update: bool,
    last_used_frame: u64,
}

#[derive(Clone)]
struct CachedTlas {
    result: Arc<TrackedBuffer>,
    // Retained solely for legacy raw-list callers until their next completed build.
    #[allow(dead_code)]
    legacy_staging: Option<Arc<TrackedBuffer>>,
    // A raw-list refit still reads the previous TLAS's BLAS dependencies.
    // Release at the next TLAS build/drop, after caller-guaranteed completion.
    #[allow(dead_code)]
    legacy_refit_deps: Vec<Arc<TrackedBuffer>>,
    blas_deps: Vec<Arc<TrackedBuffer>>,
    instance_count: u32,
    allow_update: bool,
}

#[derive(Default)]
pub(crate) struct DxrRecording {
    blas: HashMap<u64, CachedBlas>,
    selected_blas: HashMap<u64, CachedBlas>,
    owner: Option<usize>,
    tlas: Option<CachedTlas>,
    dummy: Option<Arc<TrackedBuffer>>,
    pins: DxrLease,
    scratch: Option<Arc<TrackedBuffer>>,
    orders: HashMap<u64, Arc<PublicationKey>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct DxrSubmissionOrder {
    pub(crate) fence_value: u64,
    pub(crate) list_index: usize,
}
impl DxrRecording {
    pub(crate) fn is_empty(&self) -> bool {
        self.blas.is_empty() && self.tlas.is_none() && self.dummy.is_none() && self.pins.is_empty()
    }
    pub(crate) fn keep(&mut self, lease: DxrLease) { self.pins.extend(lease); }
    pub(crate) fn owner(&self) -> Option<usize> { self.owner }
}

/// Host DXR 1.1 acceleration structure engine managing BLAS/TLAS builds, refits,
/// shared scratch memory, and optional ReBAR `GPU_UPLOAD` staging.
pub struct DxrHostEngine {
    device5: ID3D12Device5,
    config: DxrConfig,
    rebar_staging_active: bool,
    budget: Arc<DxrVramBudget>,
    blas_cache: HashMap<u64, CachedBlas>,
    blas_by_va: HashMap<u64, Weak<TrackedBuffer>>,
    tlas: Option<CachedTlas>,
    dummy_tlas: Option<Arc<TrackedBuffer>>,
    managed_orders: Arc<PublicationRegistry>,
    managed_tlas_order: Option<DxrSubmissionOrder>,
    blas_topology_rebuilds: u64,
    scratch: Option<Arc<TrackedBuffer>>,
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
            budget: Arc::new(DxrVramBudget::new(config.vram_budget_bytes)),
            blas_cache: HashMap::new(),
            blas_by_va: HashMap::new(),
            tlas: None,
            dummy_tlas: None,
            managed_orders: Arc::default(),
            managed_tlas_order: None,
            blas_topology_rebuilds: 0,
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

        let flags = build_flags(allow_update);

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
        let flags = build_flags(allow_update);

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
    /// Raw-list callers MUST wait for GPU completion before subsequent scratch
    /// growth, build/refit/replacement, trim/eviction, or engine drop.
    /// Use the leased APIs plus acquire_effective_tlas otherwise.
    pub fn record_build_blas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        vertices: &[[f32; 3]],
        allow_update: bool,
        is_opaque: bool,
        frame_index: u64,
    ) -> Result<BlasHandle, DxrError> {
        self.record_build_blas_internal(list, guest_addr, vertices, allow_update, is_opaque, frame_index, false).map(|(handle, _)| handle)
    }

    /// Returns allocation ownership to retain through GPU completion.
    /// The caller must also order consumers after the recorded build on the GPU.
    pub fn record_build_blas_leased(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        vertices: &[[f32; 3]],
        allow_update: bool,
        is_opaque: bool,
        frame_index: u64,
    ) -> Result<(BlasHandle, DxrLease), DxrError> {
        self.record_build_blas_internal(list, guest_addr, vertices, allow_update, is_opaque, frame_index, true)
    }

    fn record_build_blas_internal(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        vertices: &[[f32; 3]],
        allow_update: bool,
        is_opaque: bool,
        frame_index: u64,
        leased: bool,
    ) -> Result<(BlasHandle, DxrLease), DxrError> {
        if is_opaque {
            self.record_build_blas_geometries_internal(list, guest_addr, vertices, &[], allow_update, frame_index, leased)
        } else {
            self.record_build_blas_geometries_internal(list, guest_addr, &[], vertices, allow_update, frame_index, leased)
        }
    }

    /// Builds up to two geometries, preserving opaque and non-opaque triangle groups.
    /// Raw-list callers MUST wait for GPU completion before subsequent scratch
    /// growth, build/refit/replacement, trim/eviction, or engine drop.
    /// Use the leased APIs plus acquire_effective_tlas otherwise.
    pub fn record_build_blas_geometries(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        opaque_vertices: &[[f32; 3]],
        non_opaque_vertices: &[[f32; 3]],
        allow_update: bool,
        frame_index: u64,
    ) -> Result<BlasHandle, DxrError> {
        self.record_build_blas_geometries_internal(list, guest_addr, opaque_vertices, non_opaque_vertices, allow_update, frame_index, false).map(|(handle, _)| handle)
    }

    /// Returns allocation ownership to retain through GPU completion.
    /// The caller must also order consumers after the recorded build on the GPU.
    pub fn record_build_blas_geometries_leased(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        opaque_vertices: &[[f32; 3]],
        non_opaque_vertices: &[[f32; 3]],
        allow_update: bool,
        frame_index: u64,
    ) -> Result<(BlasHandle, DxrLease), DxrError> {
        self.record_build_blas_geometries_internal(list, guest_addr, opaque_vertices, non_opaque_vertices, allow_update, frame_index, true)
    }

    fn record_build_blas_geometries_internal(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        opaque_vertices: &[[f32; 3]],
        non_opaque_vertices: &[[f32; 3]],
        allow_update: bool,
        frame_index: u64,
        leased: bool,
    ) -> Result<(BlasHandle, DxrLease), DxrError> {
        let vertex_count = opaque_vertices.len().checked_add(non_opaque_vertices.len())
            .filter(|&n| n > 0 && n <= u32::MAX as usize)
            .ok_or(DxrError::InvalidGeometry("invalid total vertex count"))?;
        if opaque_vertices.len() % 3 != 0 || non_opaque_vertices.len() % 3 != 0 {
            return Err(DxrError::InvalidGeometry("vertices must be a multiple of 3"));
        }
        let list4: ID3D12GraphicsCommandList4 =
            list.cast().map_err(|_| DxrError::CommandListCastFailed)?;
        let triangle_count = (vertex_count / 3) as u32;
        let opaque_tri_count = (opaque_vertices.len() / 3) as u32;
        let non_opaque_tri_count = (non_opaque_vertices.len() / 3) as u32;
        let is_opaque = non_opaque_vertices.is_empty();
        let mut geometries = [D3D12_RAYTRACING_GEOMETRY_DESC::default(); 2];
        let mut geometry_count = 0u32;
        for (vertices, opaque) in [(opaque_vertices, true), (non_opaque_vertices, false)] {
            if !vertices.is_empty() {
                geometries[geometry_count as usize] = triangle_geometry(vertices.len() as u32, 0, opaque);
                geometry_count += 1;
            }
        }
        let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: build_flags(allow_update),
            NumDescs: geometry_count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: geometries.as_ptr(),
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: the geometry array remains live through the prebuild query and build.
        unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info); }
        let prebuild = PrebuildSizes {
            result_bytes: align_up(info.ResultDataMaxSizeInBytes, AS_ALIGNMENT),
            scratch_bytes: align_up(info.ScratchDataSizeInBytes, AS_ALIGNMENT),
            update_scratch_bytes: align_up(info.UpdateScratchDataSizeInBytes, AS_ALIGNMENT),
        };

        let can_refit = self.blas_cache.get(&guest_addr).is_some_and(|cached| {
            cached.allow_update
                && allow_update
                && cached.triangle_count == triangle_count
                && cached.geometry_count == geometry_count
                && cached.opaque_triangle_count == opaque_tri_count
                && cached.non_opaque_triangle_count == non_opaque_tri_count
                && cached.is_opaque == is_opaque
                && cached.result.size_bytes >= prebuild.result_bytes
        });

        let scratch_needed = if can_refit {
            prebuild.update_scratch_bytes.max(AS_ALIGNMENT)
        } else {
            prebuild.scratch_bytes.max(AS_ALIGNMENT)
        };
        let upload_bytes = (vertex_count as u64 * 12).max(AS_ALIGNMENT);
        let staging = self.alloc_staging_buffer(upload_bytes)?;
        upload_vertex_groups(&staging.resource, opaque_vertices, non_opaque_vertices)?;
        let result = if can_refit {
            self.blas_cache[&guest_addr].result.clone()
        } else {
            self.alloc_as_buffer(prebuild.result_bytes)?
        };
        let scratch = self.prepare_scratch(scratch_needed)?;
        // All fallible preparation completed; publish only complete allocations.
        self.scratch = Some(scratch.clone());
        if !can_refit && self.blas_cache.get(&guest_addr)
            .is_some_and(|cached| cached.allow_update || allow_update)
        {
            self.blas_topology_rebuilds += 1;
        }
        self.blas_by_va.insert(result.gpu_va, Arc::downgrade(&result));
        self.blas_cache.insert(guest_addr, CachedBlas {
            result: result.clone(),
            publication_order: None,
            legacy_staging: if leased { None } else { Some(staging.clone()) },
            triangle_count,
            geometry_count,
            opaque_triangle_count: opaque_tri_count,
            non_opaque_triangle_count: non_opaque_tri_count,
            is_opaque,
            allow_update,
            last_used_frame: frame_index,
        });
        let cached = &self.blas_cache[&guest_addr];
        let mut lease = DxrLease::default();
        lease.pin(result);
        lease.pin(staging.clone());
        lease.pin(scratch);

        let mut offset = 0;
        let mut index = 0;
        for (vertices, opaque) in [(opaque_vertices, true), (non_opaque_vertices, false)] {
            if !vertices.is_empty() {
                geometries[index] = triangle_geometry(vertices.len() as u32, staging.gpu_va + offset, opaque);
                offset += size_of_val(vertices) as u64;
                index += 1;
            }
        }
        if can_refit {
            inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }

        let scratch_va = self.scratch.as_ref().expect("scratch allocated").gpu_va;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: cached.result.gpu_va,
            Inputs: inputs,
            SourceAccelerationStructureData: if can_refit { cached.result.gpu_va } else { 0 },
            ScratchAccelerationStructureData: scratch_va,
        };

        record_as_build(
            &list4,
            &desc,
            &cached.result.resource,
            &self.scratch.as_ref().expect("scratch allocated").resource,
            can_refit,
        );

        if can_refit {
            self.blas_refits += 1;
        } else {
            self.blas_builds += 1;
        }

        Ok((
            BlasHandle {
                guest_addr,
                host_gpu_va: cached.result.gpu_va,
                result_bytes: cached.result.size_bytes,
                triangle_count,
                was_refit: can_refit,
            },
            lease,
        ))
    }

    /// Records a TLAS build or refit on `list` for the given `instances`.
    /// BLAS VAs not owned by this engine remain caller-owned: keep their resources
    /// alive through this build/refit and every GPU use of the resulting TLAS,
    /// including a refit that replaces those VAs. Engine leases cannot pin them.
    /// Raw-list callers MUST wait for GPU completion before subsequent scratch
    /// growth, build/refit/replacement, trim/eviction, or engine drop.
    /// Use the leased APIs plus acquire_effective_tlas otherwise.
    pub fn record_build_tlas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        instances: &[D3D12_RAYTRACING_INSTANCE_DESC],
        allow_update: bool,
    ) -> Result<TlasHandle, DxrError> {
        self.record_build_tlas_internal(list, instances, allow_update, false).map(|(handle, _)| handle)
    }

    /// Returns allocation ownership to retain through GPU completion.
    /// The caller must also order consumers after the recorded build on the GPU.
    /// BLAS VAs not owned by this engine remain caller-owned: keep their resources
    /// alive through this build/refit and every GPU use of the resulting TLAS,
    /// including a refit that replaces those VAs. The returned lease and
    /// acquire_effective_tlas cannot pin externally owned BLAS resources.
    pub fn record_build_tlas_leased(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        instances: &[D3D12_RAYTRACING_INSTANCE_DESC],
        allow_update: bool,
    ) -> Result<(TlasHandle, DxrLease), DxrError> {
        self.record_build_tlas_internal(list, instances, allow_update, true)
    }

    fn record_build_tlas_internal(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        instances: &[D3D12_RAYTRACING_INSTANCE_DESC],
        allow_update: bool,
        leased: bool,
    ) -> Result<(TlasHandle, DxrLease), DxrError> {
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
        let upload_bytes = (size_of_val(instances) as u64).max(AS_ALIGNMENT);
        let staging = self.alloc_staging_buffer(upload_bytes)?;
        upload_slice(&staging.resource, instances)?;
        let result = if can_refit {
            self.tlas.as_ref().expect("cached TLAS").result.clone()
        } else {
            self.alloc_as_buffer(prebuild.result_bytes)?
        };
        let scratch = self.prepare_scratch(scratch_needed)?;
        self.blas_by_va.retain(|_, buffer| buffer.strong_count() != 0);
        let mut deps = DxrLease::default();
        for inst in instances {
            if let Some(buffer) = self.blas_by_va.get(&inst.AccelerationStructure)
                .and_then(Weak::upgrade)
                .or_else(|| self.blas_cache.values()
                    .find(|cached| cached.result.gpu_va == inst.AccelerationStructure)
                    .map(|cached| cached.result.clone()))
            {
                deps.pin(buffer);
            }
        }
        let mut lease = deps.clone();
        let mut old_deps = DxrLease::default();
        if can_refit {
            for buffer in &self.tlas.as_ref().expect("cached TLAS").blas_deps {
                old_deps.pin(buffer.clone());
            }
        }
        lease.extend(old_deps.clone());
        lease.pin(result.clone());
        lease.pin(staging.clone());
        lease.pin(scratch.clone());
        self.scratch = Some(scratch);
        self.tlas = Some(CachedTlas {
            result,
            legacy_staging: if leased { None } else { Some(staging.clone()) },
            legacy_refit_deps: if leased { Vec::new() } else { old_deps.buffers },
            blas_deps: deps.buffers,
            instance_count,
            allow_update,
        });
        let cached = self.tlas.as_ref().expect("cached TLAS must exist");

        let mut flags = build_flags(allow_update);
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
                    InstanceDescs: staging.gpu_va,
                },
            },
            SourceAccelerationStructureData: if can_refit { cached.result.gpu_va } else { 0 },
            ScratchAccelerationStructureData: scratch_va,
        };

        record_as_build(
            &list4,
            &desc,
            &cached.result.resource,
            &self.scratch.as_ref().expect("scratch allocated").resource,
            can_refit,
        );

        if can_refit {
            self.tlas_refits += 1;
        } else {
            self.tlas_builds += 1;
        }

        Ok((
            TlasHandle {
                host_gpu_va: cached.result.gpu_va,
                result_bytes: cached.result.size_bytes,
                instance_count,
                was_refit: can_refit,
            },
            lease,
        ))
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

    /// Drops cache ownership of a BLAS; TLAS dependencies and leases retain its charge.
    pub fn evict_blas(&mut self, guest_addr: u64) -> bool {
        self.blas_cache.remove(&guest_addr).is_some()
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
        self.blas_by_va.retain(|_, buffer| buffer.strong_count() != 0);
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

    pub fn topology_rebuilds(&self) -> u64 {
        self.blas_topology_rebuilds
    }

    pub fn touch_blas(&mut self, guest_addr: u64, frame_index: u64) -> bool {
        if let Some(cached) = self.blas_cache.get_mut(&guest_addr) {
            cached.last_used_frame = frame_index;
            true
        } else {
            false
        }
    }

    pub fn blas_last_used_frame(&self, guest_addr: u64) -> Option<u64> {
        self.blas_cache.get(&guest_addr).map(|cached| cached.last_used_frame)
    }

    pub fn dummy_tlas_gpu_va(&self) -> Option<u64> {
        self.dummy_tlas.as_ref().map(|buf| buf.gpu_va)
    }

    /// Readiness contract for dispatch consumers: `Some(va)` selects the real
    /// TLAS, or the empty dummy when no real TLAS exists. `None` means no TLAS
    /// build has been recorded successfully; do not issue hardware ray queries
    /// with an unbound TLAS slot. Check after the best-effort dispatch hook,
    /// including after dummy initialization failure or engine lock contention.
    ///
    /// This is recording readiness, not a GPU completion fence: the consumer
    /// must execute after the build/barriers in the same list or with queue
    /// synchronization, and keep engine-owned resources alive until completion.
    pub fn effective_tlas_gpu_va(&self) -> Option<u64> {
        self.current_tlas_gpu_va().or_else(|| self.dummy_tlas_gpu_va())
    }

    /// Acquires the effective TLAS and its exact BLAS versions atomically.
    /// Queue ordering with its recorded builds remains the caller's responsibility.
    /// Only engine-owned BLAS resources are pinned; external BLAS VAs supplied to
    /// record_build_tlas[_leased] must remain caller-owned through every GPU use.
    pub fn acquire_effective_tlas(&self) -> Option<(u64, DxrLease)> {
        let mut lease = DxrLease::default();
        let result = if let Some(tlas) = &self.tlas {
            for buffer in &tlas.blas_deps {
                lease.pin(buffer.clone());
            }
            &tlas.result
        } else {
            self.dummy_tlas.as_ref()?
        };
        lease.pin(result.clone());
        Some((result.gpu_va, lease))
    }

    /// Whether the real TLAS contains instances; this is not a readiness check.
    /// A successfully recorded empty dummy is ready while this returns false.
    pub fn is_tlas_live(&self) -> bool {
        self.current_tlas_instance_count() > 0
    }

    /// Records an empty TLAS once so frame zero has a valid acceleration structure.
    /// Publishes its VA only after recording the build and UAV barrier. Failure
    /// leaves the dummy and existing shared scratch unchanged and is retryable.
    /// Raw-list callers MUST wait for GPU completion before subsequent scratch
    /// growth, build/refit/replacement, trim/eviction, or engine drop.
    /// Use the leased APIs plus acquire_effective_tlas otherwise.
    pub fn ensure_dummy_tlas(&mut self, list: &ID3D12GraphicsCommandList) -> Result<u64, DxrError> {
        self.ensure_dummy_tlas_internal(list, false).map(|(handle, _)| handle)
    }

    /// Returns allocation ownership to retain through GPU completion.
    /// The caller must also order consumers after the recorded build on the GPU.
    pub fn ensure_dummy_tlas_leased(&mut self, list: &ID3D12GraphicsCommandList) -> Result<(u64, DxrLease), DxrError> {
        self.ensure_dummy_tlas_internal(list, true)
    }

    fn ensure_dummy_tlas_internal(&mut self, list: &ID3D12GraphicsCommandList, _leased: bool) -> Result<(u64, DxrLease), DxrError> {
        if let Some(buf) = &self.dummy_tlas {
            return Ok((buf.gpu_va, DxrLease { buffers: vec![buf.clone()] }));
        }
        let list4: ID3D12GraphicsCommandList4 =
            list.cast().map_err(|_| DxrError::CommandListCastFailed)?;
        let prebuild = self.query_tlas_prebuild(0, false)?;
        let result = self.alloc_as_buffer(prebuild.result_bytes.max(AS_ALIGNMENT))?;
        let scratch = self.prepare_scratch(prebuild.scratch_bytes.max(AS_ALIGNMENT))?;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: result.gpu_va,
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: build_flags(false),
                NumDescs: 0,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: 0,
                },
            },
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.gpu_va,
        };
        record_as_build(
            &list4,
            &desc,
            &result.resource,
            &scratch.resource,
            false,
        );
        let gpu_va = result.gpu_va;
        let lease = DxrLease { buffers: vec![result.clone(), scratch.clone()] };
        self.scratch = Some(scratch);
        self.dummy_tlas = Some(result);
        Ok((gpu_va, lease))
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
            "dxr: blas={} builds={} refits={} rebuilds={} tlas_builds={} tlas_refits={} tlas_inst={} vram={:.1}/{:.1}MB peak={:.1}MB rejects={} rebar={}",
            s.blas_count,
            s.blas_builds,
            s.blas_refits,
            self.topology_rebuilds(),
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
    /// Raw-list callers MUST wait for GPU completion before subsequent scratch
    /// growth, build/refit/replacement, trim/eviction, or engine drop.
    /// Use the leased APIs plus acquire_effective_tlas otherwise.
    pub fn ingest_rdna_blas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        raw_bvh_bytes: &[u8],
        allow_update: bool,
        frame_index: u64,
    ) -> Result<Option<BlasHandle>, DxrError> {
        self.ingest_rdna_blas_internal(list, guest_addr, raw_bvh_bytes, allow_update, frame_index, false).map(|value| value.map(|(handle, _)| handle))
    }

    /// Returns allocation ownership to retain through GPU completion.
    /// The caller must also order consumers after the recorded build on the GPU.
    pub fn ingest_rdna_blas_leased(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        raw_bvh_bytes: &[u8],
        allow_update: bool,
        frame_index: u64,
    ) -> Result<Option<(BlasHandle, DxrLease)>, DxrError> {
        self.ingest_rdna_blas_internal(list, guest_addr, raw_bvh_bytes, allow_update, frame_index, true)
    }

    fn ingest_rdna_blas_internal(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        raw_bvh_bytes: &[u8],
        allow_update: bool,
        frame_index: u64,
        leased: bool,
    ) -> Result<Option<(BlasHandle, DxrLease)>, DxrError> {
        let header = crate::dxr::rdna_bvh::RdnaBvhHeader::parse(raw_bvh_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 BLAS header"))?;
        if header.is_packed() || !header.is_bottom_level() {
            return Ok(None);
        }

        let extracted = crate::dxr::rdna_bvh::extract_blas_triangles_with_metadata(raw_bvh_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 BLAS triangles"))?;
        if extracted.triangles.is_empty() {
            return Ok(None);
        }

        let opaque_count = extracted.triangles.iter().filter(|tri| tri.meta.is_opaque).count();
        let mut opaque_vertices = Vec::with_capacity(opaque_count * 3);
        let mut non_opaque_vertices = Vec::with_capacity((extracted.triangles.len() - opaque_count) * 3);
        for tri in &extracted.triangles {
            let vertices = if tri.meta.is_opaque { &mut opaque_vertices } else { &mut non_opaque_vertices };
            vertices.extend_from_slice(&tri.triangle.vertices);
        }

        self.record_build_blas_geometries_internal(list, guest_addr, &opaque_vertices, &non_opaque_vertices, allow_update, frame_index, leased)
            .map(Some)
    }

    /// Parses an unpacked RDNA2/Scarlett TLAS byte slice, resolves each instance's
    /// `blas_guest_addr` against the host `blas_cache`, and builds/refits the host DXR TLAS.
    /// Raw-list callers MUST wait for GPU completion before subsequent scratch
    /// growth, build/refit/replacement, trim/eviction, or engine drop.
    /// Use the leased APIs plus acquire_effective_tlas otherwise.
    pub fn ingest_rdna_tlas(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        raw_tlas_bytes: &[u8],
        allow_update: bool,
    ) -> Result<Option<TlasHandle>, DxrError> {
        self.ingest_rdna_tlas_internal(list, raw_tlas_bytes, allow_update, false).map(|value| value.map(|(handle, _)| handle))
    }

    /// Returns allocation ownership to retain through GPU completion.
    /// The caller must also order consumers after the recorded build on the GPU.
    pub fn ingest_rdna_tlas_leased(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        raw_tlas_bytes: &[u8],
        allow_update: bool,
    ) -> Result<Option<(TlasHandle, DxrLease)>, DxrError> {
        self.ingest_rdna_tlas_internal(list, raw_tlas_bytes, allow_update, true)
    }

    fn ingest_rdna_tlas_internal(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        raw_tlas_bytes: &[u8],
        allow_update: bool,
        leased: bool,
    ) -> Result<Option<(TlasHandle, DxrLease)>, DxrError> {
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

        self.record_build_tlas_internal(list, &d3d_instances, allow_update, leased)
            .map(Some)
    }

    fn build_blas_recorded(
        &mut self,
        recording: &mut DxrRecording,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        opaque_vertices: &[[f32; 3]],
        non_opaque_vertices: &[[f32; 3]],
        allow_update: bool,
        frame_index: u64,
    ) -> Result<(BlasHandle, DxrLease), DxrError> {
        let vertex_count = opaque_vertices.len().checked_add(non_opaque_vertices.len())
            .filter(|&n| n > 0 && n <= u32::MAX as usize)
            .ok_or(DxrError::InvalidGeometry("invalid total vertex count"))?;
        if opaque_vertices.len() % 3 != 0 || non_opaque_vertices.len() % 3 != 0 {
            return Err(DxrError::InvalidGeometry("vertices must be a multiple of 3"));
        }
        let list4: ID3D12GraphicsCommandList4 =
            list.cast().map_err(|_| DxrError::CommandListCastFailed)?;
        let triangle_count = (vertex_count / 3) as u32;
        let opaque_tri_count = (opaque_vertices.len() / 3) as u32;
        let non_opaque_tri_count = (non_opaque_vertices.len() / 3) as u32;
        let is_opaque = non_opaque_vertices.is_empty();
        let mut geometries = [D3D12_RAYTRACING_GEOMETRY_DESC::default(); 2];
        let mut geometry_count = 0u32;
        for (vertices, opaque) in [(opaque_vertices, true), (non_opaque_vertices, false)] {
            if !vertices.is_empty() {
                geometries[geometry_count as usize] = triangle_geometry(vertices.len() as u32, 0, opaque);
                geometry_count += 1;
            }
        }
        let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: build_flags(allow_update),
            NumDescs: geometry_count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: geometries.as_ptr(),
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: the geometry array remains live through the prebuild query and build.
        unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info); }
        let prebuild = PrebuildSizes {
            result_bytes: align_up(info.ResultDataMaxSizeInBytes, AS_ALIGNMENT),
            scratch_bytes: align_up(info.ScratchDataSizeInBytes, AS_ALIGNMENT),
            update_scratch_bytes: align_up(info.UpdateScratchDataSizeInBytes, AS_ALIGNMENT),
        };

        let source = recording.blas.get(&guest_addr).or_else(|| recording.selected_blas.get(&guest_addr)).or_else(|| self.blas_cache.get(&guest_addr)).cloned();
        let can_refit = source.as_ref().is_some_and(|cached| {
            cached.allow_update
                && allow_update
                && cached.triangle_count == triangle_count
                && cached.geometry_count == geometry_count
                && cached.opaque_triangle_count == opaque_tri_count
                && cached.non_opaque_triangle_count == non_opaque_tri_count
                && cached.is_opaque == is_opaque
                && cached.result.size_bytes >= prebuild.result_bytes
        });

        let scratch_needed = if can_refit {
            prebuild.update_scratch_bytes.max(AS_ALIGNMENT)
        } else {
            prebuild.scratch_bytes.max(AS_ALIGNMENT)
        };
        let upload_bytes = (vertex_count as u64 * 12).max(AS_ALIGNMENT);
        let staging = self.alloc_staging_buffer(upload_bytes)?;
        upload_vertex_groups(&staging.resource, opaque_vertices, non_opaque_vertices)?;
        let result = self.alloc_as_buffer(prebuild.result_bytes)?;
        let scratch = self.prepare_recording_scratch(recording, scratch_needed)?;
        let mut cached = CachedBlas {
            result: result.clone(), publication_order: None, legacy_staging: None, triangle_count, geometry_count,
            opaque_triangle_count: opaque_tri_count, non_opaque_triangle_count: non_opaque_tri_count,
            is_opaque, allow_update, last_used_frame: frame_index,
        };
        let mut lease = DxrLease::default();
        lease.pin(result.clone());
        lease.pin(staging.clone());
        lease.pin(scratch.clone());
        if can_refit { lease.pin(source.as_ref().unwrap().result.clone()); }
        let mut offset = 0;
        let mut index = 0;
        for (vertices, opaque) in [(opaque_vertices, true), (non_opaque_vertices, false)] {
            if !vertices.is_empty() {
                geometries[index] = triangle_geometry(vertices.len() as u32, staging.gpu_va + offset, opaque);
                offset += size_of_val(vertices) as u64;
                index += 1;
            }
        }
        if can_refit {
            inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }

        let scratch_va = scratch.gpu_va;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: cached.result.gpu_va,
            Inputs: inputs,
            SourceAccelerationStructureData: if can_refit { source.as_ref().unwrap().result.gpu_va } else { 0 },
            ScratchAccelerationStructureData: scratch_va,
        };

        record_as_build(
            &list4,
            &desc,
            &cached.result.resource,
            &scratch.resource,
            can_refit,
        );

        if can_refit {
            self.blas_refits += 1;
        } else {
            self.blas_builds += 1;
        }

        if !can_refit && source.as_ref().is_some_and(|c| c.allow_update || allow_update) {
            self.blas_topology_rebuilds += 1;
        }
        let order = self.publication_key(guest_addr);
        cached.publication_order = Some(order.clone());
        recording.orders.insert(guest_addr, order);
        recording.blas.insert(guest_addr, cached.clone());
        recording.scratch = Some(scratch.clone());
        recording.keep(lease.clone());
        Ok((
            BlasHandle {
                guest_addr,
                host_gpu_va: cached.result.gpu_va,
                result_bytes: cached.result.size_bytes,
                triangle_count,
                was_refit: can_refit,
            },
            lease,
        ))
    }

    fn build_tlas_recorded(
        &mut self,
        recording: &mut DxrRecording,
        list: &ID3D12GraphicsCommandList,
        instances: &[D3D12_RAYTRACING_INSTANCE_DESC],
        allow_update: bool,
    ) -> Result<(TlasHandle, DxrLease), DxrError> {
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

        let local = recording.tlas.is_some();
        let source = recording.tlas.as_ref().or(self.tlas.as_ref()).cloned();
        let can_refit = source.as_ref().is_some_and(|cached| {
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
        let upload_bytes = (size_of_val(instances) as u64).max(AS_ALIGNMENT);
        let staging = self.alloc_staging_buffer(upload_bytes)?;
        upload_slice(&staging.resource, instances)?;
        let result = if can_refit && local {
            source.as_ref().unwrap().result.clone()
        } else {
            self.alloc_as_buffer(prebuild.result_bytes)?
        };
        let scratch = self.prepare_recording_scratch(recording, scratch_needed)?;
        let mut deps = DxrLease::default();
        for inst in instances {
            let buffer = recording.blas.values().chain(recording.selected_blas.values()).chain(self.blas_cache.values())
                .find(|c| c.result.gpu_va == inst.AccelerationStructure)
                .ok_or(DxrError::InvalidGeometry("unowned managed BLAS"))?;
            deps.pin(buffer.result.clone());
        }
        let mut lease = deps.clone();
        let mut old_deps = DxrLease::default();
        if can_refit {
            for buffer in &source.as_ref().unwrap().blas_deps {
                old_deps.pin(buffer.clone());
            }
        }
        lease.extend(old_deps.clone());
        if can_refit { lease.pin(source.as_ref().unwrap().result.clone()); }
        lease.pin(result.clone());
        lease.pin(staging.clone());
        lease.pin(scratch.clone());

        let cached = CachedTlas {
            result,
            legacy_staging: None,
            legacy_refit_deps: Vec::new(),
            blas_deps: deps.buffers,
            instance_count,
            allow_update,
        };

        let mut flags = build_flags(allow_update);
        if can_refit {
            flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }

        let scratch_va = scratch.gpu_va;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: cached.result.gpu_va,
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: instance_count,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: staging.gpu_va,
                },
            },
            SourceAccelerationStructureData: if can_refit { source.as_ref().unwrap().result.gpu_va } else { 0 },
            ScratchAccelerationStructureData: scratch_va,
        };

        record_as_build(
            &list4,
            &desc,
            &cached.result.resource,
            &scratch.resource,
            can_refit,
        );

        if can_refit {
            self.tlas_refits += 1;
        } else {
            self.tlas_builds += 1;
        }

        recording.tlas = Some(cached.clone());
        recording.scratch = Some(scratch.clone());
        recording.keep(lease.clone());
        Ok((
            TlasHandle {
                host_gpu_va: cached.result.gpu_va,
                result_bytes: cached.result.size_bytes,
                instance_count,
                was_refit: can_refit,
            },
            lease,
        ))
    }

    pub(crate) fn ingest_rdna_blas_recorded(
        &mut self,
        recording: &mut DxrRecording,
        list: &ID3D12GraphicsCommandList,
        guest_addr: u64,
        raw_bvh_bytes: &[u8],
        allow_update: bool,
        frame_index: u64,
    ) -> Result<Option<BlasHandle>, DxrError> {
        self.claim_recording(recording)?;
        let header = crate::dxr::rdna_bvh::RdnaBvhHeader::parse(raw_bvh_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 BLAS header"))?;
        if header.is_packed() || !header.is_bottom_level() {
            return Ok(None);
        }

        let extracted = crate::dxr::rdna_bvh::extract_blas_triangles_with_metadata(raw_bvh_bytes)
            .map_err(|_| DxrError::InvalidGeometry("invalid RDNA2 BLAS triangles"))?;
        if extracted.triangles.is_empty() {
            return Ok(None);
        }

        let opaque_count = extracted.triangles.iter().filter(|tri| tri.meta.is_opaque).count();
        let mut opaque_vertices = Vec::with_capacity(opaque_count * 3);
        let mut non_opaque_vertices = Vec::with_capacity((extracted.triangles.len() - opaque_count) * 3);
        for tri in &extracted.triangles {
            let vertices = if tri.meta.is_opaque { &mut opaque_vertices } else { &mut non_opaque_vertices };
            vertices.extend_from_slice(&tri.triangle.vertices);
        }

        self.build_blas_recorded(recording, list, guest_addr, &opaque_vertices, &non_opaque_vertices, allow_update, frame_index)
            .map(|(handle, _)| Some(handle))
    }

    pub(crate) fn ingest_rdna_tlas_recorded(
        &mut self,
        recording: &mut DxrRecording,
        list: &ID3D12GraphicsCommandList,
        raw_tlas_bytes: &[u8],
        allow_update: bool,
    ) -> Result<Option<TlasHandle>, DxrError> {
        self.claim_recording(recording)?;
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
            let Some(blas) = recording.blas.get(&inst.blas_gpu_addr).or_else(|| recording.selected_blas.get(&inst.blas_gpu_addr)).or_else(|| self.blas_cache.get(&inst.blas_gpu_addr)) else {
                continue;
            };
            if let Ok(desc) = crate::dxr::rdna_bvh::to_d3d12_instance_desc(inst, blas.result.gpu_va)
            {
                d3d_instances.push(desc);
            }
        }
        if d3d_instances.is_empty() {
            return Ok(None);
        }

        self.build_tlas_recorded(recording, list, &d3d_instances, allow_update)
            .map(|(handle, _)| Some(handle))
    }

    pub(crate) fn ensure_dummy_tlas_recorded(&mut self, recording: &mut DxrRecording, list: &ID3D12GraphicsCommandList) -> Result<u64, DxrError> {
        self.claim_recording(recording)?;
        if let Some(buf) = recording.dummy.as_ref().or(self.dummy_tlas.as_ref()) {
            return Ok(buf.gpu_va);
        }
        let list4: ID3D12GraphicsCommandList4 =
            list.cast().map_err(|_| DxrError::CommandListCastFailed)?;
        let prebuild = self.query_tlas_prebuild(0, false)?;
        let result = self.alloc_as_buffer(prebuild.result_bytes.max(AS_ALIGNMENT))?;
        let scratch = self.prepare_recording_scratch(recording, prebuild.scratch_bytes.max(AS_ALIGNMENT))?;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: result.gpu_va,
            Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: build_flags(false),
                NumDescs: 0,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: 0,
                },
            },
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.gpu_va,
        };
        record_as_build(
            &list4,
            &desc,
            &result.resource,
            &scratch.resource,
            false,
        );
        let gpu_va = result.gpu_va;
        let lease = DxrLease { buffers: vec![result.clone(), scratch.clone()] };
        recording.dummy = Some(result);
        recording.scratch = Some(scratch.clone());
        recording.keep(lease);
        Ok(gpu_va)
    }

    pub(crate) fn recording_owner(&self) -> usize { Arc::as_ptr(&self.budget) as usize }

    fn claim_recording(&self, recording: &mut DxrRecording) -> Result<(), DxrError> {
        let owner = self.recording_owner();
        if recording.owner.is_some_and(|previous| previous != owner) {
            return Err(DxrError::InvalidGeometry("foreign DXR recording"));
        }
        recording.owner = Some(owner);
        Ok(())
    }

    fn publication_key(&self, key: u64) -> Arc<PublicationKey> {
        let mut registry = self.managed_orders.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(token) = registry.get(&key).and_then(Weak::upgrade) { return token; }
        let token = Arc::new(PublicationKey {
            key, latest: Default::default(), registry: Arc::downgrade(&self.managed_orders),
        });
        registry.insert(key, Arc::downgrade(&token));
        token
    }

    pub(crate) fn reuse_blas_recorded(&mut self, recording: &mut DxrRecording,
        guest_addr: u64, frame_index: u64, allow_update: bool) -> bool {
        if self.claim_recording(recording).is_err() { return false; }
        let Some(cached) = recording.blas.get_mut(&guest_addr)
            .or_else(|| recording.selected_blas.get_mut(&guest_addr))
            .or_else(|| self.blas_cache.get_mut(&guest_addr)) else { return false; };
        if cached.allow_update != allow_update || (allow_update && cached.last_used_frame != frame_index) { return false; }
        cached.last_used_frame = frame_index;
        let cached = cached.clone();
        recording.pins.pin(cached.result.clone());
        recording.selected_blas.insert(guest_addr, cached);
        true
    }
    pub(crate) fn acquire_tlas_recorded(&self, recording: &DxrRecording) -> Option<(u64, DxrLease)> {
        if recording.owner.is_some_and(|owner| owner != self.recording_owner()) { return None; }
        let mut lease = DxrLease::default();
        let result = if let Some(tlas) = recording.tlas.as_ref().or(self.tlas.as_ref()) {
            for dep in &tlas.blas_deps { lease.pin(dep.clone()); }
            &tlas.result
        } else { recording.dummy.as_ref().or(self.dummy_tlas.as_ref())? };
        lease.pin(result.clone());
        Some((result.gpu_va, lease))
    }
    pub(crate) fn publish_retired_dxr(&mut self, mut recording: DxrRecording, order: DxrSubmissionOrder) {
        for (key, value) in recording.blas.drain() {
            let mut latest = recording.orders[&key].latest.lock().unwrap_or_else(|e| e.into_inner());
            if latest.is_none_or(|previous| order > previous) {
                *latest = Some(order);
                self.blas_cache.insert(key, value);
            }
        }
        if let Some(value) = recording.tlas.take() {
            if self.managed_tlas_order.is_none_or(|previous| order > previous) {
                self.managed_tlas_order = Some(order);
                self.tlas = Some(value);
            }
        }
        if self.dummy_tlas.is_none() { self.dummy_tlas = recording.dummy.take(); }
        drop(recording);

    }

    fn prepare_recording_scratch(
        &mut self, recording: &DxrRecording, needed_bytes: u64,
    ) -> Result<Arc<TrackedBuffer>, DxrError> {
        let aligned = align_up(needed_bytes.max(AS_ALIGNMENT), AS_ALIGNMENT);
        if let Some(scratch) = recording.scratch.as_ref().filter(|scratch| scratch.size_bytes >= aligned) {
            return Ok(scratch.clone());
        }
        self.alloc_uav_buffer(aligned, D3D12_RESOURCE_STATE_COMMON, OwnerKind::CardBuffer)
    }

    fn prepare_scratch(&mut self, needed_bytes: u64) -> Result<Arc<TrackedBuffer>, DxrError> {
        let aligned = align_up(needed_bytes.max(AS_ALIGNMENT), AS_ALIGNMENT);
        if let Some(buffer) = self.scratch.as_ref().filter(|buf| buf.size_bytes >= aligned) {
            return Ok(buffer.clone());
        }
        self.alloc_uav_buffer(aligned, D3D12_RESOURCE_STATE_COMMON, OwnerKind::CardBuffer)
    }

    fn alloc_as_buffer(&mut self, size_bytes: u64) -> Result<Arc<TrackedBuffer>, DxrError> {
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
    ) -> Result<Arc<TrackedBuffer>, DxrError> {
        self.reserve_budget(size_bytes)?;
        match create_committed_buffer(
            &self.device5,
            &self.budget,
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

    fn alloc_staging_buffer(&mut self, size_bytes: u64) -> Result<Arc<TrackedBuffer>, DxrError> {
        self.reserve_budget(size_bytes)?;
        if self.rebar_staging_active {
            if let Ok(buf) = create_committed_buffer(
                &self.device5,
                &self.budget,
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
            &self.budget,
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
}

fn build_flags(allow_update: bool) -> windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    if allow_update {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
            | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
    } else {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
    }
}

fn triangle_geometry(vertex_count: u32, gpu_va: u64, is_opaque: bool) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: if is_opaque { D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE } else { D3D12_RAYTRACING_GEOMETRY_FLAG_NONE },
        Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: DXGI_FORMAT_UNKNOWN,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 0,
                VertexCount: vertex_count,
                IndexBuffer: 0,
                VertexBuffer: windows::Win32::Graphics::Direct3D12::D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: gpu_va,
                    StrideInBytes: 12,
                },
            },
        },
    }
}

fn upload_vertex_groups(resource: &ID3D12Resource, opaque: &[[f32; 3]], non_opaque: &[[f32; 3]]) -> Result<(), DxrError> {
    let mut ptr = std::ptr::null_mut();
    let read_range = D3D12_RANGE { Begin: 0, End: 0 };
    // SAFETY: staging has capacity for both slices. Only write-only memcpy touches the mapping.
    unsafe {
        resource.Map(0, Some(&read_range), Some(&mut ptr))
            .map_err(|e| DxrError::D3d12CallFailed("ID3D12Resource::Map", e.code().0))?;
        let vertices = ptr.cast::<[f32; 3]>();
        std::ptr::copy_nonoverlapping(opaque.as_ptr(), vertices, opaque.len());
        std::ptr::copy_nonoverlapping(non_opaque.as_ptr(), vertices.add(opaque.len()), non_opaque.len());
        resource.Unmap(0, None);
    }
    Ok(())
}

fn create_committed_buffer(
    device5: &ID3D12Device5,
    budget: &Arc<DxrVramBudget>,
    heap_type: D3D12_HEAP_TYPE,
    size_bytes: u64,
    flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
    owner: OwnerKind,
) -> Result<Arc<TrackedBuffer>, DxrError> {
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

    Ok(Arc::new(TrackedBuffer {
        resource,
        gpu_va,
        size_bytes,
        owner,
        budget: budget.clone(),
    }))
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

/// Serializes shared scratch reuse and releases the temporary COM references in
/// the Windows bindings' manually dropped barrier unions after recording.
fn record_as_build(
    list: &ID3D12GraphicsCommandList4,
    desc: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    result: &ID3D12Resource,
    scratch: &ID3D12Resource,
    is_refit: bool,
) {
    let mut scratch_barriers = [if is_refit || desc.SourceAccelerationStructureData == 0 {
        let mut barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            ..Default::default()
        };
        barrier.Anonymous.UAV = std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
            pResource: std::mem::ManuallyDrop::new(None),
        });
        barrier
    } else {
        uav_barrier(scratch)
    }];
    let mut result_barriers = [uav_barrier(result)];
    // SAFETY: descriptors and engine-owned resources remain live while recording.
    // Each barrier contains None or one cloned reference, released exactly once.
    // Refit uses a global UAV barrier to order earlier readers and writers of
    // both the in-place result and shared scratch before PERFORM_UPDATE.
    unsafe {
        list.ResourceBarrier(&scratch_barriers);
        list.BuildRaytracingAccelerationStructure(desc, None);
        list.ResourceBarrier(&result_barriers);
        std::mem::ManuallyDrop::drop(&mut (*scratch_barriers[0].Anonymous.UAV).pResource);
        std::mem::ManuallyDrop::drop(&mut (*result_barriers[0].Anonymous.UAV).pResource);
    }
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
