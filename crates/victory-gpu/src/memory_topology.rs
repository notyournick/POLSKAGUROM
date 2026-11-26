//! Host GPU memory topology detection (UMA, Discrete ReBAR, Discrete NoReBAR, WARP).

use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_ARCHITECTURE1, D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_D3D12_OPTIONS5,
    D3D12_FEATURE_DATA_ARCHITECTURE1, D3D12_FEATURE_DATA_D3D12_OPTIONS16,
    D3D12_FEATURE_DATA_D3D12_OPTIONS5, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::{DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter3};

/// Classified host GPU memory topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTopology {
    IntegratedUma,
    DiscreteRebar,
    DiscreteNoRebar,
    SoftwareWarp,
    Unknown,
}

impl MemoryTopology {
    /// Returns the canonical string representation of this topology.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IntegratedUma => "Integrated_UMA",
            Self::DiscreteRebar => "Discrete_ReBAR",
            Self::DiscreteNoRebar => "Discrete_NoReBAR",
            Self::SoftwareWarp => "Software_WARP",
            Self::Unknown => "Unknown",
        }
    }
}

/// Supported DirectX Raytracing (DXR) tier on the host device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaytracingTier {
    NotSupported,
    Tier1_0,
    Tier1_1,
}

impl RaytracingTier {
    /// Returns the canonical string representation of this raytracing tier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotSupported => "NotSupported",
            Self::Tier1_0 => "Tier_1_0",
            Self::Tier1_1 => "Tier_1_1",
        }
    }

    /// Returns `true` if inline RayQuery (DXR Tier 1.1) is supported.
    pub const fn supports_ray_query(self) -> bool {
        matches!(self, Self::Tier1_1)
    }
}

/// Pure classification of host DXR raytracing tier from `D3D12_RAYTRACING_TIER` raw value.
pub fn classify_raytracing_tier(raw_tier: i32) -> RaytracingTier {
    if raw_tier >= 11 {
        RaytracingTier::Tier1_1
    } else if raw_tier == 10 {
        RaytracingTier::Tier1_0
    } else {
        RaytracingTier::NotSupported
    }
}

/// Detected host GPU memory topology and adapter capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryTopologyInfo {
    pub topology: MemoryTopology,
    pub adapter_name: String,
    pub dedicated_vram_mb: u64,
    pub shared_sys_mb: u64,
    pub uma: bool,
    pub cache_coherent_uma: bool,
    pub gpu_upload_heap_supported: bool,
    pub is_software: bool,
    pub raytracing_tier: RaytracingTier,
}

static TOPOLOGY: OnceLock<MemoryTopologyInfo> = OnceLock::new();

/// Pure classification of host GPU memory topology from adapter and device flags.
pub fn classify_topology(
    uma: bool,
    gpu_upload_heap_supported: bool,
    dedicated_vram_bytes: u64,
    is_software: bool,
) -> MemoryTopology {
    if is_software {
        MemoryTopology::SoftwareWarp
    } else if uma {
        MemoryTopology::IntegratedUma
    } else if dedicated_vram_bytes > 0 && gpu_upload_heap_supported {
        MemoryTopology::DiscreteRebar
    } else if dedicated_vram_bytes > 0 {
        MemoryTopology::DiscreteNoRebar
    } else {
        MemoryTopology::Unknown
    }
}

/// Returns the detected memory topology info, if `detect_and_store` has run.
pub fn current() -> Option<&'static MemoryTopologyInfo> {
    TOPOLOGY.get()
}

/// Returns `true` if the detected topology supports `D3D12_HEAP_TYPE_GPU_UPLOAD`.
pub fn supports_gpu_upload_heap() -> bool {
    TOPOLOGY
        .get()
        .is_some_and(|info| info.gpu_upload_heap_supported)
}

/// Returns the detected DXR raytracing tier, or `RaytracingTier::NotSupported` if not yet initialized.
pub fn raytracing_tier() -> RaytracingTier {
    TOPOLOGY
        .get()
        .map_or(RaytracingTier::NotSupported, |info| info.raytracing_tier)
}

/// Returns `true` if the detected device supports DXR Tier 1.1 (`RayQuery`).
pub fn supports_dxr_1_1() -> bool {
    raytracing_tier().supports_ray_query()
}

/// Queries D3D12 device and DXGI adapter capabilities, stores them once, and logs the result.
pub(crate) fn detect_and_store(
    device: &ID3D12Device,
    adapter: Option<&IDXGIAdapter3>,
) -> &'static MemoryTopologyInfo {
    TOPOLOGY.get_or_init(|| {
        let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE1 {
            NodeIndex: 0,
            ..Default::default()
        };
        let arch_ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_ARCHITECTURE1,
                (&raw mut arch).cast(),
                size_of::<D3D12_FEATURE_DATA_ARCHITECTURE1>() as u32,
            )
        }
        .is_ok();
        let uma = arch_ok && arch.UMA.as_bool();
        let cache_coherent_uma = arch_ok && arch.CacheCoherentUMA.as_bool();

        let mut options16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        let opts_ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut options16).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
            )
        }
        .is_ok();
        let gpu_upload_heap_supported = opts_ok && options16.GPUUploadHeapSupported.as_bool();

        let mut options5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        let opts5_ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut options5).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32,
            )
        }
        .is_ok();
        let raytracing_tier = if opts5_ok {
            classify_raytracing_tier(options5.RaytracingTier.0)
        } else {
            RaytracingTier::NotSupported
        };

        let (adapter_name, dedicated_vram_bytes, shared_sys_bytes, is_software) =
            if let Some(ad) = adapter {
                if let Ok(desc) = unsafe { ad.GetDesc1() } {
                    let end = desc
                        .Description
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(desc.Description.len());
                    let name = String::from_utf16_lossy(&desc.Description[..end]);
                    let software = (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
                    (
                        name,
                        desc.DedicatedVideoMemory as u64,
                        desc.SharedSystemMemory as u64,
                        software,
                    )
                } else {
                    (String::from("Unknown"), 0, 0, false)
                }
            } else {
                (String::from("Unknown"), 0, 0, false)
            };

        let topology = classify_topology(
            uma,
            gpu_upload_heap_supported,
            dedicated_vram_bytes,
            is_software,
        );

        let info = MemoryTopologyInfo {
            topology,
            adapter_name,
            dedicated_vram_mb: dedicated_vram_bytes / (1024 * 1024),
            shared_sys_mb: shared_sys_bytes / (1024 * 1024),
            uma,
            cache_coherent_uma,
            gpu_upload_heap_supported,
            is_software,
            raytracing_tier,
        };

        tracing::info!(
            topology = info.topology.as_str(),
            adapter = %info.adapter_name,
            dedicated_vram_mb = info.dedicated_vram_mb,
            shared_sys_mb = info.shared_sys_mb,
            gpu_upload_heap = info.gpu_upload_heap_supported,
            uma = info.uma,
            cache_coherent_uma = info.cache_coherent_uma,
            dxr_tier = info.raytracing_tier.as_str(),
            "MemoryTopology={}",
            info.topology.as_str(),
        );

        info
    })
}
