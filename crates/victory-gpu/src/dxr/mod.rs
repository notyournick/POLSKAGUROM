//! Hardware DXR Tier 1.1 configuration, error types, VRAM budget, and sub-modules.

pub mod accel;
pub mod rdna_bvh;

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::memory_topology::RaytracingTier;

pub const DEFAULT_DXR_VRAM_BUDGET_MB: u64 = 512;
pub const MIN_DXR_VRAM_BUDGET_MB: u64 = 64;
pub const MAX_DXR_VRAM_BUDGET_MB: u64 = 2048;

pub const DEFAULT_DXR_MAX_PROCEED: u32 = 1024;
pub const MIN_DXR_MAX_PROCEED: u32 = 1;
pub const MAX_DXR_MAX_PROCEED: u32 = 65_536;

pub const AS_ALIGNMENT: u64 = 256;
pub const INSTANCE_DESC_ALIGNMENT: u64 = 16;

const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Safely aligns `value` up to `alignment` without panicking on overflow.
pub const fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return value;
    }
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value.saturating_add(alignment - rem)
    }
}

fn parse_bool_true(raw: &str) -> bool {
    let v = raw.trim();
    v.eq_ignore_ascii_case("1")
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("yes")
}

fn parse_bool_false(raw: &str) -> bool {
    let v = raw.trim();
    v.eq_ignore_ascii_case("0")
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("no")
}

/// Runtime configuration for hardware DXR acceleration structure translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxrConfig {
    pub enabled: bool,
    pub vram_budget_bytes: u64,
    pub use_rebar: bool,
    pub max_proceed_steps: u32,
}

impl Default for DxrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            vram_budget_bytes: DEFAULT_DXR_VRAM_BUDGET_MB * BYTES_PER_MIB,
            use_rebar: true,
            max_proceed_steps: DEFAULT_DXR_MAX_PROCEED,
        }
    }
}

impl DxrConfig {
    /// Reads configuration from process environment variables.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Reads configuration using a custom key-lookup function.
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut cfg = Self::default();

        if let Some(val) = lookup("VICTORY_DXR_HW") {
            cfg.enabled = parse_bool_true(&val);
        }

        if let Some(val) = lookup("VICTORY_DXR_VRAM_MB")
            && let Ok(mb) = val.trim().parse::<u64>()
        {
            let clamped = mb.clamp(MIN_DXR_VRAM_BUDGET_MB, MAX_DXR_VRAM_BUDGET_MB);
            cfg.vram_budget_bytes = clamped * BYTES_PER_MIB;
        }

        if let Some(val) = lookup("VICTORY_DXR_REBAR") {
            cfg.use_rebar = !parse_bool_false(&val);
        }

        if let Some(val) = lookup("VICTORY_DXR_MAX_PROCEED")
            && let Ok(steps) = val.trim().parse::<u32>()
        {
            cfg.max_proceed_steps = steps.clamp(MIN_DXR_MAX_PROCEED, MAX_DXR_MAX_PROCEED);
        }

        cfg
    }
}

/// Errors returned by DXR acceleration structure operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DxrError {
    UnsupportedTier(RaytracingTier),
    DeviceCastFailed,
    CommandListCastFailed,
    BudgetExceeded { requested: u64, used: u64, limit: u64 },
    InvalidGeometry(&'static str),
    InvalidAlignment { value: u64, required: u64 },
    D3d12CallFailed(&'static str, i32),
}

impl fmt::Display for DxrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTier(tier) => {
                write!(f, "DXR Tier 1.1 not supported (device tier: {})", tier.as_str())
            }
            Self::DeviceCastFailed => write!(f, "failed to cast ID3D12Device to ID3D12Device5"),
            Self::CommandListCastFailed => {
                write!(f, "failed to cast ID3D12GraphicsCommandList to ID3D12GraphicsCommandList4")
            }
            Self::BudgetExceeded {
                requested,
                used,
                limit,
            } => write!(
                f,
                "DXR VRAM budget exceeded: requested {requested} B, used {used} B, limit {limit} B"
            ),
            Self::InvalidGeometry(reason) => write!(f, "invalid DXR geometry: {reason}"),
            Self::InvalidAlignment { value, required } => {
                write!(f, "invalid alignment: {value:#x} is not aligned to {required}")
            }
            Self::D3d12CallFailed(op, hr) => write!(f, "D3D12 call {op} failed with HRESULT {hr:#010x}"),
        }
    }
}

impl std::error::Error for DxrError {}

/// Lock-free atomic VRAM budget tracker for DXR acceleration structures.
pub struct DxrVramBudget {
    limit_bytes: u64,
    used_bytes: AtomicU64,
    peak_bytes: AtomicU64,
}

impl DxrVramBudget {
    /// Creates a new VRAM budget with the given byte limit.
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            used_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
        }
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    /// Atomically reserves `bytes` if within `limit_bytes`, updating peak usage.
    pub fn try_reserve(&self, bytes: u64) -> Result<(), DxrError> {
        let mut cur = self.used_bytes.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return Err(DxrError::BudgetExceeded {
                    requested: bytes,
                    used: cur,
                    limit: self.limit_bytes,
                });
            };
            if next > self.limit_bytes {
                return Err(DxrError::BudgetExceeded {
                    requested: bytes,
                    used: cur,
                    limit: self.limit_bytes,
                });
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::Relaxed);
                    return Ok(());
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically releases `bytes` with saturating subtraction (never underflows).
    pub fn release(&self, bytes: u64) {
        let mut cur = self.used_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}
