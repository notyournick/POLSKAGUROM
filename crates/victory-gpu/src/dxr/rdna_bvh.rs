//! RDNA2 BVH header, triangle node, and instance node decoder for DXR Tier 1.1.

use std::fmt;

use windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_INSTANCE_DESC;

pub const RDNA_HEADER_BYTES: usize = 64;
pub const RDNA_NODE_BYTES: usize = 64;
pub const RDNA_INSTANCE_BYTES: usize = 128;
pub const RDNA_BVH_VERSION: u16 = 6;

pub const RDNA_MARK_BOTTOM_LEVEL: u16 = 0x8000;
pub const RDNA_MARK_COMPACTED: u16 = 0x0004;
pub const RDNA_MARK_REHYDRATED: u16 = 0x0002;
pub const RDNA_MARK_PACKED: u16 = 0x0100;

pub const TRIANGLE_VERTICES: [[u32; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

/// Errors returned when decoding an RDNA2 BVH buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DxrDecodeError {
    BufferTooShort { expected: usize, actual: usize },
    UnsupportedVersion(u16),
    ZeroNodes,
    SizeOverflow,
    InvalidOffset { offset: usize, len: usize },
    InvalidAlignment { address: u64, required: u64 },
}

impl fmt::Display for DxrDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooShort { expected, actual } => {
                write!(f, "RDNA BVH buffer too short: expected >= {expected} B, got {actual} B")
            }
            Self::UnsupportedVersion(ver) => {
                write!(f, "unsupported RDNA BVH version: {ver} (expected {RDNA_BVH_VERSION})")
            }
            Self::ZeroNodes => write!(f, "RDNA BVH header has zero nodes"),
            Self::SizeOverflow => write!(f, "RDNA BVH size calculation overflowed"),
            Self::InvalidOffset { offset, len } => {
                write!(f, "invalid RDNA BVH offset {offset} for buffer length {len}")
            }
            Self::InvalidAlignment { address, required } => {
                write!(f, "invalid alignment: {address:#x} is not aligned to {required}")
            }
        }
    }
}

impl std::error::Error for DxrDecodeError {}

#[inline]
fn read_u32_le(bytes: &[u8], dword_index: usize) -> u32 {
    let off = dword_index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f32_le(bytes: &[u8], dword_index: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, dword_index))
}

/// Parsed 64-byte RDNA2 BVH header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RdnaBvhHeader {
    pub version: u16,
    pub marks: u16,
    pub node_count: u32,
    pub element_count: u32,
    pub bounds: [f32; 6],
    pub box_offset: u32,
    pub root_ptr: u32,
    pub leaf_offset: u32,
    pub parent_offset: u32,
}

impl RdnaBvhHeader {
    /// Parses a 64-byte RDNA2 BVH header from `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Self, DxrDecodeError> {
        if bytes.len() < RDNA_HEADER_BYTES {
            return Err(DxrDecodeError::BufferTooShort {
                expected: RDNA_HEADER_BYTES,
                actual: bytes.len(),
            });
        }

        let dword0 = read_u32_le(bytes, 0);
        let version = (dword0 & 0xFFFF) as u16;
        let marks = (dword0 >> 16) as u16;
        if version != RDNA_BVH_VERSION {
            return Err(DxrDecodeError::UnsupportedVersion(version));
        }

        let node_count = read_u32_le(bytes, 1);
        if node_count == 0 {
            return Err(DxrDecodeError::ZeroNodes);
        }

        let total_u64 = (u64::from(node_count))
            .checked_add(1)
            .and_then(|n| n.checked_mul(RDNA_NODE_BYTES as u64))
            .ok_or(DxrDecodeError::SizeOverflow)?;
        if usize::try_from(total_u64).is_err() {
            return Err(DxrDecodeError::SizeOverflow);
        }

        let element_count = read_u32_le(bytes, 3);
        let bounds = [
            read_f32_le(bytes, 4),
            read_f32_le(bytes, 5),
            read_f32_le(bytes, 6),
            read_f32_le(bytes, 7),
            read_f32_le(bytes, 8),
            read_f32_le(bytes, 9),
        ];

        Ok(Self {
            version,
            marks,
            node_count,
            element_count,
            bounds,
            box_offset: read_u32_le(bytes, 10),
            root_ptr: read_u32_le(bytes, 12),
            leaf_offset: read_u32_le(bytes, 13),
            parent_offset: read_u32_le(bytes, 14),
        })
    }

    pub const fn is_bottom_level(&self) -> bool {
        (self.marks & RDNA_MARK_BOTTOM_LEVEL) != 0
    }

    pub const fn is_compacted(&self) -> bool {
        (self.marks & RDNA_MARK_COMPACTED) != 0
    }

    pub const fn is_rehydrated(&self) -> bool {
        (self.marks & RDNA_MARK_REHYDRATED) != 0
    }

    pub const fn is_packed(&self) -> bool {
        (self.marks & RDNA_MARK_PACKED) != 0
    }

    /// Returns total BVH byte size `(node_count + 1) * 64` with overflow checking.
    pub fn total_bytes(&self) -> Result<usize, DxrDecodeError> {
        let total_u64 = (u64::from(self.node_count))
            .checked_add(1)
            .and_then(|n| n.checked_mul(RDNA_NODE_BYTES as u64))
            .ok_or(DxrDecodeError::SizeOverflow)?;
        usize::try_from(total_u64).map_err(|_| DxrDecodeError::SizeOverflow)
    }
}

/// Decoded triangle from an RDNA2 triangle leaf node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RdnaTriangle {
    pub vertices: [[f32; 3]; 3],
    pub node_offset: u32,
    pub tri_index: u8,
}

/// Extracted BLAS header and decoded triangles.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtractedBlas {
    pub header: RdnaBvhHeader,
    pub triangles: Vec<RdnaTriangle>,
}

pub const RDNA_GEOM_FLAG_NON_OPAQUE: u8 = 0x1;
pub const RDNA_GEOM_FLAG_NO_DUPLICATE_ANYHIT: u8 = 0x2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdnaTriangleMetadata {
    pub geometry_index: u32,
    pub geometry_flags: u8,
    pub is_opaque: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RdnaTriangleWithMeta {
    pub triangle: RdnaTriangle,
    pub meta: RdnaTriangleMetadata,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExtractedBlasWithMeta {
    pub header: RdnaBvhHeader,
    pub triangles: Vec<RdnaTriangleWithMeta>,
}

pub fn decode_triangle_sideband(words: &[u32; 16], tri_index: u8) -> RdnaTriangleMetadata {
    let id_byte = ((words[15] >> (8 * (tri_index & 3))) & 0xFF) as u8;
    let geometry_flags = (id_byte >> 4) & 0x03;
    RdnaTriangleMetadata {
        geometry_index: u32::from((id_byte >> 6) & 0x03),
        geometry_flags,
        is_opaque: (geometry_flags & RDNA_GEOM_FLAG_NON_OPAQUE) == 0,
    }
}

pub fn decode_sideband_entry(sideband_dword: u32) -> RdnaTriangleMetadata {
    let geometry_flags = ((sideband_dword >> 24) & 0x03) as u8;
    RdnaTriangleMetadata {
        geometry_index: sideband_dword & 0x00FF_FFFF,
        geometry_flags,
        is_opaque: (geometry_flags & RDNA_GEOM_FLAG_NON_OPAQUE) == 0,
    }
}

pub const fn is_dynamic_bvh(header: &RdnaBvhHeader) -> bool {
    header.is_bottom_level() && !header.is_compacted() && !header.is_rehydrated()
}

pub fn extract_blas_triangles_with_metadata(bytes: &[u8]) -> Result<ExtractedBlasWithMeta, DxrDecodeError> {
    extract_blas_metadata(bytes)
}

/// Decodes the 3 vertices of triangle `tri_index` (0..4) from a 64-byte RDNA2 triangle node.
pub fn decode_triangle_vertex_order(words: &[u32; 16], tri_index: u32) -> [[f32; 3]; 3] {
    let k = tri_index & 3;
    let id = words[15] >> (8 * k);
    let (i, j) = (id & 3, (id >> 2) & 3);
    let first = 3u32.wrapping_sub(i).wrapping_sub(j) & 3;

    let v = TRIANGLE_VERTICES[k as usize];
    let map = v[0] | (v[1] << 4) | (v[2] << 8);

    let mut out = [[0.0f32; 3]; 3];
    for (dst, n) in [first, i, j].into_iter().enumerate() {
        let vertex = (((map >> (4 * n)) & 0xf) as usize).min(4);
        out[dst] = [
            f32::from_bits(words[3 * vertex]),
            f32::from_bits(words[3 * vertex + 1]),
            f32::from_bits(words[3 * vertex + 2]),
        ];
    }
    out
}

/// Decodes all triangles enabled in `tri_mask` from a 64-byte RDNA2 triangle node.
pub fn decode_triangle_node(
    words: &[u32; 16],
    tri_mask: u8,
    node_offset: u32,
) -> Vec<RdnaTriangle> {
    let mut tris = Vec::new();
    for k in 0..4u8 {
        if (tri_mask & (1 << k)) != 0 {
            tris.push(RdnaTriangle {
                vertices: decode_triangle_vertex_order(words, u32::from(k)),
                node_offset,
                tri_index: k,
            });
        }
    }
    tris
}

/// Extracts all BLAS triangles from an RDNA2 BVH buffer.
pub fn extract_blas_triangles(bytes: &[u8]) -> Result<ExtractedBlas, DxrDecodeError> {
    let extracted = extract_blas_metadata(bytes)?;
    Ok(ExtractedBlas {
        header: extracted.header,
        triangles: extracted.triangles.into_iter().map(|tri| tri.triangle).collect(),
    })
}

fn extract_blas_metadata(bytes: &[u8]) -> Result<ExtractedBlasWithMeta, DxrDecodeError> {
    let header = RdnaBvhHeader::parse(bytes)?;
    if header.leaf_offset == 0 || header.element_count == 0 {
        return Ok(ExtractedBlasWithMeta {
            header,
            triangles: Vec::new(),
        });
    }

    let start = header.leaf_offset as usize;
    if start < RDNA_HEADER_BYTES || start > bytes.len() {
        return Err(DxrDecodeError::InvalidOffset {
            offset: start,
            len: bytes.len(),
        });
    }
    if start + RDNA_NODE_BYTES > bytes.len() {
        return Err(DxrDecodeError::BufferTooShort {
            expected: start + RDNA_NODE_BYTES,
            actual: bytes.len(),
        });
    }

    let available_nodes = (bytes.len() - start) / RDNA_NODE_BYTES;
    let max_nodes = available_nodes.min(header.element_count as usize);

    let mut triangles = Vec::with_capacity(max_nodes);
    for idx in 0..max_nodes {
        let node_off = start + idx * RDNA_NODE_BYTES;
        let slice = &bytes[node_off..node_off + RDNA_NODE_BYTES];
        let mut words = [0u32; 16];
        for (w, chunk) in words.iter_mut().zip(slice.chunks_exact(4)) {
            *w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }

        let mask: u8 = (0..4u8).fold(0u8, |acc, k| {
            let b = ((words[15] >> (8 * k)) & 0xFF) as u8;
            if k == 0 || b != 0 {
                acc | (1 << k)
            } else {
                acc
            }
        });

        for k in 0..4u8 {
            if mask & (1 << k) != 0 {
                triangles.push(RdnaTriangleWithMeta {
                    triangle: RdnaTriangle {
                        vertices: decode_triangle_vertex_order(&words, u32::from(k)),
                        node_offset: node_off as u32,
                        tri_index: k,
                    },
                    meta: decode_triangle_sideband(&words, k),
                });
            }
        }
    }

    Ok(ExtractedBlasWithMeta { header, triangles })
}

/// Parsed 128-byte RDNA2 TLAS instance node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RdnaInstanceNode {
    pub transform: [f32; 12],
    pub instance_id: u32,
    pub instance_mask: u8,
    pub flags: u8,
    pub root_ptr: u32,
    pub is_static: bool,
    pub blas_gpu_addr: u64,
}

/// Parses a single 128-byte RDNA2 TLAS instance node.
pub fn parse_instance_node(bytes: &[u8]) -> Result<RdnaInstanceNode, DxrDecodeError> {
    if bytes.len() < RDNA_INSTANCE_BYTES {
        return Err(DxrDecodeError::BufferTooShort {
            expected: RDNA_INSTANCE_BYTES,
            actual: bytes.len(),
        });
    }

    let mut transform = [0.0f32; 12];
    for (i, dst) in transform.iter_mut().enumerate() {
        *dst = read_f32_le(bytes, i);
    }

    let dw12 = read_u32_le(bytes, 12);
    let dw13 = read_u32_le(bytes, 13);
    let dw14 = read_u32_le(bytes, 14);
    let dw15 = read_u32_le(bytes, 15);
    let dw16 = read_u32_le(bytes, 16);

    let blas_gpu_addr = (((u64::from(dw16 & 0xFF)) << 32) | u64::from(dw15)) << 8;

    Ok(RdnaInstanceNode {
        transform,
        instance_id: dw12 & 0x00FF_FFFF,
        instance_mask: (dw12 >> 24) as u8,
        flags: (dw13 & 0xFF) as u8,
        root_ptr: dw14,
        is_static: (dw14 & (1 << 30)) != 0,
        blas_gpu_addr,
    })
}

/// Extracts all TLAS instance nodes from an RDNA2 BVH buffer.
pub fn extract_tlas_instances(bytes: &[u8]) -> Result<Vec<RdnaInstanceNode>, DxrDecodeError> {
    let header = RdnaBvhHeader::parse(bytes)?;
    if header.element_count == 0 {
        return Ok(Vec::new());
    }

    let start = header.leaf_offset as usize;
    if start < RDNA_HEADER_BYTES || start > bytes.len() {
        return Err(DxrDecodeError::InvalidOffset {
            offset: start,
            len: bytes.len(),
        });
    }

    let total_inst_bytes = (header.element_count as usize)
        .checked_mul(RDNA_INSTANCE_BYTES)
        .ok_or(DxrDecodeError::SizeOverflow)?;
    let need = start
        .checked_add(total_inst_bytes)
        .ok_or(DxrDecodeError::SizeOverflow)?;
    if need > bytes.len() {
        return Err(DxrDecodeError::BufferTooShort {
            expected: need,
            actual: bytes.len(),
        });
    }

    let count = header.element_count as usize;
    let mut instances = Vec::with_capacity(count);
    for idx in 0..count {
        let off = start + idx * RDNA_INSTANCE_BYTES;
        instances.push(parse_instance_node(&bytes[off..off + RDNA_INSTANCE_BYTES])?);
    }
    Ok(instances)
}

/// Converts an `RdnaInstanceNode` and host BLAS GPU virtual address into a `D3D12_RAYTRACING_INSTANCE_DESC`.
pub fn to_d3d12_instance_desc(
    inst: &RdnaInstanceNode,
    host_blas_va: u64,
) -> Result<D3D12_RAYTRACING_INSTANCE_DESC, DxrDecodeError> {
    if host_blas_va == 0 || (host_blas_va & 0xFF) != 0 {
        return Err(DxrDecodeError::InvalidAlignment {
            address: host_blas_va,
            required: 256,
        });
    }

    Ok(D3D12_RAYTRACING_INSTANCE_DESC {
        Transform: inst.transform,
        _bitfield1: (inst.instance_id & 0x00FF_FFFF) | (u32::from(inst.instance_mask) << 24),
        _bitfield2: u32::from(inst.flags) << 24,
        AccelerationStructure: host_blas_va,
    })
}
