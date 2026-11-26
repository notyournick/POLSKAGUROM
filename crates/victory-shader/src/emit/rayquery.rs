//! SM 6.6 DXIL Compute Shader emitter for DXR 1.1 `RayQuery` (`TraceRayInline`).

use crate::native::HwStage;

use super::bitcode::{Attr, Bin, Cast, Term};
use super::shader::{Shader, flags};
use super::{HostShader, SLOT_TLAS};

pub const RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
pub const RAY_FLAG_CULL_NON_OPAQUE: u32 = 0x80;
pub const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

pub const DEFAULT_MAX_PROCEED_STEPS: u32 = 1024;
pub const MIN_PROCEED_STEPS: u32 = 1;
pub const MAX_PROCEED_STEPS: u32 = 65_536;

/// Input layout per ray in `rays_srv_slot` (`ByteAddressBuffer`, 32 bytes / ray):
/// `[ox: f32, oy: f32, oz: f32, t_min: f32, dx: f32, dy: f32, dz: f32, t_max: f32]`
pub const RAY_INPUT_STRIDE_BYTES: u32 = 32;

/// Output layout per ray in `out_uav_slot` (`RWByteAddressBuffer`, 36 bytes / ray):
/// `[status: u32, t_hit_bits: u32 (f32 bits), primitive_index: u32, geometry_index: u32,
///   instance_id: u32, instance_index: u32, bary_u_bits: u32 (f32 bits),
///   bary_v_bits: u32 (f32 bits), front_face: u32 (0 or 1)]`
pub const RAY_OUTPUT_STRIDE_BYTES: u32 = 36;

const ICMP_EQ: u8 = 32;
const ICMP_UGE: u8 = 35;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RayQueryConfig {
    pub tlas_slot: u8,
    pub rays_srv_slot: u8,
    pub out_uav_slot: u8,
    pub max_proceed_steps: u32,
    pub const_ray_flags: u32,
    pub instance_mask: u32,
    pub commit_non_opaque: bool,
}

impl Default for RayQueryConfig {
    fn default() -> Self {
        Self {
            tlas_slot: SLOT_TLAS,
            rays_srv_slot: 0,
            out_uav_slot: 0,
            max_proceed_steps: DEFAULT_MAX_PROCEED_STEPS,
            const_ray_flags: 0,
            instance_mask: 0xFF,
            commit_non_opaque: true,
        }
    }
}

/// Emits a complete SM 6.6 DXIL compute shader (`[numthreads(threads_x, 1, 1)]`)
/// that reads one 32-byte ray per `SV_DispatchThreadID.x` from `rays_srv_slot`
/// (`ByteAddressBuffer` at `t<rays_srv_slot>, space1`), executes hardware DXR 1.1
/// `RayQuery::TraceRayInline` against `t<tlas_slot>, space1` (`RTAccelerationStructure`)
/// with a hard TDR-safe loop guard (`max_proceed_steps` clamped to `1..=65536`, calling
/// `Abort()` on overflow), and writes 36 bytes of committed hit data to `out_uav_slot`
/// (`RWByteAddressBuffer` at `u<out_uav_slot>, space1`).
pub fn emit_rayquery_compute_shader(cfg: RayQueryConfig, threads_x: u32) -> HostShader {
    emit_rayquery_shader(cfg, threads_x, None)
}

/// Emits a bounded RayQuery whose non-opaque candidates are accepted only when
/// their geometry index modulo 32 is present in `alpha_geom_mask`.
/// `accept_first_hit` ends traversal as soon as an accepted hit is found.
pub fn emit_rayquery_alpha_test_shader(
    mut cfg: RayQueryConfig,
    alpha_geom_mask: u32,
    accept_first_hit: bool,
    threads_x: u32,
) -> HostShader {
    if accept_first_hit {
        cfg.const_ray_flags |= RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }
    emit_rayquery_shader(cfg, threads_x, Some(alpha_geom_mask))
}

fn emit_rayquery_shader(
    cfg: RayQueryConfig,
    threads_x: u32,
    alpha_geom_mask: Option<u32>,
) -> HostShader {
    assert_ne!(
        cfg.rays_srv_slot, cfg.tlas_slot,
        "rays_srv_slot and tlas_slot must be distinct"
    );

    let threads_x = threads_x.clamp(1, 64);
    let max_steps = cfg
        .max_proceed_steps
        .clamp(MIN_PROCEED_STEPS, MAX_PROCEED_STEPS);

    let mut s = Shader::new(false);
    s.threads = Some([threads_x, 1, 1]);
    s.flags |= flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1;

    let entry = s.entry;
    let loop_head = s.m.new_block();
    let loop_body = s.m.new_block();
    let commit_bb = if cfg.commit_non_opaque {
        Some(s.m.new_block())
    } else {
        None
    };
    let check_limit_bb = s.m.new_block();
    let abort_bb = s.m.new_block();
    let loop_done = s.m.new_block();

    // Entry: bind handles, read SV_DispatchThreadID.x, load 8 floats (32 bytes) from rays_srv_slot.
    let rays_srv = s.root_srv_handle(cfg.rays_srv_slot);
    let tlas = s.root_tlas_handle(entry, cfg.tlas_slot);
    let out_uav = s.root_uav_handle(cfg.out_uav_slot);

    let zero_i32 = s.m.i32(0);
    let tid_x = s.op(
        entry,
        "threadId.i32",
        Attr::ReadNone,
        s.t.i32,
        93,
        &[zero_i32],
    );
    let stride_in = s.m.i32(RAY_INPUT_STRIDE_BYTES);
    let in_base = s.m.bin(entry, Bin::Mul, tid_x, stride_in);
    let sixteen = s.m.i32(16);
    let in_base_hi = s.m.bin(entry, Bin::Add, in_base, sixteen);

    let undef_i32 = s.m.undef(s.t.i32);
    let mask_xyzw = s.m.i8(15);
    let align_4 = s.m.i32(4);

    let load0 = s.op(
        entry,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[rays_srv, in_base, undef_i32, mask_xyzw, align_4],
    );
    let load1 = s.op(
        entry,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[rays_srv, in_base_hi, undef_i32, mask_xyzw, align_4],
    );

    let ox = s.m.extract(entry, load0, 0);
    let oy = s.m.extract(entry, load0, 1);
    let oz = s.m.extract(entry, load0, 2);
    let t_min = s.m.extract(entry, load0, 3);
    let dx = s.m.extract(entry, load1, 0);
    let dy = s.m.extract(entry, load1, 1);
    let dz = s.m.extract(entry, load1, 2);
    let t_max = s.m.extract(entry, load1, 3);

    let rq = s.rq_allocate(entry, cfg.const_ray_flags);
    let ray_flags_val = s.m.i32(cfg.const_ray_flags);
    let inst_mask_val = s.m.i32(cfg.instance_mask & 0xFF);
    s.rq_trace_ray_inline(
        entry,
        rq,
        tlas,
        ray_flags_val,
        inst_mask_val,
        [ox, oy, oz],
        t_min,
        [dx, dy, dz],
        t_max,
    );
    s.m.terminate(entry, Term::Br(loop_head));

    // Loop head: step = phi [(0, entry), (next_step, check_limit_bb)]
    let step = s.m.phi(loop_head, s.t.i32);
    let proceed = s.rq_proceed(loop_head, rq);
    s.m.terminate(loop_head, Term::CondBr(proceed, loop_body, loop_done));

    // Loop body: optionally commit non-opaque triangle hits
    let candidate = if cfg.commit_non_opaque || alpha_geom_mask.is_some() {
        Some(s.rq_candidate_type(loop_body, rq))
    } else {
        None
    };
    if let Some(c_bb) = commit_bb {
        let cand = candidate.expect("candidate type queried for non-opaque commits");
        let is_tri = s.m.cmp(loop_body, ICMP_EQ, cand, zero_i32);
        let cand_bb = if alpha_geom_mask.is_some() {
            s.m.new_block()
        } else {
            c_bb
        };
        s.m.terminate(loop_body, Term::CondBr(is_tri, cand_bb, check_limit_bb));

        if let Some(mask) = alpha_geom_mask {
            let geom = s.rq_candidate_geometry_index(cand_bb, rq);
            let thirty_one = s.m.i32(31);
            let geom_mod = s.m.bin(cand_bb, Bin::And, geom, thirty_one);
            let one = s.m.i32(1);
            let bit = s.m.bin(cand_bb, Bin::Shl, one, geom_mod);
            let mask = s.m.i32(mask);
            let masked = s.m.bin(cand_bb, Bin::And, mask, bit);
            let skip = s.m.cmp(cand_bb, ICMP_EQ, masked, zero_i32);
            s.m.terminate(cand_bb, Term::CondBr(skip, check_limit_bb, c_bb));
        }
        s.rq_commit_non_opaque_triangle_hit(c_bb, rq);
        s.m.terminate(c_bb, Term::Br(check_limit_bb));
    } else {
        s.m.terminate(loop_body, Term::Br(check_limit_bb));
    }

    // Check limit: next_step = step + 1; if next_step >= max_steps -> abort_bb else loop_head
    let one_i32 = s.m.i32(1);
    let next_step = s.m.bin(check_limit_bb, Bin::Add, step, one_i32);
    let max_steps_val = s.m.i32(max_steps);
    let hit_limit = s.m.cmp(check_limit_bb, ICMP_UGE, next_step, max_steps_val);
    s.m.terminate(
        check_limit_bb,
        Term::CondBr(hit_limit, abort_bb, loop_head),
    );

    s.m.set_phi(step, vec![(zero_i32, entry), (next_step, check_limit_bb)]);

    // Abort block
    s.rq_abort(abort_bb, rq);
    s.m.terminate(abort_bb, Term::Br(loop_done));

    // Loop done: read 9 committed hit fields and store 36 bytes to out_uav_slot
    let status = s.rq_committed_status(loop_done, rq);
    let t_hit_f32 = s.rq_committed_ray_t(loop_done, rq);
    let prim_idx = s.rq_committed_primitive_index(loop_done, rq);
    let geom_idx = s.rq_committed_geometry_index(loop_done, rq);
    let inst_id = s.rq_committed_instance_id(loop_done, rq);
    let inst_idx = s.rq_committed_instance_index(loop_done, rq);
    let bary_u_f32 = s.rq_committed_triangle_barycentrics(loop_done, rq, 0);
    let bary_v_f32 = s.rq_committed_triangle_barycentrics(loop_done, rq, 1);
    let front_i1 = s.rq_committed_triangle_front_face(loop_done, rq);

    let t_hit = s.m.cast(loop_done, Cast::Bitcast, t_hit_f32, s.t.i32);
    let bary_u = s.m.cast(loop_done, Cast::Bitcast, bary_u_f32, s.t.i32);
    let bary_v = s.m.cast(loop_done, Cast::Bitcast, bary_v_f32, s.t.i32);
    let front_face = s.m.cast(loop_done, Cast::ZExt, front_i1, s.t.i32);

    let stride_out = s.m.i32(RAY_OUTPUT_STRIDE_BYTES);
    let out_base = s.m.bin(loop_done, Bin::Mul, tid_x, stride_out);
    let mask_x = s.m.i8(1);

    let fields = [
        status, t_hit, prim_idx, geom_idx, inst_id, inst_idx, bary_u, bary_v, front_face,
    ];
    for (i, val) in fields.into_iter().enumerate() {
        let off = if i == 0 {
            out_base
        } else {
            let byte_off = s.m.i32((i as u32) * 4);
            s.m.bin(loop_done, Bin::Add, out_base, byte_off)
        };
        s.op(
            loop_done,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[
                out_uav,
                off,
                undef_i32,
                val,
                undef_i32,
                undef_i32,
                undef_i32,
                mask_x,
                align_4,
            ],
        );
    }

    s.m.terminate(loop_done, Term::Ret);

    let dxil = s.finish();
    HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![cfg.rays_srv_slot, cfg.tlas_slot],
        root_uavs: vec![cfg.out_uav_slot],
        root_indexed_views: Vec::new(),
    }
}
