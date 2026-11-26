#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfLane {
    Low,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalfDstPlan {
    pub lane: HalfLane,
    pub preserve_other: bool,
}

pub fn resolve_src_half(
    opsel: u8,
    src_index: usize,
    sdwa_src_sel: Option<u8>,
) -> Result<HalfLane, &'static str> {
    if src_index >= 4 {
        return Err("16-bit source index out of range");
    }
    let mut high = (opsel >> src_index) & 1 != 0;
    if let Some(sel) = sdwa_src_sel {
        match sel {
            4 => high = false,
            5 => high = true,
            6 => {}
            _ => return Err("a byte select on a 16-bit operation"),
        }
    }
    Ok(if high { HalfLane::High } else { HalfLane::Low })
}

pub fn resolve_dst_half(
    opsel: u8,
    sdwa_dst: Option<(u8, u8)>,
) -> Result<HalfDstPlan, &'static str> {
    let mut lane = if (opsel >> 3) & 1 != 0 {
        HalfLane::High
    } else {
        HalfLane::Low
    };
    let mut preserve_other = true;
    if let Some((dst_sel, dst_unused)) = sdwa_dst {
        match (dst_sel, dst_unused) {
            (4, 2) => {
                lane = HalfLane::Low;
                preserve_other = true;
            }
            (5, 2) => {
                lane = HalfLane::High;
                preserve_other = true;
            }
            (4 | 6, _) => {
                lane = HalfLane::Low;
                preserve_other = false;
            }
            (5, _) => {
                lane = HalfLane::High;
                preserve_other = false;
            }
            _ => return Err("an SDWA destination of a 16-bit operation"),
        }
    }
    Ok(HalfDstPlan {
        lane,
        preserve_other,
    })
}

pub fn pack_half_masks(plan: HalfDstPlan) -> (u32, u32) {
    match (plan.lane, plan.preserve_other) {
        (HalfLane::Low, true) => (0xFFFF_0000, 0),
        (HalfLane::Low, false) => (0x0000_0000, 0),
        (HalfLane::High, true) => (0x0000_FFFF, 16),
        (HalfLane::High, false) => (0x0000_0000, 16),
    }
}

pub fn merge_half_word(old_word: u32, half_bits: u16, plan: HalfDstPlan) -> u32 {
    let (keep_mask, shift) = pack_half_masks(plan);
    (old_word & keep_mask) | ((half_bits as u32) << shift)
}

pub fn f16_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let shift = mant.leading_zeros() - 21;
        let exp_f32 = 113 - shift;
        let mant_f32 = ((mant << shift) & 0x03FF) << 13;
        return f32::from_bits(sign | (exp_f32 << 23) | mant_f32);
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let exp_f32 = (exp as u32 + 112) << 23;
    let mant_f32 = mant << 13;
    f32::from_bits(sign | exp_f32 | mant_f32)
}

pub fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_mant = (mant >> 13) as u16;
        let rem = mant & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0);
        return (sign | (h_exp + h_mant)) + u16::from(round_up);
    }

    if unbiased >= -25 {
        let full_mant = 0x0080_0000 | mant;
        let shift = (-14 - unbiased) + 13;
        let h_mant = (full_mant >> shift) as u16;
        let halfway = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let round_up = rem > halfway || (rem == halfway && (h_mant & 1) != 0);
        return sign | (h_mant + u16::from(round_up));
    }

    sign
}
