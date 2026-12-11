#[inline(always)]
pub fn bits(word: u32, hi: u32, lo: u32) -> u32 {
    let width = hi - lo + 1;
    let mask = if width == 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    (word >> lo) & mask
}

#[inline(always)]
pub fn bit(word: u32, pos: u32) -> u32 {
    (word >> pos) & 1
}

#[inline(always)]
pub fn sign_extend(val: u64, width: u32) -> u64 {
    let shift = 64 - width;
    ((val << shift) as i64 >> shift) as u64
}

#[inline(always)]
pub fn sign_extend_i64(val: u64, width: u32) -> i64 {
    let shift = 64 - width;
    (val << shift) as i64 >> shift
}

/// ARMv8 `AddWithCarry(x, y, carry_in)` returning `(result, N, Z, C, V)`.
#[inline(always)]
pub fn add_with_carry(x: u64, y: u64, carry_in: bool, is64: bool) -> (u64, bool, bool, bool, bool) {
    if is64 {
        let cin = carry_in as u128;
        let usum = (x as u128) + (y as u128) + cin;
        let res = usum as u64;
        let ssum = (x as i64 as i128) + (y as i64 as i128) + (carry_in as i128);
        let n = (res as i64) < 0;
        let z = res == 0;
        let c = (usum >> 64) != 0;
        let v = ssum != (res as i64 as i128);
        (res, n, z, c, v)
    } else {
        let x32 = x as u32;
        let y32 = y as u32;
        let cin = carry_in as u64;
        let usum = (x32 as u64) + (y32 as u64) + cin;
        let res32 = usum as u32;
        let ssum = (x32 as i32 as i64) + (y32 as i32 as i64) + (carry_in as i64);
        let n = (res32 as i32) < 0;
        let z = res32 == 0;
        let c = (usum >> 32) != 0;
        let v = ssum != (res32 as i32 as i64);
        (res32 as u64, n, z, c, v)
    }
}

#[inline]
fn ror_esize(val: u64, rot: u32, esize: u32) -> u64 {
    let rot = rot % esize;
    if rot == 0 {
        return val;
    }
    if esize == 64 {
        val.rotate_right(rot)
    } else {
        let mask = (1u64 << esize) - 1;
        let v = val & mask;
        ((v >> rot) | (v << (esize - rot))) & mask
    }
}

#[inline]
fn replicate(elem: u64, esize: u32, datasize: u32) -> u64 {
    let mut out = elem;
    let mut cur = esize;
    while cur < datasize {
        out |= out << cur;
        cur <<= 1;
    }
    if datasize == 32 {
        out & 0xffff_ffff
    } else {
        out
    }
}

/// ARMv8 `DecodeBitMasks(immN, imms, immr, immediate)` returning `(wmask, tmask)`.
pub fn decode_bit_masks(
    imm_n: u32,
    imms: u32,
    immr: u32,
    datasize: u32,
    immediate: bool,
) -> Option<(u64, u64)> {
    if datasize == 32 && imm_n != 0 {
        return None;
    }
    let combined = ((imm_n & 1) << 6) | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let esize = 1u32 << len;
    if esize > datasize {
        return None;
    }
    let levels = esize - 1;
    if immediate && (imms & levels) == levels {
        return None;
    }
    let s = imms & levels;
    let r = immr & levels;
    let diff = s.wrapping_sub(r) & levels;

    let welem = u64::MAX >> (63 - s);
    let telem = u64::MAX >> (63 - diff);

    let wmask = replicate(ror_esize(welem, r, esize), esize, datasize);
    let tmask = replicate(telem, esize, datasize);
    Some((wmask, tmask))
}

#[inline(always)]
pub fn shift_reg(val: u64, shift_type: u32, amount: u32, is64: bool) -> u64 {
    if is64 {
        let amt = amount & 63;
        match shift_type {
            0 => val.wrapping_shl(amt),                      // LSL
            1 => val.wrapping_shr(amt),                      // LSR
            2 => ((val as i64).wrapping_shr(amt)) as u64,    // ASR
            3 => val.rotate_right(amt),                      // ROR
            _ => unreachable!(),
        }
    } else {
        let v = val as u32;
        let amt = amount & 31;
        let res = match shift_type {
            0 => v.wrapping_shl(amt),
            1 => v.wrapping_shr(amt),
            2 => ((v as i32).wrapping_shr(amt)) as u32,
            3 => v.rotate_right(amt),
            _ => unreachable!(),
        };
        res as u64
    }
}

#[inline(always)]
pub fn extend_reg(val: u64, option: u32, shift: u32, is64: bool) -> u64 {
    let extended: u64 = match option & 7 {
        0 => (val as u8) as u64,              // UXTB
        1 => (val as u16) as u64,             // UXTH
        2 => (val as u32) as u64,             // UXTW
        3 => val,                             // UXTX
        4 => (val as i8 as i64) as u64,       // SXTB
        5 => (val as i16 as i64) as u64,      // SXTH
        6 => (val as i32 as i64) as u64,      // SXTW
        7 => val,                             // SXTX
        _ => unreachable!(),
    };
    let shifted = extended.wrapping_shl(shift);
    if is64 {
        shifted
    } else {
        (shifted as u32) as u64
    }
}

#[inline]
pub fn vfp_expand_imm32(imm8: u32) -> f32 {
    let sign = (imm8 >> 7) & 1;
    let b = (imm8 >> 6) & 1;
    let not_b = b ^ 1;
    let rep = if b != 0 { 0x1fu32 } else { 0 };
    let exp = (not_b << 7) | (rep << 2) | ((imm8 >> 4) & 3);
    let frac = (imm8 & 0xf) << 19;
    f32::from_bits((sign << 31) | (exp << 23) | frac)
}

#[inline]
pub fn vfp_expand_imm64(imm8: u32) -> f64 {
    let sign = ((imm8 >> 7) & 1) as u64;
    let b = ((imm8 >> 6) & 1) as u64;
    let not_b = b ^ 1;
    let rep = if b != 0 { 0xffu64 } else { 0 };
    let exp = (not_b << 10) | (rep << 2) | (((imm8 >> 4) & 3) as u64);
    let frac = ((imm8 & 0xf) as u64) << 48;
    f64::from_bits((sign << 63) | (exp << 52) | frac)
}

pub fn advsimd_expand_imm(op: u32, cmode: u32, imm8: u8) -> u64 {
    let b = imm8 as u64;
    match cmode >> 1 {
        0 => {
            // 32-bit 0x000000xx
            b | (b << 32)
        }
        1 => {
            // 32-bit 0x0000xx00
            let w = b << 8;
            w | (w << 32)
        }
        2 => {
            // 32-bit 0x00xx0000
            let w = b << 16;
            w | (w << 32)
        }
        3 => {
            // 32-bit 0xxx000000
            let w = b << 24;
            w | (w << 32)
        }
        4 => {
            // 16-bit 0x00xx
            b | (b << 16) | (b << 32) | (b << 48)
        }
        5 => {
            // 16-bit 0xxx00
            let h = b << 8;
            h | (h << 16) | (h << 32) | (h << 48)
        }
        6 => {
            if (cmode & 1) == 0 {
                // 32-bit 0x0000xxff
                let w = (b << 8) | 0xff;
                w | (w << 32)
            } else {
                // 32-bit 0x00xxffff
                let w = (b << 16) | 0xffff;
                w | (w << 32)
            }
        }
        7 => {
            if (cmode & 1) == 0 {
                if op == 0 {
                    // 8-bit 0xxx replicated 8 times
                    b * 0x0101_0101_0101_0101u64
                } else {
                    // 64-bit byte mask from bits of imm8
                    let mut out = 0u64;
                    for i in 0..8 {
                        if (imm8 >> i) & 1 != 0 {
                            out |= 0xffu64 << (i * 8);
                        }
                    }
                    out
                }
            } else if op == 0 {
                let f = vfp_expand_imm32(imm8 as u32).to_bits() as u64;
                f | (f << 32)
            } else {
                vfp_expand_imm64(imm8 as u32).to_bits()
            }
        }
        _ => unreachable!(),
    }
}

/// Convert IEEE 754 binary16 to binary32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16 -> normalized f32
            let mut f = frac;
            let mut e: i32 = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | ((e as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            // Quiet NaN
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Convert IEEE 754 binary32 to binary16 (round to nearest even).
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        } else {
            return sign | 0x7e00 | ((frac >> 13) as u16);
        }
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow to Inf
    }
    if unbiased < -24 {
        return sign; // underflow to 0
    }
    if unbiased < -14 {
        // Subnormal f16
        let mant = 0x0080_0000 | frac;
        let shift = (-14 - unbiased + 13) as u32;
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let mut hfrac = mant >> shift;
        let rem = mant & rem_mask;
        if rem > half || (rem == half && (hfrac & 1) != 0) {
            hfrac += 1;
        }
        return sign | (hfrac as u16);
    }
    let hexp = (unbiased + 15) as u32;
    let mut hfrac = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (hfrac & 1) != 0) {
        hfrac += 1;
        if hfrac == 0x400 {
            let new_exp = hexp + 1;
            if new_exp >= 0x1f {
                return sign | 0x7c00;
            }
            return sign | ((new_exp as u16) << 10);
        }
    }
    sign | ((hexp as u16) << 10) | (hfrac as u16)
}

pub fn f16_to_f64(h: u16) -> f64 {
    f16_to_f32(h) as f64
}

pub fn f64_to_f16(v: f64) -> u16 {
    // Convert via f32 carefully avoiding double rounding for exact f16 boundaries
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0x7ff {
        if frac == 0 {
            return sign | 0x7c00;
        } else {
            return sign | 0x7e00 | ((frac >> 42) as u16);
        }
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let mant = 0x0010_0000_0000_0000u64 | frac;
        let shift = (-14 - unbiased + 42) as u32;
        let half = 1u64 << (shift - 1);
        let rem_mask = (1u64 << shift) - 1;
        let mut hfrac = mant >> shift;
        let rem = mant & rem_mask;
        if rem > half || (rem == half && (hfrac & 1) != 0) {
            hfrac += 1;
        }
        return sign | (hfrac as u16);
    }
    let hexp = (unbiased + 15) as u32;
    let mut hfrac = frac >> 42;
    let rem = frac & ((1u64 << 42) - 1);
    let half = 1u64 << 41;
    if rem > half || (rem == half && (hfrac & 1) != 0) {
        hfrac += 1;
        if hfrac == 0x400 {
            let new_exp = hexp + 1;
            if new_exp >= 0x1f {
                return sign | 0x7c00;
            }
            return sign | ((new_exp as u16) << 10);
        }
    }
    sign | ((hexp as u16) << 10) | (hfrac as u16)
}

pub fn crc32_step(mut acc: u32, val: u64, bytes: usize, castagnoli: bool) -> u32 {
    let poly: u32 = if castagnoli { 0x82f6_3b78 } else { 0xedb8_8320 };
    for i in 0..bytes {
        let byte = ((val >> (i * 8)) & 0xff) as u32;
        acc ^= byte;
        for _ in 0..8 {
            if (acc & 1) != 0 {
                acc = (acc >> 1) ^ poly;
            } else {
                acc >>= 1;
            }
        }
    }
    acc
}
