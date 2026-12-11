use crate::cpu::{Cpu, ExecOutcome};
use crate::decode::{advsimd_expand_imm, bit, bits, sign_extend};
use crate::exec_fp::{
    f32_to_int, f64_to_int, fmax32, fmax64, fmaxnm32, fmaxnm64, fmin32, fmin64, fminnm32,
    fminnm64, round_f32, round_f64,
};

#[inline(always)]
fn get_elem(v: u128, esize: usize, idx: usize) -> u64 {
    let shift = idx * esize * 8;
    let mask = if esize == 8 {
        u64::MAX
    } else {
        (1u64 << (esize * 8)) - 1
    };
    ((v >> shift) as u64) & mask
}

#[inline(always)]
fn set_elem(v: u128, esize: usize, idx: usize, val: u64) -> u128 {
    let shift = idx * esize * 8;
    let mask: u128 = if esize == 8 {
        u64::MAX as u128
    } else {
        (1u128 << (esize * 8)) - 1
    };
    (v & !(mask << shift)) | (((val as u128) & mask) << shift)
}

#[inline(always)]
fn sext_elem(val: u64, esize: usize) -> i64 {
    sign_extend(val, (esize * 8) as u32) as i64
}

#[inline(always)]
fn elem_mask(esize: usize) -> u64 {
    if esize == 8 {
        u64::MAX
    } else {
        (1u64 << (esize * 8)) - 1
    }
}

#[inline(always)]
fn sat_signed(v: i128, esize: usize) -> u64 {
    let bits = (esize * 8) as u32;
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    let clamped = v.clamp(min, max) as i64 as u64;
    clamped & elem_mask(esize)
}

#[inline(always)]
fn sat_unsigned(v: i128, esize: usize) -> u64 {
    let max = elem_mask(esize) as i128;
    v.clamp(0, max) as u64
}

pub(crate) fn exec_simd(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bit(word, 31) != 0 {
        return ExecOutcome::Undefined;
    }
    if bit(word, 28) == 1 {
        if bit(word, 30) == 1 {
            return exec_simd_scalar(cpu, word);
        }
        return ExecOutcome::Undefined;
    }

    // Vector Advanced SIMD: bit 31 = 0, bit 28 = 0
    if bit(word, 24) == 0 {
        let u = bit(word, 29);
        let b21 = bit(word, 21);
        let b10 = bit(word, 10);

        if b21 == 0 {
            if bits(word, 23, 21) == 0 && bit(word, 15) == 0 && b10 == 1 {
                return exec_simd_copy(cpu, word);
            }
            if u == 0 && bits(word, 23, 22) == 0 && bit(word, 15) == 0 && bits(word, 11, 10) == 0 {
                return exec_simd_tbl(cpu, word);
            }
            if u == 0 && bit(word, 15) == 0 && bits(word, 11, 10) == 0b10 {
                return exec_simd_perm(cpu, word);
            }
            if u == 1 && bits(word, 23, 22) == 0 && bit(word, 15) == 0 && b10 == 0 {
                return exec_simd_ext(cpu, word);
            }
            return ExecOutcome::Undefined;
        } else {
            // b21 == 1
            if b10 == 1 {
                return exec_simd_three_same(cpu, word);
            }
            if bits(word, 11, 10) == 0b00 {
                return exec_simd_three_diff(cpu, word);
            }
            if bits(word, 11, 10) == 0b10 {
                let hi5 = bits(word, 21, 17);
                if hi5 == 0b10000 {
                    return exec_simd_two_reg_misc(cpu, word);
                }
                if hi5 == 0b11000 {
                    return exec_simd_across_lanes(cpu, word);
                }
            }
            return ExecOutcome::Undefined;
        }
    } else {
        // bit 24 == 1
        if bit(word, 10) == 1 {
            if bit(word, 23) != 0 {
                return ExecOutcome::Undefined;
            }
            let immh = bits(word, 22, 19);
            if immh == 0 {
                return exec_simd_mod_imm(cpu, word);
            } else {
                return exec_simd_shift_imm(cpu, word, false);
            }
        } else {
            return exec_simd_vec_elem(cpu, word);
        }
    }
}

fn exec_simd_mod_imm(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let op = bit(word, 29);
    let abc = bits(word, 18, 16) as u8;
    let cmode = bits(word, 15, 12);
    let defgh = bits(word, 9, 5) as u8;
    let rd = bits(word, 4, 0) as usize;

    if op == 1 && cmode == 15 && q == 0 {
        return ExecOutcome::Undefined;
    }

    let imm8 = (abc << 5) | defgh;
    let imm64 = advsimd_expand_imm(op, cmode, imm8);
    let imm128 = if q == 1 {
        (imm64 as u128) | ((imm64 as u128) << 64)
    } else {
        imm64 as u128
    };
    let mask_q = if q == 1 { u128::MAX } else { u64::MAX as u128 };

    let res = if op == 0 {
        if cmode < 12 && (cmode & 1) == 1 {
            // ORR (immediate)
            (cpu.st.v[rd] | imm128) & mask_q
        } else {
            // MOVI / FMOV
            imm128
        }
    } else {
        // op == 1
        if cmode < 12 && (cmode & 1) == 1 {
            // BIC (immediate)
            (cpu.st.v[rd] & !imm128) & mask_q
        } else if cmode <= 13 {
            // MVNI
            (!imm128) & mask_q
        } else {
            // cmode == 14 (MOVI 64-bit) or cmode == 15 (FMOV 2D)
            imm128
        }
    };
    cpu.st.v[rd] = res;
    ExecOutcome::Next
}

fn exec_simd_copy(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let op = bit(word, 29);
    let imm5 = bits(word, 20, 16);
    let imm4 = bits(word, 14, 11);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    if imm5 == 0 {
        return ExecOutcome::Undefined;
    }
    let tz = imm5.trailing_zeros();
    if tz > 3 {
        return ExecOutcome::Undefined;
    }
    let esize = 1usize << tz;
    let idx = (imm5 >> (tz + 1)) as usize;

    if op == 1 {
        // INS (element)
        if q != 1 {
            return ExecOutcome::Undefined;
        }
        let src_idx = (imm4 >> tz) as usize;
        let val = get_elem(cpu.st.v[rn], esize, src_idx);
        cpu.st.v[rd] = set_elem(cpu.st.v[rd], esize, idx, val);
        return ExecOutcome::Next;
    }

    match imm4 {
        // DUP (element)
        0b0000 => {
            if esize == 8 && q == 0 {
                return ExecOutcome::Undefined;
            }
            let datasize = if q == 1 { 16 } else { 8 };
            let elems = datasize / esize;
            let val = get_elem(cpu.st.v[rn], esize, idx);
            let mut out = 0u128;
            for i in 0..elems {
                out = set_elem(out, esize, i, val);
            }
            cpu.st.v[rd] = out;
            ExecOutcome::Next
        }
        // DUP (general)
        0b0001 => {
            if esize == 8 && q == 0 {
                return ExecOutcome::Undefined;
            }
            let datasize = if q == 1 { 16 } else { 8 };
            let elems = datasize / esize;
            let val = cpu.st.read_x(rn) & elem_mask(esize);
            let mut out = 0u128;
            for i in 0..elems {
                out = set_elem(out, esize, i, val);
            }
            cpu.st.v[rd] = out;
            ExecOutcome::Next
        }
        // INS (general)
        0b0011 => {
            if q != 1 {
                return ExecOutcome::Undefined;
            }
            let val = cpu.st.read_x(rn) & elem_mask(esize);
            cpu.st.v[rd] = set_elem(cpu.st.v[rd], esize, idx, val);
            ExecOutcome::Next
        }
        // SMOV
        0b0101 => {
            let val = get_elem(cpu.st.v[rn], esize, idx);
            let sext = sext_elem(val, esize) as u64;
            cpu.st.write_reg(rd, sext, q == 1);
            ExecOutcome::Next
        }
        // UMOV
        0b0111 => {
            let val = get_elem(cpu.st.v[rn], esize, idx);
            cpu.st.write_reg(rd, val, q == 1);
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_simd_tbl(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let rm = bits(word, 20, 16) as usize;
    let len = bits(word, 14, 13) as usize + 1;
    let is_tbx = bit(word, 12) != 0;
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    let datasize = if q == 1 { 16usize } else { 8usize };
    let mut table = [0u8; 64];
    for r in 0..len {
        let bytes = cpu.st.v[(rn + r) & 31].to_le_bytes();
        table[r * 16..(r + 1) * 16].copy_from_slice(&bytes);
    }
    let idx_bytes = cpu.st.v[rm].to_le_bytes();
    let dst_orig = cpu.st.v[rd].to_le_bytes();
    let mut out = [0u8; 16];
    let limit = len * 16;
    for i in 0..datasize {
        let idx = idx_bytes[i] as usize;
        if idx < limit {
            out[i] = table[idx];
        } else if is_tbx {
            out[i] = dst_orig[i];
        } else {
            out[i] = 0;
        }
    }
    cpu.st.v[rd] = u128::from_le_bytes(out);
    ExecOutcome::Next
}

fn exec_simd_perm(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let size = bits(word, 23, 22);
    let rm = bits(word, 20, 16) as usize;
    let opcode = bits(word, 14, 12);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    if size == 3 && q == 0 {
        return ExecOutcome::Undefined;
    }
    let datasize = if q == 1 { 16usize } else { 8usize };
    let esize = 1usize << size;
    let elems = datasize / esize;
    let vn = cpu.st.v[rn];
    let vm = cpu.st.v[rm];
    let mut out = 0u128;

    match opcode {
        // UZP1
        0b001 => {
            let half = elems / 2;
            for i in 0..half {
                out = set_elem(out, esize, i, get_elem(vn, esize, 2 * i));
                out = set_elem(out, esize, half + i, get_elem(vm, esize, 2 * i));
            }
        }
        // TRN1
        0b010 => {
            let pairs = elems / 2;
            for i in 0..pairs {
                out = set_elem(out, esize, 2 * i, get_elem(vn, esize, 2 * i));
                out = set_elem(out, esize, 2 * i + 1, get_elem(vm, esize, 2 * i));
            }
        }
        // ZIP1
        0b011 => {
            let pairs = elems / 2;
            for i in 0..pairs {
                out = set_elem(out, esize, 2 * i, get_elem(vn, esize, i));
                out = set_elem(out, esize, 2 * i + 1, get_elem(vm, esize, i));
            }
        }
        // UZP2
        0b101 => {
            let half = elems / 2;
            for i in 0..half {
                out = set_elem(out, esize, i, get_elem(vn, esize, 2 * i + 1));
                out = set_elem(out, esize, half + i, get_elem(vm, esize, 2 * i + 1));
            }
        }
        // TRN2
        0b110 => {
            let pairs = elems / 2;
            for i in 0..pairs {
                out = set_elem(out, esize, 2 * i, get_elem(vn, esize, 2 * i + 1));
                out = set_elem(out, esize, 2 * i + 1, get_elem(vm, esize, 2 * i + 1));
            }
        }
        // ZIP2
        0b111 => {
            let pairs = elems / 2;
            for i in 0..pairs {
                out = set_elem(out, esize, 2 * i, get_elem(vn, esize, pairs + i));
                out = set_elem(out, esize, 2 * i + 1, get_elem(vm, esize, pairs + i));
            }
        }
        _ => return ExecOutcome::Undefined,
    }
    cpu.st.v[rd] = out;
    ExecOutcome::Next
}

fn exec_simd_ext(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let rm = bits(word, 20, 16) as usize;
    let imm4 = bits(word, 14, 11) as usize;
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    if q == 0 && imm4 >= 8 {
        return ExecOutcome::Undefined;
    }
    let datasize = if q == 1 { 16usize } else { 8usize };
    let nb = cpu.st.v[rn].to_le_bytes();
    let mb = cpu.st.v[rm].to_le_bytes();
    let mut concat = [0u8; 32];
    concat[..datasize].copy_from_slice(&nb[..datasize]);
    concat[datasize..2 * datasize].copy_from_slice(&mb[..datasize]);
    let mut out = [0u8; 16];
    out[..datasize].copy_from_slice(&concat[imm4..imm4 + datasize]);
    cpu.st.v[rd] = u128::from_le_bytes(out);
    ExecOutcome::Next
}

fn exec_simd_across_lanes(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let u = bit(word, 29);
    let size = bits(word, 23, 22);
    let opcode = bits(word, 16, 12);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    let datasize = if q == 1 { 16usize } else { 8usize };
    let vn = cpu.st.v[rn];

    // FP across lanes (4S only: q=1, u=1, size[0]=0 -> f32)
    // FMAXNMV: u=1, size=00, opc=01100; FMINNMV: u=1, size=10, opc=01100
    // FMAXV:   u=1, size=00, opc=01111; FMINV:   u=1, size=10, opc=01111
    if u == 1 && (size & 1) == 0 && matches!(opcode, 0b01100 | 0b01111) {
        if q != 1 {
            return ExecOutcome::Undefined;
        }
        let is_min = (size >> 1) != 0;
        let mut acc = f32::from_bits(get_elem(vn, 4, 0) as u32);
        for i in 1..4 {
            let x = f32::from_bits(get_elem(vn, 4, i) as u32);
            acc = match (is_min, opcode) {
                (false, 0b01100) => fmaxnm32(acc, x),
                (false, 0b01111) => fmax32(acc, x),
                (true, 0b01100) => fminnm32(acc, x),
                (true, 0b01111) => fmin32(acc, x),
                _ => unreachable!(),
            };
        }
        cpu.st.write_s(rd, acc);
        return ExecOutcome::Next;
    }

    if size == 3 {
        return ExecOutcome::Undefined;
    }
    let esize = 1usize << size;
    let elems = datasize / esize;
    if elems < 2 {
        return ExecOutcome::Undefined;
    }

    match (u, opcode) {
        // SADDLV
        (0, 0b00011) => {
            let mut sum = 0i64;
            for i in 0..elems {
                sum = sum.wrapping_add(sext_elem(get_elem(vn, esize, i), esize));
            }
            cpu.st.v[rd] = ((sum as u64) & elem_mask(esize * 2)) as u128;
            ExecOutcome::Next
        }
        // UADDLV
        (1, 0b00011) => {
            let mut sum = 0u64;
            for i in 0..elems {
                sum = sum.wrapping_add(get_elem(vn, esize, i));
            }
            cpu.st.v[rd] = (sum & elem_mask(esize * 2)) as u128;
            ExecOutcome::Next
        }
        // SMAXV
        (0, 0b01010) => {
            let mut best = sext_elem(get_elem(vn, esize, 0), esize);
            for i in 1..elems {
                best = best.max(sext_elem(get_elem(vn, esize, i), esize));
            }
            cpu.st.v[rd] = ((best as u64) & elem_mask(esize)) as u128;
            ExecOutcome::Next
        }
        // UMAXV
        (1, 0b01010) => {
            let mut best = get_elem(vn, esize, 0);
            for i in 1..elems {
                best = best.max(get_elem(vn, esize, i));
            }
            cpu.st.v[rd] = best as u128;
            ExecOutcome::Next
        }
        // SMINV
        (0, 0b11010) => {
            let mut best = sext_elem(get_elem(vn, esize, 0), esize);
            for i in 1..elems {
                best = best.min(sext_elem(get_elem(vn, esize, i), esize));
            }
            cpu.st.v[rd] = ((best as u64) & elem_mask(esize)) as u128;
            ExecOutcome::Next
        }
        // UMINV
        (1, 0b11010) => {
            let mut best = get_elem(vn, esize, 0);
            for i in 1..elems {
                best = best.min(get_elem(vn, esize, i));
            }
            cpu.st.v[rd] = best as u128;
            ExecOutcome::Next
        }
        // ADDV
        (0, 0b11011) => {
            let mut sum = 0u64;
            for i in 0..elems {
                sum = sum.wrapping_add(get_elem(vn, esize, i));
            }
            cpu.st.v[rd] = (sum & elem_mask(esize)) as u128;
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_simd_two_reg_misc(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let u = bit(word, 29);
    let size = bits(word, 23, 22);
    let opcode = bits(word, 16, 12);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    let datasize = if q == 1 { 16usize } else { 8usize };
    let vn = cpu.st.v[rn];

    // Check narrowing / widening instructions first
    match (u, opcode) {
        // XTN / XTN2
        (0, 0b10010) => {
            if size >= 3 {
                return ExecOutcome::Undefined;
            }
            let src_esize = 2usize << size;
            let dst_esize = 1usize << size;
            let elems = 8 / dst_esize;
            let mut res64 = 0u64;
            for i in 0..elems {
                let v = get_elem(vn, src_esize, i) & elem_mask(dst_esize);
                res64 |= v << (i * dst_esize * 8);
            }
            if q == 1 {
                cpu.st.v[rd] = (cpu.st.v[rd] & (u64::MAX as u128)) | ((res64 as u128) << 64);
            } else {
                cpu.st.v[rd] = res64 as u128;
            }
            return ExecOutcome::Next;
        }
        // SQXTN / SQXTN2 / UQXTN / UQXTN2
        (0, 0b10100) | (1, 0b10100) => {
            if size >= 3 {
                return ExecOutcome::Undefined;
            }
            let src_esize = 2usize << size;
            let dst_esize = 1usize << size;
            let elems = 8 / dst_esize;
            let mut res64 = 0u64;
            for i in 0..elems {
                let raw = get_elem(vn, src_esize, i);
                let v = if u == 0 {
                    sat_signed(sext_elem(raw, src_esize) as i128, dst_esize)
                } else {
                    sat_unsigned(raw as i128, dst_esize)
                };
                res64 |= v << (i * dst_esize * 8);
            }
            if q == 1 {
                cpu.st.v[rd] = (cpu.st.v[rd] & (u64::MAX as u128)) | ((res64 as u128) << 64);
            } else {
                cpu.st.v[rd] = res64 as u128;
            }
            return ExecOutcome::Next;
        }
        // SHLL / SHLL2
        (1, 0b10010) => {
            if size >= 3 {
                return ExecOutcome::Undefined;
            }
            let src_esize = 1usize << size;
            let dst_esize = src_esize * 2;
            let elems = 8 / src_esize;
            let src_bits = if q == 1 { (vn >> 64) as u64 } else { vn as u64 };
            let mut out = 0u128;
            for i in 0..elems {
                let v = get_elem(src_bits as u128, src_esize, i);
                out = set_elem(out, dst_esize, i, v << (src_esize * 8));
            }
            cpu.st.v[rd] = out;
            return ExecOutcome::Next;
        }
        // SADDLP / UADDLP
        (0, 0b00010) | (1, 0b00010) => {
            if size >= 3 {
                return ExecOutcome::Undefined;
            }
            let src_esize = 1usize << size;
            let dst_esize = src_esize * 2;
            let dst_elems = datasize / dst_esize;
            let mut out = 0u128;
            for i in 0..dst_elems {
                let a = get_elem(vn, src_esize, 2 * i);
                let b = get_elem(vn, src_esize, 2 * i + 1);
                let sum = if u == 0 {
                    sext_elem(a, src_esize).wrapping_add(sext_elem(b, src_esize)) as u64
                } else {
                    a.wrapping_add(b)
                };
                out = set_elem(out, dst_esize, i, sum);
            }
            cpu.st.v[rd] = out;
            return ExecOutcome::Next;
        }
        _ => {}
    }

    // Floating-point 2-reg misc: bit 23 = hi_sz (fixed opcode bit), bit 22 = sz (0=f32, 1=f64)
    let hi_sz = (size >> 1) & 1;
    let is_f64 = (size & 1) != 0;
    if matches!(
        (u, opcode, hi_sz),
        (0, 0b01111, 1)
            | (1, 0b01111, 1)
            | (1, 0b11111, 1)
            | (0, 0b11101, 0)
            | (1, 0b11101, 0)
            | (0, 0b11010, _)
            | (1, 0b11010, _)
            | (0, 0b11011, _)
            | (1, 0b11011, _)
            | (0, 0b11100, 0)
            | (1, 0b11100, 0)
            | (0, 0b01100, 1)
            | (0, 0b01101, 1)
            | (0, 0b01110, 1)
            | (1, 0b01100, 1)
            | (1, 0b01101, 1)
            | (0, 0b11000, _)
            | (0, 0b11001, _)
            | (1, 0b11000, 0)
            | (1, 0b11001, _)
    ) {
        if is_f64 && q == 0 {
            return ExecOutcome::Undefined;
        }
        let esize = if is_f64 { 8 } else { 4 };
        let elems = datasize / esize;
        let mut out = 0u128;
        for i in 0..elems {
            let raw = get_elem(vn, esize, i);
            let res: u64 = if is_f64 {
                let f = f64::from_bits(raw);
                match (u, opcode, hi_sz) {
                    (0, 0b01111, 1) => raw & 0x7fff_ffff_ffff_ffff, // FABS
                    (1, 0b01111, 1) => raw ^ 0x8000_0000_0000_0000, // FNEG
                    (1, 0b11111, 1) => f.sqrt().to_bits(),          // FSQRT
                    (0, 0b11101, 0) => ((raw as i64) as f64).to_bits(), // SCVTF
                    (1, 0b11101, 0) => (raw as f64).to_bits(),      // UCVTF
                    (0, 0b11010, 0) => f64_to_int(f, false, true, 0), // FCVTNS
                    (1, 0b11010, 0) => f64_to_int(f, true, true, 0),  // FCVTNU
                    (0, 0b11010, 1) => f64_to_int(f, false, true, 1), // FCVTPS
                    (1, 0b11010, 1) => f64_to_int(f, true, true, 1),  // FCVTPU
                    (0, 0b11011, 0) => f64_to_int(f, false, true, 2), // FCVTMS
                    (1, 0b11011, 0) => f64_to_int(f, true, true, 2),  // FCVTMU
                    (0, 0b11011, 1) => f64_to_int(f, false, true, 3), // FCVTZS
                    (1, 0b11011, 1) => f64_to_int(f, true, true, 3),  // FCVTZU
                    (0, 0b11100, 0) => f64_to_int(f, false, true, 4), // FCVTAS
                    (1, 0b11100, 0) => f64_to_int(f, true, true, 4),  // FCVTAU
                    (0, 0b01100, 1) => if f > 0.0 { u64::MAX } else { 0 },  // FCMGT #0
                    (0, 0b01101, 1) => if f == 0.0 { u64::MAX } else { 0 }, // FCMEQ #0
                    (0, 0b01110, 1) => if f < 0.0 { u64::MAX } else { 0 },  // FCMLT #0
                    (1, 0b01100, 1) => if f >= 0.0 { u64::MAX } else { 0 }, // FCMGE #0
                    (1, 0b01101, 1) => if f <= 0.0 { u64::MAX } else { 0 }, // FCMLE #0
                    (0, 0b11000, 0) => round_f64(f, 0).to_bits(), // FRINTN
                    (0, 0b11000, 1) => round_f64(f, 1).to_bits(), // FRINTP
                    (0, 0b11001, 0) => round_f64(f, 2).to_bits(), // FRINTM
                    (0, 0b11001, 1) => round_f64(f, 3).to_bits(), // FRINTZ
                    (1, 0b11000, 0) => round_f64(f, 4).to_bits(), // FRINTA
                    (1, 0b11001, 0) | (1, 0b11001, 1) => {
                        round_f64(f, (cpu.st.fpcr >> 22) & 3).to_bits()
                    }
                    _ => return ExecOutcome::Undefined,
                }
            } else {
                let f = f32::from_bits(raw as u32);
                match (u, opcode, hi_sz) {
                    (0, 0b01111, 1) => (raw as u32 & 0x7fff_ffff) as u64,
                    (1, 0b01111, 1) => (raw as u32 ^ 0x8000_0000) as u64,
                    (1, 0b11111, 1) => f.sqrt().to_bits() as u64,
                    (0, 0b11101, 0) => ((raw as u32 as i32) as f32).to_bits() as u64,
                    (1, 0b11101, 0) => ((raw as u32) as f32).to_bits() as u64,
                    (0, 0b11010, 0) => f32_to_int(f, false, false, 0),
                    (1, 0b11010, 0) => f32_to_int(f, true, false, 0),
                    (0, 0b11010, 1) => f32_to_int(f, false, false, 1),
                    (1, 0b11010, 1) => f32_to_int(f, true, false, 1),
                    (0, 0b11011, 0) => f32_to_int(f, false, false, 2),
                    (1, 0b11011, 0) => f32_to_int(f, true, false, 2),
                    (0, 0b11011, 1) => f32_to_int(f, false, false, 3),
                    (1, 0b11011, 1) => f32_to_int(f, true, false, 3),
                    (0, 0b11100, 0) => f32_to_int(f, false, false, 4),
                    (1, 0b11100, 0) => f32_to_int(f, true, false, 4),
                    (0, 0b01100, 1) => if f > 0.0 { 0xffff_ffff } else { 0 },
                    (0, 0b01101, 1) => if f == 0.0 { 0xffff_ffff } else { 0 },
                    (0, 0b01110, 1) => if f < 0.0 { 0xffff_ffff } else { 0 },
                    (1, 0b01100, 1) => if f >= 0.0 { 0xffff_ffff } else { 0 },
                    (1, 0b01101, 1) => if f <= 0.0 { 0xffff_ffff } else { 0 },
                    (0, 0b11000, 0) => round_f32(f, 0).to_bits() as u64,
                    (0, 0b11000, 1) => round_f32(f, 1).to_bits() as u64,
                    (0, 0b11001, 0) => round_f32(f, 2).to_bits() as u64,
                    (0, 0b11001, 1) => round_f32(f, 3).to_bits() as u64,
                    (1, 0b11000, 0) => round_f32(f, 4).to_bits() as u64,
                    (1, 0b11001, 0) | (1, 0b11001, 1) => {
                        round_f32(f, (cpu.st.fpcr >> 22) & 3).to_bits() as u64
                    }
                    _ => return ExecOutcome::Undefined,
                }
            };
            out = set_elem(out, esize, i, res);
        }
        cpu.st.v[rd] = out;
        return ExecOutcome::Next;
    }

    // Integer / bitwise 2-reg misc
    match (u, opcode) {
        // REV64 / REV32 / REV16
        (0, 0b00000) | (1, 0b00000) | (0, 0b00001) => {
            let container = match (u, opcode) {
                (0, 0b00000) => 8usize,
                (1, 0b00000) => 4usize,
                (0, 0b00001) => 2usize,
                _ => unreachable!(),
            };
            let esize = 1usize << size;
            if esize >= container {
                return ExecOutcome::Undefined;
            }
            let per_c = container / esize;
            let containers = datasize / container;
            let mut out = 0u128;
            for c in 0..containers {
                for i in 0..per_c {
                    let v = get_elem(vn, esize, c * per_c + i);
                    out = set_elem(out, esize, c * per_c + (per_c - 1 - i), v);
                }
            }
            cpu.st.v[rd] = out;
            ExecOutcome::Next
        }
        // CNT (byte popcount)
        (0, 0b00101) if size == 0 => {
            let bytes = vn.to_le_bytes();
            let mut out = [0u8; 16];
            for i in 0..datasize {
                out[i] = bytes[i].count_ones() as u8;
            }
            cpu.st.v[rd] = u128::from_le_bytes(out);
            ExecOutcome::Next
        }
        // NOT (size == 0) / RBIT (size == 1)
        (1, 0b00101) => {
            if size == 0 {
                let mask = if q == 1 { u128::MAX } else { u64::MAX as u128 };
                cpu.st.v[rd] = (!vn) & mask;
                ExecOutcome::Next
            } else if size == 1 {
                let bytes = vn.to_le_bytes();
                let mut out = [0u8; 16];
                for i in 0..datasize {
                    out[i] = bytes[i].reverse_bits();
                }
                cpu.st.v[rd] = u128::from_le_bytes(out);
                ExecOutcome::Next
            } else {
                ExecOutcome::Undefined
            }
        }
        // CLS / CLZ
        (0, 0b00100) | (1, 0b00100) => {
            if size >= 3 {
                return ExecOutcome::Undefined;
            }
            let esize = 1usize << size;
            let elems = datasize / esize;
            let ebits = (esize * 8) as u32;
            let mut out = 0u128;
            for i in 0..elems {
                let v = get_elem(vn, esize, i);
                let res = if u == 1 {
                    // CLZ
                    if v == 0 {
                        ebits as u64
                    } else {
                        (v.leading_zeros() - (64 - ebits)) as u64
                    }
                } else {
                    // CLS
                    let shifted = (v << (64 - ebits)) as u64;
                    let x = (shifted ^ (shifted << 1)) | (1u64 << (64 - ebits));
                    x.leading_zeros() as u64
                };
                out = set_elem(out, esize, i, res);
            }
            cpu.st.v[rd] = out;
            ExecOutcome::Next
        }
        // CMGT/CMEQ/CMLT/CMGE/CMLE #0, ABS, NEG
        (0, 0b01000)
        | (0, 0b01001)
        | (0, 0b01010)
        | (1, 0b01000)
        | (1, 0b01001)
        | (0, 0b01011)
        | (1, 0b01011) => {
            if size == 3 && q == 0 {
                return ExecOutcome::Undefined;
            }
            let esize = 1usize << size;
            let elems = datasize / esize;
            let all1 = elem_mask(esize);
            let mut out = 0u128;
            for i in 0..elems {
                let s = sext_elem(get_elem(vn, esize, i), esize);
                let res = match (u, opcode) {
                    (0, 0b01000) => if s > 0 { all1 } else { 0 },  // CMGT #0
                    (0, 0b01001) => if s == 0 { all1 } else { 0 }, // CMEQ #0
                    (0, 0b01010) => if s < 0 { all1 } else { 0 },  // CMLT #0
                    (1, 0b01000) => if s >= 0 { all1 } else { 0 }, // CMGE #0
                    (1, 0b01001) => if s <= 0 { all1 } else { 0 }, // CMLE #0
                    (0, 0b01011) => s.wrapping_abs() as u64,       // ABS
                    (1, 0b01011) => s.wrapping_neg() as u64,       // NEG
                    _ => unreachable!(),
                };
                out = set_elem(out, esize, i, res);
            }
            cpu.st.v[rd] = out;
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_simd_three_same(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let u = bit(word, 29);
    let size = bits(word, 23, 22);
    let rm = bits(word, 20, 16) as usize;
    let opcode = bits(word, 15, 11);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    let datasize = if q == 1 { 16usize } else { 8usize };
    let mask_q = if q == 1 { u128::MAX } else { u64::MAX as u128 };
    let vn = cpu.st.v[rn];
    let vm = cpu.st.v[rm];
    let vd = cpu.st.v[rd];

    // Bitwise: opcode == 00011
    if opcode == 0b00011 {
        let res = match (u, size) {
            (0, 0b00) => vn & vm,                         // AND
            (0, 0b01) => vn & !vm,                        // BIC
            (0, 0b10) => vn | vm,                         // ORR
            (0, 0b11) => vn | !vm,                        // ORN
            (1, 0b00) => vn ^ vm,                         // EOR
            (1, 0b01) => (vd & vn) | (!vd & vm),          // BSL
            (1, 0b10) => (vm & vn) | (!vm & vd),          // BIT
            (1, 0b11) => (!vm & vn) | (vm & vd),          // BIF
            _ => unreachable!(),
        };
        cpu.st.v[rd] = res & mask_q;
        return ExecOutcome::Next;
    }

    // Vector FP 3-same: opcode >= 0b11000
    if opcode >= 0b11000 {
        let is_f64 = (size & 1) != 0;
        let hi_sz = (size >> 1) & 1;
        if is_f64 && q == 0 {
            return ExecOutcome::Undefined;
        }
        let esize = if is_f64 { 8 } else { 4 };
        let elems = datasize / esize;
        let mut out = 0u128;

        // Pairwise FADDP: u=1, opcode=11010, hi_sz=0
        if u == 1 && opcode == 0b11010 && hi_sz == 0 {
            let half = elems / 2;
            for i in 0..elems {
                let (src, idx) = if i < half { (vn, 2 * i) } else { (vm, 2 * (i - half)) };
                let res = if is_f64 {
                    let a = f64::from_bits(get_elem(src, 8, idx));
                    let b = f64::from_bits(get_elem(src, 8, idx + 1));
                    (a + b).to_bits()
                } else {
                    let a = f32::from_bits(get_elem(src, 4, idx) as u32);
                    let b = f32::from_bits(get_elem(src, 4, idx + 1) as u32);
                    (a + b).to_bits() as u64
                };
                out = set_elem(out, esize, i, res);
            }
            cpu.st.v[rd] = out;
            return ExecOutcome::Next;
        }

        for i in 0..elems {
            let an = get_elem(vn, esize, i);
            let bm = get_elem(vm, esize, i);
            let cd = get_elem(vd, esize, i);
            let res: u64 = if is_f64 {
                let a = f64::from_bits(an);
                let b = f64::from_bits(bm);
                let c = f64::from_bits(cd);
                match (u, hi_sz, opcode) {
                    (0, 0, 0b11000) => fmaxnm64(a, b).to_bits(),
                    (0, 1, 0b11000) => fminnm64(a, b).to_bits(),
                    (0, 0, 0b11001) => a.mul_add(b, c).to_bits(),     // FMLA
                    (0, 1, 0b11001) => (-a).mul_add(b, c).to_bits(),  // FMLS
                    (0, 0, 0b11010) => (a + b).to_bits(),             // FADD
                    (0, 1, 0b11010) => (a - b).to_bits(),             // FSUB
                    (0, 0, 0b11100) => if a == b { u64::MAX } else { 0 }, // FCMEQ
                    (0, 0, 0b11110) => fmax64(a, b).to_bits(),        // FMAX
                    (0, 1, 0b11110) => fmin64(a, b).to_bits(),        // FMIN
                    (1, 0, 0b11011) => (a * b).to_bits(),             // FMUL
                    (1, 0, 0b11100) => if a >= b { u64::MAX } else { 0 }, // FCMGE
                    (1, 1, 0b11100) => if a > b { u64::MAX } else { 0 },  // FCMGT
                    (1, 0, 0b11101) => if a.abs() >= b.abs() { u64::MAX } else { 0 }, // FACGE
                    (1, 1, 0b11101) => if a.abs() > b.abs() { u64::MAX } else { 0 },  // FACGT
                    (1, 0, 0b11111) => (a / b).to_bits(),             // FDIV
                    _ => return ExecOutcome::Undefined,
                }
            } else {
                let a = f32::from_bits(an as u32);
                let b = f32::from_bits(bm as u32);
                let c = f32::from_bits(cd as u32);
                match (u, hi_sz, opcode) {
                    (0, 0, 0b11000) => fmaxnm32(a, b).to_bits() as u64,
                    (0, 1, 0b11000) => fminnm32(a, b).to_bits() as u64,
                    (0, 0, 0b11001) => a.mul_add(b, c).to_bits() as u64,
                    (0, 1, 0b11001) => (-a).mul_add(b, c).to_bits() as u64,
                    (0, 0, 0b11010) => (a + b).to_bits() as u64,
                    (0, 1, 0b11010) => (a - b).to_bits() as u64,
                    (0, 0, 0b11100) => if a == b { 0xffff_ffff } else { 0 },
                    (0, 0, 0b11110) => fmax32(a, b).to_bits() as u64,
                    (0, 1, 0b11110) => fmin32(a, b).to_bits() as u64,
                    (1, 0, 0b11011) => (a * b).to_bits() as u64,
                    (1, 0, 0b11100) => if a >= b { 0xffff_ffff } else { 0 },
                    (1, 1, 0b11100) => if a > b { 0xffff_ffff } else { 0 },
                    (1, 0, 0b11101) => if a.abs() >= b.abs() { 0xffff_ffff } else { 0 },
                    (1, 1, 0b11101) => if a.abs() > b.abs() { 0xffff_ffff } else { 0 },
                    (1, 0, 0b11111) => (a / b).to_bits() as u64,
                    _ => return ExecOutcome::Undefined,
                }
            };
            out = set_elem(out, esize, i, res);
        }
        cpu.st.v[rd] = out;
        return ExecOutcome::Next;
    }

    // Integer 3-same
    if size == 3 && q == 0 {
        return ExecOutcome::Undefined;
    }
    let esize = 1usize << size;
    let elems = datasize / esize;
    let all1 = elem_mask(esize);

    // Pairwise integer ops: SMAXP, UMAXP, SMINP, UMINP, ADDP
    if matches!(opcode, 0b10100 | 0b10101 | 0b10111) {
        if opcode != 0b10111 && size == 3 {
            return ExecOutcome::Undefined;
        }
        let half = elems / 2;
        let mut out = 0u128;
        for i in 0..elems {
            let (src, idx) = if i < half { (vn, 2 * i) } else { (vm, 2 * (i - half)) };
            let a = get_elem(src, esize, idx);
            let b = get_elem(src, esize, idx + 1);
            let res = match (u, opcode) {
                (0, 0b10100) => sext_elem(a, esize).max(sext_elem(b, esize)) as u64, // SMAXP
                (1, 0b10100) => a.max(b),                                            // UMAXP
                (0, 0b10101) => sext_elem(a, esize).min(sext_elem(b, esize)) as u64, // SMINP
                (1, 0b10101) => a.min(b),                                            // UMINP
                (0, 0b10111) => a.wrapping_add(b),                                   // ADDP
                _ => return ExecOutcome::Undefined,
            };
            out = set_elem(out, esize, i, res);
        }
        cpu.st.v[rd] = out;
        return ExecOutcome::Next;
    }

    let mut out = 0u128;
    for i in 0..elems {
        let a = get_elem(vn, esize, i);
        let b = get_elem(vm, esize, i);
        let c = get_elem(vd, esize, i);
        let sa = sext_elem(a, esize);
        let sb = sext_elem(b, esize);
        let res: u64 = match (u, opcode) {
            (0, 0b00001) => sat_signed((sa as i128) + (sb as i128), esize), // SQADD
            (1, 0b00001) => sat_unsigned((a as i128) + (b as i128), esize), // UQADD
            (0, 0b00101) => sat_signed((sa as i128) - (sb as i128), esize), // SQSUB
            (1, 0b00101) => sat_unsigned((a as i128) - (b as i128), esize), // UQSUB
            (0, 0b00110) => if sa > sb { all1 } else { 0 },                 // CMGT
            (1, 0b00110) => if a > b { all1 } else { 0 },                   // CMHI
            (0, 0b00111) => if sa >= sb { all1 } else { 0 },                // CMGE
            (1, 0b00111) => if a >= b { all1 } else { 0 },                  // CMHS
            (0, 0b01000) => {
                // SSHL
                let shift = (b as i8) as i32;
                let ebits = (esize * 8) as i32;
                if shift >= ebits {
                    0
                } else if shift >= 0 {
                    a.wrapping_shl(shift as u32)
                } else if -shift >= ebits {
                    if sa < 0 { all1 } else { 0 }
                } else {
                    (sa >> (-shift)) as u64
                }
            }
            (1, 0b01000) => {
                // USHL
                let shift = (b as i8) as i32;
                let ebits = (esize * 8) as i32;
                if shift >= ebits || -shift >= ebits {
                    0
                } else if shift >= 0 {
                    a.wrapping_shl(shift as u32)
                } else {
                    a >> (-shift)
                }
            }
            (0, 0b01100) => sa.max(sb) as u64,                                 // SMAX
            (1, 0b01100) => a.max(b),                                          // UMAX
            (0, 0b01101) => sa.min(sb) as u64,                                 // SMIN
            (1, 0b01101) => a.min(b),                                          // UMIN
            (0, 0b01110) => ((sa as i128) - (sb as i128)).unsigned_abs() as u64, // SABD
            (1, 0b01110) => a.abs_diff(b),                                     // UABD
            (0, 0b10000) => a.wrapping_add(b),                                 // ADD
            (1, 0b10000) => a.wrapping_sub(b),                                 // SUB
            (0, 0b10001) => if (a & b) != 0 { all1 } else { 0 },               // CMTST
            (1, 0b10001) => if a == b { all1 } else { 0 },                     // CMEQ
            (0, 0b10010) => c.wrapping_add(a.wrapping_mul(b)),                 // MLA
            (1, 0b10010) => c.wrapping_sub(a.wrapping_mul(b)),                 // MLS
            (0, 0b10011) => a.wrapping_mul(b),                                 // MUL
            _ => return ExecOutcome::Undefined,
        };
        out = set_elem(out, esize, i, res);
    }
    cpu.st.v[rd] = out;
    ExecOutcome::Next
}

fn exec_simd_three_diff(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let u = bit(word, 29);
    let size = bits(word, 23, 22);
    let rm = bits(word, 20, 16) as usize;
    let opcode = bits(word, 15, 12);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    let vn = cpu.st.v[rn];
    let vm = cpu.st.v[rm];
    let vd = cpu.st.v[rd];

    // PMULL / PMULL2 (opcode == 1110, u == 0, size == 00 or 11)
    if u == 0 && opcode == 0b1110 && (size == 0 || size == 3) {
        if size == 0 {
            let n64 = if q == 1 { (vn >> 64) as u64 } else { vn as u64 };
            let m64 = if q == 1 { (vm >> 64) as u64 } else { vm as u64 };
            let mut out = 0u128;
            for i in 0..8 {
                let a = ((n64 >> (i * 8)) & 0xff) as u16;
                let b = ((m64 >> (i * 8)) & 0xff) as u16;
                let mut prod = 0u16;
                for k in 0..8 {
                    if (b >> k) & 1 != 0 {
                        prod ^= a << k;
                    }
                }
                out = set_elem(out, 2, i, prod as u64);
            }
            cpu.st.v[rd] = out;
            return ExecOutcome::Next;
        } else {
            let a = if q == 1 { (vn >> 64) as u64 } else { vn as u64 } as u128;
            let b = if q == 1 { (vm >> 64) as u64 } else { vm as u64 };
            let mut prod = 0u128;
            for k in 0..64 {
                if (b >> k) & 1 != 0 {
                    prod ^= a << k;
                }
            }
            cpu.st.v[rd] = prod;
            return ExecOutcome::Next;
        }
    }

    if size >= 3 {
        return ExecOutcome::Undefined;
    }
    let esize = 1usize << size;
    let dst_esize = esize * 2;
    let elems = 8 / esize;
    let n_half = if q == 1 { (vn >> 64) as u64 } else { vn as u64 };
    let m_half = if q == 1 { (vm >> 64) as u64 } else { vm as u64 };

    let mut out = 0u128;
    for i in 0..elems {
        let an = get_elem(n_half as u128, esize, i);
        let bm = get_elem(m_half as u128, esize, i);
        let an_w = get_elem(vn, dst_esize, i);
        let cd = get_elem(vd, dst_esize, i);
        let res = match (u, opcode) {
            // SADDL / UADDL
            (0, 0b0000) => sext_elem(an, esize).wrapping_add(sext_elem(bm, esize)) as u64,
            (1, 0b0000) => an.wrapping_add(bm),
            // SADDW / UADDW
            (0, 0b0001) => sext_elem(an_w, dst_esize).wrapping_add(sext_elem(bm, esize)) as u64,
            (1, 0b0001) => an_w.wrapping_add(bm),
            // SSUBL / USUBL
            (0, 0b0010) => sext_elem(an, esize).wrapping_sub(sext_elem(bm, esize)) as u64,
            (1, 0b0010) => an.wrapping_sub(bm),
            // SSUBW / USUBW
            (0, 0b0011) => sext_elem(an_w, dst_esize).wrapping_sub(sext_elem(bm, esize)) as u64,
            (1, 0b0011) => an_w.wrapping_sub(bm),
            // SABDL / UABDL
            (0, 0b0111) => ((sext_elem(an, esize) as i128) - (sext_elem(bm, esize) as i128)).unsigned_abs() as u64,
            (1, 0b0111) => an.abs_diff(bm),
            // SMLAL / UMLAL
            (0, 0b1000) => cd.wrapping_add(sext_elem(an, esize).wrapping_mul(sext_elem(bm, esize)) as u64),
            (1, 0b1000) => cd.wrapping_add(an.wrapping_mul(bm)),
            // SMLSL / UMLSL
            (0, 0b1010) => cd.wrapping_sub(sext_elem(an, esize).wrapping_mul(sext_elem(bm, esize)) as u64),
            (1, 0b1010) => cd.wrapping_sub(an.wrapping_mul(bm)),
            // SMULL / UMULL
            (0, 0b1100) => sext_elem(an, esize).wrapping_mul(sext_elem(bm, esize)) as u64,
            (1, 0b1100) => an.wrapping_mul(bm),
            _ => return ExecOutcome::Undefined,
        };
        out = set_elem(out, dst_esize, i, res);
    }
    cpu.st.v[rd] = out;
    ExecOutcome::Next
}

fn exec_simd_shift_imm(cpu: &mut Cpu, word: u32, is_scalar: bool) -> ExecOutcome {
    let q = bit(word, 30);
    let u = bit(word, 29);
    let immh = bits(word, 22, 19);
    let immb = bits(word, 18, 16);
    let opcode = bits(word, 15, 11);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    let highest = 31 - immh.leading_zeros(); // 0..=3
    let esize = 1usize << highest;
    let ebits = (esize * 8) as u32;
    let immhb = (immh << 3) | immb;
    let shift_left = immhb - ebits;
    let shift_right = (2 * ebits) - immhb;

    let vn = cpu.st.v[rn];
    let vd = cpu.st.v[rd];

    // Widening shift left: SSHLL / USHLL (vector only, opcode == 10100)
    if !is_scalar && opcode == 0b10100 {
        if highest >= 3 {
            return ExecOutcome::Undefined;
        }
        let dst_esize = esize * 2;
        let elems = 8 / esize;
        let src_half = if q == 1 { (vn >> 64) as u64 } else { vn as u64 };
        let mut out = 0u128;
        for i in 0..elems {
            let v = get_elem(src_half as u128, esize, i);
            let ext = if u == 0 {
                sext_elem(v, esize) as u64
            } else {
                v
            };
            out = set_elem(out, dst_esize, i, ext.wrapping_shl(shift_left));
        }
        cpu.st.v[rd] = out;
        return ExecOutcome::Next;
    }

    // Narrowing shift right: SHRN / RSHRN (vector only, u == 0, opcode == 10000 / 10001)
    if !is_scalar && u == 0 && (opcode == 0b10000 || opcode == 0b10001) {
        if highest >= 3 {
            return ExecOutcome::Undefined;
        }
        let src_esize = esize * 2;
        let elems = 8 / esize;
        let round = if opcode == 0b10001 {
            1u64 << (shift_right - 1)
        } else {
            0
        };
        let mut res64 = 0u64;
        for i in 0..elems {
            let v = get_elem(vn, src_esize, i);
            let shifted = (v.wrapping_add(round) >> shift_right) & elem_mask(esize);
            res64 |= shifted << (i * esize * 8);
        }
        if q == 1 {
            cpu.st.v[rd] = (cpu.st.v[rd] & (u64::MAX as u128)) | ((res64 as u128) << 64);
        } else {
            cpu.st.v[rd] = res64 as u128;
        }
        return ExecOutcome::Next;
    }

    if !is_scalar && highest == 3 && q == 0 {
        return ExecOutcome::Undefined;
    }

    let elems = if is_scalar {
        1usize
    } else {
        (if q == 1 { 16 } else { 8 }) / esize
    };

    let mut out = 0u128;
    for i in 0..elems {
        let a = get_elem(vn, esize, i);
        let d = get_elem(vd, esize, i);
        let sa = sext_elem(a, esize);
        let res: u64 = match (u, opcode) {
            // SSHR
            (0, 0b00000) => {
                if shift_right >= ebits {
                    if sa < 0 { elem_mask(esize) } else { 0 }
                } else {
                    (sa >> shift_right) as u64
                }
            }
            // USHR
            (1, 0b00000) => {
                if shift_right >= ebits { 0 } else { a >> shift_right }
            }
            // SSRA
            (0, 0b00010) => {
                let s = if shift_right >= ebits {
                    if sa < 0 { -1i64 as u64 } else { 0 }
                } else {
                    (sa >> shift_right) as u64
                };
                d.wrapping_add(s)
            }
            // USRA
            (1, 0b00010) => {
                let s = if shift_right >= ebits { 0 } else { a >> shift_right };
                d.wrapping_add(s)
            }
            // SRSHR
            (0, 0b00100) => {
                let round = 1i128 << (shift_right - 1);
                (((sa as i128) + round) >> shift_right) as i64 as u64
            }
            // URSHR
            (1, 0b00100) => {
                let round = 1u128 << (shift_right - 1);
                (((a as u128) + round) >> shift_right) as u64
            }
            // SRI (shift right and insert)
            (1, 0b01000) => {
                let s = if shift_right >= ebits { 0 } else { a >> shift_right };
                let keep_mask = elem_mask(esize) & !((1u128 << (ebits - shift_right)).wrapping_sub(1) as u64);
                (d & keep_mask) | s
            }
            // SHL
            (0, 0b01010) => a.wrapping_shl(shift_left),
            // SLI (shift left and insert)
            (1, 0b01010) => {
                let low_mask = if shift_left == 0 {
                    0
                } else {
                    (1u64 << shift_left) - 1
                };
                (d & low_mask) | a.wrapping_shl(shift_left)
            }
            // SCVTF / UCVTF / FCVTZS / FCVTZU (fixed-point)
            (0, 0b11100) | (1, 0b11100) => {
                let f = if u == 0 {
                    (sa as f64) * 2.0_f64.powi(-(shift_right as i32))
                } else {
                    (a as f64) * 2.0_f64.powi(-(shift_right as i32))
                };
                if esize == 8 { f.to_bits() } else { (f as f32).to_bits() as u64 }
            }
            (0, 0b11111) | (1, 0b11111) => {
                let f = if esize == 8 {
                    f64::from_bits(a)
                } else {
                    f32::from_bits(a as u32) as f64
                };
                f64_to_int(f * 2.0_f64.powi(shift_right as i32), u == 1, esize == 8, 3)
            }
            _ => return ExecOutcome::Undefined,
        };
        out = set_elem(out, esize, i, res);
    }
    cpu.st.v[rd] = out;
    ExecOutcome::Next
}

fn exec_simd_vec_elem(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let u = bit(word, 29);
    let size = bits(word, 23, 22);
    let l = bit(word, 21);
    let m = bit(word, 20);
    let rm_lo = bits(word, 19, 16);
    let opcode = bits(word, 15, 12);
    let h = bit(word, 11);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    let vn = cpu.st.v[rn];
    let vd = cpu.st.v[rd];
    let datasize = if q == 1 { 16usize } else { 8usize };

    // Floating-point by element: FMLA(u=0,opc=0001), FMLS(u=0,opc=0101), FMUL(u=0,opc=1001)
    if u == 0 && matches!(opcode, 0b0001 | 0b0101 | 0b1001) {
        let is_f64 = (size & 1) != 0;
        if (size >> 1) != 1 || (is_f64 && q == 0) {
            return ExecOutcome::Undefined;
        }
        let rm = ((m << 4) | rm_lo) as usize;
        let idx = if is_f64 { h as usize } else { ((h << 1) | l) as usize };
        let esize = if is_f64 { 8 } else { 4 };
        let elems = datasize / esize;
        let elem_m = get_elem(cpu.st.v[rm], esize, idx);
        let mut out = 0u128;
        for i in 0..elems {
            let an = get_elem(vn, esize, i);
            let cd = get_elem(vd, esize, i);
            let res = if is_f64 {
                let a = f64::from_bits(an);
                let b = f64::from_bits(elem_m);
                let c = f64::from_bits(cd);
                match opcode {
                    0b0001 => a.mul_add(b, c).to_bits(),
                    0b0101 => (-a).mul_add(b, c).to_bits(),
                    0b1001 => (a * b).to_bits(),
                    _ => unreachable!(),
                }
            } else {
                let a = f32::from_bits(an as u32);
                let b = f32::from_bits(elem_m as u32);
                let c = f32::from_bits(cd as u32);
                match opcode {
                    0b0001 => a.mul_add(b, c).to_bits() as u64,
                    0b0101 => (-a).mul_add(b, c).to_bits() as u64,
                    0b1001 => (a * b).to_bits() as u64,
                    _ => unreachable!(),
                }
            };
            out = set_elem(out, esize, i, res);
        }
        cpu.st.v[rd] = out;
        return ExecOutcome::Next;
    }

    // Integer MUL / MLA / MLS by element: U=0, size=01 (H, rm=0..15, idx=H:L:M) or size=10 (S, rm=0..31, idx=H:L)
    if u == 0 && matches!(opcode, 0b0000 | 0b0100 | 0b1000) && (size == 1 || size == 2) {
        let (rm, idx, esize) = if size == 1 {
            (rm_lo as usize, ((h << 2) | (l << 1) | m) as usize, 2usize)
        } else {
            (((m << 4) | rm_lo) as usize, ((h << 1) | l) as usize, 4usize)
        };
        let elems = datasize / esize;
        let b = get_elem(cpu.st.v[rm], esize, idx);
        let mut out = 0u128;
        for i in 0..elems {
            let a = get_elem(vn, esize, i);
            let c = get_elem(vd, esize, i);
            let res = match opcode {
                0b0000 => c.wrapping_add(a.wrapping_mul(b)), // MLA
                0b0100 => c.wrapping_sub(a.wrapping_mul(b)), // MLS
                0b1000 => a.wrapping_mul(b),                 // MUL
                _ => unreachable!(),
            };
            out = set_elem(out, esize, i, res);
        }
        cpu.st.v[rd] = out;
        return ExecOutcome::Next;
    }

    ExecOutcome::Undefined
}

fn exec_simd_scalar(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let u = bit(word, 29);
    let b24 = bit(word, 24);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    if b24 == 1 {
        if bit(word, 23) == 0 && bits(word, 22, 19) != 0 && bit(word, 10) == 1 {
            return exec_simd_shift_imm(cpu, word, true);
        }
        return ExecOutcome::Undefined;
    }

    // Scalar Copy: DUP Vd, Vn.<Ts>[idx]
    if u == 0 && bits(word, 23, 21) == 0 && bits(word, 15, 10) == 0b000001 {
        let imm5 = bits(word, 20, 16);
        if imm5 == 0 {
            return ExecOutcome::Undefined;
        }
        let tz = imm5.trailing_zeros();
        if tz > 3 {
            return ExecOutcome::Undefined;
        }
        let esize = 1usize << tz;
        let idx = (imm5 >> (tz + 1)) as usize;
        cpu.st.v[rd] = get_elem(cpu.st.v[rn], esize, idx) as u128;
        return ExecOutcome::Next;
    }

    let size = bits(word, 23, 22);

    // Scalar Pairwise: bits [21:17] == 11000, bits [11:10] == 10
    if bits(word, 21, 17) == 0b11000 && bits(word, 11, 10) == 0b10 {
        let opcode = bits(word, 16, 12);
        let vn = cpu.st.v[rn];
        if u == 0 && size == 0b11 && opcode == 0b11011 {
            // ADDP Dd, Vn.2D
            let a = vn as u64;
            let b = (vn >> 64) as u64;
            cpu.st.v[rd] = a.wrapping_add(b) as u128;
            return ExecOutcome::Next;
        }
        if u == 1 && matches!(opcode, 0b01100 | 0b01101 | 0b01111 | 0b11100 | 0b11111) {
            let is_f64 = (size & 1) != 0;
            if is_f64 {
                let a = f64::from_bits(vn as u64);
                let b = f64::from_bits((vn >> 64) as u64);
                let r = match opcode {
                    0b01100 => fmaxnm64(a, b),
                    0b01101 => a + b,
                    0b01111 => fmax64(a, b),
                    0b11100 => fminnm64(a, b),
                    0b11111 => fmin64(a, b),
                    _ => unreachable!(),
                };
                cpu.st.write_d(rd, r);
            } else {
                let a = f32::from_bits(vn as u32);
                let b = f32::from_bits((vn >> 32) as u32);
                let r = match opcode {
                    0b01100 => fmaxnm32(a, b),
                    0b01101 => a + b,
                    0b01111 => fmax32(a, b),
                    0b11100 => fminnm32(a, b),
                    0b11111 => fmin32(a, b),
                    _ => unreachable!(),
                };
                cpu.st.write_s(rd, r);
            }
            return ExecOutcome::Next;
        }
        return ExecOutcome::Undefined;
    }

    // Scalar 2-reg misc: bits [21:17] == 10000, bits [11:10] == 10
    if bits(word, 21, 17) == 0b10000 && bits(word, 11, 10) == 0b10 {
        let opcode = bits(word, 16, 12);
        let vn = cpu.st.v[rn];
        // Scalar FP conversions & comparisons (sz = bit 22: 0=f32, 1=f64)
        let is_f64 = (size & 1) != 0;
        let bit23 = (size >> 1) & 1;
        match (u, bit23, opcode) {
            // SCVTF (u=0) / UCVTF (u=1), bit23=0, opcode=11101
            (_, 0, 0b11101) => {
                if is_f64 {
                    let v = if u == 0 { (vn as u64 as i64) as f64 } else { (vn as u64) as f64 };
                    cpu.st.write_d(rd, v);
                } else {
                    let v = if u == 0 { (vn as u32 as i32) as f32 } else { (vn as u32) as f32 };
                    cpu.st.write_s(rd, v);
                }
                return ExecOutcome::Next;
            }
            // FCVTNS/NU (u=0/1, bit23=0, op=11010), FCVTMS/MU (bit23=0, op=11011),
            // FCVTPS/PU (bit23=1, op=11010), FCVTZS/ZU (bit23=1, op=11011), FCVTAS/AU (bit23=0, op=11100)
            (_, 0, 0b11010) | (_, 0, 0b11011) | (_, 1, 0b11010) | (_, 1, 0b11011) | (_, 0, 0b11100) => {
                let rmode = match (bit23, opcode) {
                    (0, 0b11010) => 0u32, // N (ties to even)
                    (1, 0b11010) => 1u32, // P (+inf)
                    (0, 0b11011) => 2u32, // M (-inf)
                    (1, 0b11011) => 3u32, // Z (toward zero)
                    (0, 0b11100) => 4u32, // A (ties away)
                    _ => unreachable!(),
                };
                let unsigned = u == 1;
                if is_f64 {
                    let r = f64_to_int(f64::from_bits(vn as u64), unsigned, true, rmode);
                    cpu.st.v[rd] = r as u128;
                } else {
                    let r = f32_to_int(f32::from_bits(vn as u32), unsigned, false, rmode);
                    cpu.st.v[rd] = (r as u32) as u128;
                }
                return ExecOutcome::Next;
            }
            // Scalar FP zero comparisons (bit23=1): FCMGT(0,01100), FCMEQ(0,01101), FCMLT(0,01110), FCMGE(1,01100), FCMLE(1,01101)
            (0, 1, 0b01100) | (0, 1, 0b01101) | (0, 1, 0b01110) | (1, 1, 0b01100) | (1, 1, 0b01101) => {
                let cond = if is_f64 {
                    let v = f64::from_bits(vn as u64);
                    match (u, opcode) {
                        (0, 0b01100) => v > 0.0,
                        (0, 0b01101) => v == 0.0,
                        (0, 0b01110) => v < 0.0,
                        (1, 0b01100) => v >= 0.0,
                        (1, 0b01101) => v <= 0.0,
                        _ => false,
                    }
                } else {
                    let v = f32::from_bits(vn as u32);
                    match (u, opcode) {
                        (0, 0b01100) => v > 0.0,
                        (0, 0b01101) => v == 0.0,
                        (0, 0b01110) => v < 0.0,
                        (1, 0b01100) => v >= 0.0,
                        (1, 0b01101) => v <= 0.0,
                        _ => false,
                    }
                };
                cpu.st.v[rd] = if cond { if is_f64 { u64::MAX as u128 } else { u32::MAX as u128 } } else { 0 };
                return ExecOutcome::Next;
            }
            // FRECPE (u=0, bit23=1, op=11101) / FRSQRTE (u=1, bit23=1, op=11101)
            (0, 1, 0b11101) => {
                if is_f64 { cpu.st.write_d(rd, 1.0 / f64::from_bits(vn as u64)); }
                else { cpu.st.write_s(rd, 1.0 / f32::from_bits(vn as u32)); }
                return ExecOutcome::Next;
            }
            (1, 1, 0b11101) => {
                if is_f64 { cpu.st.write_d(rd, 1.0 / f64::from_bits(vn as u64).sqrt()); }
                else { cpu.st.write_s(rd, 1.0 / f32::from_bits(vn as u32).sqrt()); }
                return ExecOutcome::Next;
            }
            _ => {}
        }
        if size == 3 {
            let s = vn as u64 as i64;
            let res = match (u, opcode) {
                (0, 0b01000) => if s > 0 { u64::MAX } else { 0 },
                (0, 0b01001) => if s == 0 { u64::MAX } else { 0 },
                (0, 0b01010) => if s < 0 { u64::MAX } else { 0 },
                (1, 0b01000) => if s >= 0 { u64::MAX } else { 0 },
                (1, 0b01001) => if s <= 0 { u64::MAX } else { 0 },
                (0, 0b01011) => s.wrapping_abs() as u64,
                (1, 0b01011) => s.wrapping_neg() as u64,
                _ => return ExecOutcome::Undefined,
            };
            cpu.st.v[rd] = res as u128;
            return ExecOutcome::Next;
        }
        return ExecOutcome::Undefined;
    }

    // Scalar 3-same: bit 21 == 1, bit 10 == 1
    if bit(word, 21) == 1 && bit(word, 10) == 1 {
        let rm = bits(word, 20, 16) as usize;
        let opcode = bits(word, 15, 11);
        let esize = 1usize << size;
        let all1 = elem_mask(esize);
        let a = get_elem(cpu.st.v[rn], esize, 0);
        let b = get_elem(cpu.st.v[rm], esize, 0);
        let sa = sext_elem(a, esize);
        let sb = sext_elem(b, esize);
        let res = match (u, opcode) {
            (0, 0b00001) => sat_signed((sa as i128) + (sb as i128), esize),
            (1, 0b00001) => sat_unsigned((a as i128) + (b as i128), esize),
            (0, 0b00101) => sat_signed((sa as i128) - (sb as i128), esize),
            (1, 0b00101) => sat_unsigned((a as i128) - (b as i128), esize),
            (0, 0b00110) => if sa > sb { all1 } else { 0 },
            (1, 0b00110) => if a > b { all1 } else { 0 },
            (0, 0b00111) => if sa >= sb { all1 } else { 0 },
            (1, 0b00111) => if a >= b { all1 } else { 0 },
            (0, 0b10000) => a.wrapping_add(b) & all1,
            (1, 0b10000) => a.wrapping_sub(b) & all1,
            (0, 0b10001) => if (a & b) != 0 { all1 } else { 0 },
            (1, 0b10001) => if a == b { all1 } else { 0 },
            _ => return ExecOutcome::Undefined,
        };
        cpu.st.v[rd] = res as u128;
        return ExecOutcome::Next;
    }

    ExecOutcome::Undefined
}
