use crate::cpu::{Cpu, ExecOutcome};
use crate::decode::{
    bit, bits, f16_to_f32, f16_to_f64, f32_to_f16, f64_to_f16, vfp_expand_imm32, vfp_expand_imm64,
};

#[inline]
pub(crate) fn fmax32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0f32
        } else {
            -0.0f32
        }
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
pub(crate) fn fmin32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0f32
        } else {
            0.0f32
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline]
pub(crate) fn fmaxnm32(a: f32, b: f32) -> f32 {
    if a.is_nan() && !b.is_nan() {
        b
    } else if b.is_nan() && !a.is_nan() {
        a
    } else {
        fmax32(a, b)
    }
}

#[inline]
pub(crate) fn fminnm32(a: f32, b: f32) -> f32 {
    if a.is_nan() && !b.is_nan() {
        b
    } else if b.is_nan() && !a.is_nan() {
        a
    } else {
        fmin32(a, b)
    }
}

#[inline]
pub(crate) fn fmax64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0f64
        } else {
            -0.0f64
        }
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
pub(crate) fn fmin64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0f64
        } else {
            0.0f64
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline]
pub(crate) fn fmaxnm64(a: f64, b: f64) -> f64 {
    if a.is_nan() && !b.is_nan() {
        b
    } else if b.is_nan() && !a.is_nan() {
        a
    } else {
        fmax64(a, b)
    }
}

#[inline]
pub(crate) fn fminnm64(a: f64, b: f64) -> f64 {
    if a.is_nan() && !b.is_nan() {
        b
    } else if b.is_nan() && !a.is_nan() {
        a
    } else {
        fmin64(a, b)
    }
}

#[inline]
pub(crate) fn round_f64(val: f64, mode: u32) -> f64 {
    match mode {
        0 => val.round_ties_even(), // N (nearest ties to even)
        1 => val.ceil(),            // P (+inf)
        2 => val.floor(),           // M (-inf)
        3 => val.trunc(),           // Z (toward zero)
        4 => val.round(),           // A (nearest ties away from zero)
        _ => val.round_ties_even(),
    }
}

#[inline]
pub(crate) fn round_f32(val: f32, mode: u32) -> f32 {
    match mode {
        0 => val.round_ties_even(),
        1 => val.ceil(),
        2 => val.floor(),
        3 => val.trunc(),
        4 => val.round(),
        _ => val.round_ties_even(),
    }
}

#[inline]
pub(crate) fn f64_to_int(val: f64, unsigned: bool, is64: bool, round_mode: u32) -> u64 {
    if val.is_nan() {
        return 0;
    }
    let r = round_f64(val, round_mode);
    match (unsigned, is64) {
        (false, false) => (r as i32) as u32 as u64,
        (false, true) => (r as i64) as u64,
        (true, false) => (r as u32) as u64,
        (true, true) => r as u64,
    }
}

#[inline]
pub(crate) fn f32_to_int(val: f32, unsigned: bool, is64: bool, round_mode: u32) -> u64 {
    if val.is_nan() {
        return 0;
    }
    let r = round_f32(val, round_mode);
    match (unsigned, is64) {
        (false, false) => (r as i32) as u32 as u64,
        (false, true) => (r as i64) as u64,
        (true, false) => (r as u32) as u64,
        (true, true) => r as u64,
    }
}

fn fp_cmp_flags(cpu: &mut Cpu, a: f64, b: f64) {
    if a.is_nan() || b.is_nan() {
        cpu.st.set_nzcv(false, false, true, true);
    } else if a == b {
        cpu.st.set_nzcv(false, true, true, false);
    } else if a < b {
        cpu.st.set_nzcv(true, false, false, false);
    } else {
        cpu.st.set_nzcv(false, false, true, false);
    }
}

pub(crate) fn exec_scalar_fp(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let b24 = bit(word, 24);
    if b24 == 1 {
        return exec_fp_3src(cpu, word);
    }

    if bit(word, 29) != 0 {
        return ExecOutcome::Undefined;
    }

    if bit(word, 21) == 0 {
        return exec_fp_fixed_conv(cpu, word);
    }

    // bit 24 == 0, bit 21 == 1
    let op11_10 = bits(word, 11, 10);
    match op11_10 {
        0b01 => exec_fp_ccmp(cpu, word),
        0b10 => exec_fp_2src(cpu, word),
        0b11 => exec_fp_csel(cpu, word),
        0b00 => {
            if bits(word, 15, 10) == 0b000000 {
                exec_fp_int_conv(cpu, word)
            } else if bit(word, 31) != 0 {
                ExecOutcome::Undefined
            } else if bits(word, 12, 10) == 0b100 && bits(word, 9, 5) == 0 {
                exec_fp_imm(cpu, word)
            } else if bits(word, 14, 10) == 0b10000 {
                exec_fp_1src(cpu, word)
            } else if bits(word, 15, 10) == 0b001000 {
                exec_fp_cmp(cpu, word)
            } else {
                ExecOutcome::Undefined
            }
        }
        _ => unreachable!(),
    }
}

fn exec_fp_3src(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bit(word, 31) != 0 || bit(word, 29) != 0 {
        return ExecOutcome::Undefined;
    }
    let ftype = bits(word, 23, 22);
    let o1 = bit(word, 21);
    let rm = bits(word, 20, 16) as usize;
    let o0 = bit(word, 15);
    let ra = bits(word, 14, 10) as usize;
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    match ftype {
        0b00 => {
            let mut a = cpu.st.read_s(ra);
            let mut n = cpu.st.read_s(rn);
            let m = cpu.st.read_s(rm);
            if o1 != 0 {
                a = -a;
            }
            if (o0 ^ o1) != 0 {
                n = -n;
            }
            cpu.st.write_s(rd, n.mul_add(m, a));
            ExecOutcome::Next
        }
        0b01 => {
            let mut a = cpu.st.read_d(ra);
            let mut n = cpu.st.read_d(rn);
            let m = cpu.st.read_d(rm);
            if o1 != 0 {
                a = -a;
            }
            if (o0 ^ o1) != 0 {
                n = -n;
            }
            cpu.st.write_d(rd, n.mul_add(m, a));
            ExecOutcome::Next
        }
        0b11 => {
            let mut a = f16_to_f32(cpu.st.v[ra] as u16);
            let mut n = f16_to_f32(cpu.st.v[rn] as u16);
            let m = f16_to_f32(cpu.st.v[rm] as u16);
            if o1 != 0 {
                a = -a;
            }
            if (o0 ^ o1) != 0 {
                n = -n;
            }
            cpu.st.v[rd] = f32_to_f16(n.mul_add(m, a)) as u128;
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_fp_fixed_conv(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let is64 = bit(word, 31) != 0;
    let ftype = bits(word, 23, 22);
    let rmode = bits(word, 20, 19);
    let opcode = bits(word, 18, 16);
    let scale = 64 - bits(word, 15, 10) as i32;
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    match (rmode, opcode) {
        (0b00, 0b010) | (0b00, 0b011) => {
            // SCVTF / UCVTF (fixed-point)
            let unsigned = opcode == 0b011;
            let raw = cpu.st.read_reg(rn, is64);
            let fval: f64 = match (unsigned, is64) {
                (false, false) => (raw as u32 as i32) as f64,
                (false, true) => (raw as i64) as f64,
                (true, false) => (raw as u32) as f64,
                (true, true) => raw as f64,
            };
            let scaled = fval * 2.0_f64.powi(-scale);
            match ftype {
                0b00 => cpu.st.write_s(rd, scaled as f32),
                0b01 => cpu.st.write_d(rd, scaled),
                0b11 => cpu.st.v[rd] = f64_to_f16(scaled) as u128,
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        (0b11, 0b000) | (0b11, 0b001) => {
            // FCVTZS / FCVTZU (fixed-point)
            let unsigned = opcode == 0b001;
            let fval: f64 = match ftype {
                0b00 => cpu.st.read_s(rn) as f64,
                0b01 => cpu.st.read_d(rn),
                0b11 => f16_to_f64(cpu.st.v[rn] as u16),
                _ => return ExecOutcome::Undefined,
            };
            let scaled = fval * 2.0_f64.powi(scale);
            let res = f64_to_int(scaled, unsigned, is64, 3);
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_fp_int_conv(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let is64 = bit(word, 31) != 0;
    let ftype = bits(word, 23, 22);
    let rmode = bits(word, 20, 19);
    let opcode = bits(word, 18, 16);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    match (rmode, opcode) {
        // FMOV (general) FP -> GPR
        (0b00, 0b110) => {
            match (ftype, is64) {
                (0b00, false) => cpu.st.write_w(rd, cpu.st.v[rn] as u32),
                (0b01, true) => cpu.st.write_x(rd, cpu.st.v[rn] as u64),
                (0b11, _) => cpu.st.write_reg(rd, (cpu.st.v[rn] as u16) as u64, is64),
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FMOV (general) GPR -> FP
        (0b00, 0b111) => {
            match (ftype, is64) {
                (0b00, false) => cpu.st.v[rd] = cpu.st.read_w(rn) as u128,
                (0b01, true) => cpu.st.v[rd] = cpu.st.read_x(rn) as u128,
                (0b11, _) => cpu.st.v[rd] = (cpu.st.read_reg(rn, is64) as u16) as u128,
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FMOV Xd, Vn.D[1]
        (0b01, 0b110) if is64 && ftype == 0b10 => {
            cpu.st.write_x(rd, (cpu.st.v[rn] >> 64) as u64);
            ExecOutcome::Next
        }
        // FMOV Vd.D[1], Xn (preserves low 64 bits of Vd!)
        (0b01, 0b111) if is64 && ftype == 0b10 => {
            let lo = cpu.st.v[rd] & (u64::MAX as u128);
            let hi = (cpu.st.read_x(rn) as u128) << 64;
            cpu.st.v[rd] = lo | hi;
            ExecOutcome::Next
        }
        // SCVTF / UCVTF (integer -> FP)
        (0b00, 0b010) | (0b00, 0b011) => {
            let unsigned = opcode == 0b011;
            let raw = cpu.st.read_reg(rn, is64);
            match ftype {
                0b00 => {
                    let f = match (unsigned, is64) {
                        (false, false) => (raw as u32 as i32) as f32,
                        (false, true) => (raw as i64) as f32,
                        (true, false) => (raw as u32) as f32,
                        (true, true) => raw as f32,
                    };
                    cpu.st.write_s(rd, f);
                }
                0b01 => {
                    let f = match (unsigned, is64) {
                        (false, false) => (raw as u32 as i32) as f64,
                        (false, true) => (raw as i64) as f64,
                        (true, false) => (raw as u32) as f64,
                        (true, true) => raw as f64,
                    };
                    cpu.st.write_d(rd, f);
                }
                0b11 => {
                    let f = match (unsigned, is64) {
                        (false, false) => (raw as u32 as i32) as f64,
                        (false, true) => (raw as i64) as f64,
                        (true, false) => (raw as u32) as f64,
                        (true, true) => raw as f64,
                    };
                    cpu.st.v[rd] = f64_to_f16(f) as u128;
                }
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FCVT{N,P,M,Z,A}{S,U}
        (0b00, 0b000)
        | (0b00, 0b001)
        | (0b00, 0b100)
        | (0b00, 0b101)
        | (0b01, 0b000)
        | (0b01, 0b001)
        | (0b10, 0b000)
        | (0b10, 0b001)
        | (0b11, 0b000)
        | (0b11, 0b001) => {
            let unsigned = (opcode & 1) != 0;
            let round_mode = if (opcode & 0b100) != 0 {
                4 // A (ties away)
            } else {
                rmode // 0=N, 1=P, 2=M, 3=Z
            };
            let res = match ftype {
                0b00 => f32_to_int(cpu.st.read_s(rn), unsigned, is64, round_mode),
                0b01 => f64_to_int(cpu.st.read_d(rn), unsigned, is64, round_mode),
                0b11 => f32_to_int(f16_to_f32(cpu.st.v[rn] as u16), unsigned, is64, round_mode),
                _ => return ExecOutcome::Undefined,
            };
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        }
        // FJCVTZS (ARMv8.3 JavaScript convert double -> i32)
        (0b11, 0b110) if !is64 && ftype == 0b01 => {
            let d = cpu.st.read_d(rn);
            let (res, exact) = if !d.is_finite() {
                (0u32, false)
            } else {
                let t = d.trunc();
                let r = t.rem_euclid(4294967296.0) as u32;
                let exact = t == d && (r as i32 as f64) == d && !(d == 0.0 && d.is_sign_negative());
                (r, exact)
            };
            cpu.st.write_w(rd, res);
            cpu.st.set_nzcv(false, exact, false, false);
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_fp_1src(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let ftype = bits(word, 23, 22);
    let opcode = bits(word, 20, 15);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    match opcode {
        // FMOV (register)
        0b000000 => {
            match ftype {
                0b00 => cpu.st.v[rd] = (cpu.st.v[rn] as u32) as u128,
                0b01 => cpu.st.v[rd] = (cpu.st.v[rn] as u64) as u128,
                0b11 => cpu.st.v[rd] = (cpu.st.v[rn] as u16) as u128,
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FABS
        0b000001 => {
            match ftype {
                0b00 => cpu.st.v[rd] = ((cpu.st.v[rn] as u32) & 0x7fff_ffff) as u128,
                0b01 => cpu.st.v[rd] = ((cpu.st.v[rn] as u64) & 0x7fff_ffff_ffff_ffff) as u128,
                0b11 => cpu.st.v[rd] = ((cpu.st.v[rn] as u16) & 0x7fff) as u128,
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FNEG
        0b000010 => {
            match ftype {
                0b00 => cpu.st.v[rd] = ((cpu.st.v[rn] as u32) ^ 0x8000_0000) as u128,
                0b01 => cpu.st.v[rd] = ((cpu.st.v[rn] as u64) ^ 0x8000_0000_0000_0000) as u128,
                0b11 => cpu.st.v[rd] = ((cpu.st.v[rn] as u16) ^ 0x8000) as u128,
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FSQRT
        0b000011 => {
            match ftype {
                0b00 => cpu.st.write_s(rd, cpu.st.read_s(rn).sqrt()),
                0b01 => cpu.st.write_d(rd, cpu.st.read_d(rn).sqrt()),
                0b11 => cpu.st.v[rd] = f32_to_f16(f16_to_f32(cpu.st.v[rn] as u16).sqrt()) as u128,
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FCVT to S (000100), to D (000101), to H (000111)
        0b000100 => {
            match ftype {
                0b01 => cpu.st.write_s(rd, cpu.st.read_d(rn) as f32),
                0b11 => cpu.st.write_s(rd, f16_to_f32(cpu.st.v[rn] as u16)),
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        0b000101 => {
            match ftype {
                0b00 => cpu.st.write_d(rd, cpu.st.read_s(rn) as f64),
                0b11 => cpu.st.write_d(rd, f16_to_f64(cpu.st.v[rn] as u16)),
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        0b000111 => {
            match ftype {
                0b00 => cpu.st.v[rd] = f32_to_f16(cpu.st.read_s(rn)) as u128,
                0b01 => cpu.st.v[rd] = f64_to_f16(cpu.st.read_d(rn)) as u128,
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        // FRINTN(001000), FRINTP(001001), FRINTM(001010), FRINTZ(001011), FRINTA(001100), FRINTX(001110), FRINTI(001111)
        0b001000 | 0b001001 | 0b001010 | 0b001011 | 0b001100 | 0b001110 | 0b001111 => {
            let mode = match opcode {
                0b001000 => 0,
                0b001001 => 1,
                0b001010 => 2,
                0b001011 => 3,
                0b001100 => 4,
                _ => (cpu.st.fpcr >> 22) & 3, // FPCR RMode
            };
            match ftype {
                0b00 => cpu.st.write_s(rd, round_f32(cpu.st.read_s(rn), mode)),
                0b01 => cpu.st.write_d(rd, round_f64(cpu.st.read_d(rn), mode)),
                0b11 => {
                    let f = round_f32(f16_to_f32(cpu.st.v[rn] as u16), mode);
                    cpu.st.v[rd] = f32_to_f16(f) as u128;
                }
                _ => return ExecOutcome::Undefined,
            }
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_fp_cmp(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bits(word, 2, 0) != 0 {
        return ExecOutcome::Undefined;
    }
    let ftype = bits(word, 23, 22);
    let rm = bits(word, 20, 16) as usize;
    let rn = bits(word, 9, 5) as usize;
    let cmp_zero = bit(word, 3) != 0;

    let (a, b) = match ftype {
        0b00 => (
            cpu.st.read_s(rn) as f64,
            if cmp_zero { 0.0 } else { cpu.st.read_s(rm) as f64 },
        ),
        0b01 => (
            cpu.st.read_d(rn),
            if cmp_zero { 0.0 } else { cpu.st.read_d(rm) },
        ),
        0b11 => (
            f16_to_f64(cpu.st.v[rn] as u16),
            if cmp_zero {
                0.0
            } else {
                f16_to_f64(cpu.st.v[rm] as u16)
            },
        ),
        _ => return ExecOutcome::Undefined,
    };
    fp_cmp_flags(cpu, a, b);
    ExecOutcome::Next
}

fn exec_fp_ccmp(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bit(word, 31) != 0 {
        return ExecOutcome::Undefined;
    }
    let ftype = bits(word, 23, 22);
    let rm = bits(word, 20, 16) as usize;
    let cond = bits(word, 15, 12);
    let rn = bits(word, 9, 5) as usize;
    let nzcv = bits(word, 3, 0);

    if cpu.st.cond_holds(cond) {
        let (a, b) = match ftype {
            0b00 => (cpu.st.read_s(rn) as f64, cpu.st.read_s(rm) as f64),
            0b01 => (cpu.st.read_d(rn), cpu.st.read_d(rm)),
            0b11 => (
                f16_to_f64(cpu.st.v[rn] as u16),
                f16_to_f64(cpu.st.v[rm] as u16),
            ),
            _ => return ExecOutcome::Undefined,
        };
        fp_cmp_flags(cpu, a, b);
    } else {
        cpu.st.nzcv = nzcv << 28;
    }
    ExecOutcome::Next
}

fn exec_fp_imm(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let ftype = bits(word, 23, 22);
    let imm8 = bits(word, 20, 13);
    let rd = bits(word, 4, 0) as usize;

    match ftype {
        0b00 => cpu.st.write_s(rd, vfp_expand_imm32(imm8)),
        0b01 => cpu.st.write_d(rd, vfp_expand_imm64(imm8)),
        0b11 => cpu.st.v[rd] = f32_to_f16(vfp_expand_imm32(imm8)) as u128,
        _ => return ExecOutcome::Undefined,
    }
    ExecOutcome::Next
}

fn exec_fp_2src(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bit(word, 31) != 0 {
        return ExecOutcome::Undefined;
    }
    let ftype = bits(word, 23, 22);
    let rm = bits(word, 20, 16) as usize;
    let opcode = bits(word, 15, 12);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    match ftype {
        0b00 => {
            let a = cpu.st.read_s(rn);
            let b = cpu.st.read_s(rm);
            let res = match opcode {
                0b0000 => a * b,
                0b0001 => a / b,
                0b0010 => a + b,
                0b0011 => a - b,
                0b0100 => fmax32(a, b),
                0b0101 => fmin32(a, b),
                0b0110 => fmaxnm32(a, b),
                0b0111 => fminnm32(a, b),
                0b1000 => -(a * b),
                _ => return ExecOutcome::Undefined,
            };
            cpu.st.write_s(rd, res);
            ExecOutcome::Next
        }
        0b01 => {
            let a = cpu.st.read_d(rn);
            let b = cpu.st.read_d(rm);
            let res = match opcode {
                0b0000 => a * b,
                0b0001 => a / b,
                0b0010 => a + b,
                0b0011 => a - b,
                0b0100 => fmax64(a, b),
                0b0101 => fmin64(a, b),
                0b0110 => fmaxnm64(a, b),
                0b0111 => fminnm64(a, b),
                0b1000 => -(a * b),
                _ => return ExecOutcome::Undefined,
            };
            cpu.st.write_d(rd, res);
            ExecOutcome::Next
        }
        0b11 => {
            let a = f16_to_f32(cpu.st.v[rn] as u16);
            let b = f16_to_f32(cpu.st.v[rm] as u16);
            let res = match opcode {
                0b0000 => a * b,
                0b0001 => a / b,
                0b0010 => a + b,
                0b0011 => a - b,
                0b0100 => fmax32(a, b),
                0b0101 => fmin32(a, b),
                0b0110 => fmaxnm32(a, b),
                0b0111 => fminnm32(a, b),
                0b1000 => -(a * b),
                _ => return ExecOutcome::Undefined,
            };
            cpu.st.v[rd] = f32_to_f16(res) as u128;
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_fp_csel(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bit(word, 31) != 0 {
        return ExecOutcome::Undefined;
    }
    let ftype = bits(word, 23, 22);
    let rm = bits(word, 20, 16) as usize;
    let cond = bits(word, 15, 12);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;
    let src = if cpu.st.cond_holds(cond) { rn } else { rm };
    match ftype {
        0b00 => cpu.st.v[rd] = (cpu.st.v[src] as u32) as u128,
        0b01 => cpu.st.v[rd] = (cpu.st.v[src] as u64) as u128,
        0b11 => cpu.st.v[rd] = (cpu.st.v[src] as u16) as u128,
        _ => return ExecOutcome::Undefined,
    }
    ExecOutcome::Next
}
