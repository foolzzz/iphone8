use crate::cpu::{Cpu, ExecOutcome};
use crate::decode::{
    add_with_carry, bit, bits, crc32_step, decode_bit_masks, extend_reg, shift_reg, sign_extend,
};

pub(crate) fn exec_dp_imm(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let op0 = bits(word, 25, 23);
    match op0 {
        // PC-rel addressing: ADR / ADRP
        0b000 | 0b001 => {
            let op = bit(word, 31);
            let immlo = bits(word, 30, 29) as u64;
            let immhi = bits(word, 23, 5) as u64;
            let rd = bits(word, 4, 0) as usize;
            let imm21 = (immhi << 2) | immlo;
            let signed = sign_extend(imm21, 21);
            let res = if op == 0 {
                // ADR
                cpu.st.pc.wrapping_add(signed)
            } else {
                // ADRP
                (cpu.st.pc & !0xfff).wrapping_add(signed << 12)
            };
            cpu.st.write_x(rd, res);
            ExecOutcome::Next
        }

        // Add/subtract (immediate)
        0b010 => {
            let is64 = bit(word, 31) != 0;
            let is_sub = bit(word, 30) != 0;
            let set_flags = bit(word, 29) != 0;
            let sh = bit(word, 22);
            let imm12 = bits(word, 21, 10) as u64;
            let rn = bits(word, 9, 5) as usize;
            let rd = bits(word, 4, 0) as usize;

            let imm = if sh != 0 { imm12 << 12 } else { imm12 };
            let lhs = cpu.st.read_reg_sp(rn, is64);
            let (op2, cin) = if is_sub { (!imm, true) } else { (imm, false) };
            let (res, n, z, c, v) = add_with_carry(lhs, op2, cin, is64);
            if set_flags {
                cpu.st.set_nzcv(n, z, c, v);
                cpu.st.write_reg(rd, res, is64);
            } else {
                cpu.st.write_reg_sp(rd, res, is64);
            }
            ExecOutcome::Next
        }

        // Logical (immediate)
        0b100 => {
            let is64 = bit(word, 31) != 0;
            let opc = bits(word, 30, 29);
            let n_bit = bit(word, 22);
            let immr = bits(word, 21, 16);
            let imms = bits(word, 15, 10);
            let rn = bits(word, 9, 5) as usize;
            let rd = bits(word, 4, 0) as usize;
            let datasize = if is64 { 64 } else { 32 };

            let Some((imm, _)) = decode_bit_masks(n_bit, imms, immr, datasize, true) else {
                return ExecOutcome::Undefined;
            };
            let lhs = cpu.st.read_reg(rn, is64);
            let res = match opc {
                0b00 => lhs & imm, // AND
                0b01 => lhs | imm, // ORR
                0b10 => lhs ^ imm, // EOR
                0b11 => lhs & imm, // ANDS
                _ => unreachable!(),
            };
            if opc == 0b11 {
                let n = if is64 {
                    (res as i64) < 0
                } else {
                    (res as u32 as i32) < 0
                };
                let z = if is64 { res == 0 } else { (res as u32) == 0 };
                cpu.st.set_nzcv(n, z, false, false);
                cpu.st.write_reg(rd, res, is64);
            } else {
                cpu.st.write_reg_sp(rd, res, is64);
            }
            ExecOutcome::Next
        }

        // Move wide (immediate): MOVN / MOVZ / MOVK
        0b101 => {
            let is64 = bit(word, 31) != 0;
            let opc = bits(word, 30, 29);
            let hw = bits(word, 22, 21);
            let imm16 = bits(word, 20, 5) as u64;
            let rd = bits(word, 4, 0) as usize;

            if !is64 && hw >= 2 {
                return ExecOutcome::Undefined;
            }
            let pos = hw * 16;
            let res = match opc {
                0b00 => {
                    // MOVN
                    let shifted = imm16 << pos;
                    if is64 {
                        !shifted
                    } else {
                        (!(shifted as u32)) as u64
                    }
                }
                0b10 => {
                    // MOVZ
                    imm16 << pos
                }
                0b11 => {
                    // MOVK
                    let old = cpu.st.read_reg(rd, is64);
                    let cleared = old & !(0xffffu64 << pos);
                    cleared | (imm16 << pos)
                }
                _ => return ExecOutcome::Undefined,
            };
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        }

        // Bitfield: SBFM / BFM / UBFM
        0b110 => {
            let sf = bit(word, 31);
            let is64 = sf != 0;
            let opc = bits(word, 30, 29);
            let n_bit = bit(word, 22);
            let immr = bits(word, 21, 16);
            let imms = bits(word, 15, 10);
            let rn = bits(word, 9, 5) as usize;
            let rd = bits(word, 4, 0) as usize;

            if opc == 0b11 || n_bit != sf || (!is64 && (immr >= 32 || imms >= 32)) {
                return ExecOutcome::Undefined;
            }
            let datasize = if is64 { 64 } else { 32 };
            let Some((wmask, tmask)) = decode_bit_masks(n_bit, imms, immr, datasize, false) else {
                return ExecOutcome::Undefined;
            };
            let mask_all = if is64 { u64::MAX } else { 0xffff_ffffu64 };
            let src = cpu.st.read_reg(rn, is64);
            let rotated = shift_reg(src, 3, immr, is64);
            let res = match opc {
                0b00 => {
                    // SBFM
                    let bot = rotated & wmask;
                    let top = if ((src >> imms) & 1) != 0 {
                        mask_all
                    } else {
                        0
                    };
                    (top & !tmask) | (bot & tmask)
                }
                0b01 => {
                    // BFM
                    let dst = cpu.st.read_reg(rd, is64);
                    let bot = (dst & !wmask) | (rotated & wmask);
                    (dst & !tmask) | (bot & tmask)
                }
                0b10 => {
                    // UBFM
                    rotated & wmask & tmask
                }
                _ => unreachable!(),
            };
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        }

        // Extract: EXTR
        0b111 => {
            let sf = bit(word, 31);
            let is64 = sf != 0;
            let op21 = bits(word, 30, 29);
            let n_bit = bit(word, 22);
            let o0 = bit(word, 21);
            let rm = bits(word, 20, 16) as usize;
            let imms = bits(word, 15, 10);
            let rn = bits(word, 9, 5) as usize;
            let rd = bits(word, 4, 0) as usize;

            if op21 != 0 || o0 != 0 || n_bit != sf || (!is64 && imms >= 32) {
                return ExecOutcome::Undefined;
            }
            let rn_val = cpu.st.read_reg(rn, is64);
            let rm_val = cpu.st.read_reg(rm, is64);
            let res = if imms == 0 {
                rm_val
            } else if is64 {
                (rn_val << (64 - imms)) | (rm_val >> imms)
            } else {
                (((rn_val as u32) << (32 - imms)) | ((rm_val as u32) >> imms)) as u64
            };
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        }

        _ => ExecOutcome::Undefined,
    }
}

pub(crate) fn exec_dp_reg(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let op1 = bit(word, 28);
    let op2 = bits(word, 24, 21);

    if op1 == 0 {
        if bit(word, 24) == 0 {
            // Logical (shifted register)
            let is64 = bit(word, 31) != 0;
            let opc = bits(word, 30, 29);
            let shift = bits(word, 23, 22);
            let invert = bit(word, 21) != 0;
            let rm = bits(word, 20, 16) as usize;
            let imm6 = bits(word, 15, 10);
            let rn = bits(word, 9, 5) as usize;
            let rd = bits(word, 4, 0) as usize;

            if !is64 && imm6 >= 32 {
                return ExecOutcome::Undefined;
            }
            let lhs = cpu.st.read_reg(rn, is64);
            let mut rhs = shift_reg(cpu.st.read_reg(rm, is64), shift, imm6, is64);
            if invert {
                rhs = if is64 { !rhs } else { (!(rhs as u32)) as u64 };
            }
            let res = match opc {
                0b00 => lhs & rhs, // AND / BIC
                0b01 => lhs | rhs, // ORR / ORN
                0b10 => lhs ^ rhs, // EOR / EON
                0b11 => lhs & rhs, // ANDS / BICS
                _ => unreachable!(),
            };
            if opc == 0b11 {
                let n = if is64 {
                    (res as i64) < 0
                } else {
                    (res as u32 as i32) < 0
                };
                let z = if is64 { res == 0 } else { (res as u32) == 0 };
                cpu.st.set_nzcv(n, z, false, false);
            }
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        } else if bit(word, 21) == 0 {
            // Add/subtract (shifted register)
            let is64 = bit(word, 31) != 0;
            let is_sub = bit(word, 30) != 0;
            let set_flags = bit(word, 29) != 0;
            let shift = bits(word, 23, 22);
            let rm = bits(word, 20, 16) as usize;
            let imm6 = bits(word, 15, 10);
            let rn = bits(word, 9, 5) as usize;
            let rd = bits(word, 4, 0) as usize;

            if shift == 0b11 || (!is64 && imm6 >= 32) {
                return ExecOutcome::Undefined;
            }
            let lhs = cpu.st.read_reg(rn, is64);
            let rhs = shift_reg(cpu.st.read_reg(rm, is64), shift, imm6, is64);
            let (op2_val, cin) = if is_sub { (!rhs, true) } else { (rhs, false) };
            let (res, n, z, c, v) = add_with_carry(lhs, op2_val, cin, is64);
            if set_flags {
                cpu.st.set_nzcv(n, z, c, v);
            }
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        } else {
            // Add/subtract (extended register)
            let is64 = bit(word, 31) != 0;
            let is_sub = bit(word, 30) != 0;
            let set_flags = bit(word, 29) != 0;
            let opt = bits(word, 23, 22);
            let rm = bits(word, 20, 16) as usize;
            let option = bits(word, 15, 13);
            let imm3 = bits(word, 12, 10);
            let rn = bits(word, 9, 5) as usize;
            let rd = bits(word, 4, 0) as usize;

            if opt != 0 || imm3 > 4 {
                return ExecOutcome::Undefined;
            }
            let lhs = cpu.st.read_reg_sp(rn, is64);
            let rhs = extend_reg(cpu.st.read_x(rm), option, imm3, is64);
            let (op2_val, cin) = if is_sub { (!rhs, true) } else { (rhs, false) };
            let (res, n, z, c, v) = add_with_carry(lhs, op2_val, cin, is64);
            if set_flags {
                cpu.st.set_nzcv(n, z, c, v);
                cpu.st.write_reg(rd, res, is64);
            } else {
                cpu.st.write_reg_sp(rd, res, is64);
            }
            ExecOutcome::Next
        }
    } else {
        // op1 == 1
        if (op2 & 0b1000) != 0 {
            // Data-processing (3 source)
            return exec_dp_3src(cpu, word);
        }
        match op2 {
            // Add/subtract (with carry)
            0b0000 => {
                if bits(word, 15, 10) != 0 {
                    return ExecOutcome::Undefined;
                }
                let is64 = bit(word, 31) != 0;
                let is_sub = bit(word, 30) != 0;
                let set_flags = bit(word, 29) != 0;
                let rm = bits(word, 20, 16) as usize;
                let rn = bits(word, 9, 5) as usize;
                let rd = bits(word, 4, 0) as usize;

                let lhs = cpu.st.read_reg(rn, is64);
                let rhs = cpu.st.read_reg(rm, is64);
                let op2_val = if is_sub { !rhs } else { rhs };
                let (res, n, z, c, v) = add_with_carry(lhs, op2_val, cpu.st.flag_c(), is64);
                if set_flags {
                    cpu.st.set_nzcv(n, z, c, v);
                }
                cpu.st.write_reg(rd, res, is64);
                ExecOutcome::Next
            }

            // Conditional compare (register & immediate)
            0b0010 => {
                if bit(word, 29) != 1 || bit(word, 10) != 0 || bit(word, 4) != 0 {
                    return ExecOutcome::Undefined;
                }
                let is64 = bit(word, 31) != 0;
                let is_sub = bit(word, 30) != 0;
                let is_imm = bit(word, 11) != 0;
                let rm_or_imm5 = bits(word, 20, 16);
                let cond = bits(word, 15, 12);
                let rn = bits(word, 9, 5) as usize;
                let nzcv = bits(word, 3, 0);

                if cpu.st.cond_holds(cond) {
                    let lhs = cpu.st.read_reg(rn, is64);
                    let rhs = if is_imm {
                        rm_or_imm5 as u64
                    } else {
                        cpu.st.read_reg(rm_or_imm5 as usize, is64)
                    };
                    let (op2_val, cin) = if is_sub { (!rhs, true) } else { (rhs, false) };
                    let (_, n, z, c, v) = add_with_carry(lhs, op2_val, cin, is64);
                    cpu.st.set_nzcv(n, z, c, v);
                } else {
                    cpu.st.nzcv = nzcv << 28;
                }
                ExecOutcome::Next
            }

            // Conditional select: CSEL / CSINC / CSINV / CSNEG
            0b0100 => {
                if bit(word, 29) != 0 || bit(word, 11) != 0 {
                    return ExecOutcome::Undefined;
                }
                let is64 = bit(word, 31) != 0;
                let op = bit(word, 30);
                let rm = bits(word, 20, 16) as usize;
                let cond = bits(word, 15, 12);
                let o2 = bit(word, 10);
                let rn = bits(word, 9, 5) as usize;
                let rd = bits(word, 4, 0) as usize;

                let res = if cpu.st.cond_holds(cond) {
                    cpu.st.read_reg(rn, is64)
                } else {
                    let mut val = cpu.st.read_reg(rm, is64);
                    if op != 0 {
                        val = !val;
                    }
                    if o2 != 0 {
                        val = val.wrapping_add(1);
                    }
                    val
                };
                cpu.st.write_reg(rd, res, is64);
                ExecOutcome::Next
            }

            // Data-processing (1 source & 2 source)
            0b0110 => {
                if bit(word, 29) != 0 {
                    return ExecOutcome::Undefined;
                }
                if bit(word, 30) == 0 {
                    exec_dp_2src(cpu, word)
                } else {
                    exec_dp_1src(cpu, word)
                }
            }

            _ => ExecOutcome::Undefined,
        }
    }
}

fn exec_dp_1src(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let is64 = bit(word, 31) != 0;
    let opcode2 = bits(word, 20, 16);
    let opcode = bits(word, 15, 10);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    if opcode2 != 0 {
        return ExecOutcome::Undefined;
    }

    let src = cpu.st.read_reg(rn, is64);
    let res = match opcode {
        // RBIT
        0b000000 => {
            if is64 {
                src.reverse_bits()
            } else {
                (src as u32).reverse_bits() as u64
            }
        }
        // REV16
        0b000001 => {
            let mut out = 0u64;
            let count = if is64 { 4 } else { 2 };
            for i in 0..count {
                let h = ((src >> (i * 16)) & 0xffff) as u16;
                out |= (h.swap_bytes() as u64) << (i * 16);
            }
            out
        }
        // REV32 (is64) / REV (32-bit)
        0b000010 => {
            if is64 {
                let lo = (src as u32).swap_bytes() as u64;
                let hi = ((src >> 32) as u32).swap_bytes() as u64;
                lo | (hi << 32)
            } else {
                (src as u32).swap_bytes() as u64
            }
        }
        // REV (64-bit)
        0b000011 => {
            if !is64 {
                return ExecOutcome::Undefined;
            }
            src.swap_bytes()
        }
        // CLZ
        0b000100 => {
            if is64 {
                src.leading_zeros() as u64
            } else {
                (src as u32).leading_zeros() as u64
            }
        }
        // CLS
        0b000101 => {
            if is64 {
                ((src ^ (src << 1)) | 1).leading_zeros() as u64
            } else {
                let v = src as u32;
                ((v ^ (v << 1)) | 1).leading_zeros() as u64
            }
        }
        _ => return ExecOutcome::Undefined,
    };
    cpu.st.write_reg(rd, res, is64);
    ExecOutcome::Next
}

fn exec_dp_2src(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let is64 = bit(word, 31) != 0;
    let rm = bits(word, 20, 16) as usize;
    let opcode = bits(word, 15, 10);
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    match opcode {
        // UDIV
        0b000010 => {
            let lhs = cpu.st.read_reg(rn, is64);
            let rhs = cpu.st.read_reg(rm, is64);
            let res = if rhs == 0 { 0 } else { lhs / rhs };
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        }
        // SDIV
        0b000011 => {
            if is64 {
                let lhs = cpu.st.read_x(rn) as i64;
                let rhs = cpu.st.read_x(rm) as i64;
                let res = if rhs == 0 {
                    0
                } else {
                    lhs.wrapping_div(rhs) as u64
                };
                cpu.st.write_x(rd, res);
            } else {
                let lhs = cpu.st.read_w(rn) as i32;
                let rhs = cpu.st.read_w(rm) as i32;
                let res = if rhs == 0 {
                    0
                } else {
                    lhs.wrapping_div(rhs) as u32
                };
                cpu.st.write_w(rd, res);
            }
            ExecOutcome::Next
        }
        // LSLV / LSRV / ASRV / RORV
        0b001000..=0b001011 => {
            let shift_type = opcode - 0b001000;
            let lhs = cpu.st.read_reg(rn, is64);
            let amt = cpu.st.read_reg(rm, is64) as u32;
            let res = shift_reg(lhs, shift_type, amt, is64);
            cpu.st.write_reg(rd, res, is64);
            ExecOutcome::Next
        }
        // CRC32B/H/W/X and CRC32CB/CH/CW/CX
        0b010000..=0b010111 => {
            let castagnoli = (opcode & 0b100) != 0;
            let sz = opcode & 0b11;
            if (sz == 3) != is64 {
                return ExecOutcome::Undefined;
            }
            let acc = cpu.st.read_w(rn);
            let val = if sz == 3 {
                cpu.st.read_x(rm)
            } else {
                cpu.st.read_w(rm) as u64
            };
            let bytes = 1usize << sz;
            let res = crc32_step(acc, val, bytes, castagnoli);
            cpu.st.write_w(rd, res);
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}

fn exec_dp_3src(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let is64 = bit(word, 31) != 0;
    let op54 = bits(word, 30, 29);
    let op31 = bits(word, 23, 21);
    let rm = bits(word, 20, 16) as usize;
    let o0 = bit(word, 15);
    let ra = bits(word, 14, 10) as usize;
    let rn = bits(word, 9, 5) as usize;
    let rd = bits(word, 4, 0) as usize;

    if op54 != 0 {
        return ExecOutcome::Undefined;
    }

    match (is64, op31, o0) {
        // MADD / MSUB
        (_, 0b000, 0) => {
            let a = cpu.st.read_reg(ra, is64);
            let n = cpu.st.read_reg(rn, is64);
            let m = cpu.st.read_reg(rm, is64);
            cpu.st.write_reg(rd, a.wrapping_add(n.wrapping_mul(m)), is64);
            ExecOutcome::Next
        }
        (_, 0b000, 1) => {
            let a = cpu.st.read_reg(ra, is64);
            let n = cpu.st.read_reg(rn, is64);
            let m = cpu.st.read_reg(rm, is64);
            cpu.st.write_reg(rd, a.wrapping_sub(n.wrapping_mul(m)), is64);
            ExecOutcome::Next
        }
        // SMADDL / SMSUBL
        (true, 0b001, 0) => {
            let a = cpu.st.read_x(ra) as i64;
            let n = cpu.st.read_w(rn) as i32 as i64;
            let m = cpu.st.read_w(rm) as i32 as i64;
            cpu.st.write_x(rd, a.wrapping_add(n.wrapping_mul(m)) as u64);
            ExecOutcome::Next
        }
        (true, 0b001, 1) => {
            let a = cpu.st.read_x(ra) as i64;
            let n = cpu.st.read_w(rn) as i32 as i64;
            let m = cpu.st.read_w(rm) as i32 as i64;
            cpu.st.write_x(rd, a.wrapping_sub(n.wrapping_mul(m)) as u64);
            ExecOutcome::Next
        }
        // SMULH
        (true, 0b010, 0) => {
            let n = cpu.st.read_x(rn) as i64 as i128;
            let m = cpu.st.read_x(rm) as i64 as i128;
            let hi = (n.wrapping_mul(m) >> 64) as u64;
            cpu.st.write_x(rd, hi);
            ExecOutcome::Next
        }
        // UMADDL / UMSUBL
        (true, 0b101, 0) => {
            let a = cpu.st.read_x(ra);
            let n = cpu.st.read_w(rn) as u64;
            let m = cpu.st.read_w(rm) as u64;
            cpu.st.write_x(rd, a.wrapping_add(n.wrapping_mul(m)));
            ExecOutcome::Next
        }
        (true, 0b101, 1) => {
            let a = cpu.st.read_x(ra);
            let n = cpu.st.read_w(rn) as u64;
            let m = cpu.st.read_w(rm) as u64;
            cpu.st.write_x(rd, a.wrapping_sub(n.wrapping_mul(m)));
            ExecOutcome::Next
        }
        // UMULH
        (true, 0b110, 0) => {
            let n = cpu.st.read_x(rn) as u128;
            let m = cpu.st.read_x(rm) as u128;
            let hi = (n.wrapping_mul(m) >> 64) as u64;
            cpu.st.write_x(rd, hi);
            ExecOutcome::Next
        }
        _ => ExecOutcome::Undefined,
    }
}
