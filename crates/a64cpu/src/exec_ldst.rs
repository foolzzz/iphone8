use crate::cpu::{Cpu, ExecOutcome};
use crate::decode::{bit, bits, extend_reg, sign_extend};
use crate::mem::Fault;

pub(crate) fn exec_ldst(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let op29_24 = bits(word, 29, 24);

    // 1. Advanced SIMD load/store multiple structures: bits [31]=0, [29:24]=001100
    if bit(word, 31) == 0 && op29_24 == 0b001100 {
        return exec_simd_ldst_multi(cpu, word);
    }
    // 2. Advanced SIMD load/store single structure: bits [31]=0, [29:24]=001101
    if bit(word, 31) == 0 && op29_24 == 0b001101 {
        return exec_simd_ldst_single(cpu, word);
    }
    // 3. Load/store exclusive, ordered (LDAR/STLR), CAS, CASP: bits [29:24]=001000
    if op29_24 == 0b001000 {
        return exec_ldst_excl_cas(cpu, word);
    }
    // 4. Load register (literal): bits [29:27]=011, [25:24]=00
    if bits(word, 29, 27) == 0b011 && bits(word, 25, 24) == 0b00 {
        return exec_ldr_literal(cpu, word);
    }
    // 5. Load/store register pair (LDNP/STNP/LDP/STP/LDPSW): bits [29:27]=101, [25]=0
    if bits(word, 29, 27) == 0b101 && bit(word, 25) == 0 {
        return exec_ldst_pair(cpu, word);
    }
    // 6. Load/store single register & LSE atomics: bits [29:27]=111, [25]=0
    if bits(word, 29, 27) == 0b111 && bit(word, 25) == 0 {
        return exec_ldst_single(cpu, word);
    }

    ExecOutcome::Undefined
}

fn read_sized(cpu: &mut Cpu, addr: u64, size_log2: u32) -> Result<u64, Fault> {
    match size_log2 {
        0 => cpu.mem.read8(addr).map(|v| v as u64),
        1 => cpu.mem.read16(addr).map(|v| v as u64),
        2 => cpu.mem.read32(addr).map(|v| v as u64),
        3 => cpu.mem.read64(addr),
        _ => unreachable!(),
    }
}

fn write_sized(cpu: &mut Cpu, addr: u64, size_log2: u32, val: u64) -> Result<(), Fault> {
    match size_log2 {
        0 => cpu.mem.write8(addr, val as u8),
        1 => cpu.mem.write16(addr, val as u16),
        2 => cpu.mem.write32(addr, val as u32),
        3 => cpu.mem.write64(addr, val),
        _ => unreachable!(),
    }
}

fn exec_ldst_excl_cas(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let size = bits(word, 31, 30);
    let o2 = bit(word, 23);
    let l = bit(word, 22);
    let o1 = bit(word, 21);
    let rs = bits(word, 20, 16) as usize;
    let o0 = bit(word, 15);
    let rt2 = bits(word, 14, 10) as usize;
    let rn = bits(word, 9, 5) as usize;
    let rt = bits(word, 4, 0) as usize;

    let addr = cpu.st.read_x_sp(rn);

    match (o2, o1) {
        // Exclusive single: LDXR/LDAXR/STXR/STLXR
        (0, 0) => {
            if l == 1 {
                let val = match read_sized(cpu, addr, size) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.excl_granule = Some(addr >> 6);
                cpu.st.write_reg(rt, val, size == 3);
                ExecOutcome::Next
            } else {
                let ok = cpu.excl_granule == Some(addr >> 6);
                cpu.excl_granule = None;
                if ok {
                    let val = cpu.st.read_x(rt);
                    if let Err(f) = write_sized(cpu, addr, size, val) {
                        return ExecOutcome::Fault(f);
                    }
                    cpu.st.write_w(rs, 0);
                } else {
                    cpu.st.write_w(rs, 1);
                }
                ExecOutcome::Next
            }
        }

        // Exclusive pair (bit 31 == 1) OR Compare-and-Swap Pair (bit 31 == 0)
        (0, 1) => {
            let is64 = bit(word, 30) != 0;
            let esize = if is64 { 8u64 } else { 4u64 };
            let slog = if is64 { 3u32 } else { 2u32 };

            if bit(word, 31) == 1 {
                // LDXP/LDAXP/STXP/STLXP
                if l == 1 {
                    let v1 = match read_sized(cpu, addr, slog) {
                        Ok(v) => v,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    let v2 = match read_sized(cpu, addr.wrapping_add(esize), slog) {
                        Ok(v) => v,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    cpu.excl_granule = Some(addr >> 6);
                    cpu.st.write_reg(rt, v1, is64);
                    cpu.st.write_reg(rt2, v2, is64);
                    ExecOutcome::Next
                } else {
                    let ok = cpu.excl_granule == Some(addr >> 6);
                    cpu.excl_granule = None;
                    if ok {
                        let v1 = cpu.st.read_reg(rt, is64);
                        let v2 = cpu.st.read_reg(rt2, is64);
                        if let Err(f) = write_sized(cpu, addr, slog, v1) {
                            return ExecOutcome::Fault(f);
                        }
                        if let Err(f) = write_sized(cpu, addr.wrapping_add(esize), slog, v2) {
                            return ExecOutcome::Fault(f);
                        }
                        cpu.st.write_w(rs, 0);
                    } else {
                        cpu.st.write_w(rs, 1);
                    }
                    ExecOutcome::Next
                }
            } else {
                // CASP / CASPA / CASPL / CASPAL
                if rt2 != 31 || (rs & 1) != 0 || (rt & 1) != 0 {
                    return ExecOutcome::Undefined;
                }
                let cmp1 = cpu.st.read_reg(rs, is64);
                let cmp2 = cpu.st.read_reg(rs + 1, is64);
                let new1 = cpu.st.read_reg(rt, is64);
                let new2 = cpu.st.read_reg(rt + 1, is64);
                let old1 = match read_sized(cpu, addr, slog) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                let old2 = match read_sized(cpu, addr.wrapping_add(esize), slog) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                if old1 == cmp1 && old2 == cmp2 {
                    if let Err(f) = write_sized(cpu, addr, slog, new1) {
                        return ExecOutcome::Fault(f);
                    }
                    if let Err(f) = write_sized(cpu, addr.wrapping_add(esize), slog, new2) {
                        return ExecOutcome::Fault(f);
                    }
                }
                cpu.st.write_reg(rs, old1, is64);
                cpu.st.write_reg(rs + 1, old2, is64);
                ExecOutcome::Next
            }
        }

        // Load-acquire / Store-release (LDAR/STLR/LDLAR/STLLR)
        (1, 0) => {
            let _ = o0;
            if l == 1 {
                let val = match read_sized(cpu, addr, size) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.st.write_reg(rt, val, size == 3);
                ExecOutcome::Next
            } else {
                let val = cpu.st.read_x(rt);
                if let Err(f) = write_sized(cpu, addr, size, val) {
                    return ExecOutcome::Fault(f);
                }
                ExecOutcome::Next
            }
        }

        // Compare-and-Swap: CAS / CASA / CASL / CASAL
        (1, 1) => {
            if rt2 != 31 {
                return ExecOutcome::Undefined;
            }
            let mask = match size {
                0 => 0xffu64,
                1 => 0xffffu64,
                2 => 0xffff_ffffu64,
                3 => u64::MAX,
                _ => unreachable!(),
            };
            let cmp = cpu.st.read_x(rs) & mask;
            let new_val = cpu.st.read_x(rt) & mask;
            let old = match read_sized(cpu, addr, size) {
                Ok(v) => v,
                Err(f) => return ExecOutcome::Fault(f),
            };
            if old == cmp {
                if let Err(f) = write_sized(cpu, addr, size, new_val) {
                    return ExecOutcome::Fault(f);
                }
            }
            cpu.st.write_reg(rs, old, size == 3);
            ExecOutcome::Next
        }

        _ => unreachable!(),
    }
}

fn exec_ldr_literal(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let opc = bits(word, 31, 30);
    let v = bit(word, 26);
    let imm19 = bits(word, 23, 5) as u64;
    let rt = bits(word, 4, 0) as usize;
    let addr = cpu.st.pc.wrapping_add(sign_extend(imm19 << 2, 21));

    if v == 0 {
        match opc {
            0b00 => match cpu.mem.read32(addr) {
                Ok(val) => cpu.st.write_w(rt, val),
                Err(f) => return ExecOutcome::Fault(f),
            },
            0b01 => match cpu.mem.read64(addr) {
                Ok(val) => cpu.st.write_x(rt, val),
                Err(f) => return ExecOutcome::Fault(f),
            },
            0b10 => match cpu.mem.read32(addr) {
                Ok(val) => cpu.st.write_x(rt, (val as i32 as i64) as u64),
                Err(f) => return ExecOutcome::Fault(f),
            },
            0b11 => {} // PRFM (literal) -> NOP
            _ => unreachable!(),
        }
    } else {
        match opc {
            0b00 => match cpu.mem.read32(addr) {
                Ok(val) => cpu.st.v[rt] = val as u128,
                Err(f) => return ExecOutcome::Fault(f),
            },
            0b01 => match cpu.mem.read64(addr) {
                Ok(val) => cpu.st.v[rt] = val as u128,
                Err(f) => return ExecOutcome::Fault(f),
            },
            0b10 => match cpu.mem.read128(addr) {
                Ok(val) => cpu.st.v[rt] = val,
                Err(f) => return ExecOutcome::Fault(f),
            },
            _ => return ExecOutcome::Undefined,
        }
    }
    ExecOutcome::Next
}

fn exec_ldst_pair(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let opc = bits(word, 31, 30);
    let v = bit(word, 26);
    let mode = bits(word, 24, 23); // 00=no-alloc, 01=post, 10=offset, 11=pre
    let is_load = bit(word, 22) != 0;
    let imm7 = bits(word, 21, 15) as u64;
    let rt2 = bits(word, 14, 10) as usize;
    let rn = bits(word, 9, 5) as usize;
    let rt = bits(word, 4, 0) as usize;

    let (scale, is_ldpsw) = if v == 0 {
        match (opc, is_load) {
            (0b00, _) => (2u32, false),
            (0b01, true) => (2u32, true),
            (0b10, _) => (3u32, false),
            _ => return ExecOutcome::Undefined,
        }
    } else {
        match opc {
            0b00 => (2u32, false),
            0b01 => (3u32, false),
            0b10 => (4u32, false),
            _ => return ExecOutcome::Undefined,
        }
    };

    let esize = 1u64 << scale;
    let imm = sign_extend(imm7, 7) << scale;
    let base = cpu.st.read_x_sp(rn);
    let addr = if mode == 0b01 {
        base
    } else {
        base.wrapping_add(imm)
    };
    let wback = mode == 0b01 || mode == 0b11;

    if is_load {
        if v == 0 {
            if scale == 2 {
                let d1 = match cpu.mem.read32(addr) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                let d2 = match cpu.mem.read32(addr.wrapping_add(esize)) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                if wback {
                    cpu.st.write_x_sp(rn, base.wrapping_add(imm));
                }
                if is_ldpsw {
                    cpu.st.write_x(rt, (d1 as i32 as i64) as u64);
                    cpu.st.write_x(rt2, (d2 as i32 as i64) as u64);
                } else {
                    cpu.st.write_w(rt, d1);
                    cpu.st.write_w(rt2, d2);
                }
            } else {
                let d1 = match cpu.mem.read64(addr) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                let d2 = match cpu.mem.read64(addr.wrapping_add(esize)) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                if wback {
                    cpu.st.write_x_sp(rn, base.wrapping_add(imm));
                }
                cpu.st.write_x(rt, d1);
                cpu.st.write_x(rt2, d2);
            }
        } else {
            let (d1, d2) = match scale {
                2 => {
                    let a = match cpu.mem.read32(addr) {
                        Ok(v) => v as u128,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    let b = match cpu.mem.read32(addr.wrapping_add(esize)) {
                        Ok(v) => v as u128,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    (a, b)
                }
                3 => {
                    let a = match cpu.mem.read64(addr) {
                        Ok(v) => v as u128,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    let b = match cpu.mem.read64(addr.wrapping_add(esize)) {
                        Ok(v) => v as u128,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    (a, b)
                }
                4 => {
                    let a = match cpu.mem.read128(addr) {
                        Ok(v) => v,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    let b = match cpu.mem.read128(addr.wrapping_add(esize)) {
                        Ok(v) => v,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    (a, b)
                }
                _ => unreachable!(),
            };
            if wback {
                cpu.st.write_x_sp(rn, base.wrapping_add(imm));
            }
            cpu.st.v[rt] = d1;
            cpu.st.v[rt2] = d2;
        }
    } else {
        // Store pair: read all source values before mutating memory or Rn
        if v == 0 {
            if scale == 2 {
                let d1 = cpu.st.read_w(rt);
                let d2 = cpu.st.read_w(rt2);
                if let Err(f) = cpu.mem.write32(addr, d1) {
                    return ExecOutcome::Fault(f);
                }
                if let Err(f) = cpu.mem.write32(addr.wrapping_add(esize), d2) {
                    return ExecOutcome::Fault(f);
                }
            } else {
                let d1 = cpu.st.read_x(rt);
                let d2 = cpu.st.read_x(rt2);
                if let Err(f) = cpu.mem.write64(addr, d1) {
                    return ExecOutcome::Fault(f);
                }
                if let Err(f) = cpu.mem.write64(addr.wrapping_add(esize), d2) {
                    return ExecOutcome::Fault(f);
                }
            }
        } else {
            let d1 = cpu.st.v[rt];
            let d2 = cpu.st.v[rt2];
            match scale {
                2 => {
                    if let Err(f) = cpu.mem.write32(addr, d1 as u32) {
                        return ExecOutcome::Fault(f);
                    }
                    if let Err(f) = cpu.mem.write32(addr.wrapping_add(esize), d2 as u32) {
                        return ExecOutcome::Fault(f);
                    }
                }
                3 => {
                    if let Err(f) = cpu.mem.write64(addr, d1 as u64) {
                        return ExecOutcome::Fault(f);
                    }
                    if let Err(f) = cpu.mem.write64(addr.wrapping_add(esize), d2 as u64) {
                        return ExecOutcome::Fault(f);
                    }
                }
                4 => {
                    if let Err(f) = cpu.mem.write128(addr, d1) {
                        return ExecOutcome::Fault(f);
                    }
                    if let Err(f) = cpu.mem.write128(addr.wrapping_add(esize), d2) {
                        return ExecOutcome::Fault(f);
                    }
                }
                _ => unreachable!(),
            }
        }
        if wback {
            cpu.st.write_x_sp(rn, base.wrapping_add(imm));
        }
    }

    ExecOutcome::Next
}

fn exec_ldst_single(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let size = bits(word, 31, 30);
    let v = bit(word, 26);
    let b24 = bit(word, 24);
    let opc = bits(word, 23, 22);
    let rn = bits(word, 9, 5) as usize;
    let rt = bits(word, 4, 0) as usize;

    // Check LSE atomics & LDAPR first: b24 == 0, V == 0, bit 21 == 1, bits [11:10] == 00
    if b24 == 0 && v == 0 && bit(word, 21) == 1 && bits(word, 11, 10) == 0b00 {
        return exec_lse_atomic(cpu, word);
    }

    let scale = if v == 1 && size == 0 && (opc & 0b10) != 0 {
        4u32 // 128-bit Q register
    } else {
        size
    };

    let base = cpu.st.read_x_sp(rn);
    let (addr, wback_val): (u64, Option<u64>) = if b24 == 1 {
        // Unsigned immediate offset
        let imm12 = bits(word, 21, 10) as u64;
        (base.wrapping_add(imm12 << scale), None)
    } else if bit(word, 21) == 0 {
        let imm9 = sign_extend(bits(word, 20, 12) as u64, 9);
        match bits(word, 11, 10) {
            0b00 | 0b10 => (base.wrapping_add(imm9), None), // LDUR/STUR / LDTR/STTR
            0b01 => (base, Some(base.wrapping_add(imm9))),  // Post-indexed
            0b11 => {
                let target = base.wrapping_add(imm9);
                (target, Some(target)) // Pre-indexed
            }
            _ => unreachable!(),
        }
    } else if bits(word, 11, 10) == 0b10 {
        // Register offset
        let rm = bits(word, 20, 16) as usize;
        let option = bits(word, 15, 13);
        let s_bit = bit(word, 12);
        if (option & 0b010) == 0 {
            return ExecOutcome::Undefined;
        }
        let shift = if s_bit != 0 { scale } else { 0 };
        let offset = extend_reg(cpu.st.read_x(rm), option, shift, true);
        (base.wrapping_add(offset), None)
    } else {
        return ExecOutcome::Undefined;
    };

    if v == 0 {
        // GPR load/store
        match (size, opc) {
            // PRFM (prefetch memory) -> NOP
            (0b11, 0b10) => return ExecOutcome::Next,
            // Stores: opc == 00
            (_, 0b00) => {
                let val = cpu.st.read_x(rt);
                if let Err(f) = write_sized(cpu, addr, size, val) {
                    return ExecOutcome::Fault(f);
                }
            }
            // Zero-extending loads: opc == 01
            (_, 0b01) => {
                let val = match read_sized(cpu, addr, size) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.st.write_reg(rt, val, size == 3);
            }
            // Sign-extending to 64-bit: opc == 10 (LDRSB/LDRSH/LDRSW Xt)
            (0b00, 0b10) => {
                let val = match cpu.mem.read8(addr) {
                    Ok(v) => (v as i8 as i64) as u64,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.st.write_x(rt, val);
            }
            (0b01, 0b10) => {
                let val = match cpu.mem.read16(addr) {
                    Ok(v) => (v as i16 as i64) as u64,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.st.write_x(rt, val);
            }
            (0b10, 0b10) => {
                let val = match cpu.mem.read32(addr) {
                    Ok(v) => (v as i32 as i64) as u64,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.st.write_x(rt, val);
            }
            // Sign-extending to 32-bit (then zero-ext to 64): opc == 11 (LDRSB/LDRSH Wt)
            (0b00, 0b11) => {
                let val = match cpu.mem.read8(addr) {
                    Ok(v) => (v as i8 as i32) as u32,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.st.write_w(rt, val);
            }
            (0b01, 0b11) => {
                let val = match cpu.mem.read16(addr) {
                    Ok(v) => (v as i16 as i32) as u32,
                    Err(f) => return ExecOutcome::Fault(f),
                };
                cpu.st.write_w(rt, val);
            }
            _ => return ExecOutcome::Undefined,
        }
    } else {
        // SIMD / FP load/store
        let is_load = (opc & 1) != 0;
        if is_load {
            let val: u128 = match scale {
                0 => match cpu.mem.read8(addr) {
                    Ok(v) => v as u128,
                    Err(f) => return ExecOutcome::Fault(f),
                },
                1 => match cpu.mem.read16(addr) {
                    Ok(v) => v as u128,
                    Err(f) => return ExecOutcome::Fault(f),
                },
                2 => match cpu.mem.read32(addr) {
                    Ok(v) => v as u128,
                    Err(f) => return ExecOutcome::Fault(f),
                },
                3 => match cpu.mem.read64(addr) {
                    Ok(v) => v as u128,
                    Err(f) => return ExecOutcome::Fault(f),
                },
                4 => match cpu.mem.read128(addr) {
                    Ok(v) => v,
                    Err(f) => return ExecOutcome::Fault(f),
                },
                _ => unreachable!(),
            };
            cpu.st.v[rt] = val;
        } else {
            let val = cpu.st.v[rt];
            let res = match scale {
                0 => cpu.mem.write8(addr, val as u8),
                1 => cpu.mem.write16(addr, val as u16),
                2 => cpu.mem.write32(addr, val as u32),
                3 => cpu.mem.write64(addr, val as u64),
                4 => cpu.mem.write128(addr, val),
                _ => unreachable!(),
            };
            if let Err(f) = res {
                return ExecOutcome::Fault(f);
            }
        }
    }

    if let Some(wb) = wback_val {
        cpu.st.write_x_sp(rn, wb);
    }
    ExecOutcome::Next
}

fn exec_lse_atomic(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let size = bits(word, 31, 30);
    let opc_ar = bits(word, 23, 22);
    let rs = bits(word, 20, 16) as usize;
    let o3 = bit(word, 15);
    let opc = bits(word, 14, 12);
    let rn = bits(word, 9, 5) as usize;
    let rt = bits(word, 4, 0) as usize;

    let addr = cpu.st.read_x_sp(rn);

    // LDAPR / LDAPRB / LDAPRH (ARMv8.3-RCPC): o3=1, opc=100, opc_ar=10, rs=31
    if o3 == 1 && opc == 0b100 && opc_ar == 0b10 && rs == 31 {
        let old = match read_sized(cpu, addr, size) {
            Ok(v) => v,
            Err(f) => return ExecOutcome::Fault(f),
        };
        cpu.st.write_reg(rt, old, size == 3);
        return ExecOutcome::Next;
    }

    let mask = match size {
        0 => 0xffu64,
        1 => 0xffffu64,
        2 => 0xffff_ffffu64,
        3 => u64::MAX,
        _ => unreachable!(),
    };
    let bits_w = 8u32 << size;
    let old = match read_sized(cpu, addr, size) {
        Ok(v) => v,
        Err(f) => return ExecOutcome::Fault(f),
    };
    let arg = cpu.st.read_x(rs) & mask;

    let new_val = if o3 == 1 && opc == 0b000 {
        // SWP*
        arg
    } else if o3 == 0 {
        match opc {
            0b000 => old.wrapping_add(arg) & mask, // LDADD
            0b001 => old & (!arg & mask),          // LDCLR
            0b010 => old ^ arg,                    // LDEOR
            0b011 => old | arg,                    // LDSET
            0b100 => {
                // LDSMAX
                let so = sign_extend(old, bits_w) as i64;
                let sa = sign_extend(arg, bits_w) as i64;
                if so >= sa { old } else { arg }
            }
            0b101 => {
                // LDSMIN
                let so = sign_extend(old, bits_w) as i64;
                let sa = sign_extend(arg, bits_w) as i64;
                if so <= sa { old } else { arg }
            }
            0b110 => old.max(arg), // LDUMAX
            0b111 => old.min(arg), // LDUMIN
            _ => unreachable!(),
        }
    } else {
        return ExecOutcome::Undefined;
    };

    if let Err(f) = write_sized(cpu, addr, size, new_val) {
        return ExecOutcome::Fault(f);
    }
    cpu.st.write_reg(rt, old, size == 3);
    ExecOutcome::Next
}

fn read_lane(v: u128, esize: usize, idx: usize) -> u64 {
    let shift = idx * esize * 8;
    let mask = if esize == 8 {
        u64::MAX
    } else {
        (1u64 << (esize * 8)) - 1
    };
    ((v >> shift) as u64) & mask
}

fn write_lane(v: u128, esize: usize, idx: usize, val: u64) -> u128 {
    let shift = idx * esize * 8;
    let mask: u128 = if esize == 8 {
        u64::MAX as u128
    } else {
        (1u128 << (esize * 8)) - 1
    };
    (v & !(mask << shift)) | (((val as u128) & mask) << shift)
}

fn exec_simd_ldst_multi(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bit(word, 21) != 0 {
        return ExecOutcome::Undefined;
    }
    let q = bit(word, 30);
    let post = bit(word, 23) != 0;
    let is_load = bit(word, 22) != 0;
    let rm = bits(word, 20, 16) as usize;
    let opcode = bits(word, 15, 12);
    let size = bits(word, 11, 10);
    let rn = bits(word, 9, 5) as usize;
    let rt = bits(word, 4, 0) as usize;

    if !post && rm != 0 {
        return ExecOutcome::Undefined;
    }

    let (rpt, selem) = match opcode {
        0b0000 => (1usize, 4usize), // LD4/ST4
        0b0010 => (4, 1),           // LD1/ST1 (4 regs)
        0b0100 => (1, 3),           // LD3/ST3
        0b0110 => (3, 1),           // LD1/ST1 (3 regs)
        0b0111 => (1, 1),           // LD1/ST1 (1 reg)
        0b1000 => (1, 2),           // LD2/ST2
        0b1010 => (2, 1),           // LD1/ST1 (2 regs)
        _ => return ExecOutcome::Undefined,
    };

    let datasize = if q == 1 { 16usize } else { 8usize };
    let esize = 1usize << size;
    if esize == 8 && q == 0 && selem != 1 {
        return ExecOutcome::Undefined;
    }
    let elements = datasize / esize;

    let base = cpu.st.read_x_sp(rn);
    let mut addr = base;
    let mut loaded = [0u128; 4];

    for r in 0..rpt {
        for e in 0..elements {
            for s in 0..selem {
                let reg_idx = (rt + r + s) & 31;
                if is_load {
                    let val = match read_sized(cpu, addr, size) {
                        Ok(v) => v,
                        Err(f) => return ExecOutcome::Fault(f),
                    };
                    loaded[r + s] = write_lane(loaded[r + s], esize, e, val);
                } else {
                    let val = read_lane(cpu.st.v[reg_idx], esize, e);
                    if let Err(f) = write_sized(cpu, addr, size, val) {
                        return ExecOutcome::Fault(f);
                    }
                }
                addr = addr.wrapping_add(esize as u64);
            }
        }
    }

    if is_load {
        let count = rpt.max(selem);
        for (i, &val) in loaded.iter().enumerate().take(count) {
            cpu.st.v[(rt + i) & 31] = val;
        }
    }

    if post {
        let delta = if rm == 31 {
            (rpt * selem * datasize) as u64
        } else {
            cpu.st.read_x(rm)
        };
        cpu.st.write_x_sp(rn, base.wrapping_add(delta));
    }

    ExecOutcome::Next
}

fn exec_simd_ldst_single(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let q = bit(word, 30);
    let post = bit(word, 23) != 0;
    let is_load = bit(word, 22) != 0;
    let r_bit = bit(word, 21);
    let rm = bits(word, 20, 16) as usize;
    let opcode = bits(word, 15, 13);
    let s_bit = bit(word, 12);
    let size = bits(word, 11, 10);
    let rn = bits(word, 9, 5) as usize;
    let rt = bits(word, 4, 0) as usize;

    if !post && rm != 0 {
        return ExecOutcome::Undefined;
    }

    let selem = (((opcode & 1) << 1) | r_bit) as usize + 1;
    let (scale, index, replicate) = match opcode >> 1 {
        0b00 => (0u32, ((q << 3) | (s_bit << 2) | size) as usize, false),
        0b01 => {
            if (size & 1) != 0 {
                return ExecOutcome::Undefined;
            }
            (1u32, ((q << 2) | (s_bit << 1) | (size >> 1)) as usize, false)
        }
        0b10 => {
            if (size & 1) == 0 {
                if (size >> 1) != 0 {
                    return ExecOutcome::Undefined;
                }
                (2u32, ((q << 1) | s_bit) as usize, false)
            } else {
                if (size >> 1) != 0 || s_bit != 0 {
                    return ExecOutcome::Undefined;
                }
                (3u32, q as usize, false)
            }
        }
        0b11 => {
            // LD1R / LD2R / LD3R / LD4R
            if !is_load || s_bit != 0 {
                return ExecOutcome::Undefined;
            }
            (size, 0usize, true)
        }
        _ => unreachable!(),
    };

    let esize = 1usize << scale;
    let base = cpu.st.read_x_sp(rn);
    let mut addr = base;

    if replicate {
        let datasize = if q == 1 { 16usize } else { 8usize };
        let elems = datasize / esize;
        let mut vals = [0u64; 4];
        for v in vals.iter_mut().take(selem) {
            *v = match read_sized(cpu, addr, scale) {
                Ok(x) => x,
                Err(f) => return ExecOutcome::Fault(f),
            };
            addr = addr.wrapping_add(esize as u64);
        }
        for (s, &val) in vals.iter().enumerate().take(selem) {
            let mut reg_val = 0u128;
            for e in 0..elems {
                reg_val = write_lane(reg_val, esize, e, val);
            }
            cpu.st.v[(rt + s) & 31] = reg_val;
        }
    } else if is_load {
        let mut vals = [0u64; 4];
        for v in vals.iter_mut().take(selem) {
            *v = match read_sized(cpu, addr, scale) {
                Ok(x) => x,
                Err(f) => return ExecOutcome::Fault(f),
            };
            addr = addr.wrapping_add(esize as u64);
        }
        for (s, &val) in vals.iter().enumerate().take(selem) {
            let reg_idx = (rt + s) & 31;
            cpu.st.v[reg_idx] = write_lane(cpu.st.v[reg_idx], esize, index, val);
        }
    } else {
        for s in 0..selem {
            let reg_idx = (rt + s) & 31;
            let val = read_lane(cpu.st.v[reg_idx], esize, index);
            if let Err(f) = write_sized(cpu, addr, scale, val) {
                return ExecOutcome::Fault(f);
            }
            addr = addr.wrapping_add(esize as u64);
        }
    }

    if post {
        let delta = if rm == 31 {
            (selem * esize) as u64
        } else {
            cpu.st.read_x(rm)
        };
        cpu.st.write_x_sp(rn, base.wrapping_add(delta));
    }

    ExecOutcome::Next
}
