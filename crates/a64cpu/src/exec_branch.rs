use crate::cpu::{Cpu, ExecOutcome};
use crate::decode::{bit, bits, sign_extend};

pub(crate) fn exec_branch_sys(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    let op0 = bits(word, 31, 29);
    let b25 = bit(word, 25);

    match op0 {
        // Unconditional branch (immediate): B / BL
        0b000 | 0b100 => {
            let is_link = op0 == 0b100;
            let imm26 = bits(word, 25, 0) as u64;
            let offset = sign_extend(imm26 << 2, 28);
            if is_link {
                cpu.st.write_x(30, cpu.st.pc.wrapping_add(4));
            }
            ExecOutcome::Jump(cpu.st.pc.wrapping_add(offset))
        }

        // Compare and branch (immediate) / Test and branch (immediate)
        0b001 | 0b101 => {
            if b25 == 0 {
                // CBZ / CBNZ
                let is64 = bit(word, 31) != 0;
                let nz = bit(word, 24) != 0;
                let imm19 = bits(word, 23, 5) as u64;
                let rt = bits(word, 4, 0) as usize;
                let val = cpu.st.read_reg(rt, is64);
                let taken = if nz { val != 0 } else { val == 0 };
                if taken {
                    ExecOutcome::Jump(cpu.st.pc.wrapping_add(sign_extend(imm19 << 2, 21)))
                } else {
                    ExecOutcome::Next
                }
            } else {
                // TBZ / TBNZ
                let b5 = bit(word, 31);
                let b40 = bits(word, 23, 19);
                let bit_pos = (b5 << 5) | b40;
                let nz = bit(word, 24) != 0;
                let imm14 = bits(word, 18, 5) as u64;
                let rt = bits(word, 4, 0) as usize;
                let bit_val = (cpu.st.read_x(rt) >> bit_pos) & 1 != 0;
                if bit_val == nz {
                    ExecOutcome::Jump(cpu.st.pc.wrapping_add(sign_extend(imm14 << 2, 16)))
                } else {
                    ExecOutcome::Next
                }
            }
        }

        // Conditional branch (immediate): B.cond
        0b010 => {
            if b25 != 0 || bit(word, 24) != 0 || bit(word, 4) != 0 {
                return ExecOutcome::Undefined;
            }
            let imm19 = bits(word, 23, 5) as u64;
            let cond = bits(word, 3, 0);
            if cpu.st.cond_holds(cond) {
                ExecOutcome::Jump(cpu.st.pc.wrapping_add(sign_extend(imm19 << 2, 21)))
            } else {
                ExecOutcome::Next
            }
        }

        // Exception generation, System, Unconditional branch (register)
        0b110 => {
            if b25 == 1 {
                // Unconditional branch (register)
                let opc = bits(word, 24, 21);
                let op2 = bits(word, 20, 16);
                let op3 = bits(word, 15, 10);
                let rn = bits(word, 9, 5) as usize;
                let op4 = bits(word, 4, 0);
                if op2 != 0b11111 {
                    return ExecOutcome::Undefined;
                }
                if op3 == 0 && op4 == 0 {
                    match opc {
                        0b0000 => ExecOutcome::Jump(cpu.st.read_x(rn)), // BR
                        0b0001 => {
                            // BLR: read target before updating LR (in case rn == 30)
                            let target = cpu.st.read_x(rn);
                            cpu.st.write_x(30, cpu.st.pc.wrapping_add(4));
                            ExecOutcome::Jump(target)
                        }
                        0b0010 => ExecOutcome::Jump(cpu.st.read_x(rn)), // RET
                        _ => ExecOutcome::Undefined,
                    }
                } else {
                    ExecOutcome::Undefined
                }
            } else if bit(word, 24) == 0 {
                // Exception generation: bits [31:24] = 0xd4
                let opc = bits(word, 23, 21);
                let imm16 = bits(word, 20, 5) as u16;
                let op2 = bits(word, 4, 2);
                let ll = bits(word, 1, 0);
                match (opc, op2, ll) {
                    (0b000, 0b000, 0b01) => ExecOutcome::Svc(imm16),
                    (0b001, 0b000, 0b00) => ExecOutcome::Brk(imm16),
                    (0b010, 0b000, 0b00) => ExecOutcome::Brk(imm16), // HLT
                    _ => ExecOutcome::Undefined,
                }
            } else {
                // System instructions: bits [31:22] = 0b1101_0101_00
                exec_system(cpu, word)
            }
        }

        _ => ExecOutcome::Undefined,
    }
}

fn exec_system(cpu: &mut Cpu, word: u32) -> ExecOutcome {
    if bits(word, 24, 22) != 0b100 {
        return ExecOutcome::Undefined;
    }
    let l = bit(word, 21);
    let op0 = bits(word, 20, 19);
    let op1 = bits(word, 18, 16);
    let crn = bits(word, 15, 12);
    let crm = bits(word, 11, 8);
    let op2 = bits(word, 7, 5);
    let rt = bits(word, 4, 0) as usize;

    if l == 0 && op0 == 0 {
        // Hints, Barriers, PSTATE immediate
        if op1 == 3 && crn == 2 && rt == 31 {
            // HINT space: NOP, YIELD, WFE, WFI, SEV, SEVL, PAC hints, BTI, etc.
            return ExecOutcome::Next;
        }
        if op1 == 3 && crn == 3 && rt == 31 {
            // Barriers: CLREX, DSB, DMB, ISB, SB
            if op2 == 2 {
                // CLREX
                cpu.excl_granule = None;
            }
            return ExecOutcome::Next;
        }
        if crn == 4 && rt == 31 {
            // MSR (immediate) to PSTATE
            return ExecOutcome::Next;
        }
        return ExecOutcome::Undefined;
    }

    if l == 0 && op0 == 1 {
        // SYS instruction
        if op1 == 3 && crn == 7 && crm == 4 && op2 == 1 {
            // DC ZVA, Xt: zero 64-byte aligned cache line
            let addr = cpu.st.read_x(rt) & !63u64;
            let zeros = [0u8; 64];
            if let Err(f) = cpu.mem.write_bytes(addr, &zeros) {
                return ExecOutcome::Fault(f);
            }
            return ExecOutcome::Next;
        }
        // DC CVAU / DC CIVAC / DC CVAC / DC CVAP / DC IVAU / IC IVAU -> NOP
        if op1 == 3 && crn == 7 {
            return ExecOutcome::Next;
        }
        return ExecOutcome::Next;
    }

    if l == 1 && op0 == 1 {
        // SYSL
        cpu.st.write_x(rt, 0);
        return ExecOutcome::Next;
    }

    // MRS (l == 1) / MSR register (l == 0), op0 >= 2
    let key = (op0, op1, crn, crm, op2);
    if l == 1 {
        // MRS Xt, sysreg
        let val = match key {
            (3, 3, 4, 2, 0) => cpu.st.nzcv as u64,        // NZCV
            (3, 3, 4, 4, 0) => cpu.st.fpcr as u64,        // FPCR
            (3, 3, 4, 4, 1) => cpu.st.fpsr as u64,        // FPSR
            (3, 3, 0, 0, 1) => 0x8444_c004u64,            // CTR_EL0
            (3, 3, 0, 0, 7) => 0x4u64,                    // DCZID_EL0 (64-byte DC ZVA)
            (3, 3, 13, 0, 2) => cpu.st.tpidr_el0,         // TPIDR_EL0
            (3, 3, 13, 0, 3) => cpu.st.tpidrro_el0,       // TPIDRRO_EL0
            (3, 3, 14, 0, 0) => {
                if cpu.wall_clock_origin.is_some() {
                    1_000_000_000u64
                } else {
                    24_000_000u64
                }
            } // CNTFRQ_EL0
            (3, 3, 14, 0, 1) => cpu.counter_ticks(),       // CNTPCT_EL0
            (3, 3, 14, 0, 2) => cpu.counter_ticks(),       // CNTVCT_EL0
            _ => 0,                                       // Fallback 0 for unknown readable user sysregs
        };
        cpu.st.write_x(rt, val);
        ExecOutcome::Next
    } else {
        // MSR sysreg, Xt
        let val = cpu.st.read_x(rt);
        match key {
            (3, 3, 4, 2, 0) => cpu.st.nzcv = (val as u32) & 0xf000_0000, // NZCV
            (3, 3, 4, 4, 0) => cpu.st.fpcr = val as u32,                // FPCR
            (3, 3, 4, 4, 1) => cpu.st.fpsr = val as u32,                // FPSR
            (3, 3, 13, 0, 2) => cpu.st.tpidr_el0 = val,                 // TPIDR_EL0
            _ => {}
        }
        ExecOutcome::Next
    }
}
