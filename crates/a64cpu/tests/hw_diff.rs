use a64cpu::{Cpu, Stop, PAGE_SIZE, PROT_R, PROT_W, PROT_X};

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
mod hw {
    use super::*;
    use std::ffi::c_void;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANON: i32 = 0x1000;
    const MAP_JIT: i32 = 0x0800;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn pthread_jit_write_protect_np(enabled: i32);
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }

    #[repr(C, align(16))]
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct DiffRegs {
        pub x: [u64; 16], // offset 0..128
        pub v: [u128; 4], // offset 128..192
        pub nzcv: u64,    // offset 192..200
        pub _pad: u64,    // offset 200..208
    }

    impl Default for DiffRegs {
        fn default() -> Self {
            Self {
                x: [0; 16],
                v: [0; 4],
                nzcv: 0,
                _pad: 0,
            }
        }
    }

    fn enc_ldp_x(rt: u32, rt2: u32, rn: u32, off_bytes: i32) -> u32 {
        let imm7 = ((off_bytes / 8) as u32) & 0x7f;
        (0b10 << 30) | (0b101 << 27) | (0b10 << 23) | (1 << 22) | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt
    }

    fn enc_stp_x(rt: u32, rt2: u32, rn: u32, off_bytes: i32) -> u32 {
        let imm7 = ((off_bytes / 8) as u32) & 0x7f;
        (0b10 << 30) | (0b101 << 27) | (0b10 << 23) | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt
    }

    fn enc_ldp_q(rt: u32, rt2: u32, rn: u32, off_bytes: i32) -> u32 {
        let imm7 = ((off_bytes / 16) as u32) & 0x7f;
        (0b10 << 30) | (0b101 << 27) | (1 << 26) | (0b10 << 23) | (1 << 22) | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt
    }

    fn enc_stp_q(rt: u32, rt2: u32, rn: u32, off_bytes: i32) -> u32 {
        let imm7 = ((off_bytes / 16) as u32) & 0x7f;
        (0b10 << 30) | (0b101 << 27) | (1 << 26) | (0b10 << 23) | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt
    }

    /// Execute the exact same machine words on physical Apple Silicon AND in `a64cpu::Cpu`,
    /// asserting bit-identical `x[0..16]`, `v[0..4]`, `nzcv`, and scratch memory buffer!
    pub fn run_diff(
        name: &str,
        body: &[u32],
        init: DiffRegs,
        init_mem: Option<&[u8]>,
    ) -> (DiffRegs, Vec<u8>) {
        // Allocate JIT code page (16 KiB)
        let code_ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                PAGE_SIZE,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANON | MAP_JIT,
                -1,
                0,
            )
        };
        assert_ne!(code_ptr, usize::MAX as *mut c_void, "mmap MAP_JIT failed");
        let code_va = code_ptr as u64;

        // Allocate 16 KiB scratch data page (same VA for both native & emulator!)
        let data_ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                PAGE_SIZE,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(data_ptr, usize::MAX as *mut c_void, "mmap data failed");
        let data_va = data_ptr as u64;

        // Build full native code: prologue + body + epilogue
        let mut insns: Vec<u32> = Vec::new();
        // Prologue: save X19, X30; X19 = X0; load NZCV, V0..V3, X0..X15
        insns.push(0xa9bf_7bf3); // STP X19, X30, [SP, #-16]!
        insns.push(0xaa00_03f3); // MOV X19, X0
        insns.push(0xf940_0000 | ((192 / 8) << 10) | (19 << 5) | 16); // LDR X16, [X19, #192]
        insns.push(0xd51b_4210); // MSR NZCV, X16
        insns.push(enc_ldp_q(0, 1, 19, 128));
        insns.push(enc_ldp_q(2, 3, 19, 160));
        for pair in 0..8u32 {
            insns.push(enc_ldp_x(pair * 2, pair * 2 + 1, 19, (pair * 16) as i32));
        }

        let body_offset = insns.len() * 4;
        insns.extend_from_slice(body);
        let epilogue_offset = insns.len() * 4;

        // Epilogue: store X0..X15, V0..V3, NZCV; restore X19, X30; RET
        for pair in 0..8u32 {
            insns.push(enc_stp_x(pair * 2, pair * 2 + 1, 19, (pair * 16) as i32));
        }
        insns.push(enc_stp_q(0, 1, 19, 128));
        insns.push(enc_stp_q(2, 3, 19, 160));
        insns.push(0xd53b_4210); // MRS X16, NZCV
        insns.push(0xf900_0000 | ((192 / 8) << 10) | (19 << 5) | 16); // STR X16, [X19, #192]
        insns.push(0xa8c1_7bf3); // LDP X19, X30, [SP], #16
        insns.push(0xd65f_03c0); // RET

        assert!(insns.len() * 4 <= PAGE_SIZE);

        // Write native code into JIT page
        unsafe {
            pthread_jit_write_protect_np(0);
            let dst = code_ptr as *mut u32;
            for (i, &w) in insns.iter().enumerate() {
                dst.add(i).write(w);
            }
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(code_ptr, insns.len() * 4);
        }

        // Prepare initial scratch memory
        let mem_len = init_mem.map(|m| m.len()).unwrap_or(256);
        let mut init_buf = vec![0u8; PAGE_SIZE];
        if let Some(m) = init_mem {
            init_buf[..m.len()].copy_from_slice(m);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(init_buf.as_ptr(), data_ptr as *mut u8, PAGE_SIZE);
        }

        // Provide data_va in X14 if caller didn't set X14
        let mut hw_regs = init.clone();
        if hw_regs.x[14] == 0 {
            hw_regs.x[14] = data_va;
        }
        let emu_init = hw_regs.clone();

        // 1. Run on physical Apple Silicon CPU
        let func: extern "C" fn(*mut DiffRegs) = unsafe { std::mem::transmute(code_ptr) };
        func(&mut hw_regs);
        let mut hw_mem = vec![0u8; mem_len];
        unsafe {
            std::ptr::copy_nonoverlapping(data_ptr as *const u8, hw_mem.as_mut_ptr(), mem_len);
        }

        // 2. Run on a64cpu::Cpu at the EXACT same virtual addresses
        let mut cpu = Cpu::new();
        cpu.mem
            .map_anon(code_va, PAGE_SIZE as u64, PROT_R | PROT_X)
            .unwrap();
        let mut code_bytes = Vec::with_capacity(insns.len() * 4);
        for &w in &insns {
            code_bytes.extend_from_slice(&w.to_le_bytes());
        }
        cpu.mem.write_raw(code_va, &code_bytes).unwrap();

        cpu.mem
            .map_anon(data_va, PAGE_SIZE as u64, PROT_R | PROT_W)
            .unwrap();
        cpu.mem.write_bytes(data_va, &init_buf).unwrap();

        // Give emulator a valid stack too just in case
        let stack_va = 0x0000_0007_f000_0000u64;
        cpu.mem
            .map_anon(stack_va, PAGE_SIZE as u64, PROT_R | PROT_W)
            .unwrap();
        cpu.st.sp = stack_va + (PAGE_SIZE as u64) - 256;

        for i in 0..16 {
            cpu.st.x[i] = emu_init.x[i];
        }
        for i in 0..4 {
            cpu.st.v[i] = emu_init.v[i];
        }
        cpu.st.nzcv = (emu_init.nzcv as u32) & 0xf000_0000;
        cpu.st.pc = code_va + body_offset as u64;

        let until = code_va + epilogue_offset as u64;
        let stop = cpu.run(100_000, until);
        assert_eq!(stop, Stop::Until, "[{name}] emulator did not reach epilogue: {stop:?}");

        let mut emu_regs = DiffRegs::default();
        for i in 0..16 {
            emu_regs.x[i] = cpu.st.x[i];
        }
        for i in 0..4 {
            emu_regs.v[i] = cpu.st.v[i];
        }
        emu_regs.nzcv = (cpu.st.nzcv & 0xf000_0000) as u64;

        let mut emu_mem = vec![0u8; mem_len];
        cpu.mem.read_bytes(data_va, &mut emu_mem).unwrap();

        // Clean up native mmaps
        unsafe {
            munmap(code_ptr, PAGE_SIZE);
            munmap(data_ptr, PAGE_SIZE);
        }

        // Compare bit-for-bit!
        for i in 0..16 {
            assert_eq!(
                emu_regs.x[i], hw_regs.x[i],
                "[{name}] X{i} mismatch: emu={:#018x} vs hw={:#018x}",
                emu_regs.x[i], hw_regs.x[i]
            );
        }
        assert_eq!(
            emu_regs.nzcv, hw_regs.nzcv,
            "[{name}] NZCV mismatch: emu={:#010x} vs hw={:#010x}",
            emu_regs.nzcv, hw_regs.nzcv
        );
        for i in 0..4 {
            assert_eq!(
                emu_regs.v[i], hw_regs.v[i],
                "[{name}] V{i} mismatch: emu={:#034x} vs hw={:#034x}",
                emu_regs.v[i], hw_regs.v[i]
            );
        }
        assert_eq!(emu_mem, hw_mem, "[{name}] scratch memory mismatch");

        (emu_regs, emu_mem)
    }

    // ---- Compact AArch64 instruction encoding helpers ----

    fn add_sub_imm(sf: u32, sub: u32, s: u32, sh: u32, imm12: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (sub << 30) | (s << 29) | (0b100010 << 23) | (sh << 22) | ((imm12 & 0xfff) << 10) | (rn << 5) | rd
    }
    fn add_sub_reg(sf: u32, sub: u32, s: u32, shift: u32, rm: u32, imm6: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (sub << 30) | (s << 29) | (0b01011 << 24) | (shift << 22) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd
    }
    fn add_sub_ext(sf: u32, sub: u32, s: u32, rm: u32, opt: u32, imm3: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (sub << 30) | (s << 29) | (0b01011001 << 21) | (rm << 16) | (opt << 13) | (imm3 << 10) | (rn << 5) | rd
    }
    fn adc_sbc(sf: u32, sub: u32, s: u32, rm: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (sub << 30) | (s << 29) | (0b11010000 << 21) | (rm << 16) | (rn << 5) | rd
    }
    fn log_imm(sf: u32, opc: u32, n: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (opc << 29) | (0b100100 << 23) | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
    }
    fn log_reg(sf: u32, opc: u32, shift: u32, n: u32, rm: u32, imm6: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (opc << 29) | (0b01010 << 24) | (shift << 22) | (n << 21) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd
    }
    fn mov_wide(sf: u32, opc: u32, hw: u32, imm16: u32, rd: u32) -> u32 {
        (sf << 31) | (opc << 29) | (0b100101 << 23) | (hw << 21) | ((imm16 & 0xffff) << 5) | rd
    }
    fn bitfield(sf: u32, opc: u32, n: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (opc << 29) | (0b100110 << 23) | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
    }
    fn extr(sf: u32, n: u32, rm: u32, imms: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (0b00100111 << 23) | (n << 22) | (rm << 16) | (imms << 10) | (rn << 5) | rd
    }
    fn adr_adrp(op: u32, imm21: i32, rd: u32) -> u32 {
        let u = (imm21 as u32) & 0x1fffff;
        let immlo = u & 3;
        let immhi = (u >> 2) & 0x7ffff;
        (op << 31) | (immlo << 29) | (0b10000 << 24) | (immhi << 5) | rd
    }
    fn csel(sf: u32, op: u32, rm: u32, cond: u32, o2: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (op << 30) | (0b011010100 << 21) | (rm << 16) | (cond << 12) | (o2 << 10) | (rn << 5) | rd
    }
    fn ccmp(sf: u32, sub: u32, rm_or_imm: u32, cond: u32, is_imm: u32, rn: u32, nzcv: u32) -> u32 {
        (sf << 31) | (sub << 30) | (1 << 29) | (0b11010010 << 21) | (rm_or_imm << 16) | (cond << 12) | (is_imm << 11) | (rn << 5) | (nzcv & 0xf)
    }
    fn dp3(sf: u32, op31: u32, rm: u32, o0: u32, ra: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (0b0011011 << 24) | (op31 << 21) | (rm << 16) | (o0 << 15) | (ra << 10) | (rn << 5) | rd
    }
    fn dp2(sf: u32, rm: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (0b0011010110 << 21) | (rm << 16) | (opcode << 10) | (rn << 5) | rd
    }
    fn dp1(sf: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (0b1011010110 << 21) | (opcode << 10) | (rn << 5) | rd
    }
    fn b_imm(link: u32, imm26_words: i32) -> u32 {
        (link << 31) | (0b00101 << 26) | ((imm26_words as u32) & 0x03ff_ffff)
    }
    fn b_cond(imm19_words: i32, cond: u32) -> u32 {
        (0b01010100 << 24) | (((imm19_words as u32) & 0x7ffff) << 5) | (cond & 0xf)
    }
    fn cbz(sf: u32, nz: u32, imm19_words: i32, rt: u32) -> u32 {
        (sf << 31) | (0b011010 << 25) | (nz << 24) | (((imm19_words as u32) & 0x7ffff) << 5) | rt
    }
    fn tbz(nz: u32, bit_pos: u32, imm14_words: i32, rt: u32) -> u32 {
        let b5 = (bit_pos >> 5) & 1;
        let b40 = bit_pos & 0x1f;
        (b5 << 31) | (0b011011 << 25) | (nz << 24) | (b40 << 19) | (((imm14_words as u32) & 0x3fff) << 5) | rt
    }
    fn ldst_uimm(size: u32, v: u32, opc: u32, imm12: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | (0b111 << 27) | (v << 26) | (0b01 << 24) | (opc << 22) | ((imm12 & 0xfff) << 10) | (rn << 5) | rt
    }
    fn ldst_imm9(size: u32, v: u32, opc: u32, imm9: i32, mode: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | (0b111 << 27) | (v << 26) | (opc << 22) | (((imm9 as u32) & 0x1ff) << 12) | (mode << 10) | (rn << 5) | rt
    }
    fn ldst_reg(size: u32, v: u32, opc: u32, rm: u32, opt: u32, s: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | (0b111 << 27) | (v << 26) | (opc << 22) | (1 << 21) | (rm << 16) | (opt << 13) | (s << 12) | (0b10 << 10) | (rn << 5) | rt
    }
    fn ldst_pair(opc: u32, v: u32, mode: u32, load: u32, imm7: i32, rt2: u32, rn: u32, rt: u32) -> u32 {
        (opc << 30) | (0b101 << 27) | (v << 26) | (mode << 23) | (load << 22) | (((imm7 as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt
    }
    fn cas(size: u32, l: u32, rs: u32, o0: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | (0b0010001 << 23) | (l << 22) | (1 << 21) | (rs << 16) | (o0 << 15) | (31 << 10) | (rn << 5) | rt
    }
    fn casp(sz: u32, l: u32, rs: u32, o0: u32, rn: u32, rt: u32) -> u32 {
        (sz << 30) | (0b0010000 << 23) | (l << 22) | (1 << 21) | (rs << 16) | (o0 << 15) | (31 << 10) | (rn << 5) | rt
    }
    fn lse_amo(size: u32, ar: u32, rs: u32, o3: u32, opc: u32, rn: u32, rt: u32) -> u32 {
        (size << 30) | (0b111000 << 24) | (ar << 22) | (1 << 21) | (rs << 16) | (o3 << 15) | (opc << 12) | (rn << 5) | rt
    }
    fn fp_2src(ftype: u32, rm: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (0b00011110 << 24) | (ftype << 22) | (1 << 21) | (rm << 16) | (opc << 12) | (0b10 << 10) | (rn << 5) | rd
    }
    fn fp_1src(ftype: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (0b00011110 << 24) | (ftype << 22) | (1 << 21) | (opc << 15) | (0b10000 << 10) | (rn << 5) | rd
    }
    fn fp_3src(ftype: u32, o1: u32, rm: u32, o0: u32, ra: u32, rn: u32, rd: u32) -> u32 {
        (0b00011111 << 24) | (ftype << 22) | (o1 << 21) | (rm << 16) | (o0 << 15) | (ra << 10) | (rn << 5) | rd
    }
    fn fp_cmp(ftype: u32, rm: u32, rn: u32, opc: u32) -> u32 {
        (0b00011110 << 24) | (ftype << 22) | (1 << 21) | (rm << 16) | (0b001000 << 10) | (rn << 5) | (opc << 3)
    }
    fn fp_int_conv(sf: u32, ftype: u32, rmode: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31) | (0b0011110 << 24) | (ftype << 22) | (1 << 21) | (rmode << 19) | (opc << 16) | (rn << 5) | rd
    }
    fn fp_imm(ftype: u32, imm8: u32, rd: u32) -> u32 {
        (0b00011110 << 24) | (ftype << 22) | (1 << 21) | ((imm8 & 0xff) << 13) | (0b100 << 10) | rd
    }
    fn simd_mod_imm(q: u32, op: u32, imm8: u8, cmode: u32, rd: u32) -> u32 {
        let abc = ((imm8 >> 5) & 7) as u32;
        let defgh = (imm8 & 0x1f) as u32;
        (q << 30) | (op << 29) | (0b0111100000 << 19) | (abc << 16) | (cmode << 12) | (0b01 << 10) | (defgh << 5) | rd
    }
    fn simd_3same(q: u32, u: u32, size: u32, rm: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (u << 29) | (0b01110 << 24) | (size << 22) | (1 << 21) | (rm << 16) | (opc << 11) | (1 << 10) | (rn << 5) | rd
    }
    fn simd_2misc(q: u32, u: u32, size: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (u << 29) | (0b01110 << 24) | (size << 22) | (0b10000 << 17) | (opc << 12) | (0b10 << 10) | (rn << 5) | rd
    }
    fn simd_across(q: u32, u: u32, size: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (u << 29) | (0b01110 << 24) | (size << 22) | (0b11000 << 17) | (opc << 12) | (0b10 << 10) | (rn << 5) | rd
    }
    fn simd_copy(q: u32, op: u32, imm5: u32, imm4: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (op << 29) | (0b01110000 << 21) | (imm5 << 16) | (imm4 << 11) | (1 << 10) | (rn << 5) | rd
    }
    fn simd_shift(q: u32, u: u32, immh: u32, immb: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (u << 29) | (0b011110 << 23) | (immh << 19) | (immb << 16) | (opc << 11) | (1 << 10) | (rn << 5) | rd
    }
    fn simd_perm(q: u32, size: u32, rm: u32, opc: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (0b001110 << 24) | (size << 22) | (rm << 16) | (opc << 12) | (0b10 << 10) | (rn << 5) | rd
    }
    fn simd_ext(q: u32, rm: u32, imm4: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (1 << 29) | (0b01110000 << 21) | (rm << 16) | (imm4 << 11) | (rn << 5) | rd
    }
    fn simd_tbl(q: u32, rm: u32, len: u32, tbx: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (0b001110000 << 21) | (rm << 16) | (len << 13) | (tbx << 12) | (rn << 5) | rd
    }
    fn simd_ldst_multi(q: u32, post: u32, load: u32, rm: u32, opc: u32, size: u32, rn: u32, rt: u32) -> u32 {
        (q << 30) | (0b001100 << 24) | (post << 23) | (load << 22) | (rm << 16) | (opc << 12) | (size << 10) | (rn << 5) | rt
    }

    // ---- 34 Hardware Differential Tests ----

    #[test]
    fn diff_01_adds_subs_64_flags_edge_cases() {
        let cases: &[(u64, u64)] = &[
            (0, 0),
            (0, 1),
            (u64::MAX, 1),
            (i64::MAX as u64, 1),
            (i64::MIN as u64, i64::MIN as u64),
            (i64::MIN as u64, 1),
            (u64::MAX, u64::MAX),
            (0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000),
        ];
        for &(a, b) in cases {
            let mut r = DiffRegs::default();
            r.x[0] = a;
            r.x[1] = b;
            run_diff("adds64", &[add_sub_reg(1, 0, 1, 0, 1, 0, 0, 2)], r.clone(), None);
            run_diff("subs64", &[add_sub_reg(1, 1, 1, 0, 1, 0, 0, 2)], r, None);
        }
    }

    #[test]
    fn diff_02_adds_subs_32_flags_edge_cases() {
        let cases: &[(u64, u64)] = &[
            (0xdead_beef_0000_0000, 0xcafe_babe_0000_0000),
            (0x1111_0000_ffff_ffff, 0x2222_0000_0000_0001),
            (0x7fff_ffff, 1),
            (0x8000_0000, 0x8000_0000),
            (0x8000_0000, 1),
            (0, 1),
        ];
        for &(a, b) in cases {
            let mut r = DiffRegs::default();
            r.x[0] = a;
            r.x[1] = b;
            r.x[2] = u64::MAX; // verify 32-bit write zero-extends upper 32 bits
            run_diff("adds32", &[add_sub_reg(0, 0, 1, 0, 1, 0, 0, 2)], r.clone(), None);
            run_diff("subs32", &[add_sub_reg(0, 1, 1, 0, 1, 0, 0, 2)], r, None);
        }
    }

    #[test]
    fn diff_03_add_sub_imm_and_shift12() {
        let mut r = DiffRegs::default();
        r.x[0] = 0x1234_5678_9abc_def0;
        let code = [
            add_sub_imm(1, 0, 0, 0, 0xabc, 0, 1),
            add_sub_imm(1, 0, 1, 1, 0xfff, 1, 2),
            add_sub_imm(1, 1, 1, 1, 0x800, 2, 3),
            add_sub_imm(0, 1, 1, 0, 0xfff, 0, 4),
            add_sub_imm(1, 1, 1, 0, 0x100, 3, 31), // CMP X3, #0x100 (Rd=XZR)
        ];
        run_diff("add_sub_imm", &code, r, None);
    }

    #[test]
    fn diff_04_adc_adcs_sbc_sbcs() {
        let mut r = DiffRegs::default();
        r.x[0] = u64::MAX;
        r.x[1] = 1;
        r.x[2] = 10;
        r.x[3] = 20;
        r.x[4] = 0;
        r.x[5] = 5;
        let code = [
            add_sub_reg(1, 0, 1, 0, 1, 0, 0, 6),  // ADDS X6, X0, X1 (sets C=1)
            adc_sbc(1, 0, 1, 3, 2, 7),            // ADCS X7, X2, X3 (= 31, C=0)
            add_sub_reg(1, 1, 1, 0, 5, 0, 4, 8),  // SUBS X8, X4, X5 (sets C=0 borrow)
            adc_sbc(1, 1, 1, 3, 2, 9),            // SBCS X9, X2, X3 (10 - 20 - 1 = -11)
            adc_sbc(0, 0, 1, 3, 2, 10),           // ADCS W10, W2, W3
            adc_sbc(0, 1, 1, 3, 2, 11),           // SBCS W11, W2, W3
        ];
        run_diff("adc_sbc", &code, r, None);
    }

    #[test]
    fn diff_05_logical_imm_decode_bit_masks() {
        let mut r = DiffRegs::default();
        r.x[0] = 0x0123_4567_89ab_cdef;
        let code = [
            // 64-bit: N=1, immr=4, imms=15 -> 16-bit mask rotated right by 4
            log_imm(1, 0b00, 1, 4, 15, 0, 1), // AND
            // 64-bit repeating 8-bit pattern: N=0, imms=0b111001 (esize=8, s=1), immr=3
            log_imm(1, 0b01, 0, 3, 0b111001, 0, 2), // ORR
            // 64-bit repeating 16-bit pattern: N=0, imms=0b100101 (esize=16, s=5), immr=7
            log_imm(1, 0b10, 0, 7, 0b100101, 0, 3), // EOR
            // 64-bit repeating 2-bit pattern (0x5555...): N=0, imms=0b111100, immr=0
            log_imm(1, 0b11, 0, 0, 0b111100, 0, 4), // ANDS
            // 32-bit: N=0, imms=7, immr=12
            log_imm(0, 0b00, 0, 12, 7, 0, 5),       // AND W5, W0, #imm
            // 32-bit ANDS setting Z flag
            log_imm(0, 0b11, 0, 0, 0b111100, 0, 6), // ANDS W6, W0, #0x55555555
        ];
        run_diff("logical_imm", &code, r, None);
    }

    #[test]
    fn diff_06_logical_shifted_reg() {
        let mut r = DiffRegs::default();
        r.x[0] = 0xf0e1_d2c3_b4a5_9687;
        r.x[1] = 0x89ab_cdef_0123_4567;
        let code = [
            log_reg(1, 0b00, 0, 0, 1, 5, 0, 2),   // AND X2, X0, X1, LSL #5
            log_reg(1, 0b00, 1, 1, 1, 13, 0, 3),  // BIC X3, X0, X1, LSR #13
            log_reg(1, 0b01, 2, 0, 1, 7, 0, 4),   // ORR X4, X0, X1, ASR #7
            log_reg(1, 0b01, 3, 1, 1, 19, 0, 5),  // ORN X5, X0, X1, ROR #19
            log_reg(1, 0b10, 0, 1, 1, 3, 0, 6),   // EON X6, X0, X1, LSL #3
            log_reg(0, 0b11, 3, 1, 1, 11, 0, 7),  // BICS W7, W0, W1, ROR #11
        ];
        run_diff("logical_shifted_reg", &code, r, None);
    }

    #[test]
    fn diff_07_add_sub_extended_reg() {
        let mut r = DiffRegs::default();
        r.x[0] = 0x0000_0010_0000_0000;
        r.x[1] = 0x1234_5678_9abc_def0;
        let code = [
            add_sub_ext(1, 0, 0, 1, 0b000, 2, 0, 2), // UXTB #2
            add_sub_ext(1, 0, 0, 1, 0b001, 3, 0, 3), // UXTH #3
            add_sub_ext(1, 0, 0, 1, 0b010, 4, 0, 4), // UXTW #4
            add_sub_ext(1, 1, 1, 1, 0b100, 1, 0, 5), // SUBS SXTB #1
            add_sub_ext(1, 0, 1, 1, 0b101, 2, 0, 6), // ADDS SXTH #2
            add_sub_ext(1, 1, 1, 1, 0b110, 3, 0, 7), // SUBS SXTW #3
            add_sub_ext(0, 0, 1, 1, 0b100, 2, 0, 8), // 32-bit ADDS SXTB #2
        ];
        run_diff("add_sub_ext", &code, r, None);
    }

    #[test]
    fn diff_08_movz_movn_movk() {
        let mut r = DiffRegs::default();
        r.x[2] = 0xdead_beef_cafe_babe;
        let code = [
            mov_wide(1, 0b10, 0, 0x1234, 0), // MOVZ X0, #0x1234
            mov_wide(1, 0b11, 1, 0x5678, 0), // MOVK X0, #0x5678, LSL #16
            mov_wide(1, 0b11, 2, 0x9abc, 0), // MOVK X0, #0x9abc, LSL #32
            mov_wide(1, 0b11, 3, 0xdef0, 0), // MOVK X0, #0xdef0, LSL #48
            mov_wide(1, 0b00, 2, 0x55aa, 1), // MOVN X1, #0x55aa, LSL #32
            mov_wide(0, 0b00, 1, 0x1122, 2), // MOVN W2, #0x1122, LSL #16 (zero-ext!)
            mov_wide(0, 0b11, 0, 0x3344, 2), // MOVK W2, #0x3344
        ];
        run_diff("mov_wide", &code, r, None);
    }

    #[test]
    fn diff_09_sbfm_ubfm_bfm_64() {
        let mut r = DiffRegs::default();
        r.x[0] = 0xfedc_ba98_7654_3210;
        r.x[3] = 0x1111_2222_3333_4444;
        r.x[4] = 0xaaaa_bbbb_cccc_dddd;
        let code = [
            bitfield(1, 0b00, 1, 8, 23, 0, 1),  // SBFX X1, X0, #8, #16
            bitfield(1, 0b10, 1, 12, 27, 0, 2), // UBFX X2, X0, #12, #16
            bitfield(1, 0b01, 1, 56, 15, 0, 3), // BFI X3, X0, #8, #16
            bitfield(1, 0b01, 1, 16, 31, 0, 4), // BFXIL X4, X0, #16, #16
            bitfield(1, 0b00, 1, 0, 7, 0, 5),   // SXTB X5, W0
            bitfield(1, 0b00, 1, 0, 31, 0, 6),  // SXTW X6, W0
            bitfield(1, 0b10, 1, 59, 58, 0, 7), // LSL X7, X0, #5
            bitfield(1, 0b00, 1, 11, 63, 0, 8), // ASR X8, X0, #11
        ];
        run_diff("bitfield_64", &code, r, None);
    }

    #[test]
    fn diff_10_sbfm_ubfm_bfm_32() {
        let mut r = DiffRegs::default();
        r.x[0] = 0xffff_ffff_8765_4321;
        r.x[3] = 0xffff_ffff_1122_3344;
        let code = [
            bitfield(0, 0b00, 0, 4, 15, 0, 1),  // SBFX W1, W0, #4, #12
            bitfield(0, 0b10, 0, 8, 23, 0, 2),  // UBFX W2, W0, #8, #16
            bitfield(0, 0b01, 0, 24, 7, 0, 3),  // BFI W3, W0, #8, #8
            bitfield(0, 0b00, 0, 0, 15, 0, 4),  // SXTH W4, W0
        ];
        run_diff("bitfield_32", &code, r, None);
    }

    #[test]
    fn diff_11_extr_64_32() {
        let mut r = DiffRegs::default();
        r.x[0] = 0x0123_4567_89ab_cdef;
        r.x[1] = 0xfedc_ba98_7654_3210;
        let code = [
            extr(1, 1, 1, 0, 0, 2),  // EXTR X2, X0, X1, #0
            extr(1, 1, 1, 17, 0, 3), // EXTR X3, X0, X1, #17
            extr(1, 1, 0, 29, 0, 4), // ROR X4, X0, #29
            extr(0, 0, 1, 13, 0, 5), // EXTR W5, W0, W1, #13
            extr(0, 0, 0, 0, 0, 6),  // EXTR W6, W0, W0, #0
        ];
        run_diff("extr", &code, r, None);
    }

    #[test]
    fn diff_12_adr_adrp() {
        let r = DiffRegs::default();
        let code = [
            adr_adrp(0, 0x123, 0),    // ADR X0, #+0x123
            adr_adrp(0, -0x456, 1),   // ADR X1, #-0x456
            adr_adrp(1, 5, 2),        // ADRP X2, #+5 pages
            adr_adrp(1, -3, 3),       // ADRP X3, #-3 pages
        ];
        run_diff("adr_adrp", &code, r, None);
    }

    #[test]
    fn diff_13_csel_csinc_csinv_csneg_all_conds() {
        let mut r = DiffRegs::default();
        r.x[0] = 0x1111_2222_3333_4444;
        r.x[1] = 0x5555_6666_7777_8888;
        // Test across multiple NZCV combinations including AL(14) and NV(15)
        for flags in [0x0u64, 0x4, 0x8, 0x9, 0x2, 0x6, 0xa, 0xf] {
            r.nzcv = flags << 28;
            let code = [
                csel(1, 0, 1, 0b0000, 0, 0, 2),  // CSEL EQ
                csel(1, 0, 1, 0b0001, 1, 0, 3),  // CSINC NE
                csel(1, 1, 1, 0b1000, 0, 0, 4),  // CSINV HI
                csel(1, 1, 1, 0b1010, 1, 0, 5),  // CSNEG GE
                csel(0, 1, 1, 0b1100, 1, 0, 6),  // CSNEG 32-bit GT
                csel(1, 0, 1, 0b1110, 0, 0, 7),  // CSEL AL
                csel(1, 0, 1, 0b1111, 0, 0, 8),  // CSEL NV (must ALSO select Xn!)
            ];
            run_diff("csel", &code, r.clone(), None);
        }
    }

    #[test]
    fn diff_14_ccmp_ccmn() {
        let mut r = DiffRegs::default();
        r.x[0] = 100;
        r.x[1] = 200;
        r.nzcv = 0x4000_0000; // Z=1 (EQ holds)
        let code = [
            ccmp(1, 1, 1, 0b0000, 0, 0, 0b0101), // CCMP X0, X1, #5, EQ (taken -> compares 100 vs 200)
            csel(1, 0, 1, 0b1011, 1, 0, 2),      // observe LT flag
            ccmp(1, 1, 15, 0b0000, 1, 0, 0b1010), // CCMP X0, #15, #10, EQ (not taken -> sets nzcv=1010)
            csel(1, 0, 1, 0b0100, 0, 0, 3),      // observe MI flag
            ccmp(0, 0, 1, 0b0100, 0, 0, 0b0011), // CCMN W0, W1, #3, MI (taken)
        ];
        run_diff("ccmp_ccmn", &code, r, None);
    }

    #[test]
    fn diff_15_madd_msub_smaddl_umaddl() {
        let mut r = DiffRegs::default();
        r.x[0] = 0xffff_ffff_ffff_fff5; // -11
        r.x[1] = 0x0000_0000_1234_5678;
        r.x[2] = 0x0000_1000_0000_0007;
        let code = [
            dp3(1, 0b000, 1, 0, 2, 0, 3), // MADD X3, X0, X1, X2
            dp3(1, 0b000, 1, 1, 2, 0, 4), // MSUB X4, X0, X1, X2
            dp3(0, 0b000, 1, 0, 2, 0, 5), // MADD W5, W0, W1, W2
            dp3(1, 0b001, 1, 0, 2, 0, 6), // SMADDL X6, W0, W1, X2
            dp3(1, 0b001, 1, 1, 2, 0, 7), // SMSUBL X7, W0, W1, X2
            dp3(1, 0b101, 1, 0, 2, 0, 8), // UMADDL X8, W0, W1, X2
            dp3(1, 0b101, 1, 1, 2, 0, 9), // UMSUBL X9, W0, W1, X2
        ];
        run_diff("mul_3src", &code, r, None);
    }

    #[test]
    fn diff_16_smulh_umulh() {
        let mut r = DiffRegs::default();
        r.x[0] = 0xf123_4567_89ab_cdef;
        r.x[1] = 0x7fed_cba9_8765_4321;
        r.x[2] = i64::MIN as u64;
        r.x[3] = i64::MIN as u64;
        let code = [
            dp3(1, 0b010, 1, 0, 31, 0, 4), // SMULH X4, X0, X1
            dp3(1, 0b110, 1, 0, 31, 0, 5), // UMULH X5, X0, X1
            dp3(1, 0b010, 3, 0, 31, 2, 6), // SMULH X6, MIN, MIN
            dp3(1, 0b110, 3, 0, 31, 2, 7), // UMULH X7, MIN, MIN
        ];
        run_diff("smulh_umulh", &code, r, None);
    }

    #[test]
    fn diff_17_sdiv_udiv_edge_cases() {
        let mut r = DiffRegs::default();
        r.x[0] = i64::MIN as u64;
        r.x[1] = u64::MAX; // -1
        r.x[2] = 0;
        r.x[3] = 0x8000_0000; // i32::MIN
        r.x[4] = (-1234567i64) as u64;
        r.x[5] = 37;
        let code = [
            dp2(1, 1, 0b000011, 0, 6),  // SDIV X6, MIN, -1 -> MIN
            dp2(1, 2, 0b000011, 0, 7),  // SDIV X7, MIN, 0  -> 0
            dp2(1, 2, 0b000010, 0, 8),  // UDIV X8, MIN, 0  -> 0
            dp2(0, 1, 0b000011, 3, 9),  // SDIV W9, i32::MIN, -1 -> i32::MIN
            dp2(1, 5, 0b000011, 4, 10), // SDIV X10, -1234567, 37
            dp2(1, 5, 0b000010, 4, 11), // UDIV X11, (-1234567 as u64), 37
        ];
        run_diff("sdiv_udiv", &code, r, None);
    }

    #[test]
    fn diff_18_var_shifts_and_bitops() {
        let mut r = DiffRegs::default();
        r.x[0] = 0x8000_1234_5678_9abc;
        r.x[1] = 135; // tests modulo 64 / modulo 32!
        r.x[2] = 0xffff_ff00_0000_0000;
        r.x[3] = 0;
        let code = [
            dp2(1, 1, 0b001000, 0, 4),  // LSLV X4, X0, X1
            dp2(1, 1, 0b001001, 0, 5),  // LSRV X5, X0, X1
            dp2(1, 1, 0b001010, 0, 6),  // ASRV X6, X0, X1
            dp2(1, 1, 0b001011, 0, 7),  // RORV X7, X0, X1
            dp1(1, 0b000000, 0, 8),     // RBIT X8, X0
            dp1(1, 0b000001, 0, 9),     // REV16 X9, X0
            dp1(1, 0b000010, 0, 10),    // REV32 X10, X0
            dp1(1, 0b000011, 0, 11),    // REV X11, X0
            dp1(1, 0b000100, 3, 12),    // CLZ X12, 0 (=64)
            dp1(1, 0b000101, 2, 13),    // CLS X13, X2
            dp1(0, 0b000101, 3, 15),    // CLS W15, 0 (=31)
        ];
        run_diff("shifts_bitops", &code, r, None);
    }

    #[test]
    fn diff_19_crc32_and_crc32c() {
        let mut r = DiffRegs::default();
        r.x[0] = 0xffff_ffff;
        r.x[1] = 0x0123_4567_89ab_cdef;
        let code = [
            dp2(0, 1, 0b010000, 0, 2), // CRC32B
            dp2(0, 1, 0b010001, 2, 3), // CRC32H
            dp2(0, 1, 0b010010, 3, 4), // CRC32W
            dp2(1, 1, 0b010011, 4, 5), // CRC32X
            dp2(0, 1, 0b010100, 0, 6), // CRC32CB
            dp2(0, 1, 0b010101, 6, 7), // CRC32CH
            dp2(0, 1, 0b010110, 7, 8), // CRC32CW
            dp2(1, 1, 0b010111, 8, 9), // CRC32CX
        ];
        run_diff("crc32", &code, r, None);
    }

    #[test]
    fn diff_20_branches_loop_bl_tbz_cbz() {
        // Compute sum of i=1..10 using B.cond, CBZ, TBZ, and a BL helper that doubles X1!
        let mut r = DiffRegs::default();
        r.x[0] = 0;  // acc
        r.x[1] = 10; // counter
        let code = [
            // 0: loop:
            cbz(1, 0, 6, 1),                      // if X1 == 0 -> jump to 6 (done)
            tbz(1, 0, 2, 1),                      // if bit 0 of X1 is 1 (odd) -> jump to 3
            add_sub_reg(1, 0, 0, 0, 1, 0, 0, 0),  // 2: X0 += X1 (even)
            // 3:
            add_sub_reg(1, 0, 0, 0, 1, 0, 0, 0),  // 3: X0 += X1
            add_sub_imm(1, 1, 1, 0, 1, 1, 1),     // 4: SUBS X1, X1, #1
            b_cond(-5, 0b0001),                   // 5: B.NE loop (back to 0)
            // 6: done: call helper at index 8
            b_imm(1, 2),                          // 6: BL +2 (to index 8)
            b_imm(0, 3),                          // 7: B +3 (skip helper to epilogue index 10)
            // 8: helper: X0 = X0 * 3; RET
            add_sub_reg(1, 0, 0, 0, 0, 1, 0, 0),  // 8: ADD X0, X0, X0, LSL #1
            0xd65f_03c0,                          // 9: RET
        ];
        let (res, _) = run_diff("branches", &code, r, None);
        // evens (2+4+6+8+10=30)*2 + odds (1+3+5+7+9=25) = 85; * 3 = 255
        assert_eq!(res.x[0], 255);
    }

    #[test]
    fn diff_21_ldr_str_all_modes_and_sign_ext() {
        let mut init_mem = vec![0u8; 256];
        for (i, b) in init_mem.iter_mut().enumerate() {
            *b = (0xf0u8).wrapping_add(i as u8);
        }
        let mut r = DiffRegs::default();
        r.x[0] = 0x1122_3344_5566_7788;
        r.x[1] = 16; // index reg
        let code = [
            ldst_uimm(3, 0, 0b00, 1, 14, 0),         // STR X0, [X14, #8]
            ldst_imm9(3, 0, 0b01, 8, 0b00, 14, 2),   // LDUR X2, [X14, #8]
            ldst_imm9(0, 0, 0b10, 0, 0b00, 14, 3),   // LDURSB X3, [X14, #0] (sign-ext to 64!)
            ldst_imm9(0, 0, 0b11, 0, 0b00, 14, 4),   // LDURSB W4, [X14, #0] (sign-ext to 32, zero-ext to 64!)
            ldst_imm9(1, 0, 0b10, 0, 0b00, 14, 5),   // LDURSH X5, [X14, #0]
            ldst_imm9(1, 0, 0b11, 0, 0b00, 14, 6),   // LDURSH W6, [X14, #0]
            ldst_imm9(2, 0, 0b10, 0, 0b00, 14, 7),   // LDURSW X7, [X14, #0]
            ldst_imm9(3, 0, 0b00, 32, 0b11, 14, 0),  // STR X0, [X14, #32]! (pre-index)
            ldst_imm9(3, 0, 0b01, 16, 0b01, 14, 8),  // LDR X8, [X14], #16 (post-index)
            ldst_reg(2, 0, 0b01, 1, 0b011, 1, 14, 9), // LDR W9, [X14, X1, LSL #2]
        ];
        run_diff("ldr_str_all", &code, r, Some(&init_mem));
    }

    #[test]
    fn diff_22_ldp_stp_pre_post_offset_ldpsw() {
        let mut init_mem = vec![0u8; 256];
        for (i, b) in init_mem.iter_mut().enumerate() {
            *b = (0x80u8).wrapping_add(i as u8);
        }
        let mut r = DiffRegs::default();
        r.x[0] = 0xaaaa_bbbb_cccc_dddd;
        r.x[1] = 0x1111_2222_3333_4444;
        r.v[0] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
        r.v[1] = 0xf1f2_f3f4_f5f6_f7f8_f9fa_fbfc_fdfe_ff00;
        let code = [
            ldst_pair(0b10, 0, 0b11, 0, 2, 1, 14, 0),  // STP X0, X1, [X14, #16]! (pre)
            ldst_pair(0b10, 0, 0b01, 1, 4, 3, 14, 2),  // LDP X2, X3, [X14], #32 (post)
            ldst_pair(0b01, 0, 0b10, 1, 0, 5, 14, 4),  // LDPSW X4, X5, [X14, #0]
            ldst_pair(0b10, 1, 0b10, 0, 2, 1, 14, 0),  // STP Q0, Q1, [X14, #32]
            ldst_pair(0b10, 1, 0b10, 1, 2, 3, 14, 2),  // LDP Q2, Q3, [X14, #32]
        ];
        run_diff("ldp_stp", &code, r, Some(&init_mem));
    }

    #[test]
    fn diff_23_ldxr_stxr_ldar_stlr() {
        let mut init_mem = vec![0u8; 256];
        init_mem[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        let mut r = DiffRegs::default();
        r.x[0] = 0x99aa_bbcc_ddee_ff00;
        let code = [
            (0b11 << 30) | (0b001000_0_1_0 << 21) | (31 << 16) | (1 << 15) | (31 << 10) | (14 << 5) | 1, // LDAXR X1, [X14]
            (0b11 << 30) | (0b001000_0_0_0 << 21) | (2 << 16) | (1 << 15) | (31 << 10) | (14 << 5) | 0,  // STLXR W2, X0, [X14]
            (0b11 << 30) | (0b001000_1_1_0 << 21) | (31 << 16) | (1 << 15) | (31 << 10) | (14 << 5) | 3, // LDAR X3, [X14]
            (0b10 << 30) | (0b001000_1_0_0 << 21) | (31 << 16) | (1 << 15) | (31 << 10) | (14 << 5) | 1, // STLR W1, [X14]
        ];
        run_diff("excl_ordered", &code, r, Some(&init_mem));
    }

    #[test]
    fn diff_24_lse_cas_casp() {
        let mut init_mem = vec![0u8; 256];
        init_mem[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        init_mem[8..16].copy_from_slice(&0xaaaa_bbbb_cccc_ddddu64.to_le_bytes());
        let mut r = DiffRegs::default();
        r.x[0] = 0x1122_3344_5566_7788; // matches [X14]
        r.x[1] = 0xdead_beef_cafe_babe; // new value
        r.x[2] = 0x0000_0000_1234_5678; // does NOT match [X14] after swap
        r.x[3] = 0x9999_9999_9999_9999;
        r.x[4] = 0xdead_beef_cafe_babe; // CASP expected lo
        r.x[5] = 0xaaaa_bbbb_cccc_dddd; // CASP expected hi
        r.x[6] = 0x0101_0202_0303_0404; // CASP new lo
        r.x[7] = 0x0505_0606_0707_0808; // CASP new hi
        let code = [
            cas(3, 1, 0, 1, 14, 1),  // CASAL X0, X1, [X14] -> succeeds!
            cas(3, 1, 2, 1, 14, 3),  // CASAL X2, X3, [X14] -> fails, X2 gets old value
            casp(1, 1, 4, 1, 14, 6), // CASPAL X4, X5, X6, X7, [X14] -> succeeds!
            cas(0, 0, 8, 0, 14, 9),  // CASB W8, W9, [X14] -> fails, W8 gets byte 0x04
        ];
        run_diff("lse_cas_casp", &code, r, Some(&init_mem));
    }

    #[test]
    fn diff_25_lse_swp_ldadd_bitwise_minmax() {
        let mut init_mem = vec![0u8; 256];
        init_mem[0..8].copy_from_slice(&100u64.to_le_bytes());
        let mut r = DiffRegs::default();
        r.x[0] = 50;
        r.x[1] = 0x0f;
        r.x[2] = 0xf0;
        r.x[3] = (-20i64) as u64;
        r.x[4] = 0x1234_5678_9abc_def0;
        let code = [
            lse_amo(3, 0b11, 0, 0, 0b000, 14, 5),  // LDADDAL X0, X5, [X14] (100 -> 150)
            lse_amo(3, 0b11, 1, 0, 0b001, 14, 6),  // LDCLRAL X1, X6, [X14]
            lse_amo(3, 0b11, 2, 0, 0b010, 14, 7),  // LDEORAL X2, X7, [X14]
            lse_amo(3, 0b11, 1, 0, 0b011, 14, 8),  // LDSETAL X1, X8, [X14]
            lse_amo(3, 0b11, 3, 0, 0b100, 14, 9),  // LDSMAXAL X3, X9, [X14]
            lse_amo(3, 0b11, 3, 0, 0b101, 14, 10), // LDSMINAL X3, X10, [X14] (-20)
            lse_amo(3, 0b11, 0, 0, 0b110, 14, 11), // LDUMAXAL X0, X11, [X14]
            lse_amo(3, 0b11, 0, 0, 0b111, 14, 12), // LDUMINAL X0, X12, [X14]
            lse_amo(3, 0b11, 4, 1, 0b000, 14, 13), // SWPAL X4, X13, [X14]
        ];
        run_diff("lse_atomics", &code, r, Some(&init_mem));
    }

    #[test]
    fn diff_26_dc_zva() {
        let mut init_mem = vec![0xaau8; 256];
        let r = DiffRegs::default();
        // DC ZVA, X0 with X0 = X14 + 77 (unaligned -> zeros bytes 64..128!)
        let code = [
            add_sub_imm(1, 0, 0, 0, 77, 14, 0),
            0xd50b_7420, // DC ZVA, X0
        ];
        let (_, mem) = run_diff("dc_zva", &code, r, Some(&init_mem));
        assert!(mem[..64].iter().all(|&b| b == 0xaa));
        assert!(mem[64..128].iter().all(|&b| b == 0x00));
        assert!(mem[128..256].iter().all(|&b| b == 0xaa));
        let _ = &mut init_mem;
    }

    #[test]
    fn diff_27_fp_arith_and_3src() {
        let mut r = DiffRegs::default();
        r.v[0] = (3.5f64).to_bits() as u128;
        r.v[1] = (-2.25f64).to_bits() as u128;
        r.v[2] = (10.125f64).to_bits() as u128;
        let code = [
            fp_2src(0b01, 1, 0b0010, 0, 3),       // FADD D3, D0, D1
            fp_2src(0b01, 1, 0b0000, 3, 3),       // FMUL D3, D3, D1
            fp_3src(0b01, 0, 1, 0, 2, 0, 3),      // FMADD D3, D0, D1, D2
            fp_1src(0b01, 0b000001, 1, 1),        // FABS D1, D1
            fp_1src(0b01, 0b000011, 1, 2),        // FSQRT D2, D1
            fp_2src(0b01, 2, 0b0001, 3, 0),       // FDIV D0, D3, D2
            fp_2src(0b01, 1, 0b0100, 0, 3),       // FMAX D3, D0, D1
        ];
        run_diff("fp_arith", &code, r, None);
    }

    #[test]
    fn diff_28_fp_cmp_ccmp_csel() {
        let mut r = DiffRegs::default();
        r.v[0] = (1.5f64).to_bits() as u128;
        r.v[1] = (2.5f64).to_bits() as u128;
        r.v[2] = f64::NAN.to_bits() as u128;
        // 1.5 < 2.5 -> MI/LT -> FCSEL selects D0
        let code1 = [
            fp_cmp(0b01, 1, 0, 0b00), // FCMP D0, D1
            (0b00011110 << 24) | (0b01 << 22) | (1 << 21) | (1 << 16) | (0b1011 << 12) | (0b11 << 10) | (0 << 5) | 3, // FCSEL D3, D0, D1, LT
        ];
        run_diff("fp_cmp_lt", &code1, r.clone(), None);
        // NaN compare -> NZCV = 0011 (C=1, V=1)
        let code2 = [fp_cmp(0b01, 2, 0, 0b00)];
        let (res, _) = run_diff("fp_cmp_nan", &code2, r, None);
        assert_eq!(res.nzcv, 0x3000_0000);
    }

    #[test]
    fn diff_29_fp_conversions_fmov_frint() {
        let mut r = DiffRegs::default();
        r.x[0] = (-42i64) as u64;
        r.x[1] = 0xdead_beef_cafe_babe;
        r.v[2] = (-3.75f64).to_bits() as u128;
        let code = [
            fp_int_conv(1, 0b01, 0b00, 0b010, 0, 0), // SCVTF D0, X0 (-42.0)
            fp_imm(0b01, 0x70, 1),                   // FMOV D1, #1.0
            fp_2src(0b01, 1, 0b0010, 0, 0),          // FADD D0, D0, D1 (-41.0)
            fp_int_conv(1, 0b01, 0b11, 0b000, 2, 2), // FCVTZS X2, D2 (-3)
            fp_int_conv(1, 0b01, 0b00, 0b100, 2, 3), // FCVTAS X3, D2 (-4)
            fp_int_conv(1, 0b01, 0b01, 0b000, 2, 4), // FCVTPS X4, D2 (-3)
            fp_int_conv(1, 0b01, 0b10, 0b000, 2, 5), // FCVTMS X5, D2 (-4)
            fp_int_conv(1, 0b01, 0b00, 0b000, 2, 6), // FCVTNS X6, D2 (-4)
            fp_1src(0b01, 0b000100, 2, 3),           // FCVT S3, D2
            fp_int_conv(0, 0b00, 0b00, 0b110, 3, 7), // FMOV W7, S3
            fp_int_conv(1, 0b10, 0b01, 0b111, 1, 0), // FMOV V0.D[1], X1
            fp_int_conv(1, 0b10, 0b01, 0b110, 0, 8), // FMOV X8, V0.D[1]
            fp_1src(0b01, 0b001010, 2, 2),           // FRINTM D2, D2 (-4.0)
        ];
        run_diff("fp_conv", &code, r, None);
    }

    #[test]
    fn diff_30_neon_movi_mvni_orr_bic_imm() {
        let r = DiffRegs::default();
        let code = [
            simd_mod_imm(1, 0, 0xab, 0b1110, 0), // MOVI V0.16B, #0xab
            simd_mod_imm(1, 1, 0x55, 0b0000, 1), // MVNI V1.4S, #0x55
            simd_mod_imm(1, 0, 0x0f, 0b0011, 1), // ORR V1.4S, #0x0f, LSL #8
            simd_mod_imm(1, 1, 0xf0, 0b0101, 0), // BIC V0.4S, #0xf0, LSL #16
            simd_mod_imm(1, 1, 0b1010_0101, 0b1110, 2), // MOVI V2.2D, #0xff00ff0000ff00ff
            simd_mod_imm(0, 0, 0x3c, 0b1100, 3), // MOVI V3.2S, #0x3c, MSL #8 (Q=0 zeros upper 64!)
        ];
        run_diff("neon_mod_imm", &code, r, None);
    }

    #[test]
    fn diff_31_neon_dup_ins_umov_smov() {
        let mut r = DiffRegs::default();
        r.x[0] = 0xdead_beef_cafe_80f5;
        r.v[0] = 0x0102_0304_0506_0708_f1f2_f3f4_f5f6_f7f8;
        let code = [
            simd_copy(1, 0, 0b00001, 0b0001, 0, 1), // DUP V1.16B, W0
            simd_copy(1, 0, 0b01010, 0b0000, 0, 2), // DUP V2.8H, V0.H[2]
            simd_copy(1, 0, 0b01100, 0b0011, 0, 1), // INS V1.S[1], W0
            simd_copy(1, 1, 0b11000, 0b0000, 0, 2), // INS V2.D[1], V0.D[0]
            simd_copy(0, 0, 0b00011, 0b0111, 0, 1), // UMOV W1, V0.B[1]
            simd_copy(1, 0, 0b00011, 0b0101, 0, 2), // SMOV X2, V0.B[1] (sign-ext!)
            simd_copy(1, 0, 0b11000, 0b0111, 0, 3), // UMOV X3, V0.D[1]
        ];
        run_diff("neon_copy", &code, r, None);
    }

    #[test]
    fn diff_32_neon_bitwise_bsl_bit_bif() {
        let mut r = DiffRegs::default();
        r.v[0] = 0xf0f0_0f0f_aaaa_5555_1234_5678_9abc_def0;
        r.v[1] = 0x00ff_ff00_1122_3344_5566_7788_99aa_bbcc;
        r.v[2] = 0x0f0f_f0f0_ffff_0000_0000_ffff_0f0f_f0f0;
        r.v[3] = 0x3333_cccc_5555_aaaa_7777_8888_1111_eeee;
        let code = [
            simd_3same(1, 1, 0b01, 1, 0b00011, 0, 2), // BSL V2.16B, V0.16B, V1.16B
            simd_3same(1, 1, 0b10, 1, 0b00011, 0, 3), // BIT V3.16B, V0.16B, V1.16B
            simd_3same(1, 1, 0b11, 2, 0b00011, 1, 0), // BIF V0.16B, V1.16B, V2.16B
            simd_3same(1, 1, 0b00, 3, 0b00011, 2, 1), // EOR V1.16B, V2.16B, V3.16B
            simd_2misc(1, 1, 0b00, 0b00101, 1, 1),    // NOT V1.16B, V1.16B
        ];
        run_diff("neon_bitwise", &code, r, None);
    }

    #[test]
    fn diff_33_neon_arith_cmp_minmax_across_cnt() {
        let mut r = DiffRegs::default();
        r.v[0] = 0x01ff_807f_0510_2030_0040_5060_7080_90a0;
        r.v[1] = 0x0102_807f_0411_2031_0040_5160_7180_90a1;
        let code = [
            simd_3same(1, 1, 0b00, 1, 0b10001, 0, 2), // CMEQ V2.16B, V0.16B, V1.16B
            simd_across(1, 1, 0b00, 0b01010, 2, 3),   // UMAXV B3, V2.16B
            simd_2misc(1, 0, 0b00, 0b00101, 0, 2),    // CNT V2.16B, V0.16B
            simd_across(1, 0, 0b00, 0b11011, 2, 2),   // ADDV B2, V2.16B (total popcount of V0!)
            simd_3same(1, 0, 0b01, 1, 0b10000, 0, 3), // ADD V3.8H, V0.8H, V1.8H
            simd_3same(1, 0, 0b10, 1, 0b10011, 0, 0), // MUL V0.4S, V0.4S, V1.4S
            simd_3same(1, 0, 0b00, 1, 0b00110, 0, 1), // CMGT V1.16B, V0.16B, V1.16B
        ];
        run_diff("neon_arith_across", &code, r, None);
    }

    #[test]
    fn diff_34_neon_shifts_xtn_ext_perm_tbl_ld1_st1() {
        let mut init_mem = vec![0u8; 256];
        for (i, b) in init_mem.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut r = DiffRegs::default();
        r.v[2] = 0x0001_0203_0405_0607_0809_0a0b_0c0d_ff10; // indices (0xff out of range!)
        r.v[3] = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_1111_2222;
        let code = [
            simd_ldst_multi(1, 1, 1, 31, 0b1010, 0b00, 14, 0), // LD1 {V0.16B, V1.16B}, [X14], #32
            simd_tbl(1, 2, 1, 1, 0, 3),                        // TBX V3.16B, {V0.16B, V1.16B}, V2.16B
            simd_perm(1, 0b00, 1, 0b011, 0, 2),                // ZIP1 V2.16B, V0.16B, V1.16B
            simd_ext(1, 1, 5, 0, 0),                           // EXT V0.16B, V0.16B, V1.16B, #5
            simd_shift(0, 1, 0b0010, 0b011, 0b10100, 0, 1),    // USHLL V1.4S, V0.4H, #3
            simd_2misc(0, 0, 0b01, 0b10010, 1, 1),             // XTN V1.4H, V1.4S
            simd_ldst_multi(1, 0, 0, 0, 0b0111, 0b00, 14, 3),  // ST1 {V3.16B}, [X14]
        ];
        run_diff("neon_shifts_perm_tbl_ld1", &code, r, Some(&init_mem));
    }

    #[test]
    fn diff_35_neon_fp_vector_arith_and_2misc() {
        let mut r = DiffRegs::default();
        let f0: [f32; 4] = [1.5, -2.25, 4.0, 9.0];
        let f1: [f32; 4] = [0.5, 3.0, -1.5, 2.0];
        let mut b0 = [0u8; 16];
        let mut b1 = [0u8; 16];
        for i in 0..4 {
            b0[i * 4..(i + 1) * 4].copy_from_slice(&f0[i].to_bits().to_le_bytes());
            b1[i * 4..(i + 1) * 4].copy_from_slice(&f1[i].to_bits().to_le_bytes());
        }
        r.v[0] = u128::from_le_bytes(b0);
        r.v[1] = u128::from_le_bytes(b1);
        let code = [
            simd_3same(1, 0, 0b00, 1, 0b11010, 0, 2), // FADD V2.4S, V0.4S, V1.4S
            simd_3same(1, 1, 0b00, 1, 0b11011, 2, 2), // FMUL V2.4S, V2.4S, V1.4S
            simd_2misc(1, 0, 0b10, 0b01111, 2, 3),    // FABS V3.4S, V2.4S
            simd_2misc(1, 1, 0b10, 0b11111, 3, 3),    // FSQRT V3.4S, V3.4S
            simd_2misc(1, 0, 0b10, 0b11011, 2, 0),    // FCVTZS V0.4S, V2.4S
            simd_2misc(1, 0, 0b00, 0b11101, 0, 0),    // SCVTF V0.4S, V0.4S
            simd_across(1, 1, 0b00, 0b01111, 3, 1),   // FMAXV S1, V3.4S
            simd_across(1, 1, 0b10, 0b01111, 3, 2),   // FMINV S2, V3.4S
        ];
        run_diff("neon_fp_vec", &code, r, None);
    }

    #[test]
    fn diff_36_neon_shifts_shl_ushr_sshr_sshll() {
        let mut r = DiffRegs::default();
        r.v[0] = 0xf0e1_d2c3_807f_0102_fffe_8000_1234_5678;
        let code = [
            simd_shift(1, 0, 0b0010, 0b011, 0b01010, 0, 1), // SHL V1.8H, V0.8H, #3
            simd_shift(1, 1, 0b0010, 0b101, 0b00000, 0, 2), // USHR V2.8H, V0.8H, #11 (32-21=11)
            simd_shift(1, 0, 0b0010, 0b101, 0b00000, 0, 3), // SSHR V3.8H, V0.8H, #11
            simd_shift(0, 0, 0b0010, 0b010, 0b10100, 0, 1), // SSHLL V1.4S, V0.4H, #2
            simd_shift(1, 1, 0b0010, 0b100, 0b10100, 0, 2), // USHLL2 V2.4S, V0.8H, #4
            simd_2misc(1, 0, 0b01, 0b10010, 2, 3),          // XTN2 V3.8H, V2.4S
        ];
        run_diff("neon_shifts", &code, r, None);
    }

    #[test]
    fn diff_37_neon_rev_uzp_zip_trn() {
        let mut r = DiffRegs::default();
        r.v[0] = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
        r.v[1] = 0xfffe_fdfc_fbfa_f9f8_f7f6_f5f4_f3f2_f1f0;
        let code = [
            simd_2misc(1, 0, 0b00, 0b00000, 0, 2), // REV64 V2.16B, V0.16B
            simd_2misc(1, 1, 0b00, 0b00000, 1, 3), // REV32 V3.16B, V1.16B
            simd_2misc(1, 0, 0b00, 0b00001, 2, 2), // REV16 V2.16B, V2.16B
            simd_perm(1, 0b00, 1, 0b001, 0, 2),    // UZP1 V2.16B, V0.16B, V1.16B
            simd_perm(1, 0b00, 1, 0b101, 0, 3),    // UZP2 V3.16B, V0.16B, V1.16B
            simd_perm(1, 0b01, 3, 0b010, 2, 0),    // TRN1 V0.8H, V2.8H, V3.8H
            simd_perm(1, 0b01, 3, 0b110, 2, 1),    // TRN2 V1.8H, V2.8H, V3.8H
            simd_perm(1, 0b10, 1, 0b111, 0, 2),    // ZIP2 V2.4S, V0.4S, V1.4S
        ];
        run_diff("neon_rev_perm", &code, r, None);
    }

    #[test]
    fn diff_38_neon_ld1_st1_single_and_ld1r() {
        let mut init_mem = vec![0u8; 256];
        for (i, b) in init_mem.iter_mut().enumerate() {
            *b = (0x30u8).wrapping_add(i as u8);
        }
        let mut r = DiffRegs::default();
        r.v[0] = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_1111_2222;
        let code = [
            // LD1 {V0.S}[2], [X14], #4 -> Q=1, post=1, L=1, R=0, Rm=31, opc=100, S=0, size=00
            (1 << 30) | (0b001101 << 24) | (1 << 23) | (1 << 22) | (31 << 16) | (0b100 << 13) | (14 << 5) | 0,
            // LD1R {V1.4S}, [X14] -> Q=1, post=0, L=1, R=0, Rm=0, opc=110, S=0, size=10
            (1 << 30) | (0b001101 << 24) | (1 << 22) | (0b110 << 13) | (0b10 << 10) | (14 << 5) | 1,
            // ST1 {V0.S}[2], [X14] -> Q=1, post=0, L=0, R=0, Rm=0, opc=100, S=0, size=00
            (1 << 30) | (0b001101 << 24) | (0b100 << 13) | (14 << 5) | 0,
        ];
        run_diff("neon_ld1_single_ld1r", &code, r, Some(&init_mem));
    }

    #[test]
    fn diff_39_ldr_literal_gpr_and_simd() {
        let r = DiffRegs::default();
        // Skip literal pool at words 5..9 using B
        let code = [
            (0b00 << 30) | (0b011000 << 24) | (5 << 5) | 0,           // 0: LDR W0, +5 words (word 5)
            (0b01 << 30) | (0b011000 << 24) | (4 << 5) | 1,           // 1: LDR X1, +4 words (words 5..7)
            (0b10 << 30) | (0b011000 << 24) | (3 << 5) | 2,           // 2: LDRSW X2, +3 words (word 5, sign-ext!)
            (0b10 << 30) | (0b011100 << 24) | (2 << 5) | 0,           // 3: LDR Q0, +2 words (words 5..9)
            b_imm(0, 5),                                               // 4: B +5 (jump to epilogue at word 9)
            0x89ab_cdef,                                               // 5: literal word 0 (negative as i32!)
            0x0123_4567,                                               // 6: literal word 1
            0xdead_beef,                                               // 7: literal word 2
            0xcafe_babe,                                               // 8: literal word 3
        ];
        run_diff("ldr_literal", &code, r, None);
    }

    #[test]
    fn diff_40_darwin_simd_memchr_pattern() {
        // Realistic Darwin libsystem_platform SIMD memchr check on 16-byte chunk:
        // Find index of byte 0x00 in "hello_ios\0abcdef"
        let mut init_mem = vec![0u8; 64];
        init_mem[..16].copy_from_slice(b"hello_ios\0abcdef");
        let r = DiffRegs::default();
        let code = [
            simd_ldst_multi(1, 0, 1, 0, 0b0111, 0b00, 14, 0), // LD1 {V0.16B}, [X14]
            simd_2misc(1, 0, 0b00, 0b01001, 0, 1),            // CMEQ V1.16B, V0.16B, #0
            simd_across(1, 1, 0b00, 0b01010, 1, 2),           // UMAXV B2, V1.16B (0xff iff NUL found)
            simd_copy(0, 0, 0b00001, 0b0111, 2, 0),           // UMOV W0, V2.B[0]
            simd_copy(1, 0, 0b01000, 0b0111, 1, 1),           // UMOV X1, V1.D[0]
            simd_copy(1, 0, 0b11000, 0b0111, 1, 2),           // UMOV X2, V1.D[1]
            dp1(1, 0b000000, 2, 3),                           // RBIT X3, X2
            dp1(1, 0b000100, 3, 4),                           // CLZ X4, X3 (offset in upper 8 bytes * 8)
        ];
        let (res, _) = run_diff("darwin_simd_memchr", &code, r, Some(&init_mem));
        assert_eq!(res.x[0], 0xff); // NUL found
        assert_eq!(res.x[1], 0);    // Not in bytes 0..8
        assert_eq!(res.x[4] / 8 + 8, 9); // NUL is at byte index 9!
    }
}

// ---- Platform-independent CPU control flow & exception tests ----

#[test]
fn test_cpu_svc_brk_break_fault_undefined() {
    let mut cpu = Cpu::new();
    let base = 0x1_0000_0000u64;
    cpu.mem
        .map_anon(base, PAGE_SIZE as u64, PROT_R | PROT_W | PROT_X)
        .unwrap();

    let prog: [u32; 5] = [
        0xd503_201f, // 0: NOP
        0xd400_1001, // 4: SVC #0x80 (Darwin syscall!)
        0xd503_201f, // 8: NOP
        0xd420_0020, // 12: BRK #1
        0x0000_0000, // 16: UDF #0
    ];
    for (i, &w) in prog.iter().enumerate() {
        cpu.mem.write32(base + (i as u64) * 4, w).unwrap();
    }

    cpu.st.pc = base;
    cpu.breaks.insert(base + 8);

    // Hits SVC #0x80 and pc is ALREADY advanced to base + 8
    assert_eq!(cpu.run(100, 0), Stop::Svc(0x80));
    assert_eq!(cpu.st.pc, base + 8);
    assert_eq!(cpu.executed, 2);

    // Hits software breakpoint BEFORE executing base + 8
    assert_eq!(cpu.run(100, 0), Stop::Break(base + 8));
    assert_eq!(cpu.st.pc, base + 8);
    cpu.breaks.remove(&(base + 8));

    // Hits BRK #1 and pc STAYS at base + 12
    assert_eq!(cpu.run(100, 0), Stop::Brk(1));
    assert_eq!(cpu.st.pc, base + 12);

    // Advance past BRK to UDF #0
    cpu.st.pc = base + 16;
    assert_eq!(
        cpu.run(100, 0),
        Stop::Undefined {
            pc: base + 16,
            word: 0
        }
    );
    assert_eq!(cpu.st.pc, base + 16);

    // Test step() API directly
    cpu.st.pc = base;
    assert_eq!(cpu.step(), Ok(None));
    assert_eq!(cpu.st.pc, base + 4);
    assert_eq!(cpu.step(), Ok(Some(Stop::Svc(0x80))));
    assert_eq!(cpu.st.pc, base + 8);
}

#[test]
fn test_sysregs_tpidr_ctr_dczid_cntfrq() {
    let mut cpu = Cpu::new();
    let base = 0x1_0000_0000u64;
    cpu.mem
        .map_anon(base, PAGE_SIZE as u64, PROT_R | PROT_W | PROT_X)
        .unwrap();
    cpu.st.tpidrro_el0 = 0x1_2345_6780;
    cpu.st.tpidr_el0 = 0x9_8765_4320;

    let prog: [u32; 6] = [
        0xd53b_d060, // MRS X0, TPIDRRO_EL0
        0xd53b_d041, // MRS X1, TPIDR_EL0
        0xd53b_0022, // MRS X2, CTR_EL0
        0xd53b_00e3, // MRS X3, DCZID_EL0
        0xd53b_e004, // MRS X4, CNTFRQ_EL0
        0xd53b_e045, // MRS X5, CNTVCT_EL0
    ];
    for (i, &w) in prog.iter().enumerate() {
        cpu.mem.write32(base + (i as u64) * 4, w).unwrap();
    }
    cpu.st.pc = base;
    assert_eq!(cpu.run(100, base + 24), Stop::Until);
    assert_eq!(cpu.st.x[0], 0x1_2345_6780);
    assert_eq!(cpu.st.x[1], 0x9_8765_4320);
    assert_eq!(cpu.st.x[2], 0x8444_c004);
    assert_eq!(cpu.st.x[3], 0x4);
    assert_eq!(cpu.st.x[4], 24_000_000);
    assert_eq!(cpu.st.x[5], 5);
}
