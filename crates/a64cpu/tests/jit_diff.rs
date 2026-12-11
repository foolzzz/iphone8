use std::time::Instant;

use a64cpu::{Access, Cpu, Fault, Stop, PAGE_SIZE, PROT_R, PROT_W, PROT_X};

// ---- Compact AArch64 instruction encoding helpers ----

fn add_sub_imm(sf: u32, sub: u32, s: u32, sh: u32, imm12: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (sub << 30)
        | (s << 29)
        | (0b100010 << 23)
        | (sh << 22)
        | ((imm12 & 0xfff) << 10)
        | (rn << 5)
        | rd
}
fn add_sub_reg(sf: u32, sub: u32, s: u32, shift: u32, rm: u32, imm6: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (sub << 30)
        | (s << 29)
        | (0b01011 << 24)
        | (shift << 22)
        | (rm << 16)
        | (imm6 << 10)
        | (rn << 5)
        | rd
}
fn add_sub_ext(sf: u32, sub: u32, s: u32, rm: u32, opt: u32, imm3: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (sub << 30)
        | (s << 29)
        | (0b01011001 << 21)
        | (rm << 16)
        | (opt << 13)
        | (imm3 << 10)
        | (rn << 5)
        | rd
}
fn adc_sbc(sf: u32, sub: u32, s: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31) | (sub << 30) | (s << 29) | (0b11010000 << 21) | (rm << 16) | (rn << 5) | rd
}
fn log_imm(sf: u32, opc: u32, n: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (opc << 29)
        | (0b100100 << 23)
        | (n << 22)
        | (immr << 16)
        | (imms << 10)
        | (rn << 5)
        | rd
}
fn log_reg(sf: u32, opc: u32, shift: u32, n: u32, rm: u32, imm6: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (opc << 29)
        | (0b01010 << 24)
        | (shift << 22)
        | (n << 21)
        | (rm << 16)
        | (imm6 << 10)
        | (rn << 5)
        | rd
}
fn mov_wide(sf: u32, opc: u32, hw: u32, imm16: u32, rd: u32) -> u32 {
    (sf << 31) | (opc << 29) | (0b100101 << 23) | (hw << 21) | ((imm16 & 0xffff) << 5) | rd
}
fn bitfield(sf: u32, opc: u32, n: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (opc << 29)
        | (0b100110 << 23)
        | (n << 22)
        | (immr << 16)
        | (imms << 10)
        | (rn << 5)
        | rd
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
    (sf << 31)
        | (op << 30)
        | (0b011010100 << 21)
        | (rm << 16)
        | (cond << 12)
        | (o2 << 10)
        | (rn << 5)
        | rd
}
fn ccmp(sf: u32, sub: u32, rm_or_imm: u32, cond: u32, is_imm: u32, rn: u32, nzcv: u32) -> u32 {
    (sf << 31)
        | (sub << 30)
        | (1 << 29)
        | (0b11010010 << 21)
        | (rm_or_imm << 16)
        | (cond << 12)
        | (is_imm << 11)
        | (rn << 5)
        | (nzcv & 0xf)
}
fn dp3(sf: u32, op31: u32, rm: u32, o0: u32, ra: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (0b0011011 << 24)
        | (op31 << 21)
        | (rm << 16)
        | (o0 << 15)
        | (ra << 10)
        | (rn << 5)
        | rd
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
    (sf << 31)
        | (0b011010 << 25)
        | (nz << 24)
        | (((imm19_words as u32) & 0x7ffff) << 5)
        | rt
}
fn tbz(nz: u32, bit_pos: u32, imm14_words: i32, rt: u32) -> u32 {
    let b5 = (bit_pos >> 5) & 1;
    let b40 = bit_pos & 0x1f;
    (b5 << 31)
        | (0b011011 << 25)
        | (nz << 24)
        | (b40 << 19)
        | (((imm14_words as u32) & 0x3fff) << 5)
        | rt
}
fn br_reg(opc: u32, rn: u32) -> u32 {
    (0b1101011 << 25) | (opc << 21) | (0b11111 << 16) | (rn << 5)
}
fn ldst_uimm(size: u32, v: u32, opc: u32, imm12: u32, rn: u32, rt: u32) -> u32 {
    (size << 30)
        | (0b111 << 27)
        | (v << 26)
        | (0b01 << 24)
        | (opc << 22)
        | ((imm12 & 0xfff) << 10)
        | (rn << 5)
        | rt
}
fn ldst_imm9(size: u32, v: u32, opc: u32, imm9: i32, mode: u32, rn: u32, rt: u32) -> u32 {
    (size << 30)
        | (0b111 << 27)
        | (v << 26)
        | (opc << 22)
        | (((imm9 as u32) & 0x1ff) << 12)
        | (mode << 10)
        | (rn << 5)
        | rt
}
fn ldst_reg(size: u32, v: u32, opc: u32, rm: u32, opt: u32, s: u32, rn: u32, rt: u32) -> u32 {
    (size << 30)
        | (0b111 << 27)
        | (v << 26)
        | (opc << 22)
        | (1 << 21)
        | (rm << 16)
        | (opt << 13)
        | (s << 12)
        | (0b10 << 10)
        | (rn << 5)
        | rt
}
fn ldst_pair(
    opc: u32,
    v: u32,
    mode: u32,
    load: u32,
    imm7: i32,
    rt2: u32,
    rn: u32,
    rt: u32,
) -> u32 {
    (opc << 30)
        | (0b101 << 27)
        | (v << 26)
        | (mode << 23)
        | (load << 22)
        | (((imm7 as u32) & 0x7f) << 15)
        | (rt2 << 10)
        | (rn << 5)
        | rt
}

const CODE_VA: u64 = 0x1_0000_0000;
const DATA_VA: u64 = 0x2_0000_0000;

fn setup_cpu(code: &[u32], init_data: &[u8], jit_on: bool) -> Cpu {
    let mut cpu = Cpu::new();
    cpu.set_jit_enabled(jit_on);
    cpu.set_jit_hot_threshold(1);
    cpu.mem
        .map_anon(CODE_VA, (PAGE_SIZE * 2) as u64, PROT_R | PROT_W | PROT_X)
        .unwrap();
    cpu.mem
        .map_anon(DATA_VA, (PAGE_SIZE * 4) as u64, PROT_R | PROT_W)
        .unwrap();
    for (i, &w) in code.iter().enumerate() {
        cpu.mem.write32(CODE_VA + (i as u64) * 4, w).unwrap();
    }
    if !init_data.is_empty() {
        cpu.mem.write_bytes(DATA_VA, init_data).unwrap();
    }
    cpu.st.pc = CODE_VA;
    cpu.st.sp = DATA_VA + 0x3000;
    cpu
}

fn assert_jit_matches_interp<F>(
    name: &str,
    code: &[u32],
    init_data: &[u8],
    budget: u64,
    until: u64,
    init_state: F,
) -> (Cpu, Cpu)
where
    F: Fn(&mut Cpu),
{
    let mut interp = setup_cpu(code, init_data, false);
    let mut jit = setup_cpu(code, init_data, true);
    init_state(&mut interp);
    init_state(&mut jit);

    let s_interp = interp.run(budget, until);
    let s_jit = jit.run(budget, until);

    assert_eq!(
        s_jit, s_interp,
        "[{name}] Stop mismatch: jit={s_jit:?} vs interp={s_interp:?}"
    );
    assert_eq!(
        jit.executed, interp.executed,
        "[{name}] executed count mismatch: jit={} vs interp={}",
        jit.executed, interp.executed
    );
    assert_eq!(
        jit.st.pc, interp.st.pc,
        "[{name}] PC mismatch: jit={:#x} vs interp={:#x}",
        jit.st.pc, interp.st.pc
    );
    assert_eq!(
        jit.st.sp, interp.st.sp,
        "[{name}] SP mismatch: jit={:#x} vs interp={:#x}",
        jit.st.sp, interp.st.sp
    );
    assert_eq!(
        jit.st.nzcv, interp.st.nzcv,
        "[{name}] NZCV mismatch: jit={:#010x} vs interp={:#010x}",
        jit.st.nzcv, interp.st.nzcv
    );
    for i in 0..31 {
        assert_eq!(
            jit.st.x[i], interp.st.x[i],
            "[{name}] X{i} mismatch: jit={:#018x} vs interp={:#018x}",
            jit.st.x[i], interp.st.x[i]
        );
    }
    for i in 0..32 {
        assert_eq!(
            jit.st.v[i], interp.st.v[i],
            "[{name}] V{i} mismatch: jit={:#034x} vs interp={:#034x}",
            jit.st.v[i], interp.st.v[i]
        );
    }

    let check_len = init_data.len().max(512);
    let mut mem_i = vec![0u8; check_len];
    let mut mem_j = vec![0u8; check_len];
    interp.mem.read_bytes(DATA_VA, &mut mem_i).unwrap();
    jit.mem.read_bytes(DATA_VA, &mut mem_j).unwrap();
    assert_eq!(mem_j, mem_i, "[{name}] memory mismatch");

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert!(jit.jit_enabled(), "[{name}] JIT unexpectedly disabled");
        assert!(
            jit.jit_compiled_blocks() > 0,
            "[{name}] expected at least 1 JIT compiled block"
        );
        if budget >= 3 {
            assert!(
                jit.jit_retired_instructions() > 0,
                "[{name}] expected JIT to retire instructions"
            );
        }
    }

    (jit, interp)
}

#[test]
fn jit_diff_arithmetic_flags_and_adc_sbc() {
    let code = [
        add_sub_reg(1, 0, 1, 0, 1, 0, 0, 2),  // ADDS X2, X0, X1
        adc_sbc(1, 0, 1, 3, 2, 4),            // ADCS X4, X2, X3
        add_sub_imm(1, 1, 1, 1, 0xfff, 4, 5), // SUBS X5, X4, #0xfff, LSL #12
        adc_sbc(1, 1, 1, 1, 5, 6),            // SBCS X6, X5, X1
        add_sub_reg(0, 0, 1, 0, 1, 0, 0, 7),  // ADDS W7, W0, W1
        adc_sbc(0, 0, 1, 3, 7, 8),            // ADCS W8, W7, W3
        adc_sbc(0, 1, 1, 1, 8, 9),            // SBCS W9, W8, W1
        add_sub_imm(1, 0, 0, 0, 0x100, 31, 31), // ADD SP, SP, #0x100
        add_sub_imm(1, 1, 0, 0, 0x40, 31, 10),  // SUB X10, SP, #0x40
        add_sub_ext(1, 0, 0, 1, 0b110, 3, 31, 11), // ADD X11, SP, W1, SXTW #3
        add_sub_ext(1, 1, 1, 1, 0b000, 2, 11, 31), // CMP X11, W1, UXTB #2
        0xd420_0000, // BRK #0
    ];
    for &(a, b, c) in &[
        (u64::MAX, 1u64, 0x1234_5678u64),
        (i64::MAX as u64, 1, u64::MAX),
        (i64::MIN as u64, i64::MIN as u64, 42),
        (0, 0, 0),
    ] {
        assert_jit_matches_interp("arith_adc_sbc", &code, &[], 1000, 0, |cpu| {
            cpu.st.x[0] = a;
            cpu.st.x[1] = b;
            cpu.st.x[3] = c;
            cpu.st.x[7] = u64::MAX;
        });
    }
}

#[test]
fn jit_diff_logical_bitfield_extr_mov_adr_mul_div_shifts() {
    let code = [
        log_imm(1, 0b00, 1, 4, 15, 0, 1),          // AND X1, X0, #imm
        log_imm(1, 0b01, 0, 3, 0b111001, 0, 2),    // ORR X2, X0, #imm
        log_imm(1, 0b10, 0, 7, 0b100101, 0, 3),    // EOR X3, X0, #imm
        log_imm(1, 0b11, 0, 0, 0b111100, 0, 4),    // ANDS X4, X0, #0x5555...
        log_imm(1, 0b00, 1, 0, 59, 31, 31),        // AND SP, XZR, #mask (tests Rd=SP, Rn=XZR!)
        add_sub_imm(1, 0, 0, 0, 0x200, 31, 31),    // ADD SP, SP, #0x200
        log_reg(1, 0b00, 1, 1, 1, 13, 0, 5),       // BIC X5, X0, X1, LSR #13
        log_reg(1, 0b01, 3, 1, 2, 19, 3, 6),       // ORN X6, X3, X2, ROR #19
        log_reg(0, 0b11, 3, 1, 1, 11, 0, 7),       // BICS W7, W0, W1, ROR #11
        mov_wide(1, 0b10, 0, 0x1234, 8),           // MOVZ X8, #0x1234
        mov_wide(1, 0b11, 1, 0x5678, 8),           // MOVK X8, #0x5678, LSL #16
        mov_wide(1, 0b11, 3, 0xdef0, 8),           // MOVK X8, #0xdef0, LSL #48
        mov_wide(0, 0b00, 1, 0x1122, 9),           // MOVN W9, #0x1122, LSL #16
        mov_wide(0, 0b11, 0, 0x3344, 9),           // MOVK W9, #0x3344
        bitfield(1, 0b00, 1, 8, 23, 0, 10),        // SBFX X10, X0, #8, #16
        bitfield(1, 0b10, 1, 12, 27, 0, 11),       // UBFX X11, X0, #12, #16
        bitfield(1, 0b01, 1, 56, 15, 0, 12),       // BFI X12, X0, #8, #16
        bitfield(0, 0b01, 0, 24, 7, 0, 13),        // BFI W13, W0, #8, #8
        extr(1, 1, 1, 17, 0, 14),                  // EXTR X14, X0, X1, #17
        extr(0, 0, 1, 13, 0, 15),                  // EXTR W15, W0, W1, #13
        adr_adrp(0, 0x123, 16),                    // ADR X16, #+0x123
        adr_adrp(1, -3, 17),                       // ADRP X17, #-3 pages
        dp3(1, 0b000, 1, 0, 2, 0, 18),             // MADD X18, X0, X1, X2
        dp3(1, 0b001, 1, 1, 2, 0, 19),             // SMSUBL X19, W0, W1, X2
        dp3(1, 0b010, 1, 0, 31, 0, 20),            // SMULH X20, X0, X1
        dp3(1, 0b110, 1, 0, 31, 0, 21),            // UMULH X21, X0, X1
        dp2(1, 22, 0b000011, 0, 23),               // SDIV X23, X0, X22
        dp2(1, 24, 0b000010, 0, 25),               // UDIV X25, X0, 0 -> 0
        dp2(1, 26, 0b001000, 0, 27),               // LSLV X27, X0, X26
        dp2(1, 26, 0b001011, 0, 28),               // RORV X28, X0, X26
        dp1(1, 0b000000, 0, 29),                   // RBIT X29, X0
        dp1(1, 0b000101, 0, 30),                   // CLS X30, X0
        0xd503_201f,                               // NOP
        0xd420_0000,                               // BRK #0
    ];
    // Notice this touches ALL 31 GPRs + SP (> 19 cache slots!), exercising uncached spilling too!
    assert_jit_matches_interp("alu_all_and_reg_pressure", &code, &[], 1000, 0, |cpu| {
        cpu.st.x[0] = 0xfedc_ba98_7654_3210;
        cpu.st.x[12] = 0x1111_2222_3333_4444;
        cpu.st.x[13] = 0xffff_ffff_aaaa_bbbb;
        cpu.st.x[22] = u64::MAX; // -1
        cpu.st.x[24] = 0;        // div by zero
        cpu.st.x[26] = 135;      // mod 64
    });
}

#[test]
fn jit_diff_csel_ccmp_and_flags_across_memory() {
    let mut data = vec![0u8; 256];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (0x80u8).wrapping_add(i as u8);
    }
    // Verify guest NZCV survives inline TLB checks (which clobber host PSTATE.NZCV)!
    let code = [
        add_sub_reg(1, 1, 1, 0, 1, 0, 0, 31),     // CMP X0, X1 (sets flags)
        ldst_uimm(3, 0, 0b01, 0, 10, 2),          // LDR X2, [X10] (TLB check clobbers host flags!)
        csel(1, 0, 1, 0b1011, 0, 0, 3),           // CSEL X3, X0, X1, LT (must see CMP flags!)
        ccmp(1, 1, 2, 0b1011, 0, 0, 0b0101),      // CCMP X0, X2, #5, LT
        ldst_uimm(3, 0, 0b00, 1, 10, 3),          // STR X3, [X10, #8] (TLB check again!)
        csel(1, 1, 1, 0b0000, 1, 2, 4),           // CSNEG X4, X2, X1, EQ
        csel(1, 0, 1, 0b1111, 0, 0, 5),           // CSEL X5, X0, X1, NV (always selects X0!)
        0xd420_0000,                              // BRK #0
    ];
    for &(a, b) in &[(10u64, 20u64), (20, 10), (10, 10)] {
        assert_jit_matches_interp("flags_across_mem", &code, &data, 1000, 0, |cpu| {
            cpu.st.x[0] = a;
            cpu.st.x[1] = b;
            cpu.st.x[10] = DATA_VA;
        });
    }
}

#[test]
fn jit_diff_ldst_modes_tbi0_cross_page_and_ldp_stp() {
    let mut data = vec![0u8; PAGE_SIZE * 2];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (0xf0u8).wrapping_add((i & 0xff) as u8);
    }
    let code = [
        // Tagged pointer in X10 (TBI0 top byte = 0xab!)
        ldst_uimm(3, 0, 0b00, 1, 10, 0),            // STR X0, [X10, #8]
        ldst_imm9(3, 0, 0b01, 8, 0b00, 10, 2),      // LDUR X2, [X10, #8]
        ldst_imm9(0, 0, 0b10, 0, 0b00, 10, 3),      // LDURSB X3, [X10]
        ldst_imm9(0, 0, 0b11, 0, 0b00, 10, 4),      // LDURSB W4, [X10]
        ldst_imm9(1, 0, 0b10, 0, 0b00, 10, 5),      // LDURSH X5, [X10]
        ldst_imm9(1, 0, 0b11, 0, 0b00, 10, 6),      // LDURSH W6, [X10]
        ldst_imm9(2, 0, 0b10, 0, 0b00, 10, 7),      // LDURSW X7, [X10]
        ldst_imm9(3, 0, 0b00, 32, 0b11, 10, 0),     // STR X0, [X10, #32]! (pre)
        ldst_imm9(3, 0, 0b01, 16, 0b01, 10, 8),     // LDR X8, [X10], #16 (post)
        ldst_reg(2, 0, 0b01, 1, 0b011, 1, 10, 9),   // LDR W9, [X10, X1, LSL #2]
        // Large unsigned immediate (> 4095 bytes: imm12 = 600, scale = 3 => +4800 bytes!)
        ldst_uimm(3, 0, 0b00, 600, 10, 0),          // STR X0, [X10, #4800]
        ldst_uimm(3, 0, 0b01, 600, 10, 11),         // LDR X11, [X10, #4800]
        // LDP / STP pre, post, offset, LDPSW, and SIMD Q pair
        ldst_pair(0b10, 0, 0b11, 0, 2, 1, 12, 0),   // STP X0, X1, [X12, #16]!
        ldst_pair(0b10, 0, 0b01, 1, 4, 14, 12, 13), // LDP X13, X14, [X12], #32
        ldst_pair(0b01, 0, 0b10, 1, 0, 16, 12, 15), // LDPSW X15, X16, [X12]
        ldst_pair(0b10, 1, 0b10, 0, 2, 1, 12, 0),   // STP Q0, Q1, [X12, #32]
        ldst_pair(0b10, 1, 0b10, 1, 2, 3, 12, 2),   // LDP Q2, Q3, [X12, #32]
        // Cross-page boundary access with pre-index & post-index (X17 = DATA_VA + PAGE_SIZE - 4)
        ldst_imm9(3, 0, 0b00, 0, 0b00, 17, 0),      // STUR X0, [X17] (cross-page 8B!)
        ldst_imm9(3, 0, 0b01, 8, 0b01, 17, 18),     // LDR X18, [X17], #8 (cross-page post!)
        ldst_pair(0b10, 0, 0b11, 1, -1, 20, 17, 19), // LDP X19, X20, [X17, #-8]! (cross-page!)
        // LDR literal
        (0b01 << 30) | (0b011000 << 24) | (3 << 5) | 21, // LDR X21, +3 words
        b_imm(0, 3),                                      // B +3 (past literal)
        0xd420_0000,                                      // BRK (skipped)
        0x1122_3344,                                      // literal lo
        0x5566_7788,                                      // literal hi
        0xd420_0000,                                      // BRK #0
    ];
    assert_jit_matches_interp("ldst_tbi0_crosspage_ldp", &code, &data, 1000, 0, |cpu| {
        cpu.st.x[0] = 0x1122_3344_5566_7788;
        cpu.st.x[1] = 16;
        cpu.st.x[10] = (0xab_u64 << 56) | DATA_VA; // TBI0 tagged!
        cpu.st.x[12] = (0xff_u64 << 56) | (DATA_VA + 0x200);
        cpu.st.x[17] = DATA_VA + (PAGE_SIZE as u64) - 4; // cross-page!
        cpu.st.v[0] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
        cpu.st.v[1] = 0xf1f2_f3f4_f5f6_f7f8_f9fa_fbfc_fdfe_ff00;
    });
}

#[test]
fn jit_diff_branches_blr_x30_and_tight_loops() {
    let code = [
        // 0: sum loop (self-loop via B.NE)
        add_sub_reg(1, 0, 0, 0, 1, 0, 0, 0), // 0: ADD X0, X0, X1
        add_sub_imm(1, 1, 1, 0, 1, 1, 1),    // 1: SUBS X1, X1, #1
        b_cond(-2, 0b0001),                  // 2: B.NE 0
        // 3: CBZ self-loop (count down X2 with CBNZ)
        add_sub_imm(1, 0, 0, 0, 7, 0, 0),    // 3: ADD X0, X0, #7
        add_sub_imm(1, 1, 0, 0, 1, 2, 2),    // 4: SUB X2, X2, #1
        cbz(1, 1, -2, 2),                    // 5: CBNZ X2, 3
        // 6: TBZ / TBNZ loop (clear bit 3 after 1 iter)
        add_sub_imm(1, 1, 0, 0, 1, 3, 3),    // 6: SUB X3, X3, #1
        tbz(1, 3, -1, 3),                    // 7: TBNZ X3, #3, 6
        // 8: BLR X30 edge case (X30 holds target address before call!)
        adr_adrp(0, 12, 30),                 // 8: ADR X30, +12 (word 11)
        br_reg(0b0001, 30),                  // 9: BLR X30
        0xd420_0000,                         // 10: BRK #0 (return here!)
        // 11: helper:
        add_sub_imm(1, 0, 0, 0, 1000, 0, 0), // 11: ADD X0, X0, #1000
        br_reg(0b0010, 30),                  // 12: RET
    ];
    assert_jit_matches_interp("branches_loops_blr_x30", &code, &[], 10_000, 0, |cpu| {
        cpu.st.x[0] = 0;
        cpu.st.x[1] = 100;
        cpu.st.x[2] = 50;
        cpu.st.x[3] = 15;
    });
}

#[test]
fn jit_diff_fault_preserves_writeback_and_exact_pc() {
    // Store with pre-index to an UNMAPPED address: must fault WITHOUT modifying X10!
    let code = [
        add_sub_imm(1, 0, 0, 0, 1, 0, 0),        // 0: ADD X0, X0, #1
        ldst_imm9(3, 0, 0b00, 16, 0b11, 10, 0),  // 1: STR X0, [X10, #16]! -> FAULT!
        add_sub_imm(1, 0, 0, 0, 99, 0, 0),       // 2: must NOT execute
    ];
    let (mut jit, _interp) = assert_jit_matches_interp("fault_writeback", &code, &[], 100, 0, |cpu| {
        cpu.st.x[0] = 41;
        cpu.st.x[10] = 0x9_0000_0000; // unmapped!
    });
    assert_eq!(jit.st.x[0], 42);
    assert_eq!(jit.st.x[10], 0x9_0000_0000); // writeback NOT committed!
    assert_eq!(jit.st.pc, CODE_VA + 4);
    assert_eq!(
        jit.run(1, 0),
        Stop::Fault(Fault {
            addr: 0x9_0000_0010,
            access: Access::Write,
            size: 8,
        })
    );
}

#[test]
fn jit_self_modifying_code_invalidates_via_code_epoch() {
    // Guest writes a new instruction into its own PROT_R|W|X code page and executes it!
    let add_1 = add_sub_imm(1, 0, 0, 0, 1, 0, 0);   // ADD X0, X0, #1
    let add_100 = add_sub_imm(1, 0, 0, 0, 100, 0, 0); // ADD X0, X0, #100
    let code = [
        // 0: target_fn:
        add_1,              // 0: will be patched to add_100!
        br_reg(0b0010, 30), // 1: RET
        // 2: main: call target_fn 5 times, then patch word 0 via STR, call 5 more times
        b_imm(1, -2),                        // 2: BL target_fn (0)
        add_sub_imm(1, 1, 1, 0, 1, 1, 1),    // 3: SUBS X1, X1, #1
        b_cond(-2, 0b0001),                  // 4: B.NE 2
        ldst_uimm(2, 0, 0b00, 0, 2, 3),      // 5: STR W3, [X2] (self-modifying write to PROT_X!)
        b_imm(1, -6),                        // 6: BL target_fn (0)
        add_sub_imm(1, 1, 1, 0, 1, 4, 4),    // 7: SUBS X4, X4, #1
        b_cond(-2, 0b0001),                  // 8: B.NE 6
        0xd420_0000,                         // 9: BRK #0
    ];

    let (jit, _) = assert_jit_matches_interp("smc_code_epoch", &code, &[], 10_000, 0, |cpu| {
        cpu.st.pc = CODE_VA + 8; // main
        cpu.st.x[0] = 0;
        cpu.st.x[1] = 5;
        cpu.st.x[2] = CODE_VA; // address of word 0
        cpu.st.x[3] = add_100 as u64;
        cpu.st.x[4] = 5;
    });
    assert_eq!(jit.st.x[0], 5 * 1 + 5 * 100);
}

#[test]
fn jit_respects_budget_infinite_loop_until_and_dynamic_breakpoints() {
    // 1. Tight self-loop with exact budget cutoffs
    let loop_code = [
        add_sub_imm(1, 0, 0, 0, 1, 0, 0), // 0: ADD X0, X0, #1
        add_sub_imm(1, 1, 1, 0, 1, 1, 1), // 1: SUBS X1, X1, #1
        b_cond(-2, 0b0001),               // 2: B.NE 0
        0xd420_0000,                      // 3: BRK #0
    ];
    for budget in [1u64, 2, 3, 4, 7, 10, 99, 100, 1000] {
        assert_jit_matches_interp("loop_budget", &loop_code, &[], budget, 0, |cpu| {
            cpu.st.x[0] = 0;
            cpu.st.x[1] = 500;
        });
    }

    // 2. Infinite loop `B .` must NEVER hang and must retire exact budget
    let inf_code = [b_imm(0, 0)]; // B .
    let (jit_inf, _) = assert_jit_matches_interp("infinite_loop", &inf_code, &[], 5000, 0, |_| {});
    assert_eq!(jit_inf.executed, 5000);

    // 3. `until` inside a compiled block must NOT be skipped
    let straight = [
        add_sub_imm(1, 0, 0, 0, 1, 0, 0), // 0
        add_sub_imm(1, 0, 0, 0, 2, 0, 0), // 4
        add_sub_imm(1, 0, 0, 0, 4, 0, 0), // 8
        add_sub_imm(1, 0, 0, 0, 8, 0, 0), // 12
        b_imm(0, -4),                     // 16: loop back to 0
    ];
    let mut cpu = setup_cpu(&straight, &[], true);
    // Warm & compile block 0..20
    assert_eq!(cpu.run(5, 0), Stop::Budget);
    assert_eq!(cpu.st.x[0], 15);
    assert_eq!(cpu.st.pc, CODE_VA);
    // Now run with `until = CODE_VA + 8` inside the ALREADY compiled block!
    assert_eq!(cpu.run(100, CODE_VA + 8), Stop::Until);
    assert_eq!(cpu.st.pc, CODE_VA + 8);
    assert_eq!(cpu.st.x[0], 15 + 1 + 2);

    // 4. Dynamic breakpoint inserted into ALREADY compiled block must NOT be skipped
    cpu.st.pc = CODE_VA;
    cpu.st.x[0] = 0;
    cpu.breaks.insert(CODE_VA + 12);
    assert_eq!(cpu.run(100, 0), Stop::Break(CODE_VA + 12));
    assert_eq!(cpu.st.pc, CODE_VA + 12);
    assert_eq!(cpu.st.x[0], 1 + 2 + 4);
}

#[test]
fn jit_diff_ldp_aliasing_tpidr_and_multiblock_loop() {
    let mut data = vec![0u8; 256];
    data[0..8].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
    data[8..16].copy_from_slice(&0x5555_6666_7777_8888u64.to_le_bytes());
    data[16..24].copy_from_slice(&0x9999_aaaa_bbbb_ccccu64.to_le_bytes());
    data[24..32].copy_from_slice(&0xdddd_eeee_ffff_0001u64.to_le_bytes());

    let code = [
        // 0: MRS TPIDRRO_EL0 / TPIDR_EL0
        0xd53b_d060,                                  // 0: MRS X0, TPIDRRO_EL0
        0xd53b_d041,                                  // 1: MRS X1, TPIDR_EL0
        // 2: LDP with rt == rn (post-index) & LDP with rt == rt2
        ldst_pair(0b10, 0, 0b01, 1, 2, 3, 2, 2),      // 2: LDP X2, X3, [X2], #16 (rt == rn!)
        ldst_pair(0b10, 0, 0b10, 1, 0, 4, 5, 4),      // 3: LDP X4, X4, [X5] (rt == rt2 -> second wins!)
        // 4: Multi-block loop (if/else inside loop)
        // loop:
        tbz(1, 0, 2, 6),                              // 4: TBNZ X6, #0, odd (6)
        add_sub_imm(1, 0, 0, 0, 10, 7, 7),            // 5: even: X7 += 10
        // 6: odd:
        add_sub_reg(1, 0, 0, 0, 6, 0, 7, 7),          // 6: X7 += X6
        add_sub_imm(1, 1, 1, 0, 1, 6, 6),             // 7: SUBS X6, X6, #1
        b_cond(-4, 0b0001),                           // 8: B.NE loop (4)
        0xd420_0000,                                  // 9: BRK #0
    ];

    assert_jit_matches_interp("ldp_alias_tpidr_multiblock", &code, &data, 10_000, 0, |cpu| {
        cpu.st.tpidrro_el0 = 0x1_2345_6780;
        cpu.st.tpidr_el0 = 0x9_8765_4320;
        cpu.st.x[2] = DATA_VA;
        cpu.st.x[5] = DATA_VA + 16;
        cpu.st.x[6] = 40;
        cpu.st.x[7] = 0;
    });
}

#[test]
fn jit_benchmark_10m_loop_and_memcpy_speedup() {
    // Phase 1: 2,500,000 iterations * 4 insns = 10,000,000 instructions arithmetic/checksum loop
    // Phase 2: 24 KiB (1.5 pages) 8-byte memcpy loop (3,072 iters * 4 insns = 12,288 insns, crossing pages!)
    let copy_bytes: u64 = 24 * 1024;
    let copy_words = copy_bytes / 8;

    let code = [
        // 0..4: 10M-instruction tight checksum loop
        add_sub_reg(1, 0, 0, 0, 1, 1, 0, 0),   // 0: ADD X0, X0, X1, LSL #1
        log_reg(1, 0b10, 1, 0, 0, 7, 0, 0),    // 1: EOR X0, X0, X0, LSR #7
        add_sub_imm(1, 1, 1, 0, 1, 1, 1),      // 2: SUBS X1, X1, #1
        b_cond(-3, 0b0001),                    // 3: B.NE 0
        // 4..8: multi-page memcpy loop: [X3]+ -> [X4]+ for X2 qwords
        ldst_imm9(3, 0, 0b01, 8, 0b01, 3, 5),  // 4: LDR X5, [X3], #8
        ldst_imm9(3, 0, 0b00, 8, 0b01, 4, 5),  // 5: STR X5, [X4], #8
        add_sub_imm(1, 1, 1, 0, 1, 2, 2),      // 6: SUBS X2, X2, #1
        b_cond(-3, 0b0001),                    // 7: B.NE 4
        0xd420_0000,                           // 8: BRK #0
    ];

    let mut init_data = vec![0u8; (copy_bytes as usize) * 2];
    for (i, b) in init_data[..copy_bytes as usize].iter_mut().enumerate() {
        *b = ((i * 131 + 17) & 0xff) as u8;
    }

    let setup_bench = |jit_on: bool| {
        let mut cpu = setup_cpu(&code, &init_data, jit_on);
        cpu.set_jit_hot_threshold(16);
        cpu.st.x[0] = 0x1234_5678_9abc_def0;
        cpu.st.x[1] = 2_500_000;
        cpu.st.x[2] = copy_words;
        cpu.st.x[3] = DATA_VA;
        cpu.st.x[4] = DATA_VA + copy_bytes;
        cpu
    };

    let mut interp = setup_bench(false);
    let t0 = Instant::now();
    let si = interp.run(20_000_000, 0);
    let interp_dt = t0.elapsed();

    let mut jit = setup_bench(true);
    let t1 = Instant::now();
    let sj = jit.run(20_000_000, 0);
    let jit_dt = t1.elapsed();

    assert_eq!(si, Stop::Brk(0));
    assert_eq!(sj, Stop::Brk(0));
    assert_eq!(jit.executed, interp.executed);
    assert_eq!(jit.st.x[0], interp.st.x[0]);
    assert_eq!(jit.st.nzcv, interp.st.nzcv);

    let mut dst_i = vec![0u8; copy_bytes as usize];
    let mut dst_j = vec![0u8; copy_bytes as usize];
    interp.mem.read_bytes(DATA_VA + copy_bytes, &mut dst_i).unwrap();
    jit.mem.read_bytes(DATA_VA + copy_bytes, &mut dst_j).unwrap();
    assert_eq!(dst_j, dst_i, "memcpy destination mismatch");
    assert_eq!(dst_j, init_data[..copy_bytes as usize]);

    let speedup = interp_dt.as_secs_f64() / jit_dt.as_secs_f64().max(1e-9);
    eprintln!(
        "[jit_benchmark] executed={} interp={:.2}ms jit={:.2}ms speedup={:.1}x blocks={} jit_retired={}",
        jit.executed,
        interp_dt.as_secs_f64() * 1000.0,
        jit_dt.as_secs_f64() * 1000.0,
        speedup,
        jit.jit_compiled_blocks(),
        jit.jit_retired_instructions(),
    );

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert!(jit.jit_compiled_blocks() > 0);
        assert!(jit.jit_retired_instructions() > 9_900_000);
        // Require >= 3x speedup in release mode (debug builds can have different ratios)
        if !cfg!(debug_assertions) {
            assert!(
                speedup >= 3.0,
                "expected >= 3x JIT speedup, got {speedup:.2}x (interp={interp_dt:?}, jit={jit_dt:?})"
            );
        }
    }
}
