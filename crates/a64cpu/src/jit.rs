//! Apple Silicon AArch64 → AArch64 basic-block JIT compiler.
//!
//! Compiles hot guest AArch64 basic blocks (and tight single-block self-loops)
//! directly into native AArch64 machine code with inline `FastTlbEntry` checks,
//! whole-block GPR register caching, and exact `code_epoch` / budget / breakpoint
//! semantics.

use std::collections::HashSet;

use crate::cpu::State;
use crate::mem::Memory;

const DEFAULT_HOT_THRESHOLD: u32 = 16;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use imp::Jit;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) use stub::Jit;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod stub {
    use super::*;

    pub(crate) struct Jit {
        hot_threshold: u32,
    }

    impl Jit {
        pub(crate) fn new() -> Self {
            Self {
                hot_threshold: DEFAULT_HOT_THRESHOLD,
            }
        }

        #[inline(always)]
        pub(crate) fn is_enabled(&self) -> bool {
            false
        }

        pub(crate) fn set_enabled(&mut self, _enabled: bool) {}

        pub(crate) fn set_hot_threshold(&mut self, threshold: u32) {
            self.hot_threshold = threshold;
        }

        pub(crate) fn compiled_blocks(&self) -> usize {
            0
        }

        pub(crate) fn retired_instructions(&self) -> u64 {
            0
        }

        #[inline(always)]
        pub(crate) fn try_run(
            &mut self,
            _state: &mut State,
            _mem: &mut Memory,
            _breaks: &HashSet<u64>,
            _until: u64,
            _remaining: u64,
        ) -> u64 {
            0
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use super::*;
    use crate::decode::{bit, bits, decode_bit_masks, sign_extend, sign_extend_i64};
    use crate::mem::{FastTlbEntry, PAGE_SHIFT};
    use std::collections::HashMap;
    use std::ffi::{c_void, OsStr};
    use std::mem::{offset_of, size_of};
    use std::ptr::NonNull;

    const ARENA_CAPACITY: usize = 16 * 1024 * 1024;
    const MAX_BLOCK_INSNS: usize = 64;
    const L1_SIZE: usize = 4096;
    const L1_MASK: usize = L1_SIZE - 1;
    const HOT_SIZE: usize = 4096;
    const HOT_MASK: usize = HOT_SIZE - 1;
    const L1_EMPTY: u32 = u32::MAX;
    const L1_DECLINED: u32 = u32::MAX - 1;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANON: i32 = 0x1000;

    // Struct layout offsets verified at compile time.
    const OFF_X: usize = offset_of!(State, x);
    const OFF_SP: usize = offset_of!(State, sp);
    const OFF_PC: usize = offset_of!(State, pc);
    const OFF_V: usize = offset_of!(State, v);
    const OFF_NZCV: usize = offset_of!(State, nzcv);
    const OFF_TPIDRRO: usize = offset_of!(State, tpidrro_el0);
    const OFF_TPIDR: usize = offset_of!(State, tpidr_el0);

    const OFF_TLB_READ: usize = offset_of!(FastTlbEntry, tag_read);
    const OFF_TLB_WRITE: usize = offset_of!(FastTlbEntry, tag_write);
    const OFF_TLB_HOST: usize = offset_of!(FastTlbEntry, host_ptr);
    const _: () = assert!(size_of::<FastTlbEntry>() == 24);
    const _: () = assert!(OFF_TLB_READ == 0 && OFF_TLB_WRITE == 8 && OFF_TLB_HOST == 16);

    // Pinned host registers:
    //   x19 = state: *mut State
    //   x20 = fast_tlb: *const FastTlbEntry
    //   x21 = remaining budget (for self-loop blocks)
    //   x22 = retired_accum (for self-loop blocks)
    //   x28 = guest NZCV shadow (when block reads or writes NZCV)
    //   x14..=x17 = dedicated emitter scratch registers (never allocated to guest regs)
    //   x18 = macOS platform reserved (NEVER touched)
    //   x29, x30, sp = host frame / LR / stack
    const HOST_STATE: u32 = 19;
    const HOST_TLB: u32 = 20;
    const HOST_BUDGET: u32 = 21;
    const HOST_RETIRED: u32 = 22;
    const HOST_NZCV: u32 = 28;
    const SCRATCH0: u32 = 14;
    const SCRATCH1: u32 = 15;
    const SCRATCH2: u32 = 16;
    const SCRATCH3: u32 = 17;

    // 19 host registers available for whole-block guest GPR caching (guest X0..X30 and SP).
    const CACHE_POOL: [u32; 19] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 23, 24, 25, 26, 27,
    ];

    type BlockFn = unsafe extern "C" fn(*mut State, *const FastTlbEntry, u64) -> u64;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn getpagesize() -> i32;
        fn sys_icache_invalidate(start: *const c_void, len: usize);
    }

    struct CodeArena {
        base: NonNull<u8>,
        page_size: usize,
        used: usize,
        capacity: usize,
    }

    // SAFETY: CodeArena uniquely owns its private anonymous mmap allocation.
    unsafe impl Send for CodeArena {}

    impl CodeArena {
        fn new(capacity: usize) -> Option<Self> {
            let page_size = unsafe { getpagesize() } as usize;
            if page_size == 0 || !page_size.is_power_of_two() || capacity % page_size != 0 {
                return None;
            }
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    capacity,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON,
                    -1,
                    0,
                )
            };
            if ptr.is_null() || ptr == !0usize as *mut c_void {
                return None;
            }
            let base = NonNull::new(ptr.cast::<u8>())?;
            Some(Self {
                base,
                page_size,
                used: 0,
                capacity,
            })
        }

        fn reset(&mut self) {
            self.used = 0;
        }

        fn publish(&mut self, words: &[u32]) -> Result<Option<BlockFn>, ()> {
            let start = self.used.next_multiple_of(16);
            let length = std::mem::size_of_val(words);
            let Some(end) = start.checked_add(length) else {
                return Ok(None);
            };
            if end > self.capacity {
                return Ok(None);
            }
            let first_page = start & !(self.page_size - 1);
            let mapped_size = end.next_multiple_of(self.page_size) - first_page;
            unsafe {
                let page_ptr = self.base.as_ptr().add(first_page).cast::<c_void>();
                if mprotect(page_ptr, mapped_size, PROT_READ | PROT_WRITE) != 0 {
                    return Err(());
                }
                let dst = self.base.as_ptr().add(start);
                std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), dst, length);
                if mprotect(page_ptr, mapped_size, PROT_READ | PROT_EXEC) != 0 {
                    return Err(());
                }
                sys_icache_invalidate(dst.cast::<c_void>(), length);
                self.used = end;
                Ok(Some(std::mem::transmute::<*mut u8, BlockFn>(dst)))
            }
        }
    }

    impl Drop for CodeArena {
        fn drop(&mut self) {
            unsafe {
                munmap(self.base.as_ptr().cast::<c_void>(), self.capacity);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Block {
        code: BlockFn,
        start: u64,
        end: u64,
        len: u32,
    }

    enum CompileOutcome {
        Compiled(u32),
        Declined,
        Skip,
    }

    pub(crate) struct Jit {
        enabled: bool,
        faulted: bool,
        hot_threshold: u32,
        epoch: u64,
        blocks: Vec<Block>,
        published: HashMap<u64, u32>,
        l1: Box<[(u64, u32); L1_SIZE]>,
        hot: Box<[(u64, u32); HOT_SIZE]>,
        arena: Option<CodeArena>,
        retired_total: u64,
    }

    impl Jit {
        pub(crate) fn new() -> Self {
            let env_off = std::env::var_os("IP8_JIT").as_deref() == Some(OsStr::new("0"));
            Self {
                enabled: !env_off,
                faulted: false,
                hot_threshold: DEFAULT_HOT_THRESHOLD,
                epoch: u64::MAX,
                blocks: Vec::new(),
                published: HashMap::new(),
                l1: Box::new([(u64::MAX, L1_EMPTY); L1_SIZE]),
                hot: Box::new([(u64::MAX, 0); HOT_SIZE]),
                arena: None,
                retired_total: 0,
            }
        }

        #[inline(always)]
        pub(crate) fn is_enabled(&self) -> bool {
            self.enabled && !self.faulted
        }

        pub(crate) fn set_enabled(&mut self, enabled: bool) {
            self.enabled = enabled;
        }

        pub(crate) fn set_hot_threshold(&mut self, threshold: u32) {
            self.hot_threshold = threshold;
        }

        pub(crate) fn compiled_blocks(&self) -> usize {
            self.blocks.len()
        }

        pub(crate) fn retired_instructions(&self) -> u64 {
            self.retired_total
        }

        fn flush(&mut self, new_epoch: u64) {
            self.epoch = new_epoch;
            self.blocks.clear();
            self.published.clear();
            self.l1.fill((u64::MAX, L1_EMPTY));
            self.hot.fill((u64::MAX, 0));
            if let Some(arena) = &mut self.arena {
                arena.reset();
            }
        }

        #[inline(always)]
        pub(crate) fn try_run(
            &mut self,
            state: &mut State,
            mem: &mut Memory,
            breaks: &HashSet<u64>,
            until: u64,
            remaining: u64,
        ) -> u64 {
            let epoch = mem.code_epoch();
            if self.epoch != epoch {
                self.flush(epoch);
            }
            let pc = state.pc;
            if (pc & 3) != 0 {
                return 0;
            }
            let l1_idx = ((pc >> 2) as usize) & L1_MASK;
            let (tag, cached_handle) = self.l1[l1_idx];
            let handle = if tag == pc {
                cached_handle
            } else {
                self.lookup_or_compile(mem, pc, breaks, l1_idx)
            };
            if handle >= L1_DECLINED {
                return 0;
            }
            let block = self.blocks[handle as usize];
            if remaining < block.len as u64 {
                return 0;
            }
            if until != 0 && until >= block.start && until < block.end {
                return 0;
            }
            if !breaks.is_empty() && breaks.iter().any(|&b| b >= block.start && b < block.end) {
                return 0;
            }
            let retired = unsafe { (block.code)(state as *mut State, mem.fast_tlb_ptr(), remaining) };
            self.retired_total += retired;
            retired
        }

        #[cold]
        fn lookup_or_compile(
            &mut self,
            mem: &mut Memory,
            pc: u64,
            breaks: &HashSet<u64>,
            l1_idx: usize,
        ) -> u32 {
            if let Some(&h) = self.published.get(&pc) {
                self.l1[l1_idx] = (pc, h);
                return h;
            }
            let hot_idx = ((pc >> 2) as usize) & HOT_MASK;
            let (htag, mut cnt) = self.hot[hot_idx];
            if htag != pc {
                cnt = 0;
            }
            cnt = cnt.saturating_add(1);
            if cnt < self.hot_threshold {
                self.hot[hot_idx] = (pc, cnt);
                return L1_EMPTY;
            }
            self.hot[hot_idx] = (u64::MAX, 0);
            match self.compile_at(mem, pc, breaks) {
                CompileOutcome::Compiled(h) => {
                    self.published.insert(pc, h);
                    self.l1[l1_idx] = (pc, h);
                    h
                }
                CompileOutcome::Declined => {
                    self.published.insert(pc, L1_DECLINED);
                    self.l1[l1_idx] = (pc, L1_DECLINED);
                    L1_DECLINED
                }
                CompileOutcome::Skip => L1_EMPTY,
            }
        }

        fn compile_at(
            &mut self,
            mem: &mut Memory,
            start_pc: u64,
            breaks: &HashSet<u64>,
        ) -> CompileOutcome {
            let page = start_pc >> PAGE_SHIFT;
            let mut pc = start_pc;
            let mut ops = Vec::with_capacity(MAX_BLOCK_INSNS);

            while ops.len() < MAX_BLOCK_INSNS && (pc >> PAGE_SHIFT) == page {
                if !breaks.is_empty() && breaks.contains(&pc) {
                    break;
                }
                let word = match mem.fetch32(pc) {
                    Ok(w) => w,
                    Err(_) => {
                        if ops.is_empty() {
                            return CompileOutcome::Skip;
                        }
                        break;
                    }
                };
                let Some(decoded) = decode_for_jit(word, pc) else {
                    break;
                };
                let terminal = matches!(decoded.kind, OpKind::Branch(_));
                ops.push(decoded);
                pc = pc.wrapping_add(4);
                if terminal {
                    break;
                }
            }

            if ops.is_empty() {
                return CompileOutcome::Declined;
            }

            if self.arena.is_none() {
                let Some(arena) = CodeArena::new(ARENA_CAPACITY) else {
                    self.faulted = true;
                    return CompileOutcome::Skip;
                };
                self.arena = Some(arena);
            }

            let words = emit_block(start_pc, pc, &ops);
            let arena = self.arena.as_mut().unwrap();
            let code = match arena.publish(&words) {
                Ok(Some(code)) => code,
                Ok(None) => return CompileOutcome::Skip,
                Err(()) => {
                    self.faulted = true;
                    return CompileOutcome::Skip;
                }
            };

            let handle = self.blocks.len() as u32;
            self.blocks.push(Block {
                code,
                start: start_pc,
                end: pc,
                len: ops.len() as u32,
            });
            CompileOutcome::Compiled(handle)
        }
    }

    // -------------------------------------------------------------------------
    // Guest instruction classifier (strictly matching a64cpu interpreter)
    // -------------------------------------------------------------------------

    #[derive(Clone, Copy)]
    struct DecodedOp {
        pc: u64,
        kind: OpKind,
    }

    #[derive(Clone, Copy)]
    enum OpKind {
        Nop,
        Adr {
            rd: u8,
            target: u64,
        },
        MrsTpidr {
            rd: u8,
            is_ro: bool,
        },
        Alu {
            word: u32,
            rd: Option<(u8, bool)>,
            rn: Option<(u8, bool)>,
            rm: Option<u8>,
            ra: Option<u8>,
            rd_also_read: bool,
            reads_nzcv: bool,
            writes_nzcv: bool,
        },
        LdrLiteral {
            rt: u8,
            v: bool,
            opc: u8,
            addr: u64,
        },
        LdStSingle {
            rt: u8,
            rn: u8,
            rm: Option<(u8, u8, u8)>, // (rm, option, shift)
            imm: i64,
            wback: Option<bool>, // None = offset, Some(false) = post, Some(true) = pre
            size: u8,
            v: bool,
            opc: u8,
            scale: u8,
        },
        LdStPair {
            rt: u8,
            rt2: u8,
            rn: u8,
            imm: i64,
            mode: u8, // 00/10=offset, 01=post, 11=pre
            is_load: bool,
            v: bool,
            scale: u8,
            is_ldpsw: bool,
        },
        Branch(BranchKind),
    }

    #[derive(Clone, Copy)]
    enum BranchKind {
        B {
            target: u64,
        },
        Bl {
            target: u64,
            link_pc: u64,
        },
        BCond {
            cond: u8,
            target: u64,
            fallthrough: u64,
        },
        Cbz {
            is64: bool,
            nz: bool,
            rt: u8,
            target: u64,
            fallthrough: u64,
        },
        Tbz {
            bit_pos: u8,
            nz: bool,
            rt: u8,
            target: u64,
            fallthrough: u64,
        },
        Br {
            rn: u8,
        },
        Blr {
            rn: u8,
            link_pc: u64,
        },
    }

    fn decode_for_jit(word: u32, pc: u64) -> Option<DecodedOp> {
        let op0 = (word >> 25) & 0xf;
        let kind = match op0 {
            0b1000 | 0b1001 => decode_dp_imm(word, pc)?,
            0b1010 | 0b1011 => decode_branch_sys(word, pc)?,
            0b0100 | 0b0110 | 0b1100 | 0b1110 => decode_ldst(word, pc)?,
            0b0101 | 0b1101 => decode_dp_reg(word)?,
            _ => return None,
        };
        Some(DecodedOp { pc, kind })
    }

    fn decode_dp_imm(word: u32, pc: u64) -> Option<OpKind> {
        let op0 = bits(word, 25, 23);
        match op0 {
            // ADR / ADRP
            0b000 | 0b001 => {
                let op = bit(word, 31);
                let immlo = bits(word, 30, 29) as u64;
                let immhi = bits(word, 23, 5) as u64;
                let rd = bits(word, 4, 0) as u8;
                let imm21 = (immhi << 2) | immlo;
                let signed = sign_extend(imm21, 21);
                let target = if op == 0 {
                    pc.wrapping_add(signed)
                } else {
                    (pc & !0xfff).wrapping_add(signed << 12)
                };
                if rd == 31 {
                    Some(OpKind::Nop)
                } else {
                    Some(OpKind::Adr { rd, target })
                }
            }

            // ADD/ADDS/SUB/SUBS (immediate)
            0b010 => {
                let set_flags = bit(word, 29) != 0;
                let rn = bits(word, 9, 5) as u8;
                let rd = bits(word, 4, 0) as u8;
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, !set_flags)),
                    rn: Some((rn, true)),
                    rm: None,
                    ra: None,
                    rd_also_read: false,
                    reads_nzcv: false,
                    writes_nzcv: set_flags,
                })
            }

            // Logical (immediate): AND / ORR / EOR / ANDS
            0b100 => {
                let is64 = bit(word, 31) != 0;
                let opc = bits(word, 30, 29);
                let n_bit = bit(word, 22);
                let immr = bits(word, 21, 16);
                let imms = bits(word, 15, 10);
                let rn = bits(word, 9, 5) as u8;
                let rd = bits(word, 4, 0) as u8;
                let datasize = if is64 { 64 } else { 32 };
                decode_bit_masks(n_bit, imms, immr, datasize, true)?;
                let set_flags = opc == 0b11;
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, !set_flags)),
                    rn: Some((rn, false)),
                    rm: None,
                    ra: None,
                    rd_also_read: false,
                    reads_nzcv: false,
                    writes_nzcv: set_flags,
                })
            }

            // Move wide (immediate): MOVN / MOVZ / MOVK
            0b101 => {
                let is64 = bit(word, 31) != 0;
                let opc = bits(word, 30, 29);
                let hw = bits(word, 22, 21);
                let rd = bits(word, 4, 0) as u8;
                if (!is64 && hw >= 2) || opc == 0b01 {
                    return None;
                }
                if rd == 31 {
                    return Some(OpKind::Nop);
                }
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, false)),
                    rn: None,
                    rm: None,
                    ra: None,
                    rd_also_read: opc == 0b11,
                    reads_nzcv: false,
                    writes_nzcv: false,
                })
            }

            // Bitfield: SBFM / BFM / UBFM
            0b110 => {
                let sf = bit(word, 31);
                let is64 = sf != 0;
                let opc = bits(word, 30, 29);
                let n_bit = bit(word, 22);
                let immr = bits(word, 21, 16);
                let imms = bits(word, 15, 10);
                let rn = bits(word, 9, 5) as u8;
                let rd = bits(word, 4, 0) as u8;
                if opc == 0b11 || n_bit != sf || (!is64 && (immr >= 32 || imms >= 32)) {
                    return None;
                }
                let datasize = if is64 { 64 } else { 32 };
                decode_bit_masks(n_bit, imms, immr, datasize, false)?;
                if rd == 31 {
                    return Some(OpKind::Nop);
                }
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, false)),
                    rn: Some((rn, false)),
                    rm: None,
                    ra: None,
                    rd_also_read: opc == 0b01,
                    reads_nzcv: false,
                    writes_nzcv: false,
                })
            }

            // Extract: EXTR
            0b111 => {
                let sf = bit(word, 31);
                let is64 = sf != 0;
                let op21 = bits(word, 30, 29);
                let n_bit = bit(word, 22);
                let o0 = bit(word, 21);
                let rm = bits(word, 20, 16) as u8;
                let imms = bits(word, 15, 10);
                let rn = bits(word, 9, 5) as u8;
                let rd = bits(word, 4, 0) as u8;
                if op21 != 0 || o0 != 0 || n_bit != sf || (!is64 && imms >= 32) {
                    return None;
                }
                if rd == 31 {
                    return Some(OpKind::Nop);
                }
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, false)),
                    rn: Some((rn, false)),
                    rm: Some(rm),
                    ra: None,
                    rd_also_read: false,
                    reads_nzcv: false,
                    writes_nzcv: false,
                })
            }

            _ => None,
        }
    }

    fn decode_dp_reg(word: u32) -> Option<OpKind> {
        let op1 = bit(word, 28);
        let op2 = bits(word, 24, 21);

        if op1 == 0 {
            if bit(word, 24) == 0 {
                // Logical (shifted register)
                let is64 = bit(word, 31) != 0;
                let opc = bits(word, 30, 29);
                let rm = bits(word, 20, 16) as u8;
                let imm6 = bits(word, 15, 10);
                let rn = bits(word, 9, 5) as u8;
                let rd = bits(word, 4, 0) as u8;
                if !is64 && imm6 >= 32 {
                    return None;
                }
                let set_flags = opc == 0b11;
                if !set_flags && rd == 31 {
                    return Some(OpKind::Nop);
                }
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, false)),
                    rn: Some((rn, false)),
                    rm: Some(rm),
                    ra: None,
                    rd_also_read: false,
                    reads_nzcv: false,
                    writes_nzcv: set_flags,
                })
            } else if bit(word, 21) == 0 {
                // Add/subtract (shifted register)
                let is64 = bit(word, 31) != 0;
                let set_flags = bit(word, 29) != 0;
                let shift = bits(word, 23, 22);
                let rm = bits(word, 20, 16) as u8;
                let imm6 = bits(word, 15, 10);
                let rn = bits(word, 9, 5) as u8;
                let rd = bits(word, 4, 0) as u8;
                if shift == 0b11 || (!is64 && imm6 >= 32) {
                    return None;
                }
                if !set_flags && rd == 31 {
                    return Some(OpKind::Nop);
                }
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, false)),
                    rn: Some((rn, false)),
                    rm: Some(rm),
                    ra: None,
                    rd_also_read: false,
                    reads_nzcv: false,
                    writes_nzcv: set_flags,
                })
            } else {
                // Add/subtract (extended register)
                let set_flags = bit(word, 29) != 0;
                let opt = bits(word, 23, 22);
                let rm = bits(word, 20, 16) as u8;
                let imm3 = bits(word, 12, 10);
                let rn = bits(word, 9, 5) as u8;
                let rd = bits(word, 4, 0) as u8;
                if opt != 0 || imm3 > 4 {
                    return None;
                }
                Some(OpKind::Alu {
                    word,
                    rd: Some((rd, !set_flags)),
                    rn: Some((rn, true)),
                    rm: Some(rm),
                    ra: None,
                    rd_also_read: false,
                    reads_nzcv: false,
                    writes_nzcv: set_flags,
                })
            }
        } else if (op2 & 0b1000) != 0 {
            // Data-processing (3 source)
            let is64 = bit(word, 31) != 0;
            let op54 = bits(word, 30, 29);
            let op31 = bits(word, 23, 21);
            let rm = bits(word, 20, 16) as u8;
            let o0 = bit(word, 15);
            let ra = bits(word, 14, 10) as u8;
            let rn = bits(word, 9, 5) as u8;
            let rd = bits(word, 4, 0) as u8;
            if op54 != 0 {
                return None;
            }
            let uses_ra = match (is64, op31, o0) {
                (_, 0b000, 0 | 1) | (true, 0b001, 0 | 1) | (true, 0b101, 0 | 1) => true,
                (true, 0b010, 0) | (true, 0b110, 0) => false,
                _ => return None,
            };
            if rd == 31 {
                return Some(OpKind::Nop);
            }
            Some(OpKind::Alu {
                word,
                rd: Some((rd, false)),
                rn: Some((rn, false)),
                rm: Some(rm),
                ra: if uses_ra { Some(ra) } else { None },
                rd_also_read: false,
                reads_nzcv: false,
                writes_nzcv: false,
            })
        } else {
            match op2 {
                // ADC / ADCS / SBC / SBCS
                0b0000 => {
                    if bits(word, 15, 10) != 0 {
                        return None;
                    }
                    let set_flags = bit(word, 29) != 0;
                    let rm = bits(word, 20, 16) as u8;
                    let rn = bits(word, 9, 5) as u8;
                    let rd = bits(word, 4, 0) as u8;
                    if !set_flags && rd == 31 {
                        return Some(OpKind::Nop);
                    }
                    Some(OpKind::Alu {
                        word,
                        rd: Some((rd, false)),
                        rn: Some((rn, false)),
                        rm: Some(rm),
                        ra: None,
                        rd_also_read: false,
                        reads_nzcv: true,
                        writes_nzcv: set_flags,
                    })
                }

                // CCMP / CCMN (register & immediate)
                0b0010 => {
                    if bit(word, 29) != 1 || bit(word, 10) != 0 || bit(word, 4) != 0 {
                        return None;
                    }
                    let is_imm = bit(word, 11) != 0;
                    let rm = bits(word, 20, 16) as u8;
                    let rn = bits(word, 9, 5) as u8;
                    Some(OpKind::Alu {
                        word,
                        rd: None,
                        rn: Some((rn, false)),
                        rm: if is_imm { None } else { Some(rm) },
                        ra: None,
                        rd_also_read: false,
                        reads_nzcv: true,
                        writes_nzcv: true,
                    })
                }

                // CSEL / CSINC / CSINV / CSNEG
                0b0100 => {
                    if bit(word, 29) != 0 || bit(word, 11) != 0 {
                        return None;
                    }
                    let rm = bits(word, 20, 16) as u8;
                    let rn = bits(word, 9, 5) as u8;
                    let rd = bits(word, 4, 0) as u8;
                    if rd == 31 {
                        return Some(OpKind::Nop);
                    }
                    Some(OpKind::Alu {
                        word,
                        rd: Some((rd, false)),
                        rn: Some((rn, false)),
                        rm: Some(rm),
                        ra: None,
                        rd_also_read: false,
                        reads_nzcv: true,
                        writes_nzcv: false,
                    })
                }

                // Data-processing (1 source & 2 source)
                0b0110 => {
                    if bit(word, 29) != 0 {
                        return None;
                    }
                    let is64 = bit(word, 31) != 0;
                    let rn = bits(word, 9, 5) as u8;
                    let rd = bits(word, 4, 0) as u8;
                    if bit(word, 30) == 1 {
                        // 1-source: RBIT / REV16 / REV32 / REV / CLZ / CLS
                        let opcode2 = bits(word, 20, 16);
                        let opcode = bits(word, 15, 10);
                        if opcode2 != 0 {
                            return None;
                        }
                        match opcode {
                            0b000000 | 0b000001 | 0b000010 | 0b000100 | 0b000101 => {}
                            0b000011 if is64 => {}
                            _ => return None,
                        }
                        if rd == 31 {
                            return Some(OpKind::Nop);
                        }
                        Some(OpKind::Alu {
                            word,
                            rd: Some((rd, false)),
                            rn: Some((rn, false)),
                            rm: None,
                            ra: None,
                            rd_also_read: false,
                            reads_nzcv: false,
                            writes_nzcv: false,
                        })
                    } else {
                        // 2-source: UDIV / SDIV / LSLV / LSRV / ASRV / RORV
                        let rm = bits(word, 20, 16) as u8;
                        let opcode = bits(word, 15, 10);
                        match opcode {
                            0b000010 | 0b000011 | 0b001000..=0b001011 => {}
                            _ => return None,
                        }
                        if rd == 31 {
                            return Some(OpKind::Nop);
                        }
                        Some(OpKind::Alu {
                            word,
                            rd: Some((rd, false)),
                            rn: Some((rn, false)),
                            rm: Some(rm),
                            ra: None,
                            rd_also_read: false,
                            reads_nzcv: false,
                            writes_nzcv: false,
                        })
                    }
                }

                _ => None,
            }
        }
    }

    fn decode_branch_sys(word: u32, pc: u64) -> Option<OpKind> {
        let op0 = bits(word, 31, 29);
        let b25 = bit(word, 25);
        let fallthrough = pc.wrapping_add(4);

        match op0 {
            // B / BL
            0b000 | 0b100 => {
                let imm26 = bits(word, 25, 0) as u64;
                let offset = sign_extend(imm26 << 2, 28);
                let target = pc.wrapping_add(offset);
                if op0 == 0b100 {
                    Some(OpKind::Branch(BranchKind::Bl {
                        target,
                        link_pc: fallthrough,
                    }))
                } else {
                    Some(OpKind::Branch(BranchKind::B { target }))
                }
            }

            // CBZ / CBNZ / TBZ / TBNZ
            0b001 | 0b101 => {
                if b25 == 0 {
                    let is64 = bit(word, 31) != 0;
                    let nz = bit(word, 24) != 0;
                    let imm19 = bits(word, 23, 5) as u64;
                    let rt = bits(word, 4, 0) as u8;
                    let target = pc.wrapping_add(sign_extend(imm19 << 2, 21));
                    Some(OpKind::Branch(BranchKind::Cbz {
                        is64,
                        nz,
                        rt,
                        target,
                        fallthrough,
                    }))
                } else {
                    let b5 = bit(word, 31);
                    let b40 = bits(word, 23, 19);
                    let bit_pos = ((b5 << 5) | b40) as u8;
                    let nz = bit(word, 24) != 0;
                    let imm14 = bits(word, 18, 5) as u64;
                    let rt = bits(word, 4, 0) as u8;
                    let target = pc.wrapping_add(sign_extend(imm14 << 2, 16));
                    Some(OpKind::Branch(BranchKind::Tbz {
                        bit_pos,
                        nz,
                        rt,
                        target,
                        fallthrough,
                    }))
                }
            }

            // B.cond
            0b010 => {
                if b25 != 0 || bit(word, 24) != 0 || bit(word, 4) != 0 {
                    return None;
                }
                let imm19 = bits(word, 23, 5) as u64;
                let cond = bits(word, 3, 0) as u8;
                let target = pc.wrapping_add(sign_extend(imm19 << 2, 21));
                Some(OpKind::Branch(BranchKind::BCond {
                    cond,
                    target,
                    fallthrough,
                }))
            }

            // BR / BLR / RET / System
            0b110 => {
                if b25 == 1 {
                    let opc = bits(word, 24, 21);
                    let op2 = bits(word, 20, 16);
                    let op3 = bits(word, 15, 10);
                    let rn = bits(word, 9, 5) as u8;
                    let op4 = bits(word, 4, 0);
                    if op2 != 0b11111 || op3 != 0 || op4 != 0 {
                        return None;
                    }
                    match opc {
                        0b0000 | 0b0010 => Some(OpKind::Branch(BranchKind::Br { rn })),
                        0b0001 => Some(OpKind::Branch(BranchKind::Blr {
                            rn,
                            link_pc: fallthrough,
                        })),
                        _ => None,
                    }
                } else if bit(word, 24) == 1 && bits(word, 24, 22) == 0b100 {
                    // System space: HINTs (NOP/YIELD/BTI/PAC hints) and MRS TPIDR*_EL0
                    let l = bit(word, 21);
                    let op0 = bits(word, 20, 19);
                    let op1 = bits(word, 18, 16);
                    let crn = bits(word, 15, 12);
                    let crm = bits(word, 11, 8);
                    let op2 = bits(word, 7, 5);
                    let rt = bits(word, 4, 0) as u8;
                    if l == 0 && op0 == 0 && op1 == 3 && crn == 2 && rt == 31 {
                        return Some(OpKind::Nop);
                    }
                    if l == 1 && op0 == 3 && op1 == 3 && crn == 13 && crm == 0 {
                        if op2 == 2 || op2 == 3 {
                            return if rt == 31 {
                                Some(OpKind::Nop)
                            } else {
                                Some(OpKind::MrsTpidr {
                                    rd: rt,
                                    is_ro: op2 == 3,
                                })
                            };
                        }
                    }
                    None
                } else {
                    None
                }
            }

            _ => None,
        }
    }

    fn decode_ldst(word: u32, pc: u64) -> Option<OpKind> {
        // Load register (literal): bits [29:27]=011, [25:24]=00
        if bits(word, 29, 27) == 0b011 && bits(word, 25, 24) == 0b00 {
            let opc = bits(word, 31, 30) as u8;
            let v = bit(word, 26) != 0;
            let imm19 = bits(word, 23, 5) as u64;
            let rt = bits(word, 4, 0) as u8;
            let addr = pc.wrapping_add(sign_extend(imm19 << 2, 21));
            if !v && opc == 0b11 {
                return Some(OpKind::Nop); // PRFM (literal)
            }
            if v && opc == 0b11 {
                return None;
            }
            return Some(OpKind::LdrLiteral { rt, v, opc, addr });
        }

        // Load/store register pair: bits [29:27]=101, [25]=0
        if bits(word, 29, 27) == 0b101 && bit(word, 25) == 0 {
            let opc = bits(word, 31, 30);
            let v = bit(word, 26) != 0;
            let mode = bits(word, 24, 23) as u8;
            let is_load = bit(word, 22) != 0;
            let imm7 = bits(word, 21, 15) as u64;
            let rt2 = bits(word, 14, 10) as u8;
            let rn = bits(word, 9, 5) as u8;
            let rt = bits(word, 4, 0) as u8;
            let (scale, is_ldpsw) = if !v {
                match (opc, is_load) {
                    (0b00, _) => (2u8, false),
                    (0b01, true) => (2u8, true),
                    (0b10, _) => (3u8, false),
                    _ => return None,
                }
            } else {
                match opc {
                    0b00 => (2u8, false),
                    0b01 => (3u8, false),
                    0b10 => (4u8, false),
                    _ => return None,
                }
            };
            let imm = sign_extend_i64(imm7, 7) << scale;
            return Some(OpKind::LdStPair {
                rt,
                rt2,
                rn,
                imm,
                mode,
                is_load,
                v,
                scale,
                is_ldpsw,
            });
        }

        // Load/store single register: bits [29:27]=111, [25]=0
        if bits(word, 29, 27) == 0b111 && bit(word, 25) == 0 {
            let size = bits(word, 31, 30) as u8;
            let v = bit(word, 26) != 0;
            let b24 = bit(word, 24);
            let opc = bits(word, 23, 22) as u8;
            let rn = bits(word, 9, 5) as u8;
            let rt = bits(word, 4, 0) as u8;

            // Skip LSE atomics & LDAPR
            if b24 == 0 && !v && bit(word, 21) == 1 && bits(word, 11, 10) == 0b00 {
                return None;
            }

            let scale = if v && size == 0 && (opc & 0b10) != 0 {
                4u8
            } else {
                size
            };

            // Validate (v, size, opc) combinations matching exec_ldst_single
            if !v {
                match (size, opc) {
                    (0b11, 0b10) => return Some(OpKind::Nop), // PRFM
                    (_, 0b00 | 0b01) | (0b00 | 0b01 | 0b10, 0b10) | (0b00 | 0b01, 0b11) => {}
                    _ => return None,
                }
            } else if size != 0 && (opc & 0b10) != 0 {
                // Only size==0 has opc 10/11 (128-bit Q). Other sizes with opc 10/11 are undefined/unhandled.
                return None;
            }

            let (rm, imm, wback) = if b24 == 1 {
                let imm12 = bits(word, 21, 10) as i64;
                (None, imm12 << scale, None)
            } else if bit(word, 21) == 0 {
                let imm9 = sign_extend_i64(bits(word, 20, 12) as u64, 9);
                match bits(word, 11, 10) {
                    0b00 | 0b10 => (None, imm9, None),
                    0b01 => (None, imm9, Some(false)), // post-index
                    0b11 => (None, imm9, Some(true)),  // pre-index
                    _ => return None,
                }
            } else if bits(word, 11, 10) == 0b10 {
                let rm = bits(word, 20, 16) as u8;
                let option = bits(word, 15, 13) as u8;
                let s_bit = bit(word, 12);
                if (option & 0b010) == 0 {
                    return None;
                }
                let shift = if s_bit != 0 { scale } else { 0 };
                (Some((rm, option, shift)), 0, None)
            } else {
                return None;
            };

            return Some(OpKind::LdStSingle {
                rt,
                rn,
                rm,
                imm,
                wback,
                size,
                v,
                opc,
                scale,
            });
        }

        None
    }

    // -------------------------------------------------------------------------
    // Register usage analysis & static whole-block register allocation
    // -------------------------------------------------------------------------

    struct BlockPlan {
        // Map guest reg id (0..=30 = X0..X30, 31 = SP) -> host reg (or None if uncached)
        reg_map: [Option<u32>; 32],
        // All cached guest regs to preload in prologue
        preload_regs: Vec<(u8, u32)>,
        // Cached guest regs that may be written and must be flushed in epilogue
        flush_regs: Vec<(u8, u32)>,
        uses_nzcv: bool,
        writes_nzcv: bool,
        is_self_loop: bool,
    }

    fn analyze_block(start_pc: u64, ops: &[DecodedOp]) -> BlockPlan {
        let mut counts = [0u32; 32];
        let mut write_mask = 0u32;
        let mut uses_nzcv = false;
        let mut writes_nzcv = false;

        let mut note = |g: u8, sp_aware: bool, is_write: bool| {
            if g < 31 || sp_aware {
                counts[g as usize] += 1;
                if is_write {
                    write_mask |= 1u32 << g;
                }
            }
        };

        for op in ops {
            match op.kind {
                OpKind::Nop => {}
                OpKind::Adr { rd, .. } => note(rd, false, true),
                OpKind::MrsTpidr { rd, .. } => note(rd, false, true),
                OpKind::Alu {
                    rd,
                    rn,
                    rm,
                    ra,
                    rd_also_read,
                    reads_nzcv,
                    writes_nzcv: w_nzcv,
                    ..
                } => {
                    if let Some((r, sp)) = rn {
                        note(r, sp, false);
                    }
                    if let Some(r) = rm {
                        note(r, false, false);
                    }
                    if let Some(r) = ra {
                        note(r, false, false);
                    }
                    if let Some((r, sp)) = rd {
                        if rd_also_read {
                            note(r, sp, false);
                        }
                        note(r, sp, true);
                    }
                    if reads_nzcv {
                        uses_nzcv = true;
                    }
                    if w_nzcv {
                        uses_nzcv = true;
                        writes_nzcv = true;
                    }
                }
                OpKind::LdrLiteral { rt, v, .. } => {
                    if !v {
                        note(rt, false, true);
                    }
                }
                OpKind::LdStSingle {
                    rt,
                    rn,
                    rm,
                    wback,
                    v,
                    opc,
                    ..
                } => {
                    note(rn, true, false);
                    if wback.is_some() {
                        note(rn, true, true);
                    }
                    if let Some((r, _, _)) = rm {
                        note(r, false, false);
                    }
                    if !v {
                        if opc == 0b00 {
                            note(rt, false, false);
                        } else {
                            note(rt, false, true);
                        }
                    }
                }
                OpKind::LdStPair {
                    rt,
                    rt2,
                    rn,
                    mode,
                    is_load,
                    v,
                    ..
                } => {
                    note(rn, true, false);
                    if mode == 0b01 || mode == 0b11 {
                        note(rn, true, true);
                    }
                    if !v {
                        if is_load {
                            note(rt, false, true);
                            note(rt2, false, true);
                        } else {
                            note(rt, false, false);
                            note(rt2, false, false);
                        }
                    }
                }
                OpKind::Branch(b) => match b {
                    BranchKind::B { .. } => {}
                    BranchKind::Bl { .. } => note(30, false, true),
                    BranchKind::BCond { cond, .. } => {
                        if cond < 0xe {
                            uses_nzcv = true;
                        }
                    }
                    BranchKind::Cbz { rt, .. } | BranchKind::Tbz { rt, .. } => {
                        note(rt, false, false);
                    }
                    BranchKind::Br { rn } => note(rn, false, false),
                    BranchKind::Blr { rn, .. } => {
                        note(rn, false, false);
                        note(30, false, true);
                    }
                },
            }
        }

        let is_self_loop = match ops.last().map(|o| o.kind) {
            Some(OpKind::Branch(BranchKind::B { target })) => target == start_pc,
            Some(OpKind::Branch(BranchKind::BCond { target, .. })) => target == start_pc,
            Some(OpKind::Branch(BranchKind::Cbz {
                target, rt, nz, ..
            })) => target == start_pc && !(rt == 31 && nz),
            Some(OpKind::Branch(BranchKind::Tbz {
                target, rt, nz, ..
            })) => target == start_pc && !(rt == 31 && nz),
            _ => false,
        };

        // Rank used guest registers by access count (descending) and assign up to 19 host regs.
        let mut used: Vec<(u8, u32)> = (0..32u8)
            .filter_map(|g| {
                let c = counts[g as usize];
                if c > 0 { Some((g, c)) } else { None }
            })
            .collect();
        used.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut reg_map = [None; 32];
        let mut preload_regs = Vec::with_capacity(used.len().min(CACHE_POOL.len()));
        let mut flush_regs = Vec::with_capacity(used.len().min(CACHE_POOL.len()));
        for ((g, _), &host) in used.iter().zip(CACHE_POOL.iter()) {
            reg_map[*g as usize] = Some(host);
            preload_regs.push((*g, host));
            if (write_mask & (1u32 << *g)) != 0 {
                flush_regs.push((*g, host));
            }
        }

        BlockPlan {
            reg_map,
            preload_regs,
            flush_regs,
            uses_nzcv,
            writes_nzcv,
            is_self_loop,
        }
    }

    #[inline(always)]
    fn guest_reg_offset(g: u8) -> usize {
        if g < 31 {
            OFF_X + (g as usize) * 8
        } else {
            OFF_SP
        }
    }

    // -------------------------------------------------------------------------
    // AArch64 host instruction emitter
    // -------------------------------------------------------------------------

    struct BailPatch {
        branch_pos: usize,
        insn_idx: u32,
        insn_pc: u64,
    }

    struct Emitter {
        code: Vec<u32>,
        nzcv_in_flags: bool,
        nzcv_dirty: bool,
        bails: Vec<BailPatch>,
    }

    impl Emitter {
        fn new() -> Self {
            Self {
                code: Vec::with_capacity(256),
                nzcv_in_flags: false,
                nzcv_dirty: false,
                bails: Vec::new(),
            }
        }

        #[inline(always)]
        fn pos(&self) -> usize {
            self.code.len()
        }

        #[inline(always)]
        fn emit(&mut self, word: u32) {
            self.code.push(word);
        }

        #[inline(always)]
        fn emit_mov_x(&mut self, rd: u32, rm: u32) {
            if rd != rm {
                // ORR Xd, XZR, Xm
                self.emit(0xaa00_03e0 | (rm << 16) | rd);
            }
        }

        fn emit_mov_imm64(&mut self, rd: u32, val: u64) {
            if val == 0 {
                self.emit(0xd280_0000 | rd); // MOVZ Xd, #0
                return;
            }
            let mut first = true;
            for hw in 0..4u32 {
                let chunk = ((val >> (hw * 16)) & 0xffff) as u32;
                if chunk != 0 {
                    let base = if first { 0xd280_0000 } else { 0xf280_0000 };
                    self.emit(base | (hw << 21) | (chunk << 5) | rd);
                    first = false;
                }
            }
        }

        #[inline(always)]
        fn emit_ldr_x_uimm(&mut self, rt: u32, rn: u32, byte_off: usize) {
            debug_assert!(byte_off % 8 == 0 && byte_off / 8 < 4096);
            self.emit(0xf940_0000 | (((byte_off / 8) as u32) << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_str_x_uimm(&mut self, rt: u32, rn: u32, byte_off: usize) {
            debug_assert!(byte_off % 8 == 0 && byte_off / 8 < 4096);
            self.emit(0xf900_0000 | (((byte_off / 8) as u32) << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_ldr_w_uimm(&mut self, rt: u32, rn: u32, byte_off: usize) {
            debug_assert!(byte_off % 4 == 0 && byte_off / 4 < 4096);
            self.emit(0xb940_0000 | (((byte_off / 4) as u32) << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_str_w_uimm(&mut self, rt: u32, rn: u32, byte_off: usize) {
            debug_assert!(byte_off % 4 == 0 && byte_off / 4 < 4096);
            self.emit(0xb900_0000 | (((byte_off / 4) as u32) << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_ldr_q_uimm(&mut self, vt: u32, rn: u32, byte_off: usize) {
            debug_assert!(byte_off % 16 == 0 && byte_off / 16 < 4096);
            self.emit(0x3dc0_0000 | (((byte_off / 16) as u32) << 10) | (rn << 5) | vt);
        }

        #[inline(always)]
        fn emit_str_q_uimm(&mut self, vt: u32, rn: u32, byte_off: usize) {
            debug_assert!(byte_off % 16 == 0 && byte_off / 16 < 4096);
            self.emit(0x3d80_0000 | (((byte_off / 16) as u32) << 10) | (rn << 5) | vt);
        }

        #[inline(always)]
        fn emit_stp_x_pre(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
            let imm7 = ((byte_off / 8) as u32) & 0x7f;
            self.emit(0xa980_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_stp_x_off(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
            let imm7 = ((byte_off / 8) as u32) & 0x7f;
            self.emit(0xa900_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_ldp_x_off(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
            let imm7 = ((byte_off / 8) as u32) & 0x7f;
            self.emit(0xa940_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_ldp_x_post(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
            let imm7 = ((byte_off / 8) as u32) & 0x7f;
            self.emit(0xa8c0_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt);
        }

        #[inline(always)]
        fn emit_add_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
            debug_assert!(imm12 < 4096);
            self.emit(0x9100_0000 | (imm12 << 10) | (rn << 5) | rd);
        }

        #[inline(always)]
        fn emit_add_imm_lsl12(&mut self, rd: u32, rn: u32, imm12: u32) {
            debug_assert!(imm12 < 4096);
            self.emit(0x9140_0000 | (imm12 << 10) | (rn << 5) | rd);
        }

        #[inline(always)]
        fn emit_sub_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
            debug_assert!(imm12 < 4096);
            self.emit(0xd100_0000 | (imm12 << 10) | (rn << 5) | rd);
        }

        fn emit_add_signed_off(&mut self, rd: u32, rn: u32, off: i64) {
            if off == 0 {
                self.emit_mov_x(rd, rn);
            } else if off > 0 {
                let u = off as u64;
                if u < 4096 {
                    self.emit_add_imm(rd, rn, u as u32);
                } else if (u & 0xfff) == 0 && (u >> 12) < 4096 {
                    self.emit_add_imm_lsl12(rd, rn, (u >> 12) as u32);
                } else {
                    debug_assert!((u >> 12) < 4096);
                    self.emit_add_imm_lsl12(rd, rn, (u >> 12) as u32);
                    self.emit_add_imm(rd, rd, (u & 0xfff) as u32);
                }
            } else {
                let neg = (-off) as u64;
                debug_assert!(neg < 4096);
                self.emit_sub_imm(rd, rn, neg as u32);
            }
        }

        #[inline(always)]
        fn emit_b_placeholder(&mut self) -> usize {
            let p = self.pos();
            self.emit(0x1400_0000);
            p
        }

        #[inline(always)]
        fn patch_b(&mut self, pos: usize, target: usize) {
            let rel = (target as isize - pos as isize) as i32;
            self.code[pos] = 0x1400_0000 | ((rel as u32) & 0x03ff_ffff);
        }

        #[inline(always)]
        fn emit_bcond_placeholder(&mut self, cond: u32) -> usize {
            let p = self.pos();
            self.emit(0x5400_0000 | (cond & 0xf));
            p
        }

        #[inline(always)]
        fn patch_bcond(&mut self, pos: usize, target: usize) {
            let rel = (target as isize - pos as isize) as i32;
            let cond = self.code[pos] & 0xf;
            self.code[pos] = 0x5400_0000 | (((rel as u32) & 0x7_ffff) << 5) | cond;
        }

        #[inline(always)]
        fn emit_cbz_placeholder(&mut self, is64: bool, nz: bool, rt: u32) -> usize {
            let p = self.pos();
            self.emit(((is64 as u32) << 31) | 0x3400_0000 | ((nz as u32) << 24) | rt);
            p
        }

        #[inline(always)]
        fn patch_cbz(&mut self, pos: usize, target: usize) {
            let rel = (target as isize - pos as isize) as i32;
            let base = self.code[pos] & !((0x7_ffff) << 5);
            self.code[pos] = base | (((rel as u32) & 0x7_ffff) << 5);
        }

        #[inline(always)]
        fn emit_tbz_placeholder(&mut self, bit_pos: u8, nz: bool, rt: u32) -> usize {
            let p = self.pos();
            let b5 = ((bit_pos >> 5) & 1) as u32;
            let b40 = (bit_pos & 0x1f) as u32;
            self.emit((b5 << 31) | 0x3600_0000 | ((nz as u32) << 24) | (b40 << 19) | rt);
            p
        }

        #[inline(always)]
        fn patch_tbz(&mut self, pos: usize, target: usize) {
            let rel = (target as isize - pos as isize) as i32;
            let base = self.code[pos] & !((0x3fff) << 5);
            self.code[pos] = base | (((rel as u32) & 0x3fff) << 5);
        }

        #[inline(always)]
        fn ensure_nzcv_in_flags(&mut self) {
            if !self.nzcv_in_flags {
                // MSR NZCV, x28
                self.emit(0xd51b_4200 | HOST_NZCV);
                self.nzcv_in_flags = true;
            }
        }

        #[inline(always)]
        fn flush_nzcv_to_shadow(&mut self) {
            if self.nzcv_dirty {
                // MRS x28, NZCV (does NOT modify host PSTATE.NZCV)
                self.emit(0xd53b_4200 | HOST_NZCV);
                self.nzcv_dirty = false;
            }
        }

        #[inline(always)]
        fn clobber_host_flags(&mut self) {
            self.flush_nzcv_to_shadow();
            self.nzcv_in_flags = false;
        }

        /// Inline FastTlbEntry lookup.
        /// Input: `SCRATCH0 (x14)` = guest virtual address (possibly TBI0-tagged).
        /// On hit: `SCRATCH0 (x14)` = `host_ptr` (page base), `SCRATCH1 (x15)` = `page_off`.
        /// Clobbers: `SCRATCH0..=SCRATCH3` and host `PSTATE.NZCV`.
        fn emit_tlb_lookup(
            &mut self,
            access_size: u32,
            is_write: bool,
            insn_idx: u32,
            insn_pc: u64,
        ) {
            self.clobber_host_flags();

            // x14 = addr & 0x00ff_ffff_ffff_ffff (AND X14, X14, #0x00ff_ffff_ffff_ffff)
            self.emit(0x9240_dc00 | (SCRATCH0 << 5) | SCRATCH0);
            // x15 = x14 & 0x3fff (AND X15, X14, #0x3fff: N=1, immr=0, imms=13)
            self.emit(0x9240_3400 | (SCRATCH0 << 5) | SCRATCH1);

            if access_size > 1 {
                // x16 = page_off + access_size
                self.emit_add_imm(SCRATCH2, SCRATCH1, access_size);
                // CMP x16, #(4 << 12) (== 16384 = PAGE_SIZE)
                self.emit(0xf140_001f | (4 << 10) | (SCRATCH2 << 5));
                // B.HI bail
                let p = self.emit_bcond_placeholder(0x8);
                self.bails.push(BailPatch {
                    branch_pos: p,
                    insn_idx,
                    insn_pc,
                });
            }

            // x16 = x14 >> 14 (UBFM X16, X14, #14, #63)
            self.emit(0xd34e_fc00 | (SCRATCH0 << 5) | SCRATCH2);
            // x17 = x16 & 0x3ff (AND X17, X16, #0x3ff: N=1, immr=0, imms=9)
            self.emit(0x9240_2400 | (SCRATCH2 << 5) | SCRATCH3);
            // x17 = x17 + (x17 << 1) = idx * 3
            self.emit(0x8b00_0400 | (SCRATCH3 << 16) | (SCRATCH3 << 5) | SCRATCH3);
            // x17 = x20 + (x17 << 3) = fast_tlb + idx * 24
            self.emit(0x8b00_0c00 | (SCRATCH3 << 16) | (HOST_TLB << 5) | SCRATCH3);
            // x14 = entry->tag_read (0) or entry->tag_write (8)
            let tag_off = if is_write { OFF_TLB_WRITE } else { OFF_TLB_READ };
            self.emit_ldr_x_uimm(SCRATCH0, SCRATCH3, tag_off);
            // CMP x14, x16 (SUBS XZR, X14, X16)
            self.emit(0xeb00_001f | (SCRATCH2 << 16) | (SCRATCH0 << 5));
            // B.NE bail
            let p = self.emit_bcond_placeholder(0x1);
            self.bails.push(BailPatch {
                branch_pos: p,
                insn_idx,
                insn_pc,
            });
            // x14 = entry->host_ptr
            self.emit_ldr_x_uimm(SCRATCH0, SCRATCH3, OFF_TLB_HOST);
        }

        fn load_guest_reg(&mut self, plan: &BlockPlan, g: u8, sp_aware: bool, scratch: u32) -> u32 {
            if g == 31 && !sp_aware {
                return 31; // host XZR
            }
            if let Some(h) = plan.reg_map[g as usize] {
                h
            } else {
                self.emit_ldr_x_uimm(scratch, HOST_STATE, guest_reg_offset(g));
                scratch
            }
        }

        fn store_guest_reg_if_uncached(
            &mut self,
            plan: &BlockPlan,
            g: u8,
            sp_aware: bool,
            src: u32,
        ) {
            if g == 31 && !sp_aware {
                return;
            }
            if plan.reg_map[g as usize].is_none() {
                self.emit_str_x_uimm(src, HOST_STATE, guest_reg_offset(g));
            }
        }
    }

    fn emit_block(start_pc: u64, end_pc: u64, ops: &[DecodedOp]) -> Vec<u32> {
        let plan = analyze_block(start_pc, ops);
        let block_len = ops.len() as u32;
        let mut e = Emitter::new();

        // 1. Prologue: save callee-saved GPRs x19..=x30 (96-byte 16-byte-aligned frame)
        e.emit_stp_x_pre(29, 30, 31, -96);
        e.emit_stp_x_off(19, 20, 31, 16);
        e.emit_stp_x_off(21, 22, 31, 32);
        e.emit_stp_x_off(23, 24, 31, 48);
        e.emit_stp_x_off(25, 26, 31, 64);
        e.emit_stp_x_off(27, 28, 31, 80);

        e.emit_mov_x(HOST_STATE, 0);
        e.emit_mov_x(HOST_TLB, 1);
        if plan.is_self_loop {
            e.emit_mov_x(HOST_BUDGET, 2);
            e.emit(0xd280_0000 | HOST_RETIRED); // MOVZ X22, #0
        }

        // Preload every cached guest GPR in read_regs | write_regs
        for &(g, h) in &plan.preload_regs {
            e.emit_ldr_x_uimm(h, HOST_STATE, guest_reg_offset(g));
        }
        if plan.uses_nzcv {
            e.emit_ldr_w_uimm(HOST_NZCV, HOST_STATE, OFF_NZCV);
        }

        let loop_header = e.pos();
        let mut epilogue_jumps: Vec<usize> = Vec::new();
        let mut emitted_terminal = false;

        for (idx, op) in ops.iter().enumerate() {
            let idx_u32 = idx as u32;
            match op.kind {
                OpKind::Nop => {}

                OpKind::Adr { rd, target } => {
                    if let Some(h) = plan.reg_map[rd as usize] {
                        e.emit_mov_imm64(h, target);
                    } else {
                        e.emit_mov_imm64(SCRATCH0, target);
                        e.emit_str_x_uimm(SCRATCH0, HOST_STATE, guest_reg_offset(rd));
                    }
                }

                OpKind::MrsTpidr { rd, is_ro } => {
                    let off = if is_ro { OFF_TPIDRRO } else { OFF_TPIDR };
                    if let Some(h) = plan.reg_map[rd as usize] {
                        e.emit_ldr_x_uimm(h, HOST_STATE, off);
                    } else {
                        e.emit_ldr_x_uimm(SCRATCH0, HOST_STATE, off);
                        e.emit_str_x_uimm(SCRATCH0, HOST_STATE, guest_reg_offset(rd));
                    }
                }

                OpKind::Alu {
                    word,
                    rd,
                    rn,
                    rm,
                    ra,
                    rd_also_read,
                    reads_nzcv,
                    writes_nzcv,
                } => {
                    if reads_nzcv {
                        e.ensure_nzcv_in_flags();
                    }

                    let mut patched = word;
                    let mut rn_loaded: Option<(u8, u32)> = None;
                    let mut rm_loaded: Option<(u8, u32)> = None;

                    if let Some((r, sp)) = rn {
                        let hr = e.load_guest_reg(&plan, r, sp, SCRATCH0);
                        patched = (patched & !(0x1f << 5)) | (hr << 5);
                        if hr == SCRATCH0 {
                            rn_loaded = Some((r, hr));
                        }
                    }
                    if let Some(r) = rm {
                        let hr = if r == 31 {
                            31
                        } else if let Some(h) = plan.reg_map[r as usize] {
                            h
                        } else if let Some((lr, lh)) = rn_loaded {
                            if lr == r {
                                lh
                            } else {
                                e.emit_ldr_x_uimm(SCRATCH1, HOST_STATE, guest_reg_offset(r));
                                SCRATCH1
                            }
                        } else {
                            e.emit_ldr_x_uimm(SCRATCH1, HOST_STATE, guest_reg_offset(r));
                            SCRATCH1
                        };
                        patched = (patched & !(0x1f << 16)) | (hr << 16);
                        if hr == SCRATCH1 {
                            rm_loaded = Some((r, hr));
                        }
                    }
                    if let Some(r) = ra {
                        let hr = if r == 31 {
                            31
                        } else if let Some(h) = plan.reg_map[r as usize] {
                            h
                        } else if rn_loaded.is_some_and(|(lr, _)| lr == r) {
                            SCRATCH0
                        } else if rm_loaded.is_some_and(|(lr, _)| lr == r) {
                            SCRATCH1
                        } else {
                            e.emit_ldr_x_uimm(SCRATCH2, HOST_STATE, guest_reg_offset(r));
                            SCRATCH2
                        };
                        patched = (patched & !(0x1f << 10)) | (hr << 10);
                    }

                    let mut store_dest: Option<(u8, bool)> = None;
                    if let Some((r, sp)) = rd {
                        let hr = if r == 31 && !sp {
                            31
                        } else if let Some(h) = plan.reg_map[r as usize] {
                            h
                        } else {
                            if rd_also_read {
                                e.emit_ldr_x_uimm(SCRATCH3, HOST_STATE, guest_reg_offset(r));
                            }
                            store_dest = Some((r, sp));
                            SCRATCH3
                        };
                        patched = (patched & !0x1f) | hr;
                    }

                    e.emit(patched);

                    if writes_nzcv {
                        e.nzcv_in_flags = true;
                        e.nzcv_dirty = true;
                    }
                    if let Some((r, sp)) = store_dest {
                        e.store_guest_reg_if_uncached(&plan, r, sp, SCRATCH3);
                    }
                }

                OpKind::LdrLiteral { rt, v, opc, addr } => {
                    let access_size = if !v {
                        if opc == 0b01 { 8 } else { 4 }
                    } else {
                        1u32 << (opc + 2)
                    };
                    e.emit_mov_imm64(SCRATCH0, addr);
                    e.emit_tlb_lookup(access_size, false, idx_u32, op.pc);

                    if !v {
                        let (size, ldst_opc) = match opc {
                            0b00 => (0b10u32, 0b01u32), // LDR Wt
                            0b01 => (0b11u32, 0b01u32), // LDR Xt
                            0b10 => (0b10u32, 0b10u32), // LDRSW Xt
                            _ => unreachable!(),
                        };
                        let hd = if rt == 31 {
                            31
                        } else {
                            plan.reg_map[rt as usize].unwrap_or(SCRATCH2)
                        };
                        // Register-offset load [x14, x15]
                        e.emit(
                            (size << 30)
                                | (ldst_opc << 22)
                                | 0x3820_6800
                                | (SCRATCH1 << 16)
                                | (SCRATCH0 << 5)
                                | hd,
                        );
                        if rt != 31 && plan.reg_map[rt as usize].is_none() {
                            e.emit_str_x_uimm(SCRATCH2, HOST_STATE, guest_reg_offset(rt));
                        }
                    } else {
                        let (size, ldst_opc) = match opc {
                            0b00 => (0b10u32, 0b01u32), // LDR S0
                            0b01 => (0b11u32, 0b01u32), // LDR D0
                            0b10 => (0b00u32, 0b11u32), // LDR Q0
                            _ => unreachable!(),
                        };
                        e.emit(
                            (size << 30)
                                | (1 << 26)
                                | (ldst_opc << 22)
                                | 0x3820_6800
                                | (SCRATCH1 << 16)
                                | (SCRATCH0 << 5),
                        );
                        e.emit_str_q_uimm(0, HOST_STATE, OFF_V + (rt as usize) * 16);
                    }
                }

                OpKind::LdStSingle {
                    rt,
                    rn,
                    rm,
                    imm,
                    wback,
                    size,
                    v,
                    opc,
                    scale,
                } => {
                    let is_write = (!v && opc == 0b00) || (v && (opc & 1) == 0);
                    let access_size = 1u32 << scale;

                    // Compute guest address into SCRATCH0 (x14)
                    let hrn = e.load_guest_reg(&plan, rn, true, SCRATCH0);
                    if let Some((rm_reg, option, shift)) = rm {
                        let hrm = e.load_guest_reg(&plan, rm_reg, false, SCRATCH1);
                        // ADD X14, Xrn, Rm, <option> #<shift>
                        e.emit(
                            0x8b20_0000
                                | (hrm << 16)
                                | ((option as u32) << 13)
                                | ((shift as u32) << 10)
                                | (hrn << 5)
                                | SCRATCH0,
                        );
                    } else {
                        let addr_off = if wback == Some(false) { 0 } else { imm };
                        e.emit_add_signed_off(SCRATCH0, hrn, addr_off);
                    }

                    e.emit_tlb_lookup(access_size, is_write, idx_u32, op.pc);

                    if !v {
                        if is_write {
                            let hrt = e.load_guest_reg(&plan, rt, false, SCRATCH2);
                            e.emit(
                                ((size as u32) << 30)
                                    | ((opc as u32) << 22)
                                    | 0x3820_6800
                                    | (SCRATCH1 << 16)
                                    | (SCRATCH0 << 5)
                                    | hrt,
                            );
                        } else {
                            // If writeback aliases rt == rn (unpredictable in ARMv8, interpreter
                            // overwrites rt with wb), load into SCRATCH2 so rn stays intact for wb.
                            let alias_wb = wback.is_some() && rt == rn && rn != 31;
                            let hd = if rt == 31 {
                                31
                            } else if alias_wb {
                                SCRATCH2
                            } else {
                                plan.reg_map[rt as usize].unwrap_or(SCRATCH2)
                            };
                            e.emit(
                                ((size as u32) << 30)
                                    | ((opc as u32) << 22)
                                    | 0x3820_6800
                                    | (SCRATCH1 << 16)
                                    | (SCRATCH0 << 5)
                                    | hd,
                            );
                            if !alias_wb && rt != 31 && plan.reg_map[rt as usize].is_none() {
                                e.emit_str_x_uimm(SCRATCH2, HOST_STATE, guest_reg_offset(rt));
                            }
                        }
                    } else {
                        let v_off = OFF_V + (rt as usize) * 16;
                        if is_write {
                            e.emit_ldr_q_uimm(0, HOST_STATE, v_off);
                            e.emit(
                                ((size as u32) << 30)
                                    | (1 << 26)
                                    | ((opc as u32) << 22)
                                    | 0x3820_6800
                                    | (SCRATCH1 << 16)
                                    | (SCRATCH0 << 5),
                            );
                        } else {
                            e.emit(
                                ((size as u32) << 30)
                                    | (1 << 26)
                                    | ((opc as u32) << 22)
                                    | 0x3820_6800
                                    | (SCRATCH1 << 16)
                                    | (SCRATCH0 << 5),
                            );
                            e.emit_str_q_uimm(0, HOST_STATE, v_off);
                        }
                    }

                    // Commit writeback ONLY after memory access succeeded.
                    if wback.is_some() && imm != 0 {
                        let hrn = e.load_guest_reg(&plan, rn, true, SCRATCH2);
                        e.emit_add_signed_off(hrn, hrn, imm);
                        e.store_guest_reg_if_uncached(&plan, rn, true, hrn);
                    }
                }

                OpKind::LdStPair {
                    rt,
                    rt2,
                    rn,
                    imm,
                    mode,
                    is_load,
                    v,
                    scale,
                    is_ldpsw,
                } => {
                    let wback = mode == 0b01 || mode == 0b11;
                    let access_size = 2u32 << scale;
                    let hrn = e.load_guest_reg(&plan, rn, true, SCRATCH0);
                    let addr_off = if mode == 0b01 { 0 } else { imm };
                    e.emit_add_signed_off(SCRATCH0, hrn, addr_off);

                    e.emit_tlb_lookup(access_size, !is_load, idx_u32, op.pc);
                    // x14 = host_ptr + page_off (ADD X14, X14, X15)
                    e.emit(0x8b00_0000 | (SCRATCH1 << 16) | (SCRATCH0 << 5) | SCRATCH0);

                    if !v {
                        if is_load {
                            let opc = if is_ldpsw {
                                0b01u32
                            } else if scale == 3 {
                                0b10u32
                            } else {
                                0b00u32
                            };
                            // LDP X16/W16, X17/W17, [X14]
                            e.emit(
                                (opc << 30)
                                    | (0b101 << 27)
                                    | (0b10 << 23)
                                    | (1 << 22)
                                    | (SCRATCH3 << 10)
                                    | (SCRATCH0 << 5)
                                    | SCRATCH2,
                            );
                            // Match exec_ldst_pair order: writeback rn first, then rt, then rt2.
                            if wback && imm != 0 {
                                let hrn = e.load_guest_reg(&plan, rn, true, SCRATCH0);
                                e.emit_add_signed_off(hrn, hrn, imm);
                                e.store_guest_reg_if_uncached(&plan, rn, true, hrn);
                            }
                            if rt != 31 {
                                if let Some(h) = plan.reg_map[rt as usize] {
                                    e.emit_mov_x(h, SCRATCH2);
                                } else {
                                    e.emit_str_x_uimm(SCRATCH2, HOST_STATE, guest_reg_offset(rt));
                                }
                            }
                            if rt2 != 31 {
                                if let Some(h) = plan.reg_map[rt2 as usize] {
                                    e.emit_mov_x(h, SCRATCH3);
                                } else {
                                    e.emit_str_x_uimm(SCRATCH3, HOST_STATE, guest_reg_offset(rt2));
                                }
                            }
                        } else {
                            let opc = if scale == 3 { 0b10u32 } else { 0b00u32 };
                            let hrt = e.load_guest_reg(&plan, rt, false, SCRATCH2);
                            let hrt2 = if rt2 == rt && hrt == SCRATCH2 {
                                SCRATCH2
                            } else {
                                e.load_guest_reg(&plan, rt2, false, SCRATCH3)
                            };
                            // STP Xrt/Wrt, Xrt2/Wrt2, [X14]
                            e.emit(
                                (opc << 30)
                                    | (0b101 << 27)
                                    | (0b10 << 23)
                                    | (hrt2 << 10)
                                    | (SCRATCH0 << 5)
                                    | hrt,
                            );
                            if wback && imm != 0 {
                                let hrn = e.load_guest_reg(&plan, rn, true, SCRATCH0);
                                e.emit_add_signed_off(hrn, hrn, imm);
                                e.store_guest_reg_if_uncached(&plan, rn, true, hrn);
                            }
                        }
                    } else {
                        let opc = (scale - 2) as u32;
                        let off1 = OFF_V + (rt as usize) * 16;
                        let off2 = OFF_V + (rt2 as usize) * 16;
                        if is_load {
                            // LDP S0/D0/Q0, S1/D1/Q1, [X14]
                            e.emit(
                                (opc << 30)
                                    | (0b101 << 27)
                                    | (1 << 26)
                                    | (0b10 << 23)
                                    | (1 << 22)
                                    | (1 << 10)
                                    | (SCRATCH0 << 5),
                            );
                            if wback && imm != 0 {
                                let hrn = e.load_guest_reg(&plan, rn, true, SCRATCH0);
                                e.emit_add_signed_off(hrn, hrn, imm);
                                e.store_guest_reg_if_uncached(&plan, rn, true, hrn);
                            }
                            e.emit_str_q_uimm(0, HOST_STATE, off1);
                            e.emit_str_q_uimm(1, HOST_STATE, off2);
                        } else {
                            e.emit_ldr_q_uimm(0, HOST_STATE, off1);
                            e.emit_ldr_q_uimm(1, HOST_STATE, off2);
                            // STP S0/D0/Q0, S1/D1/Q1, [X14]
                            e.emit(
                                (opc << 30)
                                    | (0b101 << 27)
                                    | (1 << 26)
                                    | (0b10 << 23)
                                    | (1 << 10)
                                    | (SCRATCH0 << 5),
                            );
                            if wback && imm != 0 {
                                let hrn = e.load_guest_reg(&plan, rn, true, SCRATCH0);
                                e.emit_add_signed_off(hrn, hrn, imm);
                                e.store_guest_reg_if_uncached(&plan, rn, true, hrn);
                            }
                        }
                    }
                }

                OpKind::Branch(branch) => {
                    emitted_terminal = true;
                    // Flush dirty NZCV into HOST_NZCV BEFORE any branch or budget SUBS.
                    // Note MRS does not alter host PSTATE.NZCV.
                    e.flush_nzcv_to_shadow();

                    if plan.is_self_loop {
                        emit_self_loop_branch(
                            &mut e,
                            &plan,
                            branch,
                            start_pc,
                            end_pc,
                            block_len,
                            loop_header,
                            &mut epilogue_jumps,
                        );
                    } else {
                        emit_normal_branch(&mut e, &plan, branch, block_len);
                    }
                }
            }
        }

        if !emitted_terminal {
            e.flush_nzcv_to_shadow();
            e.emit_mov_imm64(SCRATCH0, end_pc);
            e.emit(0xd280_0000 | (block_len << 5) | SCRATCH1); // MOVZ X15, #block_len
        }

        // Common epilogue: SCRATCH0 (x14) = next_pc, SCRATCH1 (x15) = retired count
        let common_epilogue = e.pos();
        for jmp in epilogue_jumps {
            e.patch_b(jmp, common_epilogue);
        }

        e.emit_str_x_uimm(SCRATCH0, HOST_STATE, OFF_PC);
        if plan.writes_nzcv {
            e.emit_str_w_uimm(HOST_NZCV, HOST_STATE, OFF_NZCV);
        }
        for &(g, h) in &plan.flush_regs {
            e.emit_str_x_uimm(h, HOST_STATE, guest_reg_offset(g));
        }

        // Return retired count in x0 AFTER flushing cached guest x0!
        e.emit_mov_x(0, SCRATCH1);

        // Restore callee-saved GPRs and return
        e.emit_ldp_x_off(27, 28, 31, 80);
        e.emit_ldp_x_off(25, 26, 31, 64);
        e.emit_ldp_x_off(23, 24, 31, 48);
        e.emit_ldp_x_off(21, 22, 31, 32);
        e.emit_ldp_x_off(19, 20, 31, 16);
        e.emit_ldp_x_post(29, 30, 31, 96);
        e.emit(0xd65f_03c0); // RET

        // Bail stubs (coalesced per insn_idx)
        let mut bail_targets: HashMap<u32, usize> = HashMap::new();
        let bails = std::mem::take(&mut e.bails);
        for bp in bails {
            let stub_pos = if let Some(&existing) = bail_targets.get(&bp.insn_idx) {
                existing
            } else {
                let pos = e.pos();
                e.emit_mov_imm64(SCRATCH0, bp.insn_pc);
                if plan.is_self_loop {
                    if bp.insn_idx == 0 {
                        e.emit_mov_x(SCRATCH1, HOST_RETIRED);
                    } else {
                        e.emit_add_imm(SCRATCH1, HOST_RETIRED, bp.insn_idx);
                    }
                } else {
                    e.emit(0xd280_0000 | (bp.insn_idx << 5) | SCRATCH1); // MOVZ X15, #insn_idx
                }
                let jmp = e.emit_b_placeholder();
                e.patch_b(jmp, common_epilogue);
                bail_targets.insert(bp.insn_idx, pos);
                pos
            };
            e.patch_bcond(bp.branch_pos, stub_pos);
        }

        e.code
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_self_loop_branch(
        e: &mut Emitter,
        plan: &BlockPlan,
        branch: BranchKind,
        start_pc: u64,
        end_pc: u64,
        block_len: u32,
        loop_header: usize,
        epilogue_jumps: &mut Vec<usize>,
    ) {
        enum CondJump {
            Always,
            BCond(usize),
            Cbz(usize),
            Tbz(usize),
        }

        let fallthrough_patch = match branch {
            BranchKind::B { .. } => CondJump::Always,
            BranchKind::BCond { cond, .. } => {
                if cond >= 0xe {
                    CondJump::Always
                } else {
                    e.ensure_nzcv_in_flags();
                    CondJump::BCond(e.emit_bcond_placeholder((cond ^ 1) as u32))
                }
            }
            BranchKind::Cbz { is64, nz, rt, .. } => {
                if rt == 31 {
                    // nz == false is always taken (already excluded rt==31 && nz from self_loop)
                    CondJump::Always
                } else {
                    let hrt = e.load_guest_reg(plan, rt, false, SCRATCH0);
                    CondJump::Cbz(e.emit_cbz_placeholder(is64, !nz, hrt))
                }
            }
            BranchKind::Tbz {
                bit_pos, nz, rt, ..
            } => {
                if rt == 31 {
                    CondJump::Always
                } else {
                    let hrt = e.load_guest_reg(plan, rt, false, SCRATCH0);
                    CondJump::Tbz(e.emit_tbz_placeholder(bit_pos, !nz, hrt))
                }
            }
            _ => unreachable!("non-looping branch marked as self-loop"),
        };

        // Taken path: increment retired_accum, decrement remaining budget, loop if budget >= block_len
        e.emit_add_imm(HOST_RETIRED, HOST_RETIRED, block_len);
        e.emit_sub_imm(HOST_BUDGET, HOST_BUDGET, block_len);
        // CMP X21, #block_len (SUBS XZR, X21, #block_len)
        e.emit(0xf100_001f | (block_len << 10) | (HOST_BUDGET << 5));
        // B.HS loop_header
        let loop_br = e.emit_bcond_placeholder(0x2);
        e.patch_bcond(loop_br, loop_header);

        // Budget exhausted for another full iteration: exit at start_pc with retired = HOST_RETIRED
        e.emit_mov_imm64(SCRATCH0, start_pc);
        e.emit_mov_x(SCRATCH1, HOST_RETIRED);

        if !matches!(fallthrough_patch, CondJump::Always) {
            epilogue_jumps.push(e.emit_b_placeholder());
            let ft_pos = e.pos();
            match fallthrough_patch {
                CondJump::BCond(p) => e.patch_bcond(p, ft_pos),
                CondJump::Cbz(p) => e.patch_cbz(p, ft_pos),
                CondJump::Tbz(p) => e.patch_tbz(p, ft_pos),
                CondJump::Always => unreachable!(),
            }
            e.emit_mov_imm64(SCRATCH0, end_pc);
            e.emit_add_imm(SCRATCH1, HOST_RETIRED, block_len);
        }
    }

    fn emit_normal_branch(e: &mut Emitter, plan: &BlockPlan, branch: BranchKind, block_len: u32) {
        match branch {
            BranchKind::B { target } => {
                e.emit_mov_imm64(SCRATCH0, target);
            }
            BranchKind::Bl { target, link_pc } => {
                if let Some(h30) = plan.reg_map[30] {
                    e.emit_mov_imm64(h30, link_pc);
                } else {
                    e.emit_mov_imm64(SCRATCH1, link_pc);
                    e.emit_str_x_uimm(SCRATCH1, HOST_STATE, guest_reg_offset(30));
                }
                e.emit_mov_imm64(SCRATCH0, target);
            }
            BranchKind::BCond {
                cond,
                target,
                fallthrough,
            } => {
                if cond >= 0xe {
                    e.emit_mov_imm64(SCRATCH0, target);
                } else {
                    e.ensure_nzcv_in_flags();
                    let p_ft = e.emit_bcond_placeholder((cond ^ 1) as u32);
                    e.emit_mov_imm64(SCRATCH0, target);
                    let p_done = e.emit_b_placeholder();
                    let ft_pos = e.pos();
                    e.patch_bcond(p_ft, ft_pos);
                    e.emit_mov_imm64(SCRATCH0, fallthrough);
                    let done_pos = e.pos();
                    e.patch_b(p_done, done_pos);
                }
            }
            BranchKind::Cbz {
                is64,
                nz,
                rt,
                target,
                fallthrough,
            } => {
                if rt == 31 {
                    let next = if nz { fallthrough } else { target };
                    e.emit_mov_imm64(SCRATCH0, next);
                } else {
                    let hrt = e.load_guest_reg(plan, rt, false, SCRATCH2);
                    let p_ft = e.emit_cbz_placeholder(is64, !nz, hrt);
                    e.emit_mov_imm64(SCRATCH0, target);
                    let p_done = e.emit_b_placeholder();
                    let ft_pos = e.pos();
                    e.patch_cbz(p_ft, ft_pos);
                    e.emit_mov_imm64(SCRATCH0, fallthrough);
                    let done_pos = e.pos();
                    e.patch_b(p_done, done_pos);
                }
            }
            BranchKind::Tbz {
                bit_pos,
                nz,
                rt,
                target,
                fallthrough,
            } => {
                if rt == 31 {
                    let next = if nz { fallthrough } else { target };
                    e.emit_mov_imm64(SCRATCH0, next);
                } else {
                    let hrt = e.load_guest_reg(plan, rt, false, SCRATCH2);
                    let p_ft = e.emit_tbz_placeholder(bit_pos, !nz, hrt);
                    e.emit_mov_imm64(SCRATCH0, target);
                    let p_done = e.emit_b_placeholder();
                    let ft_pos = e.pos();
                    e.patch_tbz(p_ft, ft_pos);
                    e.emit_mov_imm64(SCRATCH0, fallthrough);
                    let done_pos = e.pos();
                    e.patch_b(p_done, done_pos);
                }
            }
            BranchKind::Br { rn } => {
                if rn == 31 {
                    e.emit_mov_imm64(SCRATCH0, 0);
                } else {
                    let hrn = e.load_guest_reg(plan, rn, false, SCRATCH0);
                    e.emit_mov_x(SCRATCH0, hrn);
                }
            }
            BranchKind::Blr { rn, link_pc } => {
                // Read target BEFORE updating X30 in case rn == 30!
                if rn == 31 {
                    e.emit_mov_imm64(SCRATCH0, 0);
                } else {
                    let hrn = e.load_guest_reg(plan, rn, false, SCRATCH0);
                    e.emit_mov_x(SCRATCH0, hrn);
                }
                if let Some(h30) = plan.reg_map[30] {
                    e.emit_mov_imm64(h30, link_pc);
                } else {
                    e.emit_mov_imm64(SCRATCH1, link_pc);
                    e.emit_str_x_uimm(SCRATCH1, HOST_STATE, guest_reg_offset(30));
                }
            }
        }
        e.emit(0xd280_0000 | (block_len << 5) | SCRATCH1); // MOVZ X15, #block_len
    }
}
