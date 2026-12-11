use std::collections::HashSet;

use crate::exec_branch;
use crate::exec_dp;
use crate::exec_fp;
use crate::exec_ldst;
use crate::exec_simd;
use crate::jit::Jit;
use crate::mem::{Fault, Memory};

#[repr(C)]
#[derive(Debug, Clone)]
pub struct State {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub v: [u128; 32],
    pub nzcv: u32,
    pub fpcr: u32,
    pub fpsr: u32,
    pub tpidrro_el0: u64,
    pub tpidr_el0: u64,
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    pub fn new() -> Self {
        Self {
            x: [0u64; 31],
            sp: 0,
            pc: 0,
            v: [0u128; 32],
            nzcv: 0,
            fpcr: 0,
            fpsr: 0,
            tpidrro_el0: 0,
            tpidr_el0: 0,
        }
    }

    #[inline(always)]
    pub fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.nzcv = ((n as u32) << 31)
            | ((z as u32) << 30)
            | ((c as u32) << 29)
            | ((v as u32) << 28);
    }

    #[inline(always)]
    pub fn flag_n(&self) -> bool {
        (self.nzcv >> 31) & 1 != 0
    }

    #[inline(always)]
    pub fn flag_z(&self) -> bool {
        (self.nzcv >> 30) & 1 != 0
    }

    #[inline(always)]
    pub fn flag_c(&self) -> bool {
        (self.nzcv >> 29) & 1 != 0
    }

    #[inline(always)]
    pub fn flag_v(&self) -> bool {
        (self.nzcv >> 28) & 1 != 0
    }

    #[inline(always)]
    pub fn set_carry(&mut self, c: bool) {
        if c {
            self.nzcv |= 1 << 29;
        } else {
            self.nzcv &= !(1 << 29);
        }
    }

    #[inline(always)]
    pub fn read_x(&self, reg: usize) -> u64 {
        if reg >= 31 {
            0
        } else {
            self.x[reg]
        }
    }

    #[inline(always)]
    pub fn read_x_sp(&self, reg: usize) -> u64 {
        if reg >= 31 {
            self.sp
        } else {
            self.x[reg]
        }
    }

    #[inline(always)]
    pub fn write_x(&mut self, reg: usize, val: u64) {
        if reg < 31 {
            self.x[reg] = val;
        }
    }

    #[inline(always)]
    pub fn write_x_sp(&mut self, reg: usize, val: u64) {
        if reg >= 31 {
            self.sp = val;
        } else {
            self.x[reg] = val;
        }
    }

    #[inline(always)]
    pub fn read_w(&self, reg: usize) -> u32 {
        self.read_x(reg) as u32
    }

    #[inline(always)]
    pub fn write_w(&mut self, reg: usize, val: u32) {
        if reg < 31 {
            self.x[reg] = val as u64;
        }
    }

    #[inline(always)]
    pub fn read_w_sp(&self, reg: usize) -> u32 {
        self.read_x_sp(reg) as u32
    }

    #[inline(always)]
    pub fn write_w_sp(&mut self, reg: usize, val: u32) {
        if reg >= 31 {
            self.sp = val as u64;
        } else {
            self.x[reg] = val as u64;
        }
    }

    #[inline(always)]
    pub fn read_reg(&self, reg: usize, is64: bool) -> u64 {
        if is64 {
            self.read_x(reg)
        } else {
            self.read_w(reg) as u64
        }
    }

    #[inline(always)]
    pub fn write_reg(&mut self, reg: usize, val: u64, is64: bool) {
        if is64 {
            self.write_x(reg, val);
        } else {
            self.write_w(reg, val as u32);
        }
    }

    #[inline(always)]
    pub fn read_reg_sp(&self, reg: usize, is64: bool) -> u64 {
        if is64 {
            self.read_x_sp(reg)
        } else {
            self.read_w_sp(reg) as u64
        }
    }

    #[inline(always)]
    pub fn write_reg_sp(&mut self, reg: usize, val: u64, is64: bool) {
        if is64 {
            self.write_x_sp(reg, val);
        } else {
            self.write_w_sp(reg, val as u32);
        }
    }

    #[inline(always)]
    pub fn read_s(&self, reg: usize) -> f32 {
        f32::from_bits(self.v[reg & 31] as u32)
    }

    #[inline(always)]
    pub fn write_s(&mut self, reg: usize, val: f32) {
        self.v[reg & 31] = val.to_bits() as u128;
    }

    #[inline(always)]
    pub fn read_d(&self, reg: usize) -> f64 {
        f64::from_bits(self.v[reg & 31] as u64)
    }

    #[inline(always)]
    pub fn write_d(&mut self, reg: usize, val: f64) {
        self.v[reg & 31] = val.to_bits() as u128;
    }

    #[inline(always)]
    pub fn cond_holds(&self, cond: u32) -> bool {
        let c4 = cond & 0xf;
        let base = match c4 >> 1 {
            0 => self.flag_z(),                        // EQ / NE
            1 => self.flag_c(),                        // CS / CC
            2 => self.flag_n(),                        // MI / PL
            3 => self.flag_v(),                        // VS / VC
            4 => self.flag_c() && !self.flag_z(),      // HI / LS
            5 => self.flag_n() == self.flag_v(),       // GE / LT
            6 => !self.flag_z() && (self.flag_n() == self.flag_v()), // GT / LE
            7 => true,                                 // AL / NV
            _ => unreachable!(),
        };
        if (c4 & 1) == 1 && c4 != 0xf {
            !base
        } else {
            base
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Budget,
    Until,
    Svc(u16),
    Brk(u16),
    Break(u64),
    Fault(Fault),
    Undefined { pc: u64, word: u32 },
}

pub(crate) enum ExecOutcome {
    Next,
    Jump(u64),
    Svc(u16),
    Brk(u16),
    Fault(Fault),
    Undefined,
}

pub struct Cpu {
    pub st: State,
    pub mem: Memory,
    pub executed: u64,
    pub breaks: HashSet<u64>,
    pub(crate) excl_granule: Option<u64>,
    pub(crate) wall_clock_origin: Option<std::time::Instant>,
    jit: Jit,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Self {
        Self {
            st: State::new(),
            mem: Memory::new(),
            executed: 0,
            breaks: HashSet::new(),
            excl_granule: None,
            wall_clock_origin: None,
            jit: Jit::new(),
        }
    }

    /// Switches `CNTPCT_EL0`/`CNTVCT_EL0` to a real monotonic nanosecond wall-clock counter
    /// matching `mach_timebase_info = {1, 1}`, so sleeping threads see time advance properly.
    pub fn enable_wall_clock_counter(&mut self) {
        if self.wall_clock_origin.is_none() {
            self.wall_clock_origin = Some(std::time::Instant::now());
        }
    }

    #[inline]
    pub fn counter_ticks(&self) -> u64 {
        match self.wall_clock_origin {
            Some(origin) => 1_000_000_000u64.wrapping_add(origin.elapsed().as_nanos() as u64),
            None => self.executed,
        }
    }

    pub fn set_jit_enabled(&mut self, enabled: bool) {
        self.jit.set_enabled(enabled);
    }

    pub fn set_jit_hot_threshold(&mut self, threshold: u32) {
        self.jit.set_hot_threshold(threshold);
    }

    pub fn jit_enabled(&self) -> bool {
        self.jit.is_enabled()
    }

    pub fn jit_compiled_blocks(&self) -> usize {
        self.jit.compiled_blocks()
    }

    pub fn jit_retired_instructions(&self) -> u64 {
        self.jit.retired_instructions()
    }

    #[inline]
    fn exec_one(&mut self) -> Option<Stop> {
        let pc = self.st.pc;
        let word = match self.mem.fetch32(pc) {
            Ok(w) => w,
            Err(f) => return Some(Stop::Fault(f)),
        };

        let outcome = self.dispatch(word);
        match outcome {
            ExecOutcome::Next => {
                self.st.pc = pc.wrapping_add(4);
                self.executed += 1;
                None
            }
            ExecOutcome::Jump(target) => {
                self.st.pc = target;
                self.executed += 1;
                None
            }
            ExecOutcome::Svc(imm) => {
                self.excl_granule = None;
                self.st.pc = pc.wrapping_add(4);
                self.executed += 1;
                Some(Stop::Svc(imm))
            }
            ExecOutcome::Brk(imm) => {
                self.executed += 1;
                Some(Stop::Brk(imm))
            }
            ExecOutcome::Fault(f) => Some(Stop::Fault(f)),
            ExecOutcome::Undefined => Some(Stop::Undefined { pc, word }),
        }
    }

    #[inline(always)]
    fn dispatch(&mut self, word: u32) -> ExecOutcome {
        let op0 = (word >> 25) & 0xf;
        match op0 {
            0b1000 | 0b1001 => exec_dp::exec_dp_imm(self, word),
            0b1010 | 0b1011 => exec_branch::exec_branch_sys(self, word),
            0b0100 | 0b0110 | 0b1100 | 0b1110 => exec_ldst::exec_ldst(self, word),
            0b0101 | 0b1101 => exec_dp::exec_dp_reg(self, word),
            0b0111 | 0b1111 => {
                // ARMv8 C4.1.6: bit 28 = 1 and bit 30 = 0 is Scalar FP (including 3-source FMADD where bit 24 = 1).
                // bit 28 = 0 is Advanced SIMD vector; bit 28 = 1 and bit 30 = 1 is Advanced SIMD scalar / crypto.
                let b28 = (word >> 28) & 1;
                let b30 = (word >> 30) & 1;
                if b28 == 1 && b30 == 0 {
                    exec_fp::exec_scalar_fp(self, word)
                } else {
                    exec_simd::exec_simd(self, word)
                }
            }
            _ => ExecOutcome::Undefined,
        }
    }

    pub fn step(&mut self) -> Result<Option<Stop>, ()> {
        if !self.breaks.is_empty() && self.breaks.contains(&self.st.pc) {
            return Ok(Some(Stop::Break(self.st.pc)));
        }
        Ok(self.exec_one())
    }

    pub fn run(&mut self, budget: u64, until: u64) -> Stop {
        let mut ran = 0u64;
        while ran < budget {
            let pc = self.st.pc;
            if until != 0 && pc == until {
                return Stop::Until;
            }
            if !self.breaks.is_empty() && self.breaks.contains(&pc) {
                return Stop::Break(pc);
            }
            if self.jit.is_enabled() {
                let remaining = budget - ran;
                let retired = self.jit.try_run(
                    &mut self.st,
                    &mut self.mem,
                    &self.breaks,
                    until,
                    remaining,
                );
                if retired > 0 {
                    self.executed += retired;
                    ran += retired;
                    continue;
                }
            }
            if let Some(stop) = self.exec_one() {
                return stop;
            }
            ran += 1;
        }
        if until != 0 && self.st.pc == until {
            return Stop::Until;
        }
        Stop::Budget
    }
}
