//! Cooperative 64-bit Darwin thread scheduler (`pthread`, `libdispatch` workqueue, `ulock`, `psynch`, `kevent`).

use a64cpu::cpu::State;
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

pub const THREAD_QUANTUM: u64 = 250_000;

#[derive(Debug, Clone)]
pub enum ThreadWait {
    Runnable,
    MachReceive {
        port_or_set: u32,
        msg_addr: u64,
        rcv_size: usize,
        option: u32,
        deadline: Option<Instant>,
    },
    Ulock {
        addr: u64,
        expected: u32,
        deadline: Option<Instant>,
    },
    PsynchMutex {
        addr: u64,
    },
    PsynchCv {
        cond_addr: u64,
        mutex_addr: u64,
        deadline: Option<Instant>,
    },
    Semaphore {
        port: u32,
        deadline: Option<Instant>,
        bsd_errno: bool,
    },
    Kevent {
        kq_fd: u64,
        out_addr: u64,
        max_events: usize,
        mode: KeventMode,
        deadline: Option<Instant>,
    },
    SleepUntil(Instant),
    WorkqIdle,
    Terminated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeventMode {
    Standard,
    Kevent64,
    KeventQos,
}

#[derive(Debug, Clone)]
pub struct Thread64 {
    pub tid: u64,
    pub mach_port: u32,
    pub state: State,
    pub wait: ThreadWait,
    pub stack_base: u64,
    pub stack_size: u64,
    pub owned_alloc: Option<(u64, u64)>,
    pub is_workq: bool,
    pub workloop_kq: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct BsdThreadConfig {
    pub threadstart: u64,
    pub wqthread: u64,
    pub pthsize: u64,
    pub targetconc_ptr: u64,
    pub dispatchqueue_offset: u64,
    pub registered: bool,
}

#[derive(Debug, Clone)]
pub struct KeventEntry {
    pub ident: u64,
    pub filter: i16,
    pub flags: u16,
    pub qos: i32,
    pub fflags: u32,
    pub xflags: u32,
    pub data: i64,
    pub udata: u64,
    pub ext: [u64; 4],
    pub triggered: bool,
    pub timer_deadline: Option<Instant>,
}

#[derive(Debug, Default)]
pub struct KqueueState {
    pub events: Vec<KeventEntry>,
}

pub struct Scheduler64 {
    pub threads: Vec<Thread64>,
    pub current: usize,
    pub next_tid: u64,
    pub bsdthread: BsdThreadConfig,
    pub kqueues: HashMap<u64, KqueueState>,
    pub next_kq_fd: i32,
    pub semaphores: HashMap<u32, i32>,
    pub mutex_owners: HashMap<u64, u64>,
    pub workq_pending: VecDeque<u32>,
    pub workloop_msg_bufs: HashMap<u64, (u64, usize)>,
}

impl Scheduler64 {
    pub fn new(main_state: State, main_port: u32) -> Self {
        let main = Thread64 {
            tid: 1001,
            mach_port: main_port,
            state: main_state,
            wait: ThreadWait::Runnable,
            stack_base: 0x0000_0001_6fa0_0000,
            stack_size: 4 * 1024 * 1024,
            owned_alloc: None,
            is_workq: false,
            workloop_kq: None,
        };
        Self {
            threads: vec![main],
            current: 0,
            next_tid: 1002,
            bsdthread: BsdThreadConfig::default(),
            kqueues: HashMap::new(),
            next_kq_fd: 500,
            semaphores: HashMap::new(),
            mutex_owners: HashMap::new(),
            workq_pending: VecDeque::new(),
            workloop_msg_bufs: HashMap::new(),
        }
    }

    pub fn current_tid(&self) -> u64 {
        self.threads[self.current].tid
    }

    pub fn current_port(&self) -> u32 {
        self.threads[self.current].mach_port
    }

    pub fn spawn_thread(
        &mut self,
        state: State,
        mach_port: u32,
        stack_base: u64,
        stack_size: u64,
        is_workq: bool,
    ) -> u64 {
        self.spawn_thread_with_alloc(state, mach_port, stack_base, stack_size, None, is_workq, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_thread_with_alloc(
        &mut self,
        state: State,
        mach_port: u32,
        stack_base: u64,
        stack_size: u64,
        owned_alloc: Option<(u64, u64)>,
        is_workq: bool,
        workloop_kq: Option<u64>,
    ) -> u64 {
        let tid = self.next_tid;
        self.next_tid += 1;
        let thread = Thread64 {
            tid,
            mach_port,
            state,
            wait: ThreadWait::Runnable,
            stack_base,
            stack_size,
            owned_alloc,
            is_workq,
            workloop_kq,
        };
        if let Some(slot) = self
            .threads
            .iter()
            .enumerate()
            .position(|(i, t)| i != self.current && matches!(t.wait, ThreadWait::Terminated))
        {
            self.threads[slot] = thread;
        } else {
            self.threads.push(thread);
        }
        tid
    }

    pub fn wake_ulock(&mut self, addr: u64, wake_all: bool) -> usize {
        let mut woken = 0;
        for t in &mut self.threads {
            if let ThreadWait::Ulock { addr: w_addr, .. } = t.wait {
                if w_addr == addr {
                    t.wait = ThreadWait::Runnable;
                    t.state.x[0] = 0;
                    t.state.set_carry(false);
                    woken += 1;
                    if !wake_all {
                        break;
                    }
                }
            }
        }
        woken
    }

    pub fn wake_psynch_mutex(&mut self, addr: u64) -> bool {
        for t in &mut self.threads {
            if let ThreadWait::PsynchMutex { addr: w_addr } = t.wait {
                if w_addr == addr {
                    t.wait = ThreadWait::Runnable;
                    t.state.x[0] = 0;
                    t.state.set_carry(false);
                    return true;
                }
            }
        }
        false
    }

    pub fn wake_psynch_cv(&mut self, cond_addr: u64, wake_all: bool) -> usize {
        let mut woken = 0;
        for t in &mut self.threads {
            if let ThreadWait::PsynchCv { cond_addr: c, .. } = t.wait {
                if c == cond_addr {
                    t.wait = ThreadWait::Runnable;
                    t.state.x[0] = 0;
                    t.state.set_carry(false);
                    woken += 1;
                    if !wake_all {
                        break;
                    }
                }
            }
        }
        woken
    }

    pub fn wake_semaphore(&mut self, port: u32, wake_all: bool) -> usize {
        let mut woken = 0;
        for t in &mut self.threads {
            if let ThreadWait::Semaphore { port: p, .. } = t.wait {
                if p == port {
                    t.wait = ThreadWait::Runnable;
                    t.state.x[0] = 0;
                    t.state.set_carry(false);
                    woken += 1;
                    if !wake_all {
                        break;
                    }
                }
            }
        }
        woken
    }

    pub fn signal_semaphore(&mut self, port: u32, wake_all: bool) -> usize {
        let woken = self.wake_semaphore(port, wake_all);
        if woken == 0 && !wake_all {
            *self.semaphores.entry(port).or_insert(0) += 1;
        }
        woken
    }

    pub fn has_other_runnable(&self) -> bool {
        self.threads
            .iter()
            .enumerate()
            .any(|(i, t)| i != self.current && matches!(t.wait, ThreadWait::Runnable))
    }

    /// Picks the next runnable thread index using round-robin after `self.current`.
    pub fn pick_next_runnable(&self) -> Option<usize> {
        let n = self.threads.len();
        for offset in 1..=n {
            let idx = (self.current + offset) % n;
            if matches!(self.threads[idx].wait, ThreadWait::Runnable) {
                return Some(idx);
            }
        }
        None
    }

    /// Returns the earliest wakeup deadline among waiting threads.
    pub fn next_deadline(&self) -> Option<Instant> {
        let mut earliest: Option<Instant> = None;
        let mut consider = |d: Instant| {
            earliest = Some(match earliest {
                Some(cur) => cur.min(d),
                None => d,
            });
        };
        for t in &self.threads {
            match t.wait {
                ThreadWait::MachReceive { deadline: Some(d), .. }
                | ThreadWait::Ulock { deadline: Some(d), .. }
                | ThreadWait::PsynchCv { deadline: Some(d), .. }
                | ThreadWait::Semaphore { deadline: Some(d), .. }
                | ThreadWait::Kevent { deadline: Some(d), .. }
                | ThreadWait::SleepUntil(d) => consider(d),
                _ => {}
            }
        }
        earliest
    }
}
