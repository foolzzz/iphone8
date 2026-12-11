use crate::mach::{
    MachBus64, MachMsgOutcome, MachState64, HOST_PORT, MACH_RCV_TIMED_OUT, TASK_PORT, THREAD_PORT,
};
use crate::macho::{map_shared_cache, MachO64, SharedCacheInfo};
use crate::persona::{build_commpage, Iphone8Persona, COMM_PAGE64_BASE};
use crate::threads::{KeventEntry, KeventMode, KqueueState, Scheduler64, ThreadWait, THREAD_QUANTUM};
use crate::uikit64::{self, UiKitHookState};
use a64cpu::cpu::{Cpu, State, Stop};
use a64cpu::mem::{Memory, PAGE_SIZE, PROT_R, PROT_W, PROT_X};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const STACK_TOP: u64 = 0x0000_0001_6fe0_0000;
const STACK_SIZE: u64 = 4 * 1024 * 1024;
const DYLD_SLIDE: u64 = 0x0000_0001_0400_0000;
const MMAP_START: u64 = 0x0000_0002_0000_0000;
const MMAP_LIMIT: u64 = 0x0000_000e_0000_0000;

#[derive(Debug, Clone, Copy)]
pub struct GuestInputEvent {
    pub kind: u32,  // 1 = touch, 2 = home button
    pub phase: u32, // 1 = down, 2 = move, 6 = up, 8 = cancel
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone)]
pub struct SyscallTrace {
    pub pc: u64,
    pub number: i64,
    pub name: &'static str,
    pub result: i64,
}

#[derive(Debug, Clone)]
pub struct StockProbeReport {
    pub binary: String,
    pub dyld_loaded: bool,
    pub shared_cache_base: u64,
    pub shared_cache_magic: String,
    pub instructions: u64,
    pub stop_reason: String,
    pub syscalls: Vec<SyscallTrace>,
    pub resident_pages: usize,
    pub pc: u64,
}

enum OpenFd {
    File(File, String),
    Dir(PathBuf, String),
}

pub struct Process64 {
    pub cpu: Cpu,
    pub persona: Iphone8Persona,
    pub guest_exec_path: String,
    pub firmware_root: Option<PathBuf>,
    pub data_root: PathBuf,
    pub shared_cache: Option<SharedCacheInfo>,
    pub exit_code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub syscalls: Vec<SyscallTrace>,
    pub framebuffer: Vec<u32>,
    pub fb_width: u32,
    pub fb_height: u32,
    pub frame_dirty: bool,
    pub battery_percent: i32,
    pub start_unlocked: bool,
    pub pending_launch_app: Option<String>,
    pub scheduler: Scheduler64,
    pub mach: MachState64,
    pub uikit_hook: Option<UiKitHookState>,
    fds: HashMap<i32, OpenFd>,
    next_fd: i32,
    mmap_cursor: u64,
    inputs: VecDeque<GuestInputEvent>,
}

impl Process64 {
    /// Loads a 64-bit ARM64 Mach-O executable (standalone or dyld-linked) with the iPhone 8 persona.
    pub fn load(
        executable_path: &Path,
        guest_exec_name: &str,
        args: &[&str],
        firmware_root: Option<&Path>,
        data_root: &Path,
    ) -> io::Result<Self> {
        Self::load_with_bus(executable_path, guest_exec_name, args, firmware_root, data_root, 100, None)
    }

    pub fn load_with_bus(
        executable_path: &Path,
        guest_exec_name: &str,
        args: &[&str],
        firmware_root: Option<&Path>,
        data_root: &Path,
        pid: u32,
        bus: Option<Arc<Mutex<MachBus64>>>,
    ) -> io::Result<Self> {
        let _ = fs::create_dir_all(data_root);
        let _ = fs::create_dir_all(data_root.join("var/mobile/Library/Preferences"));
        let _ = fs::create_dir_all(data_root.join("var/mobile/Library/Caches"));
        let _ = fs::create_dir_all(data_root.join("tmp"));
        let persona = Iphone8Persona::from_firmware_root(firmware_root);
        let mut cpu = Cpu::new();
        cpu.enable_wall_clock_counter();

        // Map 64-bit Darwin CommPage at 0x0000_000f_ffff_c000
        cpu.mem
            .map_anon(COMM_PAGE64_BASE, PAGE_SIZE as u64, PROT_R)
            .map_err(io::Error::other)?;
        let commpage = build_commpage(&persona);
        cpu.mem
            .write_raw(COMM_PAGE64_BASE, &commpage)
            .map_err(|f| io::Error::other(format!("write commpage: {f:?}")))?;

        // Map main stack
        let stack_base = STACK_TOP - STACK_SIZE;
        cpu.mem
            .map_anon(stack_base, STACK_SIZE, PROT_R | PROT_W)
            .map_err(io::Error::other)?;

        // Map thread TLS region for TPIDRRO_EL0
        let tls_base: u64 = 0x0000_0001_7000_0000;
        cpu.mem
            .map_anon(tls_base, PAGE_SIZE as u64 * 4, PROT_R | PROT_W)
            .map_err(io::Error::other)?;
        cpu.st.tpidrro_el0 = tls_base;
        cpu.st.tpidr_el0 = tls_base;

        // Parse & map main executable (slide PIE / zero-base images to 0x1_0000_0000)
        let main_img = MachO64::from_file(executable_path)?;
        let main_slide = if main_img.text_vmaddr == 0 {
            0x0000_0001_0000_0000
        } else {
            0
        };
        let (main_mh, main_entry) = main_img.load_into(&mut cpu.mem, main_slide)?;

        // Optionally map dyld_shared_cache_arm64 and stock /usr/lib/dyld when requested
        let mut shared_cache = None;
        let mut uikit_hook = None;
        let mut entry_pc = main_entry;
        if let Some(dylinker_path) = &main_img.dylinker {
            if let Some(fw) = firmware_root {
                let cache_path = fw.join("System/Library/Caches/com.apple.dyld/dyld_shared_cache_arm64");
                if cache_path.is_file() {
                    if let Ok(info) = map_shared_cache(&cache_path, &mut cpu.mem) {
                        if let Ok(hook) = uikit64::install_uikit_bridge(&mut cpu.mem, &info) {
                            uikit_hook = hook;
                        }
                        shared_cache = Some(info);
                    }
                }
                let rel = dylinker_path.trim_start_matches('/');
                let host_dyld = fw.join(rel);
                if host_dyld.is_file() {
                    let dyld_img = MachO64::from_file(&host_dyld)?;
                    let (_, dyld_entry) = dyld_img.load_into(&mut cpu.mem, DYLD_SLIDE)?;
                    entry_pc = dyld_entry;
                }
            }
        }

        // Build XNU arm64 initial process stack:
        // [SP + 0] = main mach_header pointer (expected by dyld _dyld_start)
        // [SP + 8] = argc
        // [SP + 16..] = argv[0..argc], NULL, envp..., NULL, apple[]..., NULL
        let mut sp = STACK_TOP - 0x2000;
        let mut push_cstr = |cpu: &mut Cpu, s: &str| -> io::Result<u64> {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            sp -= b.len() as u64;
            sp &= !7;
            cpu.mem
                .write_raw(sp, &b)
                .map_err(|f| io::Error::other(format!("stack write: {f:?}")))?;
            Ok(sp)
        };

        let mut argv_ptrs = Vec::with_capacity(args.len() + 1);
        argv_ptrs.push(push_cstr(&mut cpu, guest_exec_name)?);
        for &arg in args {
            argv_ptrs.push(push_cstr(&mut cpu, arg)?);
        }
        let env_strs = [
            "HOME=/var/mobile",
            "CFFIXED_USER_HOME=/var/mobile",
            "TMPDIR=/tmp",
            "PATH=/usr/bin:/bin:/usr/sbin:/sbin",
            "DYLD_SHARED_REGION=use",
            "MallocNanoZone=0",
            "OS_ACTIVITY_MODE=disable",
        ];
        let mut env_ptrs = Vec::with_capacity(env_strs.len());
        for s in env_strs {
            env_ptrs.push(push_cstr(&mut cpu, s)?);
        }
        let exec_apple = format!("executable_path={guest_exec_name}");
        let apple_strs = [
            exec_apple.as_str(),
            "pfz=0x0",
            "stack_guard=0x1122334455667788",
            "malloc_entropy=0x9988776655443322,0x123456789abcdef0",
            "main_stack=0x16fe00000,0x400000,0x16fe00000,0x400000",
        ];
        let mut apple_ptrs = Vec::with_capacity(apple_strs.len());
        for s in apple_strs {
            apple_ptrs.push(push_cstr(&mut cpu, s)?);
        }

        let mut frame = Vec::<u64>::new();
        if main_img.dylinker.is_some() && entry_pc != main_entry {
            frame.push(main_mh);
        }
        frame.push(argv_ptrs.len() as u64);
        frame.extend_from_slice(&argv_ptrs);
        frame.push(0);
        frame.extend_from_slice(&env_ptrs);
        frame.push(0);
        frame.extend_from_slice(&apple_ptrs);
        frame.push(0);

        sp -= (frame.len() as u64) * 8;
        sp &= !15; // arm64 ABI requires 16-byte SP alignment
        for (idx, word) in frame.iter().enumerate() {
            cpu.mem
                .write64(sp + (idx as u64) * 8, *word)
                .map_err(|f| io::Error::other(format!("stack frame write: {f:?}")))?;
        }

        cpu.st.sp = sp;
        cpu.st.pc = entry_pc;
        // For standalone LC_MAIN binaries, also pass (argc, argv, envp, apple) in X0..X3
        if entry_pc == main_entry {
            cpu.st.x[0] = argv_ptrs.len() as u64;
            cpu.st.x[1] = sp + 8;
            cpu.st.x[2] = sp + 8 + ((argv_ptrs.len() as u64 + 1) * 8);
        }

        let scheduler = Scheduler64::new(cpu.st.clone(), THREAD_PORT);
        let mach = MachState64::new(pid, data_root.to_path_buf(), bus);

        Ok(Self {
            cpu,
            persona,
            guest_exec_path: guest_exec_name.to_string(),
            firmware_root: firmware_root.map(Path::to_path_buf),
            data_root: data_root.to_path_buf(),
            shared_cache,
            exit_code: None,
            stdout: Vec::new(),
            stderr: Vec::new(),
            syscalls: Vec::new(),
            framebuffer: Vec::new(),
            fb_width: 0,
            fb_height: 0,
            frame_dirty: false,
            battery_percent: 100,
            start_unlocked: false,
            pending_launch_app: None,
            scheduler,
            mach,
            uikit_hook,
            fds: HashMap::new(),
            next_fd: 3,
            mmap_cursor: MMAP_START,
            inputs: VecDeque::new(),
        })
    }

    pub fn push_input(&mut self, event: GuestInputEvent) {
        if self.inputs.len() > 256 {
            self.inputs.pop_front();
        }
        self.inputs.push_back(event);
        self.mach.expedite_timers();
    }

    /// Runs the guest cooperatively across threads until `budget` instructions elapse, a frame yield occurs,
    /// all threads are idle waiting on external events, or exit/fault.
    pub fn run_slice(&mut self, mut budget: u64) -> Stop {
        while budget > 0 && self.exit_code.is_none() {
            self.wake_ready_threads();
            if !matches!(self.scheduler.threads[self.scheduler.current].wait, ThreadWait::Runnable) {
                if !self.switch_to_next_runnable() {
                    // All threads are blocked; if a timer deadline is imminent (<= 250ms), wait briefly for it
                    let wait_cap = Instant::now() + Duration::from_millis(150);
                    let mut woke = false;
                    while let Some(dl) = self.next_wakeup_deadline() {
                        let now = Instant::now();
                        if dl > now + Duration::from_millis(250) || now >= wait_cap {
                            break;
                        }
                        if dl > now {
                            std::thread::sleep(dl.duration_since(now).min(Duration::from_millis(5)));
                        }
                        self.wake_ready_threads();
                        if self.switch_to_next_runnable() {
                            woke = true;
                            break;
                        }
                    }
                    if !woke {
                        return Stop::Budget;
                    }
                }
            }

            let quantum = if self.scheduler.has_other_runnable() {
                budget.min(THREAD_QUANTUM)
            } else {
                budget.min(1_000_000)
            };
            let before = self.cpu.executed;
            let stop = self.cpu.run(quantum, u64::MAX);
            let spent = self.cpu.executed.saturating_sub(before).max(1);
            budget = budget.saturating_sub(spent);
            match stop {
                Stop::Budget => {
                    if self.scheduler.has_other_runnable() {
                        let _ = self.switch_to_next_runnable();
                    }
                }
                Stop::Svc(0x80) => {
                    self.handle_darwin_svc();
                }
                Stop::Svc(0x90) => {
                    let yield_now = self.handle_hypercall();
                    if yield_now {
                        return Stop::Budget;
                    }
                }
                other => return other,
            }
        }
        Stop::Budget
    }

    fn next_wakeup_deadline(&self) -> Option<Instant> {
        let a = self.scheduler.next_deadline();
        let b = self.mach.next_timer_deadline();
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }

    fn switch_to_next_runnable(&mut self) -> bool {
        let cur = self.scheduler.current;
        self.scheduler.threads[cur].state = self.cpu.st.clone();
        if let Some(next) = self.scheduler.pick_next_runnable() {
            self.scheduler.current = next;
            self.cpu.st = self.scheduler.threads[next].state.clone();
            true
        } else {
            false
        }
    }

    fn wake_ready_threads(&mut self) {
        self.mach.pump_events();
        let now = Instant::now();
        let mut cursor = self.mmap_cursor;
        let mut alloc_fn = |mem: &mut Memory, size: u64| -> Option<u64> {
            mem.alloc_anon_range(&mut cursor, MMAP_START, MMAP_LIMIT, size, 0, PROT_R | PROT_W)
        };

        for idx in 0..self.scheduler.threads.len() {
            let wait = self.scheduler.threads[idx].wait.clone();
            match wait {
                ThreadWait::MachReceive {
                    port_or_set,
                    msg_addr,
                    rcv_size,
                    option,
                    deadline,
                } => {
                    if let Some(msg) = self.mach.pop_message_for(port_or_set) {
                        let kr = self.mach.deliver_to_guest(
                            msg,
                            msg_addr,
                            rcv_size,
                            option,
                            &mut self.cpu.mem,
                            &mut alloc_fn,
                        );
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = kr as u64;
                        self.scheduler.threads[idx].state.set_carry(false);
                        if idx == self.scheduler.current {
                            self.cpu.st.x[0] = kr as u64;
                            self.cpu.st.set_carry(false);
                        }
                    } else if deadline.is_some_and(|dl| now >= dl) {
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = MACH_RCV_TIMED_OUT as u64;
                        if idx == self.scheduler.current {
                            self.cpu.st.x[0] = MACH_RCV_TIMED_OUT as u64;
                        }
                    }
                }
                ThreadWait::Ulock { addr, expected, deadline } => {
                    let cur_val = self.cpu.mem.read32(addr).unwrap_or(expected);
                    if cur_val != expected {
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = 0;
                        self.scheduler.threads[idx].state.set_carry(false);
                    } else if deadline.is_some_and(|dl| now >= dl) {
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = libc::ETIMEDOUT as u64;
                        self.scheduler.threads[idx].state.set_carry(true);
                    }
                }
                ThreadWait::PsynchCv { deadline, .. } => {
                    if deadline.is_some_and(|dl| now >= dl) {
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = libc::ETIMEDOUT as u64;
                        self.scheduler.threads[idx].state.set_carry(true);
                    }
                }
                ThreadWait::Semaphore {
                    port,
                    deadline,
                    bsd_errno,
                } => {
                    if let Some(cnt) = self.scheduler.semaphores.get_mut(&port) {
                        if *cnt > 0 {
                            *cnt -= 1;
                            self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                            self.scheduler.threads[idx].state.x[0] = 0;
                            self.scheduler.threads[idx].state.set_carry(false);
                            continue;
                        }
                    }
                    if deadline.is_some_and(|dl| now >= dl) {
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        if bsd_errno {
                            self.scheduler.threads[idx].state.x[0] = libc::ETIMEDOUT as u64;
                            self.scheduler.threads[idx].state.set_carry(true);
                        } else {
                            self.scheduler.threads[idx].state.x[0] = 49; // KERN_OPERATION_TIMED_OUT
                            self.scheduler.threads[idx].state.set_carry(false);
                        }
                    }
                }
                ThreadWait::Kevent {
                    kq_fd,
                    out_addr,
                    max_events,
                    mode,
                    deadline,
                } => {
                    let ready = self.collect_ready_kevents(kq_fd, max_events, now);
                    if !ready.is_empty() {
                        let n = self.write_kevents_to_guest(out_addr, &ready, mode);
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = n as u64;
                        self.scheduler.threads[idx].state.set_carry(false);
                    } else if deadline.is_some_and(|dl| now >= dl) {
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = 0;
                        self.scheduler.threads[idx].state.set_carry(false);
                    }
                }
                ThreadWait::SleepUntil(dl) => {
                    if now >= dl {
                        self.scheduler.threads[idx].wait = ThreadWait::Runnable;
                        self.scheduler.threads[idx].state.x[0] = 0;
                        self.scheduler.threads[idx].state.set_carry(false);
                    }
                }
                _ => {}
            }
        }
        self.mmap_cursor = cursor;

        // Deliver ready EVFILT_MACHPORT (-8) events to kevent_id workloops once runnable
        // setup/workloop threads have finished installing handlers and resuming connections.
        let any_runnable = self
            .scheduler
            .threads
            .iter()
            .any(|t| matches!(t.wait, ThreadWait::Runnable));
        if self.scheduler.bsdthread.wqthread != 0 && !any_runnable {
            let mut pending_wl: Vec<(u64, [u8; 72], Option<(crate::mach::QueuedMachMsg, u32)>)> = Vec::new();
            let kq_ids: Vec<u64> = self
                .scheduler
                .kqueues
                .keys()
                .copied()
                .filter(|&id| id > 0xffff)
                .collect();
            for kq_id in kq_ids {
                let kq_busy = kq_id != u64::MAX
                    && self
                        .scheduler
                        .threads
                        .iter()
                        .any(|t| {
                            t.workloop_kq == Some(kq_id)
                                && !matches!(t.wait, ThreadWait::Terminated | ThreadWait::WorkqIdle)
                        });
                if kq_busy {
                    continue;
                }
                if let Some(kq) = self.scheduler.kqueues.get_mut(&kq_id) {
                    let mut picked_one = false;
                    for ev in &mut kq.events {
                        if picked_one {
                            break;
                        }
                        if (ev.flags & 0x0008) != 0 {
                            continue;
                        }
                        if ev.filter == -8 && self.mach.has_message_for(ev.ident as u32) {
                            let mut raw = [0u8; 72];
                            raw[0..8].copy_from_slice(&ev.ident.to_le_bytes());
                            raw[8..10].copy_from_slice(&ev.filter.to_le_bytes());
                            // Clear input-only EV_ADD (0x0001), EV_DISABLE (0x0008), and EV_DISPATCH2/EV_VANISHED (0x0200)
                            let out_flags = ev.flags & !(0x0001 | 0x0008 | 0x0200);
                            raw[10..12].copy_from_slice(&out_flags.to_le_bytes());
                            raw[12..16].copy_from_slice(&ev.qos.to_le_bytes());
                            raw[16..24].copy_from_slice(&ev.udata.to_le_bytes());
                            raw[24..28].copy_from_slice(&ev.fflags.to_le_bytes());
                            raw[28..32].copy_from_slice(&ev.xflags.to_le_bytes());
                            for j in 0..4 {
                                raw[40 + j * 8..48 + j * 8].copy_from_slice(&ev.ext[j].to_le_bytes());
                            }
                            let popped = if (ev.fflags & 0x0002) != 0 {
                                // Kernel-buffered EVFILT_MACHPORT (MACH_RCV_MSG): deliver message in ext[0..1]
                                self.mach
                                    .pop_message_for(ev.ident as u32)
                                    .map(|m| (m, ev.fflags))
                            } else {
                                raw[32..40].copy_from_slice(&1i64.to_le_bytes());
                                None
                            };
                            if (ev.flags & 0x0090) != 0 {
                                // EV_DISPATCH (0x80) or EV_ONESHOT (0x10): disable until re-enabled
                                ev.flags |= 0x0008;
                            }
                            pending_wl.push((kq_id, raw, popped));
                            picked_one = true;
                        } else if ev.filter == -10 && ev.triggered {
                            ev.triggered = false;
                            let mut raw = [0u8; 72];
                            raw[0..8].copy_from_slice(&ev.ident.to_le_bytes());
                            raw[8..10].copy_from_slice(&ev.filter.to_le_bytes());
                            let out_flags = ev.flags & !(0x0001 | 0x0008 | 0x0200);
                            raw[10..12].copy_from_slice(&out_flags.to_le_bytes());
                            raw[12..16].copy_from_slice(&ev.qos.to_le_bytes());
                            raw[16..24].copy_from_slice(&ev.udata.to_le_bytes());
                            raw[24..28].copy_from_slice(&(ev.fflags & 0x00ff_ffff).to_le_bytes());
                            raw[28..32].copy_from_slice(&ev.xflags.to_le_bytes());
                            raw[32..40].copy_from_slice(&1i64.to_le_bytes());
                            if (ev.flags & 0x0090) != 0 {
                                ev.flags |= 0x0008;
                            }
                            pending_wl.push((kq_id, raw, None));
                            picked_one = true;
                        } else if ev.filter == -7 && ev.timer_deadline.is_some_and(|dl| now >= dl) {
                            let period_ms = (ev.data.max(1) as u64).min(10_000);
                            if (ev.flags & 0x0090) != 0 {
                                ev.timer_deadline = None;
                                ev.flags |= 0x0008;
                            } else {
                                ev.timer_deadline = Some(now + Duration::from_millis(period_ms));
                            }
                            let mut raw = [0u8; 72];
                            raw[0..8].copy_from_slice(&ev.ident.to_le_bytes());
                            raw[8..10].copy_from_slice(&ev.filter.to_le_bytes());
                            let out_flags = ev.flags & !(0x0001 | 0x0008 | 0x0200);
                            raw[10..12].copy_from_slice(&out_flags.to_le_bytes());
                            raw[12..16].copy_from_slice(&ev.qos.to_le_bytes());
                            raw[16..24].copy_from_slice(&ev.udata.to_le_bytes());
                            raw[24..28].copy_from_slice(&ev.fflags.to_le_bytes());
                            raw[28..32].copy_from_slice(&ev.xflags.to_le_bytes());
                            raw[32..40].copy_from_slice(&1i64.to_le_bytes());
                            pending_wl.push((kq_id, raw, None));
                            picked_one = true;
                        }
                    }
                }
            }
            for (kq_id, raw_ev, popped) in pending_wl {
                self.spawn_workloop_event_thread_with_msg(kq_id, raw_ev, popped);
            }
        }
    }

    fn spawn_workloop_event_thread(&mut self, kq_id: u64, raw_ev: &[u8; 72]) {
        self.spawn_workloop_event_thread_with_msg(kq_id, *raw_ev, None);
    }

    fn spawn_workloop_event_thread_with_msg(
        &mut self,
        kq_id: u64,
        mut raw_ev: [u8; 72],
        popped_msg: Option<(crate::mach::QueuedMachMsg, u32)>,
    ) {
        if self.scheduler.bsdthread.wqthread == 0 {
            return;
        }
        if kq_id != u64::MAX
            && self
                .scheduler
                .threads
                .iter()
                .any(|t| {
                    t.workloop_kq == Some(kq_id)
                        && !matches!(t.wait, ThreadWait::Terminated | ThreadWait::WorkqIdle)
                })
        {
            return;
        }
        let active_wq = self
            .scheduler
            .threads
            .iter()
            .filter(|t| t.is_workq && !matches!(t.wait, ThreadWait::Terminated | ThreadWait::WorkqIdle))
            .count();
        if active_wq >= 32 {
            return;
        }

        let stack_size: u64 = 512 * 1024;
        let pthsize = self.scheduler.bsdthread.pthsize.max(16384);
        let inline_msg_scratch: u64 = if kq_id == u64::MAX && popped_msg.is_some() {
            65536
        } else {
            0
        };
        let total = PAGE_SIZE as u64 + stack_size + pthsize + inline_msg_scratch;
        let Ok(base) = self.alloc_vm_aligned(0, total, 0, PROT_R | PROT_W, false) else {
            return;
        };
        let st_top = (base + PAGE_SIZE as u64 + stack_size) & !15;
        let kev_addr = (st_top - 96) & !15;
        let tport = self.mach.alloc_port();
        let _ = self.cpu.mem.write64(st_top, 0x5448_5244);
        let _ = self.cpu.mem.write64(st_top + 0xf0, st_top);
        let _ = self.cpu.mem.write64(st_top + 0xf8, tport as u64);
        let _ = self.cpu.mem.write64(kev_addr - 8, kq_id);
        let sp = (kev_addr - 64) & !15;
        if let Some((msg, rcv_opt)) = popped_msg {
            let mut cursor = self.mmap_cursor;
            let mut alloc_fn = |mem: &mut Memory, size: u64| -> Option<u64> {
                mem.alloc_anon_range(&mut cursor, MMAP_START, MMAP_LIMIT, size, 0, PROT_R | PROT_W)
            };
            let user_buf = u64::from_le_bytes(raw_ev[40..48].try_into().unwrap());
            let user_sz = u64::from_le_bytes(raw_ev[48..56].try_into().unwrap()) as usize;
            let msg_len = msg.bytes.len() as u64;
            let (msg_buf, msg_buf_size) = if user_buf != 0 && user_sz >= msg.bytes.len() + 80 {
                (user_buf, user_sz)
            } else if inline_msg_scratch > 0 {
                let scratch_va = base + PAGE_SIZE as u64 + stack_size + pthsize;
                (scratch_va, inline_msg_scratch as usize)
            } else {
                let sz = (msg.bytes.len() + 128).max(65536);
                if sz == 65536 {
                    if let Some(&(cached_va, cached_sz)) = self.scheduler.workloop_msg_bufs.get(&kq_id) {
                        if !self.cpu.mem.is_mapped(cached_va) {
                            let _ = self.cpu.mem.map_anon(cached_va, cached_sz as u64, PROT_R | PROT_W);
                        }
                        (cached_va, cached_sz)
                    } else if let Some(va) = alloc_fn(&mut self.cpu.mem, sz as u64) {
                        self.scheduler.workloop_msg_bufs.insert(kq_id, (va, sz));
                        (va, sz)
                    } else {
                        ((kev_addr - 16 - 4096) & !15, 4096)
                    }
                } else {
                    let va = alloc_fn(&mut self.cpu.mem, sz as u64)
                        .unwrap_or((kev_addr - 16 - (sz as u64)) & !15);
                    (va, sz)
                }
            };
            let dest_port = msg.dest_port;
            let kr = self.mach.deliver_to_guest(
                msg,
                msg_buf,
                msg_buf_size,
                rcv_opt,
                &mut self.cpu.mem,
                &mut alloc_fn,
            );
            self.mmap_cursor = cursor;
            if std::env::var_os("IP8_TRACE_XPC").is_some() {
                eprintln!(
                    "[kevent] deliver EVFILT_MACHPORT kq=0x{kq_id:x} port={dest_port} kr={kr} buf=0x{msg_buf:x} len={msg_len}"
                );
            }
            raw_ev[24..28].copy_from_slice(&kr.to_le_bytes());              // fflags = mach_msg_return_t (0 = MACH_MSG_SUCCESS)
            raw_ev[32..40].copy_from_slice(&(dest_port as i64).to_le_bytes()); // data = port name
            raw_ev[40..48].copy_from_slice(&msg_buf.to_le_bytes());         // ext[0] = msg_addr
            raw_ev[48..56].copy_from_slice(&msg_len.to_le_bytes());         // ext[1] = msgh_size
        }
        let _ = self.cpu.mem.write_bytes(kev_addr, &raw_ev);
        let mut st = State::new();
        st.pc = self.scheduler.bsdthread.wqthread;
        st.sp = sp;
        st.x[0] = st_top;
        st.x[1] = tport as u64;
        st.x[2] = base + PAGE_SIZE as u64;
        st.x[3] = kev_addr;
        // kevent_qos (kq_id == u64::MAX) uses WQ_FLAG_THREAD_KEVENT without WQ_FLAG_THREAD_WORKLOOP;
        // kevent_id (real dispatch_workloop_t) sets WQ_FLAG_THREAD_WORKLOOP (0x400000).
        st.x[4] = if kq_id == u64::MAX { 0x000c_0015 } else { 0x004c_0015 };
        st.x[5] = 1;
        st.tpidrro_el0 = st_top + 0xf0;
        st.tpidr_el0 = st_top + 0xf0;
        self.scheduler.spawn_thread_with_alloc(
            st,
            tport,
            base,
            stack_size,
            Some((base, total)),
            true,
            Some(kq_id),
        );
    }

    fn collect_ready_kevents(&mut self, kq_fd: u64, max_events: usize, now: Instant) -> Vec<KeventEntry> {
        let mut ready = Vec::new();
        let Some(kq) = self.scheduler.kqueues.get_mut(&kq_fd) else {
            return ready;
        };
        for ev in &mut kq.events {
            if ready.len() >= max_events {
                break;
            }
            let mut fire = ev.triggered;
            if !fire && ev.filter == -7 {
                // EVFILT_TIMER
                if let Some(dl) = ev.timer_deadline {
                    if now >= dl {
                        fire = true;
                        let period_ms = (ev.data.max(1) as u64).min(10_000);
                        ev.timer_deadline = Some(now + Duration::from_millis(period_ms));
                    }
                }
            }
            if !fire && ev.filter == -8 && kq_fd <= 0xffff {
                // EVFILT_MACHPORT on classic kqueue fd (kevent_id workloops deliver kernel-buffered via wake_ready_threads)
                if self.mach.has_message_for(ev.ident as u32) {
                    fire = true;
                }
            }
            if fire {
                ev.triggered = false;
                ready.push(ev.clone());
            }
        }
        ready
    }

    fn write_kevents_to_guest(&mut self, out_addr: u64, events: &[KeventEntry], mode: KeventMode) -> usize {
        if out_addr == 0 {
            return 0;
        }
        let elem_size = match mode {
            KeventMode::Standard => 32usize,
            KeventMode::Kevent64 => 48usize,
            KeventMode::KeventQos => 72usize,
        };
        for (i, ev) in events.iter().enumerate() {
            let mut buf = vec![0u8; elem_size];
            buf[0..8].copy_from_slice(&ev.ident.to_le_bytes());
            buf[8..10].copy_from_slice(&ev.filter.to_le_bytes());
            buf[10..12].copy_from_slice(&ev.flags.to_le_bytes());
            if mode == KeventMode::KeventQos {
                buf[12..16].copy_from_slice(&ev.qos.to_le_bytes());
                buf[16..24].copy_from_slice(&ev.udata.to_le_bytes());
                buf[24..28].copy_from_slice(&ev.fflags.to_le_bytes());
                buf[28..32].copy_from_slice(&ev.xflags.to_le_bytes());
                buf[32..40].copy_from_slice(&ev.data.to_le_bytes());
                for j in 0..4 {
                    buf[40 + j * 8..48 + j * 8].copy_from_slice(&ev.ext[j].to_le_bytes());
                }
            } else {
                buf[12..16].copy_from_slice(&ev.fflags.to_le_bytes());
                buf[16..24].copy_from_slice(&ev.data.to_le_bytes());
                buf[24..32].copy_from_slice(&ev.udata.to_le_bytes());
                if elem_size >= 48 {
                    buf[32..40].copy_from_slice(&ev.ext[0].to_le_bytes());
                    buf[40..48].copy_from_slice(&ev.ext[1].to_le_bytes());
                }
            }
            let _ = self.cpu.mem.write_bytes(out_addr + (i * elem_size) as u64, &buf);
        }
        events.len()
    }

    fn resolve_guest_path(&self, guest_path: &str) -> PathBuf {
        let trimmed = guest_path.trim_start_matches('/');
        if matches!(trimmed, "dev/urandom" | "dev/random" | "dev/null" | "dev/zero") {
            return PathBuf::from(format!("/{trimmed}"));
        }
        if trimmed.starts_with("var/mobile") || trimmed.starts_with("tmp") || trimmed.starts_with("private/var/mobile") {
            let rel = trimmed.strip_prefix("private/").unwrap_or(trimmed);
            let p = self.data_root.join(rel);
            if p.exists() {
                return p;
            }
            if let Some(fw) = &self.firmware_root {
                let fw_p = fw.join(rel);
                if fw_p.exists() {
                    return fw_p;
                }
            }
            return p;
        }
        if let Some(fw) = &self.firmware_root {
            let p = fw.join(trimmed);
            if p.exists() {
                return p;
            }
            if let Some(rel) = trimmed.strip_prefix("private/") {
                let p2 = fw.join(rel);
                if p2.exists() {
                    return p2;
                }
            }
        }
        self.data_root.join(trimmed)
    }

    fn set_bsd_ok(&mut self, val: u64) {
        self.cpu.st.x[0] = val;
        self.cpu.st.set_carry(false);
    }

    fn set_bsd_err(&mut self, errno: i32) {
        self.cpu.st.x[0] = errno as u64;
        self.cpu.st.set_carry(true);
    }

    fn record_syscall(&mut self, pc: u64, number: i64, name: &'static str, result: i64) {
        if self.syscalls.len() < 4096 {
            self.syscalls.push(SyscallTrace { pc, number, name, result });
        }
    }

    fn alloc_vm_aligned(&mut self, hint: u64, size: u64, mask: u64, prot: u8, fixed: bool) -> Result<u64, i32> {
        let aligned = ((size.max(1) as usize) + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let align_mask = mask | ((PAGE_SIZE as u64) - 1);
        if fixed && hint != 0 {
            let addr = hint & !((PAGE_SIZE as u64) - 1);
            self.cpu
                .mem
                .map_anon(addr, aligned as u64, prot)
                .map_err(|_| libc::ENOMEM)?;
            return Ok(addr);
        }
        if hint != 0
            && (hint & align_mask) == 0
            && hint.saturating_add(aligned as u64) <= MMAP_LIMIT
            && self.cpu.mem.is_range_free(hint, aligned as u64)
        {
            self.cpu
                .mem
                .map_anon(hint, aligned as u64, prot)
                .map_err(|_| libc::ENOMEM)?;
            return Ok(hint);
        }
        self.cpu
            .mem
            .alloc_anon_range(
                &mut self.mmap_cursor,
                MMAP_START,
                MMAP_LIMIT,
                aligned as u64,
                align_mask,
                prot,
            )
            .ok_or(libc::ENOMEM)
    }

    fn write_stat64(buf: &mut [u8; 144], m: &fs::Metadata) {
        buf.fill(0);
        let dev: i32 = 1;
        let mode: u16 = if m.is_dir() {
            0o040755
        } else if m.file_type().is_symlink() {
            0o120777
        } else {
            0o100755
        };
        let nlink: u16 = m.nlink().clamp(1, u16::MAX as u64) as u16;
        let ino: u64 = m.ino().max(1);
        let uid: u32 = 501;
        let gid: u32 = 501;
        let mtime = m.mtime();
        let size = m.len() as i64;
        let blocks = ((m.len() + 511) / 512) as i64;
        let blksize: i32 = 16384;
        buf[0..4].copy_from_slice(&dev.to_le_bytes());
        buf[4..6].copy_from_slice(&mode.to_le_bytes());
        buf[6..8].copy_from_slice(&nlink.to_le_bytes());
        buf[8..16].copy_from_slice(&ino.to_le_bytes());
        buf[16..20].copy_from_slice(&uid.to_le_bytes());
        buf[20..24].copy_from_slice(&gid.to_le_bytes());
        buf[32..40].copy_from_slice(&mtime.to_le_bytes());
        buf[48..56].copy_from_slice(&mtime.to_le_bytes());
        buf[64..72].copy_from_slice(&mtime.to_le_bytes());
        buf[96..104].copy_from_slice(&size.to_le_bytes());
        buf[104..112].copy_from_slice(&blocks.to_le_bytes());
        buf[112..116].copy_from_slice(&blksize.to_le_bytes());
    }

    fn build_statfs64() -> Vec<u8> {
        // 64-bit Darwin struct statfs (2168 bytes)
        let mut st = vec![0u8; 2168];
        let bsize: u32 = 4096;
        let iosize: i32 = 16384;
        let blocks: u64 = 16 * 1024 * 1024; // 64 GiB iPhone 8 flash
        let bfree: u64 = 8 * 1024 * 1024;   // 32 GiB free
        let bavail: u64 = 8 * 1024 * 1024;
        let files: u64 = 1_000_000;
        let ffree: u64 = 800_000;
        st[0..4].copy_from_slice(&bsize.to_le_bytes());
        st[4..8].copy_from_slice(&iosize.to_le_bytes());
        st[8..16].copy_from_slice(&blocks.to_le_bytes());
        st[16..24].copy_from_slice(&bfree.to_le_bytes());
        st[24..32].copy_from_slice(&bavail.to_le_bytes());
        st[32..40].copy_from_slice(&files.to_le_bytes());
        st[40..48].copy_from_slice(&ffree.to_le_bytes());
        st[48..56].copy_from_slice(&1u64.to_le_bytes()); // f_fsid
        st[56..60].copy_from_slice(&0u32.to_le_bytes()); // f_owner
        st[60..64].copy_from_slice(&22u32.to_le_bytes()); // f_type (APFS)
        st[64..68].copy_from_slice(&0x0480_1000u32.to_le_bytes()); // f_flags (MNT_LOCAL|MNT_ROOTFS)
        st[72..77].copy_from_slice(b"apfs\0");
        st[88..90].copy_from_slice(b"/\0");
        st[1112..1127].copy_from_slice(b"/dev/disk0s1s1\0");
        st
    }

    fn handle_darwin_svc(&mut self) {
        let pc = self.cpu.st.pc.wrapping_sub(4);
        // XNU arm64 decodes W16 (32-bit), not full X16.
        let raw_w16 = self.cpu.st.x[16] as u32;
        let signed_w16 = raw_w16 as i32;

        // Platform syscalls: 0x8000_0000..=0x8000_00ff
        if (raw_w16 & 0xffff_ff00) == 0x8000_0000 {
            self.cpu.st.set_carry(false);
            let sel = if raw_w16 == 0x8000_0000 {
                self.cpu.st.x[3]
            } else {
                (raw_w16 & 0xff) as u64
            };
            match sel {
                2 | 3 if raw_w16 == 0x8000_0003 || sel == 2 => {
                    // _thread_set_tsd_base(tsd_base)
                    let val = self.cpu.st.x[0] & !7;
                    self.cpu.st.tpidrro_el0 = val;
                    self.cpu.st.x[0] = 0;
                    self.record_syscall(pc, raw_w16 as i64, "thread_set_tsd_base", val as i64);
                }
                3 => {
                    let val = self.cpu.st.tpidrro_el0 & !7;
                    self.cpu.st.x[0] = val;
                    self.record_syscall(pc, raw_w16 as i64, "thread_get_tsd_base", val as i64);
                }
                _ => {
                    self.cpu.st.x[0] = 0;
                    self.record_syscall(pc, raw_w16 as i64, "platform_syscall", 0);
                }
            }
            return;
        }

        if signed_w16 < 0 {
            self.handle_mach_trap(pc, signed_w16 as i64);
            return;
        }

        let num = signed_w16 as i64;

        // BSD syscalls
        match num {
            1 => {
                // exit(status)
                let status = self.cpu.st.x[0] as i32;
                self.exit_code = Some(status);
                self.record_syscall(pc, num, "exit", status as i64);
            }
            3 | 396 => {
                // read / read_nocancel(fd, buf, count)
                let fd = self.cpu.st.x[0] as i32;
                let buf_addr = self.cpu.st.x[1];
                let count = (self.cpu.st.x[2] as usize).min(16 * 1024 * 1024);
                let mut tmp = vec![0u8; count];
                let res = match self.fds.get_mut(&fd) {
                    Some(OpenFd::File(file, _)) => file.read(&mut tmp).map_err(|_| libc::EIO),
                    _ => Err(libc::EBADF),
                };
                match res {
                    Ok(n) => {
                        if self.cpu.mem.write_bytes(buf_addr, &tmp[..n]).is_ok() {
                            self.set_bsd_ok(n as u64);
                            self.record_syscall(pc, num, "read", n as i64);
                        } else {
                            self.set_bsd_err(libc::EFAULT);
                            self.record_syscall(pc, num, "read", -libc::EFAULT as i64);
                        }
                    }
                    Err(e) => {
                        self.set_bsd_err(e);
                        self.record_syscall(pc, num, "read", -e as i64);
                    }
                }
            }
            4 | 397 => {
                // write / write_nocancel(fd, buf, count)
                let fd = self.cpu.st.x[0] as i32;
                let buf_addr = self.cpu.st.x[1];
                let count = (self.cpu.st.x[2] as usize).min(4 * 1024 * 1024);
                let mut tmp = vec![0u8; count];
                if self.cpu.mem.read_bytes(buf_addr, &mut tmp).is_err() {
                    self.set_bsd_err(libc::EFAULT);
                    self.record_syscall(pc, num, "write", -libc::EFAULT as i64);
                    return;
                }
                match fd {
                    1 => {
                        self.stdout.extend_from_slice(&tmp);
                        self.set_bsd_ok(count as u64);
                        self.record_syscall(pc, num, "write(stdout)", count as i64);
                    }
                    2 => {
                        self.stderr.extend_from_slice(&tmp);
                        self.set_bsd_ok(count as u64);
                        self.record_syscall(pc, num, "write(stderr)", count as i64);
                    }
                    _ => match self.fds.get_mut(&fd) {
                        Some(OpenFd::File(file, _)) => match file.write(&tmp) {
                            Ok(n) => {
                                self.set_bsd_ok(n as u64);
                                self.record_syscall(pc, num, "write", n as i64);
                            }
                            Err(_) => {
                                self.set_bsd_err(libc::EIO);
                                self.record_syscall(pc, num, "write", -libc::EIO as i64);
                            }
                        },
                        _ => {
                            self.set_bsd_err(libc::EBADF);
                            self.record_syscall(pc, num, "write", -libc::EBADF as i64);
                        }
                    },
                }
            }
            5 | 398 | 216 => {
                // open / open_nocancel / open_dprotected_np(path, flags, ...)
                let path_addr = self.cpu.st.x[0];
                let flags = self.cpu.st.x[1] as i32;
                let raw = match self.cpu.mem.read_cstr(path_addr, 4096) {
                    Ok(v) => v,
                    Err(_) => {
                        self.set_bsd_err(libc::EFAULT);
                        return;
                    }
                };
                let guest_path = String::from_utf8_lossy(&raw).to_string();
                let host_path = self.resolve_guest_path(&guest_path);
                if host_path.is_dir() {
                    let fd = self.next_fd;
                    self.next_fd += 1;
                    self.fds.insert(fd, OpenFd::Dir(host_path, guest_path));
                    self.set_bsd_ok(fd as u64);
                    self.record_syscall(pc, num, "open(dir)", fd as i64);
                    return;
                }
                let mut opts = fs::OpenOptions::new();
                let acc = flags & 3;
                opts.read(acc == 0 || acc == 2);
                opts.write(acc == 1 || acc == 2);
                if flags & libc::O_CREAT != 0 {
                    opts.create(true);
                    if let Some(parent) = host_path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                }
                if flags & libc::O_TRUNC != 0 {
                    opts.truncate(true);
                }
                if flags & libc::O_APPEND != 0 {
                    opts.append(true);
                }
                match opts.open(&host_path) {
                    Ok(file) => {
                        let fd = self.next_fd;
                        self.next_fd += 1;
                        self.fds.insert(fd, OpenFd::File(file, guest_path));
                        self.set_bsd_ok(fd as u64);
                        self.record_syscall(pc, num, "open", fd as i64);
                    }
                    Err(_) => {
                        self.set_bsd_err(libc::ENOENT);
                        self.record_syscall(pc, num, "open", -libc::ENOENT as i64);
                    }
                }
            }
            6 | 399 | 442 => {
                // close / close_nocancel / guarded_close_np
                let fd = self.cpu.st.x[0] as i32;
                if self.fds.remove(&fd).is_some() || fd <= 2 {
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "close", 0);
                } else {
                    self.set_bsd_err(libc::EBADF);
                    self.record_syscall(pc, num, "close", -libc::EBADF as i64);
                }
            }
            33 | 466 => {
                // access(path, mode) / faccessat(dirfd, path, mode, flags)
                let path_addr = if num == 466 { self.cpu.st.x[1] } else { self.cpu.st.x[0] };
                if let Ok(raw) = self.cpu.mem.read_cstr(path_addr, 4096) {
                    let host = self.resolve_guest_path(&String::from_utf8_lossy(&raw));
                    if host.exists() {
                        self.set_bsd_ok(0);
                        self.record_syscall(pc, num, "access", 0);
                    } else {
                        self.set_bsd_err(libc::ENOENT);
                        self.record_syscall(pc, num, "access", -libc::ENOENT as i64);
                    }
                } else {
                    self.set_bsd_err(libc::EFAULT);
                }
            }
            46 | 48 | 53 => {
                // sigaction / sigprocmask / sigaltstack
                if num == 46 {
                    let oact = self.cpu.st.x[2];
                    if oact != 0 {
                        let _ = self.cpu.mem.write_bytes(oact, &[0u8; 24]);
                    }
                } else if num == 48 {
                    let oset = self.cpu.st.x[2];
                    if oset != 0 {
                        let _ = self.cpu.mem.write32(oset, 0);
                    }
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "signal_op", 0);
            }
            54 => {
                // ioctl(fd, req, arg)
                let fd = self.cpu.st.x[0] as i32;
                let req = self.cpu.st.x[1];
                let arg = self.cpu.st.x[2];
                if req == libc::TIOCGWINSZ as u64 && fd <= 2 && arg != 0 {
                    // struct winsize { u16 row, col, xpixel, ypixel }
                    let _ = self.cpu.mem.write16(arg, 24);
                    let _ = self.cpu.mem.write16(arg + 2, 80);
                    let _ = self.cpu.mem.write16(arg + 4, 0);
                    let _ = self.cpu.mem.write16(arg + 6, 0);
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "ioctl(TIOCGWINSZ)", 0);
                } else {
                    self.set_bsd_err(libc::ENOTTY);
                    self.record_syscall(pc, num, "ioctl", -libc::ENOTTY as i64);
                }
            }
            58 => {
                // readlink(path, buf, bufsiz)
                let path_addr = self.cpu.st.x[0];
                let buf = self.cpu.st.x[1];
                let cap = (self.cpu.st.x[2] as usize).min(4096);
                if let Ok(raw) = self.cpu.mem.read_cstr(path_addr, 4096) {
                    let host = self.resolve_guest_path(&String::from_utf8_lossy(&raw));
                    match fs::read_link(&host) {
                        Ok(target) => {
                            let bytes = target.to_string_lossy().into_owned().into_bytes();
                            let n = bytes.len().min(cap);
                            let _ = self.cpu.mem.write_bytes(buf, &bytes[..n]);
                            self.set_bsd_ok(n as u64);
                            self.record_syscall(pc, num, "readlink", n as i64);
                        }
                        Err(_) => {
                            self.set_bsd_err(libc::EINVAL);
                            self.record_syscall(pc, num, "readlink", -libc::EINVAL as i64);
                        }
                    }
                } else {
                    self.set_bsd_err(libc::EFAULT);
                }
            }
            10 => {
                // unlink(path) — restricted to data_root
                if let Ok(raw) = self.cpu.mem.read_cstr(self.cpu.st.x[0], 4096) {
                    let guest = String::from_utf8_lossy(&raw).to_string();
                    let host = self.data_root.join(guest.trim_start_matches('/').trim_start_matches("private/"));
                    match fs::remove_file(&host) {
                        Ok(()) => {
                            self.set_bsd_ok(0);
                            self.record_syscall(pc, num, "unlink", 0);
                        }
                        Err(_) => {
                            self.set_bsd_err(libc::ENOENT);
                            self.record_syscall(pc, num, "unlink", -libc::ENOENT as i64);
                        }
                    }
                } else {
                    self.set_bsd_err(libc::EFAULT);
                }
            }
            20 => {
                let pid = self.mach.pid as u64;
                self.set_bsd_ok(pid);
                self.record_syscall(pc, num, "getpid", pid as i64);
            }
            24 | 25 => {
                // getuid / geteuid -> mobile (501)
                self.set_bsd_ok(501);
                self.record_syscall(pc, num, "getuid", 501);
            }
            39 => {
                self.set_bsd_ok(1);
                self.record_syscall(pc, num, "getppid", 1);
            }
            43 | 47 => {
                self.set_bsd_ok(501);
                self.record_syscall(pc, num, "getgid", 501);
            }
            73 => {
                // munmap
                let addr = self.cpu.st.x[0];
                let len = self.cpu.st.x[1];
                self.cpu.mem.unmap(addr, len);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "munmap", 0);
            }
            74 => {
                // mprotect
                let addr = self.cpu.st.x[0];
                let len = self.cpu.st.x[1];
                let prot = Self::bsd_prot(self.cpu.st.x[2] as u32);
                self.cpu.mem.protect(addr, len, prot);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "mprotect", 0);
            }
            75 => {
                // madvise
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "madvise", 0);
            }
            92 | 406 => {
                // fcntl / fcntl_nocancel
                let cmd = self.cpu.st.x[1] as i32;
                if cmd == libc::F_GETPATH {
                    let fd = self.cpu.st.x[0] as i32;
                    let out = self.cpu.st.x[2];
                    if let Some(path) = self.fds.get(&fd).map(|f| match f {
                        OpenFd::File(_, g) | OpenFd::Dir(_, g) => g.clone(),
                    }) {
                        let mut b = path.into_bytes();
                        b.push(0);
                        let _ = self.cpu.mem.write_bytes(out, &b);
                    }
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "fcntl", 0);
            }
            116 => {
                // gettimeofday(tp, tzp)
                let tp = self.cpu.st.x[0];
                let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
                let secs = dur.as_secs();
                let usecs = dur.subsec_micros();
                if tp != 0 {
                    let _ = self.cpu.mem.write64(tp, secs);
                    let _ = self.cpu.mem.write32(tp + 8, usecs);
                    self.set_bsd_ok(0);
                } else {
                    self.set_bsd_ok(secs);
                    self.cpu.st.x[1] = usecs as u64;
                }
                self.record_syscall(pc, num, "gettimeofday", 0);
            }
            121 | 412 => {
                // writev / writev_nocancel(fd, iov, iovcnt)
                let fd = self.cpu.st.x[0] as i32;
                let iov_ptr = self.cpu.st.x[1];
                let iovcnt = (self.cpu.st.x[2] as usize).min(64);
                let mut total = 0usize;
                for i in 0..iovcnt {
                    let base = self.cpu.mem.read64(iov_ptr + (i as u64) * 16).unwrap_or(0);
                    let len = (self.cpu.mem.read64(iov_ptr + (i as u64) * 16 + 8).unwrap_or(0) as usize).min(1024 * 1024);
                    if len == 0 {
                        continue;
                    }
                    let mut tmp = vec![0u8; len];
                    if self.cpu.mem.read_bytes(base, &mut tmp).is_ok() {
                        match fd {
                            1 => self.stdout.extend_from_slice(&tmp),
                            2 => self.stderr.extend_from_slice(&tmp),
                            _ => {
                                if let Some(OpenFd::File(f, _)) = self.fds.get_mut(&fd) {
                                    let _ = f.write_all(&tmp);
                                }
                            }
                        }
                        total += len;
                    }
                }
                self.set_bsd_ok(total as u64);
                self.record_syscall(pc, num, "writev", total as i64);
            }
            128 => {
                // rename(old, new) — restricted to data_root
                let old_r = self.cpu.mem.read_cstr(self.cpu.st.x[0], 4096);
                let new_r = self.cpu.mem.read_cstr(self.cpu.st.x[1], 4096);
                if let (Ok(o), Ok(n)) = (old_r, new_r) {
                    let oh = self.data_root.join(String::from_utf8_lossy(&o).trim_start_matches('/').trim_start_matches("private/"));
                    let nh = self.data_root.join(String::from_utf8_lossy(&n).trim_start_matches('/').trim_start_matches("private/"));
                    if let Some(p) = nh.parent() {
                        let _ = fs::create_dir_all(p);
                    }
                    match fs::rename(&oh, &nh) {
                        Ok(()) => {
                            self.set_bsd_ok(0);
                            self.record_syscall(pc, num, "rename", 0);
                        }
                        Err(_) => {
                            self.set_bsd_err(libc::ENOENT);
                            self.record_syscall(pc, num, "rename", -libc::ENOENT as i64);
                        }
                    }
                } else {
                    self.set_bsd_err(libc::EFAULT);
                }
            }
            136 => {
                // mkdir(path, mode) — restricted to data_root
                if let Ok(raw) = self.cpu.mem.read_cstr(self.cpu.st.x[0], 4096) {
                    let guest = String::from_utf8_lossy(&raw).to_string();
                    let host = self.data_root.join(guest.trim_start_matches('/').trim_start_matches("private/"));
                    match fs::create_dir_all(&host) {
                        Ok(()) => {
                            self.set_bsd_ok(0);
                            self.record_syscall(pc, num, "mkdir", 0);
                        }
                        Err(_) => {
                            self.set_bsd_err(libc::EIO);
                            self.record_syscall(pc, num, "mkdir", -libc::EIO as i64);
                        }
                    }
                } else {
                    self.set_bsd_err(libc::EFAULT);
                }
            }
            153 | 414 => {
                // pread(fd, buf, count, offset)
                let fd = self.cpu.st.x[0] as i32;
                let buf_addr = self.cpu.st.x[1];
                let count = (self.cpu.st.x[2] as usize).min(16 * 1024 * 1024);
                let offset = self.cpu.st.x[3];
                let mut tmp = vec![0u8; count];
                let res = match self.fds.get_mut(&fd) {
                    Some(OpenFd::File(file, _)) => {
                        let cur = file.stream_position().unwrap_or(0);
                        let r = file
                            .seek(SeekFrom::Start(offset))
                            .and_then(|_| file.read(&mut tmp));
                        let _ = file.seek(SeekFrom::Start(cur));
                        r.map_err(|_| libc::EIO)
                    }
                    _ => Err(libc::EBADF),
                };
                match res {
                    Ok(n) => {
                        let _ = self.cpu.mem.write_bytes(buf_addr, &tmp[..n]);
                        self.set_bsd_ok(n as u64);
                        self.record_syscall(pc, num, "pread", n as i64);
                    }
                    Err(e) => {
                        self.set_bsd_err(e);
                        self.record_syscall(pc, num, "pread", -e as i64);
                    }
                }
            }
            177 | 178 | 179 | 180 => {
                // kdebug_typefilter / kdebug_trace_string / kdebug_trace64 / kdebug_trace
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "kdebug_trace", 0);
            }
            191 | 192 => {
                // pathconf / fpathconf
                self.set_bsd_ok(1024);
                self.record_syscall(pc, num, "pathconf", 1024);
            }
            194 => {
                // getrlimit(resource, rlp)
                let rlp = self.cpu.st.x[1];
                if rlp != 0 {
                    let _ = self.cpu.mem.write64(rlp, 10240);
                    let _ = self.cpu.mem.write64(rlp + 8, 10240);
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "getrlimit", 0);
            }
            195 => {
                // setrlimit
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "setrlimit", 0);
            }
            197 => {
                // mmap(addr, len, prot, flags, fd, offset)
                let hint = self.cpu.st.x[0];
                let len = self.cpu.st.x[1];
                let prot = Self::bsd_prot(self.cpu.st.x[2] as u32);
                let flags = self.cpu.st.x[3] as i32;
                let fd = self.cpu.st.x[4] as i32;
                let offset = self.cpu.st.x[5];
                let fixed = (flags & libc::MAP_FIXED) != 0;
                match self.alloc_vm_aligned(hint, len, 0, prot, fixed) {
                    Ok(addr) => {
                        if flags & libc::MAP_ANON == 0 && fd >= 3 {
                            if let Some(OpenFd::File(file, _)) = self.fds.get_mut(&fd) {
                                let cur = file.stream_position().unwrap_or(0);
                                let mut buf = vec![0u8; (len as usize).min(64 * 1024 * 1024)];
                                if file.seek(SeekFrom::Start(offset)).is_ok() {
                                    if let Ok(n) = file.read(&mut buf) {
                                        let _ = self.cpu.mem.write_raw(addr, &buf[..n]);
                                    }
                                }
                                let _ = file.seek(SeekFrom::Start(cur));
                            }
                        }
                        self.set_bsd_ok(addr);
                        self.record_syscall(pc, num, "mmap", addr as i64);
                    }
                    Err(e) => {
                        self.set_bsd_err(e);
                        self.record_syscall(pc, num, "mmap", -e as i64);
                    }
                }
            }
            199 => {
                // lseek
                let fd = self.cpu.st.x[0] as i32;
                let off = self.cpu.st.x[1] as i64;
                let whence = self.cpu.st.x[2] as i32;
                let seek_from = match whence {
                    0 => SeekFrom::Start(off as u64),
                    1 => SeekFrom::Current(off),
                    2 => SeekFrom::End(off),
                    _ => {
                        self.set_bsd_err(libc::EINVAL);
                        return;
                    }
                };
                match self.fds.get_mut(&fd) {
                    Some(OpenFd::File(file, _)) => match file.seek(seek_from) {
                        Ok(pos) => {
                            self.set_bsd_ok(pos);
                            self.record_syscall(pc, num, "lseek", pos as i64);
                        }
                        Err(_) => {
                            self.set_bsd_err(libc::EIO);
                            self.record_syscall(pc, num, "lseek", -libc::EIO as i64);
                        }
                    },
                    _ => self.set_bsd_err(libc::EBADF),
                }
            }
            201 => {
                // ftruncate(fd, len)
                let fd = self.cpu.st.x[0] as i32;
                let len = self.cpu.st.x[1];
                match self.fds.get_mut(&fd) {
                    Some(OpenFd::File(file, _)) => match file.set_len(len) {
                        Ok(()) => {
                            self.set_bsd_ok(0);
                            self.record_syscall(pc, num, "ftruncate", 0);
                        }
                        Err(_) => {
                            self.set_bsd_err(libc::EIO);
                            self.record_syscall(pc, num, "ftruncate", -libc::EIO as i64);
                        }
                    },
                    _ => self.set_bsd_err(libc::EBADF),
                }
            }
            202 => {
                // sysctl(name_ptr, namelen, oldp, oldlenp, newp, newlen)
                let name_ptr = self.cpu.st.x[0];
                let namelen = (self.cpu.st.x[1] as usize).min(16);
                let oldp = self.cpu.st.x[2];
                let oldlenp = self.cpu.st.x[3];
                let mut mib = Vec::with_capacity(namelen);
                for i in 0..namelen {
                    if let Ok(v) = self.cpu.mem.read32(name_ptr + (i as u64) * 4) {
                        mib.push(v);
                    }
                }
                // Handle sysctl name->MIB lookup [0, 3]
                if mib == [0, 3] {
                    let newp = self.cpu.st.x[4];
                    if let Ok(raw) = self.cpu.mem.read_cstr(newp, 256) {
                        let name = String::from_utf8_lossy(&raw).to_string();
                        if let Some(mapped) = Self::name_to_mib(&name) {
                            let bytes: Vec<u8> = mapped.iter().flat_map(|v| v.to_le_bytes()).collect();
                            self.write_sysctl_output(oldp, oldlenp, &bytes);
                            self.set_bsd_ok(0);
                            self.record_syscall(pc, num, "sysctl(name2oid)", 0);
                            return;
                        }
                    }
                    self.set_bsd_err(libc::ENOENT);
                    self.record_syscall(pc, num, "sysctl(name2oid)", -libc::ENOENT as i64);
                    return;
                }
                if let Some(val) = self.persona.sysctl_by_mib(&mib) {
                    let bytes = val.to_bytes();
                    self.write_sysctl_output(oldp, oldlenp, &bytes);
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "sysctl", 0);
                } else {
                    self.set_bsd_err(libc::ENOENT);
                    self.record_syscall(pc, num, "sysctl", -libc::ENOENT as i64);
                }
            }
            234 | 235 => {
                // getxattr / fgetxattr -> ENOATTR (93)
                self.set_bsd_err(93);
                self.record_syscall(pc, num, "getxattr", -93);
            }
            266 => {
                // shm_open(name, oflag, mode)
                let name_ptr = self.cpu.st.x[0];
                let oflag = self.cpu.st.x[1] as i32;
                let Ok(raw) = self.cpu.mem.read_cstr(name_ptr, 256) else {
                    self.set_bsd_err(libc::EFAULT);
                    return;
                };
                let safe = String::from_utf8_lossy(&raw)
                    .trim_start_matches('/')
                    .replace('/', "_");
                let shm_dir = self.data_root.join("tmp/shm");
                let _ = fs::create_dir_all(&shm_dir);
                let host = shm_dir.join(if safe.is_empty() { "default" } else { &safe });
                let create = (oflag & libc::O_CREAT) != 0;
                let res = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(create)
                    .open(&host);
                match res {
                    Ok(f) => {
                        let fd = self.next_fd;
                        self.next_fd += 1;
                        self.fds.insert(fd, OpenFd::File(f, host.to_string_lossy().into_owned()));
                        self.set_bsd_ok(fd as u64);
                        self.record_syscall(pc, num, "shm_open", fd as i64);
                    }
                    Err(_) => {
                        self.set_bsd_err(libc::ENOENT);
                        self.record_syscall(pc, num, "shm_open", -libc::ENOENT as i64);
                    }
                }
            }
            267 => {
                // shm_unlink
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "shm_unlink", 0);
            }
            274 => {
                // sysctlbyname(name_ptr, namelen, oldp, oldlenp, newp, newlen)
                let name_ptr = self.cpu.st.x[0];
                let oldp = self.cpu.st.x[2];
                let oldlenp = self.cpu.st.x[3];
                let raw = match self.cpu.mem.read_cstr(name_ptr, 256) {
                    Ok(v) => v,
                    Err(_) => {
                        self.set_bsd_err(libc::EFAULT);
                        return;
                    }
                };
                let name = String::from_utf8_lossy(&raw).to_string();
                if let Some(val) = self.persona.sysctl_by_name(&name) {
                    let bytes = val.to_bytes();
                    self.write_sysctl_output(oldp, oldlenp, &bytes);
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "sysctlbyname", 0);
                } else {
                    self.set_bsd_err(libc::ENOENT);
                    self.record_syscall(pc, num, "sysctlbyname", -libc::ENOENT as i64);
                }
            }
            286 => {
                // gettid (per-thread uid/gid): ESRCH when thread has no override
                self.set_bsd_err(libc::ESRCH);
                self.record_syscall(pc, num, "gettid", -libc::ESRCH as i64);
            }
            294 => {
                // shared_region_check_np(uint64_t *start_address)
                let out_ptr = self.cpu.st.x[0];
                if let Some(base) = self.shared_cache.as_ref().map(|c| c.base_address) {
                    if self.cpu.mem.write64(out_ptr, base).is_ok() {
                        self.set_bsd_ok(0);
                        self.record_syscall(pc, num, "shared_region_check_np", base as i64);
                        return;
                    }
                }
                self.set_bsd_err(libc::EINVAL);
                self.record_syscall(pc, num, "shared_region_check_np", -libc::EINVAL as i64);
            }
            301 => {
                // __psynch_mutexwait(mutex, mgen, ugen, tid, flags)
                // Only called when userspace fast-path CAS saw the mutex already held.
                // Block until the holder calls __psynch_mutexdrop (unless no other thread can run).
                let mutex = self.cpu.st.x[0];
                let mgen = self.cpu.st.x[1] as u32;
                let cur = self.scheduler.current;
                let other_live = self.scheduler.threads.iter().enumerate().any(|(i, t)| {
                    i != cur && !matches!(t.wait, ThreadWait::Terminated | ThreadWait::WorkqIdle)
                });
                if other_live {
                    self.scheduler.threads[cur].wait = ThreadWait::PsynchMutex { addr: mutex };
                    self.record_syscall(pc, num, "psynch_mutexwait(block)", mutex as i64);
                    return;
                }
                self.set_bsd_ok((mgen & !0xff) as u64);
                self.record_syscall(pc, num, "psynch_mutexwait", 0);
            }
            302 => {
                // __psynch_mutexdrop(mutex, mgen, ugen, tid, flags)
                let mutex = self.cpu.st.x[0];
                self.scheduler.mutex_owners.remove(&mutex);
                self.scheduler.wake_psynch_mutex(mutex);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "psynch_mutexdrop", 0);
            }
            303 => {
                // __psynch_cvbroad
                let cond = self.cpu.st.x[0];
                self.scheduler.wake_psynch_cv(cond, true);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "psynch_cvbroad", 0);
            }
            304 => {
                // __psynch_cvsignal
                let cond = self.cpu.st.x[0];
                self.scheduler.wake_psynch_cv(cond, false);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "psynch_cvsignal", 0);
            }
            305 => {
                // __psynch_cvwait(cv, cvlsgen, cvugen, mutex, mugen, flags, sec, nsec)
                let cond = self.cpu.st.x[0];
                let mutex = self.cpu.st.x[3];
                let sec = self.cpu.st.x[6] as i64;
                let nsec = self.cpu.st.x[7] as i64;
                self.scheduler.mutex_owners.remove(&mutex);
                self.scheduler.wake_psynch_mutex(mutex);
                let deadline = if sec > 0 || nsec > 0 {
                    let ms = (sec.max(0) as u64).saturating_mul(1000) + (nsec.max(0) as u64) / 1_000_000;
                    Some(Instant::now() + Duration::from_millis(ms.min(5000)))
                } else {
                    None
                };
                let cur = self.scheduler.current;
                self.scheduler.threads[cur].wait = ThreadWait::PsynchCv {
                    cond_addr: cond,
                    mutex_addr: mutex,
                    deadline,
                };
                self.record_syscall(pc, num, "psynch_cvwait", cond as i64);
            }
            306 | 307 | 308 | 309 | 310 => {
                // __psynch_rw_rdlock / wrlock / unlock / downgrade / upgrade
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "psynch_rw", 0);
            }
            322 | 331 | 483 | 494 | 499 => {
                // iopolicysys / disable_threadsignal / csrctl / persona / work_interval_ctl
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "bsd_ok_stub", 0);
            }
            327 => {
                // issetugid
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "issetugid", 0);
            }
            328 => {
                // __pthread_kill(thread_port, sig)
                let sig = self.cpu.st.x[1] as i32;
                if sig == libc::SIGABRT {
                    self.exit_code = Some(-6);
                } else {
                    self.set_bsd_ok(0);
                }
                self.record_syscall(pc, num, "pthread_kill", sig as i64);
            }
            329 => {
                // __pthread_sigmask(how, set, oset)
                let oset = self.cpu.st.x[2];
                if oset != 0 {
                    let _ = self.cpu.mem.write32(oset, 0);
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "pthread_sigmask", 0);
            }
            334 | 423 => {
                // __semwait_signal(cond_sem, mutex_sem, timeout, relative, tv_sec, tv_nsec)
                let cond_sem = self.cpu.st.x[0] as u32;
                let mutex_sem = self.cpu.st.x[1] as u32;
                let has_timeout = self.cpu.st.x[2] != 0;
                let sec = self.cpu.st.x[4] as i64;
                let nsec = (self.cpu.st.x[5] as i32) as i64;
                if mutex_sem != 0 {
                    self.scheduler.signal_semaphore(mutex_sem, false);
                }
                if cond_sem != 0 {
                    let cnt = self.scheduler.semaphores.entry(cond_sem).or_insert(0);
                    if *cnt > 0 {
                        *cnt -= 1;
                        self.set_bsd_ok(0);
                        self.record_syscall(pc, num, "semwait_signal", 0);
                    } else {
                        let deadline = if has_timeout {
                            let us = (sec.max(0) as u64).saturating_mul(1_000_000)
                                + (nsec.max(0) as u64) / 1000;
                            Some(Instant::now() + Duration::from_micros(us.min(5_000_000)))
                        } else {
                            None
                        };
                        let cur = self.scheduler.current;
                        self.scheduler.threads[cur].wait = ThreadWait::Semaphore {
                            port: cond_sem,
                            deadline,
                            bsd_errno: true,
                        };
                        self.record_syscall(pc, num, "semwait_signal(block)", cond_sem as i64);
                    }
                } else if has_timeout && (sec > 0 || nsec > 0) {
                    let us = (sec.max(0) as u64).saturating_mul(1_000_000)
                        + (nsec.max(0) as u64) / 1000;
                    let cur = self.scheduler.current;
                    self.scheduler.threads[cur].wait = ThreadWait::SleepUntil(
                        Instant::now() + Duration::from_micros(us.min(200_000)),
                    );
                    self.record_syscall(pc, num, "semwait_signal(sleep)", us as i64);
                } else {
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "semwait_signal", 0);
                }
            }
            336 => {
                // proc_info(callnum, pid, flavor, arg, buffer, buffersize)
                let callnum = self.cpu.st.x[0] as u32;
                let pid = self.cpu.st.x[1] as u32;
                let flavor = self.cpu.st.x[2] as u32;
                let buf = self.cpu.st.x[4];
                let bufsz = (self.cpu.st.x[5] as usize).min(4096);
                if callnum == 2 && flavor == 11 && buf != 0 && bufsz > 0 {
                    // PROC_INFO_CALL_PIDINFO + PROC_PIDPATHINFO
                    let mut b = self.guest_exec_path.as_bytes().to_vec();
                    b.push(0);
                    let n = b.len().min(bufsz);
                    let _ = self.cpu.mem.write_bytes(buf, &b[..n]);
                    self.set_bsd_ok(n as u64);
                    self.record_syscall(pc, num, "proc_info(PIDPATH)", n as i64);
                } else if callnum == 2 && flavor == 17 && buf != 0 && bufsz >= 24 {
                    // PROC_INFO_CALL_PIDINFO + PROC_PIDUNIQIDENTIFIERINFO (64 bytes)
                    let mut out = vec![0u8; bufsz];
                    let eff_pid = if pid == 0 { self.mach.pid } else { pid } as u64;
                    out[0..8].copy_from_slice(&0x1567_7000_0000_0001u64.to_le_bytes());
                    out[8..16].copy_from_slice(&eff_pid.to_le_bytes());
                    out[16..24].copy_from_slice(&eff_pid.to_le_bytes()); // p_uniqueid
                    if bufsz >= 32 {
                        out[24..32].copy_from_slice(&1u64.to_le_bytes()); // p_puniqueid
                    }
                    let _ = self.cpu.mem.write_bytes(buf, &out);
                    self.set_bsd_ok(bufsz as u64);
                    self.record_syscall(pc, num, "proc_info(UNIQID)", bufsz as i64);
                } else if callnum == 2 && buf != 0 && bufsz > 0 {
                    let _ = self.cpu.mem.write_bytes(buf, &vec![0u8; bufsz]);
                    self.set_bsd_ok(bufsz as u64);
                    self.record_syscall(pc, num, "proc_info(PIDINFO)", bufsz as i64);
                } else {
                    if buf != 0 && bufsz > 0 {
                        let _ = self.cpu.mem.write_bytes(buf, &vec![0u8; bufsz]);
                    }
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "proc_info", 0);
                }
            }
            338 | 339 | 340 | 469 => {
                // stat64 / fstat64 / lstat64 / fstatat64
                let (stat_buf, meta) = if num == 339 {
                    let fd = self.cpu.st.x[0] as i32;
                    if (0..=2).contains(&fd) {
                        let mut st = [0u8; 144];
                        st[0..4].copy_from_slice(&1i32.to_le_bytes());
                        st[4..6].copy_from_slice(&0o020666u16.to_le_bytes()); // S_IFCHR
                        st[6..8].copy_from_slice(&1u16.to_le_bytes());
                        st[8..16].copy_from_slice(&((fd + 1) as u64).to_le_bytes());
                        st[112..116].copy_from_slice(&16384u32.to_le_bytes());
                        let _ = self.cpu.mem.write_bytes(self.cpu.st.x[1], &st);
                        self.set_bsd_ok(0);
                        self.record_syscall(pc, num, "fstat64(stdio)", 0);
                        return;
                    }
                    let m = match self.fds.get(&fd) {
                        Some(OpenFd::File(f, _)) => f.metadata().ok(),
                        Some(OpenFd::Dir(p, _)) => fs::metadata(p).ok(),
                        None => None,
                    };
                    (self.cpu.st.x[1], m)
                } else if num == 469 {
                    let m = self.cpu.mem.read_cstr(self.cpu.st.x[1], 4096).ok().and_then(|raw| {
                        let p = self.resolve_guest_path(&String::from_utf8_lossy(&raw));
                        fs::metadata(p).ok()
                    });
                    (self.cpu.st.x[2], m)
                } else {
                    let m = self.cpu.mem.read_cstr(self.cpu.st.x[0], 4096).ok().and_then(|raw| {
                        let p = self.resolve_guest_path(&String::from_utf8_lossy(&raw));
                        if num == 340 { fs::symlink_metadata(p).ok() } else { fs::metadata(p).ok() }
                    });
                    (self.cpu.st.x[1], m)
                };
                if let Some(m) = meta {
                    let mut st = [0u8; 144];
                    Self::write_stat64(&mut st, &m);
                    let _ = self.cpu.mem.write_bytes(stat_buf, &st);
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "stat64", 0);
                } else {
                    self.set_bsd_err(libc::ENOENT);
                    self.record_syscall(pc, num, "stat64", -libc::ENOENT as i64);
                }
            }
            344 => {
                // getdirentries64(fd, buf, bufsize, position_ptr)
                let fd = self.cpu.st.x[0] as i32;
                let buf = self.cpu.st.x[1];
                let bufsize = (self.cpu.st.x[2] as usize).min(65536);
                let pos_ptr = self.cpu.st.x[3];
                let start_idx = if pos_ptr != 0 {
                    self.cpu.mem.read64(pos_ptr).unwrap_or(0) as usize
                } else {
                    0
                };
                if let Some(OpenFd::Dir(host_dir, _)) = self.fds.get(&fd) {
                    let mut names: Vec<(u64, u8, String)> = Vec::new();
                    names.push((1, 4, ".".to_string()));
                    names.push((1, 4, "..".to_string()));
                    if let Ok(rd) = fs::read_dir(host_dir) {
                        for entry in rd.flatten() {
                            let ino = entry.metadata().map(|m| m.ino()).unwrap_or(2);
                            let dtype = entry
                                .file_type()
                                .map(|ft| if ft.is_dir() { 4 } else if ft.is_symlink() { 10 } else { 8 })
                                .unwrap_or(8);
                            names.push((ino, dtype, entry.file_name().to_string_lossy().into_owned()));
                        }
                    }
                    let mut out = Vec::new();
                    let mut idx = start_idx;
                    while idx < names.len() {
                        let (ino, dtype, ref name) = names[idx];
                        let nb = name.as_bytes();
                        let namlen = nb.len().min(255);
                        let reclen = ((21 + namlen + 1 + 7) & !7) as u16;
                        if out.len() + (reclen as usize) > bufsize {
                            break;
                        }
                        let base = out.len();
                        out.resize(base + reclen as usize, 0);
                        out[base..base + 8].copy_from_slice(&ino.to_le_bytes());
                        out[base + 8..base + 16].copy_from_slice(&((idx + 1) as u64).to_le_bytes());
                        out[base + 16..base + 18].copy_from_slice(&reclen.to_le_bytes());
                        out[base + 18..base + 20].copy_from_slice(&(namlen as u16).to_le_bytes());
                        out[base + 20] = dtype;
                        out[base + 21..base + 21 + namlen].copy_from_slice(&nb[..namlen]);
                        idx += 1;
                    }
                    if !out.is_empty() {
                        let _ = self.cpu.mem.write_bytes(buf, &out);
                    }
                    if pos_ptr != 0 {
                        let _ = self.cpu.mem.write64(pos_ptr, idx as u64);
                    }
                    self.set_bsd_ok(out.len() as u64);
                    self.record_syscall(pc, num, "getdirentries64", out.len() as i64);
                } else {
                    self.set_bsd_err(libc::EBADF);
                    self.record_syscall(pc, num, "getdirentries64", -libc::EBADF as i64);
                }
            }
            345 | 346 => {
                // statfs64(path, buf) / fstatfs64(fd, buf)
                let buf = self.cpu.st.x[1];
                let st = Self::build_statfs64();
                let _ = self.cpu.mem.write_bytes(buf, &st);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "statfs64", 0);
            }
            347 => {
                // getfsstat64(buf, bufsize, flags)
                let buf = self.cpu.st.x[0];
                let bufsize = self.cpu.st.x[1] as usize;
                if buf != 0 && bufsize >= 2168 {
                    let st = Self::build_statfs64();
                    let _ = self.cpu.mem.write_bytes(buf, &st);
                }
                self.set_bsd_ok(1);
                self.record_syscall(pc, num, "getfsstat64", 1);
            }
            360 => {
                // bsdthread_create(func, func_arg, stack, pthread, flags)
                let func = self.cpu.st.x[0];
                let arg = self.cpu.st.x[1];
                let stack_arg = self.cpu.st.x[2];
                let pthread_arg = self.cpu.st.x[3];
                let flags = self.cpu.st.x[4] as u32;
                let custom_stack = (flags & 0x0100_0000) != 0;
                let stack_size = if custom_stack {
                    512 * 1024
                } else {
                    stack_arg.clamp(64 * 1024, 4 * 1024 * 1024)
                };
                let pthsize = self.scheduler.bsdthread.pthsize.max(16384);
                let (pthread_addr, stack_base, sp, owned_alloc) = if custom_stack && pthread_arg != 0 {
                    (pthread_arg, stack_arg.saturating_sub(stack_size), stack_arg & !15, None)
                } else {
                    let total = PAGE_SIZE as u64 + stack_size + pthsize;
                    match self.alloc_vm_aligned(0, total, 0, PROT_R | PROT_W, false) {
                        Ok(base) => {
                            let st_top = (base + PAGE_SIZE as u64 + stack_size) & !15;
                            (st_top, base, st_top, Some((base, total)))
                        }
                        Err(e) => {
                            self.set_bsd_err(e);
                            self.record_syscall(pc, num, "bsdthread_create", -e as i64);
                            return;
                        }
                    }
                };
                let tport = self.mach.alloc_port();
                // Populate _PTHREAD_STRUCT_SIG, TSD slot 0 (pthread_self), and slot 1 (mach_thread_self).
                let _ = self.cpu.mem.write64(pthread_addr, 0x5448_5244);
                let _ = self.cpu.mem.write64(pthread_addr + 0xf0, pthread_addr);
                let _ = self.cpu.mem.write64(pthread_addr + 0xf8, tport as u64);
                let mut st = State::new();
                st.pc = self.scheduler.bsdthread.threadstart;
                st.sp = sp;
                st.x[0] = pthread_addr;
                st.x[1] = tport as u64;
                st.x[2] = func;
                st.x[3] = arg;
                st.x[4] = stack_size;
                st.x[5] = flags as u64;
                st.tpidrro_el0 = pthread_addr + 0xf0;
                st.tpidr_el0 = pthread_addr + 0xf0;
                let tid = self.scheduler.spawn_thread_with_alloc(
                    st,
                    tport,
                    stack_base,
                    stack_size,
                    owned_alloc,
                    false,
                    None,
                );
                self.set_bsd_ok(pthread_addr);
                self.record_syscall(pc, num, "bsdthread_create", tid as i64);
            }
            361 => {
                // bsdthread_terminate(stackaddr, freesize, port, sem)
                // For workq threads, libsystem_pthread already ran _pthread_tsd_cleanup and unlinked
                // __pthread_head, so we can safely unmap the entire owned_alloc (including guard page
                // and any inline scratch). For joinable pthreads (freesize == 0), preserve pthread_t
                // until pthread_join reads exit_value and calls munmap.
                let cur = self.scheduler.current;
                let stackaddr = self.cpu.st.x[0];
                let freesize = self.cpu.st.x[1];
                let sem = self.cpu.st.x[3] as u32;
                let is_workq = self.scheduler.threads[cur].is_workq;
                self.scheduler.threads[cur].wait = ThreadWait::Terminated;
                self.scheduler.threads[cur].workloop_kq = None;
                let tport = self.scheduler.threads[cur].mach_port;
                if is_workq {
                    if let Some((alloc_base, alloc_size)) = self.scheduler.threads[cur].owned_alloc.take() {
                        self.cpu.mem.unmap(alloc_base, alloc_size);
                    }
                    if stackaddr >= MMAP_START && freesize > 0 {
                        self.cpu.mem.unmap(stackaddr, freesize);
                    }
                } else {
                    self.scheduler.threads[cur].owned_alloc = None;
                    if stackaddr >= MMAP_START && freesize > 0 {
                        self.cpu.mem.unmap(stackaddr, freesize);
                    }
                }
                self.mach.release_port(tport);
                if sem != 0 {
                    self.scheduler.signal_semaphore(sem, false);
                }
                self.record_syscall(pc, num, "bsdthread_terminate", cur as i64);
            }
            362 => {
                // kqueue()
                let fd = self.scheduler.next_kq_fd;
                self.scheduler.next_kq_fd += 1;
                self.scheduler.kqueues.insert(fd as u64, KqueueState::default());
                self.set_bsd_ok(fd as u64);
                self.record_syscall(pc, num, "kqueue", fd as i64);
            }
            363 | 369 | 374 | 375 => {
                // kevent / kevent64 / kevent_qos / kevent_id
                let mode = match num {
                    363 => KeventMode::Standard,
                    369 => KeventMode::Kevent64,
                    _ => KeventMode::KeventQos,
                };
                let kq_id: u64 = if num == 375 {
                    self.cpu.st.x[0] // full 64-bit kqueue_id_t (dispatch_workloop_t pointer!)
                } else {
                    (self.cpu.st.x[0] as i32) as i64 as u64
                };
                let changelist = self.cpu.st.x[1];
                let nchanges = (self.cpu.st.x[2] as usize).min(64);
                let eventlist = self.cpu.st.x[3];
                let nevents = (self.cpu.st.x[4] as usize).min(64);
                let elem_size = match mode {
                    KeventMode::Standard => 32usize,
                    KeventMode::Kevent64 => 48usize,
                    KeventMode::KeventQos => 72usize, // sizeof(struct kevent_qos_s) == 0x48
                };
                let now = Instant::now();
                let mut changes = Vec::with_capacity(nchanges);
                let mut raw_changes: Vec<[u8; 72]> = Vec::new();
                for i in 0..nchanges {
                    let mut buf = vec![0u8; elem_size];
                    if self.cpu.mem.read_bytes(changelist + (i * elem_size) as u64, &mut buf).is_ok() {
                        if elem_size == 72 {
                            let mut raw = [0u8; 72];
                            raw.copy_from_slice(&buf);
                            raw_changes.push(raw);
                        }
                        let ident = u64::from_le_bytes(buf[0..8].try_into().unwrap());
                        let filter = i16::from_le_bytes(buf[8..10].try_into().unwrap());
                        let flags = u16::from_le_bytes(buf[10..12].try_into().unwrap());
                        let (qos, fflags, xflags, data, udata, ext) = if mode == KeventMode::KeventQos {
                            let qos = i32::from_le_bytes(buf[12..16].try_into().unwrap());
                            let udata = u64::from_le_bytes(buf[16..24].try_into().unwrap());
                            let fflags = u32::from_le_bytes(buf[24..28].try_into().unwrap());
                            let xflags = u32::from_le_bytes(buf[28..32].try_into().unwrap());
                            let data = i64::from_le_bytes(buf[32..40].try_into().unwrap());
                            let ext = [
                                u64::from_le_bytes(buf[40..48].try_into().unwrap()),
                                u64::from_le_bytes(buf[48..56].try_into().unwrap()),
                                u64::from_le_bytes(buf[56..64].try_into().unwrap()),
                                u64::from_le_bytes(buf[64..72].try_into().unwrap()),
                            ];
                            (qos, fflags, xflags, data, udata, ext)
                        } else {
                            let fflags = u32::from_le_bytes(buf[12..16].try_into().unwrap());
                            let data = i64::from_le_bytes(buf[16..24].try_into().unwrap());
                            let udata = u64::from_le_bytes(buf[24..32].try_into().unwrap());
                            let mut ext = [0u64; 4];
                            if elem_size >= 48 {
                                ext[0] = u64::from_le_bytes(buf[32..40].try_into().unwrap());
                                ext[1] = u64::from_le_bytes(buf[40..48].try_into().unwrap());
                            }
                            (0, fflags, 0, data, udata, ext)
                        };
                        changes.push((ident, filter, flags, qos, fflags, xflags, data, udata, ext));
                    }
                }
                // Handle EVFILT_WORKLOOP (-17) thread requests on kevent_id (375):
                // Only spawn when NOTE_WL_THREAD_REQUEST (fflags bit 0) is set and not EV_DELETE/EV_DISABLE.
                let mut wl_events_to_spawn: Vec<[u8; 72]> = Vec::new();
                if num == 375 && self.scheduler.bsdthread.wqthread != 0 {
                    for (idx, (_, filter, flags, _, fflags, _, _, _, _)) in changes.iter().enumerate() {
                        if *filter == -17
                            && (*flags & 0x0001) != 0
                            && (*flags & 0x0002) == 0
                            && (*flags & 0x0008) == 0
                            && (*fflags & 0x0000_0001) != 0
                        {
                            if let Some(raw) = raw_changes.get(idx) {
                                let mut out = *raw;
                                let out_flags = flags & !(0x0001 | 0x0008 | 0x0200);
                                out[10..12].copy_from_slice(&out_flags.to_le_bytes());
                                wl_events_to_spawn.push(out);
                            }
                        }
                    }
                }
                let kq = self.scheduler.kqueues.entry(kq_id).or_default();
                for (ident, filter, flags, qos, fflags, xflags, data, udata, ext) in changes {
                    if (flags & 0x0002) != 0 {
                        // EV_DELETE
                        kq.events.retain(|e| !(e.ident == ident && e.filter == filter));
                        continue;
                    }
                    let triggered = filter == -10 && (fflags & 0x0400_0000) != 0; // EVFILT_USER + NOTE_TRIGGER
                    let timer_deadline = if filter == -7 {
                        let ms = (data.max(1) as u64).min(10_000);
                        Some(now + Duration::from_millis(ms))
                    } else {
                        None
                    };
                    if let Some(existing) = kq.events.iter_mut().find(|e| e.ident == ident && e.filter == filter) {
                        existing.flags = if (flags & 0x0004) != 0 { flags & !0x0008 } else { flags };
                        existing.qos = qos;
                        existing.fflags = fflags;
                        existing.xflags = xflags;
                        existing.data = data;
                        existing.udata = udata;
                        existing.ext = ext;
                        if triggered {
                            existing.triggered = true;
                        }
                        if timer_deadline.is_some() {
                            existing.timer_deadline = timer_deadline;
                        }
                    } else if (flags & 0x0001) != 0 {
                        // EV_ADD
                        kq.events.push(KeventEntry {
                            ident,
                            filter,
                            flags,
                            qos,
                            fflags,
                            xflags,
                            data,
                            udata,
                            ext,
                            triggered,
                            timer_deadline,
                        });
                    }
                }
                for raw_ev in wl_events_to_spawn {
                    self.spawn_workloop_event_thread(kq_id, &raw_ev);
                }
                if nevents == 0 {
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "kevent(update)", 0);
                } else {
                    let ready = self.collect_ready_kevents(kq_id, nevents, now);
                    if !ready.is_empty() {
                        let n = self.write_kevents_to_guest(eventlist, &ready, mode);
                        self.set_bsd_ok(n as u64);
                        self.record_syscall(pc, num, "kevent", n as i64);
                    } else {
                        self.set_bsd_ok(0);
                        self.record_syscall(pc, num, "kevent(empty)", 0);
                    }
                }
            }
            366 => {
                // bsdthread_register(threadstart, wqthread, pthsize, dummy, targetconc_ptr, dispatchqueue_offset)
                self.scheduler.bsdthread.threadstart = self.cpu.st.x[0];
                self.scheduler.bsdthread.wqthread = self.cpu.st.x[1];
                self.scheduler.bsdthread.pthsize = self.cpu.st.x[2];
                self.scheduler.bsdthread.targetconc_ptr = self.cpu.st.x[4];
                self.scheduler.bsdthread.dispatchqueue_offset = self.cpu.st.x[5];
                self.scheduler.bsdthread.registered = true;
                self.set_bsd_ok(0x4000_00ff);
                self.record_syscall(pc, num, "bsdthread_register", 0x4000_00ff);
            }
            367 => {
                // workq_open()
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "workq_open", 0);
            }
            368 => {
                // workq_kernreturn(options, item, affinity, prio)
                let options = self.cpu.st.x[0] as u32;
                let item = self.cpu.st.x[1];
                let affinity = self.cpu.st.x[2];
                let prio = self.cpu.st.x[3] as u32;
                const WQOPS_QUEUE_REQTHREADS: u32 = 0x08;
                const WQOPS_QUEUE_REQTHREADS2: u32 = 0x20;
                const WQOPS_THREAD_RETURN: u32 = 0x04;
                if std::env::var_os("IP8_TRACE_WQ").is_some() {
                    eprintln!(
                        "[wq] pc={pc:#x} opt={options:#x} item={item:#x} aff={affinity:#x} prio={prio:#x} tid={}",
                        self.scheduler.current_tid()
                    );
                }
                if matches!(options, WQOPS_QUEUE_REQTHREADS | WQOPS_QUEUE_REQTHREADS2)
                    && self.scheduler.bsdthread.wqthread != 0
                {
                    let count = (if options == WQOPS_QUEUE_REQTHREADS2 { affinity } else { item.max(affinity) } as usize).min(32);
                    // _pthread_wqthread hashes (flags & 0xffff) via ((w - 5) ror 2) <= 7
                    // into qos_class_t values {0x05, 0x09, 0x11, 0x15, 0x19, 0x21}.
                    let qos_class: u32 = match prio & 0xffff {
                        0x05 | 0x09 | 0x11 | 0x15 | 0x19 | 0x21 => prio & 0xffff,
                        _ => {
                            let bits = (prio >> 8) & 0x3f;
                            if bits & 0x20 != 0 {
                                0x21 // QOS_CLASS_USER_INTERACTIVE
                            } else if bits & 0x10 != 0 {
                                0x19 // QOS_CLASS_USER_INITIATED
                            } else if bits & 0x08 != 0 {
                                0x15 // QOS_CLASS_DEFAULT
                            } else if bits & 0x04 != 0 {
                                0x11 // QOS_CLASS_UTILITY
                            } else if bits & 0x02 != 0 {
                                0x09 // QOS_CLASS_BACKGROUND
                            } else if bits & 0x01 != 0 {
                                0x05 // QOS_CLASS_MAINTENANCE
                            } else {
                                0x15 // QOS_CLASS_DEFAULT
                            }
                        }
                    };
                    let overcommit = if (prio & 0x8000_0000) != 0 { 0x0001_0000 } else { 0 };
                    let active_wq = self
                        .scheduler
                        .threads
                        .iter()
                        .filter(|t| {
                            t.is_workq && !matches!(t.wait, ThreadWait::Terminated | ThreadWait::WorkqIdle)
                        })
                        .count();
                    if active_wq < 64 {
                        for _ in 0..count {
                            let stack_size: u64 = 512 * 1024;
                            let pthsize = self.scheduler.bsdthread.pthsize.max(16384);
                            let total = PAGE_SIZE as u64 + stack_size + pthsize;
                            if let Ok(base) = self.alloc_vm_aligned(0, total, 0, PROT_R | PROT_W, false) {
                                let st_top = (base + PAGE_SIZE as u64 + stack_size) & !15;
                                let tport = self.mach.alloc_port();
                                let _ = self.cpu.mem.write64(st_top, 0x5448_5244); // _PTHREAD_STRUCT_SIG
                                let _ = self.cpu.mem.write64(st_top + 0xf0, st_top);
                                let _ = self.cpu.mem.write64(st_top + 0xf8, tport as u64);
                                let mut st = State::new();
                                st.pc = self.scheduler.bsdthread.wqthread;
                                st.sp = st_top;
                                st.x[0] = st_top;
                                st.x[1] = tport as u64;
                                st.x[2] = base + PAGE_SIZE as u64; // bottom of stack
                                st.x[3] = 0; // keventlist
                                st.x[4] = 0x0004_0000 | overcommit | (qos_class as u64); // WQ_FLAG_THREAD_NEWSPI | qos_class
                                st.x[5] = 0;
                                st.tpidrro_el0 = st_top + 0xf0;
                                st.tpidr_el0 = st_top + 0xf0;
                                self.scheduler.spawn_thread_with_alloc(
                                    st,
                                    tport,
                                    base,
                                    stack_size,
                                    Some((base, total)),
                                    true,
                                    None,
                                );
                            }
                        }
                    }
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "workq_reqthreads", count as i64);
                } else if matches!(options, WQOPS_THREAD_RETURN | 0x40 | 0x100) {
                    let cur = self.scheduler.current;
                    if self.scheduler.threads[cur].is_workq {
                        if self.shared_cache.is_some() {
                            // Returning 0 to real libsystem_pthread runs _pthread_exit ->
                            // _pthread_tsd_cleanup (clearing wlh state), unlinks __pthread_head,
                            // and invokes bsdthread_terminate(361) to unmap. Clear DISPATCH_WLH_ANON
                            // (-1) if present so _dispatch_wlh_cleanup never treats -1 as a pointer.
                            let tsd_base = self.cpu.st.tpidrro_el0 & !7;
                            if tsd_base != 0 && self.cpu.mem.read64(tsd_base + 0xd8) == Ok(u64::MAX) {
                                let _ = self.cpu.mem.write64(tsd_base + 0xd8, 0);
                            }
                            self.set_bsd_ok(0);
                        } else {
                            // Standalone guest without libsystem_pthread: terminate and reclaim directly.
                            self.scheduler.threads[cur].wait = ThreadWait::Terminated;
                            self.scheduler.threads[cur].workloop_kq = None;
                            let tport = self.scheduler.threads[cur].mach_port;
                            if let Some((alloc_base, alloc_size)) = self.scheduler.threads[cur].owned_alloc.take() {
                                self.cpu.mem.unmap(alloc_base, alloc_size);
                            }
                            self.mach.release_port(tport);
                        }
                    } else {
                        self.set_bsd_ok(0);
                    }
                    self.record_syscall(pc, num, "workq_thread_return", options as i64);
                } else {
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "workq_kernreturn", options as i64);
                }
            }
            372 => {
                // thread_selfid
                let tid = self.scheduler.current_tid();
                self.set_bsd_ok(tid);
                self.record_syscall(pc, num, "thread_selfid", tid as i64);
            }
            478 => {
                // bsdthread_ctl
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "bsdthread_ctl", 0);
            }
            515 => {
                // ulock_wait(operation, addr, value, timeout_us)
                let addr = self.cpu.st.x[1];
                let expected = self.cpu.st.x[2] as u32;
                let timeout_us = self.cpu.st.x[3];
                let cur_val = self.cpu.mem.read32(addr).unwrap_or(0);
                if cur_val != expected {
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "ulock_wait(changed)", 0);
                } else {
                    let deadline = if timeout_us > 0 {
                        Some(Instant::now() + Duration::from_micros(timeout_us.min(200_000)))
                    } else {
                        Some(Instant::now() + Duration::from_millis(50))
                    };
                    let cur = self.scheduler.current;
                    self.scheduler.threads[cur].wait = ThreadWait::Ulock {
                        addr,
                        expected,
                        deadline,
                    };
                    self.record_syscall(pc, num, "ulock_wait(block)", addr as i64);
                }
            }
            516 => {
                // ulock_wake(operation, addr, wake_value)
                let op = self.cpu.st.x[0] as u32;
                let addr = self.cpu.st.x[1];
                let wake_all = (op & 0x0000_0100) != 0; // ULF_WAKE_ALL
                let woken = self.scheduler.wake_ulock(addr, wake_all);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "ulock_wake", woken as i64);
            }
            381 => {
                // __sandbox_ms -> 0 (allowed)
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "sandbox_ms", 0);
            }
            463 | 464 => {
                // openat / openat_nocancel(dirfd, path, flags, mode)
                let path_addr = self.cpu.st.x[1];
                let flags = self.cpu.st.x[2] as i32;
                let raw = match self.cpu.mem.read_cstr(path_addr, 4096) {
                    Ok(v) => v,
                    Err(_) => {
                        self.set_bsd_err(libc::EFAULT);
                        return;
                    }
                };
                let guest_path = String::from_utf8_lossy(&raw).to_string();
                let host_path = self.resolve_guest_path(&guest_path);
                if host_path.is_dir() {
                    let fd = self.next_fd;
                    self.next_fd += 1;
                    self.fds.insert(fd, OpenFd::Dir(host_path, guest_path));
                    self.set_bsd_ok(fd as u64);
                    self.record_syscall(pc, num, "openat(dir)", fd as i64);
                    return;
                }
                let mut opts = fs::OpenOptions::new();
                let acc = flags & 3;
                opts.read(acc == 0 || acc == 2);
                opts.write(acc == 1 || acc == 2);
                if flags & libc::O_CREAT != 0 {
                    opts.create(true);
                    if let Some(parent) = host_path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                }
                if flags & libc::O_TRUNC != 0 {
                    opts.truncate(true);
                }
                match opts.open(&host_path) {
                    Ok(file) => {
                        let fd = self.next_fd;
                        self.next_fd += 1;
                        self.fds.insert(fd, OpenFd::File(file, guest_path));
                        self.set_bsd_ok(fd as u64);
                        self.record_syscall(pc, num, "openat", fd as i64);
                    }
                    Err(_) => {
                        self.set_bsd_err(libc::ENOENT);
                        self.record_syscall(pc, num, "openat", -libc::ENOENT as i64);
                    }
                }
            }
            169 | 170 => {
                // csops / csops_audittoken
                let out = self.cpu.st.x[2];
                let sz = self.cpu.st.x[3];
                if out != 0 && sz >= 4 {
                    let _ = self.cpu.mem.write32(out, 0x0000_0003);
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "csops", 0);
            }
            438 => {
                // shared_region_map_and_slide_np
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "shared_region_map_and_slide_np", 0);
            }
            439 => {
                // kas_info
                let out = self.cpu.st.x[1];
                let len_ptr = self.cpu.st.x[2];
                if out != 0 {
                    let _ = self.cpu.mem.write64(out, 0);
                }
                if len_ptr != 0 {
                    let _ = self.cpu.mem.write64(len_ptr, 8);
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "kas_info", 0);
            }
            500 => {
                // getentropy(buf, len)
                let buf = self.cpu.st.x[0];
                let len = (self.cpu.st.x[1] as usize).min(256);
                let mut bytes = vec![0u8; len];
                let mut seed = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64
                    ^ self.cpu.executed;
                for b in &mut bytes {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *b = (seed >> 32) as u8;
                }
                let _ = self.cpu.mem.write_bytes(buf, &bytes);
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "getentropy", 0);
            }
            520 | 521 => {
                // terminate_with_payload / abort_with_payload
                self.exit_code = Some(-6);
                self.record_syscall(pc, num, "abort_with_payload", -6);
            }
            _ => {
                // Unimplemented BSD syscall: return ENOSYS safely and trace it
                self.set_bsd_err(libc::ENOSYS);
                self.record_syscall(pc, num, "bsd_enosys", -libc::ENOSYS as i64);
            }
        }
    }

    fn handle_mach_trap(&mut self, pc: u64, num: i64) {
        self.cpu.st.set_carry(false);
        match num {
            -3 | -4 => {
                // mach_absolute_time_kernel / mach_continuous_time_kernel
                let t = self.cpu.counter_ticks();
                self.cpu.st.x[0] = t;
                self.record_syscall(pc, num, "mach_absolute_time", t as i64);
            }
            -10 => {
                // _kernelrpc_mach_vm_allocate_trap(target, addr_ptr, size, flags)
                let addr_ptr = self.cpu.st.x[1];
                let size = self.cpu.st.x[2];
                let flags = self.cpu.st.x[3] as u32;
                let hint = self.cpu.mem.read64(addr_ptr).unwrap_or(0);
                let fixed = (flags & 1) == 0 && hint != 0;
                match self.alloc_vm_aligned(hint, size, 0, PROT_R | PROT_W, fixed) {
                    Ok(va) => {
                        let _ = self.cpu.mem.write64(addr_ptr, va);
                        self.cpu.st.x[0] = 0;
                        self.record_syscall(pc, num, "mach_vm_allocate", va as i64);
                    }
                    Err(_) => {
                        self.cpu.st.x[0] = 3; // KERN_NO_SPACE
                        self.record_syscall(pc, num, "mach_vm_allocate", 3);
                    }
                }
            }
            -12 => {
                // _kernelrpc_mach_vm_deallocate_trap(target, addr, size)
                self.cpu.mem.unmap(self.cpu.st.x[1], self.cpu.st.x[2]);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_vm_deallocate", 0);
            }
            -14 => {
                // _kernelrpc_mach_vm_protect_trap
                let prot = Self::bsd_prot(self.cpu.st.x[4] as u32);
                self.cpu.mem.protect(self.cpu.st.x[1], self.cpu.st.x[2], prot);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_vm_protect", 0);
            }
            -15 => {
                // _kernelrpc_mach_vm_map_trap(target, addr_ptr, size, mask, flags, cur_prot)
                let addr_ptr = self.cpu.st.x[1];
                let size = self.cpu.st.x[2];
                let mask = self.cpu.st.x[3];
                let flags = self.cpu.st.x[4] as u32;
                let prot = Self::bsd_prot(self.cpu.st.x[5] as u32);
                let hint = self.cpu.mem.read64(addr_ptr).unwrap_or(0);
                let fixed = (flags & 1) == 0 && hint != 0;
                match self.alloc_vm_aligned(hint, size, mask, prot, fixed) {
                    Ok(va) => {
                        let _ = self.cpu.mem.write64(addr_ptr, va);
                        self.cpu.st.x[0] = 0;
                        self.record_syscall(pc, num, "mach_vm_map", va as i64);
                    }
                    Err(_) => {
                        self.cpu.st.x[0] = 3;
                        self.record_syscall(pc, num, "mach_vm_map", 3);
                    }
                }
            }
            -16 | -24 | -76 => {
                // _kernelrpc_mach_port_allocate_trap (-16: out in x2)
                // _kernelrpc_mach_port_construct_trap (-24/-76: options in x1, context in x2, out in x3)
                // MACH_PORT_RIGHT_PORT_SET == 3 in <mach/port.h>.
                let right = self.cpu.st.x[1] as u32;
                let out_ptr = if num == -16 { self.cpu.st.x[2] } else { self.cpu.st.x[3] };
                let port = if num == -16 && right == 3 {
                    self.mach.alloc_port_set()
                } else {
                    let p = self.mach.alloc_port();
                    if num == -24 || num == -76 {
                        let ctx = self.cpu.st.x[2];
                        self.mach.set_port_context(p, ctx);
                    }
                    p
                };
                if out_ptr != 0 {
                    let _ = self.cpu.mem.write32(out_ptr, port);
                }
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_port_alloc", port as i64);
            }
            -18 => {
                // _kernelrpc_mach_port_deallocate_trap(target, name)
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_port_deallocate", self.cpu.st.x[1] as i64);
            }
            -20 => {
                // _kernelrpc_mach_port_move_member_trap(task, member, after)
                self.mach.move_member(self.cpu.st.x[1] as u32, self.cpu.st.x[2] as u32);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_port_move_member", 0);
            }
            -22 => {
                // _kernelrpc_mach_port_insert_member_trap(task, name, pset)
                self.mach.insert_member(self.cpu.st.x[1] as u32, self.cpu.st.x[2] as u32);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_port_insert_member", 0);
            }
            -23 => {
                // _kernelrpc_mach_port_extract_member_trap(task, name, pset)
                self.mach.extract_member(self.cpu.st.x[1] as u32, self.cpu.st.x[2] as u32);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_port_extract_member", 0);
            }
            -41 => {
                // _kernelrpc_mach_port_guard_trap(task, name, guard, strict)
                let port = self.cpu.st.x[1] as u32;
                let guard = self.cpu.st.x[2];
                self.mach.set_port_context(port, guard);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_port_guard", port as i64);
            }
            -26 | -50 => {
                // mach_reply_port (-26) / thread_get_special_reply_port (-50)
                let port = self.mach.alloc_port();
                self.cpu.st.x[0] = port as u64;
                self.record_syscall(pc, num, "mach_reply_port", port as i64);
            }
            -27 => {
                // thread_self_trap
                let p = self.scheduler.current_port();
                self.cpu.st.x[0] = p as u64;
                self.record_syscall(pc, num, "thread_self_trap", p as i64);
            }
            -28 => {
                // task_self_trap
                self.cpu.st.x[0] = TASK_PORT as u64;
                self.record_syscall(pc, num, "task_self_trap", TASK_PORT as i64);
            }
            -29 => {
                // host_self_trap
                self.cpu.st.x[0] = HOST_PORT as u64;
                self.record_syscall(pc, num, "host_self_trap", HOST_PORT as i64);
            }
            -31 | -32 => {
                // mach_msg_trap / mach_msg_overwrite_trap(msg, option, send_size, rcv_size, rcv_name, timeout, notify)
                let msg_addr = self.cpu.st.x[0];
                let option = self.cpu.st.x[1] as u32;
                let send_size = self.cpu.st.x[2] as usize;
                let rcv_size = self.cpu.st.x[3] as usize;
                let rcv_name = self.cpu.st.x[4] as u32;
                let timeout_ms = self.cpu.st.x[5] as u32;

                let mut cursor = self.mmap_cursor;
                let mut alloc_fn = |mem: &mut Memory, size: u64| -> Option<u64> {
                    mem.alloc_anon_range(&mut cursor, MMAP_START, MMAP_LIMIT, size, 0, PROT_R | PROT_W)
                };

                let (trace_id, trace_remote, outcome) = self.mach.handle_mach_msg(
                    msg_addr,
                    option,
                    send_size,
                    rcv_size,
                    rcv_name,
                    timeout_ms,
                    &self.persona,
                    &mut self.cpu.mem,
                    &mut alloc_fn,
                );
                self.mmap_cursor = cursor;
                for (sport, init_val) in self.mach.created_semaphores.drain(..) {
                    self.scheduler.semaphores.insert(sport, init_val as i32);
                }
                for sport in self.mach.destroyed_semaphores.drain(..) {
                    self.scheduler.semaphores.remove(&sport);
                }
                if trace_id != 0 {
                    self.record_syscall(pc, trace_id as i64, "mach_msg", trace_remote as i64);
                }
                match outcome {
                    MachMsgOutcome::Done(kr) => {
                        self.cpu.st.x[0] = kr as u64;
                    }
                    MachMsgOutcome::NeedWait { port_or_set, deadline } => {
                        let cur = self.scheduler.current;
                        self.scheduler.threads[cur].wait = ThreadWait::MachReceive {
                            port_or_set,
                            msg_addr,
                            rcv_size,
                            option,
                            deadline,
                        };
                    }
                }
            }
            -33 | -34 | -35 => {
                // semaphore_signal_trap / semaphore_signal_all_trap / semaphore_signal_thread_trap
                let port = self.cpu.st.x[0] as u32;
                self.scheduler.signal_semaphore(port, num == -34);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "semaphore_signal", port as i64);
            }
            -36 | -37 | -38 | -39 => {
                // semaphore_wait_trap (-36) / semaphore_wait_signal_trap (-37)
                // semaphore_timedwait_trap (-38) / semaphore_timedwait_signal_trap (-39)
                let port = self.cpu.st.x[0] as u32;
                if num == -37 || num == -39 {
                    let signal_port = self.cpu.st.x[1] as u32;
                    if signal_port != 0 {
                        self.scheduler.signal_semaphore(signal_port, false);
                    }
                }
                let cnt = self.scheduler.semaphores.entry(port).or_insert(0);
                if *cnt > 0 {
                    *cnt -= 1;
                    self.cpu.st.x[0] = 0;
                    self.record_syscall(pc, num, "semaphore_wait", port as i64);
                } else {
                    let deadline = match num {
                        -38 => {
                            let sec = self.cpu.st.x[1];
                            let nsec = self.cpu.st.x[2];
                            let ms = sec.saturating_mul(1000) + nsec / 1_000_000;
                            Some(Instant::now() + Duration::from_millis(ms.min(5000)))
                        }
                        -39 => {
                            let sec = self.cpu.st.x[2];
                            let nsec = self.cpu.st.x[3];
                            let ms = sec.saturating_mul(1000) + nsec / 1_000_000;
                            Some(Instant::now() + Duration::from_millis(ms.min(5000)))
                        }
                        _ => None,
                    };
                    let cur = self.scheduler.current;
                    self.scheduler.threads[cur].wait = ThreadWait::Semaphore {
                        port,
                        deadline,
                        bsd_errno: false,
                    };
                    self.record_syscall(pc, num, "semaphore_wait(block)", port as i64);
                }
            }
            -59 | -60 | -61 => {
                // swtch_pri / swtch / thread_switch -> set caller return value BEFORE switching!
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "thread_switch", 0);
                let _ = self.switch_to_next_runnable();
            }
            -89 => {
                // mach_timebase_info_trap(info_ptr)
                let ptr = self.cpu.st.x[0];
                let _ = self.cpu.mem.write32(ptr, 1);
                let _ = self.cpu.mem.write32(ptr + 4, 1);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_timebase_info", 0);
            }
            -91 => {
                // mk_timer_create_trap
                let port = self.mach.mk_timer_create();
                self.cpu.st.x[0] = port as u64;
                self.record_syscall(pc, num, "mk_timer_create", port as i64);
            }
            -92 => {
                // mk_timer_destroy_trap
                self.mach.mk_timer_destroy(self.cpu.st.x[0] as u32);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mk_timer_destroy", 0);
            }
            -93 => {
                // mk_timer_arm_trap(name, expire_time)
                let port = self.cpu.st.x[0] as u32;
                let expire = self.cpu.st.x[1];
                let now_ns = self.cpu.counter_ticks();
                let delta_ns = expire.saturating_sub(now_ns).min(5_000_000_000);
                self.mach.mk_timer_arm(port, delta_ns);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mk_timer_arm", port as i64);
            }
            -94 => {
                // mk_timer_cancel_trap
                self.mach.mk_timer_cancel(self.cpu.st.x[0] as u32);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mk_timer_cancel", 0);
            }
            _ => {
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_trap", 0);
            }
        }
    }

    /// Hypercall channel (`SVC #0x90`) for native `arm64-apple-ios11.0` guest UI framebuffer, input, clock, and dyld probe.
    /// Returns `true` when the guest yielded after presenting a frame.
    fn handle_hypercall(&mut self) -> bool {
        let op = self.cpu.st.x[16];
        match op {
            1 => {
                // present_framebuffer(addr, width, height)
                let addr = self.cpu.st.x[0];
                let width = self.cpu.st.x[1] as u32;
                let height = self.cpu.st.x[2] as u32;
                let count = (width as usize).saturating_mul(height as usize);
                if count > 0 && count <= 1024 * 2048 {
                    let mut raw = vec![0u8; count * 4];
                    if self.cpu.mem.read_bytes(addr, &mut raw).is_ok() {
                        self.framebuffer.resize(count, 0);
                        for (dst, chunk) in self.framebuffer.iter_mut().zip(raw.chunks_exact(4)) {
                            *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        }
                        self.fb_width = width;
                        self.fb_height = height;
                        self.frame_dirty = true;
                        self.cpu.st.x[0] = 0;
                        return true;
                    }
                }
                self.cpu.st.x[0] = u64::MAX;
                false
            }
            2 => {
                // poll_input(out_ptr) -> 1 if event written, 0 otherwise
                let out_ptr = self.cpu.st.x[0];
                if let Some(ev) = self.inputs.pop_front() {
                    let _ = self.cpu.mem.write32(out_ptr, ev.kind);
                    let _ = self.cpu.mem.write32(out_ptr + 4, ev.phase);
                    let _ = self.cpu.mem.write32(out_ptr + 8, ev.x.to_bits());
                    let _ = self.cpu.mem.write32(out_ptr + 12, ev.y.to_bits());
                    self.cpu.st.x[0] = 1;
                } else {
                    self.cpu.st.x[0] = 0;
                }
                false
            }
            3 => {
                // yield_frame()
                self.cpu.st.x[0] = 0;
                true
            }
            4 => {
                // host_time_and_stats(out_ptr): [hour, min, sec, month, day, battery_pct, executed_lo, executed_hi]
                let out_ptr = self.cpu.st.x[0];
                let now = unsafe { libc::time(std::ptr::null_mut()) };
                let mut tm: libc::tm = unsafe { std::mem::zeroed() };
                unsafe { libc::localtime_r(&now, &mut tm) };
                let _ = self.cpu.mem.write32(out_ptr, tm.tm_hour as u32);
                let _ = self.cpu.mem.write32(out_ptr + 4, tm.tm_min as u32);
                let _ = self.cpu.mem.write32(out_ptr + 8, tm.tm_sec as u32);
                let _ = self.cpu.mem.write32(out_ptr + 12, (tm.tm_mon + 1) as u32);
                let _ = self.cpu.mem.write32(out_ptr + 16, tm.tm_mday as u32);
                let _ = self.cpu.mem.write32(out_ptr + 20, self.battery_percent as u32);
                let _ = self.cpu.mem.write64(out_ptr + 24, self.cpu.executed);
                self.cpu.st.x[0] = 0;
                false
            }
            5 => {
                // probe_stock_firmware(path_cstr, out_buf, cap) -> bytes written
                let path_ptr = self.cpu.st.x[0];
                let out_ptr = self.cpu.st.x[1];
                let cap = (self.cpu.st.x[2] as usize).min(4096);
                let guest_bin = self
                    .cpu
                    .mem
                    .read_cstr(path_ptr, 512)
                    .map(|b| String::from_utf8_lossy(&b).to_string())
                    .unwrap_or_else(|_| "/sbin/launchd".to_string());
                let summary = if let Some(fw) = &self.firmware_root {
                    match probe_stock_firmware_binary(fw, &self.data_root, &guest_bin, 200_000) {
                        Ok(r) => format!(
                            "BIN: {}\nDYLD: {} | CACHE: {} @ {:#x}\nINSNS: {} | PAGES: {} | STOP: {}\nSYSCALLS: {}",
                            r.binary,
                            r.dyld_loaded,
                            r.shared_cache_magic,
                            r.shared_cache_base,
                            r.instructions,
                            r.resident_pages,
                            r.stop_reason,
                            r.syscalls
                                .iter()
                                .take(8)
                                .map(|s| format!("{}({})", s.name, s.number))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        Err(e) => format!("PROBE ERROR: {e}"),
                    }
                } else {
                    "NO FIRMWARE INSTALLED YET".to_string()
                };
                let bytes = summary.as_bytes();
                let n = bytes.len().min(cap.saturating_sub(1));
                let _ = self.cpu.mem.write_bytes(out_ptr, &bytes[..n]);
                let _ = self.cpu.mem.write8(out_ptr + n as u64, 0);
                self.cpu.st.x[0] = n as u64;
                false
            }
            10 => {
                // present_cgbitmap(addr, width, height, bytes_per_row, bitmap_info)
                let addr = self.cpu.st.x[0];
                let width = self.cpu.st.x[1] as u32;
                let height = self.cpu.st.x[2] as u32;
                let bpr = self.cpu.st.x[3] as usize;
                let binfo = self.cpu.st.x[4] as u32;
                let count = (width as usize).saturating_mul(height as usize);
                if width > 0
                    && height > 0
                    && count <= 2048 * 2048
                    && bpr >= (width as usize) * 4
                    && bpr <= 16384
                {
                    let total_bytes = bpr.saturating_mul(height as usize);
                    let mut raw = vec![0u8; total_bytes];
                    if self.cpu.mem.read_bytes(addr, &mut raw).is_ok() {
                        let byte_order = binfo & 0x7000;
                        let alpha_info = binfo & 0x1f;
                        // kCGBitmapByteOrder32Little (0x2000) + First/SkipFirst (2, 4, 6) => [B, G, R, A] in memory
                        let is_bgra = byte_order == 0x2000 && matches!(alpha_info, 2 | 4 | 6);
                        // kCGBitmapByteOrder32Big (0x4000) + First/SkipFirst (2, 4, 6) => [A, R, G, B] in memory
                        let is_argb = byte_order != 0x2000 && matches!(alpha_info, 2 | 4 | 6);
                        self.framebuffer.resize(count, 0);
                        for y in 0..height as usize {
                            let row = &raw[y * bpr..y * bpr + (width as usize) * 4];
                            let dst_row = &mut self.framebuffer[y * width as usize..(y + 1) * width as usize];
                            for (dst, px) in dst_row.iter_mut().zip(row.chunks_exact(4)) {
                                let (r, g, b) = if is_bgra {
                                    (px[2], px[1], px[0])
                                } else if is_argb {
                                    (px[1], px[2], px[3])
                                } else {
                                    (px[0], px[1], px[2])
                                };
                                *dst = 0xff00_0000
                                    | ((r as u32) << 16)
                                    | ((g as u32) << 8)
                                    | (b as u32);
                            }
                        }
                        self.fb_width = width;
                        self.fb_height = height;
                        self.frame_dirty = true;
                        self.cpu.st.x[0] = 0;
                        return true;
                    }
                }
                self.cpu.st.x[0] = u64::MAX;
                false
            }
            12 => {
                // unhook_uikit_main(): restore original 16 bytes of _UIApplicationMain
                if let Some(hook) = self.uikit_hook.as_mut() {
                    uikit64::restore_uikit_main(&mut self.cpu.mem, hook);
                }
                self.cpu.st.x[0] = 0;
                false
            }
            13 => {
                // uikit_debug_log(cstr)
                if std::env::var_os("IP8_TRACE_UIKIT").is_some() {
                    if let Ok(raw) = self.cpu.mem.read_cstr(self.cpu.st.x[0], 512) {
                        eprintln!("[uikit64] {}", String::from_utf8_lossy(&raw));
                    }
                }
                self.cpu.st.x[0] = 0;
                false
            }
            14 => {
                // request_app_launch(cstr_ptr): ask host shell to switch to a stock app
                if let Ok(raw) = self.cpu.mem.read_cstr(self.cpu.st.x[0], 128) {
                    let app = String::from_utf8_lossy(&raw).trim().to_string();
                    if !app.is_empty() {
                        self.pending_launch_app = Some(app);
                        self.cpu.st.x[0] = 0;
                        return true;
                    }
                }
                self.cpu.st.x[0] = u64::MAX;
                false
            }
            15 => {
                // get_boot_mode() -> 0 = Lock Screen, 1 = Unlocked Home Screen
                self.cpu.st.x[0] = u64::from(self.start_unlocked);
                false
            }
            _ => {
                self.cpu.st.x[0] = u64::MAX;
                false
            }
        }
    }

    fn write_sysctl_output(&mut self, oldp: u64, oldlenp: u64, data: &[u8]) {
        if oldp != 0 && oldlenp != 0 {
            let cap = self.cpu.mem.read64(oldlenp).unwrap_or(0) as usize;
            let n = data.len().min(cap);
            let _ = self.cpu.mem.write_bytes(oldp, &data[..n]);
            let _ = self.cpu.mem.write64(oldlenp, n as u64);
        } else if oldlenp != 0 {
            let _ = self.cpu.mem.write64(oldlenp, data.len() as u64);
        }
    }

    fn name_to_mib(name: &str) -> Option<Vec<u32>> {
        match name {
            "kern.ostype" => Some(vec![1, 1]),
            "kern.osrelease" => Some(vec![1, 2]),
            "kern.version" => Some(vec![1, 4]),
            "kern.hostname" => Some(vec![1, 10]),
            "kern.osversion" => Some(vec![1, 65]),
            "hw.machine" => Some(vec![6, 1]),
            "hw.model" => Some(vec![6, 2]),
            "hw.ncpu" => Some(vec![6, 3]),
            "hw.pagesize" => Some(vec![6, 7]),
            "hw.cachelinesize" => Some(vec![6, 16]),
            "hw.memsize" => Some(vec![6, 24]),
            "hw.activecpu" => Some(vec![6, 25]),
            _ => None,
        }
    }

    fn bsd_prot(prot: u32) -> u8 {
        let mut p = 0u8;
        if prot & 1 != 0 { p |= PROT_R; }
        if prot & 2 != 0 { p |= PROT_W; }
        if prot & 4 != 0 { p |= PROT_X; }
        if p == 0 { PROT_R } else { p }
    }
}

/// Loads and runs a stock iPhone 8 `15G77` firmware binary through stock `/usr/lib/dyld` + `dyld_shared_cache_arm64`.
pub fn probe_stock_firmware_binary(
    firmware_root: &Path,
    data_root: &Path,
    guest_path: &str,
    budget: u64,
) -> io::Result<StockProbeReport> {
    let rel = guest_path.trim_start_matches('/');
    let host_bin = firmware_root.join(rel);
    let mut proc = Process64::load(&host_bin, guest_path, &[], Some(firmware_root), data_root)?;
    let stop = proc.run_slice(budget);
    let (cache_base, cache_magic) = proc
        .shared_cache
        .as_ref()
        .map(|c| (c.base_address, c.magic.clone()))
        .unwrap_or((0, "none".to_string()));
    Ok(StockProbeReport {
        binary: guest_path.to_string(),
        dyld_loaded: proc.cpu.st.pc >= DYLD_SLIDE || !proc.syscalls.is_empty(),
        shared_cache_base: cache_base,
        shared_cache_magic: cache_magic,
        instructions: proc.cpu.executed,
        stop_reason: format!("{stop:?}"),
        syscalls: proc.syscalls,
        resident_pages: proc.cpu.mem.resident_pages(),
        pc: proc.cpu.st.pc,
    })
}
