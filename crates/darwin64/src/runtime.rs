use crate::macho::{map_shared_cache, MachO64, SharedCacheInfo};
use crate::persona::{build_commpage, Iphone8Persona, COMM_PAGE64_BASE};
use a64cpu::cpu::{Cpu, Stop};
use a64cpu::mem::{PAGE_SIZE, PROT_R, PROT_W, PROT_X};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const STACK_TOP: u64 = 0x0000_0001_6fe0_0000;
const STACK_SIZE: u64 = 4 * 1024 * 1024;
const DYLD_SLIDE: u64 = 0x0000_0001_0400_0000;
const MMAP_START: u64 = 0x0000_0002_0000_0000;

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
    File(File, PathBuf),
    Dir(PathBuf),
}

pub struct Process64 {
    pub cpu: Cpu,
    pub persona: Iphone8Persona,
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
    fds: HashMap<i32, OpenFd>,
    next_fd: i32,
    mmap_cursor: u64,
    next_mach_port: u32,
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
        let _ = fs::create_dir_all(data_root);
        let persona = Iphone8Persona::from_firmware_root(firmware_root);
        let mut cpu = Cpu::new();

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

        // Parse & map main executable
        let main_img = MachO64::from_file(executable_path)?;
        let (main_mh, main_entry) = main_img.load_into(&mut cpu.mem, 0)?;

        // Optionally map dyld_shared_cache_arm64 and stock /usr/lib/dyld when requested
        let mut shared_cache = None;
        let mut entry_pc = main_entry;
        if let Some(dylinker_path) = &main_img.dylinker {
            if let Some(fw) = firmware_root {
                let cache_path = fw.join("System/Library/Caches/com.apple.dyld/dyld_shared_cache_arm64");
                if cache_path.is_file() {
                    if let Ok(info) = map_shared_cache(&cache_path, &mut cpu.mem) {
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
            "TMPDIR=/tmp",
            "PATH=/usr/bin:/bin:/usr/sbin:/sbin",
            "DYLD_SHARED_REGION=use",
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

        Ok(Self {
            cpu,
            persona,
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
            fds: HashMap::new(),
            next_fd: 3,
            mmap_cursor: MMAP_START,
            next_mach_port: 0x103,
            inputs: VecDeque::new(),
        })
    }

    pub fn push_input(&mut self, event: GuestInputEvent) {
        if self.inputs.len() > 256 {
            self.inputs.pop_front();
        }
        self.inputs.push_back(event);
    }

    /// Runs the guest until `budget` instructions elapse, a frame yield occurs, or exit/fault.
    pub fn run_slice(&mut self, mut budget: u64) -> Stop {
        while budget > 0 && self.exit_code.is_none() {
            let before = self.cpu.executed;
            let stop = self.cpu.run(budget, u64::MAX);
            let spent = self.cpu.executed.saturating_sub(before).max(1);
            budget = budget.saturating_sub(spent);
            match stop {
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

    fn resolve_guest_path(&self, guest_path: &str) -> PathBuf {
        let trimmed = guest_path.trim_start_matches('/');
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

    fn alloc_vm(&mut self, hint: u64, size: u64, prot: u8) -> Result<u64, i32> {
        let aligned = ((size.max(1) as usize) + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let addr = if hint != 0 && (hint & ((PAGE_SIZE as u64) - 1)) == 0 && !self.cpu.mem.is_mapped(hint) {
            hint
        } else {
            let base = self.mmap_cursor;
            self.mmap_cursor = self.mmap_cursor.wrapping_add(aligned as u64 + PAGE_SIZE as u64);
            base
        };
        self.cpu
            .mem
            .map_anon(addr, aligned as u64, prot)
            .map_err(|_| libc::ENOMEM)?;
        Ok(addr)
    }

    fn handle_darwin_svc(&mut self) {
        let pc = self.cpu.st.pc.wrapping_sub(4);
        let num = self.cpu.st.x[16] as i64;

        // Thread fast cthread_self set (0x8000_0003 as u32 -> -2147483645 or 0x80000003)
        if (num as u32) == 0x8000_0003 {
            let val = self.cpu.st.x[0];
            self.cpu.st.tpidrro_el0 = val;
            self.cpu.st.x[0] = 0;
            self.record_syscall(pc, num, "thread_fast_set_cthread_self", 0);
            return;
        }

        if num < 0 {
            self.handle_mach_trap(pc, num);
            return;
        }

        // BSD syscalls
        match num {
            1 => {
                // exit(status)
                let status = self.cpu.st.x[0] as i32;
                self.exit_code = Some(status);
                self.record_syscall(pc, num, "exit", status as i64);
            }
            3 => {
                // read(fd, buf, count)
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
            4 => {
                // write(fd, buf, count)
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
            5 | 398 => {
                // open / open_nocancel(path, flags, mode)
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
                    self.fds.insert(fd, OpenFd::Dir(host_path));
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
                        self.fds.insert(fd, OpenFd::File(file, host_path));
                        self.set_bsd_ok(fd as u64);
                        self.record_syscall(pc, num, "open", fd as i64);
                    }
                    Err(_) => {
                        self.set_bsd_err(libc::ENOENT);
                        self.record_syscall(pc, num, "open", -libc::ENOENT as i64);
                    }
                }
            }
            6 | 399 => {
                // close / close_nocancel
                let fd = self.cpu.st.x[0] as i32;
                if self.fds.remove(&fd).is_some() || fd <= 2 {
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "close", 0);
                } else {
                    self.set_bsd_err(libc::EBADF);
                    self.record_syscall(pc, num, "close", -libc::EBADF as i64);
                }
            }
            20 => {
                self.set_bsd_ok(100);
                self.record_syscall(pc, num, "getpid", 100);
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
            92 | 406 => {
                // fcntl / fcntl_nocancel
                let cmd = self.cpu.st.x[1] as i32;
                if cmd == libc::F_GETPATH {
                    let fd = self.cpu.st.x[0] as i32;
                    let out = self.cpu.st.x[2];
                    if let Some(path) = self.fds.get(&fd).map(|f| match f {
                        OpenFd::File(_, p) | OpenFd::Dir(p) => p.to_string_lossy().to_string(),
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
                if tp != 0 {
                    let _ = self.cpu.mem.write64(tp, dur.as_secs());
                    let _ = self.cpu.mem.write32(tp + 8, dur.subsec_micros());
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "gettimeofday", 0);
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
            197 => {
                // mmap(addr, len, prot, flags, fd, offset)
                let hint = self.cpu.st.x[0];
                let len = self.cpu.st.x[1];
                let prot = Self::bsd_prot(self.cpu.st.x[2] as u32);
                let flags = self.cpu.st.x[3] as i32;
                let fd = self.cpu.st.x[4] as i32;
                let offset = self.cpu.st.x[5];
                match self.alloc_vm(hint, len, prot) {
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
            327 => {
                // issetugid
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "issetugid", 0);
            }
            338 | 339 | 340 => {
                // stat64 / fstat64 / lstat64
                let stat_buf = self.cpu.st.x[1];
                let meta = if num == 339 {
                    let fd = self.cpu.st.x[0] as i32;
                    match self.fds.get(&fd) {
                        Some(OpenFd::File(f, _)) => f.metadata().ok(),
                        Some(OpenFd::Dir(p)) => fs::metadata(p).ok(),
                        None => None,
                    }
                } else {
                    self.cpu.mem.read_cstr(self.cpu.st.x[0], 4096).ok().and_then(|raw| {
                        let p = self.resolve_guest_path(&String::from_utf8_lossy(&raw));
                        if num == 340 { fs::symlink_metadata(p).ok() } else { fs::metadata(p).ok() }
                    })
                };
                if let Some(m) = meta {
                    let mut st = [0u8; 144];
                    let mode: u16 = if m.is_dir() { 0o040755 } else { 0o100644 };
                    st[4..6].copy_from_slice(&mode.to_le_bytes());
                    st[6..8].copy_from_slice(&1u16.to_le_bytes());
                    st[96..104].copy_from_slice(&m.len().to_le_bytes());
                    st[112..116].copy_from_slice(&16384u32.to_le_bytes());
                    let _ = self.cpu.mem.write_bytes(stat_buf, &st);
                    self.set_bsd_ok(0);
                    self.record_syscall(pc, num, "stat64", 0);
                } else {
                    self.set_bsd_err(libc::ENOENT);
                    self.record_syscall(pc, num, "stat64", -libc::ENOENT as i64);
                }
            }
            366 => {
                // bsdthread_register
                self.set_bsd_ok(0x4000_0000);
                self.record_syscall(pc, num, "bsdthread_register", 0);
            }
            372 => {
                // thread_selfid
                self.set_bsd_ok(1001);
                self.record_syscall(pc, num, "thread_selfid", 1001);
            }
            169 => {
                // csops(pid, ops, useraddr, usersize)
                let out = self.cpu.st.x[2];
                let sz = self.cpu.st.x[3];
                if out != 0 && sz >= 4 {
                    // CS_VALID | CS_ADHOC
                    let _ = self.cpu.mem.write32(out, 0x0000_0003);
                }
                self.set_bsd_ok(0);
                self.record_syscall(pc, num, "csops", 0);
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
            -10 => {
                // _kernelrpc_mach_vm_allocate_trap(target, addr_ptr, size, flags)
                let addr_ptr = self.cpu.st.x[1];
                let size = self.cpu.st.x[2];
                let hint = self.cpu.mem.read64(addr_ptr).unwrap_or(0);
                match self.alloc_vm(hint, size, PROT_R | PROT_W) {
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
            -26 => {
                // mach_reply_port
                let port = self.next_mach_port;
                self.next_mach_port += 4;
                self.cpu.st.x[0] = port as u64;
                self.record_syscall(pc, num, "mach_reply_port", port as i64);
            }
            -27 => {
                // thread_self_trap
                self.cpu.st.x[0] = 0x203;
                self.record_syscall(pc, num, "thread_self_trap", 0x203);
            }
            -28 => {
                // task_self_trap
                self.cpu.st.x[0] = 0x103;
                self.record_syscall(pc, num, "task_self_trap", 0x103);
            }
            -29 => {
                // host_self_trap
                self.cpu.st.x[0] = 0x303;
                self.record_syscall(pc, num, "host_self_trap", 0x303);
            }
            -89 => {
                // mach_timebase_info_trap(info_ptr)
                let ptr = self.cpu.st.x[0];
                let _ = self.cpu.mem.write32(ptr, 1);
                let _ = self.cpu.mem.write32(ptr + 4, 1);
                self.cpu.st.x[0] = 0;
                self.record_syscall(pc, num, "mach_timebase_info", 0);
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
