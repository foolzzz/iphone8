use crate::persona::Iphone8Persona;
use crate::runtime::{probe_stock_firmware_binary, GuestInputEvent, Process64};
use a64cpu::cpu::{Cpu, Stop};
use a64cpu::mem::{PROT_R, PROT_X};
use std::ffi::{c_char, c_void, CStr, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static SESSION: Mutex<Option<Process64>> = Mutex::new(None);
static LAST_JIT_BLOCKS: AtomicU64 = AtomicU64::new(0);
static LAST_JIT_RETIRED: AtomicU64 = AtomicU64::new(0);

pub type FrameCallback = extern "C" fn(*mut c_void, *const u32, u32, u32, u64);

unsafe fn cstr_to_path(p: *const c_char) -> Option<PathBuf> {
    if p.is_null() {
        return None;
    }
    let bytes = CStr::from_ptr(p).to_bytes();
    if bytes.is_empty() {
        return None;
    }
    Some(PathBuf::from(OsStr::from_bytes(bytes)))
}

unsafe fn write_cstr(dst: *mut c_char, cap: usize, text: &str) {
    if dst.is_null() || cap == 0 {
        return;
    }
    let mut len = text.len().min(cap - 1);
    while !text.is_char_boundary(len) {
        len -= 1;
    }
    ptr::copy_nonoverlapping(text.as_ptr(), dst.cast(), len);
    dst.add(len).write(0);
}

/// Self-test verifying AArch64 64-bit execution inside the signed iPhone8.app bundle.
/// Returns 1 on success (sum 1..100 == 5050 in X0), 0 on failure.
#[no_mangle]
pub extern "C" fn ip8_self_test() -> i32 {
    const CODE: u64 = 0x1_0000_0000;
    // movz x0, #0; movz x1, #100; loop: add x0, x0, x1; subs x1, x1, #1; b.ne loop; svc #0x80
    let program: [u32; 6] = [
        0xd280_0000, // movz x0, #0
        0xd280_0c81, // movz x1, #100
        0x8b01_0000, // add x0, x0, x1
        0xf100_0421, // subs x1, x1, #1
        0x54ff_ffc1, // b.ne -8
        0xd400_1001, // svc #0x80
    ];
    let bytes: Vec<u8> = program.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut cpu = Cpu::new();
    if cpu.mem.map_anon(CODE, 0x4000, PROT_R | PROT_X).is_err() {
        return 0;
    }
    if cpu.mem.write_raw(CODE, &bytes).is_err() {
        return 0;
    }
    cpu.st.pc = CODE;
    let stop = cpu.run(10_000, u64::MAX);
    if stop == Stop::Svc(0x80) && cpu.st.x[0] == 5050 {
        1
    } else {
        0
    }
}

/// Returns JSON description of the emulated iPhone 8 persona & firmware status.
#[no_mangle]
pub unsafe extern "C" fn ip8_persona_json(
    firmware_root: *const c_char,
    out: *mut c_char,
    capacity: usize,
) -> bool {
    let fw = cstr_to_path(firmware_root);
    let persona = Iphone8Persona::from_firmware_root(fw.as_deref());
    let has_fw = fw
        .as_ref()
        .is_some_and(|r| r.join("System/Library/CoreServices/SystemVersion.plist").is_file());
    let has_cache = fw
        .as_ref()
        .is_some_and(|r| r.join("System/Library/Caches/com.apple.dyld/dyld_shared_cache_arm64").is_file());
    let json = format!(
        "{{\"machine\":\"{}\",\"model\":\"{}\",\"os\":\"{} {} ({})\",\"kernel\":\"{}\",\"ncpu\":{},\"mem_mb\":{},\"pagesize\":{},\"cpufamily\":\"0x{:08x}\",\"firmware_ready\":{},\"shared_cache_ready\":{}}}",
        persona.machine,
        persona.model,
        persona.product_name,
        persona.product_version,
        persona.product_build,
        persona.kernel_release,
        persona.ncpu,
        persona.memsize / (1024 * 1024),
        persona.pagesize,
        persona.cpufamily,
        has_fw,
        has_cache
    );
    write_cstr(out, capacity, &json);
    true
}

#[no_mangle]
pub unsafe extern "C" fn ip8_session_open_ex(
    guest_binary: *const c_char,
    firmware_root: *const c_char,
    data_root: *const c_char,
    start_unlocked: bool,
    error: *mut c_char,
    error_cap: usize,
) -> bool {
    let Some(bin) = cstr_to_path(guest_binary) else {
        write_cstr(error, error_cap, "guest binary path is required");
        return false;
    };
    let fw = cstr_to_path(firmware_root);
    let data = cstr_to_path(data_root).unwrap_or_else(|| PathBuf::from("/tmp/iphone8-data"));
    let guest_exec = crate::uikit64::derive_guest_exec_path(&bin, fw.as_deref());
    match Process64::load(&bin, &guest_exec, &[], fw.as_deref(), &data) {
        Ok(mut proc) => {
            proc.start_unlocked = start_unlocked;
            LAST_JIT_BLOCKS.store(0, Ordering::Relaxed);
            LAST_JIT_RETIRED.store(0, Ordering::Relaxed);
            *SESSION.lock().unwrap() = Some(proc);
            true
        }
        Err(e) => {
            write_cstr(error, error_cap, &e.to_string());
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ip8_session_open(
    guest_binary: *const c_char,
    firmware_root: *const c_char,
    data_root: *const c_char,
    error: *mut c_char,
    error_cap: usize,
) -> bool {
    ip8_session_open_ex(guest_binary, firmware_root, data_root, false, error, error_cap)
}

/// Runs up to `budget` AArch64 instructions; invokes `callback` if the guest presented a frame.
/// Returns 1 if a frame was delivered, 0 if no frame yet, -1 on error/exit.
#[no_mangle]
pub unsafe extern "C" fn ip8_session_step(
    budget: u64,
    callback: Option<FrameCallback>,
    context: *mut c_void,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let mut guard = SESSION.lock().unwrap();
    let Some(proc) = guard.as_mut() else {
        write_cstr(error, error_cap, "no active iPhone 8 session");
        return -1;
    };
    let stop = proc.run_slice(budget.clamp(10_000, 50_000_000));
    if let Some(code) = proc.exit_code {
        write_cstr(error, error_cap, &format!("guest exited with status {code}"));
        return -1;
    }
    match stop {
        Stop::Fault(f) => {
            write_cstr(
                error,
                error_cap,
                &format!(
                    "guest memory fault at {:#x} ({:?}) pc={:#x} lr={:#x}",
                    f.addr, f.access, proc.cpu.st.pc, proc.cpu.st.x[30]
                ),
            );
            return -1;
        }
        Stop::Undefined { pc, word } => {
            write_cstr(error, error_cap, &format!("undefined AArch64 instruction {word:#010x} at {pc:#x}"));
            return -1;
        }
        Stop::Brk(imm) => {
            write_cstr(error, error_cap, &format!("guest trap BRK #{imm} at {:#x}", proc.cpu.st.pc));
            return -1;
        }
        _ => {}
    }
    LAST_JIT_BLOCKS.store(proc.cpu.jit_compiled_blocks() as u64, Ordering::Relaxed);
    LAST_JIT_RETIRED.store(proc.cpu.jit_retired_instructions(), Ordering::Relaxed);
    if proc.frame_dirty {
        proc.frame_dirty = false;
        if let Some(cb) = callback {
            cb(
                context,
                proc.framebuffer.as_ptr(),
                proc.fb_width,
                proc.fb_height,
                proc.cpu.executed,
            );
        }
        return 1;
    }
    0
}

#[no_mangle]
pub extern "C" fn ip8_session_touch(phase: u32, x: f32, y: f32) {
    if let Some(proc) = SESSION.lock().unwrap().as_mut() {
        proc.push_input(GuestInputEvent { kind: 1, phase, x, y });
    }
}

#[no_mangle]
pub extern "C" fn ip8_session_home() {
    if let Some(proc) = SESSION.lock().unwrap().as_mut() {
        proc.push_input(GuestInputEvent { kind: 2, phase: 1, x: 0.0, y: 0.0 });
    }
}

#[no_mangle]
pub extern "C" fn ip8_session_set_battery(percent: i32) {
    if let Some(proc) = SESSION.lock().unwrap().as_mut() {
        proc.battery_percent = percent.clamp(0, 100);
    }
}

#[no_mangle]
pub unsafe extern "C" fn ip8_session_take_launch_request(
    out: *mut c_char,
    capacity: usize,
) -> bool {
    let mut guard = SESSION.lock().unwrap();
    let Some(proc) = guard.as_mut() else {
        return false;
    };
    if let Some(app) = proc.pending_launch_app.take() {
        write_cstr(out, capacity, &app);
        true
    } else {
        false
    }
}

#[no_mangle]
pub extern "C" fn ip8_session_close() {
    *SESSION.lock().unwrap() = None;
}

#[no_mangle]
pub extern "C" fn ip8_jit_is_active() -> bool {
    Cpu::new().jit_enabled()
}

#[no_mangle]
pub extern "C" fn ip8_session_jit_blocks() -> u64 {
    LAST_JIT_BLOCKS.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn ip8_session_jit_retired() -> u64 {
    LAST_JIT_RETIRED.load(Ordering::Relaxed)
}

/// Runs a bounded real-firmware dyld probe on a stock iPhone 8 binary and writes a formatted report.
#[no_mangle]
pub unsafe extern "C" fn ip8_probe_stock_binary(
    firmware_root: *const c_char,
    data_root: *const c_char,
    guest_binary_path: *const c_char,
    budget: u64,
    out: *mut c_char,
    capacity: usize,
) -> bool {
    let Some(fw) = cstr_to_path(firmware_root) else {
        write_cstr(out, capacity, "firmware root is required");
        return false;
    };
    let data = cstr_to_path(data_root).unwrap_or_else(|| PathBuf::from("/tmp/iphone8-probe"));
    let bin = cstr_to_path(guest_binary_path)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| "/sbin/launchd".to_string());
    match probe_stock_firmware_binary(&fw, &data, &bin, budget.clamp(10_000, 5_000_000)) {
        Ok(r) => {
            let calls: Vec<String> = r
                .syscalls
                .iter()
                .take(20)
                .map(|s| format!("  {:#x}: {}({}) -> {}", s.pc, s.name, s.number, s.result))
                .collect();
            let text = format!(
                "Binary: {}\ndyld loaded: {}\nShared Cache: {} @ {:#x}\nExecuted AArch64 instructions: {}\nResident 16K pages: {}\nFinal PC: {:#x}\nStop reason: {}\nSyscalls ({}):\n{}",
                r.binary,
                r.dyld_loaded,
                r.shared_cache_magic,
                r.shared_cache_base,
                r.instructions,
                r.resident_pages,
                r.pc,
                r.stop_reason,
                r.syscalls.len(),
                calls.join("\n")
            );
            write_cstr(out, capacity, &text);
            true
        }
        Err(e) => {
            write_cstr(out, capacity, &format!("Probe error: {e}"));
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_test_executes_aarch64_loop() {
        assert_eq!(ip8_self_test(), 1);
    }

    #[test]
    fn persona_matches_iphone8_a11() {
        let p = Iphone8Persona::default();
        assert_eq!(p.machine, "iPhone10,1");
        assert_eq!(p.model, "D20AP");
        assert_eq!(p.ncpu, 6);
        assert_eq!(p.pagesize, 16384);
        assert_eq!(p.cpufamily, 0xe0da_d41c);
    }
}
