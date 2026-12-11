use darwin64::runtime::{probe_stock_firmware_binary, Process64};
use darwin64::uikit64;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, fw, guest_bin, out_png, rest @ ..] if cmd == "render-stock" => {
            let budget: u64 = rest
                .first()
                .and_then(|s| s.parse().ok())
                .unwrap_or(200_000_000);
            let fw_path = Path::new(fw);
            let host_bin = if Path::new(guest_bin).is_file() {
                Path::new(guest_bin).to_path_buf()
            } else {
                fw_path.join(guest_bin.trim_start_matches('/'))
            };
            let guest_exec = uikit64::derive_guest_exec_path(&host_bin, Some(fw_path));
            let data = std::env::temp_dir().join("iphone8-cli-render-stock");
            match Process64::load(&host_bin, &guest_exec, &[], Some(fw_path), &data) {
                Ok(mut p) => {
                    let mut rendered_frames = 0u32;
                    let mut remaining = budget;
                    let mut idle_slices = 0u32;
                    while remaining > 0 && rendered_frames < 2 && p.exit_code.is_none() {
                        let before = p.cpu.executed;
                        let stop = p.run_slice(remaining.min(30_000_000));
                        let actual_spent = p.cpu.executed.saturating_sub(before);
                        if actual_spent == 0 {
                            idle_slices += 1;
                            if idle_slices >= 10 {
                                eprintln!(
                                    "[render-stock] all threads idle: waits={:?}",
                                    p.scheduler
                                        .threads
                                        .iter()
                                        .filter(|t| !matches!(t.wait, darwin64::threads::ThreadWait::Terminated))
                                        .map(|t| (t.tid, format!("{:?}", t.wait)))
                                        .collect::<Vec<_>>()
                                );
                                if let Some(t) = p.scheduler.threads.first() {
                                    let mut bt = vec![t.state.pc, t.state.x[30]];
                                    let mut fp = t.state.x[29];
                                    for _ in 0..12 {
                                        if fp < 0x1000 { break; }
                                        let next = p.cpu.mem.read64(fp).unwrap_or(0);
                                        let lr = p.cpu.mem.read64(fp + 8).unwrap_or(0);
                                        if lr == 0 { break; }
                                        bt.push(lr);
                                        if next <= fp { break; }
                                        fp = next;
                                    }
                                    eprintln!("[render-stock] tid=1001 bt={:x?}", bt);
                                }
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(20));
                        } else {
                            idle_slices = 0;
                        }
                        remaining = remaining.saturating_sub(actual_spent.max(1));
                        if p.frame_dirty {
                            p.frame_dirty = false;
                            rendered_frames += 1;
                        }
                        match stop {
                            a64cpu::cpu::Stop::Fault(f) => {
                                if !p.stderr.is_empty() {
                                    eprint!("[stderr] {}", String::from_utf8_lossy(&p.stderr));
                                }
                                eprintln!(
                                    "[render-stock] FAULT at {:#x} ({:?}) pc={:#x} lr={:#x} x0={:#x} x1={:#x} x2={:#x} executed={} syscalls={}",
                                    f.addr, f.access, p.cpu.st.pc, p.cpu.st.x[30], p.cpu.st.x[0], p.cpu.st.x[1], p.cpu.st.x[2], p.cpu.executed, p.syscalls.len()
                                );
                                {
                                    let mut bt = vec![p.cpu.st.pc, p.cpu.st.x[30]];
                                    let mut fp = p.cpu.st.x[29];
                                    for _ in 0..12 {
                                        if fp < 0x1000 { break; }
                                        let next = p.cpu.mem.read64(fp).unwrap_or(0);
                                        let lr = p.cpu.mem.read64(fp + 8).unwrap_or(0);
                                        if lr == 0 { break; }
                                        bt.push(lr);
                                        if next <= fp { break; }
                                        fp = next;
                                    }
                                    eprintln!("[render-stock] fault bt={:x?}", bt);
                                }
                                for s in p.syscalls.iter().rev().take(25).rev() {
                                    eprintln!("  {:#x}: {}({}) -> {}", s.pc, s.name, s.number, s.result);
                                }
                                return ExitCode::FAILURE;
                            }
                            a64cpu::cpu::Stop::Undefined { pc, word } => {
                                eprintln!("[render-stock] UNDEFINED {word:#010x} at {pc:#x}");
                                return ExitCode::FAILURE;
                            }
                            a64cpu::cpu::Stop::Brk(imm) => {
                                if !p.stderr.is_empty() {
                                    eprint!("[stderr] {}", String::from_utf8_lossy(&p.stderr));
                                }
                                eprintln!(
                                    "[render-stock] BRK #{imm} at pc={:#x} lr={:#x} x0={:#x} x8={:#x}",
                                    p.cpu.st.pc, p.cpu.st.x[30], p.cpu.st.x[0], p.cpu.st.x[8]
                                );
                                for s in p.syscalls.iter().rev().take(25).rev() {
                                    eprintln!("  {:#x}: {}({}) -> {}", s.pc, s.name, s.number, s.result);
                                }
                                return ExitCode::FAILURE;
                            }
                            _ => {}
                        }
                    }
                    eprintln!(
                        "[render-stock] app={} frames={} fb={}x{} executed={} jit_blocks={} jit_retired={} exit={:?}",
                        guest_exec,
                        rendered_frames,
                        p.fb_width,
                        p.fb_height,
                        p.cpu.executed,
                        p.cpu.jit_compiled_blocks(),
                        p.cpu.jit_retired_instructions(),
                        p.exit_code
                    );
                    if !p.stderr.is_empty() {
                        eprint!("[stderr] {}", String::from_utf8_lossy(&p.stderr));
                    }
                    if rendered_frames == 0 || p.fb_width == 0 || p.fb_height == 0 {
                        for s in p.syscalls.iter().rev().take(25).rev() {
                            eprintln!("  {:#x}: {}({}) -> {}", s.pc, s.name, s.number, s.result);
                        }
                        return ExitCode::FAILURE;
                    }
                    if let Err(e) = uikit64::write_framebuffer_png(
                        Path::new(out_png),
                        p.fb_width,
                        p.fb_height,
                        &p.framebuffer,
                    ) {
                        eprintln!("write png failed: {e}");
                        return ExitCode::FAILURE;
                    }
                    println!("Rendered {}x{} PNG -> {out_png}", p.fb_width, p.fb_height);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("render-stock failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        [cmd, fw, guest_bin] if cmd == "probe-stock" => {
            let data = std::env::temp_dir().join("iphone8-cli-probe");
            match probe_stock_firmware_binary(Path::new(fw), &data, guest_bin, 500_000) {
                Ok(r) => {
                    println!("Binary: {}", r.binary);
                    println!("dyld_loaded: {}", r.dyld_loaded);
                    println!("shared_cache: {} @ {:#x}", r.shared_cache_magic, r.shared_cache_base);
                    println!("executed: {} instructions ({} resident 16K pages)", r.instructions, r.resident_pages);
                    println!("pc: {:#x} | stop: {}", r.pc, r.stop_reason);
                    println!("syscalls ({}):", r.syscalls.len());
                    for s in r.syscalls.iter().take(25) {
                        println!("  {:#x}: {}({}) -> {}", s.pc, s.name, s.number, s.result);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("probe-stock failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        [cmd, fw, guest_bin, rest @ ..] if cmd == "run-stock" => {
            let data = std::env::temp_dir().join("iphone8-cli-run-stock");
            let host_bin = if Path::new(guest_bin).is_file() {
                Path::new(guest_bin).to_path_buf()
            } else {
                Path::new(fw).join(guest_bin.trim_start_matches('/'))
            };
            let arg_refs: Vec<&str> = rest.iter().map(String::as_str).collect();
            match Process64::load(&host_bin, guest_bin, &arg_refs, Some(Path::new(fw)), &data) {
                Ok(mut p) => {
                    let stop = p.run_slice(50_000_000);
                    if !p.stdout.is_empty() {
                        print!("{}", String::from_utf8_lossy(&p.stdout));
                    }
                    if !p.stderr.is_empty() {
                        eprint!("{}", String::from_utf8_lossy(&p.stderr));
                    }
                    eprintln!(
                        "[run-stock] bin={} executed={} pages={} pc={:#x} stop={stop:?} exit={:?} syscalls={}",
                        guest_bin,
                        p.cpu.executed,
                        p.cpu.mem.resident_pages(),
                        p.cpu.st.pc,
                        p.exit_code,
                        p.syscalls.len()
                    );
                    if p.exit_code != Some(0) {
                        for s in p.syscalls.iter().rev().take(25).rev() {
                            eprintln!("  {:#x}: {}({}) -> {}", s.pc, s.name, s.number, s.result);
                        }
                        return ExitCode::FAILURE;
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("run-stock failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        [cmd, bin] if cmd == "run" => {
            let data = std::env::temp_dir().join("iphone8-cli-run");
            match Process64::load(Path::new(bin), bin, &[], None, &data) {
                Ok(mut p) => {
                    let stop = p.run_slice(5_000_000);
                    if !p.stdout.is_empty() {
                        print!("{}", String::from_utf8_lossy(&p.stdout));
                    }
                    if !p.stderr.is_empty() {
                        eprint!("{}", String::from_utf8_lossy(&p.stderr));
                    }
                    println!("executed={} stop={stop:?} exit={:?}", p.cpu.executed, p.exit_code);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("run failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("usage:\n  darwin64 run <arm64-macho>\n  darwin64 probe-stock <firmware_root> <guest_path>");
            ExitCode::from(2)
        }
    }
}
