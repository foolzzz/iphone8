use darwin64::runtime::{probe_stock_firmware_binary, Process64};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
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
