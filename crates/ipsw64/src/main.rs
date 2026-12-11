use ipsw64::{extract_ipsw_macos, FirmwareInfo};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, path] if cmd == "inspect" => match FirmwareInfo::inspect(Path::new(path)) {
            Ok(info) => {
                println!(
                    "{} {} ({}) | dyld={} | shared_cache={} ({:.1} MB)",
                    info.product_name,
                    info.product_version,
                    info.product_build,
                    info.has_dyld,
                    info.has_shared_cache,
                    info.shared_cache_bytes as f64 / 1e6
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("inspect failed: {e}");
                ExitCode::FAILURE
            }
        },
        [cmd, ipsw, dest] if cmd == "extract" => {
            match extract_ipsw_macos(Path::new(ipsw), Path::new(dest)) {
                Ok(info) => {
                    println!(
                        "Installed {} {} ({}) -> {}",
                        info.product_name,
                        info.product_version,
                        info.product_build,
                        info.root.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("extract failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("usage:\n  ipsw64 inspect <firmware_root>\n  ipsw64 extract <restore.ipsw> <destination>");
            ExitCode::from(2)
        }
    }
}
