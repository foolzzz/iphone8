use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=guest/uikit64_bridge.c");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let src = manifest_dir.join("guest/uikit64_bridge.c");
    let obj = out_dir.join("uikit64_bridge.o");
    let bin = out_dir.join("uikit64_bridge");

    let cc = Command::new("xcrun")
        .env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args([
            "clang",
            "-target",
            "arm64-apple-ios11.0",
            "-isysroot",
            "/var/empty",
            "-O2",
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-builtin",
            "-c",
        ])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status()
        .expect("failed to invoke xcrun clang for uikit64_bridge");
    assert!(cc.success(), "clang failed compiling guest/uikit64_bridge.c");

    let mut ld = Command::new("xcrun");
    ld.env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args([
            "ld",
            "-arch",
            "arm64",
            "-static",
            "-ios_version_min",
            "11.0",
            "-e",
            "_ip8_uikit_main_hook",
            "-segaddr",
            "__TEXT",
            "0x150000000",
        ])
        .arg(&obj)
        .arg("-o")
        .arg(&bin);
    let status = ld
        .status()
        .expect("failed to invoke xcrun ld for uikit64_bridge");
    assert!(status.success(), "ld failed linking uikit64_bridge");
}
