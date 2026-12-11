use darwin64::runtime::Process64;
use std::path::{Path, PathBuf};
use std::process::Command;

fn firmware_root() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let fw = PathBuf::from(home).join(".iphone8/Firmware/ios11-15G77");
    if fw.join("System/Library/CoreServices/SystemVersion.plist").is_file()
        && fw.join("System/Library/Caches/com.apple.dyld/dyld_shared_cache_arm64").is_file()
    {
        Some(fw)
    } else {
        None
    }
}

#[test]
fn stock_ios11_df_executes_to_exit_zero() {
    let Some(fw) = firmware_root() else {
        return;
    };
    let data = std::env::temp_dir().join("iphone8-test-df");
    let host_bin = fw.join("bin/df");
    let mut proc = Process64::load(&host_bin, "/bin/df", &[], Some(&fw), &data).unwrap();
    let _ = proc.run_slice(5_000_000);
    let out = String::from_utf8_lossy(&proc.stdout);
    assert_eq!(proc.exit_code, Some(0), "df stderr={}", String::from_utf8_lossy(&proc.stderr));
    assert!(out.contains("Filesystem"), "unexpected df stdout: {out}");
    assert!(out.contains("/dev/disk0s1s1"), "unexpected df stdout: {out}");
}

#[test]
fn stock_ios11_vm_stat_reports_16k_pages() {
    let Some(fw) = firmware_root() else {
        return;
    };
    let data = std::env::temp_dir().join("iphone8-test-vmstat");
    let host_bin = fw.join("usr/bin/vm_stat");
    let mut proc = Process64::load(&host_bin, "/usr/bin/vm_stat", &[], Some(&fw), &data).unwrap();
    let _ = proc.run_slice(5_000_000);
    let out = String::from_utf8_lossy(&proc.stdout);
    assert_eq!(proc.exit_code, Some(0), "vm_stat stderr={}", String::from_utf8_lossy(&proc.stderr));
    assert!(
        out.contains("Mach Virtual Memory Statistics: (page size of 16384 bytes)"),
        "unexpected vm_stat stdout: {out}"
    );
}

#[test]
fn dynamic_objc_foundation_reads_system_version_plist() {
    let Some(fw) = firmware_root() else {
        return;
    };
    let work = std::env::temp_dir().join(format!("iphone8-test-foundation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();

    std::fs::write(
        work.join("libSystem.tbd"),
        "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-ios ]\ninstall-name: '/usr/lib/libSystem.B.dylib'\nexports:\n  - targets: [ arm64-ios ]\n    symbols: [ dyld_stub_binder, _printf, _puts, _exit ]\n...\n",
    )
    .unwrap();
    std::fs::write(
        work.join("libobjc.tbd"),
        "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-ios ]\ninstall-name: '/usr/lib/libobjc.A.dylib'\nexports:\n  - targets: [ arm64-ios ]\n    symbols: [ _objc_getClass, _sel_registerName, _objc_msgSend, _objc_autoreleasePoolPush, _objc_autoreleasePoolPop ]\n...\n",
    )
    .unwrap();
    std::fs::write(
        work.join("Foundation.tbd"),
        "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-ios ]\ninstall-name: '/System/Library/Frameworks/Foundation.framework/Foundation'\nexports:\n  - targets: [ arm64-ios ]\n    symbols: [ _NSLog ]\n...\n",
    )
    .unwrap();

    let src = work.join("test.c");
    std::fs::write(
        &src,
        r#"
typedef void *id;
typedef void *SEL;
extern int printf(const char *fmt, ...);
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);
extern id objc_getClass(const char *name);
extern SEL sel_registerName(const char *name);
extern id objc_msgSend(id self, SEL op, ...);
extern void NSLog(id fmt, ...);

int main(void) {
    (void)&NSLog;
    void *pool = objc_autoreleasePoolPush();
    id nsStringCls = objc_getClass("NSString");
    id nsDictCls = objc_getClass("NSDictionary");
    SEL sWithUtf8 = sel_registerName("stringWithUTF8String:");
    SEL sDictWithFile = sel_registerName("dictionaryWithContentsOfFile:");
    SEL sObjForKey = sel_registerName("objectForKey:");
    SEL sUtf8 = sel_registerName("UTF8String");
    id path = ((id(*)(id, SEL, const char *))objc_msgSend)(
        nsStringCls, sWithUtf8, "/System/Library/CoreServices/SystemVersion.plist");
    id dict = ((id(*)(id, SEL, id))objc_msgSend)(nsDictCls, sDictWithFile, path);
    id kVer = ((id(*)(id, SEL, const char *))objc_msgSend)(nsStringCls, sWithUtf8, "ProductVersion");
    id kBuild = ((id(*)(id, SEL, const char *))objc_msgSend)(nsStringCls, sWithUtf8, "ProductBuildVersion");
    id ver = ((id(*)(id, SEL, id))objc_msgSend)(dict, sObjForKey, kVer);
    id build = ((id(*)(id, SEL, id))objc_msgSend)(dict, sObjForKey, kBuild);
    const char *ver_s = ver ? ((const char *(*)(id, SEL))objc_msgSend)(ver, sUtf8) : "(null)";
    const char *build_s = build ? ((const char *(*)(id, SEL))objc_msgSend)(build, sUtf8) : "(null)";
    printf("ProductVersion=%s ProductBuildVersion=%s\n", ver_s, build_s);
    objc_autoreleasePoolPop(pool);
    return 0;
}
"#,
    )
    .unwrap();

    let obj = work.join("test.o");
    let bin = work.join("foundation_test");
    let cc = Command::new("xcrun")
        .env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args(["clang", "-target", "arm64-apple-ios11.0", "-isysroot", "/var/empty", "-O2", "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap();
    assert!(cc.success(), "clang failed");

    let ld = Command::new("xcrun")
        .env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args(["ld", "-ld_classic", "-arch", "arm64", "-ios_version_min", "11.0", "-dynamic"])
        .arg(&obj)
        .arg(work.join("libSystem.tbd"))
        .arg(work.join("libobjc.tbd"))
        .arg(work.join("Foundation.tbd"))
        .arg("-o")
        .arg(&bin)
        .status()
        .unwrap();
    assert!(ld.success(), "ld failed");

    let data = work.join("data");
    let mut proc = Process64::load(&bin, "/usr/local/bin/foundation_test", &[], Some(&fw), &data).unwrap();
    let _ = proc.run_slice(15_000_000);
    let out = String::from_utf8_lossy(&proc.stdout);
    assert_eq!(proc.exit_code, Some(0), "foundation test failed: pc={:#x}", proc.cpu.st.pc);
    assert!(
        out.contains("ProductVersion=11.4.1 ProductBuildVersion=15G77"),
        "unexpected foundation stdout: {out}"
    );
    let _ = std::fs::remove_dir_all(&work);
}

#[allow(dead_code)]
fn _unused_path_ref(_: &Path) {}
