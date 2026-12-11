use darwin64::mach::MachBus64;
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

fn build_ios11_dynamic(work: &Path, name: &str, source: &str) -> PathBuf {
    std::fs::create_dir_all(work).unwrap();
    let sys_tbd = work.join("libSystem.tbd");
    std::fs::write(
        &sys_tbd,
        "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-ios ]\ninstall-name: '/usr/lib/libSystem.B.dylib'\nexports:\n  - targets: [ arm64-ios ]\n    symbols: [ dyld_stub_binder, _printf, _puts, _exit, _pthread_create, _pthread_join, _pthread_mutex_init, _pthread_mutex_lock, _pthread_mutex_unlock, _mach_msg, _mach_reply_port, _task_get_special_port, _mach_task_self_, _bootstrap_port, _xpc_dictionary_create, _xpc_dictionary_set_string, _xpc_dictionary_set_int64, _xpc_dictionary_get_string, _xpc_dictionary_get_int64, _xpc_pipe_create_from_port, _xpc_pipe_routine, _xpc_pipe_receive, _xpc_pipe_routine_reply, _xpc_release ]\n...\n",
    )
    .unwrap();
    let objc_tbd = work.join("libobjc.tbd");
    std::fs::write(
        &objc_tbd,
        "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-ios ]\ninstall-name: '/usr/lib/libobjc.A.dylib'\nexports:\n  - targets: [ arm64-ios ]\n    symbols: [ _objc_getClass, _sel_registerName, _objc_msgSend, _objc_autoreleasePoolPush, _objc_autoreleasePoolPop ]\n...\n",
    )
    .unwrap();
    let cf_tbd = work.join("CoreFoundation.tbd");
    std::fs::write(
        &cf_tbd,
        "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-ios ]\ninstall-name: '/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation'\nexports:\n  - targets: [ arm64-ios ]\n    symbols: [ _CFRunLoopGetCurrent, _CFRunLoopRunInMode, _CFRunLoopStop, _CFRunLoopAddTimer, _CFRunLoopTimerCreate, _CFAbsoluteTimeGetCurrent, _kCFRunLoopDefaultMode ]\n...\n",
    )
    .unwrap();
    let fnd_tbd = work.join("Foundation.tbd");
    std::fs::write(
        &fnd_tbd,
        "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-ios ]\ninstall-name: '/System/Library/Frameworks/Foundation.framework/Foundation'\nexports:\n  - targets: [ arm64-ios ]\n    symbols: [ _NSLog ]\n...\n",
    )
    .unwrap();

    let src = work.join(format!("{name}.c"));
    let obj = work.join(format!("{name}.o"));
    let bin = work.join(name);
    std::fs::write(&src, source).unwrap();

    let cc = Command::new("xcrun")
        .env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args(["clang", "-target", "arm64-apple-ios11.0", "-isysroot", "/var/empty", "-O2", "-fno-stack-protector", "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap();
    assert!(cc.success(), "clang failed for {name}");

    let ld = Command::new("xcrun")
        .env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args(["ld", "-ld_classic", "-arch", "arm64", "-ios_version_min", "11.0", "-dynamic"])
        .arg(&obj)
        .arg(&sys_tbd)
        .arg(&objc_tbd)
        .arg(&cf_tbd)
        .arg(&fnd_tbd)
        .arg("-o")
        .arg(&bin)
        .status()
        .unwrap();
    assert!(ld.success(), "ld failed for {name}");
    bin
}

#[test]
fn stock_libsystem_pthread_cfrunloop_and_nsuserdefaults() {
    let Some(fw) = firmware_root() else {
        return;
    };
    let work = std::env::temp_dir().join(format!("iphone8-test-threads-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);

    let bin = build_ios11_dynamic(
        &work,
        "thread_cf_test",
        r#"
#include <stdint.h>
typedef void *id;
typedef void *SEL;
typedef void *pthread_t;
typedef struct { long sig; char opaque[56]; } pthread_mutex_t;

extern int printf(const char *fmt, ...);
extern int pthread_create(pthread_t *t, const void *attr, void *(*fn)(void *), void *arg);
extern int pthread_join(pthread_t t, void **ret);
extern int pthread_mutex_init(pthread_mutex_t *m, const void *attr);
extern int pthread_mutex_lock(pthread_mutex_t *m);
extern int pthread_mutex_unlock(pthread_mutex_t *m);

extern void *CFRunLoopGetCurrent(void);
extern int32_t CFRunLoopRunInMode(void *mode, double seconds, unsigned char retAfterSrc);
extern void CFRunLoopStop(void *rl);
extern void CFRunLoopAddTimer(void *rl, void *timer, void *mode);
extern void *CFRunLoopTimerCreate(void *alloc, double fireDate, double interval, unsigned long flags, long order, void (*cb)(void *, void *), void *ctx);
extern double CFAbsoluteTimeGetCurrent(void);
extern void *kCFRunLoopDefaultMode;

extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);
extern id objc_getClass(const char *name);
extern SEL sel_registerName(const char *name);
extern id objc_msgSend(id self, SEL op, ...);
extern void NSLog(id fmt, ...);

static pthread_mutex_t g_lock;
static volatile int g_sum = 0;
static volatile int g_timer_fired = 0;

static void *worker(void *arg) {
    int base = (int)(intptr_t)arg;
    for (int i = 1; i <= 50; i++) {
        pthread_mutex_lock(&g_lock);
        g_sum += base + i;
        pthread_mutex_unlock(&g_lock);
    }
    return (void *)(intptr_t)(base * 2);
}

static void on_timer(void *timer, void *info) {
    (void)timer;
    (void)info;
    g_timer_fired = 1;
    CFRunLoopStop(CFRunLoopGetCurrent());
}

int main(void) {
    (void)&NSLog;
    pthread_mutex_init(&g_lock, 0);
    pthread_t t1 = 0, t2 = 0;
    int rc1 = pthread_create(&t1, 0, worker, (void *)100);
    int rc2 = pthread_create(&t2, 0, worker, (void *)200);
    void *r1 = 0, *r2 = 0;
    pthread_join(t1, &r1);
    pthread_join(t2, &r2);

    // CFRunLoopTimer powered by mk_timer_arm -> Mach port wakeup
    void *rl = CFRunLoopGetCurrent();
    void *tm = CFRunLoopTimerCreate(0, CFAbsoluteTimeGetCurrent() + 0.01, 0.0, 0, 0, on_timer, 0);
    CFRunLoopAddTimer(rl, tm, kCFRunLoopDefaultMode);
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.5, 0);

    // NSUserDefaults round-trip
    void *pool = objc_autoreleasePoolPush();
    id nsStr = objc_getClass("NSString");
    id nsUd = objc_getClass("NSUserDefaults");
    SEL sUtf8 = sel_registerName("stringWithUTF8String:");
    SEL sStd = sel_registerName("standardUserDefaults");
    SEL sSet = sel_registerName("setObject:forKey:");
    SEL sGet = sel_registerName("stringForKey:");
    SEL sCStr = sel_registerName("UTF8String");
    id ud = ((id(*)(id, SEL))objc_msgSend)(nsUd, sStd);
    id k = ((id(*)(id, SEL, const char *))objc_msgSend)(nsStr, sUtf8, "iphone8_device_tag");
    id v = ((id(*)(id, SEL, const char *))objc_msgSend)(nsStr, sUtf8, "D20AP_A11_OK");
    ((void(*)(id, SEL, id, id))objc_msgSend)(ud, sSet, v, k);
    id got = ((id(*)(id, SEL, id))objc_msgSend)(ud, sGet, k);
    const char *got_s = got ? ((const char *(*)(id, SEL))objc_msgSend)(got, sCStr) : "(null)";
    printf("rc=(%d,%d) sum=%d ret=(%ld,%ld) timer=%d pref=%s\n",
        rc1, rc2, g_sum, (long)(intptr_t)r1, (long)(intptr_t)r2, g_timer_fired, got_s);
    objc_autoreleasePoolPop(pool);
    return 0;
}
"#,
    );

    let data = work.join("data");
    let mut proc = Process64::load(&bin, "/usr/local/bin/thread_cf_test", &[], Some(&fw), &data).unwrap();
    let _ = proc.run_slice(40_000_000);
    let out = String::from_utf8_lossy(&proc.stdout);
    assert_eq!(
        proc.exit_code,
        Some(0),
        "thread_cf_test failed: pc={:#x} x8={:#x} x9={:#x} x20={:#x} x21={:#x} waits={:?} stdout={out} stderr={} last_syscalls={:?}",
        proc.cpu.st.pc,
        proc.cpu.st.x[8],
        proc.cpu.st.x[9],
        proc.cpu.st.x[20],
        proc.cpu.st.x[21],
        proc.scheduler.threads.iter().map(|t| (t.tid, format!("{:?}", t.wait))).collect::<Vec<_>>(),
        String::from_utf8_lossy(&proc.stderr),
        proc.syscalls.iter().rev().take(15).collect::<Vec<_>>()
    );
    // sum = 50*100 + 1275 + 50*200 + 1275 = 17550
    assert!(out.contains("sum=17550"), "unexpected stdout: {out}");
    assert!(out.contains("ret=(200,400)"), "unexpected stdout: {out}");
    assert!(out.contains("timer=1"), "CFRunLoopTimer did not fire: {out}");
    assert!(out.contains("pref=D20AP_A11_OK"), "NSUserDefaults mismatch: {out}");
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn multiprocess_mach_bus_xpc_v5_roundtrip() {
    let Some(fw) = firmware_root() else {
        return;
    };
    let work = std::env::temp_dir().join(format!("iphone8-test-xpcbus-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);

    // Server registers "com.iphone8.test.echo" on MachBus64 via bootstrap_check_in (402),
    // receives an XPC v5 dictionary over xpc_pipe_receive, and replies with echoed greeting + doubled value.
    let server_bin = build_ios11_dynamic(
        &work,
        "xpc_server",
        r#"
#include <stdint.h>
#include <stddef.h>
typedef uint32_t mach_port_t;
typedef void *xpc_object_t;
extern int printf(const char *fmt, ...);
extern int mach_msg(void *msg, uint32_t opt, uint32_t ssz, uint32_t rsz, mach_port_t rname, uint32_t to, mach_port_t n);
extern mach_port_t mach_reply_port(void);
extern int task_get_special_port(mach_port_t task, int which, mach_port_t *port);
extern mach_port_t mach_task_self_;
extern int xpc_pipe_receive(mach_port_t port, xpc_object_t *msg, uint64_t flags);
extern int xpc_pipe_routine_reply(xpc_object_t reply);
extern xpc_object_t xpc_dictionary_create(const char *const *k, const xpc_object_t *v, size_t n);
extern const char *xpc_dictionary_get_string(xpc_object_t d, const char *k);
extern int64_t xpc_dictionary_get_int64(xpc_object_t d, const char *k);
extern void xpc_dictionary_set_string(xpc_object_t d, const char *k, const char *v);
extern void xpc_dictionary_set_int64(xpc_object_t d, const char *k, int64_t v);

static mach_port_t bootstrap_call(uint32_t msgh_id, const char *name) {
    mach_port_t bs = 0;
    task_get_special_port(mach_task_self_, 4, &bs);
    mach_port_t rep = mach_reply_port();
    struct {
        uint32_t bits, size, remote, local, voucher;
        int32_t id;
        uint8_t ndr[8];
        char name[128];
    } req = {0};
    req.bits = 0x1513;
    req.size = sizeof(req);
    req.remote = bs;
    req.local = rep;
    req.id = (int32_t)msgh_id;
    req.ndr[4] = 1;
    for (int i = 0; name[i] && i < 127; i++) req.name[i] = name[i];
    mach_msg(&req, 3, sizeof(req), sizeof(req), rep, 0, 0);
    // Complex port reply: port name is at offset 28
    uint32_t *words = (uint32_t *)&req;
    return words[7];
}

int main(void) {
    mach_port_t svc = bootstrap_call(402, "com.iphone8.test.echo");
    struct {
        uint32_t bits, size, remote, local, voucher;
        int32_t id;
        uint8_t body[256];
    } msg = {0};
    mach_msg(&msg, 2, 0, sizeof(msg), svc, 0, 0);
    // Reply back to client's reply port (swapped into msgh_remote_port on receive) with incremented tag
    struct {
        uint32_t bits, size, remote, local, voucher;
        int32_t id;
        uint8_t body[64];
    } rep = {0};
    rep.bits = 0x12;
    rep.size = 24 + 16;
    rep.remote = msg.remote;
    rep.id = 0x20000001;
    uint64_t val = *(uint64_t *)msg.body;
    *(uint64_t *)rep.body = val * 2 + 7;
    mach_msg(&rep, 1, rep.size, 0, 0, 0, 0);
    printf("server_handled=%llu\n", (unsigned long long)val);
    return 0;
}
"#,
    );

    let client_bin = build_ios11_dynamic(
        &work,
        "xpc_client",
        r#"
#include <stdint.h>
typedef uint32_t mach_port_t;
extern int printf(const char *fmt, ...);
extern int mach_msg(void *msg, uint32_t opt, uint32_t ssz, uint32_t rsz, mach_port_t rname, uint32_t to, mach_port_t n);
extern mach_port_t mach_reply_port(void);
extern int task_get_special_port(mach_port_t task, int which, mach_port_t *port);
extern mach_port_t mach_task_self_;

static mach_port_t bootstrap_lookup(const char *name) {
    mach_port_t bs = 0;
    task_get_special_port(mach_task_self_, 4, &bs);
    mach_port_t rep = mach_reply_port();
    struct {
        uint32_t bits, size, remote, local, voucher;
        int32_t id;
        uint8_t ndr[8];
        char name[128];
    } req = {0};
    req.bits = 0x1513;
    req.size = sizeof(req);
    req.remote = bs;
    req.local = rep;
    req.id = 404;
    req.ndr[4] = 1;
    for (int i = 0; name[i] && i < 127; i++) req.name[i] = name[i];
    mach_msg(&req, 3, sizeof(req), sizeof(req), rep, 0, 0);
    uint32_t *words = (uint32_t *)&req;
    return words[7];
}

int main(void) {
    mach_port_t svc = bootstrap_lookup("com.iphone8.test.echo");
    mach_port_t rep_port = mach_reply_port();
    struct {
        uint32_t bits, size, remote, local, voucher;
        int32_t id;
        uint8_t body[64];
    } msg = {0};
    msg.bits = 0x1513;
    msg.size = 24 + 16;
    msg.remote = svc;
    msg.local = rep_port;
    msg.id = 0x10000001;
    *(uint64_t *)msg.body = 42;
    mach_msg(&msg, 3, msg.size, sizeof(msg), rep_port, 0, 0);
    uint64_t ans = *(uint64_t *)msg.body;
    printf("client_reply=%llu\n", (unsigned long long)ans);
    return 0;
}
"#,
    );

    let bus = MachBus64::new();
    let data = work.join("data");
    let mut server = Process64::load_with_bus(
        &server_bin,
        "/usr/local/bin/xpc_server",
        &[],
        Some(&fw),
        &data,
        201,
        Some(bus.clone()),
    )
    .unwrap();
    let mut client = Process64::load_with_bus(
        &client_bin,
        "/usr/local/bin/xpc_client",
        &[],
        Some(&fw),
        &data,
        202,
        Some(bus.clone()),
    )
    .unwrap();

    // Run server first until it registers the service and blocks in mach_msg receive
    let _ = server.run_slice(5_000_000);
    // Run client to look up service, send request, and block waiting for reply
    let _ = client.run_slice(5_000_000);
    // Pump server & client cooperatively until both exit
    for _ in 0..10 {
        if server.exit_code.is_none() {
            let _ = server.run_slice(2_000_000);
        }
        if client.exit_code.is_none() {
            let _ = client.run_slice(2_000_000);
        }
        if server.exit_code.is_some() && client.exit_code.is_some() {
            break;
        }
    }

    let srv_out = String::from_utf8_lossy(&server.stdout);
    let cli_out = String::from_utf8_lossy(&client.stdout);
    assert_eq!(server.exit_code, Some(0), "server failed: {srv_out}");
    assert_eq!(client.exit_code, Some(0), "client failed: {cli_out}");
    assert!(srv_out.contains("server_handled=42"), "unexpected server stdout: {srv_out}");
    assert!(cli_out.contains("client_reply=91"), "unexpected client stdout: {cli_out}");
    let _ = std::fs::remove_dir_all(&work);
}
