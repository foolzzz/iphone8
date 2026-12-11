use darwin64::runtime::{GuestInputEvent, Process64};
use darwin64::uikit64;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn firmware_root() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".iphone8/Firmware/ios11-15G77");
    let cache = p.join("System/Library/Caches/com.apple.dyld/dyld_shared_cache_arm64");
    if cache.is_file() {
        Some(p)
    } else {
        None
    }
}

fn run_until_frames(proc: &mut Process64, target_frames: u32, max_insns: u64) -> u32 {
    let mut frames = 0u32;
    let mut spent = 0u64;
    let mut idle_slices = 0u32;
    while spent < max_insns && frames < target_frames && proc.exit_code.is_none() {
        let before = proc.cpu.executed;
        let stop = proc.run_slice(30_000_000);
        let delta = proc.cpu.executed.saturating_sub(before);
        spent += delta.max(1);
        if delta == 0 {
            idle_slices += 1;
            if idle_slices >= 15 {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        } else {
            idle_slices = 0;
        }
        if proc.frame_dirty {
            proc.frame_dirty = false;
            frames += 1;
        }
        assert!(
            !matches!(
                stop,
                a64cpu::cpu::Stop::Fault(_)
                    | a64cpu::cpu::Stop::Undefined { .. }
                    | a64cpu::cpu::Stop::Brk(_)
            ),
            "unexpected CPU stop {stop:?} at pc={:#x}",
            proc.cpu.st.pc
        );
    }
    frames
}

fn distinct_rgb_colors(fb: &[u32]) -> usize {
    let mut set = HashSet::new();
    for &px in fb.iter().step_by(7) {
        set.insert(px & 0x00ff_ffff);
        if set.len() >= 256 {
            break;
        }
    }
    set.len()
}

fn non_background_pixels(fb: &[u32]) -> usize {
    let bg = fb[fb.len() / 2] & 0x00ff_ffff;
    fb.iter().filter(|&&px| (px & 0x00ff_ffff) != bg).count()
}

fn pixel_diff_count(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

#[test]
fn stock_uikit_apps_render_retina_750x1334() {
    let Some(fw) = firmware_root() else {
        eprintln!("skipping stock_uikit_apps_render_retina_750x1334: 15G77 firmware not installed");
        return;
    };

    let apps = [
        "/Applications/FTMInternal-4.app/FTMInternal-4",
        "/Applications/FieldTest.app/FieldTest",
        "/Applications/Print Center.app/Print Center",
        "/Applications/iAdOptOut.app/iAdOptOut",
    ];

    for guest_app in apps {
        let host_bin = fw.join(guest_app.trim_start_matches('/'));
        assert!(host_bin.is_file(), "missing stock app binary: {}", host_bin.display());
        let data_dir = std::env::temp_dir().join(format!(
            "iphone8-test-uikit-{}",
            host_bin.file_name().unwrap().to_string_lossy().replace(' ', "_")
        ));
        let mut proc = Process64::load(&host_bin, guest_app, &[], Some(&fw), &data_dir)
            .expect("load stock UIKit app");
        let frames = run_until_frames(&mut proc, 2, 350_000_000);
        assert!(
            frames >= 1,
            "{guest_app} rendered 0 frames (executed={})",
            proc.cpu.executed
        );
        assert_eq!(proc.fb_width, 750, "{guest_app} width");
        assert_eq!(proc.fb_height, 1334, "{guest_app} height");
        assert_eq!(proc.framebuffer.len(), 750 * 1334);
        let colors = distinct_rgb_colors(&proc.framebuffer);
        let fg = non_background_pixels(&proc.framebuffer);
        assert!(
            colors >= 16,
            "{guest_app} rendered too few colors ({colors}) — possible blank frame"
        );
        assert!(
            fg >= 5_000,
            "{guest_app} has too few non-background pixels ({fg})"
        );
    }
}

#[test]
fn stock_uikit_ftminternal_interactive_touch_navigation() {
    let Some(fw) = firmware_root() else {
        eprintln!("skipping stock_uikit_ftminternal_interactive_touch_navigation: 15G77 firmware not installed");
        return;
    };

    let guest_app = "/Applications/FTMInternal-4.app/FTMInternal-4";
    let host_bin = fw.join(guest_app.trim_start_matches('/'));
    let data_dir = std::env::temp_dir().join("iphone8-test-uikit-ftm-touch");
    let mut proc = Process64::load(&host_bin, guest_app, &[], Some(&fw), &data_dir)
        .expect("load stock FTMInternal-4.app");

    let boot_frames = run_until_frames(&mut proc, 2, 350_000_000);
    assert!(boot_frames >= 1, "FTMInternal-4 failed to render initial frame");
    assert_eq!((proc.fb_width, proc.fb_height), (750, 1334));
    let before_fb = proc.framebuffer.clone();

    if std::env::var_os("IP8_DUMP_TEST_PNG").is_some() {
        let _ = uikit64::write_framebuffer_png(Path::new("/tmp/ftm_before.png"), 750, 1334, &before_fb);
    }

    // Tap "Device Info" row (row 0 below the 64pt navigation bar -> x=187, y=86 pt)
    proc.push_input(GuestInputEvent {
        kind: 1,
        phase: 1,
        x: 187.0,
        y: 86.0,
    });
    proc.push_input(GuestInputEvent {
        kind: 1,
        phase: 6,
        x: 187.0,
        y: 86.0,
    });

    let after_frames = run_until_frames(&mut proc, 2, 200_000_000);
    assert!(
        after_frames >= 1,
        "FTMInternal-4 did not render after touch tap"
    );
    let after_fb = proc.framebuffer.clone();
    if std::env::var_os("IP8_DUMP_TEST_PNG").is_some() {
        let _ = uikit64::write_framebuffer_png(Path::new("/tmp/ftm_after.png"), 750, 1334, &after_fb);
    }

    let diff = pixel_diff_count(&before_fb, &after_fb);
    assert!(
        diff >= 1_000,
        "expected visible UI change after tapping 'Device Info' row, got only {diff} changed pixels"
    );
}

#[test]
fn stock_uikit_fieldtest_sustained_multiframe() {
    let Some(fw) = firmware_root() else {
        eprintln!("skipping stock_uikit_fieldtest_sustained_multiframe: 15G77 firmware not installed");
        return;
    };

    let guest_app = "/Applications/FieldTest.app/FieldTest";
    let host_bin = fw.join(guest_app.trim_start_matches('/'));
    let data_dir = std::env::temp_dir().join("iphone8-test-uikit-fieldtest-sustained");
    let mut proc = Process64::load(&host_bin, guest_app, &[], Some(&fw), &data_dir)
        .expect("load stock FieldTest.app");

    // Run past the former ~143.9M / frame-3 CFMessagePortCreateLocal NULL-deref fault.
    let mut frames = 0u32;
    let mut idle_slices = 0u32;
    while (frames < 6 || proc.cpu.executed < 250_000_000)
        && proc.cpu.executed < 600_000_000
        && proc.exit_code.is_none()
    {
        let before = proc.cpu.executed;
        let stop = proc.run_slice(30_000_000);
        let delta = proc.cpu.executed.saturating_sub(before);
        if delta == 0 {
            idle_slices += 1;
            if idle_slices >= 40 {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        } else {
            idle_slices = 0;
        }
        if proc.frame_dirty {
            proc.frame_dirty = false;
            frames += 1;
        }
        assert!(
            !matches!(
                stop,
                a64cpu::cpu::Stop::Fault(_)
                    | a64cpu::cpu::Stop::Undefined { .. }
                    | a64cpu::cpu::Stop::Brk(_)
            ),
            "FieldTest.app faulted: {stop:?} at pc={:#x} lr={:#x} executed={}",
            proc.cpu.st.pc,
            proc.cpu.st.x[30],
            proc.cpu.executed
        );
    }

    assert!(
        frames >= 6,
        "FieldTest.app only rendered {frames} frames (executed={})",
        proc.cpu.executed
    );
    assert_eq!((proc.fb_width, proc.fb_height), (750, 1334));
    assert!(
        distinct_rgb_colors(&proc.framebuffer) >= 16,
        "FieldTest.app rendered blank frame"
    );
    assert!(
        proc.scheduler.threads.len() <= 64,
        "expected reclaimed thread table, got {} slots",
        proc.scheduler.threads.len()
    );
}

#[test]
fn vm_allocator_wraparound_and_workq_thread_reclamation() {
    use std::process::Command;

    let work = std::env::temp_dir().join("iphone8-test-vm-wrap-wq");
    let _ = std::fs::create_dir_all(&work);
    let src = work.join("stress.c");
    let obj = work.join("stress.o");
    let bin = work.join("stress");

    let c_code = r#"
#include <stdint.h>

static inline int64_t svc80(int64_t num, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5) {
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uint64_t x2 __asm__("x2") = a2;
    register uint64_t x3 __asm__("x3") = a3;
    register uint64_t x4 __asm__("x4") = a4;
    register uint64_t x5 __asm__("x5") = a5;
    register int64_t x16 __asm__("x16") = num;
    __asm__ volatile("svc #0x80" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x16) : "memory", "cc");
    return (int64_t)x0;
}

static volatile uint64_t g_wq_done = 0;

static void wq_entry(void) {
    __sync_fetch_and_add(&g_wq_done, 1);
    /* WQOPS_THREAD_RETURN (0x04) */
    svc80(368, 0x04, 0, 0, 0, 0, 0);
    for (;;) {}
}

void _start(void) {
    /* 1. Allocate a sentinel page and write a known magic value. */
    uint64_t sentinel_va = 0;
    if (svc80(-10, 0x10b, (uint64_t)&sentinel_va, 16384, 1, 0, 0) != 0) {
        svc80(1, 10, 0, 0, 0, 0, 0);
    }
    *(volatile uint64_t *)sentinel_va = 0xfeedfacecafebeefULL;

    /* 2. Allocate & deallocate 16 MiB x 4200 = 67.2 GiB (> 48 GiB MMAP window). */
    const uint64_t chunk = 16ULL * 1024ULL * 1024ULL;
    for (int i = 0; i < 4200; i++) {
        uint64_t va = 0;
        if (svc80(-10, 0x10b, (uint64_t)&va, chunk, 1, 0, 0) != 0 || va == 0) {
            svc80(1, 20, 0, 0, 0, 0, 0);
        }
        *(volatile uint64_t *)va = (uint64_t)i;
        if (*(volatile uint64_t *)sentinel_va != 0xfeedfacecafebeefULL) {
            svc80(1, 21, 0, 0, 0, 0, 0);
        }
        if (svc80(-12, 0x10b, va, chunk, 0, 0, 0) != 0) {
            svc80(1, 22, 0, 0, 0, 0, 0);
        }
    }

    /* 3. Register wqthread and spawn/return 240 workq threads, verifying stack & slot reuse. */
    svc80(366, (uint64_t)wq_entry, (uint64_t)wq_entry, 16384, 0, 0, 0);
    for (int i = 0; i < 240; i++) {
        svc80(368, 0x20, 0, 1, 0x15, 0, 0);
        while (g_wq_done < (uint64_t)(i + 1)) {
            svc80(-61, 0, 0, 0, 0, 0, 0);
        }
    }

    if (*(volatile uint64_t *)sentinel_va != 0xfeedfacecafebeefULL) {
        svc80(1, 30, 0, 0, 0, 0, 0);
    }
    svc80(1, 0, 0, 0, 0, 0, 0);
}
"#;
    std::fs::write(&src, c_code).unwrap();

    let cc = Command::new("xcrun")
        .env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args(["clang", "-target", "arm64-apple-ios11.0", "-isysroot", "/var/empty", "-O2", "-ffreestanding", "-fno-stack-protector", "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status()
        .expect("run xcrun clang");
    assert!(cc.success(), "clang failed");

    let ld = Command::new("xcrun")
        .env_remove("SDKROOT")
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .args(["ld", "-arch", "arm64", "-static", "-ios_version_min", "11.0", "-e", "__start"])
        .arg(&obj)
        .arg("-o")
        .arg(&bin)
        .status()
        .expect("run xcrun ld");
    assert!(ld.success(), "ld failed");

    let data_dir = work.join("data");
    let mut proc = Process64::load(&bin, "/stress", &[], None, &data_dir).expect("load stress binary");
    let stop = proc.run_slice(50_000_000);
    assert_eq!(proc.exit_code, Some(0), "stress binary failed: stop={stop:?} exit={:?}", proc.exit_code);
    assert!(
        proc.scheduler.threads.len() <= 32,
        "thread slots should be reused, got {}",
        proc.scheduler.threads.len()
    );
    assert!(
        proc.cpu.mem.resident_pages() < 256,
        "resident pages leaked: {}",
        proc.cpu.mem.resident_pages()
    );
}
