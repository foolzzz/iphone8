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
