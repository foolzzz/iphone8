//! 64-bit iOS 11 UIKit offscreen Retina renderer (750x1334) and interactive touch bridge.
//!
//! Maps the compiled freestanding `arm64-apple-ios11.0` `uikit64_bridge` Mach-O into the guest
//! address space, populates `Ip8UiKitSyms` from the loaded `dyld_shared_cache_arm64`, and
//! installs a one-shot prologue patch on stock `_UIApplicationMain`.

use crate::macho::{MachO64, SharedCacheInfo};
use a64cpu::mem::{Memory, PAGE_SIZE, PROT_R, PROT_W};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

const BRIDGE_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uikit64_bridge"));
pub const UIKIT_SYM_VA: u64 = 0x0000_0001_5010_0000;

#[derive(Debug, Clone)]
pub struct UiKitHookState {
    pub ui_application_main_va: u64,
    pub orig_prologue: [u8; 16],
    pub restored: bool,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Ip8UiKitSyms {
    objc_get_class: u64,
    objc_msg_send: u64,
    sel_register_name: u64,
    objc_autorelease_pool_push: u64,
    objc_autorelease_pool_pop: u64,
    class_get_instance_method: u64,
    class_get_class_method: u64,
    method_set_implementation: u64,
    method_get_implementation: u64,
    class_add_method: u64,
    object_get_class: u64,

    cf_run_loop_get_main: u64,
    cf_run_loop_observer_create: u64,
    cf_run_loop_add_observer: u64,
    cf_run_loop_timer_create: u64,
    cf_run_loop_add_timer: u64,
    cf_absolute_time_get_current: u64,
    k_cf_run_loop_common_modes_ptr: u64,

    cg_bitmap_context_get_data: u64,
    cg_bitmap_context_get_width: u64,
    cg_bitmap_context_get_height: u64,
    cg_bitmap_context_get_bytes_per_row: u64,
    cg_bitmap_context_get_bitmap_info: u64,
    cg_context_save_gstate: u64,
    cg_context_restore_gstate: u64,
    cg_context_translate_ctm: u64,
    cg_context_scale_ctm: u64,
    cg_context_fill_rect: u64,
    cg_context_set_rgb_fill_color: u64,

    ui_application_main: u64,
    ui_graphics_begin_image_context_with_options: u64,
    ui_graphics_get_current_context: u64,
    ui_graphics_end_image_context: u64,
}

/// Installs the freestanding `uikit64_bridge` into `mem` and patches `_UIApplicationMain` with a
/// 16-byte absolute trampoline (`ldr x16, #8; br x16; .quad entry`).
/// Returns `Ok(None)` if UIKit symbols are not present in `cache`.
pub fn install_uikit_bridge(
    mem: &mut Memory,
    cache: &SharedCacheInfo,
) -> io::Result<Option<UiKitHookState>> {
    let objc = "/usr/lib/libobjc.A.dylib";
    let cf = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";
    let cg = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics";
    let uikit = "/System/Library/Frameworks/UIKit.framework/UIKit";

    let Some(ui_app_main) = cache.find_symbol(uikit, "_UIApplicationMain") else {
        return Ok(None);
    };

    let syms = Ip8UiKitSyms {
        objc_get_class: cache.find_symbol(objc, "_objc_getClass").unwrap_or(0),
        objc_msg_send: cache.find_symbol(objc, "_objc_msgSend").unwrap_or(0),
        sel_register_name: cache.find_symbol(objc, "_sel_registerName").unwrap_or(0),
        objc_autorelease_pool_push: cache.find_symbol(objc, "_objc_autoreleasePoolPush").unwrap_or(0),
        objc_autorelease_pool_pop: cache.find_symbol(objc, "_objc_autoreleasePoolPop").unwrap_or(0),
        class_get_instance_method: cache.find_symbol(objc, "_class_getInstanceMethod").unwrap_or(0),
        class_get_class_method: cache.find_symbol(objc, "_class_getClassMethod").unwrap_or(0),
        method_set_implementation: cache.find_symbol(objc, "_method_setImplementation").unwrap_or(0),
        method_get_implementation: cache.find_symbol(objc, "_method_getImplementation").unwrap_or(0),
        class_add_method: cache.find_symbol(objc, "_class_addMethod").unwrap_or(0),
        object_get_class: cache.find_symbol(objc, "_object_getClass").unwrap_or(0),

        cf_run_loop_get_main: cache.find_symbol(cf, "_CFRunLoopGetMain").unwrap_or(0),
        cf_run_loop_observer_create: cache.find_symbol(cf, "_CFRunLoopObserverCreate").unwrap_or(0),
        cf_run_loop_add_observer: cache.find_symbol(cf, "_CFRunLoopAddObserver").unwrap_or(0),
        cf_run_loop_timer_create: cache.find_symbol(cf, "_CFRunLoopTimerCreate").unwrap_or(0),
        cf_run_loop_add_timer: cache.find_symbol(cf, "_CFRunLoopAddTimer").unwrap_or(0),
        cf_absolute_time_get_current: cache.find_symbol(cf, "_CFAbsoluteTimeGetCurrent").unwrap_or(0),
        k_cf_run_loop_common_modes_ptr: cache.find_symbol(cf, "_kCFRunLoopCommonModes").unwrap_or(0),

        cg_bitmap_context_get_data: cache.find_symbol(cg, "_CGBitmapContextGetData").unwrap_or(0),
        cg_bitmap_context_get_width: cache.find_symbol(cg, "_CGBitmapContextGetWidth").unwrap_or(0),
        cg_bitmap_context_get_height: cache.find_symbol(cg, "_CGBitmapContextGetHeight").unwrap_or(0),
        cg_bitmap_context_get_bytes_per_row: cache.find_symbol(cg, "_CGBitmapContextGetBytesPerRow").unwrap_or(0),
        cg_bitmap_context_get_bitmap_info: cache.find_symbol(cg, "_CGBitmapContextGetBitmapInfo").unwrap_or(0),
        cg_context_save_gstate: cache.find_symbol(cg, "_CGContextSaveGState").unwrap_or(0),
        cg_context_restore_gstate: cache.find_symbol(cg, "_CGContextRestoreGState").unwrap_or(0),
        cg_context_translate_ctm: cache.find_symbol(cg, "_CGContextTranslateCTM").unwrap_or(0),
        cg_context_scale_ctm: cache.find_symbol(cg, "_CGContextScaleCTM").unwrap_or(0),
        cg_context_fill_rect: cache.find_symbol(cg, "_CGContextFillRect").unwrap_or(0),
        cg_context_set_rgb_fill_color: cache.find_symbol(cg, "_CGContextSetRGBFillColor").unwrap_or(0),

        ui_application_main: ui_app_main,
        ui_graphics_begin_image_context_with_options: cache
            .find_symbol(uikit, "_UIGraphicsBeginImageContextWithOptions")
            .unwrap_or(0),
        ui_graphics_get_current_context: cache
            .find_symbol(uikit, "_UIGraphicsGetCurrentContext")
            .unwrap_or(0),
        ui_graphics_end_image_context: cache
            .find_symbol(uikit, "_UIGraphicsEndImageContext")
            .unwrap_or(0),
    };

    if syms.objc_msg_send == 0
        || syms.cf_run_loop_get_main == 0
        || syms.ui_graphics_begin_image_context_with_options == 0
        || syms.cg_bitmap_context_get_data == 0
    {
        return Ok(None);
    }

    // Load freestanding uikit64_bridge Mach-O at its linked address (0x150000000)
    let bridge = MachO64::parse(BRIDGE_BYTES)?;
    let (_, hook_entry) = bridge.load_into(mem, 0)?;

    // Map & populate Ip8UiKitSyms at UIKIT_SYM_VA
    mem.map_anon(UIKIT_SYM_VA, PAGE_SIZE as u64, PROT_R | PROT_W)
        .map_err(io::Error::other)?;
    let sym_bytes = unsafe {
        std::slice::from_raw_parts(
            (&syms as *const Ip8UiKitSyms).cast::<u8>(),
            std::mem::size_of::<Ip8UiKitSyms>(),
        )
    };
    mem.write_raw(UIKIT_SYM_VA, sym_bytes)
        .map_err(|f| io::Error::other(format!("write uikit syms: {f:?}")))?;

    // Save original 16 bytes of _UIApplicationMain and install 16-byte absolute branch trampoline:
    //   ldr x16, #8   (0x5800_0050)
    //   br  x16       (0xd61f_0200)
    //   .quad hook_entry
    let mut orig_prologue = [0u8; 16];
    mem.read_bytes(ui_app_main, &mut orig_prologue)
        .map_err(|f| io::Error::other(format!("read UIApplicationMain prologue: {f:?}")))?;

    let mut patch = [0u8; 16];
    patch[0..4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
    patch[4..8].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
    patch[8..16].copy_from_slice(&hook_entry.to_le_bytes());
    mem.write_raw(ui_app_main, &patch)
        .map_err(|f| io::Error::other(format!("patch UIApplicationMain: {f:?}")))?;

    Ok(Some(UiKitHookState {
        ui_application_main_va: ui_app_main,
        orig_prologue,
        restored: false,
    }))
}

/// Restores the original 16-byte prologue of `_UIApplicationMain` once the hook has entered.
pub fn restore_uikit_main(mem: &mut Memory, hook: &mut UiKitHookState) {
    if !hook.restored {
        let _ = mem.write_raw(hook.ui_application_main_va, &hook.orig_prologue);
        hook.restored = true;
    }
}

/// Derives the guest-side Darwin path (e.g. `/Applications/MobileTimer.app/MobileTimer`) from a host binary path.
pub fn derive_guest_exec_path(executable_path: &Path, firmware_root: Option<&Path>) -> String {
    if let Some(fw) = firmware_root {
        if let Ok(rel) = executable_path.strip_prefix(fw) {
            return format!("/{}", rel.to_string_lossy().trim_start_matches('/'));
        }
        if let (Ok(canon_bin), Ok(canon_fw)) = (executable_path.canonicalize(), fw.canonicalize()) {
            if let Ok(rel) = canon_bin.strip_prefix(&canon_fw) {
                return format!("/{}", rel.to_string_lossy().trim_start_matches('/'));
            }
        }
    }
    let s = executable_path.to_string_lossy();
    if let Some(idx) = s.find("/Applications/") {
        return s[idx..].to_string();
    }
    "/Applications/iPhone8Home.app/iPhone8Home".to_string()
}

/// Encodes a `0xFFRRGGBB` pixel framebuffer to a standard 24-bit RGB PNG file with zero external deps.
pub fn write_framebuffer_png(
    path: &Path,
    width: u32,
    height: u32,
    argb: &[u32],
) -> io::Result<()> {
    if width == 0 || height == 0 || argb.len() < (width as usize) * (height as usize) {
        return Err(io::Error::other("invalid framebuffer dimensions"));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // Build uncompressed PNG scanlines: [filter=0, R, G, B, ...] per row
    let row_bytes = 1 + (width as usize) * 3;
    let mut raw = Vec::with_capacity(row_bytes * (height as usize));
    for y in 0..height as usize {
        raw.push(0u8); // filter type None
        let row = &argb[y * width as usize..(y + 1) * width as usize];
        for &px in row {
            raw.push(((px >> 16) & 0xff) as u8);
            raw.push(((px >> 8) & 0xff) as u8);
            raw.push((px & 0xff) as u8);
        }
    }

    // Wrap raw scanlines in valid RFC-1950 zlib stream with uncompressed DEFLATE blocks
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: no dict, check bits (0x7801 % 31 == 0)
    let mut pos = 0usize;
    while pos < raw.len() {
        let chunk_len = (raw.len() - pos).min(65535);
        let is_final = pos + chunk_len >= raw.len();
        zlib.push(if is_final { 1 } else { 0 });
        let len16 = chunk_len as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
    }
    let adler = adler32(&raw);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type RGB
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);

    let mut f = File::create(path)?;
    f.write_all(&out)?;
    Ok(())
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xffff_ffff, kind);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}
