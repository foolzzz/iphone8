#include <stdint.h>
#include <stddef.h>

typedef void *id;
typedef void *SEL;
typedef void *Class;
typedef void *Method;
typedef void *IMP;
typedef void *CFTypeRef;
typedef void *CFRunLoopRef;
typedef void *CFRunLoopObserverRef;
typedef void *CFRunLoopTimerRef;
typedef void *CGContextRef;

typedef struct { double x; double y; } CGPoint;
typedef struct { double width; double height; } CGSize;
typedef struct { CGPoint origin; CGSize size; } CGRect;

typedef struct {
    uint32_t kind;   // 1 = touch, 2 = home
    uint32_t phase;  // 1 = down, 2 = move, 6 = up, 8 = cancel
    float x;
    float y;
} Ip8InputEvent;

// Populated by Rust host at fixed guest VA 0x150100000 from dyld_shared_cache_arm64.
typedef struct {
    uint64_t objc_getClass;
    uint64_t objc_msgSend;
    uint64_t sel_registerName;
    uint64_t objc_autoreleasePoolPush;
    uint64_t objc_autoreleasePoolPop;
    uint64_t class_getInstanceMethod;
    uint64_t class_getClassMethod;
    uint64_t method_setImplementation;
    uint64_t method_getImplementation;
    uint64_t class_addMethod;
    uint64_t object_getClass;

    uint64_t CFRunLoopGetMain;
    uint64_t CFRunLoopObserverCreate;
    uint64_t CFRunLoopAddObserver;
    uint64_t CFRunLoopTimerCreate;
    uint64_t CFRunLoopAddTimer;
    uint64_t CFAbsoluteTimeGetCurrent;
    uint64_t kCFRunLoopCommonModes_ptr;

    uint64_t CGBitmapContextGetData;
    uint64_t CGBitmapContextGetWidth;
    uint64_t CGBitmapContextGetHeight;
    uint64_t CGBitmapContextGetBytesPerRow;
    uint64_t CGBitmapContextGetBitmapInfo;
    uint64_t CGContextSaveGState;
    uint64_t CGContextRestoreGState;
    uint64_t CGContextTranslateCTM;
    uint64_t CGContextScaleCTM;
    uint64_t CGContextFillRect;
    uint64_t CGContextSetRGBFillColor;

    uint64_t UIApplicationMain;
    uint64_t UIGraphicsBeginImageContextWithOptions;
    uint64_t UIGraphicsGetCurrentContext;
    uint64_t UIGraphicsEndImageContext;
} Ip8UiKitSyms;

#define SYM_ADDR 0x0000000150100000ULL
#define SYMS ((volatile Ip8UiKitSyms *)(uintptr_t)SYM_ADDR)

static id g_principal_name = 0;
static id g_delegate_name = 0;
static id g_main_display = 0;
static id g_main_mode = 0;
static id g_displays_array = 0;
static id g_modes_array = 0;
static uint64_t g_fake_display_impl[256];
static uint64_t g_fake_display_vtable[32];
static uint64_t g_fake_mode_impl[64];
static int g_bootstrapped = 0;
static int g_in_tick = 0;
static int g_tick_count = 0;
static uint64_t g_idle_ticks = 0;
static id g_touch_view = 0;
static id g_touch_window = 0;
static CGPoint g_touch_down_pt = {0.0, 0.0};
static CGPoint g_touch_last_pt = {0.0, 0.0};
static int g_touch_dragged = 0;

// Hypercall helpers (SVC #0x90)
static inline uint64_t hcall0(uint64_t op) {
    register uint64_t x0 __asm__("x0") = 0;
    register uint64_t x16 __asm__("x16") = op;
    __asm__ volatile("svc #0x90" : "+r"(x0) : "r"(x16) : "memory");
    return x0;
}

static inline uint64_t hcall1(uint64_t op, uint64_t a0) {
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x16 __asm__("x16") = op;
    __asm__ volatile("svc #0x90" : "+r"(x0) : "r"(x16) : "memory");
    return x0;
}

static inline uint64_t hcall5(uint64_t op, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4) {
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uint64_t x2 __asm__("x2") = a2;
    register uint64_t x3 __asm__("x3") = a3;
    register uint64_t x4 __asm__("x4") = a4;
    register uint64_t x16 __asm__("x16") = op;
    __asm__ volatile("svc #0x90" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x16) : "memory");
    return x0;
}

static inline void ip8_log(const char *s) {
    hcall1(13, (uint64_t)(uintptr_t)s);
}

// ObjC runtime helpers
static inline Class cls(const char *name) {
    return ((Class(*)(const char *))(uintptr_t)SYMS->objc_getClass)(name);
}

static inline SEL sel(const char *name) {
    return ((SEL(*)(const char *))(uintptr_t)SYMS->sel_registerName)(name);
}

static inline id msg0(id obj, SEL s) {
    if (!obj) return 0;
    return ((id(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s);
}

static inline id msg1(id obj, SEL s, id a0) {
    if (!obj) return 0;
    return ((id(*)(id, SEL, id))(uintptr_t)SYMS->objc_msgSend)(obj, s, a0);
}

static inline id msg2(id obj, SEL s, id a0, id a1) {
    if (!obj) return 0;
    return ((id(*)(id, SEL, id, id))(uintptr_t)SYMS->objc_msgSend)(obj, s, a0, a1);
}

static inline id msg1_u64(id obj, SEL s, uint64_t a0) {
    if (!obj) return 0;
    return ((id(*)(id, SEL, uint64_t))(uintptr_t)SYMS->objc_msgSend)(obj, s, a0);
}

static inline void msg_void0(id obj, SEL s) {
    if (!obj) return;
    ((void(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s);
}

static inline void msg_void1(id obj, SEL s, id a0) {
    if (!obj) return;
    ((void(*)(id, SEL, id))(uintptr_t)SYMS->objc_msgSend)(obj, s, a0);
}

static inline void msg_void1_u64(id obj, SEL s, uint64_t a0) {
    if (!obj) return;
    ((void(*)(id, SEL, uint64_t))(uintptr_t)SYMS->objc_msgSend)(obj, s, a0);
}

static inline uint64_t msg_u64_0(id obj, SEL s) {
    if (!obj) return 0;
    return ((uint64_t(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s);
}

static inline int msg_bool0(id obj, SEL s) {
    if (!obj) return 0;
    return ((signed char(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s) != 0;
}

static inline int msg_bool1(id obj, SEL s, id a0) {
    if (!obj) return 0;
    return ((signed char(*)(id, SEL, id))(uintptr_t)SYMS->objc_msgSend)(obj, s, a0) != 0;
}

static inline int responds(id obj, SEL s) {
    if (!obj) return 0;
    return ((signed char(*)(id, SEL, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, sel("respondsToSelector:"), s) != 0;
}

static inline int is_kind(id obj, const char *cls_name) {
    if (!obj) return 0;
    Class c = cls(cls_name);
    if (!c) return 0;
    return ((signed char(*)(id, SEL, Class))(uintptr_t)SYMS->objc_msgSend)(obj, sel("isKindOfClass:"), c) != 0;
}

static inline double msg_f64_0(id obj, SEL s) {
    if (!obj) return 0.0;
    return ((double(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s);
}

static inline CGRect msg_rect0(id obj, SEL s) {
    CGRect zero = {{0.0, 0.0}, {0.0, 0.0}};
    if (!obj) return zero;
    return ((CGRect(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s);
}

static inline CGPoint msg_point0(id obj, SEL s) {
    CGPoint zero = {0.0, 0.0};
    if (!obj) return zero;
    return ((CGPoint(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s);
}

static inline CGSize msg_size0(id obj, SEL s) {
    CGSize zero = {0.0, 0.0};
    if (!obj) return zero;
    return ((CGSize(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(obj, s);
}

static inline void msg_set_rect(id obj, SEL s, CGRect r) {
    if (!obj) return;
    ((void(*)(id, SEL, CGRect))(uintptr_t)SYMS->objc_msgSend)(obj, s, r);
}

static inline void msg_set_point(id obj, SEL s, CGPoint p) {
    if (!obj) return;
    ((void(*)(id, SEL, CGPoint))(uintptr_t)SYMS->objc_msgSend)(obj, s, p);
}

static inline id nsstr(const char *cstr) {
    Class c = cls("NSString");
    if (!c) return 0;
    return ((id(*)(id, SEL, const char *))(uintptr_t)SYMS->objc_msgSend)((id)c, sel("stringWithUTF8String:"), cstr);
}

// UIScreen geometry overrides (iPhone 8: 375x667 pt @ 2.0x = 750x1334 Retina)
static CGRect ip8_screen_bounds(id self, SEL _cmd) {
    (void)self;
    (void)_cmd;
    CGRect r = {{0.0, 0.0}, {375.0, 667.0}};
    return r;
}

static CGRect ip8_screen_native_bounds(id self, SEL _cmd) {
    (void)self;
    (void)_cmd;
    CGRect r = {{0.0, 0.0}, {750.0, 1334.0}};
    return r;
}

static double ip8_screen_scale(id self, SEL _cmd) {
    (void)self;
    (void)_cmd;
    return 2.0;
}

static void swizzle_instance(Class c, const char *sel_name, IMP imp) {
    if (!c || !SYMS->class_getInstanceMethod || !SYMS->method_setImplementation) return;
    Method m = ((Method(*)(Class, SEL))(uintptr_t)SYMS->class_getInstanceMethod)(c, sel(sel_name));
    if (m) {
        ((IMP(*)(Method, IMP))(uintptr_t)SYMS->method_setImplementation)(m, imp);
    }
}

static void swizzle_class(Class c, const char *sel_name, IMP imp) {
    if (!c || !SYMS->class_getClassMethod || !SYMS->method_setImplementation) return;
    Method m = ((Method(*)(Class, SEL))(uintptr_t)SYMS->class_getClassMethod)(c, sel(sel_name));
    if (m) {
        ((IMP(*)(Method, IMP))(uintptr_t)SYMS->method_setImplementation)(m, imp);
    }
}

static uint64_t ip8_ret_zero(void) { return 0; }

// CADisplay / CADisplayMode overrides for iPhone 8 4.7" Retina (750x1334 @ 60Hz, 2x)
static id ip8_cadisplay_main(id self, SEL _cmd) {
    (void)self;
    (void)_cmd;
    if (!g_main_display) {
        for (int i = 0; i < 32; i++) {
            g_fake_display_vtable[i] = (uint64_t)(uintptr_t)ip8_ret_zero;
        }
        g_fake_display_impl[0] = (uint64_t)(uintptr_t)g_fake_display_vtable;
        Class c = cls("CADisplay");
        if (c) {
            g_main_display = msg0((id)c, sel("alloc"));
            if (g_main_display) {
                ((uint64_t *)(uintptr_t)g_main_display)[1] = (uint64_t)(uintptr_t)g_fake_display_impl;
            }
        }
    }
    return g_main_display;
}

static id ip8_cadisplay_displays(id self, SEL _cmd) {
    (void)self;
    (void)_cmd;
    if (!g_displays_array) {
        id d = ip8_cadisplay_main(0, 0);
        Class arr = cls("NSArray");
        if (arr && d) {
            g_displays_array = msg1((id)arr, sel("arrayWithObject:"), d);
            if (g_displays_array) msg0(g_displays_array, sel("retain"));
        }
    }
    return g_displays_array;
}

static id ip8_cadisplay_current_mode(id self, SEL _cmd) {
    (void)self;
    (void)_cmd;
    if (!g_main_mode) {
        Class c = cls("CADisplayMode");
        if (c) {
            g_main_mode = msg0((id)c, sel("alloc"));
            if (g_main_mode) {
                ((uint64_t *)(uintptr_t)g_main_mode)[1] = (uint64_t)(uintptr_t)g_fake_mode_impl;
            }
        }
    }
    return g_main_mode;
}

static id ip8_cadisplay_available_modes(id self, SEL _cmd) {
    (void)self;
    (void)_cmd;
    if (!g_modes_array) {
        id m = ip8_cadisplay_current_mode(0, 0);
        Class arr = cls("NSArray");
        if (arr && m) {
            g_modes_array = msg1((id)arr, sel("arrayWithObject:"), m);
            if (g_modes_array) msg0(g_modes_array, sel("retain"));
        }
    }
    return g_modes_array;
}

static signed char ip8_ret_yes(id self, SEL _cmd) { (void)self; (void)_cmd; return 1; }
static signed char ip8_ret_no(id self, SEL _cmd) { (void)self; (void)_cmd; return 0; }
static uint64_t ip8_ret_u64_1(id self, SEL _cmd) { (void)self; (void)_cmd; return 1; }
static uint64_t ip8_ret_u64_2(id self, SEL _cmd) { (void)self; (void)_cmd; return 2; }
static uint64_t ip8_ret_750(id self, SEL _cmd) { (void)self; (void)_cmd; return 750; }
static uint64_t ip8_ret_1334(id self, SEL _cmd) { (void)self; (void)_cmd; return 1334; }
static double ip8_ret_1_0(id self, SEL _cmd) { (void)self; (void)_cmd; return 1.0; }
static double ip8_ret_60_0(id self, SEL _cmd) { (void)self; (void)_cmd; return 60.0; }
static double ip8_ret_refresh_interval(id self, SEL _cmd) { (void)self; (void)_cmd; return 1.0 / 60.0; }
static id ip8_ret_lcd_str(id self, SEL _cmd) { (void)self; (void)_cmd; return nsstr("LCD"); }
static id ip8_ret_rot0_str(id self, SEL _cmd) { (void)self; (void)_cmd; return nsstr("rot0"); }
static id ip8_ret_none_str(id self, SEL _cmd) { (void)self; (void)_cmd; return nsstr("none"); }
static id ip8_ret_std_str(id self, SEL _cmd) { (void)self; (void)_cmd; return nsstr("standard"); }
static CGSize ip8_ret_zero_size(id self, SEL _cmd) { (void)self; (void)_cmd; CGSize s = {0.0, 0.0}; return s; }
static CGSize ip8_ret_phys_size(id self, SEL _cmd) { (void)self; (void)_cmd; CGSize s = {58.5, 104.0}; return s; }
static void ip8_noop(id self, SEL _cmd) { (void)self; (void)_cmd; }

static void install_screen_overrides(void) {
    Class ca_disp = cls("CADisplay");
    if (ca_disp) {
        swizzle_class(ca_disp, "mainDisplay", (IMP)(uintptr_t)ip8_cadisplay_main);
        swizzle_class(ca_disp, "displays", (IMP)(uintptr_t)ip8_cadisplay_displays);
        swizzle_instance(ca_disp, "bounds", (IMP)(uintptr_t)ip8_screen_native_bounds);
        swizzle_instance(ca_disp, "frame", (IMP)(uintptr_t)ip8_screen_native_bounds);
        swizzle_instance(ca_disp, "safeBounds", (IMP)(uintptr_t)ip8_screen_native_bounds);
        swizzle_instance(ca_disp, "isSupported", (IMP)(uintptr_t)ip8_ret_yes);
        swizzle_instance(ca_disp, "isExternal", (IMP)(uintptr_t)ip8_ret_no);
        swizzle_instance(ca_disp, "isCloned", (IMP)(uintptr_t)ip8_ret_no);
        swizzle_instance(ca_disp, "isCloningSupported", (IMP)(uintptr_t)ip8_ret_no);
        swizzle_instance(ca_disp, "isOverscanned", (IMP)(uintptr_t)ip8_ret_no);
        swizzle_instance(ca_disp, "displayId", (IMP)(uintptr_t)ip8_ret_u64_1);
        swizzle_instance(ca_disp, "tag", (IMP)(uintptr_t)ip8_ret_u64_1);
        swizzle_instance(ca_disp, "seed", (IMP)(uintptr_t)ip8_ret_u64_1);
        swizzle_instance(ca_disp, "connectionSeed", (IMP)(uintptr_t)ip8_ret_u64_1);
        swizzle_instance(ca_disp, "name", (IMP)(uintptr_t)ip8_ret_lcd_str);
        swizzle_instance(ca_disp, "deviceName", (IMP)(uintptr_t)ip8_ret_lcd_str);
        swizzle_instance(ca_disp, "uniqueId", (IMP)(uintptr_t)ip8_ret_lcd_str);
        swizzle_instance(ca_disp, "currentOrientation", (IMP)(uintptr_t)ip8_ret_rot0_str);
        swizzle_instance(ca_disp, "nativeOrientation", (IMP)(uintptr_t)ip8_ret_rot0_str);
        swizzle_instance(ca_disp, "overscanAdjustment", (IMP)(uintptr_t)ip8_ret_none_str);
        swizzle_instance(ca_disp, "colorMode", (IMP)(uintptr_t)ip8_ret_std_str);
        swizzle_instance(ca_disp, "overscanAmounts", (IMP)(uintptr_t)ip8_ret_zero_size);
        swizzle_instance(ca_disp, "physicalSize", (IMP)(uintptr_t)ip8_ret_phys_size);
        swizzle_instance(ca_disp, "refreshRate", (IMP)(uintptr_t)ip8_ret_refresh_interval);
        swizzle_instance(ca_disp, "minimumRefreshRate", (IMP)(uintptr_t)ip8_ret_refresh_interval);
        swizzle_instance(ca_disp, "maximumRefreshRate", (IMP)(uintptr_t)ip8_ret_refresh_interval);
        swizzle_instance(ca_disp, "currentMode", (IMP)(uintptr_t)ip8_cadisplay_current_mode);
        swizzle_instance(ca_disp, "preferredMode", (IMP)(uintptr_t)ip8_cadisplay_current_mode);
        swizzle_instance(ca_disp, "availableModes", (IMP)(uintptr_t)ip8_cadisplay_available_modes);
        swizzle_instance(ca_disp, "update", (IMP)(uintptr_t)ip8_noop);
    }
    Class ca_mode = cls("CADisplayMode");
    if (ca_mode) {
        swizzle_instance(ca_mode, "width", (IMP)(uintptr_t)ip8_ret_750);
        swizzle_instance(ca_mode, "height", (IMP)(uintptr_t)ip8_ret_1334);
        swizzle_instance(ca_mode, "pixelAspectRatio", (IMP)(uintptr_t)ip8_ret_1_0);
        swizzle_instance(ca_mode, "refreshRate", (IMP)(uintptr_t)ip8_ret_60_0);
        swizzle_instance(ca_mode, "preferredScale", (IMP)(uintptr_t)ip8_ret_u64_2);
        swizzle_instance(ca_mode, "isVirtual", (IMP)(uintptr_t)ip8_ret_no);
        swizzle_instance(ca_mode, "colorMode", (IMP)(uintptr_t)ip8_ret_std_str);
        swizzle_instance(ca_mode, "colorGamut", (IMP)(uintptr_t)ip8_ret_std_str);
        swizzle_instance(ca_mode, "hdrMode", (IMP)(uintptr_t)ip8_ret_none_str);
    }
    Class ca_link = cls("CADisplayLink");
    if (ca_link) {
        swizzle_instance(ca_link, "addToRunLoop:forMode:", (IMP)(uintptr_t)ip8_noop);
        swizzle_instance(ca_link, "removeFromRunLoop:forMode:", (IMP)(uintptr_t)ip8_noop);
        swizzle_instance(ca_link, "invalidate", (IMP)(uintptr_t)ip8_noop);
    }
    Class ui_screen = cls("UIScreen");
    if (!ui_screen) return;
    swizzle_instance(ui_screen, "bounds", (IMP)(uintptr_t)ip8_screen_bounds);
    swizzle_instance(ui_screen, "_referenceBounds", (IMP)(uintptr_t)ip8_screen_bounds);
    swizzle_instance(ui_screen, "applicationFrame", (IMP)(uintptr_t)ip8_screen_bounds);
    swizzle_instance(ui_screen, "nativeBounds", (IMP)(uintptr_t)ip8_screen_native_bounds);
    swizzle_instance(ui_screen, "scale", (IMP)(uintptr_t)ip8_screen_scale);
    swizzle_instance(ui_screen, "nativeScale", (IMP)(uintptr_t)ip8_screen_scale);
}

static id get_app_windows(id app) {
    if (!app) return 0;
    SEL s_all = sel("_allWindowsIncludingInternalWindows:onlyVisibleWindows:");
    if (responds(app, s_all)) {
        id wins = ((id(*)(id, SEL, signed char, signed char))(uintptr_t)SYMS->objc_msgSend)(app, s_all, 1, 1);
        if (wins && msg_u64_0(wins, sel("count")) > 0) {
            return wins;
        }
    }
    return msg0(app, sel("windows"));
}

static int has_visible_window(id app) {
    id wins = get_app_windows(app);
    if (!wins) return 0;
    uint64_t n = msg_u64_0(wins, sel("count"));
    for (uint64_t i = 0; i < n; i++) {
        id w = msg1_u64(wins, sel("objectAtIndex:"), i);
        if (!w) continue;
        if (msg_bool0(w, sel("isHidden"))) continue;
        if (msg_f64_0(w, sel("alpha")) <= 0.01) continue;
        id subs = msg0(w, sel("subviews"));
        if (subs && msg_u64_0(subs, sel("count")) > 0) {
            return 1;
        }
    }
    return 0;
}

static void ensure_app_bootstrapped(id app) {
    if (g_bootstrapped || !app) return;
    if (has_visible_window(app)) {
        g_bootstrapped = 1;
        ip8_log("app already has visible window");
        return;
    }
    g_bootstrapped = 1;
    ip8_log("bootstrapping standalone UIApplication scene");

    id del = msg0(app, sel("delegate"));
    if (!del && g_delegate_name) {
        const char *dname = ((const char *(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(g_delegate_name, sel("UTF8String"));
        if (dname && dname[0]) {
            Class dcls = cls(dname);
            if (dcls) {
                id inst = msg0(msg0((id)dcls, sel("alloc")), sel("init"));
                if (inst) {
                    msg_void1(app, sel("setDelegate:"), inst);
                    del = inst;
                }
            }
        }
    }

    id target = del ? del : app;

    SEL s_will = sel("application:willFinishLaunchingWithOptions:");
    if (responds(target, s_will)) {
        ((signed char(*)(id, SEL, id, id))(uintptr_t)SYMS->objc_msgSend)(target, s_will, app, 0);
    }

    // Load UIMainStoryboardFile if app has not created a window yet
    id bundle = msg0((id)cls("NSBundle"), sel("mainBundle"));
    id info = bundle ? msg0(bundle, sel("infoDictionary")) : 0;
    if (info && !has_visible_window(app)) {
        id sb_name = msg1(info, sel("objectForKey:"), nsstr("UIMainStoryboardFile"));
        if (!sb_name) sb_name = msg1(info, sel("objectForKey:"), nsstr("UIMainStoryboardFile~iphone"));
        if (sb_name) {
            Class sb_cls = cls("UIStoryboard");
            if (sb_cls) {
                id sb = msg2((id)sb_cls, sel("storyboardWithName:bundle:"), sb_name, bundle);
                if (sb) {
                    id vc = msg0(sb, sel("instantiateInitialViewController"));
                    if (vc) {
                        Class win_cls = cls("UIWindow");
                        id win = msg0((id)win_cls, sel("alloc"));
                        CGRect frame = {{0.0, 0.0}, {375.0, 667.0}};
                        win = ((id(*)(id, SEL, CGRect))(uintptr_t)SYMS->objc_msgSend)(win, sel("initWithFrame:"), frame);
                        if (win) {
                            msg_void1(win, sel("setRootViewController:"), vc);
                            if (responds(target, sel("setWindow:"))) {
                                msg_void1(target, sel("setWindow:"), win);
                            }
                            msg_void0(win, sel("makeKeyAndVisible"));
                            ip8_log("instantiated UIMainStoryboardFile window");
                        }
                    }
                }
            }
        }
    }

    SEL s_did = sel("application:didFinishLaunchingWithOptions:");
    SEL s_did_old = sel("applicationDidFinishLaunching:");
    if (responds(target, s_did)) {
        ((signed char(*)(id, SEL, id, id))(uintptr_t)SYMS->objc_msgSend)(target, s_did, app, 0);
    } else if (responds(target, s_did_old)) {
        msg_void1(target, s_did_old, app);
    }

    // Ensure delegate window is visible and sized to 375x667 if created
    if (responds(target, sel("window"))) {
        id dw = msg0(target, sel("window"));
        if (dw) {
            CGRect f = msg_rect0(dw, sel("frame"));
            if (f.size.width < 1.0 || f.size.height < 1.0) {
                CGRect full = {{0.0, 0.0}, {375.0, 667.0}};
                msg_set_rect(dw, sel("setFrame:"), full);
            }
            msg_void0(dw, sel("makeKeyAndVisible"));
        }
    }

    SEL s_fg = sel("applicationWillEnterForeground:");
    if (responds(target, s_fg)) {
        msg_void1(target, s_fg, app);
    }
    SEL s_active = sel("applicationDidBecomeActive:");
    if (responds(target, s_active)) {
        msg_void1(target, s_active, app);
    }
}

static CGPoint convert_point_to_view(id view, CGPoint win_pt, id win) {
    if (!view || !win) return win_pt;
    return ((CGPoint(*)(id, SEL, CGPoint, id))(uintptr_t)SYMS->objc_msgSend)(
        view, sel("convertPoint:fromView:"), win_pt, win
    );
}

static id find_ancestor(id view, const char *cls_name) {
    id cur = view;
    for (int depth = 0; cur && depth < 32; depth++) {
        if (is_kind(cur, cls_name)) return cur;
        cur = msg0(cur, sel("superview"));
    }
    return 0;
}

static void fire_control_event(id app, id ctrl, uint64_t ev_mask) {
    if (!ctrl) return;
    SEL s_send = sel("sendActionsForControlEvents:");
    if (responds(ctrl, s_send)) {
        msg_void1_u64(ctrl, s_send, ev_mask);
        return;
    }
    id targets = msg0(ctrl, sel("allTargets"));
    if (!targets) return;
    id arr = msg0(targets, sel("allObjects"));
    uint64_t n = arr ? msg_u64_0(arr, sel("count")) : 0;
    for (uint64_t i = 0; i < n; i++) {
        id tgt = msg1_u64(arr, sel("objectAtIndex:"), i);
        id actions = ((id(*)(id, SEL, id, uint64_t))(uintptr_t)SYMS->objc_msgSend)(
            ctrl, sel("actionsForTarget:forControlEvent:"), tgt, ev_mask
        );
        uint64_t an = actions ? msg_u64_0(actions, sel("count")) : 0;
        for (uint64_t j = 0; j < an; j++) {
            id sname = msg1_u64(actions, sel("objectAtIndex:"), j);
            const char *cs = sname ? ((const char *(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(sname, sel("UTF8String")) : 0;
            if (cs && cs[0]) {
                ((signed char(*)(id, SEL, SEL, id, id, id))(uintptr_t)SYMS->objc_msgSend)(
                    app, sel("sendAction:to:from:forEvent:"), sel(cs), tgt, ctrl, 0
                );
            }
        }
    }
}

static void dispatch_tap(id app, id hit, id win, CGPoint pt) {
    if (!hit || !win) return;

    // 1. UISwitch
    id sw = find_ancestor(hit, "UISwitch");
    if (sw) {
        int cur = msg_bool0(sw, sel("isOn"));
        ((void(*)(id, SEL, signed char, signed char))(uintptr_t)SYMS->objc_msgSend)(
            sw, sel("setOn:animated:"), (signed char)(!cur), 0
        );
        fire_control_event(app, sw, 1ULL << 12); // UIControlEventValueChanged
        return;
    }

    // 2. UISegmentedControl
    id seg = find_ancestor(hit, "UISegmentedControl");
    if (seg) {
        uint64_t count = msg_u64_0(seg, sel("numberOfSegments"));
        if (count > 0) {
            CGPoint lp = convert_point_to_view(seg, pt, win);
            CGRect b = msg_rect0(seg, sel("bounds"));
            if (b.size.width > 1.0) {
                long idx = (long)(lp.x / (b.size.width / (double)count));
                if (idx < 0) idx = 0;
                if ((uint64_t)idx >= count) idx = (long)(count - 1);
                ((void(*)(id, SEL, long))(uintptr_t)SYMS->objc_msgSend)(seg, sel("setSelectedSegmentIndex:"), idx);
                fire_control_event(app, seg, 1ULL << 12);
                return;
            }
        }
    }

    // 3. UITabBar
    id tb = find_ancestor(hit, "UITabBar");
    if (tb) {
        id items = msg0(tb, sel("items"));
        uint64_t count = items ? msg_u64_0(items, sel("count")) : 0;
        if (count > 0) {
            CGPoint lp = convert_point_to_view(tb, pt, win);
            CGRect b = msg_rect0(tb, sel("bounds"));
            if (b.size.width > 1.0) {
                uint64_t idx = (uint64_t)(lp.x / (b.size.width / (double)count));
                if (idx >= count) idx = count - 1;
                id item = msg1_u64(items, sel("objectAtIndex:"), idx);
                id tb_del = msg0(tb, sel("delegate"));
                if (tb_del && responds(tb_del, sel("setSelectedIndex:"))) {
                    msg_void1_u64(tb_del, sel("setSelectedIndex:"), idx);
                } else if (tb_del && responds(tb_del, sel("tabBar:didSelectItem:"))) {
                    msg_void1(tb, sel("setSelectedItem:"), item);
                    ((void(*)(id, SEL, id, id))(uintptr_t)SYMS->objc_msgSend)(
                        tb_del, sel("tabBar:didSelectItem:"), tb, item
                    );
                }
                return;
            }
        }
    }

    // 4. UINavigationBar (back / bar button items)
    id nav = find_ancestor(hit, "UINavigationBar");
    if (nav) {
        CGPoint lp = convert_point_to_view(nav, pt, win);
        CGRect b = msg_rect0(nav, sel("bounds"));
        id top_item = msg0(nav, sel("topItem"));
        if (lp.x > b.size.width - 96.0 && top_item) {
            id rbi = msg0(top_item, sel("rightBarButtonItem"));
            if (rbi) {
                id tgt = msg0(rbi, sel("target"));
                SEL act = ((SEL(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(rbi, sel("action"));
                if (act) {
                    ((signed char(*)(id, SEL, SEL, id, id, id))(uintptr_t)SYMS->objc_msgSend)(
                        app, sel("sendAction:to:from:forEvent:"), act, tgt, rbi, 0
                    );
                    return;
                }
            }
        } else if (lp.x < 96.0) {
            if (top_item) {
                id lbi = msg0(top_item, sel("leftBarButtonItem"));
                if (lbi) {
                    id tgt = msg0(lbi, sel("target"));
                    SEL act = ((SEL(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(lbi, sel("action"));
                    if (act) {
                        ((signed char(*)(id, SEL, SEL, id, id, id))(uintptr_t)SYMS->objc_msgSend)(
                            app, sel("sendAction:to:from:forEvent:"), act, tgt, lbi, 0
                        );
                        return;
                    }
                }
            }
            id nav_del = msg0(nav, sel("delegate"));
            if (nav_del && responds(nav_del, sel("popViewControllerAnimated:"))) {
                ((id(*)(id, SEL, signed char))(uintptr_t)SYMS->objc_msgSend)(nav_del, sel("popViewControllerAnimated:"), 0);
                return;
            }
        }
    }

    // 5. UIControl (UIButton, etc.)
    id ctrl = find_ancestor(hit, "UIControl");
    if (ctrl && msg_bool0(ctrl, sel("isEnabled"))) {
        fire_control_event(app, ctrl, 1ULL << 6); // UIControlEventTouchUpInside
        return;
    }

    // 6. UITableViewCell -> _selectRowAtIndexPath:animated:scrollPosition:notifyDelegate:
    //    (triggers both storyboard cell segues and delegate tableView:didSelectRowAtIndexPath:)
    id cell = find_ancestor(hit, "UITableViewCell");
    if (cell) {
        id tv = find_ancestor(cell, "UITableView");
        if (tv) {
            id ip = msg1(tv, sel("indexPathForCell:"), cell);
            if (ip) {
                SEL s_priv = sel("_selectRowAtIndexPath:animated:scrollPosition:notifyDelegate:");
                if (responds(tv, s_priv)) {
                    ((void(*)(id, SEL, id, signed char, long, signed char))(uintptr_t)SYMS->objc_msgSend)(
                        tv, s_priv, ip, 0, 0, 1
                    );
                } else {
                    ((void(*)(id, SEL, id, signed char, long))(uintptr_t)SYMS->objc_msgSend)(
                        tv, sel("selectRowAtIndexPath:animated:scrollPosition:"), ip, 0, 0
                    );
                    id tv_del = msg0(tv, sel("delegate"));
                    SEL s_did_sel = sel("tableView:didSelectRowAtIndexPath:");
                    if (tv_del && responds(tv_del, s_did_sel)) {
                        ((void(*)(id, SEL, id, id))(uintptr_t)SYMS->objc_msgSend)(tv_del, s_did_sel, tv, ip);
                    }
                }
                return;
            }
        }
    }
}

static int process_pending_inputs(id app) {
    int handled = 0;
    Ip8InputEvent ev;
    while (hcall1(2, (uint64_t)(uintptr_t)&ev) != 0) {
        handled = 1;
        if (ev.kind != 1) continue;
        CGPoint pt = {(double)ev.x, (double)ev.y};
        if (ev.phase == 1) {
            // Touch down: hit-test visible windows front-to-back
            g_touch_down_pt = pt;
            g_touch_last_pt = pt;
            g_touch_dragged = 0;
            g_touch_view = 0;
            g_touch_window = 0;
            id wins = get_app_windows(app);
            uint64_t n = wins ? msg_u64_0(wins, sel("count")) : 0;
            for (uint64_t idx = n; idx > 0; idx--) {
                id w = msg1_u64(wins, sel("objectAtIndex:"), idx - 1);
                if (!w || msg_bool0(w, sel("isHidden")) || msg_f64_0(w, sel("alpha")) <= 0.01) continue;
                CGRect f = msg_rect0(w, sel("frame"));
                CGPoint local = {pt.x - f.origin.x, pt.y - f.origin.y};
                id hit = ((id(*)(id, SEL, CGPoint, id))(uintptr_t)SYMS->objc_msgSend)(
                    w, sel("hitTest:withEvent:"), local, 0
                );
                if (hit) {
                    g_touch_view = hit;
                    g_touch_window = w;
                    break;
                }
            }
        } else if (ev.phase == 2) {
            // Touch drag: scroll UIScrollView or adjust UISlider
            double dx = pt.x - g_touch_last_pt.x;
            double dy = pt.y - g_touch_last_pt.y;
            g_touch_last_pt = pt;
            double total_dx = pt.x - g_touch_down_pt.x;
            double total_dy = pt.y - g_touch_down_pt.y;
            if (total_dx * total_dx + total_dy * total_dy > 64.0) {
                g_touch_dragged = 1;
            }
            if (g_touch_view) {
                id slider = find_ancestor(g_touch_view, "UISlider");
                if (slider && g_touch_window) {
                    CGPoint lp = convert_point_to_view(slider, pt, g_touch_window);
                    CGRect b = msg_rect0(slider, sel("bounds"));
                    if (b.size.width > 1.0) {
                        double frac = lp.x / b.size.width;
                        if (frac < 0.0) frac = 0.0;
                        if (frac > 1.0) frac = 1.0;
                        float mn = ((float(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(slider, sel("minimumValue"));
                        float mx = ((float(*)(id, SEL))(uintptr_t)SYMS->objc_msgSend)(slider, sel("maximumValue"));
                        float val = mn + (float)frac * (mx - mn);
                        ((void(*)(id, SEL, float, signed char))(uintptr_t)SYMS->objc_msgSend)(
                            slider, sel("setValue:animated:"), val, 0
                        );
                        fire_control_event(app, slider, 1ULL << 12);
                    }
                } else {
                    id sv = find_ancestor(g_touch_view, "UIScrollView");
                    if (sv) {
                        CGPoint off = msg_point0(sv, sel("contentOffset"));
                        CGSize csz = msg_size0(sv, sel("contentSize"));
                        CGRect b = msg_rect0(sv, sel("bounds"));
                        double max_y = csz.height - b.size.height;
                        if (max_y < 0.0) max_y = 0.0;
                        double ny = off.y - dy;
                        if (ny < 0.0) ny = 0.0;
                        if (ny > max_y) ny = max_y;
                        double max_x = csz.width - b.size.width;
                        if (max_x < 0.0) max_x = 0.0;
                        double nx = off.x - dx;
                        if (nx < 0.0) nx = 0.0;
                        if (nx > max_x) nx = max_x;
                        CGPoint next = {nx, ny};
                        msg_set_point(sv, sel("setContentOffset:"), next);
                        msg_void0(sv, sel("layoutIfNeeded"));
                    }
                }
            }
        } else if (ev.phase == 6) {
            // Touch up
            if (!g_touch_dragged && g_touch_view && g_touch_window) {
                dispatch_tap(app, g_touch_view, g_touch_window, pt);
            }
            g_touch_view = 0;
            g_touch_window = 0;
            g_touch_dragged = 0;
        }
    }
    return handled;
}

static void render_retina_frame(id app) {
    if (!app) return;
    id wins = get_app_windows(app);
    uint64_t n = wins ? msg_u64_0(wins, sel("count")) : 0;
    if (n == 0) return;

    Class ca_tx = cls("CATransaction");
    if (ca_tx) {
        msg_void0((id)ca_tx, sel("flush"));
    }

    CGSize sz = {375.0, 667.0};
    ((void(*)(CGSize, signed char, double))(uintptr_t)SYMS->UIGraphicsBeginImageContextWithOptions)(sz, 1, 2.0);
    CGContextRef ctx = ((CGContextRef(*)(void))(uintptr_t)SYMS->UIGraphicsGetCurrentContext)();
    if (!ctx) {
        ((void(*)(void))(uintptr_t)SYMS->UIGraphicsEndImageContext)();
        return;
    }

    // Clear canvas to black before compositing windows
    if (SYMS->CGContextSetRGBFillColor && SYMS->CGContextFillRect) {
        ((void(*)(CGContextRef, double, double, double, double))(uintptr_t)SYMS->CGContextSetRGBFillColor)(
            ctx, 0.0, 0.0, 0.0, 1.0
        );
        CGRect full = {{0.0, 0.0}, {375.0, 667.0}};
        ((void(*)(CGContextRef, CGRect))(uintptr_t)SYMS->CGContextFillRect)(ctx, full);
    }

    int rendered = 0;
    for (uint64_t i = 0; i < n; i++) {
        id w = msg1_u64(wins, sel("objectAtIndex:"), i);
        if (!w || msg_bool0(w, sel("isHidden")) || msg_f64_0(w, sel("alpha")) <= 0.01) continue;
        CGRect f = msg_rect0(w, sel("frame"));
        if (f.size.width < 1.0 || f.size.height < 1.0) {
            CGRect full = {{0.0, 0.0}, {375.0, 667.0}};
            msg_set_rect(w, sel("setFrame:"), full);
            f = full;
        }
        msg_void0(w, sel("layoutIfNeeded"));
        id layer = msg0(w, sel("layer"));
        if (!layer) continue;

        ((void(*)(CGContextRef))(uintptr_t)SYMS->CGContextSaveGState)(ctx);
        if (f.origin.x != 0.0 || f.origin.y != 0.0) {
            ((void(*)(CGContextRef, double, double))(uintptr_t)SYMS->CGContextTranslateCTM)(
                ctx, f.origin.x, f.origin.y
            );
        }
        ((void(*)(id, SEL, CGContextRef))(uintptr_t)SYMS->objc_msgSend)(layer, sel("renderInContext:"), ctx);
        ((void(*)(CGContextRef))(uintptr_t)SYMS->CGContextRestoreGState)(ctx);
        rendered++;
    }

    if (rendered > 0) {
        void *data = ((void *(*)(CGContextRef))(uintptr_t)SYMS->CGBitmapContextGetData)(ctx);
        uint64_t w = ((size_t(*)(CGContextRef))(uintptr_t)SYMS->CGBitmapContextGetWidth)(ctx);
        uint64_t h = ((size_t(*)(CGContextRef))(uintptr_t)SYMS->CGBitmapContextGetHeight)(ctx);
        uint64_t bpr = ((size_t(*)(CGContextRef))(uintptr_t)SYMS->CGBitmapContextGetBytesPerRow)(ctx);
        uint64_t binfo = ((uint32_t(*)(CGContextRef))(uintptr_t)SYMS->CGBitmapContextGetBitmapInfo)(ctx);
        if (data && w > 0 && h > 0) {
            hcall5(10, (uint64_t)(uintptr_t)data, w, h, bpr, binfo);
        }
    }

    ((void(*)(void))(uintptr_t)SYMS->UIGraphicsEndImageContext)();
}

static void ip8_tick(void) {
    if (g_in_tick) return;
    g_in_tick = 1;
    g_tick_count++;

    void *pool = ((void *(*)(void))(uintptr_t)SYMS->objc_autoreleasePoolPush)();
    Class ui_app_cls = cls("UIApplication");
    id app = ui_app_cls ? msg0((id)ui_app_cls, sel("sharedApplication")) : 0;
    if (app) {
        ensure_app_bootstrapped(app);
        int got_input = process_pending_inputs(app);
        if (got_input || g_tick_count <= 8) {
            g_idle_ticks = 0;
            render_retina_frame(app);
        } else {
            g_idle_ticks++;
            if ((g_idle_ticks <= 8 && (g_idle_ticks % 2) == 0) || (g_idle_ticks % 12) == 0) {
                render_retina_frame(app);
            }
        }
    }
    ((void(*)(void *))(uintptr_t)SYMS->objc_autoreleasePoolPop)(pool);
    g_in_tick = 0;
}

static void ip8_observer_cb(CFRunLoopObserverRef obs, unsigned long activity, void *info) {
    (void)obs;
    (void)activity;
    (void)info;
    ip8_tick();
}

static void ip8_timer_cb(CFRunLoopTimerRef timer, void *info) {
    (void)timer;
    (void)info;
    ip8_tick();
}

int ip8_uikit_main_hook(int argc, char **argv, id principalClassName, id delegateClassName) {
    g_principal_name = principalClassName;
    g_delegate_name = delegateClassName;

    // 1. Restore original 16 bytes of stock UIKit _UIApplicationMain
    hcall0(12);

    // 2. Guarantee iPhone 8 375x667 @ 2.0x Retina screen geometry before UIKit init
    install_screen_overrides();

    // 3. Install CFRunLoopObserver + repeating heartbeat timer on CFRunLoopGetMain()
    CFRunLoopRef main_rl = ((CFRunLoopRef(*)(void))(uintptr_t)SYMS->CFRunLoopGetMain)();
    CFTypeRef common_modes = SYMS->kCFRunLoopCommonModes_ptr
        ? *(CFTypeRef *)(uintptr_t)SYMS->kCFRunLoopCommonModes_ptr
        : 0;
    if (main_rl && common_modes) {
        // kCFRunLoopBeforeWaiting (1<<5) | kCFRunLoopAfterWaiting (1<<6)
        CFRunLoopObserverRef obs = ((CFRunLoopObserverRef(*)(void *, unsigned long, unsigned char, long, void (*)(CFRunLoopObserverRef, unsigned long, void *), void *))(uintptr_t)SYMS->CFRunLoopObserverCreate)(
            0, (1UL << 5) | (1UL << 6), 1, 0x7fffffff, ip8_observer_cb, 0
        );
        if (obs) {
            ((void(*)(CFRunLoopRef, CFRunLoopObserverRef, CFTypeRef))(uintptr_t)SYMS->CFRunLoopAddObserver)(
                main_rl, obs, common_modes
            );
        }
        double now = ((double(*)(void))(uintptr_t)SYMS->CFAbsoluteTimeGetCurrent)();
        CFRunLoopTimerRef tm = ((CFRunLoopTimerRef(*)(void *, double, double, unsigned long, long, void (*)(CFRunLoopTimerRef, void *), void *))(uintptr_t)SYMS->CFRunLoopTimerCreate)(
            0, now + 0.04, 0.12, 0, 0, ip8_timer_cb, 0
        );
        if (tm) {
            ((void(*)(CFRunLoopRef, CFRunLoopTimerRef, CFTypeRef))(uintptr_t)SYMS->CFRunLoopAddTimer)(
                main_rl, tm, common_modes
            );
        }
    }

    ip8_log("entering stock UIApplicationMain");
    // 4. Call the restored genuine stock Apple _UIApplicationMain
    return ((int(*)(int, char **, id, id))(uintptr_t)SYMS->UIApplicationMain)(
        argc, argv, principalClassName, delegateClassName
    );
}
