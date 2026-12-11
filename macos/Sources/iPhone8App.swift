import AppKit
import CoreGraphics
import Foundation
import IOKit.ps
import IOKit.pwr_mgt
import ImageIO
import QuartzCore
import SwiftUI
import UniformTypeIdentifiers

final class iPhone8AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

struct iPhone8GuestApp: Identifiable, Equatable {
    let id: String
    let title: String
    let guestPath: String?
}

final class iPhone8Session: ObservableObject, @unchecked Sendable {
    static let shared = iPhone8Session()

    static let guestApps: [iPhone8GuestApp] = [
        iPhone8GuestApp(
            id: "home",
            title: "主屏幕 (iOS 11 桌面)",
            guestPath: nil
        ),
        iPhone8GuestApp(
            id: "ftminternal",
            title: "工程诊断菜单 (FTMInternal-4)",
            guestPath: "/Applications/FTMInternal-4.app/FTMInternal-4"
        ),
        iPhone8GuestApp(
            id: "fieldtest",
            title: "基带场测 (FieldTest)",
            guestPath: "/Applications/FieldTest.app/FieldTest"
        ),
        iPhone8GuestApp(
            id: "printcenter",
            title: "打印中心 (Print Center)",
            guestPath: "/Applications/Print Center.app/Print Center"
        ),
        iPhone8GuestApp(
            id: "iadoptout",
            title: "广告诊断台 (iAdOptOut)",
            guestPath: "/Applications/iAdOptOut.app/iAdOptOut"
        ),
    ]

    static var homeApp: iPhone8GuestApp { guestApps[0] }

    @Published private(set) var framesPerSecond = 0
    @Published private(set) var executedInstructions: UInt64 = 0
    @Published private(set) var jitActive = ip8_jit_is_active()
    @Published private(set) var jitBlocks: UInt64 = 0
    @Published private(set) var jitRetired: UInt64 = 0
    @Published private(set) var activeAppID = "home"
    @Published private(set) var activeAppTitle = "主屏幕 (iOS 11 桌面)"
    @Published private(set) var activeAppPath = "bundled://iphone8_ui"
    @Published private(set) var firmwareReady = false
    @Published private(set) var sharedCacheReady = false
    @Published private(set) var personaSummary = "iPhone 8 (iPhone10,1 · D20AP · A11)"
    @Published private(set) var probeOutput = ""
    @Published private(set) var errorMessage: String?
    @Published var toastMessage: String?

    private(set) var image: CGImage?
    weak var displayLayer: CALayer?

    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private let frameLock = NSLock()
    private var sessionGeneration: UInt64 = 0
    private var running = false
    private var workerThread: Thread?
    private var frameCount = 0
    private var totalFrames = 0
    private var frameWindow = Date()
    private var captureTimer: Timer?
    private var scriptDone = false
    private var scriptError = ""
    private var sleepAssertion: IOPMAssertionID = 0
    private var hasSleepAssertion = false

    static var storageRoot: URL {
        if let custom = ProcessInfo.processInfo.environment["IP8_DATA_HOME"], !custom.isEmpty {
            return URL(fileURLWithPath: custom, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".iphone8", isDirectory: true)
    }

    var firmwareRoot: URL {
        if let env = ProcessInfo.processInfo.environment["IP8_FIRMWARE_ROOT"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        return Self.storageRoot.appendingPathComponent("Firmware/ios11-15G77", isDirectory: true)
    }

    var dataRoot: URL { Self.storageRoot.appendingPathComponent("DeviceData", isDirectory: true) }
    var diagnosticsDir: URL { Self.storageRoot.appendingPathComponent("Diagnostics", isDirectory: true) }

    @MainActor
    func start() {
        guard !running else { return }
        try? FileManager.default.createDirectory(at: dataRoot, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: diagnosticsDir, withIntermediateDirectories: true)
        refreshPersona()
        jitActive = ip8_jit_is_active()

        let initialQuery = ProcessInfo.processInfo.environment["IP8_APP"] ?? ""
        if !initialQuery.isEmpty {
            launchByQuery(initialQuery)
        } else {
            launchApp(Self.homeApp, startUnlocked: false)
        }

        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification, object: nil, queue: .main
        ) { _ in
            iPhone8Session.shared.stop()
        }

        if ProcessInfo.processInfo.environment["IP8_CAPTURE"] == "1" {
            startCapture()
        }
        if let script = ProcessInfo.processInfo.environment["IP8_SCRIPT"], !script.isEmpty {
            runScript(script)
        }
    }

    func hostBinaryURL(for app: iPhone8GuestApp) -> URL? {
        if let guestPath = app.guestPath {
            let trimmed = guestPath.hasPrefix("/") ? String(guestPath.dropFirst()) : guestPath
            let url = firmwareRoot.appendingPathComponent(trimmed)
            return FileManager.default.isExecutableFile(atPath: url.path) ? url : nil
        }
        return Bundle.main.url(forResource: "iphone8_ui", withExtension: nil)
    }

    @MainActor
    func launchByQuery(_ rawQuery: String) {
        let q = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = q.lowercased()
        if lower == "lock" || lower == "lockscreen" {
            launchApp(Self.homeApp, startUnlocked: false)
            return
        }
        if lower == "home" || lower == "builtin" || lower == "springboard" {
            launchApp(Self.homeApp, startUnlocked: true)
            return
        }
        if let matched = Self.guestApps.first(where: {
            $0.id.lowercased() == lower
                || $0.title.lowercased() == lower
                || ($0.guestPath?.lowercased() == lower)
                || ($0.guestPath?.lowercased().contains(lower) == true)
        }) {
            launchApp(matched, startUnlocked: true)
            return
        }
        if q.hasPrefix("/Applications/") {
            let name = URL(fileURLWithPath: q).lastPathComponent
            let custom = iPhone8GuestApp(id: name.lowercased(), title: "\(name) (原版 15G77)", guestPath: q)
            launchApp(custom, startUnlocked: true)
            return
        }
        launchApp(Self.homeApp, startUnlocked: true)
    }

    @MainActor
    func launchApp(_ app: iPhone8GuestApp, startUnlocked: Bool = true) {
        guard let binaryURL = hostBinaryURL(for: app) else {
            errorMessage = "未找到可执行文件：\(app.guestPath ?? "iphone8_ui")"
            return
        }
        var errBuf = [CChar](repeating: 0, count: 512)
        let fwPath = firmwareReady ? firmwareRoot.path : ""

        frameLock.lock()
        sessionGeneration &+= 1
        frameLock.unlock()

        image = nil
        errorMessage = nil
        frameCount = 0
        framesPerSecond = 0
        executedInstructions = 0
        jitBlocks = 0
        jitRetired = 0
        if let layer = displayLayer {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            layer.contents = nil
            CATransaction.commit()
        }

        guard ip8_session_open_ex(binaryURL.path, fwPath, dataRoot.path, startUnlocked, &errBuf, errBuf.count) else {
            errorMessage = String(cString: errBuf)
            return
        }

        activeAppID = app.id
        activeAppTitle = app.title
        activeAppPath = app.guestPath ?? "bundled://iphone8_ui"
        updateHostBattery()

        if !running || workerThread == nil || workerThread?.isFinished == true {
            running = true
            setKeepAwake(true)
            let thread = Thread { [self] in
                self.runWorkerLoop()
            }
            thread.name = "iPhone8 AArch64 Guest"
            thread.stackSize = 8 * 1024 * 1024
            thread.qualityOfService = .userInteractive
            workerThread = thread
            thread.start()
        }
        if app.id != "home" || startUnlocked {
            showToast("已切换：\(app.title)")
        }
    }

    func stop() {
        running = false
        captureTimer?.invalidate()
        captureTimer = nil
        ip8_session_close()
        setKeepAwake(false)
    }

    func refreshPersona() {
        var buf = [CChar](repeating: 0, count: 1024)
        if ip8_persona_json(firmwareRoot.path, &buf, buf.count),
           let data = String(cString: buf).data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            firmwareReady = obj["firmware_ready"] as? Bool ?? false
            sharedCacheReady = obj["shared_cache_ready"] as? Bool ?? false
            let machine = obj["machine"] as? String ?? "iPhone10,1"
            let model = obj["model"] as? String ?? "D20AP"
            let os = obj["os"] as? String ?? "iPhone OS 11.4.1 (15G77)"
            personaSummary = "\(machine) · \(model) · \(os)"
        }
    }

    func runStockDyldProbe(_ guestPath: String = "/sbin/launchd") {
        guard firmwareReady else {
            probeOutput = "尚未检测到 iPhone 8 iOS 11.4.1 (15G77) RootFS：\n\(firmwareRoot.path)"
            return
        }
        probeOutput = "正在通过原版 iPhone 8 /usr/lib/dyld 引导 \(guestPath)…"
        let fw = firmwareRoot.path
        let data = dataRoot.path
        DispatchQueue.global(qos: .userInitiated).async {
            var out = [CChar](repeating: 0, count: 8192)
            _ = ip8_probe_stock_binary(fw, data, guestPath, 500_000, &out, out.count)
            let text = String(cString: out)
            DispatchQueue.main.async {
                self.probeOutput = text
            }
        }
    }

    func touch(_ phase: UInt32, x: CGFloat, y: CGFloat) {
        ip8_session_touch(phase, Float(x), Float(y))
    }

    @MainActor
    func pressHome() {
        if activeAppPath.hasPrefix("/") || errorMessage != nil {
            launchApp(Self.homeApp, startUnlocked: true)
        } else {
            ip8_session_home()
        }
    }

    @MainActor
    func saveScreenshot() {
        guard let image else { return }
        let dir = diagnosticsDir.appendingPathComponent("Screenshots", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        let out = dir.appendingPathComponent("iPhone8-\(f.string(from: Date())).png")
        writePNG(image, to: out)

        let nsImage = NSImage(cgImage: image, size: NSSize(width: image.width, height: image.height))
        NSPasteboard.general.clearContents()
        NSPasteboard.general.writeObjects([nsImage])
        showToast("已截屏并复制到剪贴板")
    }

    @MainActor
    func showToast(_ text: String) {
        toastMessage = text
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) { [weak self] in
            if self?.toastMessage == text { self?.toastMessage = nil }
        }
    }

    private func setKeepAwake(_ on: Bool) {
        if on && !hasSleepAssertion {
            var id: IOPMAssertionID = 0
            if IOPMAssertionCreateWithName(
                kIOPMAssertionTypePreventUserIdleDisplaySleep as CFString,
                IOPMAssertionLevel(kIOPMAssertionLevelOn),
                "iPhone 8 AArch64 Simulator" as CFString,
                &id
            ) == kIOReturnSuccess {
                sleepAssertion = id
                hasSleepAssertion = true
            }
        } else if !on && hasSleepAssertion {
            IOPMAssertionRelease(sleepAssertion)
            hasSleepAssertion = false
        }
    }

    private func updateHostBattery() {
        guard let blob = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let list = IOPSCopyPowerSourcesList(blob)?.takeRetainedValue() as? [CFTypeRef] else {
            ip8_session_set_battery(100)
            return
        }
        for src in list {
            if let info = IOPSGetPowerSourceDescription(blob, src)?.takeUnretainedValue() as? [String: Any] {
                let cur = info[kIOPSCurrentCapacityKey as String] as? Int ?? 100
                let maxC = max(1, info[kIOPSMaxCapacityKey as String] as? Int ?? 100)
                ip8_session_set_battery(Int32(max(0, min(100, cur * 100 / maxC))))
                return
            }
        }
        ip8_session_set_battery(100)
    }

    private func runWorkerLoop() {
        let ctx = Unmanaged.passUnretained(self).toOpaque()
        let cb: ip8_frame_handler = { ctx, pixels, width, height, executed in
            guard let ctx, let pixels else { return }
            Unmanaged<iPhone8Session>.fromOpaque(ctx).takeUnretainedValue()
                .handleFrame(pixels, width: Int(width), height: Int(height), executed: executed)
        }
        var err = [CChar](repeating: 0, count: 512)
        while running {
            frameLock.lock()
            let genBefore = sessionGeneration
            frameLock.unlock()
            let t0 = ProcessInfo.processInfo.systemUptime
            let rc = ip8_session_step(25_000_000, cb, ctx, &err, err.count)
            frameLock.lock()
            let genAfter = sessionGeneration
            frameLock.unlock()
            if genBefore != genAfter {
                continue
            }
            var launchReq = [CChar](repeating: 0, count: 256)
            if ip8_session_take_launch_request(&launchReq, launchReq.count) {
                let req = String(cString: launchReq)
                DispatchQueue.main.async { self.launchByQuery(req) }
                continue
            }
            if rc < 0 {
                let msg = String(cString: err)
                fputs("[iPhone8] step error: \(msg)\n", stderr)
                DispatchQueue.main.async { self.errorMessage = msg }
                return
            }
            let elapsed = ProcessInfo.processInfo.systemUptime - t0
            let sleepTime = (1.0 / 30.0) - elapsed
            if sleepTime > 0.002 {
                Thread.sleep(forTimeInterval: sleepTime)
            }
        }
    }

    private func handleFrame(_ pixels: UnsafePointer<UInt32>, width: Int, height: Int, executed: UInt64) {
        frameLock.lock()
        let gen = sessionGeneration
        frameLock.unlock()
        let byteCount = width * height * 4
        let copy = Data(bytes: pixels, count: byteCount)
        guard let provider = CGDataProvider(data: copy as CFData) else { return }
        let layout = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        guard let frame = CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: colorSpace, bitmapInfo: CGBitmapInfo(rawValue: layout),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ) else { return }

        if let layer = displayLayer {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            layer.contents = frame
            CATransaction.commit()
            CATransaction.flush()
        }

        let blocks = ip8_session_jit_blocks()
        let retired = ip8_session_jit_retired()
        DispatchQueue.main.async {
            self.frameLock.lock()
            let currentGen = self.sessionGeneration
            self.frameLock.unlock()
            guard gen == currentGen else { return }
            self.image = frame
            self.executedInstructions = executed
            self.jitBlocks = blocks
            self.jitRetired = retired
            self.frameCount += 1
            self.totalFrames += 1
            let dt = Date().timeIntervalSince(self.frameWindow)
            if dt >= 1.0 {
                self.framesPerSecond = Int((Double(self.frameCount) / dt).rounded())
                self.frameCount = 0
                self.frameWindow = Date()
            }
        }
    }

    private func startCapture() {
        captureTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            self?.writeStatus()
        }
    }

    private func writeStatus() {
        if let image {
            writePNG(image, to: diagnosticsDir.appendingPathComponent("frame.png"))
        }
        let status: [String: Any] = [
            "machine": "iPhone10,1",
            "model": "D20AP",
            "firmware_ready": firmwareReady,
            "shared_cache_ready": sharedCacheReady,
            "active_app": activeAppPath,
            "active_app_title": activeAppTitle,
            "jit_active": jitActive,
            "jit_blocks": jitBlocks,
            "jit_retired_instructions": jitRetired,
            "fps": framesPerSecond,
            "frames": totalFrames,
            "executed_instructions": executedInstructions,
            "script_done": scriptDone,
            "script_error": scriptError,
            "error": errorMessage ?? "",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: status, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: diagnosticsDir.appendingPathComponent("status.json"), options: .atomic)
        }
    }

    private func writePNG(_ img: CGImage, to url: URL) {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dest, img, nil)
        if CGImageDestinationFinalize(dest) {
            try? (data as Data).write(to: url, options: .atomic)
        }
    }

    private func runScript(_ script: String) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            for rawStep in script.split(separator: ";") {
                let parts = rawStep.split(separator: ":", maxSplits: 1).map(String.init)
                switch parts.first {
                case "wait":
                    Thread.sleep(forTimeInterval: Double(parts.last ?? "1") ?? 1)
                case "wait-frame":
                    let limit = Double(parts.last ?? "20") ?? 20
                    let deadline = ProcessInfo.processInfo.systemUptime + limit
                    while ProcessInfo.processInfo.systemUptime < deadline {
                        if DispatchQueue.main.sync(execute: { self.image != nil }) { break }
                        Thread.sleep(forTimeInterval: 0.05)
                    }
                case "wait-frames":
                    let targetDelta = max(1, Int(parts.last ?? "1") ?? 1)
                    let baseFrames = DispatchQueue.main.sync(execute: { self.totalFrames })
                    let deadline = ProcessInfo.processInfo.systemUptime + 20.0
                    while ProcessInfo.processInfo.systemUptime < deadline {
                        let cur = DispatchQueue.main.sync(execute: { (self.totalFrames, self.image != nil) })
                        if cur.1 && cur.0 >= baseFrames + targetDelta { break }
                        Thread.sleep(forTimeInterval: 0.05)
                    }
                case "tap":
                    let coords = (parts.last ?? "").split(separator: ",").compactMap { Double($0) }
                    if coords.count >= 2 {
                        self.touch(1, x: CGFloat(coords[0]), y: CGFloat(coords[1]))
                        Thread.sleep(forTimeInterval: 0.08)
                        self.touch(6, x: CGFloat(coords[0]), y: CGFloat(coords[1]))
                    }
                case "home":
                    DispatchQueue.main.sync {
                        self.pressHome()
                    }
                case "launch":
                    let target = parts.last ?? ""
                    DispatchQueue.main.sync {
                        self.launchByQuery(target)
                    }
                case "capture":
                    let name = parts.last ?? "frame"
                    DispatchQueue.main.sync {
                        if let img = self.image {
                            self.writePNG(img, to: self.diagnosticsDir.appendingPathComponent("step-\(name).png"))
                        } else {
                            self.scriptError = "no frame for \(name)"
                        }
                    }
                default:
                    break
                }
            }
            DispatchQueue.main.sync {
                self.scriptDone = true
                self.writeStatus()
                if ProcessInfo.processInfo.environment["IP8_QUIT_AFTER_SCRIPT"] == "1" {
                    NSApplication.shared.terminate(nil)
                }
            }
        }
    }
}

struct iPhone8SurfaceView: NSViewRepresentable {
    let scale: CGFloat

    func makeNSView(context: Context) -> iPhone8SurfaceNSView {
        let v = iPhone8SurfaceNSView()
        v.displayScale = scale
        iPhone8Session.shared.displayLayer = v.frames
        return v
    }

    func updateNSView(_ v: iPhone8SurfaceNSView, context: Context) {
        v.displayScale = scale
        iPhone8Session.shared.displayLayer = v.frames
    }
}

final class iPhone8SurfaceNSView: NSView {
    let frames = CALayer()
    var displayScale: CGFloat = 1.0

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.black.cgColor
        frames.contentsGravity = .resize
        frames.isOpaque = true
        layer?.addSublayer(frames)
    }

    required init?(coder: NSCoder) { fatalError("unused") }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        frames.frame = bounds
        CATransaction.commit()
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let p = guestPoint(from: event)
        iPhone8Session.shared.touch(1, x: p.x, y: p.y)
    }

    override func mouseDragged(with event: NSEvent) {
        let p = guestPoint(from: event)
        iPhone8Session.shared.touch(2, x: p.x, y: p.y)
    }

    override func mouseUp(with event: NSEvent) {
        let p = guestPoint(from: event)
        iPhone8Session.shared.touch(6, x: p.x, y: p.y)
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == 53 {
            iPhone8Session.shared.pressHome()
        } else {
            super.keyDown(with: event)
        }
    }

    private func guestPoint(from event: NSEvent) -> CGPoint {
        let local = convert(event.locationInWindow, from: nil)
        let s = max(displayScale, 0.1)
        return CGPoint(x: min(374.9, max(0, local.x / s)), y: min(666.9, max(0, local.y / s)))
    }
}

struct iPhone8App: App {
    @NSApplicationDelegateAdaptor(iPhone8AppDelegate.self) private var delegate
    @StateObject private var session = iPhone8Session.shared
    @State private var showsProbeSheet = false

    var body: some Scene {
        WindowGroup("iPhone 8 · iOS 11.4.1 (A11 ARM64)") {
            iPhone8ChassisView(showsProbeSheet: $showsProbeSheet)
                .environmentObject(session)
                .onAppear { session.start() }
        }
        .windowResizability(.contentSize)
        .commands {
            CommandMenu("iPhone 8") {
                Menu("切换原版 iOS 11 应用") {
                    ForEach(iPhone8Session.guestApps) { app in
                        Button(app.title) {
                            session.launchApp(app)
                        }
                        .disabled(session.hostBinaryURL(for: app) == nil)
                    }
                }
                Divider()
                Button("Touch ID 主屏幕按钮") { session.pressHome() }
                    .keyboardShortcut("h", modifiers: [.command, .shift])
                Button("截屏并复制到剪贴板") { session.saveScreenshot() }
                    .keyboardShortcut("s", modifiers: [.command])
                Button("原版 15G77 dyld 探针…") {
                    showsProbeSheet = true
                    session.runStockDyldProbe("/sbin/launchd")
                }
                Divider()
                Button("打开数据目录") {
                    NSWorkspace.shared.open(iPhone8Session.storageRoot)
                }
            }
        }
    }
}

struct iPhone8ChassisView: View {
    @EnvironmentObject private var session: iPhone8Session
    @Binding var showsProbeSheet: Bool
    private let scale: CGFloat = 1.0

    var body: some View {
        ZStack {
            VStack(spacing: 10) {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text("iPhone 8")
                                .font(.headline)
                                .foregroundStyle(.white)
                            Text(session.jitActive ? "JIT \(session.jitBlocks)块" : "解释器")
                                .font(.caption2.monospacedDigit().weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1.5)
                                .background(
                                    (session.jitActive ? Color.green : Color.gray).opacity(0.24),
                                    in: Capsule()
                                )
                                .foregroundStyle(session.jitActive ? .green : .secondary)
                        }
                        Text(session.personaSummary)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Menu {
                        ForEach(iPhone8Session.guestApps) { app in
                            Button {
                                session.launchApp(app)
                            } label: {
                                if app.id == session.activeAppID {
                                    Label(app.title, systemImage: "checkmark")
                                } else {
                                    Text(app.title)
                                }
                            }
                            .disabled(session.hostBinaryURL(for: app) == nil)
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "square.grid.2x2")
                            Text(session.activeAppTitle)
                                .lineLimit(1)
                        }
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.white.opacity(0.12), in: Capsule())
                        .foregroundStyle(.white)
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                    .help("切换原版 iOS 11 应用")
                    Text(String(format: "%.0fM", Double(session.executedInstructions) / 1_000_000.0))
                        .font(.caption2.monospacedDigit().weight(.semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.blue.opacity(0.24), in: Capsule())
                        .foregroundStyle(.cyan)
                    Button {
                        session.saveScreenshot()
                    } label: {
                        Image(systemName: "camera").foregroundStyle(.white)
                    }
                    .buttonStyle(.borderless)
                    .help("截屏 (⌘S)")
                    Button {
                        showsProbeSheet = true
                        session.runStockDyldProbe("/sbin/launchd")
                    } label: {
                        Image(systemName: "terminal").foregroundStyle(.white)
                    }
                    .buttonStyle(.borderless)
                    .help("原版 15G77 dyld 探针")
                }
                .padding(.horizontal, 16)
                .padding(.top, 10)

                // Space Gray iPhone 8 bezel
                VStack(spacing: 12) {
                    // Top earpiece & camera
                    HStack(spacing: 10) {
                        Circle().fill(Color(white: 0.22)).frame(width: 7, height: 7)
                        Capsule().fill(Color(white: 0.22)).frame(width: 48, height: 4)
                    }
                    .padding(.top, 12)

                    ZStack {
                        Color.black
                        iPhone8SurfaceView(scale: scale)
                        if let err = session.errorMessage {
                            VStack(spacing: 12) {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .font(.title2)
                                    .foregroundStyle(.orange)
                                Text("应用运行中断")
                                    .font(.headline)
                                    .foregroundStyle(.white)
                                Text(err)
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.red)
                                    .multilineTextAlignment(.center)
                                    .textSelection(.enabled)
                                Button("按 Home 返回主屏幕") {
                                    session.pressHome()
                                }
                                .buttonStyle(.borderedProminent)
                            }
                            .padding(18)
                            .background(Color.black.opacity(0.86), in: RoundedRectangle(cornerRadius: 14))
                            .padding(20)
                        }
                    }
                    .frame(width: 375 * scale, height: 667 * scale)
                    .clipShape(RoundedRectangle(cornerRadius: 3, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.12), lineWidth: 1)
                    )
                    .padding(.horizontal, 14)

                    // Touch ID Home Button with metallic ring
                    Button {
                        session.pressHome()
                    } label: {
                        ZStack {
                            Circle()
                                .fill(Color(white: 0.06))
                                .frame(width: 50, height: 50)
                            Circle()
                                .strokeBorder(
                                    LinearGradient(colors: [Color(white: 0.55), Color(white: 0.22), Color(white: 0.48)],
                                                   startPoint: .topLeading, endPoint: .bottomTrailing),
                                    lineWidth: 2.2
                                )
                                .frame(width: 50, height: 50)
                        }
                    }
                    .buttonStyle(.plain)
                    .help("Touch ID 主屏幕按钮 (⌘⇧H / Esc)")
                    .padding(.bottom, 12)
                }
                .background(
                    RoundedRectangle(cornerRadius: 36, style: .continuous)
                        .fill(Color(white: 0.11))
                        .overlay(
                            RoundedRectangle(cornerRadius: 36, style: .continuous)
                                .strokeBorder(Color.white.opacity(0.16), lineWidth: 1.5)
                        )
                )
                .padding(.horizontal, 14)
                .padding(.bottom, 14)
            }

            if let toast = session.toastMessage {
                VStack {
                    Spacer()
                    Text(toast)
                        .font(.callout.weight(.medium))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(.bottom, 22)
                }
            }
        }
        .background(Color(white: 0.05))
        .preferredColorScheme(.dark)
        .sheet(isPresented: $showsProbeSheet) {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("iPhone 8 原版固件 15G77 /usr/lib/dyld 引导探针")
                        .font(.headline)
                    Spacer()
                    Button("关闭") { showsProbeSheet = false }
                }
                HStack(spacing: 8) {
                    Button("引导 /sbin/launchd") { session.runStockDyldProbe("/sbin/launchd") }
                    Button("引导 /Applications/Preferences.app/Preferences") {
                        session.runStockDyldProbe("/Applications/Preferences.app/Preferences")
                    }
                }
                ScrollView {
                    Text(session.probeOutput.isEmpty ? "点击上方按钮启动原版 15G77 ARM64 dyld 引导探测" : session.probeOutput)
                        .font(.system(.caption, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                        .padding(10)
                }
                .background(Color.black.opacity(0.35), in: RoundedRectangle(cornerRadius: 8))
            }
            .padding(18)
            .frame(width: 560, height: 400)
        }
    }
}
