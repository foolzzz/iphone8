import AppKit
import Foundation

private func runSelfTest() -> Int32 {
    let cpuOk = ip8_self_test() == 1
    let hasGuest = Bundle.main.url(forResource: "iphone8_ui", withExtension: nil) != nil
    var buf = [CChar](repeating: 0, count: 1024)
    let fwPath = iPhone8Session.shared.firmwareRoot.path
    let personaOk = ip8_persona_json(fwPath, &buf, buf.count)
    let personaJSON = String(cString: buf)
    let ok = cpuOk && hasGuest && personaOk
    let report: [String: Any] = [
        "ok": ok,
        "a64cpu_self_test": cpuOk,
        "jit_active": ip8_jit_is_active(),
        "guest_bundled": hasGuest,
        "persona": personaJSON,
        "storage_root": iPhone8Session.storageRoot.path,
    ]
    if let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    }
    return ok ? 0 : 1
}

if CommandLine.arguments.contains("--self-test") {
    exit(runSelfTest())
}

NSApplication.shared.setActivationPolicy(.regular)
DispatchQueue.main.async {
    NSApplication.shared.activate(ignoringOtherApps: true)
}
iPhone8App.main()
