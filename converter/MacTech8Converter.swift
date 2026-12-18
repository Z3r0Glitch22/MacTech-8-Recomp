import AppKit
import CryptoKit
import Foundation
import SwiftUI

// MARK: - Constants and helpers

let gameExeSHA = "80ae52b96b0060122a8b4ea402490b838e5b791c5d5d2f161d970556e3d86d6f"
let binkSHA = "87ded62da5cedb9083016833dc7149af1f4c14aeebc25d91f3ea60ce7130e338"
let appFileName = "DOOM The Dark Ages.app"

func sha256File(_ url: URL) -> String? {
    guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
        let data = (try? handle.read(upToCount: 1 << 20)) ?? nil
        if data == nil || data!.isEmpty { break }
        hasher.update(data: data!)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

func runTool(_ path: String, _ args: [String], timeout: TimeInterval = 30) -> (Int32, String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: path)
    process.arguments = args
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    do { try process.run() } catch { return (-1, error.localizedDescription) }
    let deadline = Date().addingTimeInterval(timeout)
    while process.isRunning && Date() < deadline { usleep(50_000) }
    if process.isRunning { process.terminate() }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    let text = String(data: data, encoding: .utf8) ?? ""
    return (process.terminationStatus, text.trimmingCharacters(in: .whitespacesAndNewlines))
}

func findPython() -> String? {
    for candidate in ["/usr/bin/python3", "/opt/homebrew/bin/python3", "/usr/local/bin/python3"] {
        guard FileManager.default.isExecutableFile(atPath: candidate) else { continue }
        let (status, _) = runTool(candidate, ["-c", "import capstone, lief"])
        if status == 0 { return candidate }
    }
    return nil
}

func steamLibraryGameDirectories() -> [URL] {
    let fm = FileManager.default
    let home = fm.homeDirectoryForCurrentUser
    var roots: [URL] = []
    let defaultSteam = home.appendingPathComponent("Library/Application Support/Steam")
    roots.append(defaultSteam)
    let vdf = defaultSteam.appendingPathComponent("steamapps/libraryfolders.vdf")
    if let text = try? String(contentsOf: vdf, encoding: .utf8) {
        let regex = try? NSRegularExpression(pattern: "\"path\"\\s+\"([^\"]+)\"")
        let ns = text as NSString
        regex?.enumerateMatches(in: text, range: NSRange(location: 0, length: ns.length)) { match, _, _ in
            if let match = match, match.numberOfRanges > 1 {
                let p = ns.substring(with: match.range(at: 1))
                roots.append(URL(fileURLWithPath: p))
            }
        }
    }
    return roots.map { $0.appendingPathComponent("steamapps/common/DOOMTheDarkAges") }
}

func detectGameDirectory() -> URL? {
    let fm = FileManager.default
    for dir in steamLibraryGameDirectories() {
        if fm.fileExists(atPath: dir.appendingPathComponent("DOOMTheDarkAges.exe").path) { return dir }
    }
    let environment = ProcessInfo.processInfo.environment["MT8_GAME_DIR"]
    if let env = environment, !env.isEmpty {
        let url = URL(fileURLWithPath: env)
        if fm.fileExists(atPath: url.appendingPathComponent("DOOMTheDarkAges.exe").path) { return url }
    }
    let remembered = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/MacTech8/game-dir.txt")
    if let text = try? String(contentsOf: remembered, encoding: .utf8) {
        let url = URL(fileURLWithPath: text.trimmingCharacters(in: .whitespacesAndNewlines))
        if fm.fileExists(atPath: url.appendingPathComponent("DOOMTheDarkAges.exe").path) { return url }
    }
    return nil
}

// MARK: - Work directory and conversion runner

final class ConversionRunner {
    let workRoot: URL
    var frameworkDir: URL { workRoot.appendingPathComponent("framework") }
    var projectDir: URL { workRoot.appendingPathComponent("DoomTheDarkAges-Recomp") }
    var appURL: URL { projectDir.appendingPathComponent("build/\(appFileName)") }

    init(workRoot: URL? = nil) {
        if let explicit = workRoot {
            self.workRoot = explicit
        } else {
            let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            self.workRoot = base.appendingPathComponent("MacTech8/Converter")
        }
    }

    static func bundleResource(_ name: String) -> URL {
        if let res = Bundle.main.resourceURL {
            let url = res.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        // Development fallback: run from the repository's converter source directory.
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        return cwd.appendingPathComponent(name)
    }

    func prepareWorkDirectory(clean: Bool = false) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: workRoot, withIntermediateDirectories: true)
        if clean {
            try? fm.removeItem(at: frameworkDir)
            try? fm.removeItem(at: projectDir)
        }
        let bundledFramework = ConversionRunner.bundleResource("framework")
        guard fm.fileExists(atPath: bundledFramework.appendingPathComponent("win64/win64.mk").path) else {
            throw NSError(domain: "MacTech8Converter", code: 2, userInfo: [NSLocalizedDescriptionKey:
                "The converter's embedded framework resources are missing. Rebuild or re-download the converter app."])
        }
        let frameworkReady = fm.fileExists(atPath: frameworkDir.appendingPathComponent("win64/win64.mk").path)
            && fm.fileExists(atPath: frameworkDir.appendingPathComponent("profiles/doom-the-dark-ages/scripts/build.sh").path)
        if !frameworkReady {
            if fm.fileExists(atPath: frameworkDir.path) { try fm.removeItem(at: frameworkDir) }
            try fm.copyItem(at: bundledFramework, to: frameworkDir)
        }
        let profileSource = frameworkDir.appendingPathComponent("profiles/doom-the-dark-ages")
        guard fm.fileExists(atPath: profileSource.path) else {
            throw NSError(domain: "MacTech8Converter", code: 3, userInfo: [NSLocalizedDescriptionKey:
                "The DOOM: The Dark Ages conversion profile is missing from the converter resources."])
        }
        try fm.createDirectory(at: projectDir, withIntermediateDirectories: true)
        for item in ["Makefile", "modules.mk", "recomp.json", "scripts", "src", "vendor"] {
            let src = profileSource.appendingPathComponent(item)
            let dst = projectDir.appendingPathComponent(item)
            if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
            try fm.copyItem(at: src, to: dst)
        }
        let frameworkLink = projectDir.appendingPathComponent("framework")
        if fm.fileExists(atPath: frameworkLink.path) || (try? frameworkLink.checkResourceIsReachable()) == true {
            try? fm.removeItem(at: frameworkLink)
        }
        try fm.createSymbolicLink(atPath: frameworkLink.path, withDestinationPath: frameworkDir.path)
        // Keep scripts executable after copying.
        if let enumerator = fm.enumerator(at: projectDir.appendingPathComponent("scripts"), includingPropertiesForKeys: nil) {
            for case let url as URL in enumerator {
                try? fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
            }
        }
    }

    func run(gameDirectory: URL, renderer: String, clean: Bool = false, onLine: @escaping (String) -> Void, completion: @escaping (Int32) -> Void) {
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try self.prepareWorkDirectory(clean: clean)
            } catch {
                onLine("error: \(error.localizedDescription)")
                completion(1)
                return
            }
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/bin/bash")
            process.arguments = [self.projectDir.appendingPathComponent("scripts/build.sh").path, gameDirectory.path]
            process.currentDirectoryURL = self.projectDir
            var env = ProcessInfo.processInfo.environment
            env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
            if let python = findPython() { env["MT8_PYTHON"] = python }
            env["MT8_CAPTURE_SECONDS"] = "210"
            process.environment = env
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            let handle = pipe.fileHandleForReading
            var pending = Data()
            handle.readabilityHandler = { fileHandle in
                let data = fileHandle.availableData
                if data.isEmpty {
                    handle.readabilityHandler = nil
                    if !pending.isEmpty, let line = String(data: pending, encoding: .utf8) { onLine(line) }
                    pending.removeAll()
                    return
                }
                pending.append(data)
                while let newline = pending.firstIndex(of: 0x0A) {
                    let lineData = pending.subdata(in: pending.startIndex..<newline)
                    pending.removeSubrange(pending.startIndex...newline)
                    let line = String(data: lineData, encoding: .utf8) ?? ""
                    onLine(line)
                }
            }
            do {
                try process.run()
            } catch {
                onLine("error: could not start conversion: \(error.localizedDescription)")
                completion(1)
                return
            }
            process.waitUntilExit()
            DispatchQueue.main.async {
                pipe.fileHandleForReading.readabilityHandler = nil
                completion(process.terminationStatus)
            }
        }
    }

    func launch(app: URL, gameDirectory: URL, renderer: String) -> String? {
        let executable = app.appendingPathComponent("Contents/MacOS/DoomTheDarkAges")
        guard FileManager.default.isExecutableFile(atPath: executable.path) else { return "The converted app has not been built yet." }
        let process = Process()
        process.executableURL = executable
        process.arguments = [gameDirectory.appendingPathComponent("DOOMTheDarkAges.exe").path,
                             gameDirectory.path, "+logFile", "0"]
        var env = ProcessInfo.processInfo.environment
        for key in ["SteamAppId", "SteamGameId", "SteamOverlayGameId"] { env.removeValue(forKey: key) }
        env["MT8_GAME_DIR"] = gameDirectory.path
        if renderer == "kosmickrisp" {
            env["RT_GRAPHICS"] = "kosmickrisp"
            env["MT8_RENDERER_MODE"] = "historical"
            env["MT8_NATIVE_GUEST"] = "0"
        } else {
            env["RT_GRAPHICS"] = "own"
            env["MT8_RENDERER_MODE"] = "native"
            env["MT8_NATIVE_GUEST"] = "1"
        }
        process.environment = env
        do { try process.run(); return nil } catch { return error.localizedDescription }
    }
}

// MARK: - UI model

final class ConverterModel: ObservableObject {
    @Published var gamePath: String = ""
    @Published var renderer: String = UserDefaults.standard.string(forKey: "renderer") ?? "native" {
        didSet { UserDefaults.standard.set(renderer, forKey: "renderer") }
    }
    @Published var logs: [String] = []
    @Published var running = false
    @Published var progress: Double = 0
    @Published var status: String = "Ready. Select your game folder and click Convert."
    @Published var errorMessage: String?
    @Published var appReady = false
    @Published var validation: [String] = []
    @Published var validationOK = false

    let runner = ConversionRunner()
    let maxLogLines = 3000

    init() {
        if let detected = detectGameDirectory() {
            gamePath = detected.path
        }
        refreshValidation()
    }

    func appendLog(_ line: String) {
        DispatchQueue.main.async {
            self.logs.append(line)
            if self.logs.count > self.maxLogLines { self.logs.removeFirst(self.logs.count - self.maxLogLines) }
            if line.hasPrefix("==> [") {
                if let close = line.firstIndex(of: "]") {
                    let inside = line[line.index(line.startIndex, offsetBy: 5)..<close]
                    let parts = inside.split(separator: "/")
                    if let first = parts.first, let value = Double(first) {
                        let total = parts.count > 1 ? (Double(parts[1]) ?? 8) : 8
                        self.progress = min(1.0, max(0.02, value / total))
                    }
                }
                self.status = line
            }
        }
    }

    func refreshValidation() {
        let fm = FileManager.default
        var lines: [String] = []
        var ok = true
        let arm = ProcessInfo.processInfo.machineArchitecture == "arm64"
        lines.append((arm ? "OK  " : "ERR ") + "Apple Silicon (arm64) Mac")
        if !arm { ok = false }
        let (metalStatus, _) = runTool("/usr/bin/xcrun", ["--sdk", "macosx", "metal", "--version"])
        lines.append((metalStatus == 0 ? "OK  " : "ERR ") + "Xcode Metal compiler and macOS SDK")
        if metalStatus != 0 { ok = false }
        if let python = findPython() {
            lines.append("OK  Python dependencies (capstone, lief) at \(python)")
        } else {
            lines.append("WARN Python dependencies missing; conversion will create .venv with pip (network needed)")
        }
        let gameURL = URL(fileURLWithPath: expandPath(gamePath))
        let exe = gameURL.appendingPathComponent("DOOMTheDarkAges.exe")
        let bink = gameURL.appendingPathComponent("bink2w64.dll")
        if fm.fileExists(atPath: exe.path), sha256File(exe) == gameExeSHA,
           fm.fileExists(atPath: bink.path), sha256File(bink) == binkSHA {
            lines.append("OK  Supported DOOM: The Dark Ages image and bink2w64.dll verified")
        } else {
            lines.append("ERR Game folder must contain the supported DOOMTheDarkAges.exe and bink2w64.dll")
            ok = false
        }
        let steamRunning = NSWorkspace.shared.runningApplications.contains { ($0.bundleIdentifier ?? "").lowercased().contains("steam") }
        lines.append((steamRunning ? "OK  " : "WARN ") + "Steam client running (required for ownership and online sign-in at launch)")
        DispatchQueue.main.async {
            self.validation = lines
            self.validationOK = ok
        }
    }

    func expandPath(_ path: String) -> String {
        (path as NSString).expandingTildeInPath
    }

    func chooseGameFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Select Game Folder"
        panel.message = "Select the DOOM: The Dark Ages folder containing DOOMTheDarkAges.exe"
        if panel.runModal() == .OK, let url = panel.url {
            gamePath = url.path
            refreshValidation()
        }
    }

    func detectGame() {
        if let url = detectGameDirectory() {
            gamePath = url.path
            refreshValidation()
        } else {
            errorMessage = "DOOM: The Dark Ages was not found in your Steam libraries. Use Choose Folder to select the folder containing DOOMTheDarkAges.exe."
        }
    }

    func startConversion(reset: Bool = false) {
        guard !running else { return }
        errorMessage = nil
        refreshValidation()
        guard validationOK else {
            errorMessage = "Fix the requirements marked ERR above before converting."
            status = "Requirements not met."
            return
        }
        let gameURL = URL(fileURLWithPath: expandPath(gamePath))
        running = true
        appReady = false
        progress = 0.02
        status = "Starting conversion..."
        logs.removeAll()
        appendLog("Converting \(gameURL.path)")
        appendLog("Renderer default: \(renderer == "native" ? "Native Metal 4" : "KosmicKrisp (Vulkan fallback)")")
        runner.run(gameDirectory: gameURL, renderer: renderer, clean: reset, onLine: { [weak self] line in
            self?.appendLog(line)
        }, completion: { [weak self] code in
            guard let self = self else { return }
            self.running = false
            let app = self.runner.appURL
            if code == 0, FileManager.default.fileExists(atPath: app.path) {
                self.appReady = true
                self.progress = 1.0
                self.status = "Conversion complete. The native app is ready to launch."
                self.appendLog("Conversion complete: \(app.path)")
            } else {
                self.progress = 0
                self.status = "Conversion failed (exit \(code)). Review the log for details."
                self.errorMessage = "Conversion failed (exit \(code)). The log below contains the failing step; common causes are a missing game file, missing Xcode Metal tools, or no network for first-time Python dependencies."
                self.appReady = FileManager.default.fileExists(atPath: app.path)
            }
        })
    }

    func launch() {
        let gameURL = URL(fileURLWithPath: expandPath(gamePath))
        if let error = runner.launch(app: runner.appURL, gameDirectory: gameURL, renderer: renderer) {
            errorMessage = error
        } else {
            status = "Launched DOOM: The Dark Ages (\(renderer == "native" ? "Native Metal 4" : "KosmicKrisp"))."
        }
    }

    func revealApp() {
        let app = runner.appURL
        if FileManager.default.fileExists(atPath: app.path) {
            NSWorkspace.shared.activateFileViewerSelecting([app])
        }
    }
}

extension ProcessInfo {
    var machineArchitecture: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: info.machine) { raw in
            String(bytes: raw.prefix { $0 != 0 }, encoding: .utf8) ?? ""
        }
    }
}

// MARK: - SwiftUI view

struct ContentView: View {
    @StateObject var model = ConverterModel()

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Mac Tech 8 Converter").font(.largeTitle.bold())
                    Text("Convert your owned DOOM: The Dark Ages installation into a native Apple Silicon Mac application")
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Auto-detect") { model.detectGame() }
            }
            GroupBox("Game installation") {
                HStack {
                    TextField("Path to DOOMTheDarkAges folder", text: $model.gamePath)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit { model.refreshValidation() }
                    Button("Choose Folder...") { model.chooseGameFolder() }
                }
                .padding(.vertical, 4)
            }
            GroupBox("Renderer") {
                Picker("Renderer for Launch Game (converted app defaults to Native Metal 4)", selection: $model.renderer) {
                    Text("Native Metal 4 (hardware RT + MetalFX, default)").tag("native")
                    Text("KosmicKrisp (Vulkan fallback path; requires a KosmicKrisp driver)").tag("kosmickrisp")
                }
                .pickerStyle(.radioGroup)
                .padding(.vertical, 4)
            }
            GroupBox("Requirements") {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(Array(model.validation.enumerated()), id: \.offset) { _, line in
                        Text(line).font(.system(.caption, design: .monospaced))
                            .foregroundStyle(line.hasPrefix("ERR") ? .red : (line.hasPrefix("WARN") ? .orange : .primary))
                    }
                }.frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 4)
            }
            HStack {
                Button(model.running ? "Converting..." : "Convert") { model.startConversion() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(model.running)
                Button("Clean Rebuild") { model.startConversion(reset: true) }
                    .disabled(model.running)
                if model.running {
                    ProgressView(value: model.progress).frame(width: 180)
                }
                Spacer()
                Button("Launch Game") { model.launch() }.disabled(!model.appReady || model.running)
                Button("Reveal App") { model.revealApp() }.disabled(!model.appReady)
            }
            Text(model.status).font(.callout).foregroundStyle(.secondary)
            if let error = model.errorMessage {
                Text(error).font(.callout).foregroundStyle(.red).textSelection(.enabled)
            }
            GroupBox("Conversion log") {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 1) {
                            ForEach(Array(model.logs.enumerated()), id: \.offset) { index, line in
                                Text(line).font(.system(size: 11, design: .monospaced))
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .id(index)
                            }
                        }.padding(4)
                    }
                    .frame(minHeight: 220)
                    .onChange(of: model.logs.count) { _, count in
                        if count > 0 { proxy.scrollTo(count - 1, anchor: .bottom) }
                    }
                }
            }
            Text("No game files are uploaded or embedded. Conversion runs locally and builds the app from your own installation.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(18)
        .frame(minWidth: 860, minHeight: 760)
        .onAppear { model.refreshValidation() }
    }
}

@main
struct ConverterApp: App {
    init() {
        let args = CommandLine.arguments
        if args.contains("--headless") {
            exit(runHeadless(Array(args.dropFirst())))
        }
    }
    var body: some Scene {
        WindowGroup { ContentView() }
            .windowResizability(.contentMinSize)
    }
}

func runHeadless(_ args: [String]) -> Int32 {
    var gamePath = detectGameDirectory()?.path ?? ""
    var workPath = ""
    var renderer = "native"
    var clean = true
    var i = 0
    while i < args.count {
        switch args[i] {
        case "--game": if i + 1 < args.count { gamePath = args[i + 1]; i += 1 }
        case "--work": if i + 1 < args.count { workPath = args[i + 1]; i += 1 }
        case "--renderer": if i + 1 < args.count { renderer = args[i + 1]; i += 1 }
        case "--reuse": clean = false
        default: break
        }
        i += 1
    }
    guard !gamePath.isEmpty else {
        fputs("error: no game folder (use --game PATH)\n", stderr)
        return 2
    }
    _ = renderer   // the converted app always defaults to Native Metal 4; renderer selection is used by Launch Game
    let workRoot = workPath.isEmpty ? nil : URL(fileURLWithPath: workPath)
    let runner = ConversionRunner(workRoot: workRoot)
    do { try runner.prepareWorkDirectory(clean: clean) } catch {
        fputs("error: \(error.localizedDescription)\n", stderr)
        return 1
    }
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/bin/bash")
    process.arguments = [runner.projectDir.appendingPathComponent("scripts/build.sh").path, gamePath]
    process.currentDirectoryURL = runner.projectDir
    var env = ProcessInfo.processInfo.environment
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
    if let python = findPython() { env["MT8_PYTHON"] = python }
    env["MT8_CAPTURE_SECONDS"] = "210"
    process.environment = env
    do { try process.run() } catch {
        fputs("error: \(error.localizedDescription)\n", stderr)
        return 1
    }
    process.waitUntilExit()
    if process.terminationStatus == 0 {
        print("APP=\(runner.appURL.path)")
    }
    return process.terminationStatus
}
