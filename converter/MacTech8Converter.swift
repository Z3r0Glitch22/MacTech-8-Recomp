import AppKit
import CryptoKit
import UniformTypeIdentifiers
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


let requiredFrameworkResourcePaths: [String] = [
    "win64/win64.mk",
    "win64/runtime/native/renderer/MT8NativeGuest.m",
    "profiles/doom-the-dark-ages/scripts/build.sh",
    "profiles/doom-the-dark-ages/scripts/capture_shaders.py",
    "profiles/doom-the-dark-ages/scripts/build_shaders.py",
    "profiles/doom-the-dark-ages/scripts/prepare_generated.py",
    "profiles/doom-the-dark-ages/src/game.c",
    "profiles/doom-the-dark-ages/vendor/libMoltenVK.1.4.3.dylib",
    "tools/mt8_guest_shaders.py",
    "tools/mt8_guest_rt_shaders.py",
    "tools/spirv_cross_metal4rt",
]
let frameworkManifestFilename = "framework-manifest.json"
let frameworkStateFilename = ".converter-workspace-state.json"

func sha256Data(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

struct FrameworkResource: Codable {
    let path: String
    let type: String
    let size: Int?
    let sha256: String?
    let target: String?
}

struct FrameworkManifest: Codable {
    let schema_version: Int
    let converter_version: String
    let converter_build: String
    let framework_source_revision: String
    let framework_source_describe: String
    let framework_source_dirty: Bool
    let framework_build_identifier: String
    let resource_tree_sha256: String
    let required_resources: [String]
    let resource_count: Int
    let resources: [FrameworkResource]
}

struct WorkspaceState: Codable {
    let schema_version: Int
    let framework_build_identifier: String
    let framework_manifest_sha256: String
    let framework_source_revision: String
    let updated_at: String
    let generated_artifacts_invalidated: Bool
}

enum ConverterError: LocalizedError {
    case framework(String)

    var errorDescription: String? {
        switch self {
        case .framework(let message): return message
        }
    }
}

func entryExists(_ url: URL) -> Bool {
    let fm = FileManager.default
    if fm.fileExists(atPath: url.path) { return true }
    return (try? fm.destinationOfSymbolicLink(atPath: url.path)) != nil
}

func readFrameworkManifest(from directory: URL) throws -> (FrameworkManifest, Data, String) {
    let manifestURL = directory.appendingPathComponent(frameworkManifestFilename)
    guard let data = try? Data(contentsOf: manifestURL) else {
        throw ConverterError.framework("Framework manifest is missing at \(manifestURL.path). Rebuild or re-download the converter app.")
    }
    let manifest: FrameworkManifest
    do {
        manifest = try JSONDecoder().decode(FrameworkManifest.self, from: data)
    } catch {
        throw ConverterError.framework("Framework manifest at \(manifestURL.path) is malformed: \(error.localizedDescription)")
    }
    guard manifest.schema_version == 1 else {
        throw ConverterError.framework("Unsupported framework manifest schema \(manifest.schema_version) at \(manifestURL.path).")
    }
    guard !manifest.framework_build_identifier.isEmpty, !manifest.resources.isEmpty else {
        throw ConverterError.framework("Framework manifest at \(manifestURL.path) has no build identifier or resources.")
    }
    let declared = Set(manifest.resources.map { $0.path })
    let required = Set(requiredFrameworkResourcePaths).union(manifest.required_resources)
    let missing = required.subtracting(declared).sorted()
    if !missing.isEmpty {
        throw ConverterError.framework("Framework manifest is missing required resource declarations: \(missing.joined(separator: ", ")).")
    }
    return (manifest, data, sha256Data(data))
}

func validateFrameworkDirectory(_ directory: URL, expectedManifestData: Data? = nil,
                                expectedManifest: FrameworkManifest? = nil,
                                verifyHashes: Bool = true) -> [String] {
    if !entryExists(directory) { return ["framework directory is missing: \(directory.path)"] }
    let manifest: FrameworkManifest
    let data: Data
    do {
        (manifest, data, _) = try readFrameworkManifest(from: directory)
    } catch {
        return [error.localizedDescription]
    }
    var errors: [String] = []
    if let expected = expectedManifestData, data != expected {
        errors.append("installed framework manifest differs from the embedded framework manifest")
    }
    if let expected = expectedManifest {
        if manifest.framework_build_identifier != expected.framework_build_identifier {
            errors.append("installed framework build \(manifest.framework_build_identifier) does not match embedded build \(expected.framework_build_identifier)")
        }
        if manifest.resource_tree_sha256 != expected.resource_tree_sha256 {
            errors.append("installed framework resource tree does not match the embedded resource tree")
        }
    }
    let fm = FileManager.default
    let declared = Set(manifest.resources.map { $0.path })
    let required = Set(requiredFrameworkResourcePaths).union(manifest.required_resources)
    for item in required.subtracting(declared).sorted() {
        errors.append("required framework resource \(item) is not present in the manifest")
    }
    for resource in manifest.resources {
        let parts = resource.path.split(separator: "/")
        if resource.path.hasPrefix("/") || parts.contains("..") || parts.isEmpty {
            errors.append("unsafe resource path in framework manifest: \(resource.path)")
            continue
        }
        let full = directory.appendingPathComponent(resource.path)
        let attrs = try? fm.attributesOfItem(atPath: full.path)
        let fileType = attrs?[.type] as? FileAttributeType
        switch resource.type {
        case "file":
            if fileType != .typeRegular {
                errors.append("missing framework resource \(resource.path)")
                continue
            }
            if let expectedSize = resource.size,
               let actualSize = (attrs?[.size] as? NSNumber)?.intValue, actualSize != expectedSize {
                errors.append("framework resource \(resource.path) size \(actualSize) does not match manifest size \(expectedSize)")
                continue
            }
            if verifyHashes, let expectedHash = resource.sha256 {
                if sha256File(full) != expectedHash {
                    errors.append("framework resource \(resource.path) failed SHA-256 validation")
                }
            }
        case "symlink":
            if fileType != .typeSymbolicLink {
                errors.append("framework symlink \(resource.path) is missing")
            } else if let actualTarget = try? fm.destinationOfSymbolicLink(atPath: full.path),
                      let expectedTarget = resource.target, actualTarget != expectedTarget {
                errors.append("framework symlink \(resource.path) target differs from manifest")
            }
        default:
            errors.append("unsupported framework resource type \(resource.type) for \(resource.path)")
        }
    }
    return errors
}

func validateBundledFramework(_ bundled: URL) throws -> (FrameworkManifest, Data, String) {
    guard entryExists(bundled) else {
        throw ConverterError.framework("The converter's embedded framework resources are missing at \(bundled.path). Rebuild or re-download the converter app.")
    }
    let (manifest, data, sha) = try readFrameworkManifest(from: bundled)
    let errors = validateFrameworkDirectory(bundled, verifyHashes: true)
    if !errors.isEmpty {
        let summary = errors.prefix(6).joined(separator: "; ")
        throw ConverterError.framework("The converter's embedded framework failed validation: \(summary). Rebuild or re-download the converter app.")
    }
    return (manifest, data, sha)
}

func cleanupStaleFrameworkEntries(workRoot: URL) {
    let fm = FileManager.default
    guard let items = try? fm.contentsOfDirectory(at: workRoot, includingPropertiesForKeys: nil) else { return }
    for item in items {
        let name = item.lastPathComponent
        if name.hasPrefix(".framework-staging-") || name.hasPrefix(".framework-backup-") {
            try? fm.removeItem(at: item)
        }
    }
}

func installFrameworkAtomically(bundled: URL, frameworkDir: URL, workRoot: URL) throws -> FrameworkManifest {
    let fm = FileManager.default
    let (manifest, manifestData, _) = try validateBundledFramework(bundled)
    try fm.createDirectory(at: workRoot, withIntermediateDirectories: true)
    let token = UUID().uuidString
    let staging = workRoot.appendingPathComponent(".framework-staging-\(token)")
    let backup = workRoot.appendingPathComponent(".framework-backup-\(token)")
    defer {
        try? fm.removeItem(at: staging)
        try? fm.removeItem(at: backup)
    }
    do {
        try fm.copyItem(at: bundled, to: staging)
    } catch {
        throw ConverterError.framework("Could not stage embedded framework resources: \(error.localizedDescription)")
    }
    let stagingErrors = validateFrameworkDirectory(staging, expectedManifestData: manifestData, expectedManifest: manifest)
    if !stagingErrors.isEmpty {
        throw ConverterError.framework("Staged framework failed validation: \(stagingErrors.prefix(4).joined(separator: "; "))")
    }
    let hadOld = entryExists(frameworkDir)
    do {
        if hadOld { try fm.moveItem(at: frameworkDir, to: backup) }
        try fm.moveItem(at: staging, to: frameworkDir)
        let installedErrors = validateFrameworkDirectory(frameworkDir, expectedManifestData: manifestData, expectedManifest: manifest)
        if !installedErrors.isEmpty {
            throw ConverterError.framework("Installed framework failed validation: \(installedErrors.prefix(4).joined(separator: "; "))")
        }
        if hadOld { try? fm.removeItem(at: backup) }
        return manifest
    } catch {
        try? fm.removeItem(at: frameworkDir)
        if hadOld, entryExists(backup) { try? fm.moveItem(at: backup, to: frameworkDir) }
        throw ConverterError.framework("Could not install embedded framework atomically: \(error.localizedDescription)")
    }
}

func archiveProjectLogs(projectDir: URL, workRoot: URL, label: String) throws {
    let fm = FileManager.default
    let logs = projectDir.appendingPathComponent("build/logs")
    guard entryExists(logs) else { return }
    let archiveRoot = workRoot.appendingPathComponent("logs-archive", isDirectory: true)
    try fm.createDirectory(at: archiveRoot, withIntermediateDirectories: true)
    let safeLabel = label.replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: " ", with: "_")
    let formatter = DateFormatter()
    formatter.locale = Locale(identifier: "en_US_POSIX")
    formatter.dateFormat = "yyyyMMdd-HHmmss"
    var destination = archiveRoot.appendingPathComponent("\(safeLabel)-\(formatter.string(from: Date()))")
    var suffix = 1
    while entryExists(destination) {
        destination = archiveRoot.appendingPathComponent("\(safeLabel)-\(formatter.string(from: Date()))-\(suffix)")
        suffix += 1
    }
    try fm.copyItem(at: logs, to: destination)
}

func syncProfileDirectory(profileSource: URL, projectDir: URL) throws {
    let fm = FileManager.default
    let items = ["Makefile", "modules.mk", "recomp.json", "scripts", "src", "vendor"]
    for item in items {
        let source = profileSource.appendingPathComponent(item)
        guard entryExists(source) else {
            throw ConverterError.framework("The DOOM: The Dark Ages conversion profile item \(item) is missing from the converter resources.")
        }
        let destination = projectDir.appendingPathComponent(item)
        let staged = projectDir.appendingPathComponent(".profile-staging-\(item)-\(UUID().uuidString)")
        let backup = projectDir.appendingPathComponent(".profile-backup-\(item)-\(UUID().uuidString)")
        try fm.copyItem(at: source, to: staged)
        let hadOld = entryExists(destination)
        do {
            if hadOld { try fm.moveItem(at: destination, to: backup) }
            try fm.moveItem(at: staged, to: destination)
            if hadOld { try? fm.removeItem(at: backup) }
        } catch {
            try? fm.removeItem(at: staged)
            if hadOld, entryExists(backup), !entryExists(destination) {
                try? fm.moveItem(at: backup, to: destination)
            }
            throw ConverterError.framework("Could not update conversion profile item \(item): \(error.localizedDescription)")
        }
    }
}

// MARK: - Work directory and conversion runner

final class ConversionRunner {
    let workRoot: URL
    let bundledFrameworkOverride: URL?
    private(set) var frameworkBuildIdentifier: String?
    private(set) var lastWorkspaceInvalidated = false
    var frameworkDir: URL { workRoot.appendingPathComponent("framework") }
    var projectDir: URL { workRoot.appendingPathComponent("DoomTheDarkAges-Recomp") }
    var appURL: URL { projectDir.appendingPathComponent("build/\(appFileName)") }

    init(workRoot: URL? = nil, bundledFramework: URL? = nil) {
        if let explicit = workRoot {
            self.workRoot = explicit
        } else {
            let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            self.workRoot = base.appendingPathComponent("MacTech8/Converter")
        }
        self.bundledFrameworkOverride = bundledFramework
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

    func resolvedBundledFramework() -> URL {
        bundledFrameworkOverride ?? ConversionRunner.bundleResource("framework")
    }

    func prepareWorkDirectory(clean: Bool = false) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: workRoot, withIntermediateDirectories: true)
        let bundledFramework = resolvedBundledFramework()
        let (manifest, manifestData, manifestSHA) = try validateBundledFramework(bundledFramework)

        cleanupStaleFrameworkEntries(workRoot: workRoot)
        let installedErrors = validateFrameworkDirectory(frameworkDir, expectedManifestData: manifestData,
                                                         expectedManifest: manifest)
        var frameworkChanged = false
        if !installedErrors.isEmpty {
            _ = try installFrameworkAtomically(bundled: bundledFramework, frameworkDir: frameworkDir, workRoot: workRoot)
            frameworkChanged = true
        }
        frameworkBuildIdentifier = manifest.framework_build_identifier

        let stateURL = workRoot.appendingPathComponent(frameworkStateFilename)
        let previousState = (try? Data(contentsOf: stateURL)).flatMap {
            try? JSONDecoder().decode(WorkspaceState.self, from: $0)
        }
        let stateMatches = previousState?.schema_version == 1
            && previousState?.framework_build_identifier == manifest.framework_build_identifier
            && previousState?.framework_manifest_sha256 == manifestSHA
        let needsInvalidation = clean || frameworkChanged || !stateMatches
        lastWorkspaceInvalidated = needsInvalidation

        if needsInvalidation, entryExists(projectDir) {
            try archiveProjectLogs(projectDir: projectDir, workRoot: workRoot,
                                   label: previousState?.framework_build_identifier ?? "legacy-workspace")
            try fm.removeItem(at: projectDir)
        }
        try fm.createDirectory(at: projectDir, withIntermediateDirectories: true)

        let profileSource = frameworkDir.appendingPathComponent("profiles/doom-the-dark-ages")
        guard fm.fileExists(atPath: profileSource.path) else {
            throw ConverterError.framework("The DOOM: The Dark Ages conversion profile is missing from the converter resources.")
        }
        try syncProfileDirectory(profileSource: profileSource, projectDir: projectDir)

        let frameworkLink = projectDir.appendingPathComponent("framework")
        if entryExists(frameworkLink) { try fm.removeItem(at: frameworkLink) }
        try fm.createSymbolicLink(atPath: frameworkLink.path, withDestinationPath: frameworkDir.path)

        // Keep scripts executable after copying.
        if let enumerator = fm.enumerator(at: projectDir.appendingPathComponent("scripts"), includingPropertiesForKeys: nil) {
            for case let url as URL in enumerator {
                try? fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
            }
        }

        let state = WorkspaceState(schema_version: 1,
                                   framework_build_identifier: manifest.framework_build_identifier,
                                   framework_manifest_sha256: manifestSHA,
                                   framework_source_revision: manifest.framework_source_revision,
                                   updated_at: ISO8601DateFormatter().string(from: Date()),
                                   generated_artifacts_invalidated: needsInvalidation)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(state).write(to: stateURL, options: .atomic)
        cleanupStaleFrameworkEntries(workRoot: workRoot)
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

func collectValidationLines(gamePath: String) -> (lines: [String], ok: Bool) {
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
    let gameURL = URL(fileURLWithPath: (gamePath as NSString).expandingTildeInPath)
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
    do {
        let runner = ConversionRunner()
        let (manifest, _, _) = try validateBundledFramework(runner.resolvedBundledFramework())
        lines.append("OK  Embedded framework \(manifest.framework_build_identifier) (converter \(manifest.converter_version) build \(manifest.converter_build))")
    } catch {
        lines.append("ERR Embedded framework validation failed: \(error.localizedDescription)")
        ok = false
    }
    return (lines, ok)
}

// MARK: - Diagnostic export (sanitized; no game binaries, shaders or credentials)

func sanitizeDiagnosticText(_ input: String) -> String {
    var text = input
    let home = FileManager.default.homeDirectoryForCurrentUser.path
    if !home.isEmpty { text = text.replacingOccurrences(of: home, with: "~") }
    let patterns: [(String, String)] = [
        ("/Users/[^/\\s:\"]+", "~"),
        ("(?i)((?:token|password|passwd|secret|api[_-]?key|authorization|auth[_-]?ticket|session[_-]?(?:id|token)?|cookie)\\s*[=:]\\s*)([^\\s,;]+)", "$1<redacted>"),
        ("(?i)(bearer\\s+)[A-Za-z0-9._~+/-]+=*", "$1<redacted>"),
        ("(?i)(online as )\"[^\"]*\"", "$1\"<redacted>\""),
        ("(?i)(Steam initialized for )[^\\r\\n]+", "$1<redacted>"),
        ("(?i)(TriggerLocalUserSignInEvent - User ')[^']*(' (?:signed in|promoted) - )\\d+", "$1<redacted>$2<redacted>"),
        ("(?i)(User ')[^']*(' (?:signed in|promoted|demoted) - )\\d+", "$1<redacted>$2<steamid>"),
        ("(?i)(User ')[^']*(')", "$1<redacted>$2"),
        ("(?i)((?:Steam ID|steamid|steam3(?:id)?|account(?:[ _-]?id)?)\\s*[:=#]?\\s*)\\d{5,20}", "$1<steamid>"),
        ("(?i)((?:signed in|promoted|demoted)\\s*[-:=]\\s*)\\d{5,20}", "$1<steamid>"),
        ("7656119\\d{10}", "<steamid>"),
    ]
    for (pattern, template) in patterns {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else { continue }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        text = regex.stringByReplacingMatches(in: text, options: [], range: range, withTemplate: template)
    }
    return text
}

func sanitizedDiagnosticEnvironment() -> [String: String] {
    let allowedExact: Set<String> = [
        "LANG", "LC_ALL", "LC_CTYPE", "TERM", "SHELL", "TMPDIR", "SDKROOT", "DEVELOPER_DIR",
        "MACOSX_DEPLOYMENT_TARGET", "ARCHS", "CONDA_DEFAULT_ENV",
    ]
    let allowedPrefixes = ["MT8_", "RT_", "MAGE_", "MVK_", "XCODE_", "DEVELOPER_"]
    let sensitiveFragments = ["TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY", "APIKEY", "CREDENTIAL",
                              "AUTHORIZATION", "AUTH_TICKET", "COOKIE", "SESSION", "PRIVATE_KEY", "ACCESS_KEY"]
    var out: [String: String] = [:]
    for (key, value) in ProcessInfo.processInfo.environment {
        let upper = key.uppercased()
        if sensitiveFragments.contains(where: { upper.contains($0) }) { continue }
        if !(allowedExact.contains(key) || allowedPrefixes.contains(where: { key.hasPrefix($0) })) { continue }
        if key.hasPrefix("MT8_STEAM_API") || key == "MT8_STEAM_OFFLINE" { continue }
        out[key] = sanitizeDiagnosticText(value)
    }
    return out
}

func jsonText(_ object: Any) -> String {
    guard JSONSerialization.isValidJSONObject(object),
          let data = try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]),
          let text = String(data: data, encoding: .utf8) else { return "{}\n" }
    return text + "\n"
}

func collectDiagnosticSystemInfo() -> [String: Any] {
    var info: [String: Any] = [:]
    let swVers = runTool("/usr/bin/sw_vers", []).1
    for line in swVers.split(separator: "\n") {
        let parts = line.split(separator: ":", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
        if parts.count == 2 {
            if parts[0] == "ProductName" { info["macos_name"] = parts[1] }
            else if parts[0] == "ProductVersion" { info["macos_version"] = parts[1] }
            else if parts[0] == "BuildVersion" { info["macos_build"] = parts[1] }
        }
    }
    if info["macos_version"] == nil { info["macos_version"] = ProcessInfo.processInfo.operatingSystemVersionString }
    let sysctlKeys: [(String, String)] = [
        ("machdep.cpu.brand_string", "cpu_brand"),
        ("hw.model", "hw_model"),
        ("hw.machine", "hw_machine"),
        ("hw.ncpu", "cpu_count"),
        ("hw.memsize", "memory_bytes"),
        ("kern.osversion", "kernel_osversion"),
    ]
    for (key, name) in sysctlKeys {
        let value = runTool("/usr/sbin/sysctl", ["-n", key]).1.trimmingCharacters(in: .whitespacesAndNewlines)
        if !value.isEmpty { info[name] = value }
    }
    if let bytes = info["memory_bytes"] as? String, let memory = UInt64(bytes) {
        info["memory_gb"] = String(format: "%.1f", Double(memory) / 1_073_741_824.0)
    }
    info["architecture"] = ProcessInfo.processInfo.machineArchitecture
    info["processor_count"] = ProcessInfo.processInfo.processorCount
    info["physical_memory_bytes"] = String(ProcessInfo.processInfo.physicalMemory)
    return info
}

func readTextSanitized(_ url: URL, maxBytes: Int = 8 * 1024 * 1024) -> String? {
    guard let data = try? Data(contentsOf: url) else { return nil }
    let suffix = data.count > maxBytes ? "\n[diagnostic export truncated at \(maxBytes) bytes]\n" : ""
    let slice = data.count > maxBytes ? data.prefix(maxBytes) : data
    let text = String(data: Data(slice), encoding: .utf8) ?? String(decoding: slice, as: UTF8.self)
    return sanitizeDiagnosticText(text) + suffix
}

func writeDiagnosticsArchive(to destination: URL, runner: ConversionRunner, gamePath: String?, validation: [String]) throws {
    let fm = FileManager.default
    let isZip = destination.pathExtension.lowercased() == "zip"
    let root = isZip ? fm.temporaryDirectory.appendingPathComponent("MacTech8-Diagnostics-\(UUID().uuidString)") : destination
    if entryExists(root) { try fm.removeItem(at: root) }
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    defer {
        if isZip { try? fm.removeItem(at: root) }
    }

    let info = Bundle.main.infoDictionary
    let converterVersion = (info?["CFBundleShortVersionString"] as? String) ?? "1.4"
    let converterBuild = (info?["CFBundleVersion"] as? String) ?? "5"
    let system = collectDiagnosticSystemInfo()
    let env = sanitizedDiagnosticEnvironment()
    let validationLines = (validation.isEmpty ? collectValidationLines(gamePath: gamePath ?? "").lines : validation)
        .map { sanitizeDiagnosticText($0) }
    var frameworkInfo: [String: Any] = [:]
    do {
        let bundled = runner.resolvedBundledFramework()
        let (manifest, _, manifestSHA) = try readFrameworkManifest(from: bundled)
        frameworkInfo = [
            "embedded_build_identifier": manifest.framework_build_identifier,
            "embedded_source_revision": manifest.framework_source_revision,
            "embedded_source_describe": manifest.framework_source_describe,
            "embedded_source_dirty": manifest.framework_source_dirty,
            "embedded_resource_tree_sha256": manifest.resource_tree_sha256,
            "embedded_manifest_sha256": manifestSHA,
            "embedded_converter_version": manifest.converter_version,
            "embedded_converter_build": manifest.converter_build,
        ]
        if let manifestData = try? Data(contentsOf: bundled.appendingPathComponent(frameworkManifestFilename)) {
            try? manifestData.write(to: root.appendingPathComponent("framework-manifest.json"))
        }
        let installedErrors = validateFrameworkDirectory(runner.frameworkDir,
            expectedManifestData: try? Data(contentsOf: bundled.appendingPathComponent(frameworkManifestFilename)),
            expectedManifest: manifest)
        frameworkInfo["workspace_framework_valid"] = installedErrors.isEmpty
        if !installedErrors.isEmpty { frameworkInfo["workspace_framework_errors"] = installedErrors.map { sanitizeDiagnosticText($0) } }
    } catch {
        frameworkInfo["error"] = sanitizeDiagnosticText(error.localizedDescription)
    }

    // Capture logs and status files only (text/logs/json; never shaders/binaries).
    var captureFilesCopied: [String] = []
    let logsDir = runner.projectDir.appendingPathComponent("build/logs")
    if let enumerator = fm.enumerator(at: logsDir, includingPropertiesForKeys: [.isRegularFileKey]) {
        for case let file as URL in enumerator {
            let rel = file.path.hasPrefix(logsDir.path + "/") ? String(file.path.dropFirst(logsDir.path.count + 1)) : file.lastPathComponent
            let name = file.lastPathComponent
            let ext = file.pathExtension.lowercased()
            let allowedExt = ["log", "json", "txt"].contains(ext)
            let relevant = name.hasPrefix("capture") || rel.hasPrefix("capture-archive/") || rel.hasPrefix("capture-archive\\")
            guard allowedExt, relevant, let text = readTextSanitized(file) else { continue }
            let out = root.appendingPathComponent("capture-logs").appendingPathComponent(rel)
            try fm.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)
            try text.write(to: out, atomically: true, encoding: .utf8)
            captureFilesCopied.append(rel)
        }
    }

    // Relevant recent crash reports (never unrelated user crash data).
    var crashNames: [String] = []
    let crashDir = ProcessInfo.processInfo.environment["MT8_DIAGNOSTICS_CRASH_DIR"].map { URL(fileURLWithPath: $0) }
        ?? fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/DiagnosticReports")
    if let items = try? fm.contentsOfDirectory(at: crashDir, includingPropertiesForKeys: [.contentModificationDateKey]) {
        let keywords = ["doom", "mactech", "mac tech 8", "converter", "steam_osx"]
        let candidates = items.filter { item in
            let ext = item.pathExtension.lowercased()
            guard ext == "ips" || ext == "crash" else { return false }
            let lower = item.lastPathComponent.lowercased()
            return keywords.contains(where: { lower.contains($0) })
        }.sorted { a, b in
            let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? Date.distantPast
            let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? Date.distantPast
            return da > db
        }.prefix(10)
        for item in candidates {
            guard let text = readTextSanitized(item, maxBytes: 4 * 1024 * 1024) else { continue }
            let outDir = root.appendingPathComponent("crash-reports")
            try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
            try text.write(to: outDir.appendingPathComponent(item.lastPathComponent), atomically: true, encoding: .utf8)
            crashNames.append(item.lastPathComponent)
        }
    }

    var spvCount = 0
    let captureDir = runner.projectDir.appendingPathComponent("build/shader-capture")
    if let enumerator = fm.enumerator(at: captureDir, includingPropertiesForKeys: [.isRegularFileKey]) {
        for case let file as URL in enumerator where file.pathExtension.lowercased() == "spv" { spvCount += 1 }
    }
    var captureSummaryCounts: Any = NSNull()
    let captureSummaryURL = logsDir.appendingPathComponent("capture-summary.json")
    if let data = try? Data(contentsOf: captureSummaryURL),
       let summaryObj = try? JSONSerialization.jsonObject(with: data) {
        let obj = summaryObj as? [String: Any]
        captureSummaryCounts = [
            "outcome": obj?["outcome"] as? String ?? "",
            "attempts": (obj?["attempts"] as? [Any])?.count ?? 0,
            "final_shader_modules": obj?["final_shader_modules"] as? Int ?? 0,
            "failure_category": obj?["failure_category"] as? String ?? "",
        ]
    }

    let summary: [String: Any] = [
        "schema_version": 1,
        "exported_at": ISO8601DateFormatter().string(from: Date()),
        "system": system,
        "converter": [
            "bundle_identifier": info?["CFBundleIdentifier"] as? String ?? "org.mactech8.converter",
            "version": converterVersion,
            "build": converterBuild,
        ],
        "framework": frameworkInfo,
        "dependency_validation": validationLines,
        "validation_ok": !validationLines.contains(where: { $0.hasPrefix("ERR ") }),
        "shader_capture": [
            "captured_spirv_file_count": spvCount,
            "capture_summary": captureSummaryCounts,
        ],
        "capture_logs_copied": captureFilesCopied.filter { $0.hasPrefix("capture") || $0.contains("/") }.sorted(),
        "crash_reports": crashNames,
        "sanitized_environment_file": "environment.json",
        "exclusions": [
            "credentials and authentication tokens",
            "game binaries and installed game files",
            "captured SPIR-V shaders and guest AOT libraries",
            "unrelated personal files and unrelated crash reports",
        ],
    ]
    try jsonText(summary).write(to: root.appendingPathComponent("summary.json"), atomically: true, encoding: .utf8)
    try jsonText(env).write(to: root.appendingPathComponent("environment.json"), atomically: true, encoding: .utf8)
    try (validationLines.joined(separator: "\n") + "\n").write(to: root.appendingPathComponent("dependency-validation.txt"), atomically: true, encoding: .utf8)
    try jsonText(["captured_spirv_file_count": spvCount, "capture_summary": captureSummaryCounts])
        .write(to: root.appendingPathComponent("capture-shader-counts.json"), atomically: true, encoding: .utf8)
    let systemText = system.map { "\($0.key): \($0.value)" }.sorted().joined(separator: "\n") + "\n"
    try systemText.write(to: root.appendingPathComponent("system-info.txt"), atomically: true, encoding: .utf8)

    if isZip {
        if entryExists(destination) { try fm.removeItem(at: destination) }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        process.arguments = ["-c", "-k", "--norsrc", "--noqtn", "--keepParent", root.path, destination.path]
        try process.run()
        process.waitUntilExit()
        if process.terminationStatus != 0 {
            throw ConverterError.framework("Could not create diagnostic archive (ditto exit \(process.terminationStatus)).")
        }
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

    @Published var exportingDiagnostics = false

    func refreshValidation() {
        let result = collectValidationLines(gamePath: gamePath)
        DispatchQueue.main.async {
            self.validation = result.lines
            self.validationOK = result.ok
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

    func exportDiagnostics() {
        guard !running, !exportingDiagnostics else { return }
        let panel = NSSavePanel()
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        panel.nameFieldStringValue = "MacTech8-Diagnostics-\(stamp).zip"
        panel.allowedContentTypes = [.zip]
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        exportingDiagnostics = true
        status = "Exporting diagnostics..."
        let game = gamePath
        let validationLines = validation
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try writeDiagnosticsArchive(to: url, runner: self.runner, gamePath: game, validation: validationLines)
                DispatchQueue.main.async {
                    self.exportingDiagnostics = false
                    self.status = "Diagnostics exported to \(url.path)"
                    self.appendLog("Diagnostics archive: \(url.path)")
                }
            } catch {
                DispatchQueue.main.async {
                    self.exportingDiagnostics = false
                    self.errorMessage = "Diagnostics export failed: \(error.localizedDescription)"
                }
            }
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
                Button("Export Diagnostics...") { model.exportDiagnostics() }.disabled(model.running || model.exportingDiagnostics)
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
    var clean = false
    var prepareOnly = false
    var bundledFrameworkPath = ""
    var exportPath = ""
    var i = 0
    while i < args.count {
        switch args[i] {
        case "--game": if i + 1 < args.count { gamePath = args[i + 1]; i += 1 }
        case "--work": if i + 1 < args.count { workPath = args[i + 1]; i += 1 }
        case "--renderer": if i + 1 < args.count { renderer = args[i + 1]; i += 1 }
        case "--reuse": clean = false
        case "--clean": clean = true
        case "--prepare-only": prepareOnly = true
        case "--bundled-framework": if i + 1 < args.count { bundledFrameworkPath = args[i + 1]; i += 1 }
        case "--export-diagnostics": if i + 1 < args.count { exportPath = args[i + 1]; i += 1 }
        default: break
        }
        i += 1
    }
    let workRoot = workPath.isEmpty ? nil : URL(fileURLWithPath: workPath)
    let bundledFramework = bundledFrameworkPath.isEmpty ? nil : URL(fileURLWithPath: bundledFrameworkPath)
    let runner = ConversionRunner(workRoot: workRoot, bundledFramework: bundledFramework)
    if !exportPath.isEmpty {
        let lines = collectValidationLines(gamePath: gamePath).lines
        do {
            try writeDiagnosticsArchive(to: URL(fileURLWithPath: exportPath), runner: runner,
                                  gamePath: gamePath.isEmpty ? nil : gamePath, validation: lines)
            print("DIAGNOSTICS=\(exportPath)")
            return 0
        } catch {
            fputs("error: \(error.localizedDescription)\n", stderr)
            return 1
        }
    }
    if prepareOnly {
        do {
            try runner.prepareWorkDirectory(clean: clean)
            print("WORKSPACE_READY framework=\(runner.frameworkBuildIdentifier ?? "unknown") invalidated=\(runner.lastWorkspaceInvalidated ? 1 : 0)")
            return 0
        } catch {
            fputs("error: \(error.localizedDescription)\n", stderr)
            return 1
        }
    }
    guard !gamePath.isEmpty else {
        fputs("error: no game folder (use --game PATH)\n", stderr)
        return 2
    }
    _ = renderer   // the converted app always defaults to Native Metal 4; renderer selection is used by Launch Game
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
