# Mac Tech 8 Converter 1.4.1 (Hotfix, Prerelease)

Mac Tech 8 Converter 1.4.1 is a maintenance hotfix on top of 1.4. It focuses on **converter and shader-capture
reliability**; the Native Metal 4 renderer and game runtime are unchanged from 1.4 (renderer source files are
byte-identical to the 1.4 baseline). It remains an experimental prerelease for the beta, not a stable release.

**Important:** the original public-user macOS 27.3 failure that motivated this hardening is **not conclusively
resolved** by this release. The hardened converter was validated on the maintainer's macOS 27.3.1 host, including
the exact public v1.4 DMG and a real upgrade from a populated v1.4 workspace. If conversion still fails, use
**Export Diagnostics…** and attach the sanitized archive so the failure can be classified.

## What's new in 1.4.1

### Capture diagnostics, preflight and classified retries

- **Preflight before capture:** `capture_shaders.py` validates `build/boot` (existence, executable, arm64
  architecture, dynamic libraries, signature), bundled MoltenVK (architecture, dependencies, signature), the
  supported game executable and `bink2w64.dll` hashes, writable output/log/runtime directories, at least 1 GiB free
  space, Steam process + ownership libraries + active ownership mode, and historical capture environment
  consistency. Preflight failures exit 2 with component-specific guidance and never launch the capture binary.
- **Process diagnostics:** every capture attempt records its subprocess return code, decoded signal name/number,
  natural vs converter-requested termination, launch errno/message, exact elapsed time, time to first shader, and
  whether runtime initialization occurred (including timestamped `RT_LOGTIME=1` logs). Failures are reported with
  the classified cause instead of a generic "too few modules" message.
- **Per-attempt evidence:** each attempt writes `capture-attempt-NN-console.log`,
  `capture-attempt-NN-runtime.log`, `capture-attempt-NN-status.json` and a combined `capture-summary.json`;
  compatibility names `capture.log`, `capture-console.log` and `capture-runtime.log` are preserved. Pre-existing
  runtime logs are preserved separately, stale runtime output is never reused as a fresh attempt, and previous
  capture diagnostics are archived on a new run.
- **Classified retries:** deterministic preflight, dependency, launch-errno and natural early-exit failures are
  not retried; signal terminations, runtime-initialized early exits and converter-requested timeouts may retry up
  to `--attempts`, with every attempt preserved.
- **Why this matters:** the exact public v1.4 converter DMG's unhardened capture process segfaulted (SIGSEGV at
  ~29.85 s) after dumping 1,011 modules; the old script did not inspect the subprocess return code and still
  reported success because the module threshold was met. 1.4.1 records and classifies such events instead of
  silently accepting them.

### Embedded framework manifest and safe workspace upgrades

- `build_converter.sh` generates `framework-manifest.json` inside the embedded framework with converter
  version/build, source revision/describe/dirty state, build identifier, resource-tree SHA-256 and a per-resource
  SHA-256/size/symlink manifest.
- The converter validates both the embedded and installed frameworks. On upgrade it stages and atomically replaces
  a stale or incomplete framework (with rollback and interrupted staging/backup recovery), writes
  `.converter-workspace-state.json`, archives old workspace logs under `logs-archive/`, invalidates incompatible
  generated artifacts and shader caches while reusing valid caches, and preserves user files outside the managed
  workspace. Workspace and game paths may contain spaces.
- The v1.4.1 regression suite adds `tests/converter/test_converter_hardening.py` (30 tests) covering capture
  diagnostics, preflight failures, retry classification, framework manifest/upgrade/recovery, cache invalidation
  and reuse, fresh mock conversion paths with spaces, diagnostics sanitization and simulated failure exports.

### Sanitized diagnostics export

- GUI **Export Diagnostics…** and headless `--export-diagnostics` produce a zip containing macOS version/build,
  chip/memory info, converter/framework identity and workspace validity, dependency validation, capture
  logs/statuses/counts, filtered crash reports and an allowlisted/redacted environment.
- The archive excludes game binaries and installed game files, SPIR-V shaders, compiled guest AOT libraries,
  credentials/tokens, and unrelated personal data or crash files. Text logs and reports are sanitized for local
  user paths, SteamID64, Steam account IDs, sign-in/persona strings and token-like values.

## Validation summary (macOS 27.3.1, Apple M4 Pro 24 GB)

- **Exact public v1.4 DMG baseline** (SHA-256 `fb93df45…12c0f3`, app 1.4/build 5) run in an isolated path with
  spaces: exit 0 in 545 s, 1,011 modules; its archived capture log exposed the silent SIGSEGV described above.
- **Real upgrade** of that populated v1.4 workspace to the hardened converter: exit 0 in 591 s; embedded framework
  manifest installed/replaced, legacy logs archived (10 files), generated artifacts/caches invalidated and
  rebuilt with a fresh 1,011-module capture; user sentinel data preserved. Follow-up `--prepare-only --reuse`
  printed `invalidated=0` with unchanged cache hashes.
- **Controlled native gameplay** on the hardened upgraded app: **1,119.48 s (18.7 min) in-game**, initial load
  3.0 s, two checkpoint reloads (1.6 s and 1.7 s), 8 save events across 5 save files, clean exit via menu, zero
  runtime error/signal markers. 27,157 in-game frame samples: wall median 20.95 ms / P99 31.52 ms; GPU median
  22.4 ms / P99 35.25 ms; Metal high-water 7,560 MB; process footprint high-water 13,500 MB; wired max
  10,989.92 MB. After clean exit, a separate reload session reached INGAME, rendered non-black frames and exited
  cleanly with zero errors.
- **Baseline comparison** against the preserved P18u app (241.53 s in-game, wall median 36.3 / P99 72.32 ms,
  GPU median 25.9 / P99 39.65 ms, Metal high-water 7,658 MB, footprint high-water 13,644 MB): no
  converter-introduced renderer regression; renderer files are byte-identical to baseline.
- **Cmd+Shift+5 screen-capture shortcut, separate test:** after 90.03 s in-game, the shortcut opened the macOS
  capture UI (`screencaptureui` detected). The game survived 10 s and the full 75 s post-trigger window with zero
  monitor/log errors, no IOGPU residency overflow/SIGABRT and no new crash reports (Metal high-water 7,183 MB,
  footprint high-water 13,207 MB). This is a bounded single session (see `LIMITATIONS.txt`).
- **Diagnostics and privacy:** simulated silent-exit, signal-termination and missing-dependency preflight
  archives all passed their checks; privacy scanning across all five archives (3 failure scenarios plus the real
  clean-conversion and upgraded-workspace exports) returned `privacy_hits=[]` and no forbidden entries. Both real
  exports contain 19 entries, 1,011-shader capture summaries and 20 redaction markers.
- **Regression suite:** 30/30 tests passed.

## Assets

- `MacTech8Converter-1.4.1-arm64.dmg` — ad-hoc signed converter app bundle
- `MacTech8Converter-1.4.1-arm64.dmg.sha256` — SHA-256 checksum
- `README.txt`, `INSTALL.txt`, `REQUIREMENTS.txt`, `RELEASE_NOTES.md`, `LIMITATIONS.txt`,
  `THIRD_PARTY_NOTICES.txt`, `native-metal4.md` — documentation

No game executable, DLLs, translated game code, captured shaders, compiled guest AOT libraries, save files or
credentials are included in this release or in the repository. Conversion runs locally from the user's own copy.

## Installation

1. Verify the DMG checksum against `MacTech8Converter-1.4.1-arm64.dmg.sha256`:
   `shasum -a 256 MacTech8Converter-1.4.1-arm64.dmg`.
2. Open `MacTech8Converter-1.4.1-arm64.dmg`, drag `Mac Tech 8 Converter.app` to Applications (or run it from the
   DMG).
3. This release is **ad-hoc signed only** (no Developer ID, no notarization). Gatekeeper may block the first
   launch: right-click the app and choose **Open**, or allow it in System Settings → Privacy & Security → Open
   Anyway.
4. Start Steam for Mac and sign in to the account that owns DOOM: The Dark Ages.
5. Launch Mac Tech 8 Converter 1.4.1. It normally auto-detects the Steam installation; otherwise click
   **Choose Folder…** and select the folder containing `DOOMTheDarkAges.exe` and `bink2w64.dll`.
6. Click **Convert** (or **Clean Rebuild**). Upgrading from v1.4 is automatic: the embedded framework is replaced
   atomically, legacy workspace logs are archived and incompatible generated artifacts/caches are rebuilt.
7. If conversion fails, click **Export Diagnostics…** and attach the sanitized archive.
8. When finished, click **Launch Game**; the app is also at
   `~/Library/Application Support/MacTech8/Converter/DoomTheDarkAges-Recomp/build/DOOM The Dark Ages.app`.

CLI conversion uses the same embedded engine:
`"/Applications/Mac Tech 8 Converter.app/Contents/MacOS/MacTech8Converter" --headless --game "/path/to/DOOMTheDarkAges" --work "/path/to/work"`

## Requirements

- Apple Silicon Mac (arm64); M4 Pro / 24 GB or better recommended. Hardware ray tracing (M3/M4 family or newer)
  is required for Native Metal 4.
- macOS 26 or newer (validated on macOS 27.3.1).
- Full Xcode with the macOS SDK and Metal shader compiler/toolchain (`xcrun --sdk macosx metal --version`).
  On Xcode 26+ install the Metal Toolchain component from Xcode → Settings → Components or run
  `xcodebuild -downloadComponent MetalToolchain`.
- Python 3 with `capstone==5.0.6` and `lief==0.16.6` (the converter creates a local `.venv` and pip-installs
  them on first use; needs network access unless `MT8_PYTHON` points to an interpreter with them).
- Steam for Mac, running and signed in, with a legitimately owned DOOM: The Dark Ages installation. Supported
  Steam build `27066359`:
  - `DOOMTheDarkAges.exe` SHA-256 `80ae52b96b0060122a8b4ea402490b838e5b791c5d5d2f161d970556e3d86d6f`
  - `bink2w64.dll` SHA-256 `87ded62da5cedb9083016833dc7149af1f4c14aeebc25d91f3ea60ce7130e338`
- At least 10 GB free disk space (about 6 GB used locally for generated code, objects, payload, shaders and app).
- Steam client running for the converted app's ownership check and online sign-in services.

## Included from 1.4 (renderer unchanged)

1.4.1 ships the same Native Metal 4 renderer/runtime as 1.4: native HDR/EDR presentation, experimental MetalFX
frame interpolation, optional low-latency scheduling, expanded Sony/trackpad haptics, P18 streaming/memory
optimizations, the version-aware Steam UserStats/armory fix, and heap-aware Metal residency hardening. See the
v1.4 release notes for details on those renderer features.

## Known limitations

- Prerelease for the experimental beta, not a stable release; ad-hoc signing only.
- **Cmd+Shift+5:** the separate controlled 1.4.1 test opened the macOS capture UI and survived 10 s plus the full
  75 s post-trigger window with zero errors/crashes, but this is a bounded session, not a long-session stress
  test. The renderer is unchanged from 1.4.
- **Memory/streaming:** the 1.4.1 qualified run reached 7,560 MB Metal high-water over 18.7 minutes with two
  checkpoint reloads and zero errors; heavier hub/shrine content and multi-hour soaks remain outside this
  qualification. Treat memory results as bounded samples.
- **Original public-user failure:** not conclusively resolved until the affected user confirms success or
  supplies actionable diagnostics from the hardened converter.
- **Experimental 1.4 features:** HDR/EDR, MetalFX frame interpolation, low-latency scheduling, Sony/trackpad
  haptics and the Vulkan/KosmicKrisp fallback (driver not bundled) carry their previous validation limits.
- **Shader capture:** the bundled MoltenVK strict Metal 4 capture library can still occasionally terminate during
  startup; 1.4.1 classifies and records such failures and retries only transient categories.
- See `LIMITATIONS.txt` for the full list.

## Reproducible build

Repository: `https://github.com/Z3r0Glitch22/MacTech-8-Recomp`, branch `native-expansion`, release tag `v1.4.1`.

```
git clone --branch native-expansion https://github.com/Z3r0Glitch22/MacTech-8-Recomp.git
cd MacTech-8-Recomp
./converter/build_converter.sh      # compiles converter app 1.4.1 build 6 and embeds framework/profile sources
./converter/make_dmg.sh 1.4.1       # produces converter/dist/MacTech8Converter-1.4.1-arm64.dmg and .sha256
```

Building the converter requires macOS 26+ with Xcode/Metal toolchain; it does not need the game install. Converting
a game requires a local legally owned DOOM: The Dark Ages Steam installation. Because ad-hoc signatures include
host-specific code-signature hashes, a rebuilt DMG will not be byte-identical; verify behavior and checksum of this
uploaded artifact against its `.sha256` file.
