# Mac Tech 8 Converter 1.0.1 (Beta 1 / Prerelease)

Beta 1 of the Mac Tech 8 Converter, building on the 1.0.0 release candidate. This is a prerelease beta,
not a stable release.

## Fixes in this beta

### GPU timeout / freeze fix (native Metal 4 renderer)

- Fixes the in-game freeze reproduced in the area after `m1_intro` when opening the pause/bindings menu.
  Round-7 logs showed `MTL4CommandQueueErrorDomain` code 1 (`MTL4CommandQueueErrorTimeout`) while Metal
  allocation was 18.55 GB against the 19.07 GB recommended working set; the renderer then latched `GPUFAULT`
  and stopped all later submissions, freezing the last frame.
- Queue timeout/out-of-memory feedback is now handled as a recoverable pressure event: the renderer records
  the event, immediately forces cache reclaim and resumes submissions instead of permanently latching
  `GPUFAULT` on the first timeout. `GPUFAULT` is latched only after 8 consecutive feedback failures with no
  successful commit in between.
- The memory governor now acts earlier on working-set and available-memory pressure with hysteresis and
  ignores the machine's pre-existing swap baseline. Under critical pressure it trims RT caches, releases
  older idle MTL4 command-buffer pools (allocator, command buffer and argument-table backing stores) down
  to 16, and re-packs cached ICB/arena/temp chunks once per pressure epoch.
- Added Metal allocation before/after logging to `MEMGOV command caches ... mtl_before_mb=... mtl_after_mb=...`
  and periodic `MEMSNAP MEMGOV-CRIT` snapshots while under pressure. `DIAGALLOC`/`MEMSNAP` now report live
  ICB MB (`icb_live_mb`) and the heavy command count.
- Indirect command buffer chunks now round to 1024-command steps (minimum 1024) instead of powers of two
  starting at 4096, reducing wasted ICB capacity.
- Fixed an `NSValue` cast in the command-cache trimming path that would have crashed when trimming idle
  caches under pressure.
- Round-7 frozen-state evidence was preserved before rebuilding. The round-8 replay of the same
  area/pause-menu scenario is pending user confirmation in this beta.

### Controller haptics and diagnostics (included in this beta; validation ongoing)

- Off-thread native controller haptics (`win64/runtime/controller_haptics.m`) replaces the in-line
  CoreHaptics rumble path. The game's original left/right 16-bit values and timestamps are preserved and the
  two motor channels remain independent.
- 8BitDo Ultimate 2 Wireless raw HID output report 5: physically validated on the connected controller.
  Every nonzero game request drives the active motor channel at 100% (`255/255`); hold duration scales with
  the channel's game-requested intensity from 35 ms to 600 ms (defaults
  `RT_HAPTICS_8BITDO_HOLD_MIN_MS=35`, `RT_HAPTICS_8BITDO_HOLD_MAX_MS=600`; fixed override
  `RT_HAPTICS_8BITDO_HOLD_MS`; `0` disables hold).
- Xbox raw HID backends are implemented (Bluetooth PID report 3, USB GIP report 1, Xbox 360 wired packet)
  but have not yet been physically validated.
- Other GameController pads use a guarded finite-pulse CoreHaptics fallback with a `gamecontrollerd` CPU
  watchdog (default >30% for two 500 ms samples). `RT_HAPTICS=off` remains an explicit kill switch and
  unsupported controllers keep working for normal input.
- Bundled `Mac Tech 8 Controller Diagnostics.app` under `Contents/Helpers/` in generated apps: GUI capability
  viewer with live input, counters, `gamecontrollerd` CPU and independent Left/Right/Both/Stop motor controls,
  plus CLI `--list [--json] [--wait SECONDS]`, `--pulse [--slot N] [--left PCT] [--right PCT] [--ms MS]` and
  `--selftest`. Raw HID packet selftest passes (8BitDo, Xbox Bluetooth, Xbox USB GIP, Xbox 360, non-HID
  backends decline raw encoding).

## Assets

- `MacTech8Converter-1.0.1-arm64.dmg` — ad-hoc signed converter app bundle
- `MacTech8Converter-1.0.1-arm64.dmg.sha256` — SHA-256 checksum
- `README.txt`, `INSTALL.txt`, `REQUIREMENTS.txt`, `RELEASE_NOTES.md`, `LIMITATIONS.txt`,
  `THIRD_PARTY_NOTICES.txt`, `native-metal4.md` — documentation included in the DMG and branch

No game executable, DLLs, translated game code, captured shaders, compiled guest AOT libraries, save files or
credentials are included in this release or in the repository. Conversion runs locally from the user's own copy.

## Installation

1. Verify the DMG checksum against `MacTech8Converter-1.0.1-arm64.dmg.sha256`:
   `shasum -a 256 MacTech8Converter-1.0.1-arm64.dmg`.
2. Open `MacTech8Converter-1.0.1-arm64.dmg`, drag `Mac Tech 8 Converter.app` to Applications (or run it from
   the DMG).
3. This release is **ad-hoc signed only** (no Developer ID, no notarization). Gatekeeper may block the first
   launch: right-click the app and choose **Open**, or allow it in System Settings → Privacy & Security →
   Open Anyway.
4. Start Steam for Mac and sign in to the account that owns DOOM: The Dark Ages.
5. Launch Mac Tech 8 Converter. It normally auto-detects the Steam installation; otherwise click **Choose
   Folder…** and select the folder containing `DOOMTheDarkAges.exe` and `bink2w64.dll`.
6. Click **Convert** (or **Clean Rebuild**). Conversion translates the game, extracts/translates the Steam
   DRM payload locally, compiles the native app, captures and converts the game shaders into the Metal 4 guest
   AOT library, and packages `DOOM The Dark Ages.app`.
7. When finished, click **Launch Game**; the app is also at
   `~/Library/Application Support/MacTech8/Converter/DoomTheDarkAges-Recomp/build/DOOM The Dark Ages.app`.
   The controller diagnostics helper is inside the generated app at
   `Contents/Helpers/Mac Tech 8 Controller Diagnostics.app` and can be opened directly, including from
   Finder.

CLI conversion uses the same embedded engine:
`"/Applications/Mac Tech 8 Converter.app/Contents/MacOS/MacTech8Converter" --headless --game "/path/to/DOOMTheDarkAges" --work "/path/to/work"`

## Requirements

- Apple Silicon Mac (arm64) with hardware ray-tracing GPU support for Native Metal 4 (M3/M4 family or newer
  recommended; tested on Apple M4 Pro, 24 GB).
- macOS 26 or newer (validated on macOS 27.2).
- Full Xcode with macOS SDK and the Metal shader compiler/Toolchain: verify `xcrun --sdk macosx metal --version`.
  On Xcode 26+ install the Metal Toolchain component from Xcode → Settings → Components or run
  `xcodebuild -downloadComponent MetalToolchain`.
- Python 3 with `capstone==5.0.6` and `lief==0.16.6` (the converter creates a local `.venv` and pip-installs them
  on first use if missing; that step needs network access unless `MT8_PYTHON` points to a Python with them).
- Steam for Mac, running and signed in, with a legitimately owned DOOM: The Dark Ages installation. Supported
  Steam build `27066359`:
  - `DOOMTheDarkAges.exe` SHA-256 `80ae52b96b0060122a8b4ea402490b838e5b791c5d5d2f161d970556e3d86d6f`
  - `bink2w64.dll` SHA-256 `87ded62da5cedb9083016833dc7149af1f4c14aeebc25d91f3ea60ce7130e338`
- At least 10 GB free disk space (about 6 GB used locally for generated code, objects, payload, shaders and app).
- Steam client running for the converted app's ownership check and online sign-in services.

## Validation performed

- **Base release candidate (unchanged modules):** GPU selftests passed all 277 checks (Metal 4 foundation 8;
  renderer/engine bridge/AOT-negative/MetalFX spatial 30; native RT core 86; native platform/WSI/swapchain/
  temporal MetalFX 62; native RT engine bridge 91; embedded compute-buffer-binding 64, texture-argument-binding
  256, heap-buffer-lifecycle 64). Framework host regression tests passed (`make -C tests/host macos`).
- **Beta 1 build verification:** the updated native runtime and profile were compiled and packaged into a
  fresh ARM64 `DOOM The Dark Ages.app`; the bundle passed `codesign --verify --deep --strict`. The bundled
  `MacTech 8 Controller Diagnostics.app` passed `--selftest` with all raw HID packet encoding checks passing.
- **Controller haptics instrumentation (physically tested on 8BitDo Ultimate 2 Wireless):** prior playtest
  rounds captured 8BitDo raw output report 5 traffic with 0 haptic errors and `gamecontrollerd` mean CPU near
  0.0% (round 5: 18,648 post-INGAME samples, median 48.31 rendered FPS, 691 haptic events, 0 errors; round 6:
  10,129 post-INGAME samples, median 46.19 rendered FPS, 939 events, 0 errors). Event logging preserves the
  original 16-bit left/right values and timestamps.
- **GPU freeze reproduction (round 7):** the new beta includes the first fix for the round-7
  `MTL4CommandQueueErrorDomain` code 1 timeout at 18.55 GB / 19.07 GB working set. The failing area and
  pause/bindings menu replay has not yet been re-run by the user on this beta and remains the next validation
  step.
- **Not yet validated in this beta:** physical Xbox vibration, other controller families, and final user
  confirmation of the 8BitDo intensity-scaled hold feel. Xbox raw HID backends are implemented but should be
  treated as experimental until physically verified.

## Known limitations

- Prerelease beta, not a stable release.
- Xbox raw HID haptics backends (Bluetooth/USB/360) are implemented but not physically validated; controller
  compatibility beyond 8BitDo is still being extended. Unsupported controllers remain functional for input.
- The GPU timeout/freeze fix is new in Beta 1 and awaits user replay of the previously failing area and
  pause-menu scenario. If a queue timeout recurs, logs will contain `GPUTIMEOUT`, `MEMGOV-CRIT` and (only after
  8 consecutive failed commits) `GPUFAULT`.
- No Developer ID signing or notarization; the converter app and generated game app are ad-hoc signed.
  Gatekeeper may require right-click > Open or System Settings → Privacy & Security → Open Anyway.
- Native HDR output, variable-rate shading (VRS), settings-menu MetalFX provider controls and MetalFX frame
  generation are not part of this release and are not claimed. Rendered FPS is distinct from display refresh
  rate; no generated frames are produced.
- Static BLAS cache hits remain conservative because animated geometry is written by a guest compute shader
  (`04b909310aa051c0` set 1 binding 3); refined map generation is a safe SPIR-V superset of the preserved refined
  map (895 vs 585 entries).
- Memory/performance results remain bounded samples, not exhaustive full-game soak; longer streaming can raise
  tracked Metal allocation and live acceleration-structure counts.
- Shader capture uses the bundled MoltenVK strict Metal 4 capture library and Apple's Metal Toolchain. The capture
  library is a preserved development library and can occasionally crash during startup; the converter
  automatically retries once with a clean capture directory.
- The Vulkan/KosmicKrisp fallback requires a separately installed compatible KosmicKrisp driver (not bundled).
- Steam for Mac must be running and signed in during conversion (payload extraction/ownership check) and gameplay.
- The preserved 50 FPS checkpoint binary remains untouched (SHA-256
  `8f2e1ece265ad949e1612757f5bbc9284bd12159fcf18e3e962ad86ff0654347`); `main` is unchanged.
