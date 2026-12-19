# Mac Tech 8 Converter 1.0.2 (Hotfix / Prerelease)

Hotfix release for the 1.0.1 beta, superseding it as the newest converter build. This remains a prerelease
hotfix for the experimental beta — it is not a stable release. Build 4 also fixes conversion when the converter
workspace, framework or game folder path contains spaces.

## Hotfix fixes (native Metal 4 renderer)

### Root cause fixed

Round 8 (on 1.0.1 Beta 1) reached the heavier area and loaded `m2_hebeth` without the first-time fault, and the
Beta 1 timeout recovery survived four isolated `MTL4CommandQueueErrorDomain` code 1 timeouts. However memory kept
growing:

- Live acceleration structures reached **~9.5 GB** (including 66 large cold BLAS built around the end of
  `m1_intro`, which the engine never destroyed).
- ICB storage grew from **91 MB to ~1.53 GB** (295 chunks, ~2.2M slots) as `m2_hebeth` increased indirect
  draw reservations.
- Total Metal allocation reached **19.36 GB against the 19.07 GB recommended working set** with only ~155 MB
  free / ~706 MB available. Every consecutive commit then timed out; after 9 consecutive failures the recovery
  cap latched `GPUFAULT` and froze the frame.

### What 1.0.2 changes

- **Automatic cold-BLAS compaction:** every newly created BLAS gets one GPU compacted-size query; once that
  frame completes, the renderer allocates a smaller destination and encodes `copyAndCompactAccelerationStructure`
  in a later command buffer, then swaps the native acceleration structure behind the engine's stable token and
  resource-ID mapping. Cold/static BLAS shrink without touching engine state or rendering quality; rapidly
  rebuilt dynamic BLAS are skipped. Temporary destinations are capped to **128 MB** (`MT8_AS_COMPACT_MB`,
  16–512 MB) so compaction itself cannot spike memory. `MT8_AS_COMPACT=0` disables compaction for diagnostics.
  `ASCOMPACT` logs and `ascomp_swaps` / `ascomp_saved_mb` / `ascomp_inflight_mb` in `DIAGMEM`/`MEMSNAP` report
  progress.
- **Pressure governor emergency tier:** at >=85% of the recommended working set, available memory <768 MB, or
  swap >2560 MB, the governor enters an emergency tier with a tighter idle command-cache limit (`keep=8`) and
  forces an ICB epoch re-pack on entry. Critical-level working-set/available-memory/swap thresholds with
  hysteresis remain.
- **Timeout recovery + epoch re-pack:** every recoverable queue timeout now also advances the ICB epoch so idle
  cached chunks are dropped while submissions resume; `GPUFAULT` still latches only after 8 consecutive failures
  with no successful commit.
- **Logging cleanup:** pressure trims only log under pressure events (fixes the startup/repeated
  `MEMGOV command caches` log spam introduced in Beta 1); compaction and governor counters are included in snapshots.
- **Compaction pipeline fixes caught during verification:** the first round-9 build exposed a job-kind bookkeeping
  bug that left copy/compact jobs waiting for query completion instead of copy completion, so `ascomp_swaps` stayed
  0 and the working set still climbed. Fixes: switch the job kind when the copy/compact command is encoded; add a
  cold-sweep query pass so BLAS that were rebuilt during loading and later settle are still compacted (enumerating
  `g_ngAccelByToken.allValues` with a 64 KB minimum and a 32-query cap per submit). Post-fix validation shows live
  `ASCOMPACT swapped` progress and cold-sweep batches active (for example 43 swaps / 1,241 copy encodes / cold
  sweep active in the live startup/menu validation sample).
- **Documentation:** `docs/native-metal4.md` and `docs/diagnostics.md` document the compaction pipeline, governor
  tiers, `MT8_AS_COMPACT` controls and new log fields.
- **Conversion from paths containing spaces:** the profile makefiles, conversion script, packaging flags and
  translator invocation now quote the workspace, framework, Python/translator, include and resource paths. The
  converter can convert from its default `~/Library/Application Support/MacTech8/Converter` workspace (or a custom
  `--work` directory) and from a Steam game folder containing spaces without translation, compilation, linking or
  packaging failures.
- **Inherited from 1.0.1 Beta 1:** first timeout/OOM recovery (recoverable code 1 with 8-failure cap), earlier
  memory governor, 1024-command ICB chunk rounding, `NSValue` cast fix, controller haptics/diagnostics helper.

## Controller haptics and diagnostics (included; validation ongoing)

- Off-thread native controller haptics (`win64/runtime/controller_haptics.m`): original left/right 16-bit values
  and timestamps preserved; independent motor channels.
- 8BitDo Ultimate 2 Wireless raw HID output report 5: physically validated. Every nonzero request drives the
  active motor channel at 100% (`255/255`); hold duration scales with requested intensity from 35 ms to 600 ms
  (defaults `RT_HAPTICS_8BITDO_HOLD_MIN_MS=35`, `RT_HAPTICS_8BITDO_HOLD_MAX_MS=600`; fixed override
  `RT_HAPTICS_8BITDO_HOLD_MS`; `0` disables hold).
- Xbox raw HID backends implemented (Bluetooth PID report 3, USB GIP report 1, Xbox 360 wired packet) but not yet
  physically validated.
- Other GameController pads use a guarded finite-pulse CoreHaptics fallback with a `gamecontrollerd` CPU
  watchdog (default >30% for two 500 ms samples). `RT_HAPTICS=off` is an explicit kill switch; unsupported
  controllers keep working for normal input.
- Bundled `Mac Tech 8 Controller Diagnostics.app` under `Contents/Helpers/` with GUI capability/input/motor test
  and CLI `--list [--json] [--wait SECONDS]`, `--pulse [--slot N] [--left PCT] [--right PCT] [--ms MS]`,
  `--selftest`. Raw HID packet selftest passes.

## Assets

- `MacTech8Converter-1.0.2-arm64.dmg` — ad-hoc signed converter app bundle
- `MacTech8Converter-1.0.2-arm64.dmg.sha256` — SHA-256 checksum
- `README.txt`, `INSTALL.txt`, `REQUIREMENTS.txt`, `RELEASE_NOTES.md`, `LIMITATIONS.txt`,
  `THIRD_PARTY_NOTICES.txt`, `native-metal4.md` — documentation included in the DMG and branch

No game executable, DLLs, translated game code, captured shaders, compiled guest AOT libraries, save files or
credentials are included in this release or in the repository. Conversion runs locally from the user's own copy.

## Installation

1. Verify the DMG checksum against `MacTech8Converter-1.0.2-arm64.dmg.sha256`:
   `shasum -a 256 MacTech8Converter-1.0.2-arm64.dmg`.
2. Open `MacTech8Converter-1.0.2-arm64.dmg`, drag `Mac Tech 8 Converter.app` to Applications (or run it from the
   DMG).
3. This hotfix is **ad-hoc signed only** (no Developer ID, no notarization). Gatekeeper may block the first
   launch: right-click the app and choose **Open**, or allow it in System Settings → Privacy & Security → Open
   Anyway.
4. Start Steam for Mac and sign in to the account that owns DOOM: The Dark Ages.
5. Launch Mac Tech 8 Converter. It normally auto-detects the Steam installation; otherwise click **Choose
   Folder…** and select the folder containing `DOOMTheDarkAges.exe` and `bink2w64.dll`.
6. Click **Convert** (or **Clean Rebuild**). Conversion translates the game, extracts/translates the Steam DRM
   payload locally, compiles the native app, captures and converts the game shaders into the Metal 4 guest AOT
   library, and packages `DOOM The Dark Ages.app`.
7. When finished, click **Launch Game**; the app is also at
   `~/Library/Application Support/MacTech8/Converter/DoomTheDarkAges-Recomp/build/DOOM The Dark Ages.app`.
   The controller diagnostics helper is inside the generated app at
   `Contents/Helpers/Mac Tech 8 Controller Diagnostics.app`.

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

- **GPU selftests (native RT core, unchanged modules + raw compact helpers):** `native_rt_selftest.m` passed all
  86 checks, including compacted-size query, copy-and-compact destination allocation, copy/copy-compact encoding
  and tracing against compacted acceleration structures.
- **Framework host regression (base):** `make -C tests/host macos` passed (`all passed`); the full 277-check GPU
  suite passed for the 1.0.0 rc1 base modules.
- **Hotfix build verification:** updated converter app embeds the updated framework/profile sources and reports
  version `1.0.2` (build 4). The release converter app was run headless from a clean workspace whose path contains
  spaces against the installed game path under `Application Support`; it completed with exit 0 (translated 218,597
  game functions and 670 Bink functions, built the ARM64 app, captured/converted the 1,011 shader modules, packaged
  the app bundle and passed `codesign --verify --deep --strict`). The test game app built from the same sources
  passed `codesign --verify --deep --strict`; bundled controller diagnostics `--selftest` passes all raw HID packet
  encoding checks; DMG contents passed signing/checksum checks and contain no game binaries, translated code,
  captured shaders/metallibs, saves, logs or credentials.
- **Round 8 reproduction (Beta 1):** 8,821 post-INGAME samples at median 50.76 rendered FPS, 8BitDo raw HID
  events 0 errors, `gamecontrollerd` mean CPU 0.0%. Four isolated queue timeouts were recovered; a later
  memory spike to 19.36 GB / 19.07 GB working set caused nine consecutive timeouts and the `GPUFAULT` latch.
  Root-cause logs preserved; fix in this hotfix targets cold-BLAS + ICB growth.
- **Round 9-15 validation (this hotfix):** round 9 initially exposed a compaction job-kind bug (`ascomp_swaps=0`,
  `ascomp_inflight_mb` stuck) and reproduced working-set pressure (evidence preserved). Fixes added a cold-sweep
  query pass (`g_ngAccelByToken.allValues`, 64 KB minimum), job-kind switching at copy encode and state
  bookkeeping. Post-fix validation shows `ASCOMPACT swapped` progress and active cold-sweep batches (60 swaps,
  24 MB saved in the latest heavy-area sample) with 0 haptic errors, but live heavy-scene testing still reaches
  ~18-19 GB Metal allocation with live acceleration structures, and recoverable queue timeouts can still occur.
  Compaction is active but does not yet eliminate all working-set pressure; the cold-BLAS savings are smaller than
  expected because most large BLAS are rebuilt or not yet settled long enough before the pressure window. Full
  heavy-transition replay and any further memory-budget tuning remain pending. Logs report `ASCOMPACT` swaps and
  sweep activity, `ascomp_swaps`/`ascomp_saved_mb`/`ascomp_q`/`ascomp_alloc`/`ascomp_copy`/`ascomp_cancel`,
  `GPUTIMEOUT`, `MEMGOV-CRIT`/`MEMGOV-EMERG` and (only after 8 consecutive failed commits) `GPUFAULT`.
- **Controller haptics physical validation:** 8BitDo Ultimate 2 Wireless raw HID report 5 physically validated
  in prior rounds (round 5: 18,648 post-INGAME samples, median 48.31 rendered FPS, 691 events, 0 errors;
  round 6: 10,129 samples, median 46.19 rendered FPS, 939 events, 0 errors; event logging preserves original
  16-bit values/timestamps). Xbox raw HID backends are implemented but not yet physically validated; final
  user confirmation of the 8BitDo intensity-scaled hold feel is still pending.

## Known limitations

- Prerelease hotfix for the experimental beta, not a stable release.
- The cold-BLAS compaction/governor changes are new in 1.0.2 and are being validated in the live round-9 test;
  if a queue timeout recurs, logs will contain `ASCOMPACT`, `GPUTIMEOUT`, `MEMGOV-CRIT`/`MEMGOV-EMERG` and (only
  after 8 consecutive failed commits) `GPUFAULT`. `MT8_AS_COMPACT=0` disables compaction for diagnostics.
- Xbox raw HID haptics backends (Bluetooth/USB/360) are implemented but not physically validated; controller
  compatibility beyond 8BitDo is still being extended. Unsupported controllers remain functional for input.
- The 8BitDo intensity-scaled hold profile has not yet received final user feel confirmation.
- No Developer ID signing or notarization; the converter app and generated game app are ad-hoc signed.
  Gatekeeper may require right-click > Open or System Settings → Privacy & Security → Open Anyway.
- Native HDR output, variable-rate shading (VRS), settings-menu MetalFX provider controls and MetalFX frame
  generation are not part of this release and are not claimed. Rendered FPS is distinct from display refresh
  rate; no generated frames are produced.
- Static BLAS cache hits remain conservative because animated geometry is written by a guest compute shader
  (`04b909310aa051c0` set 1 binding 3); refined map generation is a safe SPIR-V superset of the preserved refined
  map (895 vs 585 entries).
- Memory/performance results remain bounded samples, not exhaustive full-game soak; longer streaming can raise
  tracked Metal allocation and live acceleration-structure counts. The round-8 area crossed the 19.07 GB working
  set before this hotfix; 1.0.2 adds automatic compaction and emergency pressure handling specifically for that.
- Shader capture uses the bundled MoltenVK strict Metal 4 capture library and Apple's Metal Toolchain. The capture
  library is a preserved development library and can occasionally crash during startup; the converter
  automatically retries once with a clean capture directory.
- The Vulkan/KosmicKrisp fallback requires a separately installed compatible KosmicKrisp driver (not bundled).
- Steam for Mac must be running and signed in during conversion (payload extraction/ownership check) and gameplay.
- The preserved 50 FPS checkpoint binary remains untouched (SHA-256
  `8f2e1ece265ad949e1612757f5bbc9284bd12159fcf18e3e962ad86ff0654347`); `main` is unchanged.
