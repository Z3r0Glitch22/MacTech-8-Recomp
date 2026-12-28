# Native Metal 4 renderer integration (`mactech8-native-50fps`)

This branch integrates the preserved Mac Tech 8 native ARM64 Metal 4 renderer work into
Recomp-Framework. `main` is untouched; the branch is based on `main` at `71aa9fa`.

## What was integrated

Runtime modules (all new files under `win64/runtime/native/`):

- `renderer/MT8NativeRenderer.h/.m`
- `renderer/MT8NativeEngineBridge.h/.m`
- `renderer/MT8NativeRT.h/.m`
- `renderer/MT8NativeRTEngine.h/.m`
- `renderer/MT8NativePlatform.h/.m`
- `renderer/MT8NativeGuest.h/.m`, `MT8NativeGuestOps.inc`, `MT8NativeGuestFFX.h`
- `MT8NativeMetal4.h/.m`, `MT8NativeHubBatch.h`, `MT8NativeQueries.c`
- `FidelityFX21.c` (C port of the preserved Objective-C++ host shim), `FidelityFXGuest21.c`

`MT8NativeGuest.h`, `MT8NativeGuest.m`, `MT8NativeRT.h` and `MT8NativeRT.m` are copied from
the preserved 50 FPS snapshot (candidate binary SHA-256
`8f2e1ece265ad949e1612757f5bbc9284bd12159fcf18e3e962ad86ff0654347`), not from the later
uncommitted working-tree experiments.

Framework hooks:

- `win64/runtime/vulkan.c`: every manual `I_vulkan_1_dll_vk*` entry point checks
  `mt8_native_guest_mode()` and forwards to `mt8_native_guest_invoke`; screenshot, snapshot
  and skip hooks route to the native presentation path when native mode is active.
- `win64/tools/gen_vk.py` and regenerated `win64/runtime/vk_thunks.h`: all 728 generated
  thunks carry the same native dispatch (Metal 4 by default; explicit Vulkan fallback).
- `win64/win64.mk`: compiles the native modules on macOS, adds the native headers to
  `FW_HDR`, links `-framework MetalFX`, and suppresses the macOS 27 availability warning for
  the preserved platform module. iOS builds are unchanged.
- `win64/tests/native/`: the preserved GPU selftests adapted to the framework paths, plus
  `run_native_selftests.sh`.

## Memory stabilization fixes (preserved checkpoint)

The checkpoint's memory fixes are part of the framework's native Metal 4 renderer (copied from the preserved
snapshot; `MT8NativeRT.m`/`MT8NativeRT.h` byte-identical, `MT8NativeGuest.m` identical except for the added
missing-SSBO-map hard failure):

- Placement-heap image aliasing (`MTLHeapTypePlacement`) instead of one MTLTexture per aliased VkImage, with lazy
  image/heap backing and retirement.
- Lazy buffer, command and descriptor allocation with bounded pools.
- Bounded TLAS auxiliary buffers with completion-driven retirement.
- Completion-safe acceleration-structure retirement through a shared event, bounded acceleration-structure recycle
  pool, real GPU compacted-size query buffers and `copyAndCompactAccelerationStructure`.
- Retire/recycle bookkeeping in `MT8NativeRTEngine.m` and native FidelityFX/MetalFX host bridge memory handling.

The 277 GPU selftests exercise these paths (heap buffer lifecycle, compute/texture bindings, acceleration-structure
build/refit/copy/compact, retirement/recycle/residency teardown).

## Beta 1 updates: GPU timeout recovery, memory pressure and controller haptics

The Beta 1 converter (`v1.0.1-beta1`) adds the first fix for the round-7 in-game freeze: an
`MTL4CommandQueueErrorDomain` code 1 (`MTL4CommandQueueErrorTimeout`) feedback error at 18.55 GB against the
19.07 GB recommended working set permanently latched `GPUFAULT` and stopped submissions. The renderer now treats
qualifying queue timeout/OOM feedback as a recoverable pressure event, forces cache reclaim and resumes
submissions; `GPUFAULT` is latched only after 8 consecutive feedback failures with no successful commit between
them. The memory governor acts earlier on working-set and available-memory pressure with hysteresis (ignoring a
pre-existing system swap baseline), trims RT caches, releases older idle MTL4 command-buffer pools down to 16,
and re-packs cached ICB/arena/temp chunks once per pressure epoch. It logs before/after Metal allocation and
periodic `MEMGOV-CRIT` snapshots; ICB chunks round to 1024-command steps (minimum 1024) with live ICB MB
reporting. The round-8 user replay of the failing area and pause/bindings menu is pending confirmation.

Controller haptics moved off the game thread into `win64/runtime/controller_haptics.m`: raw HID output reports for
8BitDo Ultimate 2 Wireless (physically validated; active channel 100%, independent channels, hold duration
35-600 ms scaled by requested intensity) and Xbox controllers (Bluetooth PID report 3, USB GIP report 1, Xbox 360
wired packet; implemented, physical validation pending), plus a guarded finite-pulse CoreHaptics fallback with a
`gamecontrollerd` CPU watchdog for other GameController pads. `RT_HAPTICS=off` remains an explicit kill switch;
original 16-bit left/right requests and timestamps are preserved and logged with `RT_HAPTICS_TRACE=1`. A
`Mac Tech 8 Controller Diagnostics.app` capability viewer and independent motor test utility is built by
`win64/tools/controller_diagnostics/build.sh` and packaged under `Contents/Helpers/` in generated apps; its CLI
supports `--list [--json]`, `--pulse` and `--selftest`.

## Automatic acceleration-structure compaction and pressure governor (1.0.2 Hotfix)

The 1.0.2 Hotfix addresses the remaining failure mode seen in the round-8 replay: live acceleration structures grew to ~9.5 GB and ICB storage
to ~1.75 GB as the game streamed into heavier scenes, pushing total Metal allocation past the 19.07 GB working set;
the command queue then timed out on every consecutive commit and the 8-failure recovery cap latched `GPUFAULT`.
The renderer now prevents that overcommit without lowering rendering quality:

- **Cold-BLAS compaction:** every newly built BLAS receives one GPU compacted-size query. When that frame's feedback
  completes, the renderer allocates a smaller destination and encodes `copyAndCompactAccelerationStructure` in a
  later command buffer, then swaps the native acceleration structure behind the engine's stable token/resource-ID
  mapping once the copy completes. One/two-time static BLAS are shrunk by roughly their hardware compaction ratio
  (~GBs of headroom in heavy scenes); rapidly rebuilt dynamic BLAS are skipped. In-flight compaction destinations are
  bounded by `MT8_AS_COMPACT_MB` (default 128 MB) so peak memory never spikes. `MT8_AS_COMPACT=0` disables compaction
  for diagnostics; `ASCOMPACT` logs and `ascomp_swaps`/`ascomp_saved_mb` in `DIAGMEM`/`MEMSNAP` report progress.
- **Pressure governor:** in addition to the critical level (working-set/available-memory/swap thresholds with
  hysteresis), an emergency level at >=85% of the recommended working set (or low available memory/heavy swap)
  enforces a tighter idle command-cache limit (8) and forces an ICB epoch re-pack on entry. Every recoverable queue
  timeout also advances the ICB epoch so idle caches are dropped while submissions resume.
- **ICB storage:** chunks still round to 1024-command steps with live MB reporting; pressure trims no longer spam
  logs outside pressure events.

## 1.4 update: native expansion, memory/streaming and Steam/armory fixes

Mac Tech 8 Converter 1.4 publishes the unpushed `native-expansion` work together with the P18 streaming/memory
work, the version-aware Steam shim fix and the heap-aware residency fix.

- **Native HDR / EDR presentation:** HDR10 ST2084/HLG swapchain color spaces are exposed when the display reports
  EDR capability, with `CAMetalLayer.wantsExtendedDynamicRangeContent` and `CAEDRMetadata` set for the engine's
  existing HDR output. `MT8_HDR=0` disables HDR and `MT8_HDR=1` forces the HDR format list on capable hardware.
- **MetalFX frame interpolation (frame generation):** a native `MTL4FXFrameInterpolator` path feeds depth,
  motion vectors, jitter and camera data from the FFX temporal upscaler and presents generated mid-frames between
  rendered frames. It is requested by the settings hub or `MT8_FRAME_GEN`/`MT8_FG` (off by default) and logs
  rendered vs generated frame rates through `[MT8-FG]`. Treat frame generation as experimental: it is only
  supported while Apple MetalFX is the active upscaler.
- **Low-latency scheduling:** `MT8_LOW_LATENCY`/`MT8_REFLEX` (1 = native scheduling, 2/`boost` = boost) bounds
  in-flight commit batches, swapchain image count and display sync for lower input-to-present latency, with
  `MT8_LATENCY_STATS` / `[MT8-LL]` telemetry. Off by default.
- **Expanded controller haptics:** Sony DualSense/DualSense Edge and DualShock 4 raw HID effects-report backends
  alongside the existing 8BitDo/Xbox/GameController paths, plus opt-in Force Touch trackpad cues driven by the
  game's vibration stream (`RT_TRACKPAD_HAPTICS=1`, default off; `RT_TRACKPAD_INTENSITY`, `RT_TRACKPAD_TRACE`,
  `RT_TRACKPAD_STATS_SECONDS`, `RT_TRACKPAD_MIN_INTERVAL_MS`).
- **P18 streaming and memory work:** default engine sampled-image pooling is capped at 2048 MiB
  (`+is_poolSizeMin 1024 +is_poolSize 2048`, user `+is_poolSize` overrides take precedence in `boot.c`). The
  native renderer adds placement-sparse buffers, AS-storage skip, first-fit ICB chunk reuse with an 800 MiB cache
  budget, immediate idle-chunk release, completion-path residency reaping, proactive budget trimming and one
  bounded prior-frame drain per frame when crossing budget, a dynamic MetalFX scaler, bounded AS recycle caches
  (96 MiB / 64 entries) and TLAS aux ring 8. On the accepted P18u configuration matched runs peaked at
  7,766-7,779 MB, transition reloads at 7,736 MB and a 30-minute soak at 7,853 MB with zero faults/timeouts/
  errors/watchdogs.
- **Steam UserStats vtable fix:** the win64 Steam shim now maps `SteamUser023`, `SteamFriends018`, `SteamUtils010`
  and `SteamUserStats013` to version-specific slot tables. Previously the v011 slot indices were used for
  `STEAMUSERSTATS_INTERFACE_VERSION013`, so `StoreStats()` slot 9 invoked `us_GetAchTime()` and corrupted the
  achievements-provider vtable, crashing shrine weapon upgrades. The diagnostic armory-state wrapper was removed.
- **Residency hardening:** heap-backed images are now marked resident through their owning `MTLHeap` in
  descriptor updates, image copies/blits and MetalFX scaling, and replaced FFX scaler outputs are retired. This
  addresses a residency-set leak that could overflow after long manual sessions (known trigger: Cmd+Shift+5 screen
  capture UI); at 1.4 release time the candidate fix had not been re-validated end-to-end because the local game
  install was removed. The 1.4.1 hotfix later re-qualified this path on the restored install (see below).

## 1.4.1 hotfix: converter and capture reliability (renderer unchanged)

Mac Tech 8 Converter 1.4.1 (build 6) is a maintenance hotfix on top of 1.4. It changes only converter, capture,
tests and documentation files; all Native Metal 4 renderer sources remain byte-identical to the 1.4 baseline.

- `capture_shaders.py` performs preflight validation (boot executable/architecture/dylibs/signature, bundled
  MoltenVK, game file hashes, writable directories, disk space, Steam process/ownership mode, historical
  environment consistency), records per-attempt return codes/signals/errno/timing/runtime-initialization status,
  preserves per-attempt logs/statuses and archives prior capture diagnostics, and applies classified retries only
  to transient failure categories.
- `build_converter.sh` embeds `framework-manifest.json` (converter version/build, git revision/describe/dirty,
  build identifier, per-resource SHA-256/size/symlink manifest). The Swift converter validates the installed
  framework, atomically refreshes stale frameworks with rollback/recovery, archives legacy workspace logs,
  invalidates incompatible generated artifacts and caches while reusing valid ones, and preserves user data.
- **Export Diagnostics…** / `--export-diagnostics` writes a sanitized archive with system/framework identity,
  dependency validation, capture logs/statuses/counts, filtered crash reports and an allowlisted/redacted
  environment; local paths, Steam account identifiers/personas and token-like values are redacted, and game
  binaries/shaders are excluded.
- Validation on macOS 27.3.1 / Apple M4 Pro / 24 GB: exact public v1.4 DMG baseline (its archived capture log shows
  a silent capture-process SIGSEGV at ~29.85 s); real upgrade of that populated workspace; 1,119.48 s controlled
  native gameplay with two checkpoint reloads and verified save reload (wall median 20.95 ms / P99 31.52 ms, GPU
  median 22.4 ms / P99 35.25 ms, Metal high-water 7,560 MB, zero runtime errors); separate Cmd+Shift+5 exercise
  (macOS `screencaptureui` opened; game survived 10 s and the full 75 s post-trigger window with no IOGPU
  residency overflow/SIGABRT/errors; Metal high-water 7,183 MB); and privacy scans across five diagnostics
  archives. The original public-user macOS 27.3 failure remains pending affected-user confirmation or diagnostics.

## Runtime selection and rollback

Native Metal 4 is the default in this Mac Tech 8 version, not an optional mode:

- With no renderer variables set, `mt8_native_guest_mode()` returns true and the native Metal 4 guest driver
  serves the engine Vulkan ABI. The DOOM: The Dark Ages profile (`profiles/doom-the-dark-ages/src/game.c`) also
  records this default before Vulkan initialization.
- The original Vulkan/KosmicKrisp backend is an explicit fallback selected with `MT8_RENDERER_MODE=historical`,
  `MT8_NATIVE_GUEST=0`, or `RT_GRAPHICS=kosmickrisp` (the converter's Launch Game option sets these).
- Unsetting variables therefore keeps native Metal 4 active; rollback to historical behavior requires explicitly
  selecting the fallback variables (or checking out `main`).

In native mode the guest driver expects a generated `guest-aot` directory containing
`manifest.txt`, `guest_graphics.metallib`, `guest_rt_manifest.txt`, `guest_rt.metallib`
and `ssbo_writes.txt` or its conservative fallback `ssbo.txt` (format per line: `<shader hash hex16> <set> <binding>`).
If neither SSBO write map exists or is non-empty, the driver refuses to start (fatal abort) rather than running
with unsafe static BLAS caching. It searches `MT8_GUEST_AOT_DIR`, then
`../Resources/guest-aot` and `Resources/guest-aot` relative to the executable, then
`optimized-renderer/guest-aot`. A game project packages its own generated directory with
`make_app.py --resource <dir>=guest-aot` (or sets `MT8_GUEST_AOT_DIR` when testing).

`tools/mt8_guest_shaders.py` and `tools/mt8_guest_rt_shaders.py` convert captured SPIR-V
modules (`<hash16>.spv` in `MT8_SHADER_CAPTURE_DIR`, default `guest-shaders/`) into that
directory (`MT8_GUEST_AOT_DIR`, default `build/guest-aot/`). They require an external
SPIRV-Cross-Metal4RT CLI pointed to by `MT8_SPIRV_CROSS` / `MT8_SPIRV_CROSS_RT` (supporting
`--msl-enable-ray-tracing-pipeline-emulation` and `--msl-enable-int64-atomic-lock-table`); the independently built
tool is bundled at `tools/spirv_cross_metal4rt` (see `converter/THIRD_PARTY_NOTICES.txt`), while the captured
modules and generated AOT outputs themselves are not committed here.
`ssbo_writes.txt` lists the storage-buffer bindings that shaders write; the converter generates a conservative
`ssbo.txt` from the shader manifests (all buffer bindings) automatically. A refined map can be supplied as an
optimization. The preserved checkpoint's refined map had 585 written bindings across 193 of 939 graphics shaders.

## Build requirements

- Apple Silicon Mac, Xcode with the macOS 26+ SDK (Metal 4 / MetalFX APIs) and the Metal compiler
  (`xcrun --sdk macosx metal`). Xcode 26+ ships the Metal compiler as a separate Metal Toolchain component; install
  it from Xcode > Settings > Components or with `xcodebuild -downloadComponent MetalToolchain`.
- Python 3 with `capstone` and `lief` for translation and AOT tooling (the converter can create a local `.venv`).
- No new Homebrew dependencies. `make runtime` / `make app` compile the new modules
  automatically on macOS.

## What was intentionally excluded

Proprietary game material and credentials are not in this branch:

- No game executable, DLLs, translated game code (`gen/`, `src/Bink/`, engine-override
  generated C), game assets, saves, screenshots, logs, Steam IDs/tickets or credentials.
- No captured SPIR-V shaders, no compiled `guest-aot` metallibs/manifests or
  `ssbo_writes.txt` (all are generated from the user's own game copy).
- No game-specific engine-function replacements or hub wrappers are in the framework itself. The DOOM: The Dark
  Ages conversion profile (`profiles/doom-the-dark-ages/`) supplies `MT8NativeFast.c`, `MT8NativeEngine.c`,
  `MT8EngineOverrides.c`, `MT8NativeEngineCompat.c`, `game.c` settings, the Bink translation rules and the converter
  scripts. Its local conversion workflow extracts and translates the Steam DRM payload from the user's own game
  executable, captures SPIR-V and compiles the guest AOT library locally; none of that output is committed or
  bundled.
- Recovered framework-side compatibility needed by the MT8 generated code and the game's Steam DRM wrapper:
  - `win64/tools/mt8/recomp64.py`: preserved AVX/EVEX static translator with fresh `GModule` SHA-256 fields and
    correct handling of the packer thunk (`call next-instruction` fallthrough suppression and dynamic return
    dispatch when a function overwrites its own return-address slot); SIMDe headers in `win64/tools/mt8/simde/`
    and MT8 compatibility headers in `win64/runtime/mt8/`.
  - `win64/runtime/cpu.h`: MT8 EVEX/YMM compatibility fields.
  - `kernel32.c` / `handles.c` / `ucrt.c` / `ntdll.c` / `registry.c` / `steamclient.c` / `files.c`: legacy
    `msvcrt.dll` aliases, pseudo modules with minimal PE headers, the fuller known-DLL list, named events, legacy
    ntdll queries, registry emulation seeded from the host Steam client's `registry.vdf` (including
    `HKCU\Software\Valve\Steam\ActiveProcess` for the DRM payload), the native `steamclient.dylib` bridge with the
    genuine `legacycompat/steamclient64.dll` identity, and `steamclient64.dll` path mapping to Steam's shipped
    identity file.
  - `rt.c` / `kernel32.c`: adopted guest-mapped translated images (`rt_unknown_target_hook`, `rt_module_adopt`,
    `rt_anon_image_base`) and `MT8_DUMP_PROTECT_REGION` for the local bootstrap payload dump.
  - `vulkan.c`: `MT8_VULKAN_DIRECT_LIBRARY` for the direct MoltenVK capture pass and `MT8_SHADER_DUMP_DIR` to save
    distinct guest SPIR-V modules under their FNV-1a hash.
  - `tools/make_app.py` icon generation fallback (`tools/png_to_icns.py`) for hosts where `iconutil` rejects a
    valid iconset.
- No old custom Vulkan ABI runtime (`Adapter.c`, `Memory.m`, `HistoricalMetal4*`,
  `Display23.c`, etc.); the framework's existing runtime and KosmicKrisp path are preserved.

## Preserved checkpoint validation and limitations

The preserved snapshot is the Phase 0 memory-stabilization checkpoint (`8f2e1ece…`) and the
50 FPS build referenced in the handoff. Known results and limitations from that checkpoint:

- Main memory failure was GPU/unified-memory overcommit from duplicating aliased engine
  images (41,520 VkImages over 467 VkDeviceMemory blocks became 41,193 separate MTLTextures,
  ~41 GB logical). The checkpoint added placement-heap aliasing (`MTLHeapTypePlacement`),
  lazy buffer allocation, lazy command/descriptor objects, bounded TLAS auxiliary storage,
  completion-driven AS retirement with a bounded recycle pool, real GPU compacted-size
  queries, and `copyAndCompactAccelerationStructure`.
- Recorded preliminary memory result at gameplay/loading sample pno 7602: Metal allocated
  ~9.65 GB (`mtl_mb=9647`), buffers ~2.43 GB, physical images ~3.25 GB (placement heaps
  ~3.20 GB + standalone ~0.05 GB) vs ~28 GB logical, live acceleration structures 2,790 /
  ~519 MB, TLAS aux ~23 MB, `heavy=75`. No `GPUFAULT`/`QUEUEERR` or fatal abort was seen in
  that run.
- Performance sample: after reaching `GAME_STATE_INGAME`, 262 samples showed median
  ~12.35 ms/frame CPU wall (~81 FPS) and ~11.3 ms GPU busy in early gameplay; menu/loading
  was ~50–51 FPS. The automated screenshot in that run was taken too early (main menu), so
  full visual/performance verification remains pending.
- Known unresolved/limiting items in this preserved checkpoint:
  - Static BLAS cache hits were 0 on rebuilt geometry because the engine writes transformed
    vertices into the geometry buffer from a compute shader (`04b909310aa051c0`, set 1
    binding 3). Conservative rebuilds are required for correctness; the later experimental
    refit/lease edits were not part of the preserved snapshot and are not included.
  - Command-cache `heavy` commands (about 75–90) and roughly 3.4 GB of Metal allocation not
    attributed to tracked buffers/images/acceleration structures were still under
    investigation.
  - Full-level user-controlled gameplay, combat/transition stress, save/load round trip and
    long soak validation remain pending for this checkpoint.
  - The optimized RT engine bridge (`MT8NativeRTEngine`) bookkeeping from the preserved
    checkpoint marks its zero-serial retire entries finalized immediately while the B6 core
    keeps the acceleration structure alive until the next `note_commit`. Its selftest now
    binds those pending records with a final commit and trims the acceleration-structure
    recycle cache before checking residency drain; the game native guest path uses the B6
    core directly.
  - The guest AOT shader library and written-SSBO map must be generated from the user's own
    game data; this branch does not bundle captured shaders, compiled metallibs, manifests
    or the written-SSBO/written-binding map. The preserved build relied on a refined
    `ssbo_writes.txt` (585 written bindings across 193 of 939 shaders) to distinguish
    GPU-written geometry buffers from static ones while keeping static BLAS caching safe; a
    conservative `ssbo.txt` that marks every SSBO binding also works. The converter uses the bundled
    SPIRV-Cross-Metal4RT CLI (`tools/spirv_cross_metal4rt`).
- Earlier matched tests used MetalFX Balanced 1104×690 → 1920×1200 and kept rendered FPS
  separate from display refresh rate.

## Verification performed for the 1.0.0 release-candidate base

These results cover the preserved runtime modules and rc1 conversion workflow; Beta 1 build verification and
its pending validation items are recorded in `converter/RELEASE_NOTES.md`.

- **GPU selftests:** `win64/tests/native/run_native_selftests.sh` passed (277 checks total):
  - native Metal 4 foundation: 8 checks
  - native renderer / engine bridge / AOT-negative path / MetalFX spatial: 30 checks
  - native RT core (BLAS/TLAS build, linked pipelines, traces, refit, copy/compact, GPU-driven TLAS, retirement): 86 checks
  - native platform layer (WSI, swapchain, temporal MetalFX): 62 checks
  - native RT engine bridge: 91 checks
  - embedded checks: compute-buffer-binding 64, texture-argument-binding 256, heap-buffer-lifecycle 64 (MTLHeap, deferred retire, live heaps restored)
- **Framework regression tests:** `make -C tests/host macos` passed (`all passed`). `tests/recomps/check.py` could
  not run in this checkout because the framework's other `third_party/` git submodules (dxvk, ffmpeg, spirv-cross,
  etc.) are not initialized.
- **Clean ARM64 conversion:** the release `Mac Tech 8 Converter.app` was run headless from a clean work directory
  against the installed supported game copy (including a revalidation from a workspace path containing spaces
  after the path-quoting fix). It exited 0: translated 218,597 game functions + 670 Bink functions,
  prepared 9 override targets, built the bootstrap and final ARM64 executables, dumped/translated the 233,472-byte
  Steam DRM payload as module `steamdrmp`, captured the full 1,011-module SPIR-V set (939 graphics + 72 RT), built
  `guest_graphics.metallib` (21.7 MB) and `guest_rt.metallib` (3.24 MB), generated refined `ssbo_writes.txt`
  (895 bindings across the 965 shader modules with buffer bindings) plus conservative `ssbo.txt` (11,964 bindings), staged only runtime AOT
  artifacts into the app bundle (295 MB), set `LSSupportsGameMode=false`, and passed `codesign --verify --deep --strict`.
- **SSBO safety gate:** launching the converted app against an AOT directory with the SSBO maps removed aborted
  with exit 134 and `FATAL ssbo_writes.txt / ssbo.txt is missing or empty ... refusing unsafe static BLAS caching`.
- **Native Metal 4 default:** launching the converted app with `MT8_RENDERER_MODE`, `MT8_NATIVE_GUEST` and
  `RT_GRAPHICS` all unset initialized `[MT8-NATIVE-GUEST] device created Metal4 device='Apple M4 Pro'` and
  `manifest loaded ... shaders=1011`.
- **Steam/auth:** `[steam] using .../libsteam_api.dylib`, `[steam] ownership: app 3017860 owned by Steam ID ...`,
  `[steam] SteamAPI_Init: online as ...` and `Steam initialized` all succeeded; no auth failure was logged.
- **Gameplay/RT:** reached `GAME_STATE_INGAME` via the scripted title/menu/campaign-save flow (save
  `GAME-AUTOSAVE1` loaded `game/sp/m1_intro/m1_intro`), moved the player with input events, captured gameplay
  screenshots, and logged active hardware RT: `RT pipeline create stages=74 groups=63 raygens=13 maxRec=1`,
  BLAS/TLAS builds, `rtprims`/`rtinst` telemetry. Autosave wrote `GAME-AUTOSAVE1/game.duration.dat` (187,393 bytes)
  through Steam Remote Storage. No `FATAL`, `GPUFAULT`, `QUEUEERR` or crash signal occurred.
- **MetalFX:** temporal MetalFX is covered by the 62-check platform selftest (and preserved checkpoint in-game
  capture); the fresh profile run used the engine's default upscaler setting (`renderUpscaler=1`), and the scripted
  launch did not switch the menu setting to FSR/MetalFX, so in-game MetalFX temporal upscaling was not separately
  revalidated through the settings UI in this pass. No frame generation is implemented or claimed; rendered FPS is
  distinct from display refresh rate.
- **Memory/stability:** a 236 s run (158 s post-INGAME) with the conservative map stayed at ~9.85 GB tracked Metal
  (`max 9.91 GB`), 3,327 live acceleration structures (~630 MB), and no fatal errors; the refined-map run (72 s
  post-INGAME) tracked up to ~10.57 GB (`4,132` live AS / 1.24 GB) as level streaming continued, with RSS ~3.9 GB
  peak (host process). This is higher than the preserved checkpoint's early 9.65 GB / 2,790 AS sample, which was
  taken only ~2 s after `GAME_STATE_INGAME`; full-level long-soak and Combat/transition stress remain bounded
  samples rather than exhaustive validation.
- **Performance:** the refined map restored normal throughput: median after-INGAME DIAG (2-frame window) was
  `42.8 ms` CPU wall (`~21.4 ms/frame`, ~47 FPS) and `46.7 ms` GPU busy (`~23.4 ms/frame`) at native 1920x1200
  without FSR/MetalFX; an in-game screenshot overlay showed ~41 FPS / 21.0 ms in a heavier view. Preserved checkpoint
  early-gameplay sample with FSR Balanced via MetalFX (1104x690 -> 1920x1200) was ~12.35 ms/frame CPU wall
  (~81 FPS) and ~11.3 ms GPU busy. A conservative SSBO map that marks all 11,964 buffer bindings as GPU-written
  remains functionally correct but adds large per-frame CPU overhead (measured ~470 ms per 2-frame DIAG); the
  converter therefore generates the refined `ssbo_writes.txt` by SPIR-V analysis and ships the conservative
  `ssbo.txt` only as a fallback.
- **Preserved checkpoint:** the preserved 50 FPS snapshot was not modified; its binary SHA-256 remains
  `8f2e1ece265ad949e1612757f5bbc9284bd12159fcf18e3e962ad86ff0654347`. `main` remains
  `71aa9fae79a0b9bcdca6d847e604cc7819c933ec`.

## Converter workflow (`profiles/doom-the-dark-ages`, `converter/`)

The Mac Tech 8 Converter app (SwiftUI, `converter/MacTech8Converter.swift`) embeds this framework, the game profile
and the conversion scripts. It detects the Steam installation from `libraryfolders.vdf` (with manual folder
selection), validates Apple Silicon/Xcode/Metal/Python/game hashes/Steam, translates, builds and packages the app
from the user's own game copy:

1. Verify Xcode, macOS SDK, Metal compiler, Python `capstone`/`lief` and the two supported game files by SHA-256.
2. Translate `DOOMTheDarkAges.exe` (218,597 functions) and `bink2w64.dll` (670 functions, rebased to 0x162000000)
   with the preserved MT8 translator; prepare the 17 engine override targets.
3. Build a bootstrap ARM64 executable, run it once locally to dump the Steam DRM payload image through
   `MT8_DUMP_PROTECT_REGION`, unrelocate it into `build/payload_pe.dll`, translate it as module `steamdrmp` at
   0x170000000, generate `PayloadAdopt.c`/`payload.mk`, and relink the final executable.
4. Run the local Vulkan capture pass with the bundled `vendor/libMoltenVK.1.4.3.dylib` (strict Metal 4 capture
   library) and `MT8_SHADER_DUMP_DIR`. Before launching, `capture_shaders.py` validates `build/boot` (existence,
   arm64 architecture, dynamic libraries, signature), the bundled MoltenVK (architecture, dependencies, signature),
   the supported game image hashes, writable output/run/runtime-log directories, free space, Steam process/API
   libraries/ownership mode, and historical capture environment consistency. Capture retries are classified:
   deterministic preflight/dependency/exit-before-runtime failures are not relaunched; signal terminations and
   runtime-starting early exits may retry. Every attempt writes separate `capture-attempt-NN-console.log`,
   `capture-attempt-NN-runtime.log` and `capture-attempt-NN-status.json` files (return code/signal, launch errno,
   elapsed time, time to first shader, converter-vs-natural termination, runtime-initialization status), summarized in
   `capture-summary.json`; compatibility names `capture.log`, `capture-console.log` and `capture-runtime.log` remain.
   Pre-existing runtime logs are preserved separately and stale runtime output is never copied as a fresh attempt.
   The scripted input advances the intro, warning, title and menu screens; capture ends after gameplay or when the
   shader set stabilizes.
5. Convert captured SPIR-V with `tools/mt8_guest_shaders.py` + `tools/mt8_guest_rt_shaders.py`
   (`tools/spirv_cross_metal4rt`, Apple `metal`/`metallib`), run offline SPIR-V write analysis for
   `ssbo_writes.txt`, write conservative `ssbo.txt`, and validate all required AOT outputs.
6. Stage only runtime AOT artifacts (`manifest.txt`, metallibs, manifests, SSBO maps, `aot_meta.json`), package
   `DOOM The Dark Ages.app` with `tools/make_app.py`, set `LSSupportsGameMode=false`, ad-hoc sign and verify.

The converter GUI provides Steam auto-detection, folder picker, validation status, a single Convert button, Clean
Rebuild, progress/log panel, Launch Game, Reveal App and Export Diagnostics. `converter/build_converter.sh` generates
`framework-manifest.json` inside the embedded framework (converter version/build, source revision/describe, SHA-256
resource manifest and build identifier); the Swift runner validates the installed framework, refreshes changed or
incomplete frameworks through a staged atomic replacement, and invalidates incompatible generated artifacts/shader
caches while preserving logs and user data. Export Diagnostics writes a sanitized `.zip` with system/chip/memory
info, converter/framework versions, dependency validation, capture attempt logs/statuses and counts, relevant crash
reports, and an allowlisted/redacted environment; game binaries, shaders, credentials and unrelated personal data are
excluded. The converted app defaults to Native Metal 4; the
converter's Launch Game renderer choice can test the explicit Vulkan/KosmicKrisp fallback. Workspace, framework,
Python/translator, compiler-include and packaging paths are quoted throughout the profile makefiles and scripts,
so the default `~/Library/Application Support/MacTech8/Converter` workspace, custom `--work` directories and game
folders whose paths contain spaces are supported.
