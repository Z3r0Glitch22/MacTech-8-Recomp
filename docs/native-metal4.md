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
  thunks carry the same opt-in native dispatch.
- `win64/win64.mk`: compiles the native modules on macOS, adds the native headers to
  `FW_HDR`, links `-framework MetalFX`, and suppresses the macOS 27 availability warning for
  the preserved platform module. iOS builds are unchanged.
- `win64/tests/native/`: the preserved GPU selftests adapted to the framework paths, plus
  `run_native_selftests.sh`.

## Runtime selection and rollback

Native mode is opt-in:

- `MT8_NATIVE_GUEST=1` or `MT8_RENDERER_MODE=native` selects the native guest driver.
- Default behavior (no variable set, or `MT8_RENDERER_MODE=historical` /
  `MT8_NATIVE_GUEST=0`) remains the framework's original Vulkan/KosmicKrisp path.
- Rollback is therefore just unsetting the native variables (or checking out `main`).

In native mode the guest driver expects a generated `guest-aot` directory containing
`manifest.txt`, `guest_graphics.metallib`, `guest_rt_manifest.txt`, `guest_rt.metallib`
and, preferably, `ssbo_writes.txt` (format per line: `<shader hash hex16> <set> <binding>`;
fallback filename `ssbo.txt` is also read). It searches `MT8_GUEST_AOT_DIR`, then
`../Resources/guest-aot` and `Resources/guest-aot` relative to the executable, then
`optimized-renderer/guest-aot`. A game project packages its own generated directory with
`make_app.py --resource <dir>=guest-aot` (or sets `MT8_GUEST_AOT_DIR` when testing).

`tools/mt8_guest_shaders.py` and `tools/mt8_guest_rt_shaders.py` convert captured SPIR-V
modules (`<hash16>.spv` in `MT8_SHADER_CAPTURE_DIR`, default `guest-shaders/`) into that
directory (`MT8_GUEST_AOT_DIR`, default `build/guest-aot/`). They require an external
SPIRV-Cross-Metal4RT build pointed to by `MT8_SPIRV_CROSS` / `MT8_SPIRV_CROSS_RT` (supporting
`--msl-enable-ray-tracing-pipeline-emulation` and `--msl-enable-int64-atomic-lock-table`);
the patched SPIRV-Cross build and the captured modules themselves are not committed here.
`ssbo_writes.txt` lists the storage-buffer bindings that shaders write; it can be produced by
an offline SPIR-V analysis pass. If it is absent the driver falls back to `ssbo.txt` (the
conservative list of all storage-buffer bindings). If neither file is supplied, no SSBO
binding is marked GPU-written and the static-BLAS cache can observe stale host-visible
geometry data, so a game project using the native renderer must provide one of them.

## Build requirements

- Apple Silicon Mac, Xcode Command Line Tools with the macOS 26 SDK (Metal 4 / MetalFX
  APIs), Python 3.
- No new Homebrew dependencies. `make runtime` / `make app` compile the new modules
  automatically on macOS.

## What was intentionally excluded

Proprietary game material and credentials are not in this branch:

- No game executable, DLLs, translated game code (`gen/`, `src/Bink/`, engine-override
  generated C), game assets, saves, screenshots, logs, Steam IDs/tickets or credentials.
- No captured SPIR-V shaders, no compiled `guest-aot` metallibs/manifests or
  `ssbo_writes.txt` (all are generated from the user's own game copy).
- No game-specific engine-function replacements or hub wrappers (`MT8NativeFast.c`,
  `MT8NativeEngine.c`, `MT8EngineOverrides.c`, `src/game.c`, old custom runtime files).
  Those belong to the game project, not the framework. The generic renderer bridge
  (`MT8NativeEngineBridge`, `MT8NativeRTEngine`) is included so a game project can supply
  the capture layer itself.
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
    conservative `ssbo.txt` that marks every SSBO binding also works. The offline converter
    needs an external SPIRV-Cross-Metal4RT build (`MT8_SPIRV_CROSS` / `MT8_SPIRV_CROSS_RT`).
- Earlier matched tests used MetalFX Balanced 1104×690 → 1920×1200 and kept rendered FPS
  separate from display refresh rate.

## Verification performed for this branch

- Clean `make runtime` build using `win64/win64.mk` on macOS 26 / arm64 succeeded with no
  warnings or errors, including all new native modules and `-framework MetalFX`.
- A link smoke test combining the compiled runtime objects with stub game-table globals
  linked successfully and recorded the MetalFX framework dependency.
- Native GPU selftests (`win64/tests/native/run_native_selftests.sh`) passed on this
  Apple M4 Pro:
  - native Metal 4 foundation: 8 checks
  - native renderer / engine bridge / AOT-negative path / MetalFX spatial: 30 checks
  - native RT core (BLAS/TLAS build, linked pipelines, traces, refit, copy/compact,
    GPU-driven TLAS, retirement): 86 checks
  - native platform layer (WSI, swapchain, temporal MetalFX): 62 checks
  - native RT engine bridge: 91 checks
- `tests/recomps/check.py` could not run in this checkout because the framework's
  `third_party/` git submodules (dxvk, ffmpeg, spirv-cross, etc.) are not initialized; no
  existing game recomp was rebuilt or launched.
- No full game app was rebuilt or launched for this integration; the preserved 50 FPS
  binary and source snapshot remain unchanged under the game report's `preserved/` folder.
