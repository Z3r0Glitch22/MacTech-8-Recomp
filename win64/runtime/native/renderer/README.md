# Native Metal 4 Renderer (win64)

This directory holds the native ARM64 strict Metal 4 renderer subsystem integrated into
Recomp-Framework's win64 runtime. It is compiled on macOS builds and is **opt-in at runtime**:
with no native-mode environment variable set, `vulkan.c` keeps using its existing Vulkan
(KosmicKrisp) path unchanged.

## Enablement

- `MT8_NATIVE_GUEST=1` or `MT8_RENDERER_MODE=native` selects the native guest driver.
- `MT8_RENDERER_MODE=historical` (or `MT8_NATIVE_GUEST=0`) keeps the standard framework path.
- In native mode, a game project must provide a generated `guest-aot` directory (manifest and
  metallibs produced from the user's own game copy; see `docs/native-metal4.md`). It is looked
  for at `MT8_GUEST_AOT_DIR`, then beside the executable (`../Resources/guest-aot`), then at
  `optimized-renderer/guest-aot`.

## Modules

- `MT8NativeRenderer.h/.m` — native Metal 4 resource registry, pipelines, descriptor sets,
  commands, fences, renders, timestamps, completion retirement and spatial MetalFX.
- `MT8NativeEngineBridge.h/.m` — engine hub batch frontend mapping opaque tokens to native
  renderer objects.
- `MT8NativeRT.h/.m` — hardware ray tracing subsystem: BLAS/TLAS build, refit, copy/compact,
  compacted-size queries, linked RT pipelines, intersection/callable tables, indirect traces,
  completion feedback, retirement and bounded acceleration-structure recycling.
- `MT8NativeRTEngine.h/.m` — engine-facing ray-tracing bridge on top of `MT8NativeRT`.
- `MT8NativePlatform.h/.m` — swapchain/presentation and temporal MetalFX platform layer.
- `MT8NativeGuest.h/.m`, `MT8NativeGuestOps.inc`, `MT8NativeGuestFFX.h` — Vulkan ABI guest
  driver on Metal 4, AOT pipeline manifest loader, native BLAS cache/refit/compaction handling,
  native query pools, FidelityFX temporal MetalFX bridge and native drawable screenshots.
- `../MT8NativeMetal4.h/.m` — native Metal 4 foundation and timestamp query facility.
- `../MT8NativeHubBatch.h` — serialized engine hub batch ABI shared with the bridge.
- `../MT8NativeQueries.c` — native timestamp query-pool helper kept from the preserved
  implementation.
- `../FidelityFX21.c`, `../FidelityFXGuest21.c` — FidelityFX guest import shims and host bridge.

## Framework integration

- `win64/runtime/vulkan.c` dispatches every Vulkan entry point to `mt8_native_guest_invoke`
  when native mode is active, routes screenshots/snapshot requests to the native presentation
  path, and otherwise runs the unmodified KosmicKrisp implementation.
- `win64/tools/gen_vk.py` and the generated `win64/runtime/vk_thunks.h` add the same opt-in
  dispatch to all generated Vulkan thunks.
- `win64/win64.mk` compiles these modules on macOS only and links `MetalFX`.

## Validation

`win64/tests/native/run_native_selftests.sh` builds and runs the GPU selftests for the native
Metal 4 foundation, renderer, RT core, platform/MetalFX layer and RT engine bridge. They need
no game files. The game-specific validation performed with the preserved 50 FPS checkpoint is
recorded in `docs/native-metal4.md`, including its remaining limitations.
