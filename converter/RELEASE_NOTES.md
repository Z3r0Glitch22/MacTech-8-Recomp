# Mac Tech 8 Converter 1.0.0 (Release Candidate / Prerelease)

## Highlights

- One-click local conversion of a legitimately owned DOOM: The Dark Ages Steam installation into a native
  ARM64 macOS app on Recomp-Framework (`mactech8-native-50fps`).
- Native Metal 4 renderer selected by default: hardware ray tracing (BLAS/TLAS build/refit/copy/compaction and
  completion-safe retirement), placement-heap image aliasing, MetalFX temporal upscaling (FSR path), native
  CAMetalLayer presentation and the preserved 3-drawable/display-sync defaults.
- Original Vulkan/KosmicKrisp runtime path remains explicitly selectable as a fallback (`RT_GRAPHICS=kosmickrisp`
  or `MT8_RENDERER_MODE=historical` / `MT8_NATIVE_GUEST=0`; a KosmicKrisp driver must be installed separately and
  is not bundled).
- Automated conversion workflow: AVX/EVEX static translation in 729 generated C chunks, Bink module translation,
  engine override patching, local Steam DRM payload extraction/translation (`steamdrmp`), automatic SPIR-V shader
  capture via the bundled MoltenVK strict Metal 4 capture library, Metal 4 guest AOT conversion, offline SPIR-V
  analysis for ssbo_writes.txt, and conservative ssbo.txt fallback generation. The native renderer refuses to
  start with unsafe static BLAS caching when the SSBO map is missing or empty.
- Converter app: automatic Steam library detection (`libraryfolders.vdf`), manual folder picker, Xcode/Metal/Python
  /game validation, single Convert button, Clean Rebuild, progress and bounded diagnostic log, Launch Game and
  Reveal App.
- All **277** existing native Metal GPU checks pass, plus framework host regression tests; clean ARM64
  compilation/linking and app bundle signing verification pass.

## Validation performed (this release candidate)

- Clean headless conversion from scratch with the release converter app completed with exit 0: 218,597 game
  functions and 670 Bink functions translated, 9 engine override targets prepared, the 233,472-byte Steam DRM
  payload dumped and translated locally as module `steamdrmp`, all 1,011 SPIR-V modules captured (939 graphics +
  72 RT), Metal 4 AOT metallibs built, refined `ssbo_writes.txt` (895 bindings) and conservative `ssbo.txt`
  (11,964 bindings) generated, 295 MB app bundle packaged and `codesign --verify --deep --strict` passed.
- GPU selftests: all **277** checks passed (8 + 30 + 86 + 62 + 91, including compute/texture/heap-buffer lifecycle,
  BLAS/TLAS build/refit/copy/compact/retire/recycle, window server integration, temporal MetalFX and RT engine).
  Framework host regression tests passed (`make -C tests/host macos`: all passed).
- Native Metal 4 is the default: launching the converted app with no renderer environment variables initialized the
  Metal 4 guest device and loaded the 1,011-shader manifest. Vulkan/KosmicKrisp is an explicit fallback.
- SSBO safety gate verified: with `ssbo_writes.txt` and `ssbo.txt` removed from the AOT directory, startup aborts
  (exit 134) with a fatal error instead of allowing unsafe static BLAS caching.
- Steam/auth verified: Steam API initialization, app 3017860 ownership check, online sign-in and the native
  `steamclient` bridge all succeeded.
- Gameplay/RT: reached `GAME_STATE_INGAME` from the title/menu/campaign save flow, loaded the existing
  `GAME-AUTOSAVE1` save, moved the player with scripted input, captured gameplay screenshots, and observed active
  hardware RT (74-stage/13-raygen RT pipeline, BLAS/TLAS builds, RT telemetry). Autosave wrote
  `GAME-AUTOSAVE1/game_duration.dat` (187,393 bytes) via Steam Remote Storage. No fatal/GPU fault/queue error.
- Stability/memory: a 236 s run (158 s post-INGAME) stayed near 9.85 GB tracked Metal (max 9.91 GB) and 3,327 live
  acceleration structures (~630 MB); a refined-map run (72 s post-INGAME) reached ~10.57 GB / 4,132 live AS while
  streaming continued; host RSS peaked ~3.9 GB.
- Performance: with the automatically generated refined SSBO map, median post-INGAME DIAG was ~21.4 ms/frame CPU
  wall (~47 FPS) and ~23.4 ms/frame GPU busy at native 1920x1200 without FSR/MetalFX; screenshot overlay showed
  ~41 FPS / 21.0 ms in a heavier view. The preserved checkpoint's early-gameplay sample with FSR Balanced via
  MetalFX (1104x690 -> 1920x1200) was ~12.35 ms/frame CPU wall (~81 FPS) / ~11.3 ms GPU busy.
- MetalFX temporal upscaling is implemented and covered by the GPU selftests and preserved checkpoint capture; the
  fresh validation run used the engine's default upscaler setting and did not switch the menu to FSR/MetalFX, so
  in-game MetalFX temporal upscaling was not separately revalidated through the settings UI in this pass. No frame
  generation is implemented or claimed.
- The preserved 50 FPS checkpoint remains untouched (binary SHA-256
  `8f2e1ece265ad949e1612757f5bbc9284bd12159fcf18e3e962ad86ff0654347`).

## Renderer configuration

Native Metal 4 is the default in the converted app. Set `RT_GRAPHICS=kosmickrisp` (or
`MT8_RENDERER_MODE=historical` / `MT8_NATIVE_GUEST=0`) to request the Vulkan fallback path explicitly.

## Known limitations

- This is a prerelease release candidate, not a stable release.
- No Developer ID signing or notarization; the converter app and generated game app are ad-hoc signed. Gatekeeper
  may require right-click > Open or System Settings > Privacy & Security > Open Anyway.
- Native HDR output, variable-rate shading (VRS), settings-menu MetalFX provider controls and MetalFX frame
  generation are not part of this release and are not claimed. Rendered FPS is distinct from display refresh rate;
  no generated frames are produced.
- The preserved memory-management checkpoint limitations remain: animated geometry is GPU-written so conservative
  static-BLAS cache misses/rebuilds are expected (refined SSBO map optional; conservative map marks all buffer
  bindings); heavy command-cache entries and some Metal allocation attribution were still under investigation.
- Shader generation relies on the local Vulkan capture pass and Xcode's Metal Toolchain (Xcode 26+ may need the
  MetalToolchain component). The preserved historical capture library can occasionally fail during startup; the
  converter retries once automatically.
- KosmicKrisp driver is not bundled; the fallback requires a compatible installed driver.
- Steam for Mac must be running and signed in during conversion (ownership check/payload dump) and gameplay.
