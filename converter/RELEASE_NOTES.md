# Mac Tech 8 Converter 1.4 (Prerelease)

Mac Tech 8 Converter 1.4 publishes the native-expansion update together with the P18 streaming/memory work,
the version-aware Steam shim fix, and the heap-aware Metal residency fix. This remains an experimental
prerelease for the beta; it is not a stable release.

## Highlights

### Native expansion

- **Native HDR / EDR presentation.** Swapchain format negotiation now exposes HDR10 ST2084/HLG color spaces
  when the attached display reports EDR capability, and sets `CAMetalLayer.wantsExtendedDynamicRangeContent` plus
  `CAEDRMetadata` for the engine's existing HDR output (no extra rendering pass). `MT8_HDR=0` disables HDR and
  `MT8_HDR=1` forces the HDR format list where supported.
- **Native MetalFX frame interpolation (frame generation).** A native `MTL4FXFrameInterpolator` path receives
  color/depth/motion history, jitter and camera data from the MetalFX temporal upscaler path and presents generated
  frames between real rendered frames. Requested from the settings hub or with `MT8_FRAME_GEN`/`MT8_FG` (off by
  default); `[MT8-FG]` logs rendered/generated frame rates. Experimental; requires Apple MetalFX to be the active
  upscaler.
- **Low-latency scheduling.** `MT8_LOW_LATENCY` / `MT8_REFLEX` (1 = native scheduling, 2/`boost` = boost) bounds
  in-flight commit batches, swapchain image count and display sync for lower input-to-present latency, with
  `MT8_LATENCY_STATS` / `[MT8-LL]` telemetry (off by default).
- **Expanded controller and trackpad haptics.** Adds Sony DualSense/DualSense Edge and DualShock 4 raw HID
  effects-report backends alongside the existing 8BitDo, Xbox and GameController paths, plus opt-in Force Touch
  trackpad cues driven by the game's vibration stream (`RT_TRACKPAD_HAPTICS=1`; default off; intensity/timing
  controls in `trackpad_haptics.h`). The bundled Controller Diagnostics helper includes the expanded backends.

### P18 streaming and memory work

- **2048 MiB sampled-image streaming pool default:** `+is_poolSizeMin 1024 +is_poolSize 2048` (user-supplied
  `+is_poolSize`/`+is_poolSizeMin` options take precedence). The 1536 MiB experiment was rejected after a guest
  abort under sustained image churn.
- **Lower command/ICB footprint:** 800 MiB ICB cache budget, first-fit ICB chunk reuse, immediate idle-chunk
  release, proactive budget trimming, and one bounded (max 120 ms) prior-frame drain per frame when crossing the
  budget. Command buffers round to 1024-step chunks.
- **Residency and lifetime fixes:** completion-path residency removal reaper with add/remove race fix, immediate
  idle-chunk release, dynamic MetalFX scaler, placement-sparse buffers, AS-storage skip, bounded acceleration
  structure recycling (96 MiB / 64 entries), ring-8 TLAS auxiliary buffers, compacted-size queries and cold-BLAS
  compaction, and tighter recycled-AS size matching.
- **Measured on the accepted P18u configuration:** matched full-route runs peaked at **7,766 / 7,779 / 7,770 MB**
  Metal allocation; three checkpoint reloads peaked at **7,736 MB** (2.2-2.3 s each); the 30-minute soak completed
  307 cycles at **7,853 MB** peak with zero faults, queue timeouts, queue errors or watchdogs; soak wall median
  43.5 ms, GPU median 48.1 ms (P17 4096 MiB baseline 8,930 MB, 43.4 ms / 48.1 ms). Image heaps stayed at
  3,566.6 MB (~95.7% occupied); process footprint high-water 13.9 GB vs 14.8 GB baseline.

### Steam shim / shrine weapon-upgrade fix

- Version-aware Steam interface variants now map **SteamUser023**, **SteamFriends018**, **SteamUtils010** and
  **SteamUserStats013** to their own vtable slot tables. Previously the v011 UserStats slot indices were used for
  `STEAMUSERSTATS_INTERFACE_VERSION013`; `StoreStats()` slot 9 therefore invoked `us_GetAchTime()`, which
  overwrote the first byte of the achievements-provider vtable. The later armory callback saw an invalid
  task-state tag and null-dereferenced. The new slot map fixes shrine weapon upgrades at the root cause.
- Manual controller verification on the clean fix build (SHA-256
  `db053ff1ac903a8bbf1a9800f0bbb7a5de72b1368dd140457485f6e2eebeeb49`) confirmed: shrine interface open/close,
  weapon-upgrade purchase and confirmation, currency deduction, purchased state, and persistence after re-entry.
  The temporary `ARMORYSTATE` diagnostic wrapper was removed from the final production build.

### Metal residency-set hardening

- Heap-backed image textures are now made resident through their owning `MTLHeap` in descriptor updates,
  image copy/blit and MetalFX scaling paths instead of adding individual suballocated textures to the shared
  `MTLResidencySet`; replaced FFX scaler outputs are retired via `removeResidentLater`. This fixes a residency-set
  leak that grew to 929,390 entries in a long manual session and caused an IOGPU `Unable to add allocation to set`
  fault.
- `DIAGMEM` now reports `res_set=<allocation count>` for future validation.

## Assets

- `MacTech8Converter-1.4-arm64.dmg` — ad-hoc signed converter app bundle
- `MacTech8Converter-1.4-arm64.dmg.sha256` — SHA-256 checksum
- `README.txt`, `INSTALL.txt`, `REQUIREMENTS.txt`, `RELEASE_NOTES.md`, `LIMITATIONS.txt`,
  `THIRD_PARTY_NOTICES.txt`, `native-metal4.md` — documentation

No game executable, DLLs, translated game code, captured shaders, compiled guest AOT libraries, save files or
credentials are included in this release or in the repository. Conversion runs locally from the user's own copy.

## Installation

1. Verify the DMG checksum against `MacTech8Converter-1.4-arm64.dmg.sha256`:
   `shasum -a 256 MacTech8Converter-1.4-arm64.dmg`.
2. Open `MacTech8Converter-1.4-arm64.dmg`, drag `Mac Tech 8 Converter.app` to Applications (or run it from the
   DMG).
3. This release is **ad-hoc signed only** (no Developer ID, no notarization). Gatekeeper may block the first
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

CLI conversion uses the same embedded engine:
`"/Applications/Mac Tech 8 Converter.app/Contents/MacOS/MacTech8Converter" --headless --game "/path/to/DOOMTheDarkAges" --work "/path/to/work"`

## Requirements

- Apple Silicon Mac (arm64); M4 Pro / 24 GB or better recommended. Hardware ray tracing (M3/M4 family or newer)
  is required for Native Metal 4.
- macOS 26 or newer (validated on macOS 27.2).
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

## Validation performed

- **P18u accepted baseline (prior to the final armory/residency edits):** matched full routes 7,766 / 7,779 /
  7,770 MB Metal high-water; repeat transition reloads 7,736 MB (3 x 2.2-2.3 s); 30-minute soak 7,853 MB peak,
  307 cycles, zero queue errors/timeouts/watchdogs/safety stops/FATAL; soak wall median 43.5 ms and GPU median
  48.1 ms. Visual captures matched the P17 baseline; image heaps were 3,566.6 MB at ~95.7% occupancy.
- **P18_ARMORY clean fix build (SHA `db053ff1…`):** startup verified `STEAMUSERSTATS_INTERFACE_VERSION013 ->
  ISteamUserStats013` and the achievements provider vtable stayed intact. Manual controller play confirmed the
  shrine UI and weapon-upgrade purchase flow (including currency deduction, purchased state and persistence).
  The temporary diagnostic wrappers were removed before the final clean build.
- **Residency fix (candidate in 1.4):** root cause reproduced via hardware watchpoint (`us_GetAchTime` vtable byte
  overwrite) and separate IOGPU residency-set overflow; heap-aware residency marking compiles and starts cleanly
  at the main menu. Full end-to-end re-validation of the Cmd+Shift+5 trigger and combined 1.4 soak was **not**
  possible before publication because the local game installation was removed during storage cleanup.
- **Converter packaging:** converter app embeds the current framework/profile sources and reports version `1.4`
  (build 5); DMG content/codesign/checksum verified; no game binaries, translated code, captured shaders,
  compiled guest AOT libraries, saves, logs or credentials are included.
- **Previously validated base (1.0.x):** native RT selftests (86 checks), host regression suite (all passed),
  controller diagnostics raw HID selftest, Steam auth/ownership, native Metal 4 rendering and ray tracing.

## Known limitations

- Prerelease for the experimental beta, not a stable release.
- **Known crash trigger (Cmd+Shift+5):** on a long manual session an earlier build hit a Metal residency-set
  overflow (`IOGPU Unable to add allocation to set`, 929,390 entries) and aborted in the acceleration-structure
  copy path when invoking the macOS screen-capture shortcut. The heap-aware residency fix is included in 1.4 but
  has not been re-tested end-to-end; avoid Cmd+Shift+5 during long sessions until re-validated.
- 1.4 combines the P18 memory/streaming work, the Steam shim fix and the residency hardening; the full matched/
  transition/30-minute soak matrix was last completed on the P18u configuration before the final armory and
  residency edits. A manual session on the final candidate reached 9,963 MB high-water in the heavier hub/shrine
  save (and exposed the residency leak fixed in 1.4), so treat memory results as bounded samples rather than
  exhaustive coverage.
- **Native HDR/EDR, MetalFX frame interpolation, low-latency scheduling, Sony controller backends and trackpad
  haptics are new and experimental.** HDR requires an EDR-capable display; frame interpolation requires Apple
  MetalFX; Xbox/Sony/trackpad haptics are not all physically validated. Unsupported paths fall back to existing
  SDR/controller behavior.
- Signing: converter and generated apps are ad-hoc signed only; Gatekeeper may require right-click > Open.
- Static BLAS cache hits remain conservative because animated geometry is written by a guest compute shader
  (`04b909310aa051c0` set 1 binding 3); refined map generation is a safe SPIR-V superset.
- Shader capture uses the bundled MoltenVK strict Metal 4 development library, which can occasionally crash at
  startup; conversion retries once with a clean capture directory.
- The Vulkan/KosmicKrisp fallback requires a separately installed compatible KosmicKrisp driver (not bundled).
- Steam for Mac must be running and signed in during conversion and gameplay.
- The preserved 50 FPS checkpoint binary remains untouched (SHA-256
  `8f2e1ece265ad949e1612757f5bbc9284bd12159fcf18e3e962ad86ff0654347`); `main` is unchanged.

## Reproducible build

Repository: `https://github.com/Z3r0Glitch22/MacTech-8-Recomp`, branch `native-expansion`, release tag `v1.4`.

```
git clone --branch native-expansion https://github.com/Z3r0Glitch22/MacTech-8-Recomp.git
cd MacTech-8-Recomp
./converter/build_converter.sh      # compiles the converter app and stages embedded framework/profile sources
./converter/make_dmg.sh 1.4         # produces converter/dist/MacTech8Converter-1.4-arm64.dmg and .sha256
```

Building the converter requires macOS 26+ with Xcode/Metal toolchain; it does not need the game install. Converting
a game requires a local legally owned DOOM: The Dark Ages Steam installation. Because ad-hoc signatures include
host-specific code-signature hashes, a rebuilt DMG will not be byte-identical; verify behavior and checksum of this
uploaded artifact against its `.sha256` file.
