Mac Tech 8 Converter 1.4.1
=========================

Mac Tech 8 Converter turns your legitimately owned DOOM: The Dark Ages installation (Steam build 27066359)
into a native Apple Silicon (arm64) macOS application. It embeds the Recomp-Framework runtime, the preserved
native Metal 4 guest renderer, the AVX/EVEX static recompiler, the guest shader converter and the Bink video
translation rules. Nothing from the game is uploaded or included in this package: translation happens locally
from your installation. Version 1.4.1 is a hotfix on top of 1.4 focused on converter and capture reliability:
capture preflight validation, per-attempt diagnostics and classified retries, embedded framework manifest and
safe workspace upgrades, generated-cache invalidation, and sanitized diagnostics export. The Native Metal 4
renderer is unchanged from 1.4. Version 1.4 adds native HDR/EDR presentation, native MetalFX frame
interpolation, optional low-latency scheduling, expanded Sony/trackpad haptics, the P18
streaming/memory optimizations and the Steam UserStats/armory fix.

Quick start
-----------
1. Install and sign in to Steam for Mac and make sure DOOM: The Dark Ages is installed.
2. Open "Mac Tech 8 Converter.app".
3. The converter detects your Steam installation automatically. If the game is in a custom library, use
   "Choose Folder..." and select the folder that contains DOOMTheDarkAges.exe and bink2w64.dll.
4. Choose the renderer used when Launch Game starts the converted app:
   - Native Metal 4 (recommended, and the converted app's default): native ARM64 Metal 4 renderer with
     hardware ray tracing and MetalFX.
   - KosmicKrisp (Vulkan fallback): the original Vulkan/KosmicKrisp path (requires the KosmicKrisp driver,
     which is not bundled in this hotfix release). The converted app itself still defaults to Native Metal 4 unless
     launched with RT_GRAPHICS=kosmickrisp (or MT8_RENDERER_MODE=historical).
5. Click Convert (or Clean Rebuild to start from scratch). The converter translates the executable and
   bink2w64.dll, prepares the native engine overrides, runs a local bootstrap pass to dump and translate the
   Steam DRM payload image from your installation, compiles the native ARM64 app, runs a local Vulkan shader
   capture pass, converts the captured SPIR-V into the Metal 4 guest AOT shader library (with a refined
   ssbo_writes.txt computed from the SPIR-V plus a conservative ssbo.txt fallback), and packages the app.
6. If conversion fails, use "Export Diagnostics..." to save a sanitized .zip containing system/framework versions,
   dependency validation, capture attempt logs/statuses and shader counts (no game binaries, shaders or credentials).
7. When conversion completes, click Launch Game. The converted app is also kept at:
   ~/Library/Application Support/MacTech8/Converter/DoomTheDarkAges-Recomp/build/DOOM The Dark Ages.app
   The generated app also contains "Mac Tech 8 Controller Diagnostics.app" under Contents/Helpers for checking
   controller capabilities, raw IOHID/GameController detection, independent left/right motors and
   gamecontrollerd activity. Native controller haptics are on by default; set RT_HAPTICS=off to disable them
   while keeping controller input working.

The conversion log panel shows each step and diagnostic output. Conversion can take several minutes on the
first run; later runs reuse the generated code and object files unless Clean Rebuild is selected.

Command-line conversion (same bundled engine as the app)
--------------------------------------------------------
"/Applications/Mac Tech 8 Converter.app/Contents/MacOS/MacTech8Converter" --headless \
  --game "/path/to/DOOMTheDarkAges" --work "/path/to/work" --renderer native

Files created
-------------
The converter keeps its build workspace under ~/Library/Application Support/MacTech8/Converter. Workspace paths
and game folder paths may contain spaces. Generated game code, compiled objects, captured shaders and the
converted app stay on your Mac and are never committed to the repository.

Troubleshooting
---------------
- "Game folder must contain the supported..." means the executable or bink2w64.dll is not the supported
  Steam build. Verify the files in Steam (Properties > Installed Files > Verify integrity of game files).
- "The Metal shader compiler is unavailable..." means the full Xcode installation and its Metal Toolchain
  component are required, not only the Command Line Tools. Run: sudo xcode-select -s /Applications/Xcode.app,
  accept the license, then install the Metal Toolchain from Xcode > Settings > Components or by running:
  xcodebuild -downloadComponent MetalToolchain
- If Python dependencies are missing, the converter creates a .venv and installs capstone==5.0.6 and
  lief==0.16.6; this first-time step needs network access. If you are offline, install those packages into a
  Python 3 and set MT8_PYTHON to that interpreter before launching the converter.
- Steam ownership is checked against the running Steam client. Start Steam and sign in to the account that
  owns the game before launching the converted app.
