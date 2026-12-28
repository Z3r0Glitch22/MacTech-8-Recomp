#!/bin/bash
# Convert a locally owned DOOM: The Dark Ages installation into a native arm64 macOS application.
#
# Usage: scripts/build.sh [path/to/DOOMTheDarkAges]
# Optional environment overrides:
#   MT8_PYTHON             Python with capstone and lief (or a venv is created with pip)
#   MT8_JOBS               translation/compile parallelism (default: CPU count, capped at 10)
#   MT8_GUEST_AOT_SOURCE   use an existing generated guest-aot directory (local validation; default: generate/capture)
#   MT8_SHADER_CAPTURE_DIR use already captured <hash16>.spv modules instead of running the capture pass
#   MT8_SKIP_TRANSLATE=1   reuse an existing gen/ directory
#   MT8_SKIP_SHADERS=1     reuse an existing build/guest-aot directory
set -euo pipefail
# Always use Apple's command-line tools, never a third-party cross toolchain that may sit earlier in PATH.
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
FW="$ROOT/framework"
[ -d "$FW/win64/runtime" ] || FW="$(cd "$ROOT/../.." && pwd)"
GAME="${1:-${MT8_GAME_DIR:-$HOME/Library/Application Support/Steam/steamapps/common/DOOMTheDarkAges}}"
GAME_EXE_SHA="80ae52b96b0060122a8b4ea402490b838e5b791c5d5d2f161d970556e3d86d6f"
BINK_SHA="87ded62da5cedb9083016833dc7149af1f4c14aeebc25d91f3ea60ce7130e338"
JOBS="${MT8_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
if [ "$JOBS" -gt 10 ]; then JOBS=10; fi

die() { echo "error: $*" >&2; exit 1; }
step() { echo "==> [$1/8] $2"; }
sha() { /usr/bin/shasum -a 256 "$1" | awk '{print $1}'; }

step 1 "Checking Xcode and macOS build tools"
[ "$(uname -m)" = "arm64" ] || die "This build targets Apple Silicon Macs (arm64); found $(uname -m)."
for tool in /usr/bin/clang /usr/bin/make /usr/bin/xcrun /usr/bin/python3 /usr/bin/codesign /usr/bin/lipo; do
    [ -x "$tool" ] || die "Required Xcode tool missing: $tool. Install Xcode Command Line Tools: xcode-select --install"
done
SDK="$(/usr/bin/xcrun --sdk macosx --show-sdk-path 2>/dev/null)" || die "The macOS SDK was not found. Install Xcode and run: xcode-select --install"
[ -d "$SDK" ] || die "macOS SDK path is invalid: $SDK"
if [ "$(echo "$SDK" | grep -c '/MacOSX')" -eq 0 ]; then die "Unexpected SDK: $SDK"; fi
echo "    Xcode $(/usr/bin/xcodebuild -version 2>/dev/null | head -1); SDK $SDK"
if ! /usr/bin/xcrun --sdk macosx metal --version >/dev/null 2>&1; then
    die "The Metal shader compiler is unavailable. Install Xcode (not only Command Line Tools), accept its license, and install the Metal Toolchain component (Xcode > Settings > Components, or run: xcodebuild -downloadComponent MetalToolchain)."
fi

# Pick a Python that can import capstone and lief; otherwise make a project-local venv and install them.
PYTHON="${MT8_PYTHON:-}"
if [ -z "$PYTHON" ]; then
    for candidate in /usr/bin/python3 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import capstone, lief' >/dev/null 2>&1; then
            PYTHON="$(command -v "$candidate")"
            break
        fi
    done
fi
if [ -z "$PYTHON" ]; then
    step 1 "Preparing Python dependencies (capstone, lief)"
    base_python="$(command -v /usr/bin/python3 || command -v python3 || true)"
    [ -n "$base_python" ] || die "Python 3 was not found. Install Xcode Command Line Tools or Python 3."
    [ -x "$ROOT/.venv/bin/python" ] || "$base_python" -m venv "$ROOT/.venv"
    if ! "$ROOT/.venv/bin/python" -c 'import capstone, lief' >/dev/null 2>&1; then
        "$ROOT/.venv/bin/python" -m pip install --quiet --disable-pip-version-check "capstone==5.0.6" "lief==0.16.6" \
            || die "Could not install capstone/lief into .venv. Check network access or set MT8_PYTHON to a Python that has them."
    fi
    PYTHON="$ROOT/.venv/bin/python"
fi
"$PYTHON" -c 'import capstone, lief' >/dev/null 2>&1 || die "Python $PYTHON cannot import capstone/lief (set MT8_PYTHON)."
echo "    Python $("$PYTHON" --version 2>&1) ($PYTHON)"

step 2 "Verifying your DOOM: The Dark Ages installation"
[ -d "$GAME" ] || die "Game folder not found: $GAME. Pass the folder containing DOOMTheDarkAges.exe."
EXE="$GAME/DOOMTheDarkAges.exe"
BINK="$GAME/bink2w64.dll"
[ -f "$EXE" ] || die "DOOMTheDarkAges.exe was not found in $GAME"
[ -f "$BINK" ] || die "bink2w64.dll was not found in $GAME"
actual="$(sha "$EXE")"
[ "$actual" = "$GAME_EXE_SHA" ] || die "Unsupported DOOMTheDarkAges.exe (SHA-256 $actual; expected $GAME_EXE_SHA). This profile is built for Steam build 27066359."
actual_bink="$(sha "$BINK")"
[ "$actual_bink" = "$BINK_SHA" ] || die "Unsupported bink2w64.dll (SHA-256 $actual_bink; expected $BINK_SHA)."
echo "    Game image verified: $EXE"
ln -sfn "$EXE" orig.exe
ln -sfn "$BINK" orig_bink2w64.dll
mkdir -p build/logs

step 3 "Translating the game executable and Bink video DLL"
if [ "${MT8_SKIP_TRANSLATE:-0}" = "1" ] && [ -f gen/tables.c ]; then
    echo "    Reusing existing generated code (MT8_SKIP_TRANSLATE=1)"
else
    rm -rf gen gen_bink2w64
    MT8_JOBS="$JOBS" /usr/bin/make -s gen PYTHON="$PYTHON" TRANSLATE="\"$PYTHON\" \"$ROOT/scripts/mt8_translate_wrapper.py\"" \
        > build/logs/translate.log 2>&1 || { tail -60 build/logs/translate.log >&2; die "Translation failed (see build/logs/translate.log)"; }
    grep -E '^(translated|UNSUPPORTED)' build/logs/translate.log | tail -4 || true
fi

step 4 "Preparing native engine-function overrides"
"$PYTHON" scripts/prepare_generated.py gen

step 5 "Compiling the native ARM64 runtime, game and Steam DRM payload"
PAYLOAD_READY=0
if [ -f payload.mk ] && [ -f PayloadAdopt.c ] && [ -f payload_lift/tables.c ] && [ -f build/payload_pe.dll ]; then
    PAYLOAD_READY=1
fi
if [ "$PAYLOAD_READY" = "0" ]; then
    # The Steam DRM entry stub maps a payload image from the game executable and transfers control to it.
    # A bootstrap link without the payload translation runs once to dump that image from the user's own copy;
    # it is then translated locally and linked into the final application.
    rm -rf payload_lift PayloadAdopt.c payload.mk build/payload_pe.dll build/steam-drm-payload.bin
    echo "    Building bootstrap runtime (first stage)..."
    if ! /usr/bin/make -s -j"$JOBS" PYTHON="$PYTHON" build > build/logs/build-bootstrap.log 2>&1; then
        tail -80 build/logs/build-bootstrap.log >&2
        die "Bootstrap compilation/link failed (see build/logs/build-bootstrap.log)"
    fi
    [ -x build/boot ] || die "The bootstrap executable build/boot was not produced."
    echo "    Dumping the Steam DRM payload image from your game installation..."
    "$PYTHON" scripts/dump_payload.py --project "$ROOT" --boot "$ROOT/build/boot" --game "$GAME" \
        --output "$ROOT/build/steam-drm-payload.bin" \
        || die "Steam DRM payload extraction failed. Make sure Steam is running and signed in, and the game has been launched once from Steam so the client authorizes it."
    "$PYTHON" scripts/prepare_payload.py --project "$ROOT" --dump "$ROOT/build/steam-drm-payload.bin" \
        --framework "$FW" --python "$PYTHON" --jobs "$JOBS" \
        || die "Steam DRM payload translation failed (see build/logs/payload-translate.log)"
    echo "    Linking final application with the translated Steam DRM payload..."
else
    echo "    Reusing locally generated Steam DRM payload translation (delete payload.mk for a clean rebuild)"
fi
if ! /usr/bin/make -s -j"$JOBS" PYTHON="$PYTHON" build > build/logs/build.log 2>&1; then
    tail -80 build/logs/build.log >&2
    die "Compilation/link failed (see build/logs/build.log)"
fi
[ -x build/boot ] || die "The linked executable build/boot was not produced."
/usr/bin/lipo -verify_arch arm64 build/boot || die "build/boot is not arm64."

step 6 "Generating the native Metal 4 shader library"
if [ -n "${MT8_GUEST_AOT_SOURCE:-}" ]; then
    "$PYTHON" scripts/build_shaders.py --framework "$FW" --capture-dir "${MT8_SHADER_CAPTURE_DIR:-build/shader-capture}" \
        --output-dir build/guest-aot --spirv-cross "$FW/tools/spirv_cross_metal4rt" --spirv-cross-rt "$FW/tools/spirv_cross_metal4rt" \
        --from-dir "$MT8_GUEST_AOT_SOURCE"
elif [ "${MT8_SKIP_SHADERS:-0}" = "1" ] && [ -f build/guest-aot/manifest.txt ]; then
    "$PYTHON" scripts/build_shaders.py --framework "$FW" --capture-dir "${MT8_SHADER_CAPTURE_DIR:-build/shader-capture}" \
        --output-dir build/guest-aot --spirv-cross "$FW/tools/spirv_cross_metal4rt" --spirv-cross-rt "$FW/tools/spirv_cross_metal4rt" \
        --from-dir build/guest-aot
else
    if [ -z "${MT8_SHADER_CAPTURE_DIR:-}" ]; then
        CAPTURE_DIR="$ROOT/build/shader-capture"
        if [ ! -d "$CAPTURE_DIR" ] || [ "$(find "$CAPTURE_DIR" -maxdepth 1 -name '*.spv' 2>/dev/null | wc -l | tr -d ' ')" -lt 100 ]; then
            step 6 "Capturing SPIR-V shaders from your game (runs a local Vulkan capture pass)"
            "$PYTHON" scripts/capture_shaders.py --framework "$FW" --game "$GAME" --output "$CAPTURE_DIR" --moltenvk "$ROOT/vendor/libMoltenVK.1.4.3.dylib" \
                || die "Shader capture failed; see build/logs/capture.log, build/logs/capture-summary.json and build/logs/capture-attempt-*-status.json"
        fi
    else
        CAPTURE_DIR="$MT8_SHADER_CAPTURE_DIR"
    fi
    "$PYTHON" scripts/build_shaders.py --framework "$FW" --capture-dir "$CAPTURE_DIR" --output-dir build/guest-aot \
        --spirv-cross "$FW/tools/spirv_cross_metal4rt" --spirv-cross-rt "$FW/tools/spirv_cross_metal4rt"
fi

step 7 "Packaging the native application bundle"
# Package only the runtime AOT artifacts, not the generated MSL/working files kept in build/guest-aot.
PKG_AOT="$ROOT/build/guest-aot-package"
rm -rf "$PKG_AOT"
mkdir -p "$PKG_AOT"
for f in manifest.txt guest_graphics.metallib guest_rt_manifest.txt guest_rt.metallib ssbo_writes.txt ssbo.txt aot_meta.json; do
    if [ -f "build/guest-aot/$f" ]; then cp "build/guest-aot/$f" "$PKG_AOT/$f"; fi
done
for f in manifest.txt guest_graphics.metallib guest_rt_manifest.txt guest_rt.metallib; do
    [ -s "$PKG_AOT/$f" ] || die "Guest AOT output is incomplete before packaging: missing $f"
done
if [ ! -s "$PKG_AOT/ssbo_writes.txt" ] && [ ! -s "$PKG_AOT/ssbo.txt" ]; then
    die "Guest AOT output has no SSBO write map before packaging"
fi
/usr/bin/make -s PYTHON="$PYTHON" package APP_FLAGS="--resource '$PKG_AOT=guest-aot' --version 1.4 --min-macos 26.0 --icon '$FW/tools/studio/icon.png'" \
    > build/logs/package.log 2>&1 || { tail -60 build/logs/package.log >&2; die "Packaging failed (see build/logs/package.log)"; }
APP="$ROOT/build/DOOM The Dark Ages.app"
[ -d "$APP" ] || die "Expected app bundle was not produced: $APP"
# The preserved checkpoint opts out of macOS Game Mode: on macOS 27 / M4 Pro its GPU power controller can drop
# the GPU to its lowest state and halve frame rate after ~20 s of fullscreen play.
/usr/bin/python3 - "$APP/Contents/Info.plist" <<'PY'
import plistlib, sys
p=sys.argv[1]
info=plistlib.load(open(p,'rb'))
info.update(LSApplicationCategoryType='public.app-category.games', LSSupportsGameMode=False, NSHighResolutionCapable=True, LSMinimumSystemVersion='26.0')
open(p,'wb').write(plistlib.dumps(info))
PY
DIAG_BUILD="$FW/win64/tools/controller_diagnostics/build.sh"
[ -x "$DIAG_BUILD" ] || die "Controller diagnostics build script is missing: $DIAG_BUILD"
echo "    Building bundled controller diagnostics helper..."
"$DIAG_BUILD" "$APP/Contents/Helpers" > build/logs/controller-diagnostics.log 2>&1 \
    || { tail -60 build/logs/controller-diagnostics.log >&2; die "Controller diagnostics helper build failed (see build/logs/controller-diagnostics.log)"; }
[ -d "$APP/Contents/Helpers/MacTech 8 Controller Diagnostics.app" ] || die "Controller diagnostics helper was not produced"
/usr/bin/codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || die "Ad-hoc signing failed"
/usr/bin/codesign --verify --deep --strict "$APP" || die "Application signature verification failed."
echo "    App bundle: $APP"
echo "    SHA-256: $(sha "$APP/Contents/MacOS/DoomTheDarkAges")"

step 8 "Done"
cat > build/conversion-summary.json <<EOF
{
  "app": "$APP",
  "game_exe": "$EXE",
  "game_sha256": "$GAME_EXE_SHA",
  "renderer_default": "native Metal 4",
  "vulkan_fallback": "MT8_RENDERER_MODE=historical or RT_GRAPHICS=kosmickrisp",
  "python": "$PYTHON",
  "guest_aot_manifest_sha256": "$(sha build/guest-aot/manifest.txt)",
  "controller_diagnostics": "$APP/Contents/Helpers/MacTech 8 Controller Diagnostics.app",
  "controller_diagnostics_binary_sha256": "$(sha "$APP/Contents/Helpers/MacTech 8 Controller Diagnostics.app/Contents/MacOS/ControllerDiagnostics")"
}
EOF
echo "Conversion complete: $APP"
