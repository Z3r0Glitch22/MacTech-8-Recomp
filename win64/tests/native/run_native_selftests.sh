#!/bin/sh
# GPU selftests for the native Metal 4 renderer modules under win64/runtime/native.
# No game files or guest AOT shader captures are needed; the AOT branch of the renderer
# test is skipped unless MT8_NR_AOT_DIR is set.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="$HERE/../../runtime"
BUILD="${TMPDIR:-/tmp}/recomp_native_selftests_$$"
mkdir -p "$BUILD"
trap 'rm -rf "$BUILD"' EXIT

CLANG="xcrun --sdk macosx clang"
NATIVE_INCLUDES="-I$RUNTIME/native/renderer -I$RUNTIME/native"

echo "== native Metal 4 foundation selftest =="
$CLANG -fobjc-arc -O2 $NATIVE_INCLUDES \
    "$HERE/native_metal4_selftest.m" "$RUNTIME/native/MT8NativeMetal4.m" \
    -framework Foundation -framework Metal -framework QuartzCore \
    -o "$BUILD/native_metal4_selftest"
"$BUILD/native_metal4_selftest"

echo "== native renderer selftest =="
$CLANG -fobjc-arc -fmodules -O2 $NATIVE_INCLUDES \
    "$HERE/native_renderer_selftest.m" \
    "$RUNTIME/native/renderer/MT8NativeRenderer.m" \
    "$RUNTIME/native/renderer/MT8NativeEngineBridge.m" \
    "$RUNTIME/native/renderer/MT8NativeRT.m" \
    "$RUNTIME/native/MT8NativeMetal4.m" \
    -framework Foundation -framework Metal -framework MetalFX -framework QuartzCore \
    -o "$BUILD/native_renderer_selftest"
( unset MT8_NR_AOT_DIR MT8_NR_CAPTURE_DIR; "$BUILD/native_renderer_selftest" )

echo "== native ray tracing selftest =="
$CLANG -fobjc-arc -O2 -Wall -Wextra -Wno-unused-parameter $NATIVE_INCLUDES \
    "$HERE/native_rt_selftest.m" "$RUNTIME/native/renderer/MT8NativeRT.m" \
    -framework Foundation -framework Metal -framework QuartzCore \
    -o "$BUILD/native_rt_selftest"
"$BUILD/native_rt_selftest"

echo "== native platform selftest =="
$CLANG -fobjc-arc -O2 -Wall -Wextra -Wno-unused-parameter -Wno-unguarded-availability-new $NATIVE_INCLUDES \
    "$HERE/native_platform_selftest.m" "$RUNTIME/native/renderer/MT8NativePlatform.m" \
    -framework Foundation -framework Metal -framework MetalFX -framework QuartzCore -framework CoreGraphics \
    -o "$BUILD/native_platform_selftest"
"$BUILD/native_platform_selftest"

echo "== native RT engine bridge selftest =="
$CLANG -fobjc-arc -O2 -Wall -Wextra -Wno-unused-parameter $NATIVE_INCLUDES \
    "$HERE/native_rt_engine_selftest.m" \
    "$RUNTIME/native/renderer/MT8NativeRTEngine.m" \
    "$RUNTIME/native/renderer/MT8NativeRT.m" \
    -framework Foundation -framework Metal -framework QuartzCore \
    -o "$BUILD/native_rt_engine_selftest"
"$BUILD/native_rt_engine_selftest"

echo "all native selftests completed"
