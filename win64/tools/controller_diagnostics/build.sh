#!/bin/bash
# Build the standalone Mac Tech 8 Controller Diagnostics app from the shared controller_haptics source.
# Usage: build.sh [output-directory]   (builds "<output>/MacTech 8 Controller Diagnostics.app")
set -euo pipefail
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
HERE="$(cd "$(dirname "$0")" && pwd)"
FW="$(cd "$HERE/../../.." && pwd)"
OUT="${1:-$HERE/build}"
APP="$OUT/MacTech 8 Controller Diagnostics.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
/usr/bin/xcrun --sdk macosx clang -fobjc-arc -O2 -arch arm64 -mmacosx-version-min=26.0 \
    -I"$FW/win64/runtime" \
    "$HERE/ControllerDiagnostics.m" "$FW/win64/runtime/controller_haptics.m" \
    -framework Foundation -framework AppKit -framework GameController -framework CoreHaptics \
    -framework IOKit -framework CoreFoundation \
    -o "$APP/Contents/MacOS/ControllerDiagnostics"
cp "$HERE/Info.plist" "$APP/Contents/Info.plist"
/usr/bin/codesign --force --deep --sign - "$APP" >/dev/null
/usr/bin/codesign --verify --deep --strict "$APP"
echo "$APP"
