#!/bin/bash
# Build the native macOS converter application and stage its embedded framework resources.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
CONVERTER_VERSION="1.4.1"
CONVERTER_BUILD="6"
DIST="$HERE/dist"
APP="$DIST/Mac Tech 8 Converter.app"
CONTENTS="$APP/Contents"
rm -rf "$APP"
mkdir -p "$CONTENTS/MacOS" "$CONTENTS/Resources"

echo "==> Compiling converter Swift application"
/usr/bin/xcrun swiftc -parse-as-library -O -swift-version 5 \
    -framework SwiftUI -framework AppKit -framework CryptoKit \
    "$HERE/MacTech8Converter.swift" -o "$CONTENTS/MacOS/MacTech8Converter"

echo "==> Staging embedded framework resources"
FW="$CONTENTS/Resources/framework"
mkdir -p "$FW/third_party"
cp -R "$REPO/win64" "$FW/win64"
cp -R "$REPO/host" "$FW/host"
cp -R "$REPO/kosmickrisp" "$FW/kosmickrisp"
cp -R "$REPO/dxmt" "$FW/dxmt"
cp -R "$REPO/tools" "$FW/tools"
cp -R "$REPO/third_party/vulkan" "$FW/third_party/vulkan"
cp -R "$REPO/profiles" "$FW/profiles"
cp "$REPO/LICENSE" "$FW/LICENSE"
mkdir -p "$FW/docs"
cp "$REPO/docs/native-metal4.md" "$FW/docs/native-metal4.md"
# Do not ship git metadata, caches, build products or heavy unused third-party trees.
find "$FW" -name '.DS_Store' -delete
find "$FW" -name '__pycache__' -type d -prune -exec rm -rf {} +
rm -rf "$FW/third_party/dxvk" "$FW/third_party/ffmpeg" "$FW/third_party/dxmt" "$FW/third_party/dxbc-spirv" \
       "$FW/third_party/spirv-cross" "$FW/third_party/imgui" "$FW/third_party/mimalloc"
chmod +x "$FW/tools/spirv_cross_metal4rt" "$FW/profiles/doom-the-dark-ages/scripts/"*.sh "$FW/profiles/doom-the-dark-ages/scripts/"*.py

echo "==> Writing embedded framework version manifest"
/usr/bin/python3 "$HERE/make_framework_manifest.py" --framework "$FW" --repo "$REPO" \
    --converter-version "$CONVERTER_VERSION" --converter-build "$CONVERTER_BUILD"

echo "==> Writing Info.plist and icon"
/usr/bin/python3 - "$CONTENTS" "$REPO/tools/studio/icon.png" "$CONVERTER_VERSION" "$CONVERTER_BUILD" <<'PY'
import os, plistlib, subprocess, sys, tempfile
contents, icon_png, converter_version, converter_build = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
info = {
    "CFBundleName": "Mac Tech 8 Converter",
    "CFBundleDisplayName": "Mac Tech 8 Converter",
    "CFBundleIdentifier": "org.mactech8.converter",
    "CFBundleExecutable": "MacTech8Converter",
    "CFBundlePackageType": "APPL",
    "CFBundleShortVersionString": converter_version,
    "CFBundleVersion": converter_build,
    "LSMinimumSystemVersion": "26.0",
    "LSApplicationCategoryType": "public.app-category.games",
    "NSHighResolutionCapable": True,
    "NSPrincipalClass": "NSApplication",
    "NSDocumentsFolderUsageDescription": "The converter reads your game installation and writes the converted app to its work folder.",
    "NSDesktopFolderUsageDescription": "Choose where to keep your converted app if you select a folder on the Desktop.",
    "NSDownloadsFolderUsageDescription": "Choose the game folder if it is in Downloads.",
}
if os.path.isfile(icon_png):
    with tempfile.TemporaryDirectory() as folder:
        iconset = os.path.join(folder, "AppIcon.iconset")
        os.makedirs(iconset)
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                name = "icon_%dx%d%s.png" % (size, size, "@2x" if scale == 2 else "")
                pixels = str(size * scale)
                subprocess.run(["sips", "-z", pixels, pixels, icon_png, "--out", os.path.join(iconset, name)],
                               check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        icns = os.path.join(contents, "Resources", "AppIcon.icns")
        made = subprocess.run(["iconutil", "-c", "icns", iconset, "-o", icns],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if made.returncode != 0:
            made = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.dirname(icon_png)), "png_to_icns.py"), icns, iconset])
        if made.returncode == 0:
            info["CFBundleIconFile"] = "AppIcon"
with open(os.path.join(contents, "Info.plist"), "wb") as f:
    plistlib.dump(info, f)
PY

echo "==> Signing (ad hoc; no Developer ID / notarization configured)"
/usr/bin/codesign --force --deep --sign - "$APP"
/usr/bin/codesign --verify --deep --strict "$APP"
echo "Built: $APP"
du -sh "$APP"
