#!/bin/bash
# Package the converter app into a distributable DMG with documentation and checksum.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DIST="$HERE/dist"
APP="$DIST/Mac Tech 8 Converter.app"
[ -d "$APP" ] || { echo "error: build the converter app first: $HERE/build_converter.sh" >&2; exit 1; }
STAGE="$DIST/dmg-staging"
VERSION="${1:-1.4.1}"
rm -rf "$STAGE"
mkdir -p "$STAGE"
ditto "$APP" "$STAGE/Mac Tech 8 Converter.app"
for file in README.txt INSTALL.txt RELEASE_NOTES.md REQUIREMENTS.txt LIMITATIONS.txt; do
    [ -f "$HERE/$file" ] && cp "$HERE/$file" "$STAGE/"
done
[ -f "$HERE/THIRD_PARTY_NOTICES.txt" ] && cp "$HERE/THIRD_PARTY_NOTICES.txt" "$STAGE/"
[ -f "$HERE/../docs/native-metal4.md" ] && cp "$HERE/../docs/native-metal4.md" "$STAGE/"
DMG="$DIST/MacTech8Converter-$VERSION-arm64.dmg"
rm -f "$DMG"
hdiutil create -volname "Mac Tech 8 Converter" -srcfolder "$STAGE" -ov -format UDZO -fs HFS+ "$DMG" >/dev/null
(cd "$DIST" && shasum -a 256 "MacTech8Converter-$VERSION-arm64.dmg" > "MacTech8Converter-$VERSION-arm64.dmg.sha256")
echo "DMG: $DMG"
cat "$DMG.sha256"
