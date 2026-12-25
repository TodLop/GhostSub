#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT_DIR/build/GhostSub.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
RES_DIR="$APP_DIR/Contents/Resources"
BIN_PATH="$MACOS_DIR/GhostSub"

mkdir -p "$MACOS_DIR" "$RES_DIR"
cp "$ROOT_DIR/macos/Info.plist" "$APP_DIR/Contents/Info.plist"
if [ -f "$ROOT_DIR/macos/AppIcon.icns" ]; then
  cp "$ROOT_DIR/macos/AppIcon.icns" "$RES_DIR/AppIcon.icns"
fi

echo "Compiling GhostSub (Swift 6, arm64)..."
swiftc \
  -O \
  -parse-as-library \
  -target arm64-apple-macosx15.0 \
  -framework AppKit \
  -framework CoreAudio \
  -framework Accelerate \
  -framework Foundation \
  "$ROOT_DIR"/macos/Sources/*.swift \
  -o "$BIN_PATH"

echo "Ad-hoc signing $APP_DIR..."
codesign --force --deep --sign - "$APP_DIR"

echo "Built: $APP_DIR"
