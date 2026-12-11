#!/usr/bin/env bash
# Build and ad-hoc sign native macOS iPhone8.app (AArch64 user-mode interpreter + iPhone 8 15G77 runtime).
set -euo pipefail

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="${1:-$REPO/build/dist/iPhone8.app}"
case "$OUTPUT" in
    /*) ;;
    *) OUTPUT="$PWD/$OUTPUT" ;;
esac

SDK_PATH="$(xcrun --show-sdk-path)"
STATIC_LIB="$REPO/target/macos/release/libdarwin64.a"

echo "==> Building darwin64 static library (a64cpu + iPhone 8 Darwin64 runtime)"
MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --lib \
    --manifest-path "$REPO/crates/darwin64/Cargo.toml" \
    --target-dir "$REPO/target/macos"

[ -f "$STATIC_LIB" ] || { echo "error: missing $STATIC_LIB" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

STAGE="$WORK/iPhone8.app"
mkdir -p "$STAGE/Contents/MacOS" "$STAGE/Contents/Resources"

echo "==> Compiling native arm64-apple-ios11.0 guest binary (iphone8_ui)"
env -u SDKROOT -u MACOSX_DEPLOYMENT_TARGET \
    xcrun clang -target arm64-apple-ios11.0 -isysroot /var/empty -O2 -ffreestanding -fno-stack-protector -c \
    "$REPO/guest/iphone8_ui.c" -o "$WORK/iphone8_ui.o"
env -u SDKROOT -u MACOSX_DEPLOYMENT_TARGET \
    xcrun ld -arch arm64 -static -ios_version_min 11.0 -e __start \
    "$WORK/iphone8_ui.o" -o "$STAGE/Contents/Resources/iphone8_ui"

cp "$REPO/macos/Info.plist" "$STAGE/Contents/Info.plist"
printf 'APPL????' > "$STAGE/Contents/PkgInfo"

echo "==> Compiling iPhone8.app macOS executable"
MACOSX_DEPLOYMENT_TARGET=13.0 swiftc -O \
    -target arm64-apple-macosx13.0 \
    -sdk "$SDK_PATH" \
    -import-objc-header "$REPO/macos/Bridge.h" \
    "$REPO"/macos/Sources/*.swift \
    "$STATIC_LIB" \
    -framework AppKit \
    -framework SwiftUI \
    -framework IOKit \
    -framework Security \
    -liconv \
    -o "$STAGE/Contents/MacOS/iPhone8"

mkdir -p "$(dirname "$OUTPUT")"
rm -rf "$OUTPUT"
mv "$STAGE" "$OUTPUT"

echo "==> Ad-hoc signing $OUTPUT"
/usr/bin/codesign --force --deep --sign - "$OUTPUT"
/usr/bin/codesign --verify --deep --strict "$OUTPUT"
echo "Built $OUTPUT"
