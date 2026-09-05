#!/usr/bin/env bash
set -euo pipefail

APP_PACKAGE="${1:-space.monroe.paperfoldprobe}"
LOG_LINES="${2:-120}"
OUTPUT_FILE="${3:-}"

if ! command -v adb >/dev/null 2>&1; then
  echo "adb not found in PATH. Install Android SDK platform-tools first."
  exit 1
fi

if ! adb get-state >/dev/null 2>&1; then
  echo "No adb-connected device detected. Connect a phone and enable USB debugging."
  exit 1
fi

if [[ -n "${OUTPUT_FILE}" ]]; then
  exec > >(tee "${OUTPUT_FILE}") 2>&1
fi

echo "=== Fold6 diagnostic snapshot ==="
echo "Package: ${APP_PACKAGE}"
echo

echo "=== adb devices ==="
adb devices -l
echo

echo "=== device build info ==="
adb shell getprop ro.product.model
adb shell getprop ro.build.version.release
adb shell getprop ro.build.version.sdk
adb shell getprop ro.build.id
echo

echo "=== running process ==="
adb shell "pidof -s ${APP_PACKAGE} || true"
echo

echo "=== hinge sensor visibility (raw, from sensorservice) ==="
adb shell "dumpsys sensorservice | grep -i \"hinge\" | head -n 80" || true
echo

echo "=== folding/window related system clues ==="
adb shell "dumpsys window | grep -i -E \"fold|hinge|separat|orientation|layout|window\" | head -n 120" || true
echo

echo "=== recent app + fold-related logs ==="
adb logcat -d -v time \
  | grep -Ei "${APP_PACKAGE}|fold|hinge|TYPE_HINGE_ANGLE|windowlayoutinfo|WindowInfoTracker|FoldingFeature" \
  | tail -n "${LOG_LINES}" || true
echo

echo "=== end of snapshot ==="
