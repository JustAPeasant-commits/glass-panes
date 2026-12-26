#!/usr/bin/env bash
# Build the JVM gesture bench from the app's pure gesture sources and replay a recording.
# Usage: run.sh <recording.json> [sensitivity]   (needs kotlinc on PATH, JDK 17+)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../../app/src/main/java/com/nimrod/mirrorkiosk"
out="$here/build"; mkdir -p "$out"
kotlinc "$src/SwipeLogic.kt" "$src/SwipeReplay.kt" "$src/MotionFeatures.kt" "$here/Bench.kt" -include-runtime -d "$out/bench.jar" 2>/dev/null
java -cp "$out/bench.jar" com.nimrod.mirrorkiosk.BenchKt "$@"
