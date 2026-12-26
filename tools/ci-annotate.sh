#!/usr/bin/env bash
# Prints the first errors and failed test checks from the given log files as
# GitHub error annotations. Annotations can be read through the public API
# and the gh CLI without repository admin rights, unlike job logs. GitHub
# shows at most 10 error annotations per step, so each log contributes a few
# lines of each kind.
set -u

emit() {
  local title=$1 line=$2
  line=${line//'%'/'%25'}
  line=${line//$'\r'/}
  echo "::error title=${title}::${line:0:900}"
}

for log in "$@"; do
  [ -f "$log" ] || continue
  name=$(basename "$log")
  # Compiler, build and interpreter errors.
  grep -E ' error[: ]|fatal error|CMake Error|undefined reference|Traceback|Error: ' "$log" | head -n 4 |
    while IFS= read -r line; do emit "$name" "$line"; done
  # Failed tests and their assertions (unittest, pytest, CTest, GoogleTest).
  grep -E '^(FAIL|ERROR): |AssertionError|^FAILED|\((Failed|Timeout)\)|: Failure$|Which is:|Expected' "$log" | head -n 4 |
    while IFS= read -r line; do emit "$name" "$line"; done
done
exit 0
