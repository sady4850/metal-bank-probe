#!/bin/sh
# Records one machine's full run in results/<name>/: the environment, then sweep, cases and phases (text and CSV).
# Usage: ./run.sh <name>   e.g. ./run.sh m1-pro-16c. Plug in, close other GPU work, and leave the machine idle.
set -eu
name=${1:?usage: ./run.sh <name>}
dir=results/$name
mkdir -p "$dir"
make -s probe
{
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (modified)')"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "sdk: $(xcrun --show-sdk-version 2>/dev/null || echo unknown)"
  echo "compiler: $(c++ --version | head -1)"
  echo "power: $(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
  echo "gpu cores: $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/ {print $2; exit}')"
  ./probe env
} > "$dir/env.txt"
rm -f "$dir/results.csv"
echo "device,mode,op,width,label,slowdown,least,most,ms,base_ms,model,iters,reps,simdgroups" > "$dir/results.csv"
for mode in sweep cases phases; do
  echo "== $mode"
  ./probe "$mode" --csv "$dir/results.csv" > "$dir/$mode.txt"
done
echo "done: $dir"
