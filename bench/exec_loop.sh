#!/bin/bash
# Runs a scene's programs while generation is still going on: bash bench/exec_loop.sh <scene>
cd "$(dirname "$0")/.."
while true; do
  last=0; grep -q "^GEN test" bench/logs/gen_test.log && last=1
  bash bench/wsl.sh exec --split test --scene "$1"
  [ $last = 1 ] && break
  sleep 3
done
echo LOOP_DONE
