#!/bin/bash
# Run a bench command headless inside WSL: bash bench/wsl.sh survey --scenes 25
source "$HOME/procthor-env/bin/activate"
cd "$(dirname "$0")/.."
exec xvfb-run -n $((100 + $$ % 20000)) -s "-screen 0 1280x720x24 +extension GLX" python -u bench/run.py "$@"
