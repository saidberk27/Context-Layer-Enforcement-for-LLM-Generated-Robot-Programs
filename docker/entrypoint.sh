#!/bin/sh
# HEADLESS=1 ise sanal ekran (Xvfb) + VNC sunucusu baslatir; aksi halde mevcut DISPLAY'i (WSLg) kullanir.
set -e

if [ "${HEADLESS:-0}" = "1" ]; then
    export DISPLAY=:99
    Xvfb "$DISPLAY" -screen 0 "${XVFB_RES:-1280x720x24}" +extension GLX +render -noreset >/tmp/xvfb.log 2>&1 &
    i=0
    while [ ! -e /tmp/.X11-unix/X99 ] && [ "$i" -lt 100 ]; do
        i=$((i + 1))
        sleep 0.1
    done
    x11vnc -display "$DISPLAY" -forever -shared -nopw -quiet -rfbport 5900 >/tmp/x11vnc.log 2>&1 &
    echo "Headless mod: sanal ekran $DISPLAY, VNC localhost:5900"
fi

exec "$@"
