#!/data/data/com.termux/files/usr/bin/sh
# Run from Termux:Boot, not from inside Debian.
set -eu
termux-wake-lock
exec flock -n "$HOME/.reviewai-boot.lock" proot-distro login debian -- /bin/bash -lc \
  'cd /root/review-intelligence && exec .venv/bin/supervisord -n -c deploy/supervisord.conf'
