#!/bin/bash
set -eu

if [ "$(id -u)" = 0 ]; then
    echo "Run ./install.sh as your regular user, without sudo." >&2
    exit 1
fi

cd "$(dirname "$0")"
for tool in python3 nvidia-smi screen systemctl systemd-run; do
    command -v "$tool" > /dev/null || { echo "Missing $tool" >&2; exit 1; }
done

link_file() {
    if [ ! "$1" -ef "$2" ]; then
        ln -sT "$1" "$2"
    fi
}

mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user"
config="${XDG_CONFIG_HOME:-$HOME/.config}/schedule/config.toml"
if [ ! -e "$config" ]; then
    install -D -m 600 config.example.toml "$config"
fi
link_file "$PWD/scheduler.py" "$HOME/.local/bin/schedule"
link_file "$PWD/schedule.service" "$HOME/.config/systemd/user/schedule.service"
systemctl --user daemon-reload
systemctl --user enable schedule.service
systemctl --user restart schedule.service
systemctl --user is-active schedule.service

if [ "${1:-}" = "--linger" ]; then
    loginctl enable-linger "$(id -un)"
fi
