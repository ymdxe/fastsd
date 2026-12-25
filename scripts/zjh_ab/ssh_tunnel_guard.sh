#!/usr/bin/env bash
# Keep one SSH local-forward alive and reconnect after an unplanned disconnect.
set -u

HOST="${1:?host is required}"
LOCAL_PORT="${2:?local port is required}"
REMOTE_PORT="${3:?remote port is required}"
RECONNECT_DELAY="${4:-2}"
BIND_ADDRESS="${5:-127.0.0.1}"
JUMP_HOST="${6:-}"
FORWARD_FLAG=-L
if [[ "${7:-local}" == reverse ]]; then
  FORWARD_FLAG=-R
fi
SSH_CONFIG_FILE="${SSH_CONFIG_FILE:-$HOME/.local/share/fastsd-console/ssh-config}"
SSH_CONFIG=()
[[ -r "$SSH_CONFIG_FILE" ]] && SSH_CONFIG=(-F "$SSH_CONFIG_FILE")
ROUTE=()
if [[ "$JUMP_HOST" == none ]]; then
  ROUTE=(-o ProxyCommand=none -o ProxyJump=none)
elif [[ -n "$JUMP_HOST" ]]; then
  ROUTE=(-J "$JUMP_HOST")
fi

trap 'exit 143' INT TERM HUP
while :; do
  ssh -N -T \
    "${SSH_CONFIG[@]}" \
    "${ROUTE[@]}" \
    -o ControlMaster=no -o ControlPath=none \
    -o ExitOnForwardFailure=yes \
    -o TCPKeepAlive=yes \
    -o ServerAliveInterval=15 \
    -o ServerAliveCountMax=3 \
    -o ConnectTimeout=20 \
    -o BatchMode=yes \
    "$FORWARD_FLAG" "${BIND_ADDRESS}:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
    "$HOST" || true
  sleep "$RECONNECT_DELAY"
done
