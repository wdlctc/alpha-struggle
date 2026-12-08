#!/usr/bin/env bash
# Native macOS launcher for AlphaStruggle Steam Twilight Struggle Control Bridge
# Starts/reuses Shadow Engine (:8771, native macOS C++20 ts_engine + PyTorch) and
# Steam Vision/Actuation HUD (:8770, Quartz CGWindow capture + AppKit AutoFocus + PyAutoGUI).
#
# Usage:
#   bash scripts/start_steam_passplay_mac.sh
#   CHECKPOINT=runs/h100_v2/latest.pt bash scripts/start_steam_passplay_mac.sh
#   CHECKPOINT=hf:e9_20b_1636 bash scripts/start_steam_passplay_mac.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
CHECKPOINT="${CHECKPOINT:-hf:e81_b6_1573}"
ENGINE_PORT="${ENGINE_PORT:-8771}"
HUD_PORT="${HUD_PORT:-8770}"
DEVICE="${DEVICE:-cpu}"
ENGINE_URL="http://127.0.0.1:${ENGINE_PORT}"
HUD_URL="http://127.0.0.1:${HUD_PORT}"
LOG_DIR="${REPO_DIR}/cache/logs"
mkdir -p "${LOG_DIR}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[start_steam_mac] ERROR: Python venv not found at ${PYTHON_BIN}"
  echo "  Create it with: uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev,vision]'"
  exit 1
fi

# 0. Check macOS Screen Recording & Accessibility permissions + Steam window
"${PYTHON_BIN}" - <<'PY'
import json
from alpha_struggle.steam_bridge.window_io import check_os_permissions, find_twilight_window

perms = check_os_permissions()
win = find_twilight_window()
print(f"[start_steam_mac] Permissions: ScreenRecording={perms['screen_capture_ok']} Accessibility={perms['accessibility_ok']}")
if win:
    print(f"[start_steam_mac] Detected Steam window: {win.title} client={win.width}x{win.height} at ({win.x},{win.y}) pid={win.pid} hwnd={win.hwnd} tb={win.title_bar_height}px")
else:
    print("[start_steam_mac] Twilight Struggle window not currently detected (open Steam Twilight Struggle in windowed mode).")
for msg in perms.get("instructions", []):
    print(f"[start_steam_mac] ACTION NEEDED: {msg}")
PY

# 1. Stop any previous steam_passplay.py instance
pkill -f "scripts/steam_passplay\.py" 2>/dev/null || true
sleep 0.3

# 2. Start or reuse Shadow Engine RPC server (:8771)
if curl -fsS --max-time 2 "${ENGINE_URL}/health" >/dev/null 2>&1; then
  echo "[start_steam_mac] Reusing running Shadow Engine at ${ENGINE_URL}"
else
  echo "[start_steam_mac] Starting native macOS Shadow Engine (${CHECKPOINT}) on ${ENGINE_URL} (device=${DEVICE}) ..."
  nohup "${PYTHON_BIN}" "${REPO_DIR}/scripts/shadow_engine_server.py" \
    --checkpoint "${CHECKPOINT}" \
    --host 127.0.0.1 \
    --port "${ENGINE_PORT}" \
    --device "${DEVICE}" \
    >"${LOG_DIR}/shadow_engine.log" 2>&1 &
  ENGINE_PID=$!

  ENGINE_UP=0
  for _ in $(seq 1 30); do
    sleep 1
    if curl -fsS --max-time 2 "${ENGINE_URL}/health" >/dev/null 2>&1; then
      ENGINE_UP=1
      break
    fi
    if ! kill -0 "${ENGINE_PID}" 2>/dev/null; then
      echo "[start_steam_mac] ERROR: Shadow Engine exited early. Log:"
      cat "${LOG_DIR}/shadow_engine.log"
      exit 1
    fi
  done
  if [[ "${ENGINE_UP}" -ne 1 ]]; then
    echo "[start_steam_mac] ERROR: Shadow Engine did not become ready on ${ENGINE_URL}. Log:"
    cat "${LOG_DIR}/shadow_engine.log"
    exit 1
  fi
  echo "[start_steam_mac] Shadow Engine ready (PID ${ENGINE_PID})"
fi

# 3. Launch Steam Pass & Play Vision Driver (:8770)
echo "[start_steam_mac] Launching HUD at ${HUD_URL} (Quartz CGWindow + AppKit AutoFocus enabled)..."
echo "[start_steam_mac] Next — run an autopilot in another terminal:"
echo "  US vs Steam AI : ${PYTHON_BIN} scripts/play_vs_steam_ai.py --hud-url ${HUD_URL} --engine-url ${ENGINE_URL} --max-steps 800"
echo "  Pass & Play AI : ${PYTHON_BIN} scripts/auto_play_steam.py --url ${HUD_URL} --max-actions 300 --step-delay 0.5"
echo "  Mid-game Import: ${PYTHON_BIN} scripts/import_steam_state.py --hud-url ${HUD_URL} --engine-url ${ENGINE_URL}"

if [[ "${NO_OPEN_BROWSER:-0}" != "1" ]]; then
  (sleep 1.2 && open "${HUD_URL}" >/dev/null 2>&1 || true) &
fi

exec "${PYTHON_BIN}" "${REPO_DIR}/scripts/steam_passplay.py" \
  --engine-url "${ENGINE_URL}" \
  --host 127.0.0.1 \
  --port "${HUD_PORT}"
