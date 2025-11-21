#!/usr/bin/env bash
set -e

# Run inside WSL/Ubuntu. Installs ArduPilot SITL prerequisites and fetches the repo.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AP_DIR="${ROOT_DIR}/sim/ardupilot/ardupilot"

echo "[setup_sitl] Using root: ${ROOT_DIR}"

if [ ! -d "${AP_DIR}/.git" ]; then
  echo "[setup_sitl] Cloning ArduPilot..."
  git clone --depth=1 --recurse-submodules https://github.com/ArduPilot/ardupilot.git "${AP_DIR}"
else
  echo "[setup_sitl] Updating existing clone..."
  git -C "${AP_DIR}" pull --ff-only || true
  git -C "${AP_DIR}" submodule update --init --recursive
fi

echo "[setup_sitl] Installing Ubuntu prerequisites (this may take a few minutes)..."
cd "${AP_DIR}"
./Tools/environment_install/install-prereqs-ubuntu.sh -y

echo "[setup_sitl] ArduPilot setup complete."
