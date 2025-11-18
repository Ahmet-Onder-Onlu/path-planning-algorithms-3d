#!/usr/bin/env bash
set -e

# Simple ArduCopter SITL launcher. Assumes setup_sitl.sh completed.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AP_DIR="${ROOT_DIR}/sim/ardupilot/ardupilot"

if [ ! -d "${AP_DIR}" ]; then
  echo "ArduPilot repo not found at ${AP_DIR}. Run sim/ardupilot/setup_sitl.sh first."
  exit 1
fi

cd "${AP_DIR}"
python3 Tools/autotest/sim_vehicle.py -v ArduCopter --console --map --out=udp:0.0.0.0:14550 "$@"
