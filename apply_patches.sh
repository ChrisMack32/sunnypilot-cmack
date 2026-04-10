#!/usr/bin/env bash
# Apply opendbc patches for Kia Sportage Non-SCC support
# This copies modified opendbc files over the submodule originals

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd )"
PATCHES_DIR="$DIR/patches/opendbc"
TARGET_DIR="$DIR/opendbc_repo/opendbc"

if [ -d "$PATCHES_DIR" ] && [ -d "$TARGET_DIR" ]; then
  cp "$PATCHES_DIR/car/hyundai/values.py" "$TARGET_DIR/car/hyundai/values.py"
  cp "$PATCHES_DIR/car/hyundai/interface.py" "$TARGET_DIR/car/hyundai/interface.py"
  cp "$PATCHES_DIR/car/hyundai/carstate.py" "$TARGET_DIR/car/hyundai/carstate.py"
  cp "$PATCHES_DIR/sunnypilot/car/hyundai/fingerprints_ext.py" "$TARGET_DIR/sunnypilot/car/hyundai/fingerprints_ext.py"
  cp "$PATCHES_DIR/sunnypilot/car/hyundai/mads.py" "$TARGET_DIR/sunnypilot/car/hyundai/mads.py"
  cp "$PATCHES_DIR/sunnypilot/car/car_list.json" "$TARGET_DIR/sunnypilot/car/car_list.json"
fi
