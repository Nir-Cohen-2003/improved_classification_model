#!/usr/bin/env bash
set -euo pipefail

cd /home/analytit_admin/dev/tidy_amphetamines

# Abort early if pixi is not available; avoids silent no-ops later.
command -v pixi >/dev/null || { echo "pixi not found in PATH"; exit 1; }

for i in $(seq 1 10); do
  echo "[run $i/10] pixi run train"
  pixi run train
done