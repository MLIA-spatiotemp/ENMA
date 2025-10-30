#!/usr/bin/env bash

# Minimal launcher for ENMA autoregressive training.
# Example: ./scripts/main.sh data=rayleigh_benard model=enma

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <hydra overrides ...>"
  exit 1
fi

: "${NUM_GPUS:=1}"
: "${PYTHON_BIN:=python}"

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  torchrun --standalone --nproc_per_node="${NUM_GPUS}" "${PYTHON_BIN}" main.py "$@"
else
  "${PYTHON_BIN}" main.py "$@"
fi
