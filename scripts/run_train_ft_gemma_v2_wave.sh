#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Clean-checkout launcher for ft-gemma-v2-wave (U-1 Asymmetric-Clip Dr. GRPO + U-2 DetReduce-TSD + LPI-14 LoRA).
# Supports `--dry-run` for $0 local command/config verification without GPU launch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DRY_RUN=0
NORM_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
  elif [[ "$1" == --* && "$1" != *=* && $# -ge 2 && "$2" != --* ]]; then
    NORM_ARGS+=("$1=$2")
    shift 2
  else
    NORM_ARGS+=("$1")
    shift
  fi
done

EXTRA_ARGS=()
HAS_SEED=0
HAS_REPORT_TO=0
for arg in ${NORM_ARGS[@]+"${NORM_ARGS[@]}"}; do
  case "${arg}" in
    --seed|--seed=*) HAS_SEED=1 ;;
    --report_to|--report_to=*) HAS_REPORT_TO=1 ;;
  esac
done
if [[ "${HAS_SEED}" -eq 0 ]]; then
  EXTRA_ARGS+=(--seed="${SEED:-42}")
fi
if [[ "${HAS_REPORT_TO}" -eq 0 ]]; then
  EXTRA_ARGS+=(--report_to=none)
fi

CMD=(
  env PYTHONDONTWRITEBYTECODE=1
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  torchrun --nproc_per_node="${NPROC_PER_NODE:-1}"
  scripts/training/grpo/offline.py configs/orthtriad_ft_gemma_v2_wave.yaml
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} ${NORM_ARGS[@]+"${NORM_ARGS[@]}"}
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf 'DRY_RUN_CMD:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/data/build_orthtriad_dataset.py
exec "${CMD[@]}"
