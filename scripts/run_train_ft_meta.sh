#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Clean-checkout entrypoint: materializes pinned HF training split before launching HALO offline GRPO.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -n "${LOCAL_DATASET_DIR:-}" ]]; then
  PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/data/export_ft_meta.py --local-dataset-dir "${LOCAL_DATASET_DIR}" --force
else
  PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/data/export_ft_meta.py --force
fi

NORM_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == --* && "$1" != *=* && $# -ge 2 && "$2" != --* ]]; then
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

exec env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  torchrun --nproc_per_node="${NPROC_PER_NODE:-1}" \
  scripts/training/grpo/offline.py configs/orthtriad_ft_meta.yaml \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} ${NORM_ARGS[@]+"${NORM_ARGS[@]}"}
