#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch and verify the Gemma-4-31B Offline-GRPO training split with zero train-eval leakage."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from orthtriad_eval_core import verify_zero_train_eval_leakage  # noqa: E402

DEFAULT_REPO = "ahrazzle/gemma-4-31b-orthtriad-offline-grpo-dataset"
DEFAULT_OUT = Path("data/gemma4_offline_grpo_train_t2t3_aug.jsonl")


def _verify_sha256sums(root: Path) -> None:
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        raise RuntimeError(f"missing SHA256SUMS in {root}")
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        expected, rel = ln.strip().split(None, 1)
        rel = rel.lstrip("*")
        actual = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"SHA256 mismatch for {rel}: expected={expected} actual={actual}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize verified Gemma-4 Offline-GRPO training dataset.")
    parser.add_argument("--dataset-repo", default=DEFAULT_REPO)
    parser.add_argument("--revision", default="2c8e8130ea5ea0c508cde8be83b949e5bfce39d7")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps({"mode": "DRY_RUN", "dataset_repo": args.dataset_repo, "revision": args.revision, "output": str(args.output)}, indent=2))
        return 0

    from huggingface_hub import snapshot_download

    ds_dir = Path(snapshot_download(repo_id=args.dataset_repo, repo_type="dataset", revision=args.revision))
    _verify_sha256sums(ds_dir)
    train_src = ds_dir / "offline_grpo_train.jsonl"
    eval_src = ds_dir / "offline_grpo_eval.jsonl"
    train_rows = [json.loads(ln) for ln in train_src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_rows = [json.loads(ln) for ln in eval_src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    proof = verify_zero_train_eval_leakage(train_rows, eval_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(train_src, args.output)
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "leakage_proof": proof}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
