#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch and verify the Gemma-4-31B Offline-GRPO training split with zero train-eval leakage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from orthtriad_eval_core import materialize_hf_dataset_split  # noqa: E402

DEFAULT_REPO = "ahrazzle/gemma-4-31b-orthtriad-offline-grpo-dataset"
DEFAULT_REVISION = "275894146cfce7e0020f6419c00c4883b9502cf0"
DEFAULT_OUT = Path("data/gemma4_offline_grpo_train_t2t3_aug.jsonl")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize verified Gemma-4 Offline-GRPO training dataset.")
    parser.add_argument("--dataset-repo", default=DEFAULT_REPO)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--local-dataset-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "DRY_RUN",
                    "dataset_repo": args.dataset_repo,
                    "revision": args.revision,
                    "local_dataset_dir": str(args.local_dataset_dir) if args.local_dataset_dir else None,
                    "output": str(args.output),
                    "force": bool(args.force),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    receipt = materialize_hf_dataset_split(
        dataset_repo=args.dataset_repo,
        revision=args.revision,
        output_path=args.output,
        local_dataset_dir=args.local_dataset_dir,
        force=bool(args.force),
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
