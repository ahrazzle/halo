#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch and verify the Muse-Glimmer-30B Offline-GRPO training split and its development split digest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

DATA_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(DATA_DIR), str(DATA_DIR.parent / "eval")]

from generate_ft_meta import EVAL_SHA256, TRAIN_SHA256  # noqa: E402
from orthtriad_eval_core import materialize_hf_dataset_split  # noqa: E402

DEFAULT_REPO = "ahrazzle/muse-glimmer-30b-orthtriad-offline-grpo-dataset"
DEFAULT_REVISION = "bce4ec6cc69f7b4991760b349b14cda104f8d9cd"
DEFAULT_OUT = Path("data/muse_glimmer_offline_grpo_train_allow2x.jsonl")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize verified Muse-Glimmer Offline-GRPO training dataset.")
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
        expected_train_sha256=TRAIN_SHA256,
        expected_eval_sha256=EVAL_SHA256,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
