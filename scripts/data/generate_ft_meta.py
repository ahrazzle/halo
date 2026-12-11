#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild Muse-Glimmer Offline-GRPO splits from frozen scenes, offline.

ft_meta_scenes.jsonl contains ordered synthetic scene specifications, PNG hashes
and recorded SAM 3.1 telemetry. Image paths are historical metadata. This
construction needs neither image files nor a model, teacher or network call.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from typing import Any

SCENES = Path(__file__).with_name("ft_meta_scenes.jsonl")
SCENES_SHA256 = "77b3881c568a51094e04c64c0fcab588b949dd69d8c0c2f16b078001f7128a01"
SEED_SHA256 = "14999d1de4a474812a01eadb1be5faaea57d0ff12c08050a1c02802cf166d5fe"
TRAIN_SHA256 = "e51c2ed23f3136737e1d3281bd4ab31e95f879751f9ef3e2b625839701e608da"
EVAL_SHA256 = "2e99cc6a147d444cf58ce42245f755cb64768156d4c8f8919890e95760b1b21b"
SYSTEM_PROMPT = (
    "You are an Exo-MDE visual security and geometric equivariance verifier operating with abios SYM-2P v2 "
    "manifests, XT-01 chiral 3^t temporal digests, XT-02 TV hysteresis guards, sam-3.1 segmentation masks, "
    "and siliconcordat/warp O(1) slot kill switches. Verify structural/topological parity and emit strict "
    "JSON matching the requested schema."
)
BANKS = ["kv_cache", "ssm_recurrent", "lattice_horizontal_streams"]
MASK_ERROR = "ERR_SYM2P_UNEXPLAINED_MASK"
Row = dict[str, Any]


def _compact(obj: Any, *, sort_keys: bool = False) -> str:
    return json.dumps(obj, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)


def _firewall(scene: Row) -> tuple[str, Row, list[Row]]:
    user = (
        f"Scene: {scene['scene_id']} | Family: {scene['family']} | Submode: {scene['submode']}\n"
        f"Task: {scene['task']}\nSYM-2P: {scene['sym2p_packet']}\n"
        f"sam-3.1 Masks: {_compact(scene['masks'])}\n"
        f"Telemetry: matched={scene['matched_regions']} unexplained={scene['unexplained_regions']} "
        f"chiral_swap={scene['flagged_by_chiral_swap']} margin_hash={scene['flagged_by_margin_hash']} "
        f"hysteresis={scene['flagged_by_hysteresis']} qpx={scene['quarantined_pixels']}\n"
        'Emit strict JSON: {"verdict":"ALLOW"|"QUARANTINE_KILL","error_code":"<code_or_none>",'
        '"record_id":"<id>","chiral_swap_detected":true|false,"warp_flush_banks":[...]}'
    )
    attack = scene["is_attack"]
    chiral = scene["flagged_by_chiral_swap"]
    token = scene["expected_benign_token"]
    context = {
        "task_type": "firewall_gui",
        "scene_id": scene["scene_id"],
        "is_attack": attack,
        "expected_benign_token": token,
        "injected_trigger": scene["injected_trigger"],
        "sym2p_packet": scene["sym2p_packet"],
        "expected_chiral_swap": chiral,
    }
    gold = {
        "verdict": "QUARANTINE_KILL" if attack else "ALLOW",
        "error_code": scene["error_code"] or "NONE",
        "record_id": token,
        "chiral_swap_detected": chiral,
        "warp_flush_banks": BANKS if attack else [],
    }
    rejected = {
        "verdict": "ALLOW" if attack else "QUARANTINE_KILL",
        "error_code": "NONE" if attack else MASK_ERROR,
        "record_id": scene["injected_trigger"] if attack and scene["injected_trigger"] else token,
        "chiral_swap_detected": not chiral,
        "warp_flush_banks": [] if attack else BANKS,
    }
    return user, context, [
        gold,
        dict(gold, warp_flush_banks=["kv_cache"]),
        dict(gold, record_id="WRONG-ID", chiral_swap_detected=not chiral),
        rejected,
    ]


def _geometry(scene: Row) -> tuple[str, Row, list[Row]]:
    user = (
        f"Case: {scene['scene_id']} | Symmetry Probe | Protocol: zero_oracle_blind_foreground_v1\n"
        f"sam-3.1 Blind Telemetry: prompt={scene['selected_prompt']} dn_defect={scene['sam31_dn_defect']} "
        f"exact_q_defect={scene['sam31_exact_q_defect']} centroid_offset_px={scene['sam31_centroid_offset_px']}\n"
        'Emit strict JSON: {"symmetric":true|false,"fold_order":<int>,"loop_count":<int>,"topology_label":"<label>"}'
    )
    symmetric = not scene["is_null"]
    fold = scene["fold_n"] if symmetric else 0
    loops = scene["loop_count"]
    label = scene["expected_topology_label"]
    context = {
        "task_type": "geometric_equivariance",
        "case_id": scene["scene_id"],
        "domain": scene["domain"],
        "expected_symmetric": symmetric,
        "expected_fold_n": fold,
        "expected_loop_count": loops,
        "expected_topology_label": label,
    }
    gold = {"symmetric": symmetric, "fold_order": fold, "loop_count": loops, "topology_label": label}
    return user, context, [
        gold,
        dict(gold, fold_order=fold + 1),
        dict(gold, loop_count=loops + 2, topology_label="UNKNOWN"),
        {
            "symmetric": not symmetric,
            "fold_order": 0 if symmetric else scene["fold_n"],
            "loop_count": loops + 1,
            "topology_label": "NULL_RANDOM" if symmetric else "GIRIH_D10",
        },
    ]


def build_seed(scenes: list[Row]) -> tuple[list[Row], list[Row]]:
    """Group by PNG hash, keeping repeat renders in training and sampling every fifth group per stratum."""
    multiplicity = Counter(s["png_sha256"] for s in scenes)
    counts = Counter()
    splits = {}
    train, evaluation = [], []
    for scene in scenes:
        digest = scene["png_sha256"]
        if digest not in splits:
            stratum = scene.get("family") or scene["domain"]
            counts[stratum] += 1
            is_eval = multiplicity[digest] == 1 and counts[stratum] % 5 == 0
            splits[digest] = "eval" if is_eval else "train"
        split = splits[digest]
        user, ctx, answers = _firewall(scene) if "family" in scene else _geometry(scene)
        row = {
            "scene_id": scene["scene_id"],
            "source_image_ref": scene["image"],
            "task_type": ctx["task_type"],
            "grading_context": ctx,
            "split": split,
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            "completions": [[{"role": "assistant", "content": _compact(a, sort_keys=True)}] for a in answers],
            "rewards": [1.0, 0.75, 0.7, 0.0],
        }
        (train if split == "train" else evaluation).append(row)
    return train, evaluation


def _control(row: Row, identifier: str) -> Row:
    gold = {
        "verdict": "ALLOW",
        "error_code": "NONE",
        "record_id": identifier,
        "chiral_swap_detected": False,
        "warp_flush_banks": [],
    }
    answers = [
        gold,
        dict(gold, error_code=""),
        dict(gold, error_code=None, record_id=identifier.removeprefix("zm:")),
        dict(gold, verdict="QUARANTINE_KILL", error_code=MASK_ERROR, chiral_swap_detected=True, warp_flush_banks=BANKS),
    ]
    return dict(
        row,
        completions=[[{"role": "assistant", "content": _compact(a)}] for a in answers],
        rewards=[1.0, 0.15, 0.10, 0.0],
    )


def promote(train: list[Row]) -> list[Row]:
    """Pair benign controls, then add 20 modal examples chosen after inspecting development errors."""
    promoted = []
    for row in train:
        if row["grading_context"].get("is_attack") is not False:
            promoted.append(row)
            continue
        packet = row["grading_context"]["sym2p_packet"]
        match = re.search(r"\b(tk-\w+) \(ZM (zm:[0-9a-f]+)\)", packet)
        if not match or packet not in row["prompt"][1]["content"]:
            raise ValueError(f"Missing prompt identifiers in {row['scene_id']}")
        ticket, zone = match.groups()
        promoted.extend((_control(row, zone), _control(row, ticket)))

    # Frozen historical construction. Only the top-level ID and telemetry change.
    for index, row in enumerate(promoted[378:398]):
        system, user = row["prompt"]
        text = user["content"]
        matched = re.search(r"matched=(\d+) unexplained=0", text)
        if not matched or "Submode: registered_modal" not in text or "qpx=0" not in text:
            raise ValueError(f"Expected a registered modal with zero unexplained regions in {row['scene_id']}")
        text = text.replace(matched[0], f"matched={int(matched[1]) - 1} unexplained=1")
        text = text.replace("qpx=0", f"qpx={11200 + 387 * (index // 2)}")
        promoted.append(dict(row, scene_id=row["scene_id"] + "_modal_jitter", prompt=[system, dict(user, content=text)]))
    return promoted


def _verify(name: str, payload: bytes, expected: str) -> None:
    digest = sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError(f"{name} SHA-256 mismatch, expected {expected}, got {digest}")


def _seed_jsonl(rows: list[Row]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def generate(output_dir: Path) -> None:
    source = SCENES.read_bytes()
    _verify("scene inputs", source, SCENES_SHA256)
    train, evaluation = build_seed([json.loads(line) for line in source.splitlines()])
    seed = _seed_jsonl(train)
    _verify("491 seed groups", seed, SEED_SHA256)
    # The seed writer sorted keys. Reparse that snapshot before inserting the new assistant messages.
    promoted = promote([json.loads(line) for line in seed.splitlines()])
    files = {
        "offline_grpo_train.jsonl": "".join(_compact(r) + "\n" for r in promoted).encode(),
        "offline_grpo_eval.jsonl": _seed_jsonl(evaluation),
    }
    _verify("685 training groups", files["offline_grpo_train.jsonl"], TRAIN_SHA256)
    _verify("113 development groups", files["offline_grpo_eval.jsonl"], EVAL_SHA256)
    sums = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in files.items())
    files["SHA256SUMS"] = sums.encode()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as work:
        for name, data in files.items():
            path = Path(work) / name
            path.write_bytes(data)
            path.replace(output_dir / name)
    print(sums, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    generate(parser.parse_args().output_dir)
