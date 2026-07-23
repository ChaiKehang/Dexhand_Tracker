#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
from typing import Any

import h5py


def seq_from_rollout_path(path: str, tag: str) -> str:
    name = Path(path).parent.name
    if name.startswith(tag):
        name = name[len(tag):]
    marker = "_sharpa_"
    if marker in name:
        return name.split(marker, 1)[0]
    return name.split("_", 1)[0]


def safe_mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def read_method(args: argparse.Namespace, method: str, tag: str, checkpoint: str) -> dict[str, Any]:
    pattern = f"dumps/{tag}*_{args.dexhand}_{args.side.lower()}*/rollouts.hdf5"
    rollout_paths = sorted(glob.glob(pattern))
    wanted = set(args.test_trajectories)
    rows = []

    for rollout_path in rollout_paths:
        seq_id = seq_from_rollout_path(rollout_path, tag)
        if wanted and seq_id not in wanted:
            continue
        with h5py.File(rollout_path, "r") as f:
            succ = len(f["rollouts/successful"])
            fail = len(f["rollouts/failed"])
        total = succ + fail
        row: dict[str, Any] = {
            "method": method,
            "seq_id": seq_id,
            "rollout_path": rollout_path,
            "checkpoint_path": checkpoint,
            "successful_rollouts": succ,
            "failed_rollouts": fail,
            "saved_rollouts": total,
            "success_rate": succ / total if total else 0.0,
            "e_t_cm": None,
            "e_r_deg": None,
            "e_j_cm": None,
            "e_ft_cm": None,
        }
        eval_path = Path(rollout_path).with_name("eval.json")
        if eval_path.exists():
            data = json.loads(eval_path.read_text())
            row.update(
                {
                    "success_rate": data.get("succ_rate", row["success_rate"]),
                    "e_t_cm": data.get("e_t", 0.0) * 100 if data.get("e_t") is not None else None,
                    "e_r_deg": data.get("e_r"),
                    "e_j_cm": data.get("e_j", 0.0) * 100 if data.get("e_j") is not None else None,
                    "e_ft_cm": data.get("e_ft", 0.0) * 100 if data.get("e_ft") is not None else None,
                }
            )
        rows.append(row)

    summary = {
        "method": method,
        "train_trajectories": args.train_trajectories,
        "test_trajectories": args.test_trajectories,
        "checkpoint_path": checkpoint,
        "rollout_paths": [r["rollout_path"] for r in rows],
        "tested_sequences": len(rows),
        "successful_sequences": sum(1 for r in rows if r["successful_rollouts"] > 0),
        "success_rate": safe_mean([r["success_rate"] for r in rows]),
        "mean_score": safe_mean([r["success_rate"] for r in rows]),
        "object_pose_error": {
            "translation_cm": safe_mean([r["e_t_cm"] for r in rows]),
            "rotation_deg": safe_mean([r["e_r_deg"] for r in rows]),
        },
        "hand_error_cm": safe_mean([r["e_j_cm"] for r in rows]),
        "fingertip_error_cm": safe_mean([r["e_ft_cm"] for r in rows]),
        "per_sequence": rows,
    }
    return summary


def fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dexhand", default="sharpa")
    parser.add_argument("--side", default="lh")
    parser.add_argument("--baseline-tag", required=True)
    parser.add_argument("--improved-tag", required=True)
    parser.add_argument("--baseline-checkpoint", default="")
    parser.add_argument("--improved-checkpoint", default="")
    parser.add_argument("--train-trajectories", nargs="+", required=True)
    parser.add_argument("--test-trajectories", nargs="+", required=True)
    parser.add_argument("--out-dir", default="outputs/sharpa_compare")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = read_method(args, "Sharpa PPO Baseline", args.baseline_tag, args.baseline_checkpoint)
    improved = read_method(args, "Sharpa PPO Improved", args.improved_tag, args.improved_checkpoint)
    report = {"baseline": baseline, "improved": improved}

    (out_dir / "comparison.json").write_text(json.dumps(report, indent=2))

    fieldnames = [
        "method",
        "train_traj_count",
        "test_traj_count",
        "mean_score",
        "success_rate",
        "object_translation_error_cm",
        "object_rotation_error_deg",
        "hand_error_cm",
        "successful_sequences",
        "tested_sequences",
        "checkpoint_path",
    ]
    with (out_dir / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in [baseline, improved]:
            writer.writerow(
                {
                    "method": item["method"],
                    "train_traj_count": len(item["train_trajectories"]),
                    "test_traj_count": len(item["test_trajectories"]),
                    "mean_score": item["mean_score"],
                    "success_rate": item["success_rate"],
                    "object_translation_error_cm": item["object_pose_error"]["translation_cm"],
                    "object_rotation_error_deg": item["object_pose_error"]["rotation_deg"],
                    "hand_error_cm": item["hand_error_cm"],
                    "successful_sequences": item["successful_sequences"],
                    "tested_sequences": item["tested_sequences"],
                    "checkpoint_path": item["checkpoint_path"],
                }
            )

    lines = [
        "| Method | Train Traj | Test Traj | Mean Score | Success Rate | Object Pose Error | Hand Error |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for item in [baseline, improved]:
        obj = item["object_pose_error"]
        lines.append(
            "| {method} | {train} | {test} | {score} | {sr} | {et} cm / {er} deg | {ej} cm |".format(
                method=item["method"],
                train=len(item["train_trajectories"]),
                test=len(item["test_trajectories"]),
                score=fmt(item["mean_score"]),
                sr=fmt(item["success_rate"]),
                et=fmt(obj["translation_cm"]),
                er=fmt(obj["rotation_deg"]),
                ej=fmt(item["hand_error_cm"]),
            )
        )
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out_dir / 'comparison.json'}, {out_dir / 'comparison.csv'}, {out_dir / 'comparison.md'}")


if __name__ == "__main__":
    main()
