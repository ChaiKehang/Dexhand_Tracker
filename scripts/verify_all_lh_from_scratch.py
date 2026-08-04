#!/usr/bin/env python3
"""Audit the independently trained all-left-hand experiment matrix.

Run with the ManipTrans interpreter after ``train_eval_all_lh_from_scratch.py``.
The audit checks the 36 newly trained models, the four retained 0f900@0
models, all 40 evaluation records, and the aggregate comparison summary.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import yaml

from train_eval_all_lh_from_scratch import (
    CASES,
    OUTPUT,
    REUSED_SAMPLE,
    ROOT,
    SAMPLES,
    build_summary,
    expected_phase,
)


ROLLOUTS = 512


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read_json(path: Path) -> dict:
    require(path.is_file(), f"Missing JSON: {path}")
    return json.loads(path.read_text())


def nested(value: dict, dotted: str):
    for key in dotted.split("."):
        value = value[key]
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_common_training(config: dict, case, sample: str) -> None:
    expected = {
        "test": False,
        "checkpoint": "",
        "from_ckpt_epoch": False,
        "max_iterations": 100,
        "num_envs": 4096,
        "learning_rate": 2e-4,
        "seed": 42,
        "randomStateInit": True,
        "rolloutStateInit": False,
        "actionsMovingAverage": 0.4,
        "dataIndices": [sample],
        "dexhand": case.dexhand,
        "task.env.improvedReward.enabled": False,
    }
    for key, wanted in expected.items():
        actual = nested(config, key)
        require(actual == wanted, f"Training {case.key}/{sample}: {key}={actual!r}")

    phase = config["task"]["env"].get("phaseAwareReward")
    wanted_phase = expected_phase(case)
    if wanted_phase["enabled"]:
        require(phase is not None, f"Missing Stage B config for {case.key}/{sample}")
        for key, wanted in wanted_phase.items():
            require(
                phase[key] == wanted,
                f"Training {case.key}/{sample}: phaseAwareReward.{key}={phase[key]!r}",
            )
    else:
        require(
            phase is None or phase["enabled"] is False,
            f"Baseline unexpectedly enables Stage B for {case.key}/{sample}",
        )

    if case.dexhand == "sharpa":
        require(config["retargetSuffix"] == "_v2", f"Wrong Sharpa suffix: {sample}")
        require(config["retargetVariant"] == "v2", f"Wrong Sharpa variant: {sample}")


def check_common_evaluation(config: dict, case, sample: str, min_length: int) -> None:
    expected = {
        "test": True,
        "num_envs": 256,
        "randomStateInit": False,
        "rolloutStateInit": False,
        "dataIndices": [sample],
        "actionsMovingAverage": 0.4,
        "save_rollouts": True,
        "num_rollouts_to_save": ROLLOUTS,
        "save_successful_rollouts_only": False,
        "min_episode_length": min_length,
    }
    for key, wanted in expected.items():
        actual = config[key]
        require(actual == wanted, f"Evaluation {case.key}/{sample}: {key}={actual!r}")

    phase = config["task"]["env"].get("phaseAwareReward")
    wanted_phase = expected_phase(case)
    if wanted_phase["enabled"]:
        require(phase is not None, f"Missing evaluation Stage B config: {case.key}/{sample}")
        for key, wanted in wanted_phase.items():
            require(
                phase[key] == wanted,
                f"Evaluation {case.key}/{sample}: phaseAwareReward.{key}={phase[key]!r}",
            )
    else:
        require(
            phase is None or phase["enabled"] is False,
            f"Baseline evaluation enables Stage B: {case.key}/{sample}",
        )

    if case.dexhand == "sharpa":
        require(config["retargetSuffix"] == "_v2", f"Wrong eval Sharpa suffix: {sample}")
        require(config["retargetVariant"] == "v2", f"Wrong eval Sharpa variant: {sample}")


def same_metric(left, right) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)


def verify_reused(case) -> None:
    sample = REUSED_SAMPLE
    record = read_json(OUTPUT / case.key / sample / "result.json")
    require(record["complete"] is True, f"Incomplete reused result: {case.key}")
    require(record["reused"] is True, f"0f900@0 should be retained: {case.key}")
    require(record["from_scratch"] is True, f"Retained run was not from scratch: {case.key}")
    require(record["epochs"] == 100, f"Wrong retained epochs: {case.key}")
    require(record["total_rollouts"] == ROLLOUTS, f"Wrong retained denominator: {case.key}")
    require(
        record["successful_rollouts"] + record["failed_rollouts"] == ROLLOUTS,
        f"Wrong retained counts: {case.key}",
    )

    checkpoint = ROOT / record["checkpoint"]
    train_config_path = case.archived_dir / "train_config.yaml"
    eval_config_path = case.archived_dir / "eval_config.yaml"
    source_eval = ROOT / record["source_eval"]
    for path in (checkpoint, train_config_path, eval_config_path, source_eval):
        require(path.is_file(), f"Missing retained artifact: {path}")
    require(checkpoint.stat().st_size > 10_000_000, f"Small retained checkpoint: {checkpoint}")

    train_config = yaml.safe_load(train_config_path.read_text())
    check_common_training(train_config, case, sample)
    eval_config = yaml.safe_load(eval_config_path.read_text())
    check_common_evaluation(eval_config, case, sample, min_length=20)
    original_checkpoint = Path(eval_config["checkpoint"])
    require(original_checkpoint.is_file(), f"Missing original retained checkpoint: {original_checkpoint}")
    require(
        sha256(checkpoint) == sha256(original_checkpoint),
        f"Archived checkpoint differs from evaluated checkpoint: {case.key}",
    )

    metrics = read_json(source_eval)
    require(
        round(float(metrics["succ_rate"]) * ROLLOUTS) == record["successful_rollouts"],
        f"Retained success count mismatch: {case.key}",
    )
    for key in ("succ_rate", "e_t", "e_r", "e_j", "e_ft"):
        require(same_metric(record[key], metrics[key]), f"Retained metric mismatch: {case.key}/{key}")


def verify_new(case, sample: str, checkpoints: set[Path], run_dirs: set[Path]) -> None:
    directory = OUTPUT / case.key / sample
    training = read_json(directory / "training.json")
    result = read_json(directory / "result.json")
    require(training["complete"] is True, f"Incomplete training: {case.key}/{sample}")
    require(training["from_scratch"] is True, f"Not from scratch: {case.key}/{sample}")
    require(training["epochs"] == 100, f"Wrong epochs: {case.key}/{sample}")
    require(training["sample"] == sample and training["case"] == case.key, "Training identity mismatch")

    checkpoint = (ROOT / training["checkpoint"]).resolve()
    run_dir = (ROOT / training["run_dir"]).resolve()
    config_path = (ROOT / training["config"]).resolve()
    require(checkpoint.is_file() and checkpoint.stat().st_size > 10_000_000, f"Bad checkpoint: {checkpoint}")
    require(run_dir.is_dir(), f"Missing run directory: {run_dir}")
    require(config_path == run_dir / "config.yaml", f"Config outside run: {case.key}/{sample}")
    require(checkpoint.parent == run_dir / "nn", f"Checkpoint outside run: {case.key}/{sample}")
    require(f"last_{case.experiment}_ep_100_" in checkpoint.name, f"Not epoch-100: {checkpoint}")
    require(checkpoint not in checkpoints, f"Checkpoint reused across cases: {checkpoint}")
    require(run_dir not in run_dirs, f"Run reused across cases: {run_dir}")
    checkpoints.add(checkpoint)
    run_dirs.add(run_dir)

    train_config = yaml.safe_load(config_path.read_text())
    check_common_training(train_config, case, sample)
    require(train_config["experiment"] == case.experiment, f"Wrong experiment: {case.key}/{sample}")

    require(result["complete"] is True, f"Incomplete result: {case.key}/{sample}")
    require(result["reused"] is False, f"New result marked reused: {case.key}/{sample}")
    require(result["independently_trained"] is True, f"Not independent: {case.key}/{sample}")
    require(result["from_scratch"] is True and result["epochs"] == 100, f"Bad result provenance")
    require(result["checkpoint"] == training["checkpoint"], f"Result/checkpoint mismatch: {case.key}/{sample}")
    require(result["total_rollouts"] == ROLLOUTS, f"Wrong denominator: {case.key}/{sample}")
    require(
        result["successful_rollouts"] + result["failed_rollouts"] == ROLLOUTS,
        f"Wrong rollout counts: {case.key}/{sample}",
    )
    require(
        same_metric(result["succ_rate"], result["successful_rollouts"] / ROLLOUTS),
        f"Wrong success rate: {case.key}/{sample}",
    )

    eval_config_path = directory / "eval_config.yaml"
    eval_config = yaml.safe_load(eval_config_path.read_text())
    check_common_evaluation(eval_config, case, sample, min_length=1)
    require(
        Path(eval_config["checkpoint"]).resolve() == checkpoint,
        f"Evaluation used another checkpoint: {case.key}/{sample}",
    )

    source_dump = ROOT / result["source_dump"]
    require(source_dump.is_dir(), f"Missing dump directory: {source_dump}")
    require(not (source_dump / "rollouts.hdf5").exists(), f"Raw rollout should be removed: {source_dump}")
    official_eval = directory / "eval.json"
    if result["successful_rollouts"]:
        metrics = read_json(official_eval)
        for key in ("e_t", "e_r", "e_j", "e_ft"):
            require(same_metric(result[key], metrics[key]), f"Metric mismatch: {case.key}/{sample}/{key}")
        require(
            same_metric(metrics["succ_rate"], result["succ_rate"]),
            f"Official success-rate mismatch: {case.key}/{sample}",
        )
    else:
        for key in ("e_t", "e_r", "e_j", "e_ft"):
            require(result[key] is None, f"Zero-success metric should be null: {case.key}/{sample}/{key}")

    rollout_logs = sorted(directory.glob("rollout_attempt_*.log"))
    require(rollout_logs, f"Missing rollout log: {case.key}/{sample}")
    require("Traceback" not in rollout_logs[-1].read_text(errors="replace"), f"Latest rollout failed: {case.key}/{sample}")
    if result["successful_rollouts"]:
        score_logs = sorted(directory.glob("score_attempt_*.log"))
        require(score_logs, f"Missing scorer log: {case.key}/{sample}")
        require("Traceback" not in score_logs[-1].read_text(errors="replace"), f"Scorer failed: {case.key}/{sample}")


def main() -> None:
    expected_pairs = {(case.key, sample) for case in CASES for sample in SAMPLES}
    result_pairs = {
        (path.parents[1].name, path.parent.name)
        for path in OUTPUT.glob("*/*/result.json")
    }
    training_pairs = {
        (path.parents[1].name, path.parent.name)
        for path in OUTPUT.glob("*/*/training.json")
    }
    require(result_pairs == expected_pairs, f"Result matrix mismatch: {result_pairs ^ expected_pairs}")
    require(
        training_pairs == expected_pairs - {(case.key, REUSED_SAMPLE) for case in CASES},
        "Training matrix must contain exactly the 36 newly trained models",
    )

    checkpoints: set[Path] = set()
    run_dirs: set[Path] = set()
    for case in CASES:
        verify_reused(case)
        for sample in SAMPLES:
            if sample != REUSED_SAMPLE:
                verify_new(case, sample, checkpoints, run_dirs)
    require(len(checkpoints) == 36 and len(run_dirs) == 36, "New training outputs are not unique")

    recorded_summary = read_json(OUTPUT / "summary.json")
    rebuilt_summary = build_summary(ROLLOUTS)
    require(recorded_summary == rebuilt_summary, "summary.json does not match the 40 result records")
    require(recorded_summary["complete"] is True, "Aggregate summary is incomplete")
    require(recorded_summary["win_tie_loss"] == {"win": 8, "tie": 10, "loss": 2}, "Unexpected W/T/L")
    require(recorded_summary["threshold"]["met"] is False, "75% gate should not be met")
    require(
        recorded_summary["consistent_improved_samples"]
        == ["0f900@0", "1c03f@12", "bbefc@6"],
        "Unexpected report-selection set",
    )

    comparison_rows = (OUTPUT / "comparisons.csv").read_text().strip().splitlines()
    require(len(comparison_rows) == 21, "comparisons.csv must have one header plus 20 rows")
    print("AUDIT PASSED")
    print("  retained models: 4")
    print("  new independent models: 36")
    print("  evaluated model/trajectory pairs: 40 x 512 rollouts")
    print("  comparisons: 8 wins / 10 ties / 2 losses")
    print("  75% gate: not met")
    print("  report subset: 0f900@0, 1c03f@12, bbefc@6")


if __name__ == "__main__":
    main()
