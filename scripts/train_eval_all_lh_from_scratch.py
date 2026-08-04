#!/usr/bin/env python3
"""Train and evaluate all LH trajectory/hand/reward pairs independently.

The retained 0f900@0 experiments are reused.  Every other trajectory gets four
fresh 100-epoch PPO runs (Inspire baseline/I3 and Sharpa baseline/B2), followed
by a fixed-initialization 512-rollout evaluation of its own epoch-100
checkpoint.  The workflow is resumable: a case is skipped only after its
configuration and required output have been validated.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/envs/maniptrans/bin/python")
OUTPUT = ROOT / "outputs/all_lh_from_scratch"
REUSED_SAMPLE = "0f900@0"
SAMPLES = (
    "07301@1",
    REUSED_SAMPLE,
    "1c03f@12",
    "2ddc8@2",
    "39e5e@5",
    "81a95@5",
    "ab61c@6",
    "bbefc@6",
    "c1b07@6",
    "ebf46@1",
)


@dataclass(frozen=True)
class Case:
    key: str
    label: str
    dexhand: str
    experiment: str
    archived_dir: Path
    extra: tuple[str, ...]


CASES = (
    Case(
        key="inspire_baseline",
        label="Inspire baseline",
        dexhand="inspire",
        experiment="alllhfs_inspire_baseline_s42",
        archived_dir=ROOT / "artifacts/inspire/baseline",
        extra=(
            "task.env.improvedReward.enabled=false",
            "task.env.phaseAwareReward.enabled=false",
        ),
    ),
    Case(
        key="inspire_i3",
        label="Inspire Stage B I3",
        dexhand="inspire",
        experiment="alllhfs_inspire_i3_s42",
        archived_dir=ROOT / "artifacts/inspire/stage_b_i3",
        extra=(
            "task.env.improvedReward.enabled=false",
            "task.env.phaseAwareReward.enabled=true",
            "task.env.phaseAwareReward.contactWeight=2.0",
            "task.env.phaseAwareReward.objectHoldWeight=2.0",
            "task.env.phaseAwareReward.objectRotationHoldWeight=0.5",
            "task.env.phaseAwareReward.forcePenaltyWeight=0.5",
        ),
    ),
    Case(
        key="sharpa_baseline",
        label="Sharpa V2 baseline",
        dexhand="sharpa",
        experiment="alllhfs_sharpa_baseline_s42",
        archived_dir=ROOT / "artifacts/sharpa/baseline_v2",
        extra=(
            "retargetSuffix=_v2",
            "retargetVariant=v2",
            "task.env.improvedReward.enabled=false",
            "task.env.phaseAwareReward.enabled=false",
        ),
    ),
    Case(
        key="sharpa_b2",
        label="Sharpa Stage B B2",
        dexhand="sharpa",
        experiment="alllhfs_sharpa_b2_s42",
        archived_dir=ROOT / "artifacts/sharpa/stage_b_b2",
        extra=(
            "retargetSuffix=_v2",
            "retargetVariant=v2",
            "task.env.improvedReward.enabled=false",
            "task.env.phaseAwareReward.enabled=true",
            "task.env.phaseAwareReward.contactWeight=1.0",
            "task.env.phaseAwareReward.objectHoldWeight=4.0",
            "task.env.phaseAwareReward.objectRotationHoldWeight=1.0",
            "task.env.phaseAwareReward.forcePenaltyWeight=0.5",
        ),
    ),
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Separate temporary names keep concurrent trajectory shards from racing
    # while they refresh the shared aggregate summary.
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_logged(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as stream:
        stream.write("COMMAND: " + " ".join(command) + "\n\n")
        stream.flush()
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            text=True,
        )


def case_dir(case: Case, sample: str) -> Path:
    return OUTPUT / case.key / sample


def training_path(case: Case, sample: str) -> Path:
    return case_dir(case, sample) / "training.json"


def result_path(case: Case, sample: str) -> Path:
    return case_dir(case, sample) / "result.json"


def validate_source_data() -> None:
    discovered = tuple(
        sorted(
            path.parent.name
            for path in (ROOT / "data/HO-Tracker/data/test_sample/h1o1").glob(
                "*/left_hand.pkl"
            )
        )
    )
    if discovered != tuple(sorted(SAMPLES)):
        raise RuntimeError(f"Expected samples {sorted(SAMPLES)}, got {discovered}")
    for sample in SAMPLES:
        for relative in (
            f"data/retargeting/HO-Tracker/mano2inspire_lh/test_sample/h1o1/{sample}/opt.pkl",
            f"data/retargeting/HO-Tracker/mano2sharpa_lh_v2/test_sample/h1o1/{sample}/opt.pkl",
        ):
            if not (ROOT / relative).is_file():
                raise FileNotFoundError(ROOT / relative)


def training_run_dirs(case: Case, sample: str) -> set[Path]:
    pattern = ROOT / f"runs/{case.experiment}_{sample}_{case.dexhand}_lh__*"
    return {Path(path) for path in glob.glob(str(pattern)) if Path(path).is_dir()}


def epoch100_checkpoint(run_dir: Path, experiment: str) -> Path | None:
    candidates = sorted(
        path
        for path in (run_dir / "nn").glob(f"last_{experiment}_ep_100_*.pth")
        if "_sr_" in path.name and path.stat().st_size > 10_000_000
    )
    return candidates[-1] if candidates else None


def nested(config: dict, path: str):
    value = config
    for key in path.split("."):
        value = value[key]
    return value


def expected_phase(case: Case) -> dict:
    if case.key == "inspire_i3":
        return {
            "enabled": True,
            "contactWeight": 2.0,
            "objectHoldWeight": 2.0,
            "objectRotationHoldWeight": 0.5,
            "forcePenaltyWeight": 0.5,
        }
    if case.key == "sharpa_b2":
        return {
            "enabled": True,
            "contactWeight": 1.0,
            "objectHoldWeight": 4.0,
            "objectRotationHoldWeight": 1.0,
            "forcePenaltyWeight": 0.5,
        }
    return {"enabled": False}


def validate_training_config(config_path: Path, case: Case, sample: str) -> None:
    config = yaml.safe_load(config_path.read_text())
    checks = {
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
        "experiment": case.experiment,
        "task.env.improvedReward.enabled": False,
    }
    for key, expected in checks.items():
        actual = nested(config, key)
        if actual != expected:
            raise RuntimeError(
                f"Invalid {config_path}: {key}={actual!r}, expected {expected!r}"
            )
    phase = nested(config, "task.env.phaseAwareReward")
    for key, expected in expected_phase(case).items():
        if phase[key] != expected:
            raise RuntimeError(
                f"Invalid {config_path}: phaseAwareReward.{key}={phase[key]!r}, "
                f"expected {expected!r}"
            )
    if case.dexhand == "sharpa":
        if config["retargetSuffix"] != "_v2" or config["retargetVariant"] != "v2":
            raise RuntimeError(f"Invalid Sharpa retarget settings in {config_path}")


def discover_complete_training(case: Case, sample: str) -> tuple[Path, Path] | None:
    for run_dir in sorted(training_run_dirs(case, sample), reverse=True):
        config_path = run_dir / "config.yaml"
        checkpoint = epoch100_checkpoint(run_dir, case.experiment)
        if not config_path.is_file() or checkpoint is None:
            continue
        validate_training_config(config_path, case, sample)
        return run_dir, checkpoint
    return None


def training_complete(case: Case, sample: str) -> bool:
    path = training_path(case, sample)
    if not path.is_file():
        return False
    record = read_json(path)
    if not record.get("complete") or record.get("from_scratch") is not True:
        return False
    checkpoint = ROOT / record["checkpoint"]
    config_path = ROOT / record["config"]
    if not checkpoint.is_file() or checkpoint.stat().st_size <= 10_000_000:
        return False
    validate_training_config(config_path, case, sample)
    return True


def record_training(case: Case, sample: str, run_dir: Path, checkpoint: Path) -> None:
    record = {
        "complete": True,
        "from_scratch": True,
        "sample": sample,
        "case": case.key,
        "label": case.label,
        "dexhand": case.dexhand,
        "epochs": 100,
        "num_envs": 4096,
        "learning_rate": 2e-4,
        "seed": 42,
        "run_dir": str(run_dir.relative_to(ROOT)),
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "config": str((run_dir / "config.yaml").relative_to(ROOT)),
    }
    write_json(training_path(case, sample), record)


def train_one(case: Case, sample: str, python: Path, env: dict[str, str]) -> None:
    if training_complete(case, sample):
        print(f"[TRAIN SKIP] {case.key} {sample}", flush=True)
        return
    discovered = discover_complete_training(case, sample)
    if discovered is not None:
        run_dir, checkpoint = discovered
        record_training(case, sample, run_dir, checkpoint)
        print(f"[TRAIN RECOVER] {case.key} {sample}: {checkpoint}", flush=True)
        return

    before = training_run_dirs(case, sample)
    attempt = len(before) + 1
    command = [
        str(python),
        "main/rl/train.py",
        "task=ResDexHand",
        f"dexhand={case.dexhand}",
        "side=LH",
        "headless=true",
        "num_envs=4096",
        "learning_rate=2e-4",
        "test=false",
        "randomStateInit=true",
        "rolloutStateInit=false",
        f"dataIndices=[{sample}]",
        "actionsMovingAverage=0.4",
        "max_iterations=100",
        "seed=42",
        "from_ckpt_epoch=false",
        f"experiment={case.experiment}",
        *case.extra,
    ]
    log_path = case_dir(case, sample) / f"train_attempt_{attempt}.log"
    print(f"[TRAIN RUN] {case.key} {sample} attempt={attempt}", flush=True)
    started = time.time()
    run_logged(command, log_path, env)
    created = training_run_dirs(case, sample) - before
    if len(created) != 1:
        raise RuntimeError(f"Expected one new training directory, got {sorted(created)}")
    run_dir = created.pop()
    checkpoint = epoch100_checkpoint(run_dir, case.experiment)
    if checkpoint is None:
        raise RuntimeError(f"No epoch-100 checkpoint in {run_dir}")
    validate_training_config(run_dir / "config.yaml", case, sample)
    record_training(case, sample, run_dir, checkpoint)
    elapsed = time.time() - started
    print(
        f"[TRAIN DONE] {case.key} {sample} in {elapsed / 60:.1f} min: {checkpoint}",
        flush=True,
    )


def seed_reused(case: Case, rollouts: int) -> None:
    destination = result_path(case, REUSED_SAMPLE)
    if destination.is_file():
        data = read_json(destination)
        if data.get("complete") and data.get("total_rollouts") == rollouts:
            return
    metrics = read_json(case.archived_dir / "eval.json")
    successful = round(float(metrics["succ_rate"]) * rollouts)
    record = {
        "complete": True,
        "reused": True,
        "independently_trained": True,
        "from_scratch": True,
        "sample": REUSED_SAMPLE,
        "case": case.key,
        "label": case.label,
        "dexhand": case.dexhand,
        "epochs": 100,
        "checkpoint": str(
            (case.archived_dir / "checkpoint_epoch100.pth").relative_to(ROOT)
        ),
        "successful_rollouts": successful,
        "failed_rollouts": rollouts - successful,
        "total_rollouts": rollouts,
        "succ_rate": float(metrics["succ_rate"]),
        "e_t": float(metrics["e_t"]),
        "e_r": float(metrics["e_r"]),
        "e_j": float(metrics["e_j"]),
        "e_ft": float(metrics["e_ft"]),
        "source_eval": str((case.archived_dir / "eval.json").relative_to(ROOT)),
    }
    write_json(destination, record)


def evaluation_complete(case: Case, sample: str, rollouts: int) -> bool:
    path = result_path(case, sample)
    if not path.is_file():
        return False
    data = read_json(path)
    return bool(
        data.get("complete")
        and data.get("independently_trained")
        and data.get("total_rollouts") == rollouts
        and data.get("successful_rollouts", -1) + data.get("failed_rollouts", -1)
        == rollouts
    )


def evaluate_one(
    case: Case,
    sample: str,
    python: Path,
    env: dict[str, str],
    rollouts: int,
    num_envs: int,
) -> None:
    if evaluation_complete(case, sample, rollouts):
        print(f"[EVAL SKIP] {case.key} {sample}", flush=True)
        return
    if not training_complete(case, sample):
        raise RuntimeError(f"Training is not complete for {case.key} {sample}")
    training = read_json(training_path(case, sample))
    checkpoint = ROOT / training["checkpoint"]
    attempt = len(list(case_dir(case, sample).glob("rollout_attempt_*.log"))) + 1
    safe_sample = sample.replace("@", "at")
    experiment = f"alllhfs_eval_{case.key}_{safe_sample}_a{attempt}"
    dump_pattern = ROOT / (
        f"dumps/dump_{experiment}_{sample}_{case.dexhand}_lh__*"
    )
    before = {Path(path) for path in glob.glob(str(dump_pattern))}
    command = [
        str(python),
        "main/rl/train.py",
        "task=ResDexHand",
        f"dexhand={case.dexhand}",
        "side=LH",
        "headless=true",
        f"num_envs={num_envs}",
        "test=true",
        "rolloutStateInit=false",
        "randomStateInit=false",
        f"dataIndices=[{sample}]",
        f"checkpoint={checkpoint}",
        "actionsMovingAverage=0.4",
        "seed=42",
        f"experiment={experiment}",
        "save_rollouts=true",
        f"num_rollouts_to_save={rollouts}",
        "num_rollouts_to_run=8192",
        "min_episode_length=1",
        "save_successful_rollouts_only=false",
        *case.extra,
    ]
    run_dir = case_dir(case, sample)
    rollout_log = run_dir / f"rollout_attempt_{attempt}.log"
    print(f"[EVAL RUN] {case.key} {sample} attempt={attempt}", flush=True)
    started = time.time()
    run_logged(command, rollout_log, env)
    created = {Path(path) for path in glob.glob(str(dump_pattern))} - before
    if len(created) != 1:
        raise RuntimeError(f"Expected one new dump directory, got {sorted(created)}")
    dump_dir = created.pop()
    rollout_path = dump_dir / "rollouts.hdf5"
    with h5py.File(rollout_path, "r") as handle:
        successful = len(handle["rollouts/successful"])
        failed = len(handle["rollouts/failed"])
    total = successful + failed
    if total != rollouts:
        raise RuntimeError(f"{rollout_path} contains {total}, expected {rollouts}")

    score_command = [
        str(python),
        "main/rl/eval_score.py",
        "--tag",
        f"dump_{experiment}_",
        "--dexhand",
        case.dexhand,
    ]
    score_log = run_dir / f"score_attempt_{attempt}.log"
    run_logged(score_command, score_log, env)
    eval_path = dump_dir / "eval.json"
    metrics = read_json(eval_path) if eval_path.is_file() else {}
    if successful and not metrics:
        raise RuntimeError(f"Official scorer did not create {eval_path}")
    shutil.copy2(dump_dir / "config.yaml", run_dir / "eval_config.yaml")
    if eval_path.is_file():
        shutil.copy2(eval_path, run_dir / "eval.json")

    record = {
        "complete": True,
        "reused": False,
        "independently_trained": True,
        "from_scratch": True,
        "sample": sample,
        "case": case.key,
        "label": case.label,
        "dexhand": case.dexhand,
        "epochs": 100,
        "checkpoint": training["checkpoint"],
        "training_config": training["config"],
        "successful_rollouts": successful,
        "failed_rollouts": failed,
        "total_rollouts": total,
        "succ_rate": successful / total,
        "e_t": metrics.get("e_t"),
        "e_r": metrics.get("e_r"),
        "e_j": metrics.get("e_j"),
        "e_ft": metrics.get("e_ft"),
        "source_dump": str(dump_dir.relative_to(ROOT)),
        "raw_rollout_retained": False,
    }
    write_json(result_path(case, sample), record)
    # A 512-rollout file is typically 1--1.7 GB.  Counts, official metrics,
    # config, logs, and checkpoint are durable before this temporary is removed.
    rollout_path.unlink()
    elapsed = time.time() - started
    print(
        f"[EVAL DONE] {case.key} {sample}: {successful}/{total} "
        f"({successful / total:.4%}) in {elapsed / 60:.1f} min",
        flush=True,
    )


def mean(values: Iterable[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def build_summary(rollouts: int) -> dict:
    records: dict[tuple[str, str], dict] = {}
    complete = True
    for case in CASES:
        for sample in SAMPLES:
            if not evaluation_complete(case, sample, rollouts):
                complete = False
                continue
            records[(case.key, sample)] = read_json(result_path(case, sample))

    per_case = {}
    for case in CASES:
        rows = [records[(case.key, sample)] for sample in SAMPLES if (case.key, sample) in records]
        per_case[case.key] = {
            "label": case.label,
            "tested_sequences": len(rows),
            "successful_rollouts": sum(row["successful_rollouts"] for row in rows),
            "total_rollouts": sum(row["total_rollouts"] for row in rows),
            "macro_success_rate": mean(row["succ_rate"] for row in rows),
        }

    comparisons = []
    wins = ties = losses = 0
    consistent_improved = []
    for sample in SAMPLES:
        sample_wins = []
        for hand, baseline_key, improved_key in (
            ("inspire", "inspire_baseline", "inspire_i3"),
            ("sharpa", "sharpa_baseline", "sharpa_b2"),
        ):
            if (baseline_key, sample) not in records or (improved_key, sample) not in records:
                continue
            baseline = records[(baseline_key, sample)]
            improved = records[(improved_key, sample)]
            delta = improved["succ_rate"] - baseline["succ_rate"]
            outcome = "win" if delta > 0 else "tie" if delta == 0 else "loss"
            wins += outcome == "win"
            ties += outcome == "tie"
            losses += outcome == "loss"
            sample_wins.append(outcome == "win")
            comparisons.append(
                {
                    "sample": sample,
                    "hand": hand,
                    "baseline_successful": baseline["successful_rollouts"],
                    "improved_successful": improved["successful_rollouts"],
                    "total_rollouts": rollouts,
                    "baseline_success_rate": baseline["succ_rate"],
                    "improved_success_rate": improved["succ_rate"],
                    "delta": delta,
                    "outcome": outcome,
                    "baseline_metrics": {
                        key: baseline.get(key) for key in ("e_t", "e_r", "e_j", "e_ft")
                    },
                    "improved_metrics": {
                        key: improved.get(key) for key in ("e_t", "e_r", "e_j", "e_ft")
                    },
                }
            )
        if len(sample_wins) == 2 and all(sample_wins):
            consistent_improved.append(sample)

    total = len(comparisons)
    threshold_met = complete and total == 20 and wins >= 15
    return {
        "complete": complete,
        "independent_training_required": True,
        "samples": list(SAMPLES),
        "rollouts_per_case_per_trajectory": rollouts,
        "per_case": per_case,
        "comparisons": comparisons,
        "win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
        "improvement_fraction": wins / total if total else 0.0,
        "threshold": {"required_wins": 15, "total": 20, "met": threshold_met},
        "consistent_improved_samples": consistent_improved,
    }


def write_summary(summary: dict) -> None:
    write_json(OUTPUT / "summary.json", summary)
    with (OUTPUT / "comparisons.csv").open("w", newline="") as stream:
        fields = [
            "sample",
            "hand",
            "baseline_successful",
            "improved_successful",
            "total_rollouts",
            "baseline_success_rate",
            "improved_success_rate",
            "delta",
            "outcome",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary["comparisons"])
    lines = [
        "| Trajectory | Hand | Baseline | Stage B | Delta | Outcome |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in summary["comparisons"]:
        lines.append(
            f"| {row['sample']} | {row['hand'].title()} | "
            f"{row['baseline_successful']}/{row['total_rollouts']} "
            f"({row['baseline_success_rate']:.4%}) | "
            f"{row['improved_successful']}/{row['total_rollouts']} "
            f"({row['improved_success_rate']:.4%}) | "
            f"{row['delta']:+.4%} | {row['outcome']} |"
        )
    stats = summary["win_tie_loss"]
    lines.extend(
        [
            "",
            f"Wins/ties/losses: {stats['win']}/{stats['tie']}/{stats['loss']}.",
            f"Improvement fraction: {summary['improvement_fraction']:.2%}.",
            f"75% gate met: {summary['threshold']['met']}.",
            "Consistently improved trajectories: "
            + ", ".join(summary["consistent_improved_samples"]),
        ]
    )
    (OUTPUT / "comparisons.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=Path, default=PYTHON)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--rollouts", type=int, default=512)
    parser.add_argument("--eval-num-envs", type=int, default=256)
    parser.add_argument("--sample", action="append", choices=SAMPLES)
    parser.add_argument("--case", action="append", choices=[case.key for case in CASES])
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if args.train_only and args.eval_only:
        raise ValueError("--train-only and --eval-only are mutually exclusive")
    if not args.python.is_file():
        raise FileNotFoundError(args.python)

    os.chdir(ROOT)
    validate_source_data()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONPATH"] = ".:" + env.get("PYTHONPATH", "")
    # Invoking an environment's Python by absolute path does not prepend that
    # environment's bin directory. Isaac Gym needs its bundled ninja executable
    # while loading gymtorch, so reproduce the relevant activation behavior.
    env["PATH"] = str(args.python.parent) + os.pathsep + env.get("PATH", "")
    selected_samples = [s for s in (args.sample or SAMPLES) if s != REUSED_SAMPLE]
    selected_cases = [case for case in CASES if not args.case or case.key in args.case]

    for case in CASES:
        seed_reused(case, args.rollouts)
    write_summary(build_summary(args.rollouts))

    if not args.eval_only:
        for sample in selected_samples:
            for case in selected_cases:
                train_one(case, sample, args.python, env)
                write_summary(build_summary(args.rollouts))

    if not args.train_only:
        for sample in selected_samples:
            for case in selected_cases:
                evaluate_one(
                    case,
                    sample,
                    args.python,
                    env,
                    args.rollouts,
                    args.eval_num_envs,
                )
                write_summary(build_summary(args.rollouts))

    summary = build_summary(args.rollouts)
    write_summary(summary)
    print(json.dumps(summary["win_tie_loss"], indent=2), flush=True)
    print(f"Complete: {summary['complete']}", flush=True)
    print(f"75% gate met: {summary['threshold']['met']}", flush=True)


if __name__ == "__main__":
    main()
