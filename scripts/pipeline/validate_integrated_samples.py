#!/usr/bin/env python3
"""Validate an integrated HO-Tracker sample before retarget/train."""

from __future__ import annotations

import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np


REQUIRED_HAND_KEYS = ["wrist_pos", "wrist_rot", "mano_joints", "mano_pose", "mano_betas", "mano_tsl"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate integrated HO-Tracker sample files.")
    parser.add_argument("--root", default="/root/PIteam/HO-Tracker-Baseline-Challenge")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--data-type", choices=["h1o1", "h2o1", "h2o2"], default="h1o1")
    parser.add_argument("--side", choices=["left", "right"], required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--deep-load", action="store_true", help="Instantiate HOTracker and call __getitem__.")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def load_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def check(condition: bool, message: str, failures: list[str]) -> None:
    if condition:
        print(f"[OK] {message}")
    else:
        print(f"[FAIL] {message}")
        failures.append(message)


def validate_files(args: argparse.Namespace) -> tuple[Path, list[str]]:
    root = Path(args.root)
    sample_dir = root / "data" / "HO-Tracker" / "data" / f"{args.split}_sample" / args.data_type / args.sample_id
    side_urdf = sample_dir / f"{args.side}_urdf"
    hand_path = sample_dir / f"{args.side}_hand.pkl"
    obj_path = sample_dir / f"{args.side}_obj.pkl"
    failures: list[str] = []

    check(sample_dir.exists(), f"sample dir exists: {sample_dir}", failures)
    check(hand_path.exists(), f"hand pkl exists: {hand_path}", failures)
    check(obj_path.exists(), f"obj pkl exists: {obj_path}", failures)
    check(side_urdf.exists(), f"urdf dir exists: {side_urdf}", failures)
    if failures:
        return sample_dir, failures

    hand = load_pickle(hand_path)
    obj = load_pickle(obj_path)

    for key in REQUIRED_HAND_KEYS:
        check(key in hand, f"hand has key {key}", failures)
    check("obj_trajectory" in obj, "obj has key obj_trajectory", failures)
    if failures:
        return sample_dir, failures

    wrist_pos = np.asarray(hand["wrist_pos"])
    obj_traj = np.asarray(obj["obj_trajectory"])
    check(wrist_pos.ndim == 2 and wrist_pos.shape[1] == 3, f"wrist_pos shape {wrist_pos.shape}", failures)
    check(obj_traj.ndim == 3 and obj_traj.shape[1:] == (4, 4), f"obj_trajectory shape {obj_traj.shape}", failures)
    check(wrist_pos.shape[0] == obj_traj.shape[0], f"hand/object length match: {wrist_pos.shape[0]} frames", failures)
    check(np.isfinite(wrist_pos).all(), "wrist_pos finite", failures)
    check(np.isfinite(obj_traj).all(), "obj_trajectory finite", failures)

    scan_obj = side_urdf / "scan.obj"
    scan_urdf = side_urdf / "scan.urdf"
    collision_obj = side_urdf / "collision" / "collision.obj"
    check(scan_obj.exists(), f"scan.obj exists: {scan_obj}", failures)
    check(scan_urdf.exists(), f"scan.urdf exists: {scan_urdf}", failures)
    check(collision_obj.exists(), f"collision mesh exists: {collision_obj}", failures)

    top_meshes = sorted(
        glob.glob(str(side_urdf / "*.ply")) + glob.glob(str(side_urdf / "*.obj"))
    )
    check(top_meshes == [str(scan_obj)], f"top-level mesh list is only scan.obj: {top_meshes}", failures)
    if scan_urdf.exists():
        urdf_text = scan_urdf.read_text()
        check('filename="scan.obj"' in urdf_text, "scan.urdf references scan.obj", failures)
        check('filename="collision/collision.obj"' in urdf_text, "scan.urdf references collision/collision.obj", failures)

    manifest_path = sample_dir / "manifest.json"
    check(manifest_path.exists(), f"manifest exists: {manifest_path}", failures)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        check(manifest.get("sample_id") == args.sample_id, "manifest sample_id matches", failures)
        check(manifest.get("side") == args.side, "manifest side matches", failures)

    return sample_dir, failures


def deep_load_sample(args: argparse.Namespace, sample_dir: Path, failures: list[str]) -> None:
    root = Path(args.root)
    sys.path.insert(0, str(root))
    try:
        # IsaacGym requires its modules to be imported before torch.
        import isaacgym  # noqa: F401

        import torch

        from main.dataset.factory import ManipDataFactory
        from maniptrans_envs.lib.envs.dexhands.factory import DexHandFactory

        dexhand = DexHandFactory.create_hand("sharpa", args.side)
        dataset = ManipDataFactory.create_data(
            manipdata_type="hotracker",
            side=args.side,
            device=args.device,
            dexhand=dexhand,
            max_seq_len=1200,
            mujoco2gym_transf=torch.eye(4, device=args.device),
        )
        item = dataset[args.sample_id]
        check(Path(item["data_path"]).resolve() == sample_dir.resolve(), "HOTracker __getitem__ data_path matches", failures)
        check("obj_urdf_path" in item and str(item["obj_urdf_path"]).endswith("scan.urdf"), "HOTracker resolves scan.urdf", failures)
    except Exception as exc:
        check(False, f"HOTracker deep-load failed: {exc}", failures)


def main() -> None:
    args = parse_args()
    sample_dir, failures = validate_files(args)
    if args.deep_load:
        deep_load_sample(args, sample_dir, failures)

    if failures:
        print("\nValidation failed:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("\nValidation passed.")


if __name__ == "__main__":
    main()
