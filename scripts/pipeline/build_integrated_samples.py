#!/usr/bin/env python3
"""Build an integrated HO-Tracker sample from hand pkl and object assets."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np


MASS_BY_OBJECT = {
    "bread": 0.12,
    "bottle": 0.35,
    "bottle_a": 0.35,
    "bottle_b": 0.35,
    "pipette": 0.05,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an integrated HO-Tracker sample.")
    parser.add_argument("--root", default="/root/PIteam/HO-Tracker-Baseline-Challenge")
    parser.add_argument("--third-part-root", default="/root/third_part")
    parser.add_argument("--session", required=True)
    parser.add_argument("--hand-method", choices=["baseline", "enhanced", "multiview"], required=True)
    parser.add_argument("--object-name", required=True)
    parser.add_argument("--data-type", choices=["h1o1", "h2o1", "h2o2"], default="h1o1")
    parser.add_argument("--side", choices=["left", "right"], required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--sample-id", default="")
    parser.add_argument("--source-sample-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument(
        "--object-traj-source",
        choices=["auto", "hdf5", "third_part", "hamer", "identity"],
        default="auto",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def dump_pickle(path: Path, data: dict) -> None:
    with open(path, "wb") as f:
        pickle.dump(data, f)


def finite_nonzero_trajectory(traj: np.ndarray) -> bool:
    return np.isfinite(traj).all() and bool(np.any(np.abs(traj) > 1e-8))


def fit_length(traj: np.ndarray, length: int) -> np.ndarray:
    traj = np.asarray(traj, dtype=np.float32)
    if traj.ndim != 3 or traj.shape[1:] != (4, 4):
        raise ValueError(f"Expected trajectory shape (T,4,4), got {traj.shape}")
    if traj.shape[0] == 0:
        return np.repeat(np.eye(4, dtype=np.float32)[None], length, axis=0)
    if traj.shape[0] >= length:
        return traj[:length].astype(np.float32)
    pad = np.repeat(traj[-1:, ...], length - traj.shape[0], axis=0)
    return np.concatenate([traj, pad], axis=0).astype(np.float32)


def fill_invalid_by_mask(traj: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    traj = np.asarray(traj, dtype=np.float32).copy()
    if mask is None:
        return traj
    mask = np.asarray(mask).astype(bool)
    if mask.shape[0] != traj.shape[0] or not np.any(mask):
        return traj

    valid = np.where(mask)[0]
    first = int(valid[0])
    traj[:first] = traj[first]
    last = first
    for i in range(first, traj.shape[0]):
        if mask[i]:
            last = i
        else:
            traj[i] = traj[last]
    return traj


def load_hdf5_object_trajectory(path: Path, side: str, length: int, data_type: str) -> tuple[np.ndarray | None, str]:
    if not path.exists():
        return None, f"missing {path}"
    try:
        import h5py
    except Exception as exc:  # pragma: no cover - depends on env
        return None, f"h5py unavailable: {exc}"

    preferred_keys = []
    if data_type == "h2o2":
        preferred_keys.append("obj_lh" if side == "left" else "obj_rh")
    preferred_keys.extend(["obj", "obj_lh", "obj_rh"])

    with h5py.File(path, "r") as f:
        for key in preferred_keys:
            pose_key = f"{key}/pose/obj_transf"
            if pose_key not in f:
                continue
            traj = np.asarray(f[pose_key], dtype=np.float32)
            mask_key = f"{key}/pose/mask"
            mask = np.asarray(f[mask_key]).astype(bool) if mask_key in f else None
            traj = fill_invalid_by_mask(traj, mask)
            if finite_nonzero_trajectory(traj):
                return fit_length(traj, length), f"hdf5:{path}:{key}"
            if mask is not None and not np.any(mask):
                continue
            if np.isfinite(traj).all() and np.any(np.abs(traj) > 1e-8):
                return fit_length(traj, length), f"hdf5:{path}:{key}"
    return None, f"no finite nonzero object trajectory in {path}"


def load_third_part_object_trajectory(path: Path, length: int) -> tuple[np.ndarray | None, str]:
    if not path.exists():
        return None, f"missing {path}"
    traj = np.load(path)
    if not finite_nonzero_trajectory(traj):
        return None, f"invalid or all-zero {path}"
    return fit_length(traj, length), f"third_part:{path}"


def load_hamer_object_trajectory(path: Path, length: int) -> tuple[np.ndarray | None, str]:
    if not path.exists():
        return None, f"missing {path}"
    data = load_pickle(path)
    if "obj_trajectory" not in data:
        return None, f"missing obj_trajectory in {path}"
    traj = fit_length(np.asarray(data["obj_trajectory"], dtype=np.float32), length)
    if not np.isfinite(traj).all():
        return None, f"non-finite obj_trajectory in {path}"
    return traj, f"hamer_sample:{path}"


def resolve_object_trajectory(
    args: argparse.Namespace,
    length: int,
    source_obj_path: Path,
) -> tuple[np.ndarray, str, list[str]]:
    root = Path(args.root)
    third_part_root = Path(args.third_part_root)
    hdf5_path = root / "data" / "human_demo" / args.session / "pose_3d.hdf5"
    third_part_path = third_part_root / "tmp_out" / args.object_name / "object_trajectory.npy"
    attempts: list[str] = []

    sources = (
        ["hdf5", "third_part", "hamer", "identity"]
        if args.object_traj_source == "auto"
        else [args.object_traj_source]
    )
    for source in sources:
        if source == "hdf5":
            traj, note = load_hdf5_object_trajectory(hdf5_path, args.side, length, args.data_type)
        elif source == "third_part":
            traj, note = load_third_part_object_trajectory(third_part_path, length)
        elif source == "hamer":
            traj, note = load_hamer_object_trajectory(source_obj_path, length)
        elif source == "identity":
            traj = np.repeat(np.eye(4, dtype=np.float32)[None], length, axis=0)
            note = "identity"
        else:
            raise ValueError(source)
        attempts.append(f"{source}: {note}")
        if traj is not None:
            return traj.astype(np.float32), note, attempts

    raise RuntimeError("No object trajectory source available:\n" + "\n".join(attempts))


def write_scan_urdf(path: Path, object_name: str) -> None:
    mass = MASS_BY_OBJECT.get(object_name, 0.15)
    content = f'''<?xml version="1.0" ?>
<robot name="scan">
  <link name="base">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{mass}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="scan.obj" scale="1 1 1"/>
      </geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="collision/collision.obj" scale="1 1 1"/>
      </geometry>
    </collision>
  </link>
</robot>
'''
    path.write_text(content)


def build_sample(args: argparse.Namespace) -> Path:
    root = Path(args.root)
    third_part_root = Path(args.third_part_root)
    sample_id = args.sample_id or f"pipeline_{args.hand_method}_{args.session}@0"
    side = args.side

    source_sample = (
        Path(args.source_sample_dir)
        if args.source_sample_dir
        else root
        / "data"
        / "HO-Tracker"
        / "data"
        / f"{args.split}_sample"
        / args.data_type
        / f"hamer_{args.hand_method}_{args.session}@0"
    )
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else root / "data" / "HO-Tracker" / "data" / f"{args.split}_sample" / args.data_type / sample_id
    )
    asset_dir = third_part_root / "tmp_assets" / args.object_name

    hand_src = source_sample / f"{side}_hand.pkl"
    obj_src = source_sample / f"{side}_obj.pkl"
    visual_src = asset_dir / "visual.obj"
    collision_src = asset_dir / "collision.obj"

    for required in [source_sample, hand_src, obj_src, visual_src, collision_src]:
        if not required.exists():
            raise FileNotFoundError(f"Missing required input: {required}")

    hand_data = load_pickle(hand_src)
    if "wrist_pos" not in hand_data:
        raise KeyError(f"{hand_src} missing wrist_pos")
    length = int(np.asarray(hand_data["wrist_pos"]).shape[0])
    obj_traj, obj_source, attempts = resolve_object_trajectory(args, length, obj_src)
    obj_data = {"obj_trajectory": obj_traj}

    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(hand_src, out_dir / f"{side}_hand.pkl")
    dump_pickle(out_dir / f"{side}_obj.pkl", obj_data)

    side_urdf = out_dir / f"{side}_urdf"
    collision_dir = side_urdf / "collision"
    collision_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(visual_src, side_urdf / "scan.obj")
    shutil.copy2(collision_src, collision_dir / "collision.obj")
    write_scan_urdf(side_urdf / "scan.urdf", args.object_name)

    manifest = {
        "sample_id": sample_id,
        "session": args.session,
        "hand_method": args.hand_method,
        "object_name": args.object_name,
        "data_type": args.data_type,
        "split": args.split,
        "side": side,
        "frame_count": length,
        "source_sample": str(source_sample),
        "hand_source": str(hand_src),
        "object_source": obj_source,
        "object_source_attempts": attempts,
        "asset_source": str(asset_dir),
        "urdf_contract": "top-level scan.obj + scan.urdf only; collision mesh stored under collision/collision.obj",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(f"Wrote integrated sample: {out_dir}")
    print(f"  sample_id: {sample_id}")
    print(f"  frames: {length}")
    print(f"  hand: {out_dir / f'{side}_hand.pkl'}")
    print(f"  obj: {out_dir / f'{side}_obj.pkl'}")
    print(f"  urdf: {side_urdf}")
    print(f"  object trajectory: {obj_source}")
    return out_dir


def main() -> None:
    args = parse_args()
    build_sample(args)


if __name__ == "__main__":
    main()
