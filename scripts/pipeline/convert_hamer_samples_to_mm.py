#!/usr/bin/env python3
"""Create millimeter-scaled copies of hamer HO-Tracker samples.

This is intentionally non-destructive: input directories such as
`hamer_enhanced_xxx@0` become `hamer_enhanced_xxx_mm@0`.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path

import numpy as np


SPATIAL_HAND_KEYS = ("wrist_pos", "mano_tsl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scale hamer HO-Tracker samples from meter-like units to millimeters.")
    parser.add_argument(
        "--sample-root",
        default="/root/PIteam/HO-Tracker-Baseline-Challenge/data/HO-Tracker/data/test_sample/h1o1",
    )
    parser.add_argument("--pattern", default="hamer_*@0")
    parser.add_argument("--factor", type=float, default=1000.0)
    parser.add_argument("--suffix", default="_mm")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def output_name(name: str, suffix: str) -> str:
    if "@" in name:
        stem, rest = name.rsplit("@", 1)
        return f"{stem}{suffix}@{rest}"
    return f"{name}{suffix}"


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def dump_pickle(path: Path, data) -> None:
    with open(path, "wb") as f:
        pickle.dump(data, f)


def scale_hand_pkl(path: Path, factor: float) -> None:
    data = load_pickle(path)
    for key in SPATIAL_HAND_KEYS:
        if key in data:
            data[key] = (np.asarray(data[key], dtype=np.float32) * factor).astype(np.float32)
    if "mano_joints" in data:
        data["mano_joints"] = {
            key: (np.asarray(value, dtype=np.float32) * factor).astype(np.float32)
            for key, value in data["mano_joints"].items()
        }
    desc = str(data.get("description", ""))
    data["description"] = (desc + f"; spatial positions scaled by {factor:g} to millimeters").strip("; ")
    dump_pickle(path, data)


def scale_obj_pkl(path: Path, factor: float) -> None:
    data = load_pickle(path)
    if "obj_trajectory" in data:
        traj = np.asarray(data["obj_trajectory"], dtype=np.float32).copy()
        if traj.ndim == 3 and traj.shape[1:] == (4, 4):
            traj[:, :3, 3] *= factor
            data["obj_trajectory"] = traj.astype(np.float32)
    dump_pickle(path, data)


def scale_obj_text(path: Path, factor: float) -> None:
    lines = path.read_text(errors="ignore").splitlines()
    out = []
    for line in lines:
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    xyz = [float(parts[i]) * factor for i in range(1, 4)]
                    out.append("v " + " ".join(f"{v:.9g}" for v in xyz) + (" " + " ".join(parts[4:]) if len(parts) > 4 else ""))
                    continue
                except ValueError:
                    pass
        out.append(line)
    path.write_text("\n".join(out) + "\n")


def scale_ascii_ply(path: Path, factor: float) -> None:
    raw = path.read_bytes()
    if b"format ascii" not in raw[:256]:
        return
    text = raw.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    header_end = None
    vertex_count = 0
    for i, line in enumerate(lines):
        if line.startswith("element vertex "):
            vertex_count = int(line.split()[-1])
        if line == "end_header":
            header_end = i
            break
    if header_end is None or vertex_count <= 0:
        return
    out = lines[: header_end + 1]
    for j, line in enumerate(lines[header_end + 1 :], start=0):
        if j < vertex_count:
            parts = line.split()
            if len(parts) >= 3:
                try:
                    xyz = [float(parts[i]) * factor for i in range(3)]
                    out.append(" ".join(f"{v:.9g}" for v in xyz) + (" " + " ".join(parts[3:]) if len(parts) > 3 else ""))
                    continue
                except ValueError:
                    pass
        out.append(line)
    path.write_text("\n".join(out) + "\n")


def scale_meshes(sample_dir: Path, factor: float) -> None:
    for path in sample_dir.rglob("*.obj"):
        scale_obj_text(path, factor)
    for path in sample_dir.rglob("*.ply"):
        scale_ascii_ply(path, factor)


def convert_sample(src: Path, dst: Path, factor: float, overwrite: bool, dry_run: bool) -> None:
    print(f"{src.name} -> {dst.name}")
    if dry_run:
        return
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists, pass --overwrite: {dst}")
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for hand_path in list(dst.glob("*_hand.pkl")):
        scale_hand_pkl(hand_path, factor)
    for obj_path in list(dst.glob("*_obj.pkl")):
        scale_obj_pkl(obj_path, factor)
    scale_meshes(dst, factor)


def main() -> None:
    args = parse_args()
    sample_root = Path(args.sample_root)
    samples = [
        path
        for path in sorted(sample_root.glob(args.pattern))
        if path.is_dir() and args.suffix not in path.name.rsplit("@", 1)[0]
    ]
    if not samples:
        raise SystemExit(f"No samples found under {sample_root} matching {args.pattern}")
    for src in samples:
        dst = sample_root / output_name(src.name, args.suffix)
        convert_sample(src, dst, args.factor, args.overwrite, args.dry_run)
    print(f"Converted {len(samples)} samples with factor={args.factor:g}")


if __name__ == "__main__":
    main()
