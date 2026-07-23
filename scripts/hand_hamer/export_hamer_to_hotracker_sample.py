#!/usr/bin/env python3
"""Convert HaMeR exports into a minimal HO-Tracker sample directory.

This creates left_hand.pkl/right_hand.pkl and left_obj.pkl/right_obj.pkl in the
schema consumed by main/dataset/ho_tracker.py. The output is intentionally a
bridge: monocular HaMeR coordinates are camera-relative unless the upstream
trajectory has already been aligned; multiview fused coordinates are written as
the hand joint trajectory and reuse a reference mono MANO pose/betas.
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


HOTRACKER_JOINT_NAMES = [
    "index_proximal",
    "index_intermediate",
    "index_distal",
    "index_tip",
    "middle_proximal",
    "middle_intermediate",
    "middle_distal",
    "middle_tip",
    "pinky_proximal",
    "pinky_intermediate",
    "pinky_distal",
    "pinky_tip",
    "ring_proximal",
    "ring_intermediate",
    "ring_distal",
    "ring_tip",
    "thumb_proximal",
    "thumb_intermediate",
    "thumb_distal",
    "thumb_tip",
]

# HaMeR/MANO output order used by the demo export:
# 0 wrist, 1-4 index, 5-8 middle, 9-12 pinky, 13-16 ring, 17-20 thumb.
HOTRACKER_TO_HAMER_IDX = {
    "index_proximal": 1,
    "index_intermediate": 2,
    "index_distal": 3,
    "index_tip": 4,
    "middle_proximal": 5,
    "middle_intermediate": 6,
    "middle_distal": 7,
    "middle_tip": 8,
    "pinky_proximal": 9,
    "pinky_intermediate": 10,
    "pinky_distal": 11,
    "pinky_tip": 12,
    "ring_proximal": 13,
    "ring_intermediate": 14,
    "ring_distal": 15,
    "ring_tip": 16,
    "thumb_proximal": 17,
    "thumb_intermediate": 18,
    "thumb_distal": 19,
    "thumb_tip": 20,
}


def _as_str_array(x: np.ndarray) -> np.ndarray:
    return np.asarray([str(v) for v in x])


def _frame_number(frame_name: str) -> int:
    digits = "".join(ch for ch in frame_name if ch.isdigit())
    return int(digits) if digits else -1


def _rotmat_to_aa(rotmats: np.ndarray) -> np.ndarray:
    rotmats = np.asarray(rotmats, dtype=np.float32)
    return R.from_matrix(rotmats.reshape(-1, 3, 3)).as_rotvec().reshape(rotmats.shape[:-2] + (3,)).astype(np.float32)


def _select_one_hand_per_frame(npz: np.lib.npyio.NpzFile, side: str) -> np.ndarray:
    want_right = 1 if side == "right" else 0
    is_right = np.asarray(npz["is_right"]).astype(np.int32)
    frame_names = _as_str_array(npz["frame_name"])
    person_ids = np.asarray(npz["person_id"]).astype(np.int32)

    candidates = np.where(is_right == want_right)[0]
    if candidates.size == 0:
        raise ValueError(f"No {side} hand predictions found in {npz.filename}")

    # Keep one prediction per frame. Prefer the smallest person_id for stability.
    chosen = []
    for frame in sorted(set(frame_names[candidates]), key=_frame_number):
        idxs = candidates[frame_names[candidates] == frame]
        idx = idxs[np.argmin(person_ids[idxs])]
        chosen.append(int(idx))
    return np.asarray(chosen, dtype=np.int64)


def _load_hamer_hand(npz_path: Path, side: str, max_frames: int | None) -> dict:
    npz = np.load(npz_path, allow_pickle=True)
    idx = _select_one_hand_per_frame(npz, side)
    if max_frames is not None and max_frames > 0:
        idx = idx[:max_frames]

    pred_joints = np.asarray(npz["pred_keypoints_3d"], dtype=np.float32)[idx]
    cam_t = np.asarray(npz["cam_t_full"], dtype=np.float32)[idx]
    is_right = np.asarray(npz["is_right"], dtype=np.int32)[idx]

    # Match the sign convention used for full-frame rendering/export.
    sign = (2 * is_right.astype(np.float32) - 1.0).reshape(-1, 1, 1)
    pred_joints_full = pred_joints.copy()
    pred_joints_full[:, :, 0:1] *= sign
    joints_worldish = pred_joints_full + cam_t[:, None, :]

    wrist_pos = joints_worldish[:, 0].astype(np.float32)
    wrist_rot = _rotmat_to_aa(np.asarray(npz["mano_global_orient_rotmat"], dtype=np.float32)[idx, 0])
    hand_pose_aa = _rotmat_to_aa(np.asarray(npz["mano_hand_pose_rotmat"], dtype=np.float32)[idx])
    mano_pose = np.concatenate([wrist_rot[:, None, :], hand_pose_aa], axis=1).astype(np.float32)
    mano_betas = np.asarray(npz["mano_betas"], dtype=np.float32)[idx]
    mano_tsl = wrist_pos.copy().astype(np.float32)

    mano_joints = {}
    for name in HOTRACKER_JOINT_NAMES:
        mano_joints[name] = joints_worldish[:, HOTRACKER_TO_HAMER_IDX[name]].astype(np.float32)

    return {
        "wrist_pos": wrist_pos,
        "wrist_rot": wrist_rot.astype(np.float32),
        "mano_joints": mano_joints,
        "mano_pose": mano_pose,
        "mano_betas": mano_betas,
        "mano_tsl": mano_tsl,
        "description": "HaMeR raw baseline; coordinates are HaMeR camera-relative unless aligned later",
    }


def _pack_hand_from_joints(
    joints_worldish: np.ndarray,
    mano_global_orient_rotmat: np.ndarray,
    mano_hand_pose_rotmat: np.ndarray,
    mano_betas: np.ndarray,
    description: str,
    max_frames: int | None,
) -> dict:
    joints_worldish = np.asarray(joints_worldish, dtype=np.float32)
    mano_global_orient_rotmat = np.asarray(mano_global_orient_rotmat, dtype=np.float32)
    mano_hand_pose_rotmat = np.asarray(mano_hand_pose_rotmat, dtype=np.float32)
    mano_betas = np.asarray(mano_betas, dtype=np.float32)

    length = min(
        joints_worldish.shape[0],
        mano_global_orient_rotmat.shape[0],
        mano_hand_pose_rotmat.shape[0],
        mano_betas.shape[0],
    )
    if max_frames is not None and max_frames > 0:
        length = min(length, max_frames)
    joints_worldish = joints_worldish[:length]
    mano_global_orient_rotmat = mano_global_orient_rotmat[:length]
    mano_hand_pose_rotmat = mano_hand_pose_rotmat[:length]
    mano_betas = mano_betas[:length]

    wrist_pos = joints_worldish[:, 0].astype(np.float32)
    wrist_rot = _rotmat_to_aa(mano_global_orient_rotmat[:, 0])
    hand_pose_aa = _rotmat_to_aa(mano_hand_pose_rotmat)
    mano_pose = np.concatenate([wrist_rot[:, None, :], hand_pose_aa], axis=1).astype(np.float32)
    mano_tsl = wrist_pos.copy().astype(np.float32)

    mano_joints = {}
    for name in HOTRACKER_JOINT_NAMES:
        mano_joints[name] = joints_worldish[:, HOTRACKER_TO_HAMER_IDX[name]].astype(np.float32)

    return {
        "wrist_pos": wrist_pos,
        "wrist_rot": wrist_rot.astype(np.float32),
        "mano_joints": mano_joints,
        "mano_pose": mano_pose,
        "mano_betas": mano_betas.astype(np.float32),
        "mano_tsl": mano_tsl,
        "description": description,
    }


def _load_enhanced_hand(npz_path: Path, side: str, max_frames: int | None) -> dict:
    npz = np.load(npz_path, allow_pickle=True)
    if "is_right" in npz.files:
        is_right = np.asarray(npz["is_right"], dtype=np.int32)
        if is_right.size:
            majority_right = int(np.nanmean(is_right.astype(np.float32)) >= 0.5)
            want_right = 1 if side == "right" else 0
            if majority_right != want_right:
                raise ValueError(f"Enhanced track side mismatch for {npz_path}: requested {side}, is_right majority={majority_right}")
    joints = np.asarray(npz["joints3d_hamer_enhanced"], dtype=np.float32)
    return _pack_hand_from_joints(
        joints,
        npz["mano_global_orient_rotmat"],
        npz["mano_hand_pose_rotmat"],
        npz["mano_betas"],
        "HaMeR mono enhanced track; joints are selected/interpolated/smoothed camera-relative trajectory",
        max_frames,
    )


def _load_multiview_hand(npz_path: Path, reference_npz_path: Path, max_frames: int | None) -> dict:
    npz = np.load(npz_path, allow_pickle=True)
    ref = np.load(reference_npz_path, allow_pickle=True)
    if "joints3d_world_fused" in npz:
        joints = np.asarray(npz["joints3d_world_fused"], dtype=np.float32)
    elif "joints3d_world_smoothed" in npz:
        joints = np.asarray(npz["joints3d_world_smoothed"], dtype=np.float32)
    else:
        raise KeyError(f"{npz_path} has no joints3d_world_fused/smoothed")

    return _pack_hand_from_joints(
        joints,
        ref["mano_global_orient_rotmat"],
        ref["mano_hand_pose_rotmat"],
        ref["mano_betas"],
        f"HaMeR multiview fused joints from {npz_path.name}; MANO pose/betas copied from reference mono track {reference_npz_path}",
        max_frames,
    )


def _read_object_trajectory_from_hdf5(hdf5_path: Path, length: int) -> np.ndarray | None:
    if not hdf5_path.exists():
        return None
    try:
        import h5py  # type: ignore
    except Exception:
        return None

    with h5py.File(hdf5_path, "r") as f:
        for key in ["obj", "obj_lh", "obj_rh"]:
            path = f"/{key}/pose/obj_transf"
            mask_path = f"/{key}/pose/mask"
            if path in f:
                traj = np.asarray(f[path], dtype=np.float32)
                if mask_path in f:
                    mask = np.asarray(f[mask_path]).astype(bool)
                    if mask.shape[0] == traj.shape[0] and np.any(mask):
                        # Preserve sequence length; invalid frames become previous valid pose.
                        valid = np.where(mask)[0]
                        first_valid = valid[0]
                        for i in range(first_valid):
                            traj[i] = traj[first_valid]
                        last = first_valid
                        for i in range(first_valid, traj.shape[0]):
                            if mask[i]:
                                last = i
                            else:
                                traj[i] = traj[last]
                return traj[:length]
    return None


def _make_obj_data(hdf5_path: Path, length: int) -> dict:
    traj = _read_object_trajectory_from_hdf5(hdf5_path, length)
    if traj is None or traj.shape[0] == 0:
        traj = np.repeat(np.eye(4, dtype=np.float32)[None], length, axis=0)
    if traj.shape[0] < length:
        pad = np.repeat(traj[-1:,...], length - traj.shape[0], axis=0)
        traj = np.concatenate([traj, pad], axis=0)
    return {"obj_trajectory": traj[:length].astype(np.float32)}


def _copy_urdf(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Template URDF dir not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export HaMeR npz to a minimal HO-Tracker sample")
    parser.add_argument("--root", default="/root/PIteam/HO-Tracker-Baseline-Challenge")
    parser.add_argument("--session", default="weigh_bread__left__2026_0701_0046_02")
    parser.add_argument("--camera", default="camera_side_1")
    parser.add_argument(
        "--source-kind",
        choices=["baseline", "enhanced", "multiview"],
        default="baseline",
        help="Which exported track format to convert.",
    )
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--sample-id", default="hamer_weigh_bread@0")
    parser.add_argument("--data-type", default="h1o1", choices=["h1o1", "h2o1", "h2o2"])
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all selected frames")
    parser.add_argument("--template-sample", default="", help="Default: left->0f900@0, right->9588d@0")
    parser.add_argument("--hamer-npz", default="")
    parser.add_argument("--reference-enhanced-npz", default="", help="Reference mono track for multiview MANO pose/betas")
    parser.add_argument("--reference-camera", default="", help="Reference camera for multiview; defaults to --camera")
    parser.add_argument("--human-demo-hdf5", default="")
    parser.add_argument("--out-dir", default="")
    return parser.parse_args()


def _default_template_sample(data_type: str, side: str) -> str:
    if data_type == "h2o2":
        return "d6fe3@0"
    return "0f900@0" if side == "left" else "9588d@0"


def _resolve_enhanced_npz(root: Path, session: str, camera: str) -> Path:
    candidates = [
        root / "outputs" / "hand_hamer_enhanced" / session / "traj_mono_enhanced" / camera / "mono_track_enhanced.npz",
        root / "outputs" / "hand_hamer_enhanced" / "traj_mono_enhanced" / session / camera / "mono_track_enhanced.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    side = args.side
    max_frames = args.max_frames if args.max_frames > 0 else None

    if args.hamer_npz:
        hamer_npz = Path(args.hamer_npz)
    elif args.source_kind == "baseline":
        hamer_npz = root / "outputs" / "hand_hamer" / args.session / "traj_raw" / args.camera / "hamer_raw_predictions.npz"
    elif args.source_kind == "enhanced":
        hamer_npz = _resolve_enhanced_npz(root, args.session, args.camera)
    else:
        hamer_npz = root / "outputs" / "hand_hamer_multiview_fused" / args.session / "traj" / "fused_hand_trajectory.npz"

    human_demo_hdf5 = Path(args.human_demo_hdf5) if args.human_demo_hdf5 else root / "data" / "human_demo" / args.session / "pose_3d.hdf5"
    out_dir = Path(args.out_dir) if args.out_dir else root / "data" / "HO-Tracker" / "data" / f"{args.split}_sample" / args.data_type / args.sample_id
    template_sample = args.template_sample or _default_template_sample(args.data_type, side)
    template_dir = root / "data" / "HO-Tracker" / "data" / f"{args.split}_sample" / args.data_type / template_sample / f"{side}_urdf"

    if not hamer_npz.exists():
        raise FileNotFoundError(f"HaMeR npz not found: {hamer_npz}")

    if args.source_kind == "baseline":
        hand_data = _load_hamer_hand(hamer_npz, side, max_frames)
    elif args.source_kind == "enhanced":
        hand_data = _load_enhanced_hand(hamer_npz, side, max_frames)
    else:
        reference_camera = args.reference_camera or args.camera
        reference_npz = (
            Path(args.reference_enhanced_npz)
            if args.reference_enhanced_npz
            else _resolve_enhanced_npz(root, args.session, reference_camera)
        )
        if not reference_npz.exists():
            raise FileNotFoundError(f"Reference enhanced npz not found for multiview MANO pose/betas: {reference_npz}")
        hand_data = _load_multiview_hand(hamer_npz, reference_npz, max_frames)

    length = int(hand_data["wrist_pos"].shape[0])
    obj_data = _make_obj_data(human_demo_hdf5, length)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{side}_hand.pkl", "wb") as f:
        pickle.dump(hand_data, f)
    with open(out_dir / f"{side}_obj.pkl", "wb") as f:
        pickle.dump(obj_data, f)
    _copy_urdf(template_dir, out_dir / f"{side}_urdf")

    print(f"Wrote sample: {out_dir}")
    print(f"  hand: {out_dir / f'{side}_hand.pkl'}")
    print(f"  obj:  {out_dir / f'{side}_obj.pkl'}")
    print(f"  urdf: {out_dir / f'{side}_urdf'}")
    print(f"  frames: {length}")
    print(f"  source kind: {args.source_kind}")
    print(f"  source npz: {hamer_npz}")
    print(f"  object hdf5: {human_demo_hdf5} ({'used if h5py installed, otherwise identity fallback'})")


if __name__ == "__main__":
    main()
