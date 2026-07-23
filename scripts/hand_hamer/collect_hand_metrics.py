#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from postprocess_hamer_traj import MANO_SKELETON_EDGES, _json_default


CAMERA_NAMES = ["camera_side_1", "camera_side_2", "camera_top"]


def finite_ratio(arr):
    arr = np.asarray(arr)
    return float(np.isfinite(arr).mean()) if arr.size else 0.0


def safe_mean(arr):
    arr = np.asarray(arr, dtype=np.float32)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else None


def safe_median(arr):
    arr = np.asarray(arr, dtype=np.float32)
    return float(np.nanmedian(arr)) if np.isfinite(arr).any() else None


def safe_cv(arr):
    arr = np.asarray(arr, dtype=np.float32)
    valid = arr[np.isfinite(arr)]
    if valid.size < 2:
        return None
    mean = float(np.nanmean(valid))
    if abs(mean) < 1e-8:
        return None
    return float(np.nanstd(valid) / abs(mean))


def bone_length_cv(joints):
    joints = np.asarray(joints, dtype=np.float32)
    if joints.ndim != 3 or joints.shape[1] < 21:
        return None
    cvs = []
    for i, j in MANO_SKELETON_EDGES:
        length = np.linalg.norm(joints[:, i, :] - joints[:, j, :], axis=1)
        cv = safe_cv(length)
        if cv is not None:
            cvs.append(cv)
    return float(np.nanmean(cvs)) if cvs else None


def velocity_spikes(points, valid_mask=None, multiplier=5.0):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim < 2 or points.shape[0] < 3:
        return 0
    if valid_mask is None:
        valid_mask = np.isfinite(points.reshape(points.shape[0], -1)).all(axis=1)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    vel = np.full((points.shape[0] - 1,), np.nan, dtype=np.float32)
    for t in range(1, points.shape[0]):
        if valid_mask[t] and valid_mask[t - 1]:
            vel[t - 1] = float(np.linalg.norm(points[t] - points[t - 1]))
    valid = vel[np.isfinite(vel)]
    if valid.size < 4:
        return 0
    med = float(np.nanmedian(valid))
    if med <= 1e-8:
        return 0
    return int(np.sum(valid > multiplier * med))


def mask_area_cv(mask_area):
    mask_area = np.asarray(mask_area, dtype=np.float32)
    mask_area = mask_area[mask_area > 0]
    return safe_cv(mask_area)


def baseline_metrics(baseline_eval_root, session, camera):
    p = Path(baseline_eval_root) / session / camera / "baseline_quality_summary.json"
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    row = {
        "session": session,
        "camera": camera,
        "method": "baseline_raw",
        "num_frames": int(d.get("num_frames", 0)),
        "valid_raw_ratio": d.get("valid_raw_ratio"),
        "valid_track_ratio": d.get("valid_raw_ratio"),
        "single_confidence_mean": d.get("single_confidence_mean"),
        "single_confidence_median": d.get("single_confidence_median"),
        "hamer_vitpose_reprojection_error_median_px": d.get("reprojection_error_px_median"),
        "mask_area_cv": None,
        "bone_length_cv_mean": d.get("bone_length_cv_mean"),
        "wrist_velocity_spike_count": d.get("wrist_velocity_spike_count"),
        "interpolated_frame_count": 0,
        "failure_frame_count": d.get("failure_count"),
        "fused_reprojection_error_median_px": None,
        "triangulated_joint_ratio": None,
        "dropped_view_count": None,
        "view_occlusion_score_mean": None,
        "thumb_occlusion_score_mean": None,
        "thumb_occluded_frame_count": None,
        "joint_occluded_count": None,
    }
    return row


def mono_metrics(root, enhanced_root, session, camera):
    enhanced_root = Path(enhanced_root)
    candidates = [
        enhanced_root / session / "traj_mono_enhanced" / camera / "mono_track_enhanced.npz",
        enhanced_root / "traj_mono_enhanced" / session / camera / "mono_track_enhanced.npz",
    ]
    p = next((path for path in candidates if path.exists()), candidates[0])
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    valid_raw = np.asarray(d["valid_raw"], dtype=bool)
    valid_enh = np.asarray(d["valid_enhanced"], dtype=bool)
    wrist = np.asarray(d["joints3d_hamer_enhanced"], dtype=np.float32)[:, 0, :]
    row = {
        "session": session,
        "camera": camera,
        "method": "mono_enhanced",
        "num_frames": int(len(valid_enh)),
        "valid_raw_ratio": float(valid_raw.mean()) if len(valid_raw) else 0.0,
        "valid_track_ratio": float(valid_enh.mean()) if len(valid_enh) else 0.0,
        "single_confidence_mean": safe_mean(d["single_confidence"]),
        "single_confidence_median": safe_median(d["single_confidence"]),
        "hamer_vitpose_reprojection_error_median_px": safe_median(d["reprojection_error_px"]),
        "mask_area_cv": mask_area_cv(d["mask_area"]) if "mask_area" in d else None,
        "bone_length_cv_mean": bone_length_cv(d["joints3d_hamer_enhanced"]),
        "wrist_velocity_spike_count": velocity_spikes(wrist, valid_enh),
        "interpolated_frame_count": int(np.asarray(d["is_interpolated"], dtype=bool).sum()),
        "failure_frame_count": int((np.asarray(d["quality_flags"]).astype(str) != "ok").sum()),
        "fused_reprojection_error_median_px": None,
        "triangulated_joint_ratio": None,
        "dropped_view_count": None,
        "view_occlusion_score_mean": None,
        "thumb_occlusion_score_mean": None,
        "thumb_occluded_frame_count": None,
        "joint_occluded_count": None,
    }
    return row


def fused_metrics(multiview_root, session):
    p = Path(multiview_root) / session / "traj" / "fused_hand_trajectory.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    valid = np.asarray(d["valid_fused"], dtype=bool)
    joints = np.asarray(d["joints3d_world_smoothed"], dtype=np.float32)
    wrist = joints[:, 0, :]
    dropped = np.asarray(d["dropped_view_mask"], dtype=bool)
    joint_occluded = np.asarray(d["joint_occluded_mask"], dtype=bool) if "joint_occluded_mask" in d else None
    thumb_occluded = np.asarray(d["thumb_occluded_mask"], dtype=bool) if "thumb_occluded_mask" in d else None
    row = {
        "session": session,
        "camera": "all",
        "method": "multiview_fused",
        "num_frames": int(len(valid)),
        "valid_raw_ratio": None,
        "valid_track_ratio": float(valid.mean()) if len(valid) else 0.0,
        "single_confidence_mean": safe_mean(d["mono_single_confidence"]),
        "single_confidence_median": safe_median(d["mono_single_confidence"]),
        "hamer_vitpose_reprojection_error_median_px": None,
        "mask_area_cv": None,
        "bone_length_cv_mean": bone_length_cv(joints),
        "wrist_velocity_spike_count": velocity_spikes(wrist, valid),
        "interpolated_frame_count": None,
        "failure_frame_count": int((~valid).sum()),
        "fused_reprojection_error_median_px": safe_median(d["reprojection_error_px"]),
        "triangulated_joint_ratio": float(np.asarray(d["triangulated_joint_mask"], dtype=bool).mean()),
        "dropped_view_count": int(dropped.sum()),
        "view_occlusion_score_mean": safe_mean(d["view_occlusion_score"]) if "view_occlusion_score" in d else None,
        "thumb_occlusion_score_mean": safe_mean(d["thumb_occlusion_score"]) if "thumb_occlusion_score" in d else None,
        "thumb_occluded_frame_count": int(thumb_occluded.sum()) if thumb_occluded is not None else None,
        "joint_occluded_count": int(joint_occluded.sum()) if joint_occluded is not None else None,
    }
    return row


def discover_sessions(human_demo_root):
    root = Path(human_demo_root)
    return sorted([p.name for p in root.iterdir() if p.is_dir()])


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "session",
        "camera",
        "method",
        "num_frames",
        "valid_raw_ratio",
        "valid_track_ratio",
        "single_confidence_mean",
        "single_confidence_median",
        "hamer_vitpose_reprojection_error_median_px",
        "fused_reprojection_error_median_px",
        "triangulated_joint_ratio",
        "mask_area_cv",
        "bone_length_cv_mean",
        "wrist_velocity_spike_count",
        "interpolated_frame_count",
        "failure_frame_count",
        "dropped_view_count",
        "view_occlusion_score_mean",
        "thumb_occlusion_score_mean",
        "thumb_occluded_frame_count",
        "joint_occluded_count",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def main(args):
    rows = []
    sessions = args.sessions or discover_sessions(args.human_demo_root)
    for session in sessions:
        video_dir = Path(args.human_demo_root) / session / "video"
        cameras = sorted([p.stem for p in video_dir.glob("*.mkv")]) if video_dir.exists() else CAMERA_NAMES
        for camera in cameras:
            row = baseline_metrics(args.baseline_eval_root, session, camera)
            if row is not None:
                rows.append(row)
            row = mono_metrics(args.root, args.enhanced_root, session, camera)
            if row is not None:
                rows.append(row)
        row = fused_metrics(args.multiview_root, session)
        if row is not None:
            rows.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "hand_metrics_summary.csv", rows)
    with open(out_dir / "hand_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2, default=_json_default)
    print(f"Wrote {out_dir / 'hand_metrics_summary.csv'} ({len(rows)} rows)")
    print(f"Wrote {out_dir / 'hand_metrics_summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect hand reconstruction metrics for mono enhanced and multiview fused outputs.")
    parser.add_argument("--root", default="/root/PIteam/HO-Tracker-Baseline-Challenge")
    parser.add_argument("--human_demo_root", default="/root/PIteam/HO-Tracker-Baseline-Challenge/data/human_demo")
    parser.add_argument("--enhanced_root", default="/root/PIteam/HO-Tracker-Baseline-Challenge/outputs/hand_hamer_enhanced")
    parser.add_argument("--baseline_eval_root", default="/root/PIteam/HO-Tracker-Baseline-Challenge/outputs/hand_hamer_baseline_eval")
    parser.add_argument("--multiview_root", default="/root/PIteam/HO-Tracker-Baseline-Challenge/outputs/hand_hamer_multiview_fused")
    parser.add_argument("--out_dir", default="/root/PIteam/HO-Tracker-Baseline-Challenge/outputs/hand_hamer_metrics")
    parser.add_argument("--sessions", nargs="*", default=[])
    main(parser.parse_args())
