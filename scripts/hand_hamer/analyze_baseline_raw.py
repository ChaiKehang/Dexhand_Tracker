#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from postprocess_hamer_traj import (  # noqa: E402
    MANO_SKELETON_EDGES,
    _discover_frames,
    _image_size,
    _json_default,
)
from postprocess_hamer_tracks import (  # noqa: E402
    _build_failure_json,
    _collect_selected,
    _compute_scores,
    _infer_session_camera,
    _load_intrinsics,
    _quality_flags,
    _save_json,
    _select_track,
    _target_hand_from_auto,
    _write_summary_csv,
)


def _safe_mean(values):
    values = np.asarray(values, dtype=np.float32)
    return float(np.nanmean(values)) if np.isfinite(values).any() else None


def _safe_median(values):
    values = np.asarray(values, dtype=np.float32)
    return float(np.nanmedian(values)) if np.isfinite(values).any() else None


def _safe_cv(values):
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    mean = float(np.nanmean(values))
    if abs(mean) < 1e-8:
        return None
    return float(np.nanstd(values) / abs(mean))


def _bone_length_cv_mean(joints, valid):
    joints = np.asarray(joints, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if joints.ndim != 3 or joints.shape[1] < 21:
        return None
    cvs = []
    for i, j in MANO_SKELETON_EDGES:
        length = np.linalg.norm(joints[:, i, :] - joints[:, j, :], axis=1)
        cv = _safe_cv(length[valid])
        if cv is not None:
            cvs.append(cv)
    return float(np.nanmean(cvs)) if cvs else None


def _wrist_velocity_spike_count(joints, valid, multiplier):
    joints = np.asarray(joints, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if joints.ndim != 3 or joints.shape[0] < 3:
        return 0
    wrist = joints[:, 0, :]
    vel = np.full((joints.shape[0] - 1,), np.nan, dtype=np.float32)
    for t in range(1, joints.shape[0]):
        if valid[t] and valid[t - 1] and np.isfinite(wrist[t]).all() and np.isfinite(wrist[t - 1]).all():
            vel[t - 1] = float(np.linalg.norm(wrist[t] - wrist[t - 1]))
    values = vel[np.isfinite(vel)]
    if values.size < 4:
        return 0
    med = float(np.nanmedian(values))
    if med <= 1e-8:
        return 0
    return int(np.sum(values > multiplier * med))


def _frame_quality_rows(frame_ids, frame_names, valid_raw, selected, assoc_cost, assoc_uncertain, side_mismatch, scores, flags):
    rows = []
    for t, name in enumerate(frame_names):
        rows.append(
            {
                "frame_id": int(frame_ids[t]),
                "frame_name": str(name),
                "valid_raw": int(bool(valid_raw[t])),
                "selected_detection_index": int(selected[t]),
                "single_confidence": float(scores["single_confidence"][t]),
                "detection_score": float(scores["detection_score"][t]),
                "temporal_score": float(scores["temporal_score"][t]),
                "kinematic_score": float(scores["kinematic_score"][t]),
                "reprojection_score": float(scores["reprojection_score"][t]),
                "mask_score": float(scores["mask_score"][t]),
                "reprojection_error_px": "" if not np.isfinite(scores["reprojection_error_px"][t]) else float(scores["reprojection_error_px"][t]),
                "assoc_cost": "" if not np.isfinite(assoc_cost[t]) else float(assoc_cost[t]),
                "association_uncertain": int(bool(assoc_uncertain[t])),
                "side_mismatch": int(bool(side_mismatch[t])),
                "quality_flags": str(flags[t]),
            }
        )
    return rows


def _write_frame_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "frame_id",
        "frame_name",
        "valid_raw",
        "selected_detection_index",
        "single_confidence",
        "detection_score",
        "temporal_score",
        "kinematic_score",
        "reprojection_score",
        "mask_score",
        "reprojection_error_px",
        "assoc_cost",
        "association_uncertain",
        "side_mismatch",
        "quality_flags",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    raw = np.load(args.raw_npz, allow_pickle=True)
    session, camera = args.session, args.camera
    if not session or not camera:
        inferred_session, inferred_camera = _infer_session_camera(args.raw_npz, args.frame_dir, args.camera_calib_dir)
        session = session or inferred_session
        camera = camera or inferred_camera

    frames = _discover_frames(raw["frame_name"], args.frame_dir)
    if not frames:
        raise RuntimeError("No frames discovered from raw_npz or frame_dir")
    image_size = _image_size(args.frame_dir, frames[0][0])
    if image_size is None:
        image_size = (1280, 720)

    intr, intr_path = _load_intrinsics(
        args.camera_calib_dir,
        args.cam_intr,
        args.use_hamer_default_camera,
        image_size,
        args.default_focal_length,
    )
    target_hand, target_warning = _target_hand_from_auto(args.target_hand, session, args.human_demo_root, raw)

    selected, assoc_cost, assoc_uncertain, side_mismatch = _select_track(
        raw,
        frames,
        intr,
        image_size,
        target_hand,
        args.invalid_assoc_cost,
        args.uncertain_assoc_cost,
    )
    valid_raw = selected >= 0
    data = _collect_selected(raw, frames, selected, intr, image_size)
    scores = _compute_scores(data, valid_raw, target_hand, image_size, args.mask_dir, frames)
    flags = _quality_flags(
        valid_raw,
        valid_raw,
        np.zeros_like(valid_raw, dtype=bool),
        scores["single_confidence"],
        assoc_uncertain,
        side_mismatch,
        scores,
        args.low_confidence,
    )

    frame_ids = np.asarray([fid for _, fid in frames], dtype=np.int32)
    frame_names = np.asarray([name for name, _ in frames])
    track = {
        "frame_id": frame_ids,
        "frame_name": frame_names,
        "valid_raw": valid_raw.astype(bool),
        "valid_enhanced": valid_raw.astype(bool),
        "is_interpolated": np.zeros_like(valid_raw, dtype=bool),
        "selected_detection_index": selected.astype(np.int32),
        "single_confidence": scores["single_confidence"].astype(np.float32),
        "target_hand": np.asarray(target_hand),
        "quality_flags": flags.astype(str),
    }
    failure_frames = _build_failure_json(track, scores)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "session": session,
        "camera": camera,
        "target_hand": target_hand,
        "method": "baseline_raw",
        "raw_npz": str(args.raw_npz),
        "camera_intrinsics": str(intr_path),
        "num_frames": int(len(frames)),
        "valid_raw_frames": int(valid_raw.sum()),
        "valid_raw_ratio": float(valid_raw.mean()) if len(valid_raw) else 0.0,
        "low_confidence_frame_count": int(((scores["single_confidence"] < args.low_confidence) & valid_raw).sum()),
        "association_uncertain_count": int(assoc_uncertain.sum()),
        "side_mismatch_count": int(side_mismatch.sum()),
        "single_confidence_mean": _safe_mean(scores["single_confidence"]),
        "single_confidence_median": _safe_median(scores["single_confidence"]),
        "reprojection_error_px_median": _safe_median(scores["reprojection_error_px"]),
        "bone_length_cv_mean": _bone_length_cv_mean(data["joints_cam"], valid_raw),
        "wrist_velocity_spike_count": _wrist_velocity_spike_count(data["joints_cam"], valid_raw, args.velocity_spike_multiplier),
        "failure_count": len(failure_frames),
        "warning": target_warning or "",
        "notes": "Baseline raw evaluation only. No smoothing, interpolation, or enhanced trajectory repair is applied.",
    }

    _save_json(out_dir / "baseline_failure_frames.json", {
        "session": session,
        "camera": camera,
        "target_hand": target_hand,
        "failure_count": len(failure_frames),
        "frames": failure_frames,
        "warning": target_warning,
    })
    _save_json(out_dir / "baseline_quality_summary.json", summary)
    _write_summary_csv(out_dir / "baseline_quality_summary.csv", summary)
    rows = _frame_quality_rows(frame_ids, frame_names, valid_raw, selected, assoc_cost, assoc_uncertain, side_mismatch, scores, flags)
    _write_frame_csv(out_dir / "baseline_frame_quality.csv", rows)

    print(f"Wrote {out_dir / 'baseline_quality_summary.json'}")
    print(f"Wrote {out_dir / 'baseline_failure_frames.json'}")
    print(f"Wrote {out_dir / 'baseline_frame_quality.csv'}")
    print(f"valid_raw={summary['valid_raw_frames']}/{summary['num_frames']} failures={summary['failure_count']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate baseline raw HaMeR predictions without smoothing or interpolation.")
    parser.add_argument("--raw_npz", required=True)
    parser.add_argument("--frame_dir", required=True)
    parser.add_argument("--mask_dir", default="")
    parser.add_argument("--camera_calib_dir", default="")
    parser.add_argument("--cam_intr", default="")
    parser.add_argument("--use_hamer_default_camera", action="store_true", default=True)
    parser.add_argument("--default_focal_length", type=float, default=0.0)
    parser.add_argument("--session", default="")
    parser.add_argument("--camera", default="")
    parser.add_argument("--human_demo_root", default="data/human_demo")
    parser.add_argument("--target_hand", choices=["auto", "left", "right", "unknown"], default="auto")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--low_confidence", type=float, default=0.50)
    parser.add_argument("--uncertain_assoc_cost", type=float, default=0.45)
    parser.add_argument("--invalid_assoc_cost", type=float, default=0.70)
    parser.add_argument("--velocity_spike_multiplier", type=float, default=5.0)
    main(parser.parse_args())
