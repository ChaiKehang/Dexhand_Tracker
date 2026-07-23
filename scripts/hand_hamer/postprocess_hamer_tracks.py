#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from postprocess_hamer_traj import (  # noqa: E402
    MANO_SKELETON_EDGES,
    _bbox_area,
    _bbox_center,
    _bbox_iou,
    _discover_frames,
    _frame_id,
    _image_size,
    _json_default,
    _load_pickle_matrix,
    _local_to_cam,
    _project_cam_points,
    _read_session_side,
    _side_to_is_right,
    _smooth_array,
)


FINGER_EDGE_COLORS_BGR = [
    (0, 80, 255), (0, 80, 255), (0, 80, 255), (0, 80, 255),
    (0, 220, 255), (0, 220, 255), (0, 220, 255), (0, 220, 255),
    (40, 220, 40), (40, 220, 40), (40, 220, 40), (40, 220, 40),
    (255, 120, 20), (255, 120, 20), (255, 120, 20), (255, 120, 20),
    (200, 60, 255), (200, 60, 255), (200, 60, 255), (200, 60, 255),
]


def _infer_session_camera(raw_npz, frame_dir, camera_calib_dir):
    candidates = [Path(raw_npz), Path(frame_dir) if frame_dir else None, Path(camera_calib_dir) if camera_calib_dir else None]
    for path in candidates:
        if path is None:
            continue
        parts = path.parts
        if "traj_raw" in parts:
            idx = parts.index("traj_raw")
            if len(parts) > idx + 2:
                return parts[idx + 1], parts[idx + 2]
        if "frames" in parts:
            idx = parts.index("frames")
            if len(parts) > idx + 2:
                return parts[idx + 1], parts[idx + 2]
        if "camera_calib" in parts:
            idx = parts.index("camera_calib")
            if idx > 0 and len(parts) > idx + 1:
                return parts[idx - 1], parts[idx + 1]
    return "", ""


def _target_hand_from_auto(target_hand, session, human_demo_root, raw):
    if target_hand != "auto":
        return target_hand, None
    if session and human_demo_root:
        side, warning = _read_session_side(human_demo_root, session)
        if side in {"lh", "left"}:
            return "left", warning
        if side in {"rh", "right"}:
            return "right", warning
        if side in {"bih", "both"}:
            return "unknown", "bih session: keeping the higher-confidence single hand for this mono track"
        if warning:
            return "unknown", warning
    if "is_right" in raw:
        values = np.asarray(raw["is_right"], dtype=np.int32)
        if values.size:
            return "right" if int(np.round(np.nanmedian(values))) == 1 else "left", "target_hand inferred from raw is_right majority"
    return "unknown", "target_hand auto could not infer side"


def _default_hamer_intrinsics(image_size, default_focal_length):
    width, height = image_size
    focal = float(default_focal_length)
    if focal <= 0:
        focal = 5000.0 / 256.0 * float(max(width, height))
    return np.asarray(
        [
            [focal, 0.0, float(width) * 0.5],
            [0.0, focal, float(height) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _load_intrinsics(camera_calib_dir, cam_intr, use_hamer_default_camera, image_size, default_focal_length):
    if use_hamer_default_camera:
        return _default_hamer_intrinsics(image_size, default_focal_length), "hamer_default"
    if cam_intr:
        return _load_pickle_matrix(Path(cam_intr), expected_shape=(3, 3)), Path(cam_intr)
    if camera_calib_dir:
        path = Path(camera_calib_dir) / "cam_intr.pkl"
        return _load_pickle_matrix(path, expected_shape=(3, 3)), path
    raise ValueError("Need --camera_calib_dir or --cam_intr")


def _raw_array(raw, key, shape, fill=np.nan, dtype=np.float32):
    if key in raw:
        return np.asarray(raw[key], dtype=dtype)
    arr = np.empty(shape, dtype=dtype)
    arr.fill(fill)
    return arr


def _group_indices_by_frame(raw):
    groups = {}
    for idx, name in enumerate(np.asarray(raw["frame_name"]).astype(str)):
        groups.setdefault(name, []).append(idx)
    return groups


def _keypoint_center(points):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] == 0:
        return np.asarray([np.nan, np.nan], dtype=np.float32)
    xy = points[:, :2]
    if points.shape[1] >= 3:
        conf = points[:, 2]
        valid = np.isfinite(xy).all(axis=1) & (conf > 0.3)
    else:
        valid = np.isfinite(xy).all(axis=1)
    if not valid.any():
        return np.asarray([np.nan, np.nan], dtype=np.float32)
    return np.nanmean(xy[valid], axis=0).astype(np.float32)


def _extract_candidate(raw, idx, intr, image_size):
    is_right = int(raw["is_right"][idx]) if "is_right" in raw else 0
    bbox = np.asarray(raw["bbox_xyxy"][idx], dtype=np.float32)
    cam_t = np.asarray(raw["cam_t_full"][idx] if "cam_t_full" in raw else raw["pred_cam_t"][idx], dtype=np.float32)
    joints_local = np.asarray(raw["pred_keypoints_3d"][idx], dtype=np.float32)
    joints_cam = _local_to_cam(joints_local, cam_t, is_right)
    if "hamer_keypoints_2d_proj" in raw:
        hamer_proj = np.asarray(raw["hamer_keypoints_2d_proj"][idx], dtype=np.float32)
        hamer_2d = hamer_proj[:, :2]
    else:
        hamer_2d = _project_cam_points(joints_cam, intr)

    if "vitpose_keypoints_2d" in raw:
        vitpose = np.asarray(raw["vitpose_keypoints_2d"][idx], dtype=np.float32)
        if vitpose.shape[1] == 2:
            vitpose = np.concatenate([vitpose, np.ones((vitpose.shape[0], 1), dtype=np.float32)], axis=1)
    else:
        vitpose = np.concatenate([hamer_2d, np.zeros((hamer_2d.shape[0], 1), dtype=np.float32)], axis=1)

    return {
        "idx": idx,
        "is_right": is_right,
        "bbox": bbox,
        "cam_t": cam_t,
        "joints_local": joints_local,
        "joints_cam": joints_cam,
        "hamer_2d": hamer_2d,
        "vitpose": vitpose,
        "center": _bbox_center(bbox),
        "kpt_center": _keypoint_center(vitpose),
        "area": _bbox_area(bbox),
    }


def _candidate_assoc_cost(candidate, prev, desired_is_right, image_diag):
    if prev is None:
        return 0.0
    bbox_center_distance = np.linalg.norm(candidate["center"] - prev["center"]) / max(image_diag, 1.0)
    if np.isfinite(candidate["kpt_center"]).all() and np.isfinite(prev["kpt_center"]).all():
        keypoint_distance = np.linalg.norm(candidate["kpt_center"] - prev["kpt_center"]) / max(image_diag, 1.0)
    else:
        keypoint_distance = bbox_center_distance
    cam_distance = np.linalg.norm(candidate["cam_t"] - prev["cam_t"]) / max(float(np.linalg.norm(prev["cam_t"])), 1e-3)
    side_penalty = 1.0 if desired_is_right is not None and candidate["is_right"] != desired_is_right else 0.0
    area_jump = abs(math.log((candidate["area"] + 1.0) / (prev["area"] + 1.0)))
    return (
        0.35 * bbox_center_distance
        + 0.35 * keypoint_distance
        + 0.15 * cam_distance
        + 0.10 * side_penalty
        + 0.05 * area_jump
    )


def _candidate_bootstrap_score(candidate, desired_is_right):
    side_bonus = 1.0 if desired_is_right is None or candidate["is_right"] == desired_is_right else 0.0
    conf = candidate["vitpose"][:, 2]
    valid_conf = conf[np.isfinite(conf)]
    keypoint_score = float(np.nanmean(valid_conf)) if valid_conf.size else 0.5
    return 1.5 * side_bonus + 0.2 * math.log(candidate["area"] + 1.0) + keypoint_score


def _select_track(raw, frames, intr, image_size, target_hand, invalid_cost, uncertain_cost):
    groups = _group_indices_by_frame(raw)
    desired_is_right = _side_to_is_right(target_hand)
    image_diag = float(np.hypot(image_size[0], image_size[1])) if image_size[0] and image_size[1] else 1.0

    selected = np.full((len(frames),), -1, dtype=np.int32)
    assoc_cost = np.full((len(frames),), np.nan, dtype=np.float32)
    uncertain = np.zeros((len(frames),), dtype=bool)
    side_mismatch = np.zeros((len(frames),), dtype=bool)
    prev = None

    for t, (frame_name, _) in enumerate(frames):
        candidates = [_extract_candidate(raw, idx, intr, image_size) for idx in groups.get(frame_name, [])]
        if not candidates:
            prev = None
            continue

        if prev is None:
            best = max(candidates, key=lambda c: _candidate_bootstrap_score(c, desired_is_right))
            cost = 0.0
        else:
            costs = [_candidate_assoc_cost(c, prev, desired_is_right, image_diag) for c in candidates]
            best_i = int(np.argmin(costs))
            best = candidates[best_i]
            cost = float(costs[best_i])
            if cost > invalid_cost:
                prev = None
                assoc_cost[t] = cost
                uncertain[t] = True
                continue
            if cost > uncertain_cost:
                uncertain[t] = True

        selected[t] = int(best["idx"])
        assoc_cost[t] = cost
        side_mismatch[t] = desired_is_right is not None and best["is_right"] != desired_is_right
        prev = best

    return selected, assoc_cost, uncertain, side_mismatch


def _finite_or_nan(shape):
    arr = np.empty(shape, dtype=np.float32)
    arr.fill(np.nan)
    return arr


def _collect_selected(raw, frames, selected, intr, image_size):
    t_count = len(frames)
    bbox = _finite_or_nan((t_count, 4))
    cam_t = _finite_or_nan((t_count, 3))
    joints_cam = _finite_or_nan((t_count, 21, 3))
    joints_local = _finite_or_nan((t_count, 21, 3))
    hamer_2d = _finite_or_nan((t_count, 21, 2))
    vitpose = _finite_or_nan((t_count, 21, 3))
    is_right = np.full((t_count,), -1, dtype=np.int32)
    mano_global = _finite_or_nan((t_count, 1, 3, 3))
    mano_pose = _finite_or_nan((t_count, 15, 3, 3))
    mano_betas = _finite_or_nan((t_count, 10))

    for t, idx in enumerate(selected):
        if idx < 0:
            continue
        cand = _extract_candidate(raw, int(idx), intr, image_size)
        bbox[t] = cand["bbox"]
        cam_t[t] = cand["cam_t"]
        joints_cam[t] = cand["joints_cam"]
        joints_local[t] = cand["joints_local"]
        hamer_2d[t] = cand["hamer_2d"]
        vitpose[t] = cand["vitpose"]
        is_right[t] = cand["is_right"]
        if "mano_global_orient_rotmat" in raw:
            mano_global[t] = raw["mano_global_orient_rotmat"][idx]
        if "mano_hand_pose_rotmat" in raw:
            mano_pose[t] = raw["mano_hand_pose_rotmat"][idx]
        if "mano_betas" in raw:
            mano_betas[t] = raw["mano_betas"][idx]

    return {
        "bbox": bbox,
        "cam_t": cam_t,
        "joints_cam": joints_cam,
        "joints_local": joints_local,
        "hamer_2d": hamer_2d,
        "vitpose": vitpose,
        "is_right": is_right,
        "mano_global": mano_global,
        "mano_pose": mano_pose,
        "mano_betas": mano_betas,
    }


def _bbox_reasonable_score(box, image_size):
    if not np.isfinite(box).all() or image_size[0] <= 0 or image_size[1] <= 0:
        return 0.0
    width, height = image_size
    area = _bbox_area(box)
    area_ratio = area / max(float(width * height), 1.0)
    if area_ratio < 0.0005 or area_ratio > 0.40:
        area_score = 0.2
    elif area_ratio < 0.002 or area_ratio > 0.25:
        area_score = 0.6
    else:
        area_score = 1.0
    x1, y1, x2, y2 = box
    in_image = (x2 >= 0 and y2 >= 0 and x1 <= width and y1 <= height)
    return float(area_score if in_image else 0.2)


def _bone_lengths(joints):
    lengths = []
    for i, j in MANO_SKELETON_EDGES:
        lengths.append(np.linalg.norm(joints[:, i, :] - joints[:, j, :], axis=1))
    return np.stack(lengths, axis=1)


def _compute_scores(data, valid_raw, target_hand, image_size, mask_dir, frames):
    t_count = len(valid_raw)
    image_diag = float(np.hypot(image_size[0], image_size[1])) if image_size[0] and image_size[1] else 1.0
    desired_is_right = _side_to_is_right(target_hand)

    detection_score = np.zeros((t_count,), dtype=np.float32)
    temporal_score = np.zeros((t_count,), dtype=np.float32)
    kinematic_score = np.zeros((t_count,), dtype=np.float32)
    reprojection_score = np.zeros((t_count,), dtype=np.float32)
    mask_score = np.zeros((t_count,), dtype=np.float32)
    reprojection_error_px = np.full((t_count,), np.nan, dtype=np.float32)

    bone = _bone_lengths(data["joints_cam"])
    median_bone = np.nanmedian(bone[valid_raw], axis=0) if valid_raw.any() else np.full((len(MANO_SKELETON_EDGES),), np.nan)

    mask_areas = np.full((t_count,), np.nan, dtype=np.float32)
    if mask_dir:
        mask_dir = Path(mask_dir)
        for t, (name, _) in enumerate(frames):
            candidates = [
                mask_dir / f"{name}_{target_hand}.png",
                mask_dir / f"{name}_left.png",
                mask_dir / f"{name}_right.png",
                mask_dir / f"{name}.png",
            ]
            for path in candidates:
                if path.exists():
                    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if mask is not None:
                        mask_areas[t] = float((mask > 0).sum())
                    break

    prev_valid = None
    for t in range(t_count):
        if not valid_raw[t]:
            continue

        vit_conf = data["vitpose"][t, :, 2]
        finite_conf = vit_conf[np.isfinite(vit_conf)]
        mean_vit_conf = float(np.nanmean(finite_conf)) if finite_conf.size and np.nanmax(finite_conf) > 0 else 0.7
        bbox_score = _bbox_reasonable_score(data["bbox"][t], image_size)
        side_score = 1.0 if desired_is_right is None or data["is_right"][t] == desired_is_right else 0.0
        detection_score[t] = np.clip(0.5 * mean_vit_conf + 0.3 * bbox_score + 0.2 * side_score, 0.0, 1.0)

        if prev_valid is None:
            temporal_score[t] = 0.7
        else:
            center_step = np.linalg.norm(_bbox_center(data["bbox"][t]) - _bbox_center(data["bbox"][prev_valid])) / max(image_diag, 1.0)
            cam_step = np.linalg.norm(data["cam_t"][t] - data["cam_t"][prev_valid]) / max(float(np.linalg.norm(data["cam_t"][prev_valid])), 1e-3)
            wrist_step = np.linalg.norm(data["hamer_2d"][t, 0] - data["hamer_2d"][prev_valid, 0]) / max(image_diag, 1.0)
            normalized_motion_jump = 0.5 * center_step + 0.3 * cam_step + 0.2 * wrist_step
            temporal_score[t] = float(np.exp(-3.0 * normalized_motion_jump))
        prev_valid = t

        if np.isfinite(median_bone).any():
            dev = np.abs(bone[t] - median_bone) / np.maximum(median_bone, 1e-6)
            kinematic_score[t] = float(1.0 - np.clip(np.nanmax(dev) / 0.5, 0.0, 1.0))
        else:
            kinematic_score[t] = 0.7

        valid_vit = np.isfinite(data["vitpose"][t, :, :2]).all(axis=1) & (data["vitpose"][t, :, 2] > 0.3)
        if valid_vit.sum() >= 4:
            err = np.linalg.norm(data["hamer_2d"][t, valid_vit] - data["vitpose"][t, valid_vit, :2], axis=1)
            reprojection_error_px[t] = float(np.nanmean(err))
            reprojection_score[t] = float(np.exp(-reprojection_error_px[t] / 30.0))
        else:
            reprojection_score[t] = 0.7

        if np.isfinite(mask_areas[t]) and mask_areas[t] > 0:
            prev_area = mask_areas[t - 1] if t > 0 else np.nan
            if np.isfinite(prev_area) and prev_area > 0:
                continuity = float(np.exp(-abs(math.log((mask_areas[t] + 1.0) / (prev_area + 1.0)))))
            else:
                continuity = 0.8
            in_image = np.isfinite(data["hamer_2d"][t]).all() and (
                (data["hamer_2d"][t, :, 0] >= -0.1 * image_size[0]).mean() > 0.8
            )
            mask_score[t] = continuity * (1.0 if in_image else 0.5)
        else:
            mask_score[t] = 0.7

    single_confidence = (
        0.25 * detection_score
        + 0.20 * temporal_score
        + 0.20 * kinematic_score
        + 0.20 * reprojection_score
        + 0.15 * mask_score
    )
    single_confidence[~valid_raw] = 0.0
    return {
        "single_confidence": np.clip(single_confidence, 0.0, 1.0).astype(np.float32),
        "detection_score": detection_score,
        "temporal_score": temporal_score,
        "kinematic_score": kinematic_score,
        "reprojection_score": reprojection_score,
        "mask_score": mask_score,
        "reprojection_error_px": reprojection_error_px,
        "mask_area": mask_areas,
    }


def _short_gap_mask(valid, max_gap):
    valid = np.asarray(valid, dtype=bool)
    out = np.zeros_like(valid, dtype=bool)
    start = None
    for i, is_valid in enumerate(valid):
        if not is_valid and start is None:
            start = i
        if (is_valid or i == len(valid) - 1) and start is not None:
            end = i - 1 if is_valid else i
            if end - start + 1 <= max_gap and start > 0 and end < len(valid) - 1:
                out[start:end + 1] = True
            start = None
    return out


def _make_enhanced(data, valid_raw, single_confidence, intr, smooth_window, max_interp_gap, invalid_conf):
    trusted = valid_raw & (single_confidence >= invalid_conf)
    interpolated = _short_gap_mask(trusted, max_interp_gap)
    valid_enhanced = trusted | interpolated

    bbox_enh = _smooth_array(data["bbox"], trusted, smooth_window, max_gap=max_interp_gap)
    cam_t_enh = _smooth_array(data["cam_t"], trusted, smooth_window, max_gap=max_interp_gap)
    joints_enh = _smooth_array(data["joints_cam"], trusted, smooth_window, max_gap=max_interp_gap)

    bbox_enh[~valid_enhanced] = np.nan
    cam_t_enh[~valid_enhanced] = np.nan
    joints_enh[~valid_enhanced] = np.nan

    kpts_enh = np.empty((len(valid_raw), 21, 2), dtype=np.float32)
    kpts_enh.fill(np.nan)
    for t in range(len(valid_raw)):
        if valid_enhanced[t] and np.isfinite(joints_enh[t]).all():
            kpts_enh[t] = _project_cam_points(joints_enh[t], intr)

    return bbox_enh, cam_t_enh, joints_enh, kpts_enh, valid_enhanced, interpolated


def _quality_flags(valid_raw, valid_enhanced, interpolated, single_confidence, assoc_uncertain, side_mismatch, scores, low_conf):
    flags = []
    for t in range(len(valid_raw)):
        frame_flags = []
        if not valid_raw[t]:
            frame_flags.append("missing_raw")
        if not valid_enhanced[t]:
            frame_flags.append("invalid_enhanced")
        if interpolated[t]:
            frame_flags.append("interpolated")
        if single_confidence[t] < low_conf and valid_raw[t]:
            frame_flags.append("low_confidence")
        if assoc_uncertain[t]:
            frame_flags.append("association_uncertain")
        if side_mismatch[t]:
            frame_flags.append("side_mismatch")
        if np.isfinite(scores["reprojection_error_px"][t]) and scores["reprojection_error_px"][t] > 60:
            frame_flags.append("large_reprojection_error")
        flags.append(",".join(frame_flags) if frame_flags else "ok")
    return np.asarray(flags)


def _save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def _write_jsonl(path, track):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t, name in enumerate(track["frame_name"]):
            item = {
                "frame_id": int(track["frame_id"][t]),
                "frame_name": str(name),
                "valid_raw": bool(track["valid_raw"][t]),
                "valid_enhanced": bool(track["valid_enhanced"][t]),
                "is_interpolated": bool(track["is_interpolated"][t]),
                "selected_detection_index": int(track["selected_detection_index"][t]),
                "single_confidence": float(track["single_confidence"][t]),
                "target_hand": str(track["target_hand"]),
                "quality_flags": str(track["quality_flags"][t]),
            }
            f.write(json.dumps(item, ensure_ascii=False, default=_json_default) + "\n")


def _write_summary_csv(path, summary):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            if isinstance(value, (dict, list)):
                writer.writerow([key, json.dumps(value, ensure_ascii=False, default=_json_default)])
            else:
                writer.writerow([key, value])


def _build_failure_json(track, scores):
    failures = []
    for t, flag in enumerate(track["quality_flags"]):
        if str(flag) == "ok":
            continue
        failures.append({
            "frame_id": int(track["frame_id"][t]),
            "frame_name": str(track["frame_name"][t]),
            "flags": str(flag).split(","),
            "single_confidence": float(track["single_confidence"][t]),
            "reprojection_error_px": None if not np.isfinite(scores["reprojection_error_px"][t]) else float(scores["reprojection_error_px"][t]),
        })
    return failures


def _mask_candidates(mask_dir, frame_name, target_hand):
    if not mask_dir:
        return []
    mask_dir = Path(mask_dir)
    candidates = []
    if target_hand and target_hand != "unknown":
        candidates.extend(sorted(mask_dir.glob(f"{frame_name}_{target_hand}*.png")))
    candidates.extend(sorted(mask_dir.glob(f"{frame_name}_*.png")))
    candidates.append(mask_dir / f"{frame_name}.png")
    seen = set()
    unique = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _first_existing_mask(mask_dir, frame_name, target_hand):
    for path in _mask_candidates(mask_dir, frame_name, target_hand):
        if path.exists():
            return path
    return None


def _copy_masks(mask_dir, dst_dir):
    if not mask_dir or not Path(mask_dir).exists():
        return 0
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in sorted(Path(mask_dir).glob("*.png")):
        shutil.copy2(src, dst_dir / src.name)
        count += 1
    return count


def _overlay_mask(image, mask_path, color=(255, 255, 255), alpha=0.28):
    if mask_path is None or not Path(mask_path).exists():
        return image
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return image
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = image.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)


def _draw_skeleton(image, keypoints, mode="enhanced"):
    if keypoints is None:
        return image
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape[0] < 21 or not np.isfinite(pts).any():
        return image
    if mode == "raw":
        edge_color = (0, 210, 255)
        joint_color = (0, 210, 255)
        thickness = 2
        radius = 3
    else:
        edge_color = None
        joint_color = None
        thickness = 3
        radius = 4
    for edge_idx, (i, j) in enumerate(MANO_SKELETON_EDGES):
        if not (np.isfinite(pts[i]).all() and np.isfinite(pts[j]).all()):
            continue
        p1 = tuple(np.round(pts[i]).astype(int))
        p2 = tuple(np.round(pts[j]).astype(int))
        color = edge_color if edge_color is not None else FINGER_EDGE_COLORS_BGR[edge_idx]
        if mode == "enhanced":
            cv2.line(image, p1, p2, (0, 0, 0), thickness + 2, lineType=cv2.LINE_AA)
        cv2.line(image, p1, p2, color, thickness, lineType=cv2.LINE_AA)
    for pt in pts:
        if not np.isfinite(pt).all():
            continue
        p = tuple(np.round(pt).astype(int))
        if mode == "enhanced":
            cv2.circle(image, p, radius + 1, (0, 0, 0), -1, lineType=cv2.LINE_AA)
            cv2.circle(image, p, radius, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(image, p, radius, joint_color, -1, lineType=cv2.LINE_AA)
            cv2.circle(image, p, radius + 1, (0, 0, 0), 1, lineType=cv2.LINE_AA)
    return image


def _draw_bbox(image, bbox, color=(0, 0, 255)):
    if bbox is None or not np.isfinite(bbox).all():
        return image
    x1, y1, x2, y2 = np.round(bbox).astype(int)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
    return image


def _put_text_lines(image, lines):
    x, y = 14, 28
    for line in lines:
        cv2.putText(image, line, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return image


def _frame_path(frame_dir, frame_name):
    for suffix in [".jpg", ".png", ".jpeg"]:
        path = Path(frame_dir) / f"{frame_name}{suffix}"
        if path.exists():
            return path
    return Path(frame_dir) / f"{frame_name}.jpg"


def _open_video_writer(path, fps, width, height):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {path}")
    return writer


def _transcode_h264(src_path, dst_path):
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst_path),
    ]
    subprocess.run(cmd, check=True)
    if src_path != dst_path and src_path.exists():
        src_path.unlink()


def _render_visual_bundle(track, frame_dir, mask_dir, enhanced_root, session, camera, fps, keyframe_stride, mask_alpha):
    enhanced_root = Path(enhanced_root)
    videos_dir = enhanced_root / "videos"
    report_dir = enhanced_root / "report_frames" / session / camera
    masks_out_dir = enhanced_root / "masks" / session / camera
    report_dir.mkdir(parents=True, exist_ok=True)

    copied_masks = _copy_masks(mask_dir, masks_out_dir)
    frame_names = track["frame_name"].astype(str)
    first = None
    for name in frame_names:
        image = cv2.imread(str(_frame_path(frame_dir, name)))
        if image is not None:
            first = image
            break
    if first is None:
        raise FileNotFoundError(f"No readable frames under {frame_dir}")

    height, width = first.shape[:2]
    overlay_video = videos_dir / f"{session}_{camera}_mono_enhanced_overlay.mp4"
    mask_video = videos_dir / f"{session}_{camera}_mask_overlay.mp4"
    overlay_tmp = overlay_video.with_name(f"{overlay_video.stem}__tmp_mpeg4.mp4")
    mask_tmp = mask_video.with_name(f"{mask_video.stem}__tmp_mpeg4.mp4")
    overlay_writer = _open_video_writer(overlay_tmp, fps, width, height)
    mask_writer = _open_video_writer(mask_tmp, fps, width, height)

    written = 0
    keyframes = 0
    target_hand = str(track["target_hand"])
    for t, name in enumerate(frame_names):
        frame_path = _frame_path(frame_dir, name)
        image = cv2.imread(str(frame_path))
        if image is None:
            image = np.zeros((height, width, 3), dtype=np.uint8)

        mask_path = _first_existing_mask(mask_dir, name, target_hand)
        overlay = _overlay_mask(image.copy(), mask_path, alpha=mask_alpha)
        overlay = _draw_skeleton(overlay, track["keypoints2d_hamer_proj_raw"][t], mode="raw")
        overlay = _draw_skeleton(overlay, track["keypoints2d_hamer_proj_enhanced"][t], mode="enhanced")
        overlay = _draw_bbox(overlay, track["bbox_xyxy_enhanced"][t], color=(0, 0, 255))
        lines = [
            f"frame={int(track['frame_id'][t])} conf={float(track['single_confidence'][t]):.3f}",
            f"valid_raw={int(track['valid_raw'][t])} valid_enh={int(track['valid_enhanced'][t])} interp={int(track['is_interpolated'][t])}",
            f"flags={str(track['quality_flags'][t])}",
        ]
        overlay = _put_text_lines(overlay, lines)
        overlay_writer.write(overlay)

        mask_overlay = _overlay_mask(image.copy(), mask_path, alpha=max(mask_alpha, 0.20))
        mask_overlay = _draw_bbox(mask_overlay, track["bbox_xyxy_enhanced"][t], color=(0, 0, 255))
        mask_overlay = _put_text_lines(mask_overlay, [f"frame={int(track['frame_id'][t])}", f"mask={Path(mask_path).name if mask_path else 'missing'}"])
        mask_writer.write(mask_overlay)

        should_save = (t % max(1, keyframe_stride) == 0) or str(track["quality_flags"][t]) != "ok"
        if should_save:
            cv2.imwrite(str(report_dir / f"{name}_mono_overlay.jpg"), overlay)
            cv2.imwrite(str(report_dir / f"{name}_mask_overlay.jpg"), mask_overlay)
            keyframes += 1
        written += 1

    overlay_writer.release()
    mask_writer.release()
    _transcode_h264(overlay_tmp, overlay_video)
    _transcode_h264(mask_tmp, mask_video)
    return {
        "copied_masks": copied_masks,
        "written_frames": written,
        "keyframes": keyframes,
        "masks_dir": str(masks_out_dir),
        "overlay_video": str(overlay_video),
        "mask_video": str(mask_video),
        "report_frames_dir": str(report_dir),
    }


def main(args):
    raw = np.load(args.raw_npz, allow_pickle=True)
    session, camera = _infer_session_camera(args.raw_npz, args.frame_dir, args.camera_calib_dir)
    session = args.session or session
    camera = args.camera or camera

    frames = _discover_frames(raw["frame_name"], args.frame_dir)
    image_size = _image_size(args.frame_dir, frames[0][0]) if frames else None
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
    bbox_enh, cam_t_enh, joints_enh, kpts_enh, valid_enhanced, interpolated = _make_enhanced(
        data,
        valid_raw,
        scores["single_confidence"],
        intr,
        args.smooth_window,
        args.max_interp_gap,
        args.invalid_confidence,
    )
    flags = _quality_flags(
        valid_raw,
        valid_enhanced,
        interpolated,
        scores["single_confidence"],
        assoc_uncertain,
        side_mismatch,
        scores,
        args.low_confidence,
    )

    frame_ids = np.asarray([fid for _, fid in frames], dtype=np.int32)
    frame_names = np.asarray([name for name, _ in frames])
    timestamps = np.arange(len(frames), dtype=np.float32) / float(args.fps)

    target_hand_scalar = np.asarray(target_hand)
    track = {
        "frame_id": frame_ids,
        "frame_name": frame_names,
        "timestamp_sec": timestamps.astype(np.float32),
        "valid_raw": valid_raw.astype(bool),
        "valid_enhanced": valid_enhanced.astype(bool),
        "is_interpolated": interpolated.astype(bool),
        "target_hand": target_hand_scalar,
        "selected_detection_index": selected.astype(np.int32),
        "single_confidence": scores["single_confidence"].astype(np.float32),
        "bbox_xyxy_raw": data["bbox"].astype(np.float32),
        "bbox_xyxy_enhanced": bbox_enh.astype(np.float32),
        "cam_t_full_raw": data["cam_t"].astype(np.float32),
        "cam_t_full_enhanced": cam_t_enh.astype(np.float32),
        "joints3d_hamer_raw": data["joints_cam"].astype(np.float32),
        "joints3d_hamer_enhanced": joints_enh.astype(np.float32),
        "joints3d_hamer_local_raw": data["joints_local"].astype(np.float32),
        "keypoints2d_vitpose": data["vitpose"].astype(np.float32),
        "keypoints2d_hamer_proj_raw": data["hamer_2d"].astype(np.float32),
        "keypoints2d_hamer_proj_enhanced": kpts_enh.astype(np.float32),
        "mano_global_orient_rotmat": data["mano_global"].astype(np.float32),
        "mano_hand_pose_rotmat": data["mano_pose"].astype(np.float32),
        "mano_betas": data["mano_betas"].astype(np.float32),
        "is_right": data["is_right"].astype(np.int32),
        "assoc_cost": assoc_cost.astype(np.float32),
        "quality_flags": flags.astype(str),
        "detection_score": scores["detection_score"].astype(np.float32),
        "temporal_score": scores["temporal_score"].astype(np.float32),
        "kinematic_score": scores["kinematic_score"].astype(np.float32),
        "reprojection_score": scores["reprojection_score"].astype(np.float32),
        "mask_score": scores["mask_score"].astype(np.float32),
        "reprojection_error_px": scores["reprojection_error_px"].astype(np.float32),
        "mask_area": scores["mask_area"].astype(np.float32),
        "cam_intr": intr.astype(np.float32),
        "image_size": np.asarray(image_size, dtype=np.int32),
        "session_name": np.asarray(session),
        "camera_name": np.asarray(camera),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "mono_track_enhanced.npz"
    np.savez_compressed(npz_path, **track)
    _write_jsonl(out_dir / "mono_track_enhanced.jsonl", track)

    failure_frames = _build_failure_json(track, scores)
    _save_json(out_dir / "mono_failure_frames.json", {
        "session": session,
        "camera": camera,
        "target_hand": target_hand,
        "failure_count": len(failure_frames),
        "frames": failure_frames,
        "warning": target_warning,
    })

    summary = {
        "session": session,
        "camera": camera,
        "target_hand": target_hand,
        "raw_npz": str(args.raw_npz),
        "camera_intrinsics": str(intr_path),
        "num_frames": int(len(frames)),
        "valid_raw_frames": int(valid_raw.sum()),
        "valid_raw_ratio": float(valid_raw.mean()) if len(valid_raw) else 0.0,
        "valid_enhanced_frames": int(valid_enhanced.sum()),
        "valid_enhanced_ratio": float(valid_enhanced.mean()) if len(valid_enhanced) else 0.0,
        "interpolated_frame_count": int(interpolated.sum()),
        "low_confidence_frame_count": int(((scores["single_confidence"] < args.low_confidence) & valid_raw).sum()),
        "invalid_enhanced_frame_count": int((~valid_enhanced).sum()),
        "association_uncertain_count": int(assoc_uncertain.sum()),
        "side_mismatch_count": int(side_mismatch.sum()),
        "single_confidence_mean": float(np.nanmean(scores["single_confidence"])) if len(frames) else 0.0,
        "single_confidence_median": float(np.nanmedian(scores["single_confidence"])) if len(frames) else 0.0,
        "reprojection_error_px_median": float(np.nanmedian(scores["reprojection_error_px"])) if np.isfinite(scores["reprojection_error_px"]).any() else None,
        "failure_count": len(failure_frames),
        "warning": target_warning or "",
    }

    visual_outputs = {}
    if args.enhanced_root:
        visual_outputs = _render_visual_bundle(
            track=track,
            frame_dir=args.frame_dir,
            mask_dir=args.mask_dir,
            enhanced_root=args.enhanced_root,
            session=session,
            camera=camera,
            fps=args.fps,
            keyframe_stride=args.keyframe_stride,
            mask_alpha=args.mask_alpha,
        )
        summary.update({f"visual_{key}": value for key, value in visual_outputs.items()})

    _write_summary_csv(out_dir / "mono_quality_summary.csv", summary)
    _save_json(out_dir / "mono_quality_summary.json", summary)

    print(f"Wrote {npz_path}")
    print(f"valid_raw={summary['valid_raw_frames']}/{summary['num_frames']} valid_enhanced={summary['valid_enhanced_frames']}/{summary['num_frames']}")
    print(f"interpolated={summary['interpolated_frame_count']} low_conf={summary['low_confidence_frame_count']} failures={summary['failure_count']}")
    if visual_outputs:
        print(f"overlay_video={visual_outputs['overlay_video']}")
        print(f"mask_video={visual_outputs['mask_video']}")
        print(f"masks_dir={visual_outputs['masks_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a reliable mono-view HaMeR hand trajectory with confidence scoring.")
    parser.add_argument("--raw_npz", required=True)
    parser.add_argument("--detections_jsonl", default="", help="Reserved for audit compatibility; raw_npz is the source of predictions.")
    parser.add_argument("--frame_dir", required=True)
    parser.add_argument("--mask_dir", default="")
    parser.add_argument("--camera_calib_dir", default="")
    parser.add_argument("--cam_intr", default="")
    parser.add_argument(
        "--use_hamer_default_camera",
        action="store_true",
        help="Use HaMeR's default full-image projection intrinsics instead of cam_intr.pkl.",
    )
    parser.add_argument(
        "--default_focal_length",
        type=float,
        default=0.0,
        help="Override default focal length for --use_hamer_default_camera. 0 means 5000/256*max(width,height).",
    )
    parser.add_argument("--session", default="")
    parser.add_argument("--camera", default="")
    parser.add_argument("--human_demo_root", default="data/human_demo")
    parser.add_argument("--target_hand", choices=["auto", "left", "right", "unknown"], default="auto")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--smooth_window", type=int, default=7)
    parser.add_argument("--max_interp_gap", type=int, default=5)
    parser.add_argument("--invalid_confidence", type=float, default=0.30)
    parser.add_argument("--low_confidence", type=float, default=0.50)
    parser.add_argument("--uncertain_assoc_cost", type=float, default=0.45)
    parser.add_argument("--invalid_assoc_cost", type=float, default=0.70)
    parser.add_argument(
        "--enhanced_root",
        default="",
        help="If set, also writes masks/videos/report_frames under this enhanced output root.",
    )
    parser.add_argument("--keyframe_stride", type=int, default=60)
    parser.add_argument("--mask_alpha", type=float, default=0.16)
    main(parser.parse_args())
