#!/usr/bin/env python3
import argparse
import json
import math
import os
import pickle
import re
from pathlib import Path

import cv2
import numpy as np


MANO_SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def _frame_id(name):
    match = re.search(r"(\d+)", str(name))
    return int(match.group(1)) if match else -1


def _load_pickle_matrix(path, expected_shape=None):
    with open(path, "rb") as f:
        value = pickle.load(f)
    value = np.asarray(value, dtype=np.float32)
    if expected_shape is not None and value.shape != expected_shape:
        raise ValueError(f"Expected {expected_shape} at {path}, got {value.shape}")
    return value


def _read_session_side(human_demo_root, session):
    h5_path = Path(human_demo_root) / session / "pose_3d.hdf5"
    if not h5_path.exists():
        return "unknown", f"pose_3d.hdf5 not found: {h5_path}"
    try:
        import h5py
        with h5py.File(h5_path, "r") as f:
            raw = f["meta"]["side"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return str(raw), None
    except Exception as exc:
        return "unknown", f"failed to read side from {h5_path}: {exc}"


def _resolve_target_sides(target_side, human_demo_root, session):
    if target_side != "auto":
        return [target_side], target_side, None

    meta_side, warning = _read_session_side(human_demo_root, session)
    mapping = {
        "lh": ["left"],
        "left": ["left"],
        "rh": ["right"],
        "right": ["right"],
        "bih": ["left", "right"],
        "both": ["left", "right"],
    }
    return mapping.get(meta_side, ["unknown"]), meta_side, warning


def _side_to_is_right(side):
    if side == "right":
        return 1
    if side == "left":
        return 0
    return None


def _bbox_area(box):
    if not np.all(np.isfinite(box)):
        return 0.0
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def _bbox_iou(a, b):
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 1e-6 else 0.0


def _bbox_center(box):
    return np.asarray([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float32)


def _mirror_local_points(points, is_right):
    mirrored = np.asarray(points, dtype=np.float32).copy()
    mirrored[..., 0] = (2 * int(is_right) - 1) * mirrored[..., 0]
    return mirrored


def _local_to_cam(points, cam_t, is_right):
    return _mirror_local_points(points, is_right) + np.asarray(cam_t, dtype=np.float32).reshape(1, 3)


def _project_cam_points(points_cam, intr):
    points_cam = np.asarray(points_cam, dtype=np.float32)
    z = np.clip(points_cam[:, 2], 1e-6, None)
    xy = np.empty((points_cam.shape[0], 2), dtype=np.float32)
    xy[:, 0] = intr[0, 0] * points_cam[:, 0] / z + intr[0, 2]
    xy[:, 1] = intr[1, 1] * points_cam[:, 1] / z + intr[1, 2]
    return xy


def _transform_points(points, transform):
    points = np.asarray(points, dtype=np.float32)
    flat = points.reshape(-1, 3)
    homog = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float32)], axis=1)
    out = homog @ np.asarray(transform, dtype=np.float32).T
    return out[:, :3].reshape(points.shape)


def _nan_array(shape):
    arr = np.empty(shape, dtype=np.float32)
    arr.fill(np.nan)
    return arr


def _interp_nan_1d(values, valid_mask, max_gap):
    values = np.asarray(values, dtype=np.float32).copy()
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(values)
    if valid.sum() < 2:
        return values

    idx = np.arange(values.shape[0])
    filled = values.copy()
    nan_runs = []
    start = None
    for i, is_valid in enumerate(valid):
        if not is_valid and start is None:
            start = i
        if (is_valid or i == len(valid) - 1) and start is not None:
            end = i - 1 if is_valid else i
            nan_runs.append((start, end))
            start = None

    interp = np.interp(idx, idx[valid], values[valid])
    for start, end in nan_runs:
        if end - start + 1 <= max_gap and start > 0 and end < len(values) - 1:
            filled[start:end + 1] = interp[start:end + 1]
    return filled


def _rolling_median(values, window):
    if window <= 1:
        return values
    half = window // 2
    out = values.copy()
    for i in range(values.shape[0]):
        lo = max(0, i - half)
        hi = min(values.shape[0], i + half + 1)
        segment = values[lo:hi]
        if np.isfinite(segment).any():
            out[i] = np.nanmedian(segment, axis=0)
    return out


def _smooth_array(values, valid_mask, window, max_gap=5):
    values = np.asarray(values, dtype=np.float32)
    out = values.copy()
    flat = out.reshape((out.shape[0], -1))
    for dim in range(flat.shape[1]):
        flat[:, dim] = _interp_nan_1d(flat[:, dim], valid_mask, max_gap=max_gap)
    out = flat.reshape(out.shape)
    out = _rolling_median(out, window=max(1, window // 2 * 2 + 1))
    try:
        from scipy.signal import savgol_filter
        valid_count = int(np.isfinite(out.reshape(out.shape[0], -1)).all(axis=1).sum())
        sg_window = min(window if window % 2 else window + 1, valid_count if valid_count % 2 else valid_count - 1)
        if sg_window >= 5:
            flat = out.reshape((out.shape[0], -1))
            for dim in range(flat.shape[1]):
                finite = np.isfinite(flat[:, dim])
                if finite.sum() >= sg_window:
                    flat[finite, dim] = savgol_filter(flat[finite, dim], sg_window, polyorder=2, mode="interp")
            out = flat.reshape(out.shape)
    except Exception:
        pass
    return out.astype(np.float32)


def _discover_frames(raw_frame_names, frame_dir):
    frames = []
    if frame_dir and Path(frame_dir).exists():
        for path in sorted(Path(frame_dir).glob("frame_*.jpg")):
            frames.append((path.stem, _frame_id(path.stem)))
    if not frames:
        names = sorted(set(map(str, raw_frame_names)), key=_frame_id)
        frames = [(name, _frame_id(name)) for name in names]
    return frames


def _image_size(frame_dir, frame_name):
    if not frame_dir:
        return None
    for suffix in [".jpg", ".png", ".jpeg"]:
        path = Path(frame_dir) / f"{frame_name}{suffix}"
        if path.exists():
            image = cv2.imread(str(path))
            if image is not None:
                return int(image.shape[1]), int(image.shape[0])
    return None


def _select_indices_for_side(raw, frames, side):
    raw_names = np.asarray(raw["frame_name"]).astype(str)
    is_right = np.asarray(raw["is_right"]).astype(np.int32) if "is_right" in raw else np.full(raw_names.shape, -1, dtype=np.int32)
    bbox = np.asarray(raw["bbox_xyxy"], dtype=np.float32)
    desired = _side_to_is_right(side)

    frame_to_indices = {}
    for idx, name in enumerate(raw_names):
        frame_to_indices.setdefault(str(name), []).append(idx)

    selected = np.full((len(frames),), -1, dtype=np.int32)
    side_mismatch = np.zeros((len(frames),), dtype=bool)
    prev_bbox = None
    for t, (frame_name, _) in enumerate(frames):
        candidates = frame_to_indices.get(frame_name, [])
        if not candidates:
            continue

        best_idx = -1
        best_score = -1e9
        for idx in candidates:
            area = _bbox_area(bbox[idx])
            area_score = math.log(area + 1.0)
            iou_score = _bbox_iou(prev_bbox, bbox[idx]) if prev_bbox is not None else 0.0
            side_penalty = 0.0
            if desired is not None and int(is_right[idx]) != desired:
                side_penalty = 5.0
            score = 2.0 * iou_score + 0.2 * area_score - side_penalty
            if score > best_score:
                best_score = score
                best_idx = idx

        selected[t] = best_idx
        if best_idx >= 0:
            side_mismatch[t] = desired is not None and int(is_right[best_idx]) != desired
            prev_bbox = bbox[best_idx]

    return selected, side_mismatch


def _build_track(raw, frames, selected, side, intr, extr, cam_extr_mode, fps, smooth_window, frame_dir, session, camera):
    t_count = len(frames)
    bbox_raw = _nan_array((t_count, 4))
    cam_t_raw = _nan_array((t_count, 3))
    joints_local_raw = _nan_array((t_count, 21, 3))
    joints_cam_raw = _nan_array((t_count, 21, 3))
    vertices_cam_raw = _nan_array((t_count, 778, 3))
    joints_2d_raw = _nan_array((t_count, 21, 2))
    is_right_out = np.full((t_count,), -1, dtype=np.int32)
    mano_global = _nan_array((t_count, 1, 3, 3))
    mano_pose = _nan_array((t_count, 15, 3, 3))
    mano_betas = _nan_array((t_count, 10))

    valid = selected >= 0
    for t, idx in enumerate(selected):
        if idx < 0:
            continue
        side_flag = int(raw["is_right"][idx]) if "is_right" in raw else _side_to_is_right(side) or 0
        bbox_raw[t] = raw["bbox_xyxy"][idx]
        cam_t_raw[t] = raw["cam_t_full"][idx] if "cam_t_full" in raw else raw["pred_cam_t"][idx]
        joints_local_raw[t] = raw["pred_keypoints_3d"][idx]
        joints_cam_raw[t] = _local_to_cam(raw["pred_keypoints_3d"][idx], cam_t_raw[t], side_flag)
        vertices_cam_raw[t] = _local_to_cam(raw["pred_vertices"][idx], cam_t_raw[t], side_flag)
        if "hamer_keypoints_2d_proj" in raw:
            hamer_proj = np.asarray(raw["hamer_keypoints_2d_proj"][idx], dtype=np.float32)
            joints_2d_raw[t] = hamer_proj[:, :2]
        else:
            joints_2d_raw[t] = _project_cam_points(joints_cam_raw[t], intr)
        is_right_out[t] = side_flag
        if "mano_global_orient_rotmat" in raw:
            mano_global[t] = raw["mano_global_orient_rotmat"][idx]
        if "mano_hand_pose_rotmat" in raw:
            mano_pose[t] = raw["mano_hand_pose_rotmat"][idx]
        if "mano_betas" in raw:
            mano_betas[t] = raw["mano_betas"][idx]

    bbox = _smooth_array(bbox_raw, valid, smooth_window)
    cam_t = _smooth_array(cam_t_raw, valid, smooth_window)
    joints_cam = _smooth_array(joints_cam_raw, valid, smooth_window)
    vertices_cam = vertices_cam_raw.copy()
    vertices_cam[valid] = vertices_cam_raw[valid]
    joints_2d = _nan_array((t_count, 21, 2))
    for t in range(t_count):
        if np.isfinite(joints_cam[t]).all():
            joints_2d[t] = _project_cam_points(joints_cam[t], intr)

    image_size = _image_size(frame_dir, frames[0][0]) if frames else None
    if image_size is None:
        finite = np.isfinite(joints_2d_raw[..., 0]) & np.isfinite(joints_2d_raw[..., 1])
        if finite.any():
            width = max(1, int(np.nanmax(joints_2d_raw[..., 0]) + 1))
            height = max(1, int(np.nanmax(joints_2d_raw[..., 1]) + 1))
            image_size = (width, height)
        else:
            image_size = (0, 0)
    image_diag = float(np.hypot(image_size[0], image_size[1])) if image_size[0] and image_size[1] else 1.0

    bbox_jump = np.zeros((t_count,), dtype=bool)
    cam_t_jump = np.zeros((t_count,), dtype=bool)
    wrist_jump = np.zeros((t_count,), dtype=bool)
    side_flip = np.zeros((t_count,), dtype=bool)

    centers = np.full((t_count, 2), np.nan, dtype=np.float32)
    for t in range(t_count):
        if np.isfinite(bbox_raw[t]).all():
            centers[t] = _bbox_center(bbox_raw[t])
    center_steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    bbox_jump[1:] = np.isfinite(center_steps) & (center_steps > 0.25 * image_diag)

    cam_steps = np.linalg.norm(np.diff(cam_t_raw, axis=0), axis=1)
    wrist_steps = np.linalg.norm(np.diff(joints_cam_raw[:, 0, :], axis=0), axis=1)
    for steps, out in [(cam_steps, cam_t_jump), (wrist_steps, wrist_jump)]:
        finite = steps[np.isfinite(steps)]
        if finite.size:
            med = max(float(np.nanmedian(finite)), 1e-6)
            out[1:] = np.isfinite(steps) & (steps > 5.0 * med)

    prev_side = None
    flip_count_window = []
    for t, current_side in enumerate(is_right_out):
        if valid[t] and prev_side is not None and current_side != prev_side:
            flip_count_window.append(t)
            side_flip[t] = True
        if valid[t]:
            prev_side = current_side
    jump_mask = bbox_jump | cam_t_jump | wrist_jump | side_flip

    quality_flags = []
    for t in range(t_count):
        flags = []
        if not valid[t]:
            flags.append("missing_detection")
        if bbox_jump[t]:
            flags.append("bbox_jump")
        if cam_t_jump[t]:
            flags.append("cam_t_jump")
        if wrist_jump[t]:
            flags.append("wrist_jump")
        if side_flip[t]:
            flags.append("side_flip")
        quality_flags.append(",".join(flags) if flags else "ok")

    joints_world = _nan_array((t_count, 21, 3))
    vertices_world = _nan_array((t_count, 778, 3))
    joints_world_cam_to_world = _nan_array((t_count, 21, 3))
    joints_world_world_to_cam_inv = _nan_array((t_count, 21, 3))
    world_note = "cam_extr not found; world arrays are NaN"
    if extr is not None:
        joints_world_cam_to_world = _transform_points(joints_cam, extr)
        joints_world_world_to_cam_inv = _transform_points(joints_cam, np.linalg.inv(extr))
        if cam_extr_mode == "cam_to_world":
            joints_world = joints_world_cam_to_world
            vertices_world = _transform_points(vertices_cam, extr)
            world_note = "Using cam_extr.pkl as camera-to-world transform."
        elif cam_extr_mode == "world_to_cam":
            inv = np.linalg.inv(extr)
            joints_world = joints_world_world_to_cam_inv
            vertices_world = _transform_points(vertices_cam, inv)
            world_note = "Using inverse(cam_extr.pkl) as camera-to-world transform."
        else:
            world_note = (
                "cam_extr_mode=auto is not trusted without 2D sanity evidence; "
                "saved both candidate arrays and left joints_3d_world/vertices_world as NaN."
            )

    frame_ids = np.asarray([fid for _, fid in frames], dtype=np.int32)
    timestamps = (np.arange(t_count, dtype=np.float32) / float(fps)).astype(np.float32)
    focal = np.tile(np.asarray([intr[0, 0], intr[1, 1]], dtype=np.float32), (t_count, 1))

    return {
        "frame_id": frame_ids,
        "frame_name": np.asarray([name for name, _ in frames]),
        "timestamp_sec": timestamps,
        "valid_mask": valid.astype(bool),
        "camera_name": np.asarray([camera] * t_count),
        "session_name": np.asarray([session] * t_count),
        "side": np.asarray([side] * t_count),
        "bbox_xyxy": bbox.astype(np.float32),
        "bbox_xyxy_raw": bbox_raw.astype(np.float32),
        "is_right": is_right_out.astype(np.int32),
        "mano_global_orient_rotmat": mano_global.astype(np.float32),
        "mano_hand_pose_rotmat": mano_pose.astype(np.float32),
        "mano_betas": mano_betas.astype(np.float32),
        "joints_3d_cam": joints_cam.astype(np.float32),
        "joints_3d_cam_raw": joints_cam_raw.astype(np.float32),
        "joints_3d_hamer_local_raw": joints_local_raw.astype(np.float32),
        "vertices_cam": vertices_cam.astype(np.float32),
        "vertices_cam_raw": vertices_cam_raw.astype(np.float32),
        "cam_t_full": cam_t.astype(np.float32),
        "cam_t_full_raw": cam_t_raw.astype(np.float32),
        "focal_length_px": focal.astype(np.float32),
        "joints_2d_proj": joints_2d.astype(np.float32),
        "joints_2d_proj_raw": joints_2d_raw.astype(np.float32),
        "joints_3d_world": joints_world.astype(np.float32),
        "vertices_world": vertices_world.astype(np.float32),
        "joints_3d_world_cam_to_world_candidate": joints_world_cam_to_world.astype(np.float32),
        "joints_3d_world_world_to_cam_inv_candidate": joints_world_world_to_cam_inv.astype(np.float32),
        "selected_detection_index": selected.astype(np.int32),
        "jump_mask": jump_mask.astype(bool),
        "bbox_jump": bbox_jump.astype(bool),
        "cam_t_jump": cam_t_jump.astype(bool),
        "wrist_jump": wrist_jump.astype(bool),
        "side_flip": side_flip.astype(bool),
        "quality_flags": np.asarray(quality_flags),
        "image_size": np.asarray(image_size, dtype=np.int32),
        "cam_intr": intr.astype(np.float32),
        "cam_extr": extr.astype(np.float32) if extr is not None else np.full((4, 4), np.nan, dtype=np.float32),
        "world_transform_note": np.asarray([world_note]),
    }


def _quality_report(track, side, meta_side, side_warning, raw_npz, intr_path, extr_path, out_npz):
    valid = np.asarray(track["valid_mask"], dtype=bool)
    jump = np.asarray(track["jump_mask"], dtype=bool)
    flags = np.asarray(track["quality_flags"]).astype(str)
    missing_frames = track["frame_name"][~valid].tolist()
    jump_frames = track["frame_name"][jump].tolist()
    report = {
        "session": str(track["session_name"][0]) if len(track["session_name"]) else "",
        "camera": str(track["camera_name"][0]) if len(track["camera_name"]) else "",
        "target_side": side,
        "meta_side": meta_side,
        "raw_npz": str(raw_npz),
        "cam_intr": str(intr_path),
        "cam_extr": str(extr_path) if extr_path else None,
        "output_npz": str(out_npz),
        "num_frames": int(valid.shape[0]),
        "valid_frames": int(valid.sum()),
        "valid_ratio": float(valid.mean()) if valid.size else 0.0,
        "missing_frames": int((~valid).sum()),
        "jump_frames": int(jump.sum()),
        "bbox_jump_frames": int(np.asarray(track["bbox_jump"]).sum()),
        "cam_t_jump_frames": int(np.asarray(track["cam_t_jump"]).sum()),
        "wrist_jump_frames": int(np.asarray(track["wrist_jump"]).sum()),
        "side_flip_frames": int(np.asarray(track["side_flip"]).sum()),
        "first_missing_frame_names": missing_frames[:20],
        "first_jump_frame_names": jump_frames[:20],
        "flag_histogram": {flag: int((flags == flag).sum()) for flag in sorted(set(flags.tolist()))},
        "warnings": [w for w in [side_warning, str(track["world_transform_note"][0])] if w],
    }
    return report


def _save_track(path, track):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **track)


def _save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def main(args):
    root = Path.cwd()
    raw_path = Path(args.raw_npz)
    raw = np.load(raw_path, allow_pickle=True)

    calib_dir = Path(args.human_demo_root) / args.session / "camera_calib" / args.camera
    intr_path = calib_dir / "cam_intr.pkl"
    extr_path = calib_dir / "cam_extr.pkl"
    intr = _load_pickle_matrix(intr_path, expected_shape=(3, 3))
    extr = _load_pickle_matrix(extr_path, expected_shape=(4, 4)) if extr_path.exists() else None

    frame_dir = Path(args.frames_dir) if args.frames_dir else root / "outputs/hand_hamer/frames" / args.session / args.camera
    frames = _discover_frames(raw["frame_name"], frame_dir)
    target_sides, meta_side, side_warning = _resolve_target_sides(args.target_side, args.human_demo_root, args.session)

    reports = {}
    main_npz_written = None
    for side in target_sides:
        selected, side_mismatch = _select_indices_for_side(raw, frames, side)
        track = _build_track(
            raw,
            frames,
            selected,
            side,
            intr,
            extr,
            args.cam_extr_mode,
            args.fps,
            args.smooth_window,
            frame_dir,
            args.session,
            args.camera,
        )
        if side_mismatch.any():
            flags = track["quality_flags"].astype(object)
            for idx in np.where(side_mismatch)[0]:
                flags[idx] = "side_mismatch" if flags[idx] == "ok" else f"{flags[idx]},side_mismatch"
            track["quality_flags"] = flags.astype(str)

        suffix = "" if len(target_sides) == 1 else f"_{side}"
        out_npz = Path(args.out_dir) / f"hand_traj_hamer{suffix}.npz"
        _save_track(out_npz, track)
        if main_npz_written is None:
            main_npz_written = out_npz

        report = _quality_report(track, side, meta_side, side_warning, raw_path, intr_path, extr_path, out_npz)
        reports[side] = report
        _save_json(Path(args.out_dir) / f"quality_report{suffix}.json", report)

    if len(target_sides) > 1 and main_npz_written is not None:
        alias = Path(args.out_dir) / "hand_traj_hamer.npz"
        first = np.load(main_npz_written, allow_pickle=True)
        np.savez_compressed(alias, **{k: first[k] for k in first.files})

    combined = {
        "session": args.session,
        "camera": args.camera,
        "target_sides": target_sides,
        "meta_side": meta_side,
        "reports": reports,
    }
    _save_json(Path(args.out_dir) / "quality_report.json", combined if len(target_sides) > 1 else next(iter(reports.values())))

    print(f"Wrote trajectory outputs to {args.out_dir}")
    print(f"Sides: {', '.join(target_sides)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select, smooth, and package HaMeR hand trajectory outputs.")
    parser.add_argument("--session", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--raw_npz", required=True)
    parser.add_argument("--human_demo_root", default="data/human_demo")
    parser.add_argument("--frames_dir", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--target_side", choices=["auto", "left", "right", "unknown"], default="auto")
    parser.add_argument("--smooth_window", type=int, default=9)
    parser.add_argument(
        "--cam_extr_mode",
        choices=["auto", "cam_to_world", "world_to_cam"],
        default="auto",
        help="auto saves both world candidates but leaves trusted world arrays as NaN.",
    )
    args = parser.parse_args()
    main(args)
