#!/usr/bin/env python3
import argparse
import csv
import json
import math
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from postprocess_hamer_traj import MANO_SKELETON_EDGES, _json_default, _smooth_array  # noqa: E402
from postprocess_hamer_tracks import FINGER_EDGE_COLORS_BGR  # noqa: E402


def load_pickle(path):
    with open(path, "rb") as f:
        return np.asarray(pickle.load(f), dtype=np.float32)


def load_tracks(mono_root, camera_names):
    tracks = []
    for cam in camera_names:
        path = Path(mono_root) / cam / "mono_track_enhanced.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        data = np.load(path, allow_pickle=True)
        tracks.append({k: data[k] for k in data.files})
    frame_names = [np.asarray(t["frame_name"]).astype(str) for t in tracks]
    base = frame_names[0]
    for cam, names in zip(camera_names[1:], frame_names[1:]):
        if len(names) != len(base) or np.any(names != base):
            raise ValueError(f"Frame names are not aligned for {cam}")
    return tracks, base


def projection_matrices(calib_root, camera_names, mode):
    ps, ks, ts = [], [], []
    for cam in camera_names:
        cam_dir = Path(calib_root) / cam
        k = load_pickle(cam_dir / "cam_intr.pkl")
        extr = load_pickle(cam_dir / "cam_extr.pkl")
        if extr.shape != (4, 4):
            raise ValueError(f"Expected 4x4 extrinsic for {cam}, got {extr.shape}")
        if mode == "world_to_cam":
            w2c = extr
        elif mode == "cam_to_world":
            w2c = np.linalg.inv(extr)
        else:
            raise ValueError(mode)
        p = k @ w2c[:3, :]
        ps.append(p.astype(np.float32))
        ks.append(k.astype(np.float32))
        ts.append(w2c.astype(np.float32))
    return np.stack(ps), np.stack(ks), np.stack(ts)


def keypoints2d_observation(track, source):
    if source == "vitpose":
        return np.asarray(track["keypoints2d_vitpose"], dtype=np.float32)
    if source == "hamer_proj":
        if "keypoints2d_hamer_proj_enhanced" not in track:
            raise KeyError("mono_track_enhanced.npz does not contain keypoints2d_hamer_proj_enhanced")
        xy = np.asarray(track["keypoints2d_hamer_proj_enhanced"], dtype=np.float32)
        if xy.ndim != 3 or xy.shape[1:] != (21, 2):
            raise ValueError(f"Expected keypoints2d_hamer_proj_enhanced shape (T,21,2), got {xy.shape}")
        conf = np.ones(xy.shape[:2] + (1,), dtype=np.float32)
        conf[~np.isfinite(xy).all(axis=2, keepdims=True)] = 0.0
        return np.concatenate([xy, conf], axis=2)
    raise ValueError(source)


def stack_keypoints2d_observations(tracks, source):
    return np.stack([keypoints2d_observation(tr, source) for tr in tracks], axis=1).astype(np.float32)


def triangulate_dlt(obs, proj_mats, weights):
    rows = []
    for xy, p, w in zip(obs, proj_mats, weights):
        if not np.isfinite(xy).all() or w <= 0:
            continue
        x, y = float(xy[0]), float(xy[1])
        rows.append(float(w) * (x * p[2] - p[0]))
        rows.append(float(w) * (y * p[2] - p[1]))
    if len(rows) < 4:
        return None
    a = np.stack(rows, axis=0)
    try:
        _, _, vt = np.linalg.svd(a)
    except np.linalg.LinAlgError:
        return None
    x = vt[-1]
    if abs(float(x[3])) < 1e-8:
        return None
    return (x[:3] / x[3]).astype(np.float32)


def reproject(points_world, proj_mats):
    points = np.asarray(points_world, dtype=np.float32)
    flat = points.reshape(-1, 3)
    homog = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float32)], axis=1)
    out = []
    for p in proj_mats:
        uvw = homog @ p.T
        z = uvw[:, 2:3]
        xy = uvw[:, :2] / np.clip(z, 1e-8, None)
        out.append(xy.reshape(points.shape[:-1] + (2,)))
    return np.stack(out, axis=0).astype(np.float32)


def reprojection_errors(points_world, tracks, proj_mats, min_keypoint_conf, keypoint_source):
    reproj_xy = np.transpose(reproject(points_world, proj_mats), (1, 0, 2, 3))
    t_count, num_cams = reproj_xy.shape[:2]
    err = np.full((t_count, num_cams, 21), np.nan, dtype=np.float32)
    for c, tr in enumerate(tracks):
        obs = keypoints2d_observation(tr, keypoint_source)
        for t in range(t_count):
            for j in range(21):
                kp = obs[t, j]
                if np.isfinite(kp[:2]).all() and float(kp[2]) >= min_keypoint_conf and np.isfinite(reproj_xy[t, c, j]).all():
                    err[t, c, j] = np.linalg.norm(reproj_xy[t, c, j] - kp[:2])
    return reproj_xy.astype(np.float32), err.astype(np.float32)


def ray_angle_deg(obs_pair, proj_pair):
    # Approximate camera centers and backprojected rays from projection matrices.
    rays = []
    centers = []
    for xy, p in zip(obs_pair, proj_pair):
        m = p[:, :3]
        q = p[:, 3]
        center = -np.linalg.pinv(m) @ q
        ray = np.linalg.pinv(m) @ np.asarray([xy[0], xy[1], 1.0], dtype=np.float32)
        ray = ray / max(np.linalg.norm(ray), 1e-8)
        rays.append(ray)
        centers.append(center)
    cosang = float(np.clip(np.dot(rays[0], rays[1]), -1.0, 1.0))
    return math.degrees(math.acos(abs(cosang)))


def weighted_similarity_align(src, dst, weights):
    src = np.asarray(src, dtype=np.float32)
    dst = np.asarray(dst, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    ok = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1) & np.isfinite(weights) & (weights > 0)
    if ok.sum() < 3:
        return None
    src = src[ok]
    dst = dst[ok]
    weights = weights[ok]
    weights = weights / max(float(weights.sum()), 1e-8)

    src_mu = np.sum(src * weights[:, None], axis=0)
    dst_mu = np.sum(dst * weights[:, None], axis=0)
    src_c = src - src_mu
    dst_c = dst - dst_mu
    cov = (src_c * weights[:, None]).T @ dst_c
    try:
        u, svals, vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return None
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1] *= -1.0
        rot = vt.T @ u.T
    denom = float(np.sum(weights * np.sum(src_c * src_c, axis=1)))
    if denom < 1e-8:
        return None
    scale = float(np.sum(svals) / denom)
    trans = dst_mu - scale * (src_mu @ rot.T)
    aligned = scale * (np.asarray(src, dtype=np.float32) @ rot.T) + trans
    err = np.linalg.norm(aligned - dst, axis=1)
    return rot.astype(np.float32), float(scale), trans.astype(np.float32), float(np.nanmedian(err))


def apply_similarity(points, rot, scale, trans):
    return (float(scale) * (np.asarray(points, dtype=np.float32) @ rot.T) + np.asarray(trans, dtype=np.float32)).astype(np.float32)


def triangulate_sequence(tracks, camera_names, proj_mats, min_keypoint_conf, min_ray_angle_deg, robust, keypoint_source, view_prior=None):
    num_cams = len(camera_names)
    t_count = len(tracks[0]["frame_name"])
    joints = np.full((t_count, 21, 3), np.nan, dtype=np.float32)
    reproj = np.full((t_count, num_cams, 21), np.nan, dtype=np.float32)
    reproj_xy = np.full((t_count, num_cams, 21, 2), np.nan, dtype=np.float32)
    view_valid_joint = np.zeros((t_count, num_cams, 21), dtype=bool)
    triangulated_joint = np.zeros((t_count, 21), dtype=bool)
    ray_angle = np.full((t_count, 21), np.nan, dtype=np.float32)

    keypoints2d = [keypoints2d_observation(tr, keypoint_source) for tr in tracks]
    valid = [np.asarray(tr["valid_enhanced"], dtype=bool) for tr in tracks]
    single = [np.asarray(tr["single_confidence"], dtype=np.float32) for tr in tracks]
    if view_prior is not None:
        view_prior = np.asarray(view_prior, dtype=np.float32)

    for t in range(t_count):
        for j in range(21):
            usable = []
            obs = []
            weights = []
            for c in range(num_cams):
                kp = keypoints2d[c][t, j]
                ok = bool(valid[c][t]) and np.isfinite(kp[:2]).all() and float(kp[2]) >= min_keypoint_conf
                if ok:
                    usable.append(c)
                    obs.append(kp[:2])
                    prior = float(single[c][t]) if view_prior is None else float(view_prior[t, c])
                    weights.append(max(1e-3, float(kp[2]) * prior))
                    view_valid_joint[t, c, j] = True
            if len(usable) < 2:
                continue

            obs_arr = np.asarray(obs, dtype=np.float32)
            p_arr = proj_mats[np.asarray(usable)]
            w_arr = np.asarray(weights, dtype=np.float32)
            if len(usable) == 2:
                ray_angle[t, j] = ray_angle_deg(obs_arr, p_arr)
                if ray_angle[t, j] < min_ray_angle_deg:
                    w_arr *= 0.35

            point = triangulate_dlt(obs_arr, p_arr, w_arr)
            if point is None:
                continue

            if robust and len(usable) >= 3:
                tmp_xy = reproject(point.reshape(1, 3), p_arr)[:, 0]
                tmp_err = np.linalg.norm(tmp_xy - obs_arr, axis=1)
                worst_i = int(np.nanargmax(tmp_err))
                med = float(np.nanmedian(tmp_err))
                if tmp_err[worst_i] > 60.0 and tmp_err[worst_i] > 2.0 * max(med, 1.0):
                    keep = [i for i in range(len(usable)) if i != worst_i]
                    if len(keep) >= 2:
                        point2 = triangulate_dlt(obs_arr[keep], p_arr[keep], w_arr[keep])
                        if point2 is not None:
                            point = point2
                            usable = [usable[i] for i in keep]
                            obs_arr = obs_arr[keep]
                            p_arr = p_arr[keep]

            joints[t, j] = point
            triangulated_joint[t, j] = True
            all_xy = reproject(point.reshape(1, 3), proj_mats)[:, 0]
            reproj_xy[t, :, j] = all_xy
            for c in range(num_cams):
                kp = keypoints2d[c][t, j]
                if np.isfinite(kp[:2]).all() and float(kp[2]) >= min_keypoint_conf:
                    reproj[t, c, j] = np.linalg.norm(all_xy[c] - kp[:2])

    return joints, reproj_xy, reproj, view_valid_joint, triangulated_joint, ray_angle


def choose_extrinsic_mode(tracks, camera_names, calib_root, min_keypoint_conf, keypoint_source):
    results = []
    for mode in ["world_to_cam", "cam_to_world"]:
        proj, _, _ = projection_matrices(calib_root, camera_names, mode)
        _, _, err, _, tri, _ = triangulate_sequence(
            tracks, camera_names, proj, min_keypoint_conf, min_ray_angle_deg=0.0, robust=False, keypoint_source=keypoint_source
        )
        valid_err = err[np.isfinite(err)]
        joint_ratio = float(tri.mean()) if tri.size else 0.0
        median = float(np.nanmedian(valid_err)) if valid_err.size else float("inf")
        results.append((median, -joint_ratio, mode))
    results.sort()
    return results[0][2], {mode: {"median_reprojection_error_px": med, "triangulated_joint_ratio": -ratio} for med, ratio, mode in results}


def rolling_mean(values, window):
    out = np.zeros_like(values, dtype=np.float32)
    half = window // 2
    for t in range(values.shape[0]):
        lo = max(0, t - half)
        hi = min(values.shape[0], t + half + 1)
        out[t] = np.nanmean(values[lo:hi], axis=0)
    return out


def compute_cross_view_agreement(tracks, camera_names, keypoint_source):
    num_cams = len(camera_names)
    t_count = len(tracks[0]["frame_name"])
    single = np.stack([np.asarray(tr["single_confidence"], dtype=np.float32) for tr in tracks], axis=1)
    valid = np.stack([np.asarray(tr["valid_enhanced"], dtype=bool) for tr in tracks], axis=1)
    bbox = np.stack([np.asarray(tr["bbox_xyxy_enhanced"], dtype=np.float32) for tr in tracks], axis=1)
    mask_area = np.stack([np.asarray(tr.get("mask_area", np.full((t_count,), np.nan)), dtype=np.float32) for tr in tracks], axis=1)
    keypoints2d = stack_keypoints2d_observations(tracks, keypoint_source)

    bbox_area = np.maximum(0.0, bbox[..., 2] - bbox[..., 0]) * np.maximum(0.0, bbox[..., 3] - bbox[..., 1])
    bbox_delta = np.zeros((t_count, num_cams), dtype=np.float32)
    mask_delta = np.zeros((t_count, num_cams), dtype=np.float32)
    wrist_step = np.zeros((t_count, num_cams), dtype=np.float32)
    for t in range(1, t_count):
        bbox_delta[t] = np.abs(np.log((bbox_area[t] + 1.0) / (bbox_area[t - 1] + 1.0)))
        mask_delta[t] = np.abs(np.log((mask_area[t] + 1.0) / (mask_area[t - 1] + 1.0)))
        for c in range(num_cams):
            if np.isfinite(keypoints2d[t, c, 0, :2]).all() and np.isfinite(keypoints2d[t - 1, c, 0, :2]).all():
                wrist_step[t, c] = np.linalg.norm(keypoints2d[t, c, 0, :2] - keypoints2d[t - 1, c, 0, :2]) / 1500.0

    cross = np.zeros((t_count, num_cams), dtype=np.float32)
    for t in range(t_count):
        for c in range(num_cams):
            others = [i for i in range(num_cams) if i != c]
            conf_ref = np.nanmedian(single[t, others])
            conf_agree = math.exp(-abs(float(single[t, c] - conf_ref)) / 0.30)
            valid_agree = 1.0 if valid[t, c] and valid[t, others].any() else (0.4 if valid[t, c] else 0.0)
            area_ref = np.nanmedian(bbox_delta[t, others])
            area_agree = math.exp(-abs(float(bbox_delta[t, c] - area_ref)) / 1.0)
            other_mask = mask_delta[t, others]
            if np.isfinite(mask_delta[t, c]) and np.isfinite(other_mask).any():
                mask_ref = np.nanmedian(other_mask)
                mask_agree = math.exp(-abs(float(mask_delta[t, c] - mask_ref)) / 1.0)
            else:
                mask_agree = 0.7
            wrist_ref = np.nanmedian(wrist_step[t, others])
            wrist_agree = math.exp(-abs(float(wrist_step[t, c] - wrist_ref)) / 0.08)
            cross[t, c] = np.clip(
                0.30 * conf_agree + 0.20 * valid_agree + 0.20 * area_agree + 0.15 * mask_agree + 0.15 * wrist_agree,
                0.0,
                1.0,
            )
    return cross.astype(np.float32)


FINGER_JOINT_GROUPS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}


def compute_occlusion_metrics(tracks, reproj_err, min_keypoint_conf, keypoint_source):
    """Estimate per-view occlusion from cross-view evidence.

    A joint is likely occluded in camera c when camera c has low 2D evidence or
    poor reprojection agreement, while another camera sees the same fused joint
    clearly. This is not ground-truth visibility; it is a diagnostic score for
    reports and view filtering.
    """
    keypoints2d = stack_keypoints2d_observations(tracks, keypoint_source)
    valid = np.stack([np.asarray(tr["valid_enhanced"], dtype=bool) for tr in tracks], axis=1)
    conf = keypoints2d[..., 2]
    finite_xy = np.isfinite(keypoints2d[..., :2]).all(axis=-1)
    conf_score = np.clip((conf - min_keypoint_conf) / max(1e-6, 1.0 - min_keypoint_conf), 0.0, 1.0)
    conf_score[~finite_xy] = 0.0
    reproj_score = np.exp(-np.asarray(reproj_err, dtype=np.float32) / 30.0)
    reproj_score[~np.isfinite(reproj_score)] = 0.0
    self_visibility = np.clip(0.65 * conf_score + 0.35 * reproj_score, 0.0, 1.0)
    self_visibility = np.where(valid[:, :, None], self_visibility, 0.0).astype(np.float32)

    t_count, num_cams, num_joints = self_visibility.shape
    other_visibility = np.zeros_like(self_visibility, dtype=np.float32)
    for c in range(num_cams):
        others = [i for i in range(num_cams) if i != c]
        other_visibility[:, c] = np.nanmax(self_visibility[:, others], axis=1)

    occlusion_score = np.clip((1.0 - self_visibility) * other_visibility, 0.0, 1.0).astype(np.float32)
    joint_occluded = (occlusion_score >= 0.45) & (other_visibility >= 0.50)
    view_occlusion_score = np.nanmean(occlusion_score, axis=2).astype(np.float32)
    finger_occlusion_score = {}
    finger_occluded = {}
    for name, ids in FINGER_JOINT_GROUPS.items():
        ids = np.asarray(ids, dtype=np.int32)
        finger_occlusion_score[name] = np.nanmean(occlusion_score[:, :, ids], axis=2).astype(np.float32)
        finger_occluded[name] = (finger_occlusion_score[name] >= 0.45) & (np.nanmax(other_visibility[:, :, ids], axis=2) >= 0.50)

    return {
        "joint_visibility_score": self_visibility.astype(np.float32),
        "joint_other_view_visibility_score": other_visibility.astype(np.float32),
        "joint_occlusion_score": occlusion_score,
        "joint_occluded_mask": joint_occluded.astype(bool),
        "view_occlusion_score": view_occlusion_score,
        "finger_occlusion_score": finger_occlusion_score,
        "finger_occluded": finger_occluded,
    }


def state_from_quality(q):
    if q >= 0.75:
        return "good"
    if q >= 0.50:
        return "usable"
    if q >= 0.30:
        return "weak"
    return "bad"


def normalize_weights(view_quality, valid):
    w = np.where(valid, np.maximum(view_quality, 0.0), 0.0).astype(np.float32)
    sums = w.sum(axis=1, keepdims=True)
    out = np.divide(w, np.maximum(sums, 1e-6), out=np.zeros_like(w), where=sums > 1e-6)
    return out


def build_hamer_relative_candidates(tracks, geom_joints, geom_valid, view_quality, dropped):
    num_cams = len(tracks)
    t_count = len(tracks[0]["frame_name"])
    candidate_rel = np.full((t_count, num_cams, 21, 3), np.nan, dtype=np.float32)
    candidate_valid = np.zeros((t_count, num_cams), dtype=bool)
    alignment_error = np.full((t_count, num_cams), np.nan, dtype=np.float32)
    alignment_scale = np.full((t_count, num_cams), np.nan, dtype=np.float32)
    used_previous_alignment = np.zeros((t_count, num_cams), dtype=bool)
    align_ids = np.asarray([0, 5, 6, 9, 10, 13, 14, 17, 18], dtype=np.int32)
    last_transform = [None for _ in range(num_cams)]

    for t in range(t_count):
        geom_frame = np.asarray(geom_joints[t], dtype=np.float32)
        geom_ok = np.asarray(geom_valid[t], dtype=bool) & np.isfinite(geom_frame).all(axis=1)
        if geom_ok[[0, 5, 9, 13, 17]].any():
            if geom_ok[0]:
                geom_anchor = geom_frame[0]
            else:
                geom_anchor = np.nanmean(geom_frame[[i for i in [5, 9, 13, 17] if geom_ok[i]]], axis=0)
        else:
            geom_anchor = None

        for c, tr in enumerate(tracks):
            if not bool(tr["valid_enhanced"][t]) or bool(dropped[t, c]):
                continue
            hamer = np.asarray(tr["joints3d_hamer_enhanced"][t], dtype=np.float32)
            if hamer.shape != (21, 3) or not np.isfinite(hamer[0]).all():
                continue
            local = hamer - hamer[0]
            if not np.isfinite(local).all():
                continue

            transform = None
            if geom_anchor is not None:
                usable = [int(i) for i in align_ids if geom_ok[int(i)] and np.isfinite(local[int(i)]).all()]
                if len(usable) >= 3:
                    src = local[usable]
                    dst = geom_frame[usable] - geom_anchor
                    weights = np.full((len(usable),), max(float(view_quality[t, c]), 1e-3), dtype=np.float32)
                    fitted = weighted_similarity_align(src, dst, weights)
                    if fitted is not None:
                        rot, scale, trans, err = fitted
                        if 0.001 <= scale <= 1000.0 and np.isfinite(err):
                            transform = (rot, scale, trans, err)
                            last_transform[c] = transform

            if transform is None and last_transform[c] is not None:
                transform = last_transform[c]
                used_previous_alignment[t, c] = True
            if transform is None:
                continue

            rot, scale, trans, err = transform
            rel = apply_similarity(local, rot, scale, trans)
            rel = rel - rel[0]
            candidate_rel[t, c] = rel
            candidate_valid[t, c] = True
            alignment_error[t, c] = float(err)
            alignment_scale[t, c] = float(scale)

    return candidate_rel, candidate_valid, alignment_error, alignment_scale, used_previous_alignment


def anchor_relative_hand(geom_joints_t, geom_valid_t, rel_t):
    anchor_ids = [0, 5, 9, 13, 17]
    anchors = []
    weights = []
    for j in anchor_ids:
        if geom_valid_t[j] and np.isfinite(geom_joints_t[j]).all() and np.isfinite(rel_t[j]).all():
            anchors.append(geom_joints_t[j] - rel_t[j])
            weights.append(3.0 if j == 0 else 1.0)
    if not anchors:
        return None
    anchors = np.asarray(anchors, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    weights = weights / max(float(weights.sum()), 1e-8)
    return np.sum(anchors * weights[:, None], axis=0).astype(np.float32)


def fuse_hamer_relative_hand(tracks, geom_joints, geom_valid, view_quality, dropped, best_idx, mode):
    candidate_rel, candidate_valid, alignment_error, alignment_scale, used_previous_alignment = build_hamer_relative_candidates(
        tracks, geom_joints, geom_valid, view_quality, dropped
    )
    t_count, num_cams = candidate_valid.shape
    final = np.full((t_count, 21, 3), np.nan, dtype=np.float32)
    final_rel = np.full((t_count, 21, 3), np.nan, dtype=np.float32)
    anchor = np.full((t_count, 3), np.nan, dtype=np.float32)
    valid = np.zeros((t_count,), dtype=bool)
    source_camera = np.full((t_count,), -1, dtype=np.int32)
    rel_weights = np.zeros((t_count, num_cams), dtype=np.float32)

    for t in range(t_count):
        usable = candidate_valid[t] & np.isfinite(view_quality[t])
        if not usable.any():
            continue
        if mode == "best_view_hamer_relative":
            order = []
            if 0 <= int(best_idx[t]) < num_cams:
                order.append(int(best_idx[t]))
            order.extend([int(i) for i in np.argsort(-view_quality[t]) if int(i) not in order])
            chosen = next((i for i in order if usable[i]), None)
            if chosen is None:
                continue
            rel = candidate_rel[t, chosen]
            rel_weights[t, chosen] = 1.0
            source_camera[t] = int(chosen)
        elif mode == "hybrid_hamer_relative":
            weights = np.where(usable, np.maximum(view_quality[t], 0.0), 0.0).astype(np.float32)
            if weights.sum() <= 1e-6:
                continue
            weights = weights / weights.sum()
            rel = np.nansum(candidate_rel[t] * weights[:, None, None], axis=0)
            rel_weights[t] = weights
            source_camera[t] = int(np.nanargmax(weights))
        else:
            raise ValueError(mode)

        if not np.isfinite(rel).all():
            continue
        world_anchor = anchor_relative_hand(geom_joints[t], geom_valid[t], rel)
        if world_anchor is None:
            continue
        final_rel[t] = rel
        anchor[t] = world_anchor
        final[t] = world_anchor + rel
        valid[t] = True

    return {
        "joints": final,
        "relative_joints": final_rel,
        "anchor": anchor,
        "valid": valid,
        "source_camera": source_camera,
        "relative_weights": rel_weights,
        "candidate_relative_joints": candidate_rel,
        "candidate_valid": candidate_valid,
        "alignment_error": alignment_error,
        "alignment_scale": alignment_scale,
        "used_previous_alignment": used_previous_alignment,
    }


def draw_skeleton(image, keypoints, color=None, label_mode="fused"):
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape[0] < 21 or not np.isfinite(pts).any():
        return image
    max_abs_coord = 1_000_000
    for edge_idx, (i, j) in enumerate(MANO_SKELETON_EDGES):
        if not (np.isfinite(pts[i]).all() and np.isfinite(pts[j]).all()):
            continue
        if np.max(np.abs(pts[i, :2])) > max_abs_coord or np.max(np.abs(pts[j, :2])) > max_abs_coord:
            continue
        p1 = tuple(int(v) for v in np.round(pts[i, :2]).astype(int))
        p2 = tuple(int(v) for v in np.round(pts[j, :2]).astype(int))
        line_color = color if color is not None else FINGER_EDGE_COLORS_BGR[edge_idx]
        cv2.line(image, p1, p2, (0, 0, 0), 5, lineType=cv2.LINE_AA)
        cv2.line(image, p1, p2, line_color, 3, lineType=cv2.LINE_AA)
    for pt in pts:
        if not np.isfinite(pt).all():
            continue
        if np.max(np.abs(pt[:2])) > max_abs_coord:
            continue
        p = tuple(int(v) for v in np.round(pt[:2]).astype(int))
        cv2.circle(image, p, 5, (0, 0, 0), -1, lineType=cv2.LINE_AA)
        cv2.circle(image, p, 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    return image


def draw_vitpose_points(image, keypoints):
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape[0] < 21:
        return image
    for pt in pts:
        if not np.isfinite(pt[:2]).all() or (pt.shape[0] >= 3 and pt[2] < 0.3):
            continue
        p = tuple(np.round(pt[:2]).astype(int))
        cv2.circle(image, p, 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(image, p, 4, (255, 80, 80), 1, lineType=cv2.LINE_AA)
    return image


def put_text_lines(image, lines):
    y = 28
    for line in lines:
        cv2.putText(image, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        y += 23
    return image


def frame_path(frame_dir, frame_name):
    for suffix in [".jpg", ".png", ".jpeg"]:
        p = Path(frame_dir) / f"{frame_name}{suffix}"
        if p.exists():
            return p
    return Path(frame_dir) / f"{frame_name}.jpg"


def resolve_frame_root(frame_root, session, camera):
    frame_root = Path(frame_root)
    candidates = [
        frame_root / session / camera,
        frame_root / session / "frames" / camera,
        frame_root / "frames" / session / camera,
        frame_root / camera,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def open_writer(path, fps, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {path}")
    return writer


def transcode_h264(src, dst):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)
    ], check=True)
    if src != dst and Path(src).exists():
        Path(src).unlink()


def render_videos(
    out_root,
    session,
    camera_names,
    frame_roots,
    tracks,
    fused_xy,
    view_quality,
    reproj_err,
    best_idx,
    dropped,
    fps,
    keyframe_stride,
    fusion_mode,
    source_idx=None,
):
    out_root = Path(out_root)
    videos = out_root / "videos"
    report = out_root / "report_frames"
    videos.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    frame_names = np.asarray(tracks[0]["frame_name"]).astype(str)
    outputs = {}
    for c, cam in enumerate(camera_names):
        first = cv2.imread(str(frame_path(frame_roots[c], frame_names[0])))
        if first is None:
            raise FileNotFoundError(frame_path(frame_roots[c], frame_names[0]))
        h, w = first.shape[:2]
        video = videos / f"{session}_{cam}_multiview_fused_overlay.mp4"
        tmp = video.with_name(f"{video.stem}__tmp_mpeg4.mp4")
        writer = open_writer(tmp, fps, w, h)
        cam_report = report / cam
        cam_report.mkdir(parents=True, exist_ok=True)
        for t, name in enumerate(frame_names):
            image = cv2.imread(str(frame_path(frame_roots[c], name)))
            if image is None:
                image = np.zeros((h, w, 3), dtype=np.uint8)
            image = draw_skeleton(image, fused_xy[t, c], color=None)
            q = float(view_quality[t, c])
            e = reproj_err[t, c]
            med_err = float(np.nanmedian(e)) if np.isfinite(e).any() else float("nan")
            best_name = camera_names[int(best_idx[t])] if best_idx[t] >= 0 else "none"
            source_name = camera_names[int(source_idx[t])] if source_idx is not None and source_idx[t] >= 0 else best_name
            lines = [
                f"frame={int(tracks[c]['frame_id'][t])} fused_view_q={q:.3f} err={med_err:.1f}px",
                f"single={float(tracks[c]['single_confidence'][t]):.3f} source={source_name} best={best_name} dropped={int(dropped[t, c])}",
                f"{fusion_mode}: predicted 3D keypoints reproj",
            ]
            image = put_text_lines(image, lines)
            if dropped[t, c]:
                cv2.rectangle(image, (8, 8), (w - 8, h - 8), (0, 0, 255), 4, lineType=cv2.LINE_AA)
            writer.write(image)
            if t % max(1, keyframe_stride) == 0 or dropped[t, c]:
                cv2.imwrite(str(cam_report / f"{name}_multiview_fused_overlay.jpg"), image)
        writer.release()
        transcode_h264(tmp, video)
        outputs[cam] = str(video)
    return outputs


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main(args):
    camera_names = args.camera_names
    tracks, frame_names = load_tracks(args.mono_root, camera_names)
    if args.extrinsic_mode == "auto":
        extrinsic_mode, extrinsic_candidates = choose_extrinsic_mode(
            tracks, camera_names, args.calib_root, args.min_keypoint_conf, args.keypoint_source
        )
    else:
        extrinsic_mode = args.extrinsic_mode
        extrinsic_candidates = {}
    proj_mats, cam_intr, world_to_cam = projection_matrices(args.calib_root, camera_names, extrinsic_mode)
    keypoints2d_used = stack_keypoints2d_observations(tracks, args.keypoint_source)

    probe_joints, probe_reproj_xy, probe_reproj_err, probe_view_valid_joint, probe_tri_joint, probe_ray_angle = triangulate_sequence(
        tracks, camera_names, proj_mats, args.min_keypoint_conf, args.min_ray_angle_deg, robust=True, keypoint_source=args.keypoint_source
    )
    t_count = len(frame_names)
    num_cams = len(camera_names)

    single = np.stack([np.asarray(t["single_confidence"], dtype=np.float32) for t in tracks], axis=1)
    valid_enh = np.stack([np.asarray(t["valid_enhanced"], dtype=bool) for t in tracks], axis=1)
    cross = compute_cross_view_agreement(tracks, camera_names, args.keypoint_source)
    view_history = rolling_mean(single * valid_enh.astype(np.float32), args.history_window)
    med_err = np.nanmedian(probe_reproj_err, axis=2)
    calib_score = np.exp(-med_err / 25.0).astype(np.float32)
    calib_score[~np.isfinite(calib_score)] = 0.50
    view_quality_without_geometry = np.clip(0.4 * single + 0.2 * cross + 0.1 * view_history + 0.3 * 0.50, 0.0, 1.0).astype(np.float32)
    view_quality = np.clip(
        args.weight_single * single
        + args.weight_cross * cross
        + args.weight_reprojection * calib_score
        + args.weight_history * view_history,
        0.0,
        1.0,
    ).astype(np.float32)
    view_quality[~valid_enh] *= 0.25
    view_state = np.asarray([[state_from_quality(float(view_quality[t, c])) for c in range(num_cams)] for t in range(t_count)])
    dropped = (view_quality < args.drop_quality) | (~valid_enh)
    view_weights = normalize_weights(view_quality, valid_enh & ~dropped)

    joints_fused_raw, fused_reproj_xy, fused_reproj_err, view_valid_joint, tri_joint, ray_angle = triangulate_sequence(
        tracks,
        camera_names,
        proj_mats,
        args.min_keypoint_conf,
        args.min_ray_angle_deg,
        robust=True,
        keypoint_source=args.keypoint_source,
        view_prior=np.where(dropped, 0.0, view_quality),
    )
    triangulated_reproj_xy = fused_reproj_xy.copy()
    triangulated_reproj_err = fused_reproj_err.copy()
    best_idx = np.full((t_count,), -1, dtype=np.int32)
    for t in range(t_count):
        if np.isfinite(view_quality[t]).any():
            best_idx[t] = int(np.nanargmax(np.where(valid_enh[t], view_quality[t], -1.0)))

    hybrid = None
    if args.fusion_mode == "triangulated_2d":
        valid_fused = tri_joint.sum(axis=1) >= args.min_valid_joints
        joints_final = joints_fused_raw.copy()
    else:
        hybrid = fuse_hamer_relative_hand(
            tracks,
            joints_fused_raw,
            tri_joint,
            view_quality,
            dropped,
            best_idx,
            args.fusion_mode,
        )
        valid_fused = hybrid["valid"] & (np.isfinite(hybrid["joints"]).all(axis=(1, 2)))
        joints_final = hybrid["joints"].copy()

    if not args.disable_time_smooth:
        joints_final = _smooth_array(joints_final, valid_fused, args.smooth_window, max_gap=args.max_interp_gap)
    joints_final[~valid_fused] = np.nan
    fused_reproj, fused_reproj_err = reprojection_errors(joints_final, tracks, proj_mats, args.min_keypoint_conf, args.keypoint_source)
    occlusion = compute_occlusion_metrics(tracks, fused_reproj_err, args.min_keypoint_conf, args.keypoint_source)
    geometry_available = valid_fused.copy()

    empty_hybrid = {
        "relative_joints": np.full_like(joints_final, np.nan, dtype=np.float32),
        "anchor": np.full((t_count, 3), np.nan, dtype=np.float32),
        "source_camera": np.full((t_count,), -1, dtype=np.int32),
        "relative_weights": np.zeros((t_count, num_cams), dtype=np.float32),
        "candidate_relative_joints": np.full((t_count, num_cams, 21, 3), np.nan, dtype=np.float32),
        "candidate_valid": np.zeros((t_count, num_cams), dtype=bool),
        "alignment_error": np.full((t_count, num_cams), np.nan, dtype=np.float32),
        "alignment_scale": np.full((t_count, num_cams), np.nan, dtype=np.float32),
        "used_previous_alignment": np.zeros((t_count, num_cams), dtype=bool),
    }
    hybrid_out = empty_hybrid if hybrid is None else hybrid

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_ids = np.asarray(tracks[0]["frame_id"], dtype=np.int32)
    timestamps = np.asarray(tracks[0]["timestamp_sec"], dtype=np.float32)
    npz_path = out_dir / "fused_hand_trajectory.npz"
    np.savez_compressed(
        npz_path,
        frame_id=frame_ids,
        frame_name=frame_names,
        timestamp_sec=timestamps,
        camera_names=np.asarray(camera_names),
        extrinsic_mode=np.asarray(extrinsic_mode),
        cam_intr=cam_intr.astype(np.float32),
        world_to_cam=world_to_cam.astype(np.float32),
        projection_matrices=proj_mats.astype(np.float32),
        fusion_mode=np.asarray(args.fusion_mode),
        keypoint_source=np.asarray(args.keypoint_source),
        keypoints2d_observed=keypoints2d_used.astype(np.float32),
        joints3d_world_probe=probe_joints.astype(np.float32),
        joints3d_world_raw=joints_fused_raw.astype(np.float32),
        joints3d_world_triangulated_2d=joints_fused_raw.astype(np.float32),
        joints3d_world_fused=joints_final.astype(np.float32),
        joints3d_world_smoothed=joints_final.astype(np.float32),
        joints2d_reprojected=fused_reproj.astype(np.float32),
        reprojection_error_px=fused_reproj_err.astype(np.float32),
        triangulated_2d_reprojection_error_px=triangulated_reproj_err.astype(np.float32),
        triangulated_2d_reprojected=triangulated_reproj_xy.astype(np.float32),
        probe_reprojection_error_px=probe_reproj_err.astype(np.float32),
        joint_visibility_score=occlusion["joint_visibility_score"].astype(np.float32),
        joint_other_view_visibility_score=occlusion["joint_other_view_visibility_score"].astype(np.float32),
        joint_occlusion_score=occlusion["joint_occlusion_score"].astype(np.float32),
        joint_occluded_mask=occlusion["joint_occluded_mask"].astype(bool),
        view_occlusion_score=occlusion["view_occlusion_score"].astype(np.float32),
        thumb_occlusion_score=occlusion["finger_occlusion_score"]["thumb"].astype(np.float32),
        index_occlusion_score=occlusion["finger_occlusion_score"]["index"].astype(np.float32),
        middle_occlusion_score=occlusion["finger_occlusion_score"]["middle"].astype(np.float32),
        ring_occlusion_score=occlusion["finger_occlusion_score"]["ring"].astype(np.float32),
        pinky_occlusion_score=occlusion["finger_occlusion_score"]["pinky"].astype(np.float32),
        thumb_occluded_mask=occlusion["finger_occluded"]["thumb"].astype(bool),
        index_occluded_mask=occlusion["finger_occluded"]["index"].astype(bool),
        middle_occluded_mask=occlusion["finger_occluded"]["middle"].astype(bool),
        ring_occluded_mask=occlusion["finger_occluded"]["ring"].astype(bool),
        pinky_occluded_mask=occlusion["finger_occluded"]["pinky"].astype(bool),
        triangulated_joint_mask=tri_joint.astype(bool),
        probe_triangulated_joint_mask=probe_tri_joint.astype(bool),
        hybrid_relative_joints=hybrid_out["relative_joints"].astype(np.float32),
        hybrid_anchor_world=hybrid_out["anchor"].astype(np.float32),
        hybrid_source_camera_index=hybrid_out["source_camera"].astype(np.int32),
        hybrid_relative_view_weights=hybrid_out["relative_weights"].astype(np.float32),
        hybrid_candidate_relative_joints=hybrid_out["candidate_relative_joints"].astype(np.float32),
        hybrid_candidate_valid=hybrid_out["candidate_valid"].astype(bool),
        hybrid_alignment_error=hybrid_out["alignment_error"].astype(np.float32),
        hybrid_alignment_scale=hybrid_out["alignment_scale"].astype(np.float32),
        hybrid_used_previous_alignment=hybrid_out["used_previous_alignment"].astype(bool),
        geometry_available=geometry_available.astype(bool),
        valid_fused=valid_fused.astype(bool),
        view_valid_joint_mask=view_valid_joint.astype(bool),
        ray_angle_deg=ray_angle.astype(np.float32),
        probe_ray_angle_deg=probe_ray_angle.astype(np.float32),
        mono_single_confidence=single.astype(np.float32),
        cross_view_agreement=cross.astype(np.float32),
        calib_reprojection_score=calib_score.astype(np.float32),
        calib_reprojection_error_px=med_err.astype(np.float32),
        view_history_score=view_history.astype(np.float32),
        view_quality=view_quality.astype(np.float32),
        view_quality_without_geometry=view_quality_without_geometry.astype(np.float32),
        view_weights=view_weights.astype(np.float32),
        view_state=view_state,
        valid_enhanced=valid_enh.astype(bool),
        quality_flags=np.stack([np.asarray(t["quality_flags"]) for t in tracks], axis=1),
        best_camera_index=best_idx.astype(np.int32),
        dropped_view_mask=dropped.astype(bool),
        weights=np.asarray([args.weight_single, args.weight_cross, args.weight_reprojection, args.weight_history], dtype=np.float32),
        time_smoothing_enabled=np.asarray(not args.disable_time_smooth),
    )

    rows = []
    for t in range(t_count):
        for c, cam in enumerate(camera_names):
            rows.append([
                int(frame_ids[t]), str(frame_names[t]), cam,
                float(single[t, c]), float(cross[t, c]), float(calib_score[t, c]), float(view_history[t, c]),
                float(view_quality[t, c]), str(view_state[t, c]), int(best_idx[t] == c), int(dropped[t, c]),
                None if not np.isfinite(med_err[t, c]) else float(med_err[t, c]),
                float(occlusion["view_occlusion_score"][t, c]),
                float(occlusion["finger_occlusion_score"]["thumb"][t, c]),
                int(occlusion["finger_occluded"]["thumb"][t, c]),
            ])
    write_csv(out_dir / "view_quality.csv", [
        "frame_id", "frame_name", "camera", "single_confidence", "cross_view_agreement",
        "calib_reprojection_score", "view_history_score", "view_quality", "view_state",
        "is_best_camera", "dropped_view", "median_reprojection_error_px",
        "view_occlusion_score", "thumb_occlusion_score", "thumb_occluded"
    ], rows)

    summary = {
        "session": args.session,
        "camera_names": camera_names,
        "mono_root": str(args.mono_root),
        "calib_root": str(args.calib_root),
        "out_dir": str(out_dir),
        "weights": {
            "single_confidence": args.weight_single,
            "cross_view_agreement": args.weight_cross,
            "calib_reprojection_score": args.weight_reprojection,
            "view_history_score": args.weight_history,
        },
        "fusion_mode": args.fusion_mode,
        "keypoint_source": args.keypoint_source,
        "extrinsic_mode": extrinsic_mode,
        "extrinsic_candidates": extrinsic_candidates,
        "num_frames": int(t_count),
        "valid_fused_frames": int(valid_fused.sum()),
        "valid_fused_ratio": float(valid_fused.mean()),
        "triangulated_joint_ratio": float(tri_joint.mean()),
        "median_reprojection_error_px": float(np.nanmedian(fused_reproj_err)) if np.isfinite(fused_reproj_err).any() else None,
        "triangulated_2d_median_reprojection_error_px": float(np.nanmedian(triangulated_reproj_err)) if np.isfinite(triangulated_reproj_err).any() else None,
        "probe_median_reprojection_error_px": float(np.nanmedian(probe_reproj_err)) if np.isfinite(probe_reproj_err).any() else None,
        "time_smoothing_enabled": bool(not args.disable_time_smooth),
        "mean_view_quality": {cam: float(np.nanmean(view_quality[:, i])) for i, cam in enumerate(camera_names)},
        "dropped_view_count": {cam: int(dropped[:, i].sum()) for i, cam in enumerate(camera_names)},
        "best_camera_count": {cam: int((best_idx == i).sum()) for i, cam in enumerate(camera_names)},
        "mean_view_occlusion_score": {cam: float(np.nanmean(occlusion["view_occlusion_score"][:, i])) for i, cam in enumerate(camera_names)},
        "thumb_occluded_frame_count": {cam: int(occlusion["finger_occluded"]["thumb"][:, i].sum()) for i, cam in enumerate(camera_names)},
        "joint_occluded_count": {cam: int(occlusion["joint_occluded_mask"][:, i].sum()) for i, cam in enumerate(camera_names)},
        "hybrid_source_camera_count": {
            cam: int((hybrid_out["source_camera"] == i).sum()) for i, cam in enumerate(camera_names)
        },
        "hybrid_candidate_valid_count": {
            cam: int(hybrid_out["candidate_valid"][:, i].sum()) for i, cam in enumerate(camera_names)
        },
    }
    with open(out_dir / "multiview_fused_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=_json_default)

    frame_roots = [resolve_frame_root(args.frame_root, args.session, cam) for cam in camera_names]
    videos = render_videos(
        args.output_root,
        args.session,
        camera_names,
        frame_roots,
        tracks,
        fused_reproj,
        view_quality,
        fused_reproj_err,
        best_idx,
        dropped,
        args.fps,
        args.keyframe_stride,
        args.fusion_mode,
        source_idx=hybrid_out["source_camera"],
    )
    summary["videos"] = videos
    with open(out_dir / "multiview_fused_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=_json_default)

    # Copy existing single-view mesh/MANO videos into the multiview output bundle for side-by-side review.
    copied = []
    bundle_dir = Path(args.output_root) / "single_view_reference_videos"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for cam in camera_names:
        for src in [
            Path(args.baseline_video_root) / f"{args.session}_{cam}_hamer_overlay.mp4",
            Path(args.enhanced_video_root) / f"{args.session}_{cam}_mono_enhanced_overlay.mp4",
            Path(args.enhanced_video_root) / f"{args.session}_{cam}_mask_overlay.mp4",
        ]:
            if src.exists():
                dst = bundle_dir / src.name
                shutil.copy2(src, dst)
                copied.append(str(dst))
    summary["single_view_reference_videos"] = copied
    with open(out_dir / "multiview_fused_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=_json_default)

    print(f"Wrote {npz_path}")
    print(f"extrinsic_mode={extrinsic_mode} valid_fused={summary['valid_fused_frames']}/{summary['num_frames']} median_err={summary['median_reprojection_error_px']}")
    for cam, video in videos.items():
        print(f"video[{cam}]={video}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fuse three mono-view HaMeR tracks into a calibrated multiview 3D hand trajectory.")
    parser.add_argument("--session", required=True)
    parser.add_argument("--camera_names", nargs="+", default=["camera_side_1", "camera_side_2", "camera_top"])
    parser.add_argument("--mono_root", required=True)
    parser.add_argument("--frame_root", default="outputs/hand_hamer/frames")
    parser.add_argument("--calib_root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--baseline_video_root", default="outputs/hand_hamer/videos")
    parser.add_argument("--enhanced_video_root", default="outputs/hand_hamer_enhanced/videos")
    parser.add_argument(
        "--fusion_mode",
        choices=["triangulated_2d", "best_view_hamer_relative", "hybrid_hamer_relative"],
        default="triangulated_2d",
        help="Final 3D hand source. Default restores the original calibrated multiview 21-joint triangulation pipeline.",
    )
    parser.add_argument(
        "--keypoint_source",
        choices=["hamer_proj", "vitpose"],
        default="hamer_proj",
        help="2D observations used for triangulation/reprojection metrics. Default: HaMeR projected 2D keypoints.",
    )
    parser.add_argument("--extrinsic_mode", choices=["auto", "world_to_cam", "cam_to_world"], default="auto")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--min_keypoint_conf", type=float, default=0.30)
    parser.add_argument("--min_valid_joints", type=int, default=8)
    parser.add_argument("--min_ray_angle_deg", type=float, default=3.0)
    parser.add_argument("--smooth_window", type=int, default=7)
    parser.add_argument("--max_interp_gap", type=int, default=5)
    parser.add_argument(
        "--disable_time_smooth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable temporal smoothing for final fused trajectory. Default: true.",
    )
    parser.add_argument("--history_window", type=int, default=15)
    parser.add_argument("--drop_quality", type=float, default=0.30)
    parser.add_argument("--keyframe_stride", type=int, default=60)
    parser.add_argument("--weight_single", type=float, default=0.35)
    parser.add_argument("--weight_cross", type=float, default=0.20)
    parser.add_argument("--weight_reprojection", type=float, default=0.35)
    parser.add_argument("--weight_history", type=float, default=0.10)
    main(parser.parse_args())
