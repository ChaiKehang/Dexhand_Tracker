#!/usr/bin/env python3
import argparse
import subprocess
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

EDGE_COLORS_BGR = [
    (255, 80, 30), (255, 80, 30), (255, 80, 30), (255, 80, 30),
    (255, 180, 40), (255, 180, 40), (255, 180, 40), (255, 180, 40),
    (40, 220, 80), (40, 220, 80), (40, 220, 80), (40, 220, 80),
    (50, 180, 255), (50, 180, 255), (50, 180, 255), (50, 180, 255),
    (220, 80, 255), (220, 80, 255), (220, 80, 255), (220, 80, 255),
]


def _draw_skeleton(image, points, valid=True):
    if points is None or points.shape[0] < 21 or not np.isfinite(points).any():
        return image
    points = np.asarray(points, dtype=np.float32)
    line_thickness = 3 if valid else 2
    joint_radius = 4 if valid else 3
    for edge_idx, (i, j) in enumerate(MANO_SKELETON_EDGES):
        if not (np.isfinite(points[i]).all() and np.isfinite(points[j]).all()):
            continue
        p1 = tuple(np.round(points[i]).astype(int))
        p2 = tuple(np.round(points[j]).astype(int))
        color = EDGE_COLORS_BGR[edge_idx] if valid else (80, 80, 255)
        cv2.line(image, p1, p2, color, line_thickness, lineType=cv2.LINE_AA)
    for point in points:
        if not np.isfinite(point).all():
            continue
        center = tuple(np.round(point).astype(int))
        cv2.circle(image, center, joint_radius, (0, 255, 0) if valid else (0, 0, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(image, center, joint_radius + 1, (0, 0, 0), 1, lineType=cv2.LINE_AA)
    return image


def _draw_bbox(image, bbox, valid=True):
    if bbox is None or not np.isfinite(bbox).all():
        return image
    x1, y1, x2, y2 = np.round(bbox).astype(int)
    color = (0, 0, 255) if valid else (80, 80, 255)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
    return image


def _overlay_mask(image, mask_path, alpha=0.28):
    if not mask_path or not Path(mask_path).exists():
        return image
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return image
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = image.copy()
    overlay[mask > 0] = (255, 255, 255)
    return cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)


def _put_status(image, lines):
    x, y = 14, 28
    for line in lines:
        cv2.putText(image, line, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    return image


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


def _infer_mask_dir(frames_dir, traj_npz):
    # frames/<session>/<camera> -> masks/<session>/<camera>
    parts = Path(frames_dir).parts
    if "frames" in parts:
        idx = parts.index("frames")
        root = Path(*parts[:idx]) if parts[0] != "/" else Path("/") / Path(*parts[1:idx])
        tail = Path(*parts[idx + 1:])
        candidate = root / "masks" / tail
        if candidate.exists():
            return candidate
    data = np.load(traj_npz, allow_pickle=True)
    if "session_name" in data and "camera_name" in data and len(data["session_name"]):
        root = Path.cwd() / "outputs/hand_hamer/masks" / str(data["session_name"][0]) / str(data["camera_name"][0])
        if root.exists():
            return root
    return None


def _mask_candidates(mask_dir, frame_name, side):
    if mask_dir is None:
        return []
    side = str(side) if side is not None else ""
    return [
        Path(mask_dir) / f"{frame_name}_{side}.png",
        Path(mask_dir) / f"{frame_name}_right.png",
        Path(mask_dir) / f"{frame_name}_left.png",
        Path(mask_dir) / f"{frame_name}.png",
    ]


def main(args):
    frames_dir = Path(args.frames_dir)
    traj = np.load(args.traj_npz, allow_pickle=True)
    out_video = Path(args.out_video)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = out_video.with_name(f"{out_video.stem}__tmp_mpeg4.mp4")

    frame_names = traj["frame_name"].astype(str) if "frame_name" in traj else None
    frame_id = traj["frame_id"] if "frame_id" in traj else np.arange(len(traj["valid_mask"]))
    valid = traj["valid_mask"].astype(bool) if "valid_mask" in traj else np.ones((len(frame_id),), dtype=bool)
    jump = traj["jump_mask"].astype(bool) if "jump_mask" in traj else np.zeros_like(valid)
    side = traj["side"].astype(str) if "side" in traj else np.asarray(["unknown"] * len(frame_id))
    flags = traj["quality_flags"].astype(str) if "quality_flags" in traj else np.asarray(["ok"] * len(frame_id))
    if "joints_2d_proj" in traj:
        joints = traj["joints_2d_proj"]
    elif "joints_2d_proj_raw" in traj:
        joints = traj["joints_2d_proj_raw"]
    else:
        raise KeyError("traj_npz must contain joints_2d_proj or joints_2d_proj_raw")
    bbox = traj["bbox_xyxy"] if "bbox_xyxy" in traj else None

    if frame_names is None:
        images = sorted(frames_dir.glob("frame_*.jpg"))
        frame_names = np.asarray([p.stem for p in images])
    else:
        images = []
        for name in frame_names:
            path = frames_dir / f"{name}.jpg"
            if not path.exists():
                path = frames_dir / f"{name}.png"
            images.append(path)

    first_image = None
    for path in images:
        first_image = cv2.imread(str(path))
        if first_image is not None:
            break
    if first_image is None:
        raise FileNotFoundError(f"No readable frames found in {frames_dir}")

    height, width = first_image.shape[:2]
    writer = cv2.VideoWriter(
        str(tmp_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {out_video}")

    keyframe_dir = Path(args.keyframe_dir) if args.keyframe_dir else out_video.parent / "reprojection_keyframes"
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    mask_dir = Path(args.mask_dir) if args.mask_dir else _infer_mask_dir(frames_dir, args.traj_npz)
    written = 0
    keyframes = 0
    for t, path in enumerate(images):
        if t >= len(valid):
            break
        image = cv2.imread(str(path))
        if image is None:
            image = np.zeros((height, width, 3), dtype=np.uint8)

        mask_path = None
        for candidate in _mask_candidates(mask_dir, frame_names[t], side[t] if t < len(side) else None):
            if candidate.exists():
                mask_path = candidate
                break
        image = _overlay_mask(image, mask_path, alpha=args.mask_alpha)
        image = _draw_skeleton(image, joints[t], valid=bool(valid[t] and not jump[t]))
        image = _draw_bbox(image, bbox[t] if bbox is not None else None, valid=bool(valid[t]))

        status = [
            f"frame={int(frame_id[t])} valid={int(valid[t])} side={side[t]}",
            f"jump={int(jump[t])} flags={flags[t]}",
        ]
        image = _put_status(image, status)
        writer.write(image)
        written += 1

        should_save = (t % args.keyframe_stride == 0) or jump[t] or not valid[t]
        if should_save:
            out_frame = keyframe_dir / f"{frame_names[t]}_overlay.jpg"
            cv2.imwrite(str(out_frame), image)
            keyframes += 1

    writer.release()
    _transcode_h264(tmp_video, out_video)
    print(f"Wrote video: {out_video}")
    print(f"Wrote frames: {written}")
    print(f"Wrote keyframes: {keyframes} to {keyframe_dir}")
    if mask_dir:
        print(f"Mask dir: {mask_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render HaMeR trajectory reprojection overlay video.")
    parser.add_argument("--frames_dir", required=True)
    parser.add_argument("--traj_npz", required=True)
    parser.add_argument("--cam_intr", default="", help="Kept for command compatibility; projection is read from traj_npz.")
    parser.add_argument("--out_video", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--mask_dir", default="")
    parser.add_argument("--mask_alpha", type=float, default=0.28)
    parser.add_argument("--keyframe_dir", default="")
    parser.add_argument("--keyframe_stride", type=int, default=60)
    args = parser.parse_args()
    main(args)
