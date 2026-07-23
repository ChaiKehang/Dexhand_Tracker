#!/usr/bin/env python3
import argparse
import os
import pickle
import shutil
import sys
import subprocess
import tempfile
import traceback
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

# Add local third_part repos to Python path if available
# Note: this script lives in /root/third_part, and the local packages are
# in the sibling subfolders `sam2` and `dust3r` under the same directory.
ROOT = Path(__file__).resolve().parent
# local packages are under /root/third_part/sam2 and /root/third_part/dust3r
SAM2_PATH = ROOT / 'sam2'
DUST3R_PATH = ROOT / 'dust3r'
if SAM2_PATH.exists():
    sys.path.insert(0, str(SAM2_PATH))
if DUST3R_PATH.exists():
    sys.path.insert(0, str(DUST3R_PATH))

# Optional imports
try:
    import cv2
except ImportError:
    cv2 = None
    print('Warning: opencv-python is not installed. Background subtraction will use a pure-Python fallback.', flush=True)
try:
    import torch
except ImportError:
    torch = None
    print('Warning: torch is not installed. CUDA-based sampling and DUSt3R reconstruction are unavailable.', flush=True)
try:
    import trimesh
except ImportError:
    trimesh = None
    print('Warning: trimesh is not installed. Mesh generation will fall back to pure Python models.', flush=True)

# Local package availability flags
sam2_available = False
sam2_mask_generator = None
sam2_build_hf = None
sam2_build = None
try:
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_hf, build_sam2
    sam2_build_hf = build_sam2_hf
    sam2_build = build_sam2
    sam2_available = True
except Exception as e:
    sam2_available = False
    print(f'Warning: sam2 package is not importable: {e}', flush=True)

dust3r_available = False
dust3r_AsymmetricCroCo3DStereo = None
dust3r_load_images = None
dust3r_make_pairs = None
dust3r_inference = None
dust3r_global_aligner = None
dust3r_GlobalAlignerMode = None
try:
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import load_images
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
    dust3r_available = True
except Exception:
    dust3r_available = False


def _print(msg):
    print(msg, flush=True)


VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.mpg', '.mpeg'}
OBJECT_LABEL_ALIASES = {
    'bread': 'bread',
    'pipette': 'pipette',
    'bottle': 'bottle',
    'bottle_a': 'bottle',
    'bottle_b': 'bottle',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Build object asset from video frame folder or video file for IsaacGym.')
    parser.add_argument('--object_name', required=True,
                        help='Specify object type for asset generation (bread, bottle, pipette, etc.)')
    parser.add_argument('--frame_folder', required=True,
                        help='Input frame folder or video file path')
    parser.add_argument('--output_root', default=str(ROOT / 'tmp_out'))
    parser.add_argument('--asset_root', default=str(ROOT / 'tmp_assets'))
    parser.add_argument('--max_frames', type=int, default=50)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--sam_model', default='facebook/sam2-hiera-tiny')
    parser.add_argument('--sam_config', default=None,
                        help='Optional local SAM2 config file if build_sam2_hf is unavailable')
    parser.add_argument('--sam_checkpoint', default=None,
                        help='Optional local SAM2 checkpoint file if build_sam2_hf is unavailable')
    parser.add_argument('--dust3r_model', default='naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt')
    parser.add_argument('--video_frame_step', type=int, default=8,
                        help='Frame sampling step used when extracting frames from video')
    parser.add_argument('--camera_calib_dir', default=None,
                        help='Optional folder containing cam_intr.pkl and cam_extr.pkl')
    parser.add_argument('--pose_3d_path', default=None,
                        help='Optional HO-Tracker pose_3d.hdf5 file for object trajectory output')
    parser.add_argument('--verbose', action='store_true')
    return parser.parse_args()


def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_frames(frame_folder: Path):
    image_paths = sorted(
        [p for p in frame_folder.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']]
    )
    return image_paths


def compute_motion_mask(frame_paths):
    if len(frame_paths) < 2 or cv2 is None:
        return None
    imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in frame_paths[: min(8, len(frame_paths))]]
    imgs = [img for img in imgs if img is not None]
    if len(imgs) < 2:
        return None
    diffs = [cv2.absdiff(imgs[i], imgs[i + 1]) for i in range(len(imgs) - 1)]
    motion = np.mean(np.stack(diffs, axis=0).astype(np.float32), axis=0)
    thresh = np.percentile(motion, 80)
    motion_mask = (motion > thresh).astype(np.uint8)
    if motion_mask.sum() == 0:
        return None
    kernel = np.ones((5, 5), np.uint8)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
    return motion_mask


def write_png_mask(mask: np.ndarray, output_path: Path):
    mask_img = Image.fromarray((mask.astype(np.uint8) * 255).astype(np.uint8))
    mask_img.save(output_path)


def load_rgb_image(path: Path):
    return np.array(Image.open(path).convert('RGB'))


def is_video_file(path: Path):
    return path.is_file() and path.suffix.lower() in VIDEO_EXTS


CAMERA_NAMES = {'camera_side_1', 'camera_side_2', 'camera_top'}


def get_camera_name_from_video_path(video_path: Path):
    if video_path.stem in CAMERA_NAMES:
        return video_path.stem
    return None


def infer_camera_and_pose_paths(input_path: Path, camera_calib_dir_arg=None, pose_3d_path_arg=None):
    camera_calib_dir = Path(camera_calib_dir_arg) if camera_calib_dir_arg else None
    pose_3d_path = Path(pose_3d_path_arg) if pose_3d_path_arg else None
    session_root = None
    if input_path.is_file() and input_path.parent.name == 'video':
        session_root = input_path.parent.parent
    elif input_path.is_dir() and input_path.name == 'video':
        session_root = input_path.parent
    elif input_path.is_dir() and input_path.parent.name == 'video':
        session_root = input_path.parent.parent

    if camera_calib_dir is None and session_root is not None:
        camera_name = get_camera_name_from_video_path(input_path) if input_path.is_file() else None
        if camera_name:
            candidate = session_root / 'camera_calib' / camera_name
            if candidate.exists():
                camera_calib_dir = candidate
        else:
            for cam_name in CAMERA_NAMES:
                candidate = session_root / 'camera_calib' / cam_name
                if candidate.exists():
                    camera_calib_dir = candidate
                    break

    if pose_3d_path is None and session_root is not None:
        candidate = session_root / 'pose_3d.hdf5'
        if candidate.exists():
            pose_3d_path = candidate
    return camera_calib_dir, pose_3d_path


def load_camera_calibration(camera_calib_dir: Path):
    intr_path = camera_calib_dir / 'cam_intr.pkl'
    extr_path = camera_calib_dir / 'cam_extr.pkl'
    if not intr_path.exists() or not extr_path.exists():
        raise RuntimeError(f'Missing camera calibration files in {camera_calib_dir}')
    with open(intr_path, 'rb') as f:
        cam_intr = np.asarray(pickle.load(f), dtype=np.float32)
    with open(extr_path, 'rb') as f:
        cam_extr = np.asarray(pickle.load(f), dtype=np.float64)
    if cam_intr.shape != (3, 3):
        raise ValueError(f'Expected cam_intr.pkl shape (3,3), got {cam_intr.shape}')
    if cam_extr.shape == (3, 4):
        cam_extr = np.vstack([cam_extr, np.array([0.0, 0.0, 0.0, 1.0], dtype=cam_extr.dtype)])
    if cam_extr.shape != (4, 4):
        raise ValueError(f'Expected cam_extr.pkl shape (3,4) or (4,4), got {cam_extr.shape}')
    return cam_intr, cam_extr


def load_pose_3d_file(pose_path: Path):
    if not pose_path.exists():
        return None
    with h5py.File(pose_path, 'r') as f:
        if 'obj' not in f or 'pose' not in f['obj']:
            return None
        pose_grp = f['obj']['pose']
        if 'obj_transf' not in pose_grp:
            return None
        transforms = np.asarray(pose_grp['obj_transf'])
        timestamps = np.asarray(pose_grp['timestamp']) if 'timestamp' in pose_grp else None
        mask = np.asarray(pose_grp['mask']) if 'mask' in pose_grp else None
        valid = np.any(~np.isclose(transforms, 0.0), axis=(1, 2))
        valid_indices = np.where(valid)[0]
        return {
            'transforms': transforms.astype(np.float32),
            'timestamps': timestamps,
            'mask': mask,
            'valid_indices': valid_indices,
        }


def save_camera_calib(output_dir: Path, cam_intr: np.ndarray, cam_extr: np.ndarray):
    np.save(output_dir / 'camera_intr.npy', cam_intr)
    np.save(output_dir / 'camera_extr.npy', cam_extr)


def save_object_trajectory(output_dir: Path, transforms: np.ndarray, timestamps=None):
    np.save(output_dir / 'object_trajectory.npy', transforms.astype(np.float32))
    if timestamps is not None:
        np.save(output_dir / 'object_trajectory_timestamps.npy', np.asarray(timestamps, dtype=np.float32))


def save_object_pose(output_dir: Path, transform: np.ndarray):
    np.save(output_dir / 'object_pose.npy', transform.astype(np.float32))


def estimate_3d_trajectory_from_2d(mask_paths, cam_intr, cam_extr, depth_estimate=None):
    """Estimate 3D object trajectory by unprojecting 2D mask centroids.
    
    Uses camera calibration to back-project 2D mask centroids into 3D world
    coordinates. If depth_estimate is None, uses a default depth from DUSt3R.
    Returns (N, 4, 4) trajectory as rigid transforms (rotation=identity).
    """
    centroids_2d = compute_2d_trajectory(mask_paths)
    if centroids_2d.shape[0] == 0 or np.all(np.isnan(centroids_2d)):
        return None

    # Compute 3D rays from 2D centroids using camera intrinsics
    fx, fy = cam_intr[0, 0], cam_intr[1, 1]
    cx, cy = cam_intr[0, 2], cam_intr[1, 2]
    
    # Normalized image coordinates
    xn = (centroids_2d[:, 0] - cx) / fx
    yn = (centroids_2d[:, 1] - cy) / fy
    
    if depth_estimate is None:
        depth_estimate = 0.3  # default 30cm
    
    # 3D points in camera frame
    pts_cam = np.stack([xn * depth_estimate, yn * depth_estimate, 
                         np.full_like(xn, depth_estimate)], axis=1)
    
    # Transform to world frame using camera extrinsics (inverse)
    R = cam_extr[:3, :3].T
    t = cam_extr[:3, 3]
    pts_world = (pts_cam - t) @ R  # pts_cam = R @ (pts_world - t) => pts_world = R^T @ pts_cam + t

    # Build 4x4 rigid transforms (identity rotation, translation only)
    N = pts_world.shape[0]
    transforms = np.tile(np.eye(4, dtype=np.float32), (N, 1, 1))
    transforms[:, :3, 3] = pts_world.astype(np.float32)
    
    return transforms


def cleanup_stale_temp_frame_dirs(root: Path, prefix='build_object_asset_frames_'):
    try:
        for path in root.iterdir():
            if path.is_dir() and path.name.startswith(prefix):
                shutil.rmtree(path)
    except Exception as e:
        _print(f'Warning: failed to cleanup stale temp frame dirs: {e}')


def compute_skin_mask(image: np.ndarray):
    if cv2 is None or image is None:
        return None
    try:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lower = np.array([0, 30, 60], dtype=np.uint8)
        upper = np.array([35, 255, 255], dtype=np.uint8)
        skin = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
        return skin > 0
    except Exception:
        return None


def refine_mask_components(mask: np.ndarray, image: np.ndarray = None, motion_mask=None, object_label='unknown'):
    if mask is None or mask.sum() == 0 or cv2 is None:
        return mask

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    if cleaned.sum() < 0.8 * mask.sum():
        cleaned = mask

    skin_mask = compute_skin_mask(image)
    if skin_mask is not None:
        skin_overlap = np.logical_and(cleaned > 0, skin_mask).sum()
        total = cleaned.sum()
        # Use higher threshold for objects that may be skin-colored (bread, unknown)
        skin_threshold = 0.25 if object_label in ('bread', 'unknown') else 0.12
        if total > 0 and skin_overlap / total > skin_threshold:
            cleaned[skin_mask] = 0
            # Keep largest connected component after skin removal
            if cleaned.sum() > 0:
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                    cleaned.astype(np.uint8), connectivity=8)
                if num_labels > 1:
                    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    cleaned = (labels == largest).astype(np.uint8)
            # If skin removal destroyed too much of the mask, revert to original
            if total > 0 and cleaned.sum() < 0.15 * total:
                cleaned = mask

    return cleaned


def compute_mask_centroid(mask: np.ndarray):
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    return np.array([xs.mean(), ys.mean()], dtype=np.float32)


def compute_2d_trajectory(mask_paths):
    centroids = []
    for mask_path in mask_paths:
        mask = np.asarray(Image.open(mask_path).convert('L'))
        mask = mask > 127
        centroid = compute_mask_centroid(mask)
        if centroid is None:
            centroids.append(np.array([np.nan, np.nan], dtype=np.float32))
        else:
            centroids.append(centroid)
    return np.stack(centroids, axis=0) if len(centroids) > 0 else np.zeros((0, 2), dtype=np.float32)


def render_mesh_views(mesh, output_dir: Path, resolution=(512, 512)):
    if trimesh is None:
        raise RuntimeError('trimesh is required for rendering mesh views')
    if mesh is None:
        raise RuntimeError('No mesh provided for rendering')
    if not hasattr(mesh, 'bounds'):
        return
    scene = trimesh.Scene(mesh)
    center = scene.centroid
    radius = float(np.linalg.norm(mesh.extents)) * 1.7
    view_angles = [
        (0.0, 0.0),
        (np.pi / 2.0, 0.0),
        (np.pi, 0.0),
        (3.0 * np.pi / 2.0, 0.0),
        (np.pi / 4.0, np.pi / 6.0),
    ]
    if not hasattr(scene.camera, 'look_at'):
        _print('Warning: trimesh camera look_at not available, skipping render views')
        return
    for idx, (az, el) in enumerate(view_angles):
        try:
            scene.set_camera(angles=(az, el, 0.0), distance=radius, center=center, resolution=resolution,
                             fov=np.array([60, 45], dtype=np.int32))
            png = scene.save_image(resolution=resolution, visible=True)
            if png is not None and len(png) > 0:
                output_path = output_dir / f'render_view_{idx:02d}.png'
                with open(output_path, 'wb') as f:
                    f.write(png)
        except Exception as exc:
            _print(f'Warning: mesh render view {idx} failed: {exc}')
        except Exception as exc:
            _print(f'Warning: mesh render view {idx} failed: {exc}')
    return


def extract_frames_from_video(video_path: Path, output_dir: Path, step: int = 8, max_frames: int = 50, verbose: bool = False):
    safe_mkdir(output_dir)
    if verbose:
        _print(f'Extracting frames from video {video_path} to {output_dir} (step={step})')
    output_pattern = str(output_dir / 'frame_%04d.jpg')
    if (output_dir / 'frame_0001.jpg').exists():
        existing = sorted(output_dir.glob('frame_*.jpg'))
        if existing:
            return existing[:max_frames]
    ffmpeg_cmd = [
        'ffmpeg', '-y', '-i', str(video_path),
        '-vf', f"select=not(mod(n\\,{step}))",
        '-vsync', 'vfr', output_pattern,
    ]
    try:
        subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frames = sorted(output_dir.glob('frame_*.jpg'))
        return frames[:max_frames]
    except Exception as exc:
        if verbose:
            traceback.print_exc()
        raise RuntimeError(f'Failed to extract frames from video {video_path}: {exc}')


def choose_best_mask(mask_records, motion_mask=None, object_label='unknown'):
    best = None
    best_score = -1.0
    area_limits = {
        'bread': (0.001, 0.20),
        'bottle': (0.001, 0.18),
        'pipette': (0.0005, 0.12),
        'unknown': (0.0005, 0.30),
    }
    min_area, max_area = area_limits.get(object_label, area_limits['unknown'])
    for rec in mask_records:
        seg = rec['segmentation']
        area = rec.get('area', np.sum(seg > 0))
        if area <= 0:
            continue
        height, width = seg.shape
        rel_area = float(area) / float(height * width)
        if rel_area < min_area or rel_area > max_area:
            continue
        iou = float(rec.get('predicted_iou', 0.0))
        overlap_score = 0.0
        if motion_mask is not None:
            inter = np.logical_and(seg > 0, motion_mask > 0).sum()
            union = np.logical_or(seg > 0, motion_mask > 0).sum()
            overlap_score = float(inter) / max(union, 1)
        ys, xs = np.where(seg > 0)
        if ys.size == 0:
            continue
        cy = ys.mean() / height
        cx = xs.mean() / width
        center_bias = max(0.0, 1.0 - max(abs(cx - 0.5), abs(cy - 0.5)) * 2.0)
        bottom_bias = cy if object_label != 'pipette' else 1.0 - cy
        score = 0.35 * iou + 0.30 * overlap_score + 0.20 * center_bias + 0.15 * bottom_bias

        if cv2 is not None:
            bbox = cv2.boundingRect((seg > 0).astype(np.uint8))
            x, y, w, h = bbox
            touch_border = (x <= 2) or (y <= 2) or (x + w >= width - 2) or (y + h >= height - 2)
            if touch_border:
                score -= 0.5

        if score > best_score:
            best_score = score
            best = seg
    if best is None and mask_records:
        # fallback to highest iou if heuristic filtering removes all masks
        best = max(mask_records, key=lambda rec: float(rec.get('predicted_iou', 0.0)))['segmentation']
    if best is None:
        return None
    return (best > 0).astype(np.uint8)


def select_likely_object_component(mask: np.ndarray, motion_mask=None, object_label='unknown'):
    if mask.sum() == 0 or cv2 is None:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    height, width = mask.shape
    best_label = 0
    best_score = -1.0
    min_area = 32
    for label in range(1, num_labels):
        comp = labels == label
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        ys, xs = np.where(comp)
        if ys.size == 0:
            continue
        cy = ys.mean() / height
        y_max = ys.max() / height
        x_mean = xs.mean() / width
        bbox = cv2.boundingRect(comp.astype(np.uint8))
        aspect = float(bbox[2]) / max(1.0, bbox[3])
        overlap_score = 0.0
        if motion_mask is not None:
            inter = np.logical_and(comp, motion_mask > 0).sum()
            union = np.logical_or(comp, motion_mask > 0).sum()
            overlap_score = float(inter) / max(union, 1)
        size_bias = float(area) / float(mask.size)
        if object_label == 'pipette':
            aspect_bias = max(0.0, 1.0 - abs(aspect - 0.18) * 4.0)
            bottom_bias = 1.0 - y_max
            side_bias = 1.0 - abs(x_mean - 0.5)
            score = 0.25 * size_bias + 0.30 * overlap_score + 0.25 * aspect_bias + 0.20 * bottom_bias
        else:
            aspect_bias = max(0.0, 1.0 - abs(aspect - 1.0) * 1.5)
            bottom_bias = y_max
            score = 0.25 * size_bias + 0.35 * overlap_score + 0.25 * aspect_bias + 0.15 * bottom_bias
        if score > best_score:
            best_score = score
            best_label = label
    if best_label > 0:
        return (labels == best_label).astype(np.uint8)
    return mask


def run_sam2_mask_generation(image: np.ndarray, mask_generator, motion_mask=None, object_label='unknown'):
    if mask_generator is None:
        raise RuntimeError('SAM2 mask generator not available')
    records = mask_generator.generate(image)
    if not records:
        raise RuntimeError('SAM2 returned no masks')
    mask = choose_best_mask(records, motion_mask=motion_mask, object_label=object_label)
    if mask is None or mask.sum() == 0:
        raise RuntimeError('SAM2 best mask empty')
    refined = refine_mask_components(mask, image=image, motion_mask=motion_mask, object_label=object_label)
    if refined.sum() > 0:
        return refined
    return mask


def run_background_subtraction(frame_paths, verbose=False):
    images = []
    for path in frame_paths:
        img = Image.open(path).convert('L')
        images.append(np.asarray(img, dtype=np.float32))
    if len(images) == 0:
        raise RuntimeError('No frames to compute background subtraction')
    stack = np.stack(images, axis=0)
    background = np.median(stack, axis=0)
    masks = []
    for idx, img in enumerate(images):
        diff = np.abs(img - background)
        thresh = np.percentile(diff, 90) * 0.5
        if thresh <= 1e-3:
            thresh = 15.0
        mask = diff > thresh
        if cv2 is not None:
            kernel = np.ones((7, 7), np.uint8)
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if num_labels > 1:
                largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                mask = (labels == largest).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)
            mask = fill_binary_mask(mask)
        masks.append(mask)
    return masks


def fill_binary_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=np.uint8)
    labels = np.zeros_like(mask, dtype=np.int32)
    label = 0
    largest_label = 0
    largest_area = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                label += 1
                stack = [(y, x)]
                area = 0
                while stack:
                    yy, xx = stack.pop()
                    if yy < 0 or yy >= h or xx < 0 or xx >= w:
                        continue
                    if visited[yy, xx] or mask[yy, xx] == 0:
                        continue
                    visited[yy, xx] = 1
                    labels[yy, xx] = label
                    area += 1
                    stack.extend(
                        [(yy + 1, xx), (yy - 1, xx), (yy, xx + 1), (yy, xx - 1)]
                    )
                if area > largest_area:
                    largest_area = area
                    largest_label = label
    if largest_label == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    return (labels == largest_label).astype(np.uint8)


def build_sam2_generator(device, model_name, config_path=None, checkpoint_path=None, verbose=False):
    if config_path is None:
        config_path = str(ROOT / 'sam2' / 'configs' / 'sam2' / 'sam2_hiera_tiny.yaml')
    if checkpoint_path is None:
        checkpoint_path = str(ROOT / 'sam2' / 'checkpoints' / 'sam2_hiera_tiny.pt')
    if not sam2_available:
        return None
    try:
        _print(f'Loading SAM2 model {model_name} on {device} ...')
        # Prefer HF loader which fetches model by id (avoids hydra config path issues).
        if sam2_build_hf is not None:
            # Allow using HF mirror endpoint if provided in env
            hf_endpoint = os.environ.get('HF_ENDPOINT')
            if hf_endpoint:
                os.environ['HF_ENDPOINT'] = hf_endpoint
            model = sam2_build_hf(model_name, device=device)
        elif sam2_build is not None and config_path is not None and checkpoint_path is not None:
            model = sam2_build(config_file=config_path, ckpt_path=checkpoint_path, device=device, mode='eval', apply_postprocessing=True)
        else:
            raise RuntimeError('SAM2 model loader not available; provide --sam_config and --sam_checkpoint or install SAM2 with build_sam2_hf support')
        mask_generator = SAM2AutomaticMaskGenerator(
            model,
            points_per_side=16,
            crop_n_layers=0,
            points_per_batch=64,
            apply_postprocessing=True,
        )
        return mask_generator
    except Exception as e:
        if verbose:
            traceback.print_exc()
        _print(f'Warning: failed to load SAM2 model {model_name}: {e}')
        return None


def build_dust3r_model(device, model_name, verbose=False):
    if not dust3r_available:
        return None
    try:
        _print(f'Loading DUSt3R model {model_name} on {device} ...')
        model = AsymmetricCroCo3DStereo.from_pretrained(model_name).to(device)
        model.eval()
        return model
    except Exception as e:
        if verbose:
            traceback.print_exc()
        _print(f'Warning: failed to load DUSt3R model {model_name}: {e}')
        return None


def save_ply(points: np.ndarray, colors: np.ndarray, output_path: Path):
    # Ensure points is plain float32 numpy, handling torch tensors and odd shapes
    if hasattr(points, 'detach'):
        points = points.detach().cpu().numpy()
    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    elif points.ndim == 3 and points.shape[0] == 1:
        points = points.reshape(-1, 3)
    vertex_count = points.shape[0]
    if points.shape[1] != 3:
        _print(f'Warning: unexpected point cloud shape {points.shape}, attempting reshape to (N,3)')
        points = points.reshape(-1, 3)
        vertex_count = points.shape[0]
    has_color = colors is not None and colors.shape == points.shape
    if colors is not None and colors.shape[0] != points.shape[0]:
        _print('Warning: color count does not match point cloud count; exporting gray point cloud.')
        has_color = False
    header_lines = [
        'ply',
        'format ascii 1.0',
        f'element vertex {vertex_count}',
        'property float x',
        'property float y',
        'property float z',
    ]
    if has_color:
        header_lines += ['property uchar red', 'property uchar green', 'property uchar blue']
    header_lines.append('end_header')
    with output_path.open('w') as f:
        f.write('\n'.join(header_lines) + '\n')
        for i in range(vertex_count):
            px, py, pz = points[i, 0], points[i, 1], points[i, 2]
            line = [str(float(px.item() if hasattr(px, 'item') else px)),
                    str(float(py.item() if hasattr(py, 'item') else py)),
                    str(float(pz.item() if hasattr(pz, 'item') else pz))]
            if has_color:
                cx, cy, cz = colors[i, 0], colors[i, 1], colors[i, 2]
                line += [str(int(cx.item() if hasattr(cx, 'item') else cx)),
                         str(int(cy.item() if hasattr(cy, 'item') else cy)),
                         str(int(cz.item() if hasattr(cz, 'item') else cz))]
            f.write(' '.join(line) + '\n')


def write_obj(vertices: np.ndarray, faces: np.ndarray, path: Path):
    with path.open('w') as f:
        for v in vertices:
            f.write(f'v {float(v[0])} {float(v[1])} {float(v[2])}\n')
        for face in faces:
            f.write(f'f {face[0]+1} {face[1]+1} {face[2]+1}\n')


def create_sphere_mesh(radius=0.05, subdivisions=16):
    verts = []
    faces = []
    for i in range(subdivisions + 1):
        theta = np.pi * i / subdivisions
        for j in range(subdivisions * 2 + 1):
            phi = 2 * np.pi * j / (subdivisions * 2)
            x = radius * np.sin(theta) * np.cos(phi)
            y = radius * np.sin(theta) * np.sin(phi)
            z = radius * np.cos(theta)
            verts.append([x, y, z])
    for i in range(subdivisions):
        for j in range(subdivisions * 2):
            a = i * (subdivisions * 2 + 1) + j
            b = a + subdivisions * 2 + 1
            c = a + 1
            d = b + 1
            if i != 0:
                faces.append([a, b, c])
            if i != subdivisions - 1:
                faces.append([c, b, d])
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int64)


def mesh_from_pointcloud(points: np.ndarray, max_faces=20000, verbose=False):
    if trimesh is None:
        raise RuntimeError('trimesh not installed')
    if len(points) == 0:
        raise RuntimeError('No points for mesh generation')
    ptcloud = trimesh.PointCloud(points)
    try:
        mesh = ptcloud.convex_hull
        if not mesh.is_watertight:
            mesh = mesh.convex_hull
        if len(mesh.faces) > max_faces and hasattr(mesh, 'simplify_quadratic_decimation'):
            mesh = mesh.simplify_quadratic_decimation(max_faces)
        return mesh
    except Exception as e:
        if verbose:
            traceback.print_exc()
        raise RuntimeError(f'Failed to build mesh from point cloud: {e}')


def safe_convex_collision(mesh, max_faces=20000, verbose=False):
    if trimesh is None:
        raise RuntimeError('trimesh not installed')
    try:
        convex = mesh.convex_hull
        if len(convex.faces) > max_faces and hasattr(convex, 'simplify_quadratic_decimation'):
            convex = convex.simplify_quadratic_decimation(max_faces)
        return convex
    except Exception as e:
        if verbose:
            traceback.print_exc()
        raise RuntimeError(f'Failed to generate convex collision mesh: {e}')


PHYSICS_MAP = {
    'bread': {'mass': 0.12},
    'pipette': {'mass': 0.05},
    'bottle': {'mass': 0.35},
}


def write_urdf(name: str, visual_mesh: str, collision_mesh: str, output_path: Path, physics: dict = None):
    if physics is None:
        physics = PHYSICS_MAP.get(name, {'mass': 0.15})
    mass = float(physics.get('mass', 0.15))
    # Optionally output explicit inertia; if 'ixx' not in physics, let IsaacGym auto-compute
    if 'ixx' in physics and 'iyy' in physics and 'izz' in physics:
        ixx = float(physics['ixx'])
        iyy = float(physics['iyy'])
        izz = float(physics['izz'])
        inertial_block = f'''    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{mass}"/>
      <inertia ixx="{ixx}" ixy="0" ixz="0" iyy="{iyy}" iyz="0" izz="{izz}"/>
    </inertial>'''
    else:
        inertial_block = f'''    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{mass}"/>
      <!-- Inertia auto-computed by IsaacGym from mesh geometry + density -->
    </inertial>'''
    content = f'''<?xml version="1.0" ?>
<robot name="{name}">
  <link name="{name}_link">
{inertial_block}
    <visual>
      <geometry>
        <mesh filename="{visual_mesh}" scale="1 1 1"/>
      </geometry>
    </visual>
    <collision>
      <geometry>
        <mesh filename="{collision_mesh}" scale="1 1 1"/>
      </geometry>
    </collision>
  </link>
</robot>
'''
    output_path.write_text(content)


def build_bread_mesh():
    if trimesh is None:
        raise RuntimeError('trimesh is required to build bread geometry')
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.07)
    scale_matrix = np.eye(4)
    scale_matrix[0, 0] = 1.2
    scale_matrix[1, 1] = 0.8
    scale_matrix[2, 2] = 0.5
    sphere.apply_transform(scale_matrix)
    return sphere


def build_bottle_mesh():
    if trimesh is None:
        raise RuntimeError('trimesh is required to build bottle geometry')
    radius = 0.035
    height = 0.22
    body = trimesh.creation.cylinder(radius=radius, height=height, sections=64)
    body.apply_translation([0.0, 0.0, height / 2.0])
    cap = trimesh.creation.cone(radius=radius * 0.6, height=0.04, sections=64)
    cap.apply_translation([0.0, 0.0, height + 0.02])
    return trimesh.util.concatenate([body, cap])


def build_pipette_mesh():
    if trimesh is None:
        raise RuntimeError('trimesh is required to build pipette geometry')
    body = trimesh.creation.cylinder(radius=0.005, height=0.16, sections=64)
    body.apply_translation([0.0, 0.0, 0.08])
    tip = trimesh.creation.cone(radius=0.003, height=0.06, sections=64)
    tip.apply_translation([0.0, 0.0, 0.16])
    plunger = trimesh.creation.box(extents=[0.02, 0.02, 0.04])
    plunger.apply_translation([0.0, 0.0, 0.22])
    return trimesh.util.concatenate([body, tip, plunger])


def detect_object_type(frame_paths, sam_model=None, sample_n=5, verbose=False):
    # Simple heuristic detector: samples a few frames, generates masks and
    # measures elongation via PCA on mask pixels.
    paths = list(frame_paths)
    if len(paths) == 0:
        return 'unknown'
    step = max(1, len(paths) // sample_n)
    sample_paths = paths[::step][:sample_n]
    ratios = []
    areas = []
    for p in sample_paths:
        try:
            img = load_rgb_image(p)
            mask = None
            if sam_model is not None:
                try:
                    mask = run_sam2_mask_generation(img, sam_model)
                except Exception:
                    mask = None
            if mask is None:
                # fallback to background subtraction on this single frame
                try:
                    masks = run_background_subtraction([p], verbose=verbose)
                    mask = masks[0]
                except Exception:
                    mask = None
            if mask is None:
                continue
            ys, xs = np.where(mask > 0)
            if ys.size < 20:
                continue
            coords = np.stack([xs, ys], axis=1).astype(np.float64)
            coords -= coords.mean(axis=0, keepdims=True)
            U, S, Vt = np.linalg.svd(coords.T @ coords)
            # principal values proportional to variance along axes
            ev = S
            if ev.size >= 2 and ev[1] > 0:
                ratio = float(ev[0]) / float(ev[1])
            else:
                ratio = 1.0
            ratios.append(ratio)
            areas.append(mask.sum() / (mask.shape[0] * mask.shape[1]))
        except Exception:
            if verbose:
                traceback.print_exc()
            continue
    if len(ratios) == 0:
        return 'unknown'
    median_ratio = float(np.median(ratios))
    median_area = float(np.median(areas)) if len(areas) > 0 else 0.0
    if median_ratio > 6.0:
        return 'elongated'
    if median_area > 0.12:
        return 'blob'
    return 'unknown'


def estimate_physics_from_mesh(mesh, object_label='unknown'):
    # Return mass and anisotropic inertia estimate based on object type
    try:
        vol = abs(float(mesh.volume)) if hasattr(mesh, 'volume') and mesh.volume is not None else None
    except Exception:
        vol = None
    if vol is None:
        try:
            vol = abs(float(mesh.convex_hull.volume))
        except Exception:
            vol = None
    if vol is None or vol <= 0:
        vol = 1e-6
    densities = {
        'bread': 250.0,
        'bottle': 900.0,
        'pipette': 1000.0,
        'unknown': 1000.0,
    }
    density = densities.get(object_label, 1000.0)
    mass = max(0.001, vol * density)
    ixx = 1e-5
    iyy = 1e-5
    izz = 1e-5
    try:
        inertia = mesh.moment_inertia if hasattr(mesh, 'moment_inertia') else None
        if inertia is not None:
            ixx = float(max(inertia[0, 0], 1e-8))
            iyy = float(max(inertia[1, 1], 1e-8))
            izz = float(max(inertia[2, 2], 1e-8))
    except Exception:
        ixx = 1e-5
        iyy = 1e-5
        izz = 1e-5
    if object_label == 'pipette':
        # elongated body has much smaller axial inertia
        ixx = 1e-5
        iyy = 1e-3
        izz = 1e-3
    return {'mass': float(mass), 'ixx': ixx, 'iyy': iyy, 'izz': izz}


def parametric_fit_elon_from_points(points):
    # Fit a cylinder along the main PCA axis for elongated objects
    if points is None or len(points) < 10:
        return None
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    cov = np.cov(pts.T)
    U, S, Vt = np.linalg.svd(cov)
    axis = U[:, 0]
    # project points to axis to get length
    proj = (pts - centroid) @ axis
    length = proj.max() - proj.min()
    # radial extent
    residuals = pts - (np.outer(((pts - centroid) @ axis), axis) + centroid)
    radii = np.linalg.norm(residuals, axis=1)
    radius = float(np.percentile(radii, 90))
    if trimesh is None:
        return None
    # build cylinder centered along axis
    cyl = trimesh.creation.cylinder(radius=max(0.001, radius), height=max(0.01, length), sections=64)
    # align cylinder's z axis to 'axis'
    z = np.array([0.0, 0.0, 1.0])
    rot_axis = np.cross(z, axis)
    if np.linalg.norm(rot_axis) > 1e-6:
        rot_axis = rot_axis / np.linalg.norm(rot_axis)
        angle = float(np.arccos(np.clip(np.dot(z, axis), -1.0, 1.0)))
        cyl.apply_translation([0, 0, -length / 2.0])
        cyl.apply_rotation(trimesh.transformations.rotation_matrix(angle, rot_axis))
    cyl.apply_translation(centroid)
    return cyl


def run_pipeline(args):
    output_root = Path(args.output_root)
    asset_root = Path(args.asset_root)
    object_label = OBJECT_LABEL_ALIASES.get(args.object_name, args.object_name)
    object_name = object_label if object_label is not None else 'object'
    output_dir = safe_mkdir(output_root / object_name)
    asset_dir = safe_mkdir(asset_root / object_name)
    mask_dir = safe_mkdir(output_dir / 'masks')

    if args.device == 'auto':
        device = 'cuda' if torch is not None and torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    input_path = Path(args.frame_folder)
    temp_frames_dir = None

    camera_calib_dir, pose_3d_path = infer_camera_and_pose_paths(input_path, args.camera_calib_dir, args.pose_3d_path)
    if args.verbose:
        _print(f'Inferred camera calib dir: {camera_calib_dir}')
        _print(f'Inferred pose_3d path: {pose_3d_path}')

    cleanup_stale_temp_frame_dirs(ROOT)
    try:
        if is_video_file(input_path):
            temp_frames_dir = Path(tempfile.mkdtemp(prefix='build_object_asset_frames_', dir=ROOT))
            frame_paths = extract_frames_from_video(input_path, temp_frames_dir, step=args.video_frame_step, max_frames=args.max_frames, verbose=args.verbose)
        elif input_path.is_dir():
            frame_paths = find_frames(input_path)
        else:
            raise RuntimeError(f'Input path is neither a folder nor supported video: {input_path}')

        if len(frame_paths) == 0:
            raise RuntimeError(f'No image frames found in {input_path}')

        selected_frames = frame_paths[: args.max_frames]
        if len(selected_frames) == 0:
            selected_frames = frame_paths[:1]

        use_sam = True
        use_dust3r = True

        cam_intr, cam_extr = None, None
        if camera_calib_dir is not None:
            try:
                cam_intr, cam_extr = load_camera_calibration(camera_calib_dir)
                save_camera_calib(output_dir, cam_intr, cam_extr)
                _print(f'Saved camera calibration to {output_dir}')
            except Exception as e:
                _print(f'Warning: failed to load camera calibration from {camera_calib_dir}: {e}')
                if args.verbose:
                    traceback.print_exc()
                cam_intr, cam_extr = None, None

        pose_info = None
        has_valid_gt_pose = False
        if pose_3d_path is not None:
            try:
                pose_info = load_pose_3d_file(pose_3d_path)
                if pose_info is not None and pose_info['valid_indices'].size > 0:
                    has_valid_gt_pose = True
                    save_object_trajectory(output_dir, pose_info['transforms'], pose_info['timestamps'])
                    _print(f'Saved object trajectory to {output_dir} ({pose_info["valid_indices"].size} valid frames)')
                elif pose_info is not None:
                    _print(f'Warning: pose_3d.hdf5 contains no nonzero object transforms; will estimate from video')
                    # Still save timestamps for reference
                    save_object_trajectory(output_dir, pose_info['transforms'], pose_info['timestamps'])
                else:
                    _print(f'Warning: no valid pose data loaded from {pose_3d_path}')
            except Exception as e:
                _print(f'Warning: failed to load pose_3d from {pose_3d_path}: {e}')
                if args.verbose:
                    traceback.print_exc()
                pose_info = None

        mask_paths = []
        motion_mask = compute_motion_mask(selected_frames) if cv2 is not None else None
        if use_sam:
            sam_model = build_sam2_generator(device, args.sam_model, verbose=args.verbose)
            success_sam = False
            if sam_model is not None:
                _print('Running SAM2 mask generation...')
                try:
                    for frame_path in selected_frames:
                        img = load_rgb_image(frame_path)
                        mask = run_sam2_mask_generation(img, sam_model, motion_mask=motion_mask, object_label=object_label)
                        mask = refine_mask_components(mask, image=img, motion_mask=motion_mask, object_label=object_label)
                        mask_path = mask_dir / f'{frame_path.stem}_mask.png'
                        write_png_mask(mask, mask_path)
                        mask_paths.append(mask_path)
                    success_sam = True
                except Exception as e:
                    _print(f'Warning: SAM2 mask generation failed: {e}')
                    if args.verbose:
                        traceback.print_exc()
                    mask_paths = []
            if not success_sam:
                _print('Falling back to background subtraction for mask generation...')
                try:
                    fallback_masks = run_background_subtraction(selected_frames, verbose=args.verbose)
                    for frame_path, mask in zip(selected_frames, fallback_masks):
                        img = load_rgb_image(frame_path)
                        mask = refine_mask_components(mask, image=img, motion_mask=motion_mask, object_label=object_label)
                        mask_path = mask_dir / f'{frame_path.stem}_mask.png'
                        write_png_mask(mask, mask_path)
                        mask_paths.append(mask_path)
                except Exception as e:
                    _print(f'Warning: background subtraction failed: {e}')
                    if args.verbose:
                        traceback.print_exc()
                    raise RuntimeError('Mask generation failed in both SAM2 and fallback steps')

        ply_path = output_dir / f'{object_name}.ply'
        mesh_visual_path = asset_dir / 'visual.obj'
        mesh_collision_path = asset_dir / 'collision.obj'
        urdf_path = asset_dir / f'{object_name}.urdf'
        pose_path = output_dir / 'object_pose.npy'

        pointcloud_success = False
        if dust3r_available and use_dust3r and len(mask_paths) > 0:
            try:
                model = build_dust3r_model(device, args.dust3r_model, verbose=args.verbose)
                if model is not None:
                    _print('Running DUSt3R reconstruction...')
                    images = load_images([str(p) for p in selected_frames], size=512)
                    mask_arrays = []
                    h, w = tuple(images[0]['true_shape'][0])
                    for mask_path in mask_paths:
                        mask_img = Image.open(mask_path).convert('L')
                        mask_arrays.append(np.asarray(mask_img.resize((w, h), Image.NEAREST), dtype=bool))
                    bg_value = (128.0 / 255.0 - 0.5) / 0.5
                    for idx, img in enumerate(images):
                        mask_arr = mask_arrays[min(idx, len(mask_arrays) - 1)]
                        bg_mask = np.broadcast_to(mask_arr[np.newaxis, :, :], img['img'].shape)
                        img['img'][~bg_mask] = bg_value
                    pairs = make_pairs(images, scene_graph='oneref', prefilter=None, symmetrize=True)
                    output = inference(pairs, model, device=device, batch_size=1)
                    mode = GlobalAlignerMode.PointCloudOptimizer if len(images) > 2 else GlobalAlignerMode.PairViewer
                    scene = global_aligner(output, device=device, mode=mode)
                    if mode == GlobalAlignerMode.PointCloudOptimizer:
                        scene.compute_global_alignment(init='mst', niter=300, schedule='cosine', lr=0.02)
                    pts3d = np.concatenate([p.reshape(-1, 3).detach().cpu().numpy() for p in scene.get_pts3d()])
                    _print(f'DUSt3R point cloud: {pts3d.shape} (dtype={pts3d.dtype})')

                    # Scale to real-world dimensions (anisotropic per-axis)
                    target_extents = {
                        'bread': np.array([0.084, 0.056, 0.035]),
                        'bottle': np.array([0.07, 0.07, 0.24]),
                        'pipette': np.array([0.02, 0.02, 0.28]),
                    }
                    if object_label in target_extents:
                        pmin = pts3d.min(axis=0)
                        pmax = pts3d.max(axis=0)
                        du_extents = pmax - pmin
                        target = target_extents[object_label]
                        scale = target / (du_extents + 1e-8)
                        pts3d = (pts3d - pmin) * scale
                        pts3d -= pts3d.mean(axis=0)
                        _print(f'  Scaled from {du_extents} → {target} (scale={scale})')

                    if pts3d.shape[0] < 500:
                        _print(f'Warning: DUSt3R produced only {pts3d.shape[0]} points (< 500). Falling back to primitive.')
                        raise RuntimeError('Insufficient points from DUSt3R')

                    colors = None
                    try:
                        raw_colors = []
                        for img, mask_arr in zip(images, mask_arrays):
                            rgb = img['img']
                            if 'torch' in sys.modules and isinstance(rgb, sys.modules['torch'].Tensor):
                                arr = rgb[0].detach().cpu().numpy()
                            else:
                                arr = np.asarray(rgb)
                                if arr.ndim == 4 and arr.shape[0] == 1:
                                    arr = arr[0]
                            flat_rgb = arr.reshape(3, -1)
                            flat_mask = mask_arr.reshape(-1)
                            extracted = flat_rgb[:, flat_mask].T
                            raw_colors.append(extracted)
                        raw_colors = np.concatenate(raw_colors, axis=0)
                        if raw_colors.shape[0] == pts3d.shape[0]:
                            colors = raw_colors
                        else:
                            _print('Warning: DUSt3R point color count does not match points. Using gray colors.')
                            colors = None
                    except Exception as e:
                        _print(f'Warning: failed to align DUSt3R colors: {e}')
                        colors = None
                    save_ply(pts3d, colors, ply_path)
                    pointcloud_success = True
            except Exception as e:
                _print(f'Warning: DUSt3R reconstruction failed: {e}')
                if args.verbose:
                    traceback.print_exc()
                pointcloud_success = False

        if not pointcloud_success:
            _print('Using object primitive fallback mesh instead of sphere.')
            if trimesh is None:
                _print('Warning: trimesh missing; cannot build object fallback mesh. Using sphere fallback.')
                pts = np.random.normal(scale=0.01, size=(1024, 3)).astype(np.float32)
                colors = np.full((pts.shape[0], 3), 128, dtype=np.uint8)
                save_ply(pts, colors, ply_path)
                verts, faces = create_sphere_mesh(radius=0.05, subdivisions=16)
                write_obj(verts, faces, mesh_visual_path)
                write_obj(verts, faces, mesh_collision_path)
                mesh = None
            else:
                if object_label == 'bread':
                    mesh = build_bread_mesh()
                elif object_label == 'bottle':
                    mesh = build_bottle_mesh()
                elif object_label == 'pipette':
                    mesh = build_pipette_mesh()
                else:
                    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
                if len(mesh.faces) > 20000 and hasattr(mesh, 'simplify_quadratic_decimation'):
                    mesh = mesh.simplify_quadratic_decimation(20000)
                mesh.export(mesh_visual_path)
                collision_mesh = mesh.convex_hull
                if len(collision_mesh.faces) > 20000 and hasattr(collision_mesh, 'simplify_quadratic_decimation'):
                    collision_mesh = collision_mesh.simplify_quadratic_decimation(20000)
                collision_mesh.export(mesh_collision_path)
                save_ply(mesh.vertices.astype(np.float32), None, ply_path)
        else:
            if trimesh is None:
                _print('Warning: trimesh missing; using fallback sphere mesh instead of PLY to OBJ conversion.')
                verts, faces = create_sphere_mesh(radius=0.05, subdivisions=16)
                write_obj(verts, faces, mesh_visual_path)
                write_obj(verts, faces, mesh_collision_path)
                mesh = None
            else:
                try:
                    ply_mesh = trimesh.load(ply_path)
                    if isinstance(ply_mesh, trimesh.PointCloud):
                        pts = np.asarray(ply_mesh.vertices)
                        if len(pts) > 20000:
                            _print(f'Downsampling point cloud from {len(pts)} to 20000 for convex hull')
                            idx = np.random.choice(len(pts), 20000, replace=False)
                            pts = pts[idx]
                        mesh = trimesh.PointCloud(pts).convex_hull
                    else:
                        mesh = ply_mesh
                    if not mesh.is_watertight:
                        mesh = mesh.convex_hull
                    if len(mesh.faces) > 20000 and hasattr(mesh, 'simplify_quadratic_decimation'):
                        mesh = mesh.simplify_quadratic_decimation(20000)
                    mesh.export(mesh_visual_path)
                    collision_mesh = mesh.convex_hull
                    if len(collision_mesh.faces) > 20000 and hasattr(collision_mesh, 'simplify_quadratic_decimation'):
                        collision_mesh = collision_mesh.simplify_quadratic_decimation(20000)
                    collision_mesh.export(mesh_collision_path)
                except Exception as e:
                    _print(f'Warning: mesh generation from PLY failed: {e}')
                    if args.verbose:
                        traceback.print_exc()
                    # Use object-specific fallback mesh instead of generic sphere
                    if object_label == 'bread':
                        mesh = build_bread_mesh()
                    elif object_label == 'bottle':
                        mesh = build_bottle_mesh()
                    elif object_label == 'pipette':
                        mesh = build_pipette_mesh()
                    else:
                        verts, faces = create_sphere_mesh(radius=0.05, subdivisions=16)
                        write_obj(verts, faces, mesh_visual_path)
                        write_obj(verts, faces, mesh_collision_path)
                        mesh = None
                    if mesh is not None:
                        mesh.export(mesh_visual_path)
                        collision_mesh = mesh.convex_hull
                        if len(collision_mesh.faces) > 20000 and hasattr(collision_mesh, 'simplify_quadratic_decimation'):
                            collision_mesh = collision_mesh.simplify_quadratic_decimation(20000)
                        collision_mesh.export(mesh_collision_path)
                        mesh = None

        physics = None
        try:
            if 'mesh' in locals() and mesh is not None and trimesh is not None:
                if pointcloud_success:
                    # DUSt3R mesh: use pre-defined mass, let IsaacGym auto-compute inertia
                    physics = PHYSICS_MAP.get(object_label, {'mass': 0.15})
                else:
                    # Parametric fallback mesh: use mesh-derived physics
                    physics = estimate_physics_from_mesh(mesh, object_label)
        except Exception:
            physics = None

        urdf_name = object_name
        write_urdf(urdf_name, 'visual.obj', 'collision.obj', urdf_path, physics=physics)

        # Estimate 3D trajectory if no valid GT poses from pose_3d.hdf5
        if not has_valid_gt_pose and len(mask_paths) > 0 and cam_intr is not None and cam_extr is not None:
            _print('Estimating 3D trajectory from 2D masks + camera calibration...')
            est_traj = estimate_3d_trajectory_from_2d(mask_paths, cam_intr, cam_extr)
            if est_traj is not None:
                save_object_trajectory(output_dir, est_traj)
                save_object_pose(output_dir, est_traj[0])
                _print(f'  Saved estimated 3D trajectory ({est_traj.shape[0]} frames)')
            else:
                save_object_pose(output_dir, np.eye(4, dtype=np.float32))
        elif pose_info is not None and pose_info['valid_indices'].size > 0:
            save_object_pose(output_dir, pose_info['transforms'][pose_info['valid_indices'][0]])
        else:
            save_object_pose(output_dir, np.eye(4, dtype=np.float32))

        if len(mask_paths) > 0:
            traj2d = compute_2d_trajectory(mask_paths)
            np.save(output_dir / 'object_trajectory_2d.npy', traj2d)
            _print(f'Saved 2D mask trajectory to {output_dir / "object_trajectory_2d.npy"}')

        try:
            if 'mesh' in locals() and mesh is not None and trimesh is not None:
                render_mesh_views(mesh, asset_dir)
                _print(f'Saved mesh render views to {asset_dir}')
        except Exception as e:
            _print(f'Warning: failed to render mesh views: {e}')
            if args.verbose:
                traceback.print_exc()

        _print('Done.')
        _print(f'Outputs saved to {output_dir} and {asset_dir}')
    finally:
        if temp_frames_dir is not None and temp_frames_dir.exists():
            try:
                shutil.rmtree(temp_frames_dir)
            except Exception as e:
                _print(f'Warning: failed to delete temp frame dir {temp_frames_dir}: {e}')


def main():
    args = parse_args()
    try:
        run_pipeline(args)
    except Exception as e:
        _print('ERROR: ' + str(e))
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
