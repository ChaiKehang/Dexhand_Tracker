from pathlib import Path
import argparse
import json
import os
import pickle
import sys

HAMER_ROOT = os.environ.get("HAMER_ROOT", "/root/PIteam/HaMeR")
if HAMER_ROOT not in sys.path:
    sys.path.insert(0, HAMER_ROOT)

import cv2
import numpy as np
import torch

from hamer.configs import CACHE_DIR_HAMER
from hamer.datasets.vitdet_dataset import DEFAULT_MEAN, DEFAULT_STD, ViTDetDataset
from hamer.models import DEFAULT_CHECKPOINT, download_models, load_hamer
from hamer.utils import recursive_to
from hamer.utils.renderer import Renderer, cam_crop_to_full
from vitpose_model import ViTPoseModel


LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)
DEFAULT_MESH_OVERLAY_ALPHA = 0.35

MANO_SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

FINGER_EDGE_COLORS_BGR = [
    (0, 80, 255), (0, 80, 255), (0, 80, 255), (0, 80, 255),
    (0, 220, 255), (0, 220, 255), (0, 220, 255), (0, 220, 255),
    (40, 220, 40), (40, 220, 40), (40, 220, 40), (40, 220, 40),
    (255, 120, 20), (255, 120, 20), (255, 120, 20), (255, 120, 20),
    (200, 60, 255), (200, 60, 255), (200, 60, 255), (200, 60, 255),
]


def _draw_hand_skeleton_bgr(image_bgr, keypoints_2d, conf_thr=0.3):
    keypoints_2d = np.asarray(keypoints_2d, dtype=np.float32)
    if keypoints_2d.shape[0] < 21:
        return image_bgr

    has_conf = keypoints_2d.shape[1] >= 3
    pts = keypoints_2d[:, :2]
    conf = keypoints_2d[:, 2] if has_conf else np.ones((keypoints_2d.shape[0],), dtype=np.float32)

    for edge_idx, (i, j) in enumerate(MANO_SKELETON_EDGES):
        if conf[i] < conf_thr or conf[j] < conf_thr:
            continue
        p1 = tuple(np.round(pts[i]).astype(int))
        p2 = tuple(np.round(pts[j]).astype(int))
        color = FINGER_EDGE_COLORS_BGR[edge_idx]
        cv2.line(image_bgr, p1, p2, (0, 0, 0), 5, lineType=cv2.LINE_AA)
        cv2.line(image_bgr, p1, p2, color, 3, lineType=cv2.LINE_AA)

    for idx, pt in enumerate(pts):
        if conf[idx] < conf_thr:
            continue
        center = tuple(np.round(pt).astype(int))
        cv2.circle(image_bgr, center, 5, (0, 0, 0), -1, lineType=cv2.LINE_AA)
        cv2.circle(image_bgr, center, 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    return image_bgr


def _blend_rgb(base_rgb, overlay_rgb, alpha):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return base_rgb * (1.0 - alpha) + overlay_rgb * alpha


def _project_hamer_joints_to_full_image(joints_3d, cam_t_full, focal_length, img_wh, is_right, camera_intr=None):
    joints = np.asarray(joints_3d, dtype=np.float32).copy()
    joints[:, 0] = (2 * int(is_right) - 1) * joints[:, 0]

    cam_t = np.asarray(cam_t_full, dtype=np.float32).reshape(1, 3)
    joints_cam = joints + cam_t
    z = np.clip(joints_cam[:, 2], 1e-6, None)

    img_wh = np.asarray(img_wh, dtype=np.float32).reshape(-1)
    width = float(img_wh[0])
    height = float(img_wh[1]) if img_wh.shape[0] > 1 else width
    if camera_intr is not None:
        camera_intr = np.asarray(camera_intr, dtype=np.float32)
        fx = float(camera_intr[0, 0])
        fy = float(camera_intr[1, 1])
        cx = float(camera_intr[0, 2])
        cy = float(camera_intr[1, 2])
    else:
        if torch.is_tensor(focal_length):
            focal_length = float(focal_length.detach().cpu().item())
        else:
            focal_length = float(focal_length)
        fx = focal_length
        fy = focal_length
        cx = width * 0.5
        cy = height * 0.5

    xy = np.empty((joints_cam.shape[0], 3), dtype=np.float32)
    xy[:, 0] = fx * joints_cam[:, 0] / z + cx
    xy[:, 1] = fy * joints_cam[:, 1] / z + cy
    xy[:, 2] = (joints_cam[:, 2] > 1e-6).astype(np.float32)
    return xy


def _to_numpy(x, dtype=np.float32):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _append_npz(npz_items, **kwargs):
    for key, value in kwargs.items():
        npz_items.setdefault(key, []).append(value)


def _save_npz(path, npz_items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {}
    for key, values in npz_items.items():
        if key in {"frame_name", "session_name", "camera_name"}:
            arrays[key] = np.asarray(values)
        else:
            arrays[key] = np.asarray(values)
    np.savez_compressed(path, **arrays)


def _jsonable_array(x):
    return np.asarray(x).astype(float).tolist()


def _side_name(is_right):
    return "right" if int(is_right) == 1 else "left"


def _load_camera_intrinsics(camera_calib_dir):
    if not camera_calib_dir:
        return None
    intr_path = os.path.join(camera_calib_dir, "cam_intr.pkl")
    with open(intr_path, "rb") as f:
        intr = pickle.load(f)
    intr = np.asarray(intr, dtype=np.float32)
    if intr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 camera intrinsics at {intr_path}, got {intr.shape}")
    return intr


def main():
    parser = argparse.ArgumentParser(description="HaMeR demo with structured trajectory export")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to pretrained model checkpoint")
    parser.add_argument("--img_folder", type=str, default="images", help="Folder with input images")
    parser.add_argument("--out_folder", type=str, default="out_demo", help="Output folder to save rendered results")
    parser.add_argument("--side_view", dest="side_view", action="store_true", default=False, help="Render side view")
    parser.add_argument("--full_frame", dest="full_frame", action="store_true", default=True, help="Render all hands together")
    parser.add_argument("--save_mesh", dest="save_mesh", action="store_true", default=False, help="Save meshes to disk")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for inference")
    parser.add_argument("--rescale_factor", type=float, default=2.0, help="Factor for padding the bbox")
    parser.add_argument(
        "--mesh_overlay_alpha",
        type=float,
        default=DEFAULT_MESH_OVERLAY_ALPHA,
        help="Full-frame and crop mesh overlay alpha. Lower values keep the real hand visible.",
    )
    parser.add_argument(
        "--body_detector",
        type=str,
        default="vitdet",
        choices=["vitdet", "regnety"],
        help="Using regnety improves runtime and reduces memory",
    )
    parser.add_argument("--file_type", nargs="+", default=["*.jpg", "*.png"], help="Input file globs")
    parser.add_argument("--session_name", type=str, default="", help="HO-Tracker session name")
    parser.add_argument("--camera_name", type=str, default="", help="HO-Tracker camera name")
    parser.add_argument(
        "--camera_calib_dir",
        type=str,
        default="",
        help="Optional HO-Tracker camera_calib/<camera> directory. Uses cam_intr.pkl for full-image projection.",
    )
    parser.add_argument("--traj_out", type=str, required=True, help="Directory for detections.jsonl and npz")
    parser.add_argument("--mask_out", type=str, required=True, help="Directory for projected MANO masks")

    args = parser.parse_args()

    download_models(CACHE_DIR_HAMER)
    model, model_cfg = load_hamer(args.checkpoint)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    model.eval()

    from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy

    if args.body_detector == "vitdet":
        import hamer
        from detectron2.config import LazyConfig

        cfg_path = Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
        detectron2_cfg = LazyConfig.load(str(cfg_path))
        detectron2_cfg.train.init_checkpoint = (
            "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
            "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
        )
        for i in range(3):
            detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
        detector = DefaultPredictor_Lazy(detectron2_cfg)
    else:
        from detectron2 import model_zoo

        detectron2_cfg = model_zoo.get_config(
            "new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py",
            trained=True,
        )
        detectron2_cfg.model.roi_heads.box_predictor.test_score_thresh = 0.5
        detectron2_cfg.model.roi_heads.box_predictor.test_nms_thresh = 0.4
        detector = DefaultPredictor_Lazy(detectron2_cfg)

    cpm = ViTPoseModel(device)
    renderer = Renderer(model_cfg, faces=model.mano.faces)
    camera_intr = _load_camera_intrinsics(args.camera_calib_dir)
    camera_focal_length = None
    if camera_intr is not None:
        camera_focal_length = float((camera_intr[0, 0] + camera_intr[1, 1]) * 0.5)

    os.makedirs(args.out_folder, exist_ok=True)
    os.makedirs(args.traj_out, exist_ok=True)
    os.makedirs(args.mask_out, exist_ok=True)

    detections_path = os.path.join(args.traj_out, "detections.jsonl")
    npz_path = os.path.join(args.traj_out, "hamer_raw_predictions.npz")
    npz_items = {
        "frame_name": [],
        "session_name": [],
        "camera_name": [],
        "person_id": [],
        "is_right": [],
        "bbox_xyxy": [],
        "pred_cam": [],
        "pred_cam_t": [],
        "cam_t_full": [],
        "pred_vertices": [],
        "pred_keypoints_3d": [],
        "pred_keypoints_2d": [],
        "vitpose_keypoints_2d": [],
        "hamer_keypoints_2d_proj": [],
        "mano_global_orient_rotmat": [],
        "mano_hand_pose_rotmat": [],
        "mano_betas": [],
    }

    img_paths = sorted([img for end in args.file_type for img in Path(args.img_folder).glob(end)])

    with open(detections_path, "w", encoding="utf-8") as det_f:
        for img_path in img_paths:
            img_cv2 = cv2.imread(str(img_path))
            if img_cv2 is None:
                continue

            det_out = detector(img_cv2)
            img = img_cv2.copy()[:, :, ::-1]

            det_instances = det_out["instances"]
            valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
            pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
            pred_scores = det_instances.scores[valid_idx].cpu().numpy()

            vitposes_out = cpm.predict_pose(
                img,
                [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
            )

            bboxes = []
            is_right_list = []
            hand_keypoints_2d = []

            for vitposes in vitposes_out:
                left_hand_keyp = vitposes["keypoints"][-42:-21]
                right_hand_keyp = vitposes["keypoints"][-21:]

                keyp = left_hand_keyp
                valid = keyp[:, 2] > 0.5
                if sum(valid) > 3:
                    bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(), keyp[valid, 0].max(), keyp[valid, 1].max()]
                    bboxes.append(bbox)
                    is_right_list.append(0)
                    hand_keypoints_2d.append(keyp.astype(np.float32))

                keyp = right_hand_keyp
                valid = keyp[:, 2] > 0.5
                if sum(valid) > 3:
                    bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(), keyp[valid, 0].max(), keyp[valid, 1].max()]
                    bboxes.append(bbox)
                    is_right_list.append(1)
                    hand_keypoints_2d.append(keyp.astype(np.float32))

            img_fn, _ = os.path.splitext(os.path.basename(img_path))
            if len(bboxes) == 0:
                det_f.write(
                    json.dumps(
                        {
                            "session_name": args.session_name,
                            "camera_name": args.camera_name,
                            "img_fn": img_fn,
                            "num_hands": 0,
                            "valid": False,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue

            boxes = np.stack(bboxes)
            right = np.stack(is_right_list)

            dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=args.rescale_factor)
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
            )

            all_verts = []
            all_cam_t = []
            all_right = []
            all_hamer_keypoints_2d_proj = []
            scaled_focal_length = None
            render_res = None

            for batch in dataloader:
                batch = recursive_to(batch, device)
                with torch.no_grad():
                    out = model(batch)

                multiplier = 2 * batch["right"] - 1
                pred_cam = out["pred_cam"].clone()
                pred_cam[:, 1] = multiplier * pred_cam[:, 1]
                box_center = batch["box_center"].float()
                box_size = batch["box_size"].float()
                img_size = batch["img_size"].float()
                scaled_focal_length = (
                    camera_focal_length
                    if camera_focal_length is not None
                    else model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
                )
                pred_cam_t_full = cam_crop_to_full(
                    pred_cam,
                    box_center,
                    box_size,
                    img_size,
                    scaled_focal_length,
                ).detach().cpu().numpy()

                batch_size = batch["img"].shape[0]
                for n in range(batch_size):
                    person_id = int(batch["personid"][n])
                    bbox_xyxy = boxes[person_id].astype(np.float32)
                    keypoints_2d_full = hand_keypoints_2d[person_id].astype(np.float32)
                    is_right = int(batch["right"][n].detach().cpu().numpy())
                    side = _side_name(is_right)

                    white_img = (torch.ones_like(batch["img"][n]).cpu() - DEFAULT_MEAN[:, None, None] / 255) / (
                        DEFAULT_STD[:, None, None] / 255
                    )
                    input_patch = batch["img"][n].cpu() * (DEFAULT_STD[:, None, None] / 255) + (
                        DEFAULT_MEAN[:, None, None] / 255
                    )
                    input_patch = input_patch.permute(1, 2, 0).numpy()

                    regression_img = renderer(
                        out["pred_vertices"][n].detach().cpu().numpy(),
                        out["pred_cam_t"][n].detach().cpu().numpy(),
                        batch["img"][n],
                        mesh_base_color=LIGHT_BLUE,
                        scene_bg_color=(1, 1, 1),
                    )
                    regression_img = _blend_rgb(input_patch, regression_img, args.mesh_overlay_alpha)

                    if args.side_view:
                        side_img = renderer(
                            out["pred_vertices"][n].detach().cpu().numpy(),
                            out["pred_cam_t"][n].detach().cpu().numpy(),
                            white_img,
                            mesh_base_color=LIGHT_BLUE,
                            scene_bg_color=(1, 1, 1),
                            side_view=True,
                        )
                        final_img = np.concatenate([input_patch, regression_img, side_img], axis=1)
                    else:
                        final_img = np.concatenate([input_patch, regression_img], axis=1)

                    cv2.imwrite(os.path.join(args.out_folder, f"{img_fn}_{person_id}.png"), 255 * final_img[:, :, ::-1])

                    verts = out["pred_vertices"][n].detach().cpu().numpy()
                    verts_for_full = verts.copy()
                    verts_for_full[:, 0] = (2 * is_right - 1) * verts_for_full[:, 0]
                    cam_t = pred_cam_t_full[n].astype(np.float32)
                    render_res = img_size[n]

                    all_verts.append(verts_for_full)
                    all_cam_t.append(cam_t)
                    all_right.append(is_right)
                    hamer_keypoints_2d_proj = _project_hamer_joints_to_full_image(
                        out["pred_keypoints_3d"][n].detach().cpu().numpy(),
                        cam_t,
                        scaled_focal_length,
                        img_size[n].detach().cpu().numpy(),
                        is_right,
                        camera_intr=camera_intr,
                    )
                    all_hamer_keypoints_2d_proj.append(hamer_keypoints_2d_proj)

                    misc_args = dict(
                        mesh_base_color=LIGHT_BLUE,
                        scene_bg_color=(1, 1, 1),
                        focal_length=scaled_focal_length,
                    )
                    single_view = renderer.render_rgba_multiple(
                        [verts_for_full],
                        cam_t=[cam_t],
                        render_res=render_res,
                        is_right=[is_right],
                        **misc_args,
                    )
                    mask = (single_view[:, :, 3] > 0).astype(np.uint8) * 255
                    cv2.imwrite(os.path.join(args.mask_out, f"{img_fn}_{side}_{person_id}.png"), mask)

                    if args.save_mesh:
                        camera_translation = cam_t.copy()
                        tmesh = renderer.vertices_to_trimesh(
                            verts_for_full,
                            camera_translation,
                            LIGHT_BLUE,
                            is_right=is_right,
                        )
                        tmesh.export(os.path.join(args.out_folder, f"{img_fn}_{person_id}.obj"))

                    record = {
                        "session_name": args.session_name,
                        "camera_name": args.camera_name,
                        "img_fn": img_fn,
                        "person_id": person_id,
                        "is_right": is_right,
                        "side": side,
                        "bbox_xyxy": _jsonable_array(bbox_xyxy),
                        "vitpose_keypoints_2d": _jsonable_array(keypoints_2d_full),
                        "hamer_keypoints_2d_proj": _jsonable_array(hamer_keypoints_2d_proj),
                        "pred_cam": _jsonable_array(pred_cam[n].detach().cpu().numpy()),
                        "pred_cam_t": _jsonable_array(out["pred_cam_t"][n].detach().cpu().numpy()),
                        "cam_t_full": _jsonable_array(cam_t),
                        "mask_path": os.path.join(args.mask_out, f"{img_fn}_{side}_{person_id}.png"),
                        "camera_calib_dir": args.camera_calib_dir or None,
                        "mesh_path": os.path.join(args.out_folder, f"{img_fn}_{person_id}.obj")
                        if args.save_mesh
                        else None,
                        "valid": True,
                    }
                    det_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                    _append_npz(
                        npz_items,
                        frame_name=img_fn,
                        session_name=args.session_name,
                        camera_name=args.camera_name,
                        person_id=np.int32(person_id),
                        is_right=np.int32(is_right),
                        bbox_xyxy=bbox_xyxy,
                        pred_cam=_to_numpy(pred_cam[n]),
                        pred_cam_t=_to_numpy(out["pred_cam_t"][n]),
                        cam_t_full=cam_t,
                        pred_vertices=_to_numpy(out["pred_vertices"][n]),
                        pred_keypoints_3d=_to_numpy(out["pred_keypoints_3d"][n]),
                        pred_keypoints_2d=_to_numpy(out["pred_keypoints_2d"][n]),
                        vitpose_keypoints_2d=keypoints_2d_full,
                        hamer_keypoints_2d_proj=hamer_keypoints_2d_proj,
                        mano_global_orient_rotmat=_to_numpy(out["pred_mano_params"]["global_orient"][n]),
                        mano_hand_pose_rotmat=_to_numpy(out["pred_mano_params"]["hand_pose"][n]),
                        mano_betas=_to_numpy(out["pred_mano_params"]["betas"][n]),
                    )

            if args.full_frame and len(all_verts) > 0:
                misc_args = dict(
                    mesh_base_color=LIGHT_BLUE,
                    scene_bg_color=(1, 1, 1),
                    focal_length=scaled_focal_length,
                )
                cam_view = renderer.render_rgba_multiple(
                    all_verts,
                    cam_t=all_cam_t,
                    render_res=render_res,
                    is_right=all_right,
                    **misc_args,
                )

                input_img = img_cv2.astype(np.float32)[:, :, ::-1] / 255.0
                input_img = np.concatenate([input_img, np.ones_like(input_img[:, :, :1])], axis=2)
                mesh_alpha = np.clip(cam_view[:, :, 3:] * args.mesh_overlay_alpha, 0.0, args.mesh_overlay_alpha)
                input_img_overlay = input_img[:, :, :3] * (1 - mesh_alpha) + cam_view[:, :, :3] * mesh_alpha
                overlay_bgr = (255 * input_img_overlay[:, :, ::-1]).copy()
                for keypoints_2d in all_hamer_keypoints_2d_proj:
                    overlay_bgr = _draw_hand_skeleton_bgr(overlay_bgr, keypoints_2d)

                cv2.imwrite(os.path.join(args.out_folder, f"{img_fn}_all.jpg"), overlay_bgr)

    _save_npz(npz_path, npz_items)
    print(f"Wrote detections: {detections_path}")
    print(f"Wrote predictions: {npz_path}")
    print(f"Wrote masks: {args.mask_out}")
    print(f"Wrote renders: {args.out_folder}")


if __name__ == "__main__":
    main()
