# 3.3 Object Shape Reconstruction And IsaacGym Asset

本文档对应 3.3 物体形状重建与 IsaacGym Asset 模块，用于说明当前 `/root/third_part` 中的代码、运行方式、输出文件、几何质量检查、IsaacGym 加载验证和提交前需要补充的证据。

## 1. 模块目标

本模块目标是从人类操作演示视频中获得被操作物体的 2D mask、3D 模型和运动轨迹，并将模型处理成可被 IsaacGym 加载的物体 asset。

评分要求对应关系：

| 子项 | 分值 | 当前说明 |
|---|---:|---|
| 物体 2D mask | 2 | 使用 SAM2 自动分割，保存可检查的二值 mask |
| 物体 3D 模型与可视化 | 6 | 输出 `.ply`、`.obj`、渲染图或仿真视频 |
| 几何质量 | 2 | 检查 watertight、manifold/winding、面数和尺寸 |
| 几何一致性 | 4 | 通过尺度、比例、主要几何结构和可视化结果说明一致性 |
| IsaacGym asset 化 | 6 | 输出 URDF、visual mesh、collision mesh、质量/惯量设置，并验证可加载 |
| 物体 pose 追踪 | 5 | 输出物体轨迹文件；有 HO-Tracker pose 时读取真实 4x4 pose，否则用 mask 质心估计轨迹 |

## 2. 代码位置

主要代码位于：

```text
/root/third_part/
├── build_object_asset.py      # 生成 mask、点云/mesh、URDF、pose 轨迹
├── run_smoke.sh               # 一键运行重建流程
├── test_urdf.py               # IsaacGym URDF 加载与 drop-test 验证
├── ASSET_README.md            # 原始说明
├── sam2/                      # SAM2 本地代码与 checkpoint
├── dust3r/                    # DUSt3R 本地代码
├── tmp_out/                   # mask、点云、轨迹等中间结果
└── tmp_assets/                # IsaacGym asset 结果
```

使用的方法：

- SAM2：生成物体 2D mask。
- DUSt3R：从多帧图像估计 3D 点云。
- trimesh：点云转 mesh、凸包/简化、几何质量检查和渲染。
- IsaacGym：加载 URDF asset，进行仿真 drop-test。

## 3. 物体 2D Mask

`build_object_asset.py` 的主路径使用 SAM2 自动分割：

```text
SAM2AutomaticMaskGenerator
points_per_side = 16
points_per_batch = 64
```

脚本还包含 fallback 逻辑，用于 SAM2 mask 不稳定时提高可用性：

- 背景差分。
- 运动区域 mask。
- skin mask 过滤。
- 连通区域筛选。

mask 定义：

```text
255 = foreground / object
0   = background
```

当前已检查到的 mask 输出位于：

```text
/root/third_part/tmp_out/*/masks/
```

## 4. 3D 模型与可视化

重建中间结果输出到：

```text
/root/third_part/tmp_out/{object_name}/
```

IsaacGym asset 输出到：

```text
/root/third_part/tmp_assets/{object_name}/
```

关键产物包括：

```text
{object_name}.ply          # 重建点云/表面模型
visual.obj                 # 可视化 mesh
collision.obj              # 碰撞 mesh
{object_name}.urdf         # IsaacGym 加载入口
render_view_*.png          # 多视角渲染图，如已生成
*_drop_*cycles.mp4         # IsaacGym drop-test 视频，如已生成
```

当前目录中已发现的可视化证据：

```text
/root/third_part/tmp_assets/pipette/render_view_00.png
/root/third_part/tmp_assets/pipette/render_view_01.png
/root/third_part/tmp_assets/pipette/render_view_02.png
/root/third_part/tmp_assets/pipette/render_view_03.png
/root/third_part/tmp_assets/pipette/render_view_04.png
/root/third_part/pipette_drop_2cycles.mp4
```

如果需要补充其他对象的可视化证据，可重新运行渲染或 IsaacGym drop-test。

## 5. 几何质量检查

使用 `trimesh` 检查当前 asset 的顶点数、面数、watertight、winding consistency 和尺寸。

当前已检查结果：

| Asset Dir | Mesh | Vertices | Faces | Watertight | Winding consistent | Extents m |
|---|---|---:|---:|---|---|---|
| bread | visual.obj | 642 | 1280 | True | True | 0.168 x 0.112 x 0.070 |
| bread | collision.obj | 642 | 1280 | True | True | 0.168 x 0.112 x 0.070 |
| pipette | visual.obj | 48 | 92 | True | True | 0.019178 x 0.019666 x 0.262585 |
| pipette | collision.obj | 48 | 92 | True | True | 0.019178 x 0.019666 x 0.262585 |

当前面数均低于 20000 面，适合作为轻量 IsaacGym asset。若后续生成更高精度模型，应优先提交简化后的 collision mesh，避免 IsaacGym 加载或仿真不稳定。

几何检查命令：

```bash
python3 - <<'PY'
from pathlib import Path
import trimesh

root = Path('/root/third_part/tmp_assets')
for asset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    for name in ['visual.obj', 'collision.obj']:
        path = asset_dir / name
        if not path.exists():
            continue
        mesh = trimesh.load_mesh(path, force='mesh')
        print(
            asset_dir.name,
            name,
            'verts=', len(mesh.vertices),
            'faces=', len(mesh.faces),
            'watertight=', bool(mesh.is_watertight),
            'winding=', bool(mesh.is_winding_consistent),
            'extents=', [round(float(x), 6) for x in mesh.extents],
        )
PY
```

## 6. 几何一致性说明

几何一致性主要从以下方面检查：

- 模型整体尺度由 OBJ 顶点坐标和 `trimesh.extents` 验证。
- visual mesh 与 collision mesh 尺寸一致，避免仿真中视觉模型和碰撞模型严重错位。
- 多视角渲染图用于观察主要几何结构是否与被操作物体类别一致。
- IsaacGym drop-test 用于确认模型尺度、碰撞体和质量设置不会导致明显加载失败或仿真异常。

当前目录中没有看到逐帧人工标注或真实 CAD 尺寸对齐文件，因此报告中不应声称已经完成严格 CAD 级尺寸对齐；更准确的表述是：当前模型满足可加载、面数可控、watertight、尺寸可测量，并通过可视化/仿真进行一致性验证。

## 7. IsaacGym Asset 化

每个 asset 目录包含：

```text
visual.obj
collision.obj
{object_name}.urdf
```

URDF 中包含：

- visual mesh。
- collision mesh。
- mass。
- inertial block。

`build_object_asset.py` 中有默认质量配置：

```text
bread   mass = 0.12 kg
pipette mass = 0.05 kg
bottle  mass = 0.35 kg
```

说明：

- URDF 中没有写死摩擦系数。
- `test_urdf.py` 中通过 `asset_options.density` 配置加载密度。
- collision mesh 当前采用可加载的简化/凸包 mesh，优先保证 IsaacGym 中可稳定加载和仿真。

## 8. IsaacGym 加载验证

验证脚本：

```text
/root/third_part/test_urdf.py
```

脚本流程：

1. 创建 IsaacGym PhysX simulation。
2. 加载 `/root/third_part/tmp_assets/{object_name}/{object_name}.urdf`。
3. 将物体从指定高度 drop 到地面。
4. 使用 IsaacGym camera sensor 保存仿真帧。
5. 调用 ffmpeg 编码为 mp4 视频。

运行命令：

```bash
cd /root/third_part

python3 test_urdf.py bread
python3 test_urdf.py pipette
```

指定密度和循环次数：

```bash
python3 test_urdf.py pipette 1000 2
```

当前已发现的 drop-test 视频：

```text
/root/third_part/pipette_drop_2cycles.mp4
```

如需补齐所有对象的仿真加载证据，应对每个提交 asset 都运行一次 `test_urdf.py` 并保存 mp4。

## 9. 物体 Pose 追踪

`build_object_asset.py` 会输出物体轨迹相关文件：

```text
object_trajectory.npy
object_trajectory_2d.npy
object_trajectory_timestamps.npy
object_pose.npy
camera_intr.npy
camera_extr.npy
```

pose 来源有两种：

1. 如果提供 HO-Tracker `pose_3d.hdf5`，脚本读取其中的 `obj/pose/obj_transf` 作为物体 4x4 pose。
2. 如果没有 `pose_3d.hdf5`，脚本使用 2D mask 质心、相机内参和外参估计 3D 平移轨迹；旋转部分使用 identity。

因此报告中需要区分：有 `pose_3d.hdf5` 的结果可称为读取 HO-Tracker 物体轨迹；没有 `pose_3d.hdf5` 的结果只能称为基于 mask 质心和相机参数的估计轨迹。

## 10. 复现命令

一键入口：

```bash
cd /root/third_part

bash run_smoke.sh <object_name> <frame_folder> [device] [camera_calib_dir] [pose_3d_path]
```

示例：

```bash
bash run_smoke.sh bread /path/to/frame_folder cuda
```

带相机标定和 HO-Tracker pose：

```bash
bash run_smoke.sh bread \
  /path/to/session/video/camera_side_1.mp4 \
  cuda \
  /path/to/session/camera_calib/camera_side_1 \
  /path/to/session/pose_3d.hdf5
```

直接运行主脚本：

```bash
python3 /root/third_part/build_object_asset.py \
  --object_name bread \
  --frame_folder /path/to/frame_folder_or_video \
  --output_root /root/third_part/tmp_out \
  --asset_root /root/third_part/tmp_assets \
  --device cuda \
  --verbose
```

IsaacGym 加载验证：

```bash
cd /root/third_part

python3 test_urdf.py bread
python3 test_urdf.py pipette
```

## 11. 当前已检查产物

当前 `/root/third_part` 下已检查到以下类型的产物：

| Asset Dir | Mask | PLY | OBJ/URDF | Render PNG | Drop-test MP4 | Pose Files |
|---|---:|---|---|---|---|---|
| bread | 20 frames | yes | yes | not found | not found | yes |
| pipette | 33 frames | yes | yes | yes | yes | yes |

当前命令输出中没有看到完整 bottle `tmp_out` / `tmp_assets` 产物，因此本文档不把 bottle 写成已完成结果。若后续补齐，只需按同一流程生成 mask、PLY、OBJ/URDF、render/drop-test 和 pose 文件。

## 12. 已知限制与补充建议

- 当前已有 asset 可以检查 mesh、URDF 和部分可视化证据，但并非所有 asset 都已有 render png 和 drop-test mp4。
- 若没有 HO-Tracker `pose_3d.hdf5`，物体轨迹是估计结果，不应写成真实完整 6D pose 恢复。
- 当前 visual mesh 和 collision mesh 尺寸一致，稳定性较好；若后续使用更复杂 mesh，应检查 collision mesh 面数和 IsaacGym 加载速度。
- 提交前建议为每个最终提交物体补齐至少一组多视角渲染图或 IsaacGym drop-test 视频。

## 13. 提交前检查清单

文件完整性：

```bash
find /root/third_part/tmp_out -maxdepth 3 -type f
find /root/third_part/tmp_assets -maxdepth 2 -type f
```

几何质量：

```bash
python3 - <<'PY'
from pathlib import Path
import trimesh

root = Path('/root/third_part/tmp_assets')
for asset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    for name in ['visual.obj', 'collision.obj']:
        path = asset_dir / name
        if not path.exists():
            continue
        mesh = trimesh.load_mesh(path, force='mesh')
        print(asset_dir.name, name)
        print('  vertices:', len(mesh.vertices))
        print('  faces:', len(mesh.faces))
        print('  watertight:', mesh.is_watertight)
        print('  winding_consistent:', mesh.is_winding_consistent)
        print('  extents:', mesh.extents)
PY
```

IsaacGym 加载：

```bash
cd /root/third_part

python3 test_urdf.py bread
python3 test_urdf.py pipette
```

建议提交内容：

- `/root/third_part/build_object_asset.py`
- `/root/third_part/run_smoke.sh`
- `/root/third_part/test_urdf.py`
- `/root/third_part/tmp_out/{object_name}/masks/`
- `/root/third_part/tmp_out/{object_name}/{object_name}.ply`
- `/root/third_part/tmp_out/{object_name}/object_trajectory*.npy`
- `/root/third_part/tmp_out/{object_name}/camera_intr.npy`
- `/root/third_part/tmp_out/{object_name}/camera_extr.npy`
- `/root/third_part/tmp_assets/{object_name}/visual.obj`
- `/root/third_part/tmp_assets/{object_name}/collision.obj`
- `/root/third_part/tmp_assets/{object_name}/{object_name}.urdf`
- 多视角渲染图或 IsaacGym drop-test mp4
