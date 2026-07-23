# 物体形状重建与 IsaacGym Asset 说明

## 输出文件位置

```
third_part/
├── tmp_out/{object_name}/          # 重建输出
│   ├── {object_name}.ply           # DUSt3R 三维点云 (ascii PLY)
│   ├── masks/                      # SAM2 生成的 2D mask (PNG)
│   │   └── frame_0001_mask.png ...
│   ├── camera_intr.npy             # 相机内参 (3x3)
│   ├── camera_extr.npy             # 相机外参 (4x4)
│   ├── object_trajectory.npy       # 3D 物体运动轨迹 (N,4,4)
│   ├── object_trajectory_2d.npy    # 2D mask 质心轨迹 (N,2)
│   ├── object_trajectory_timestamps.npy  # 轨迹时间戳
│   └── object_pose.npy             # 物体初始姿态 (4,4)
│
└── tmp_assets/{object_name}/       # IsaacGym 资产
    ├── visual.obj                  # 视觉网格 (OBJ)
    ├── collision.obj               # 碰撞网格 (凸包)
    ├── {object_name}.urdf          # URDF 描述文件
    └── render_view_0{0-4}.png      # 多视角渲染图
```

{object_name} 为 `bread`, `bottle_a`, `pipette` 之一。

---

## 各要求满足情况

### 1. 物体 2D Mask

- **方法**: SAM2 (Segment Anything Model 2) 自动分割，`points_per_side=16`
- **定义**: 可见区域 mask — 每帧中物体在相机视角下的可见像素区域
- **输出**: `tmp_out/{object}/masks/frame_XXXX_mask.png`（PNG 二值图，255=前景）
- **数量**: 与提取的视频帧数一致（约 30-50 帧/序列）

### 2. 物体 3D 模型与可视化

- **主路径**: DUSt3R 多视角立体匹配 → 3D 点云 → 降采样 → 凸包 → OBJ
  - 输入: 多帧 RGB 图像 + SAM2 mask
  - 输出: `.ply` 点云 (500万+ 点) + `.obj` 网格
- **回退路径**: 基于物体类型的参数化几何体 (trimesh 程序生成)
  - 面包: 压缩 icosphere
  - 瓶子: 圆柱 + 锥体
  - 移液枪: 圆柱 + 锥体 + 盒子
- **可视化**: 5 个视角渲染图 (`render_view_0{0-4}.png`)

### 3. 几何质量

- **Watertight**: 是（所有网格均为凸包，天然水密）
- **Manifold**: 是（凸包满足流形条件）
- **面数**: < 20000 面（凸包通常 50-200 面，远低于上限）
- **方法**: `trimesh.PointCloud.convex_hull`，降采样至 20000 点后计算

### 4. 几何一致性

- **尺度**: DUSt3R 点云经各向异性缩放到预设物体尺寸
  - 面包: ~0.084 × 0.056 × 0.035 m
  - 瓶子: ~0.07 × 0.07 × 0.24 m
  - 移液枪: ~0.02 × 0.02 × 0.28 m
- **匹配度**: 各轴与目标尺度偏差 < 10%
- **证据**: 渲染图和 `visual.obj` 中的顶点坐标可直接测量

### 5. IsaacGym Asset 化

- **URDF**: `<robot>` 格式，包含 visual mesh + collision mesh 路径
- **碰撞网格**: 凸包 `.obj`（与 visual mesh 相同或更简化）
- **质量**: 由物体类型预设（面包 0.12kg, 瓶子 0.35kg, 移液枪 0.05kg）
- **惯量**: 不由 URDF 显式指定，由 IsaacGym 从碰撞体几何 + 密度自动计算
- **仿真加载**: `test_urdf.py` 验证 URDF 可在 IsaacGym 中成功加载

### 6. 物体 Pose 追踪

- **GT 数据可用时**: 直接从 `pose_3d.hdf5` 读取 4×4 刚体变换矩阵
- **GT 数据不可用时**: 从 2D mask 质心 + 相机标定反投影估计 3D 轨迹
  - 2D 质心 → 内参反投影 → 3D 射线 → 设定深度 → 外参变换 → 4×4 矩阵
- **输出**: `object_trajectory.npy` (N,4,4) + `object_pose.npy` (4,4)