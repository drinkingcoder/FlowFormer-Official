# FlowFormer + Motion Segmentation

基于 **FlowFormer** 的多任务学习框架，联合进行 **光流估计** 和 **运动分割**，用于 **物体级别的变化检测**。

## 🎯 核心思想

通过 **自监督运动分割** 的方式，无需像素级分割标注，仅利用光流 GroundTruth 进行训练：

1. **FlowFormer Encoder** 提取 1/4 分辨率的强语义特征
2. **Slot Attention** 将特征映射到 K 个物体 Slots（无监督物体发现）
3. **Motion Decoder** 从 Slots 重建光流场
4. **自监督信号**：如果分割正确，重建的光流应与 FlowFormer 预测一致

核心假设：**物体 = 具有一致运动模式的区域**

---

## 📁 目录结构

```
FlowFormer-Official/
├── core/FlowFormer/MotionSegmentation/
│   ├── __init__.py
│   ├── flowformer_wrapper.py    # FlowFormer Encoder 包装器
│   ├── slot_attention.py        # Slot Attention 模块
│   ├── motion_decoder.py        # 运动解码器（仿射/残差）
│   ├── joint_model.py           # 联合训练模型
│   └── losses.py                # 自监督损失函数
├── configs/
│   └── motion_segmentation.py   # 配置文件
├── train_motion_segmentation.py # 训练脚本
├── infer_motion_segmentation.py # 推理脚本
├── run_train_motion_seg.sh      # 快速启动脚本
└── README_MOTION_SEG.md         # 本文档
```

---

## 🚀 快速开始

### 1. 环境准备

确保已安装 FlowFormer 的依赖：
```bash
conda activate flowformer
# 如果还没有安装，参考主 README.md
```

### 2. 下载预训练 FlowFormer 权重

从 [Google Drive](https://drive.google.com/drive/folders/1K2dcWxaqOLiQ3PoqRdokrgWsGIf3yBA_) 下载预训练权重：
```bash
checkpoints/
├── things.pth      # 推荐：在 FlyingThings3D 上训练的权重
├── sintel.pth      # 或使用 Sintel 权重
└── kitti.pth
```

### 3. 准备数据集

与原 FlowFormer 相同，需要准备光流数据集。建议从 **FlyingThings3D** 开始：
```bash
datasets/
├── FlyingThings3D/
│   ├── frames_cleanpass/
│   ├── frames_finalpass/
│   └── optical_flow/
```

### 4. 训练

#### 方式 1：使用启动脚本（推荐）
```bash
bash run_train_motion_seg.sh
```

#### 方式 2：手动启动
```bash
python -u train_motion_segmentation.py \
    --name motion_seg_things \
    --stage things \
    --restore_ckpt checkpoints/things.pth \
    --validation sintel
```

**训练流程**：
- **Phase 1** (50k steps)：冻结 FlowFormer，只训练 Slot Attention + Motion Decoder
  - 损失：光流重建损失 + 掩码正则化
  - 学习率：1e-4
  - 保存：`checkpoints/motion_seg_phase1_final.pth`

- **Phase 2** (100k steps)：解冻 Encoder 后几层，联合微调
  - 损失：光流监督 + 光流重建 + 掩码正则化
  - 学习率：5e-5（更小，避免破坏预训练权重）
  - 保存：`checkpoints/motion_seg_final.pth`

### 5. 推理

#### 单对图像推理
```bash
python infer_motion_segmentation.py \
    --model checkpoints/motion_seg_final.pth \
    --img1 path/to/frame1.png \
    --img2 path/to/frame2.png \
    --output_dir output/ \
    --motion_threshold 2.0
```

#### 批量处理图像序列
```bash
python infer_motion_segmentation.py \
    --model checkpoints/motion_seg_final.pth \
    --input_dir path/to/image_sequence/ \
    --output_dir output/ \
    --motion_threshold 2.0
```

**输出结果**：
- `flow.png` - 光流可视化
- `segmentation.png` - 物体分割（彩色编码）
- `foreground_mask.png` - 前景物体二值掩码
- `overlay.png` - 原图 + 前景高亮
- `motion_stats.txt` - 每个 Slot 的运动统计

---

## 🔧 配置参数

在 `configs/motion_segmentation.py` 中调整：

### Slot Attention 参数
```python
cfg.motion_seg.num_slots = 5              # 物体数量 (K)，建议 3-7
cfg.motion_seg.slot_dim = 128             # Slot 维度
cfg.motion_seg.slot_iterations = 3        # 注意力迭代次数
```

### Motion Decoder 类型
```python
cfg.motion_seg.motion_decoder_type = 'residual'  
# 'affine': 6-参数仿射变换（适合刚体运动）
# 'residual': 仿射 + 像素残差（适合非刚体运动）
```

### 损失权重
```python
cfg.motion_seg.weight_flow = 1.0          # 光流监督（Phase 2）
cfg.motion_seg.weight_recon = 0.5         # 光流重建
cfg.motion_seg.weight_mask_reg = 0.1      # 掩码正则化
cfg.motion_seg.weight_consistency = 0.05  # 运动一致性
```

### 训练步数
```python
cfg.motion_seg.phase1_steps = 50000       # Phase 1 步数
cfg.motion_seg.phase2_steps = 100000      # Phase 2 步数
```

---

## 📊 变化检测策略

推理时，自动识别前景物体的两种方式：

### 方法 1：运动阈值（默认）
```python
motion_threshold = 2.0  # 像素
# 运动幅度 > threshold 的 Slot 视为前景
```

### 方法 2：启发式规则
- 背景通常是 **面积最大** 且 **运动最小** 的 Slot
- 自动排除背景，保留运动物体

可在 `infer_motion_segmentation.py` 中修改检测逻辑。

---

## 🎓 设计细节

### 1. FlowFormer Encoder 复用
- 使用 **Twins-SVT-Large** backbone
- 提取 **1/4 分辨率**特征图 (e.g., 92×124 for 368×496 input)
- 通过 `feature_proj` 投影到适合 Slot Attention 的维度

### 2. Slot Attention 机制
- 基于 [Locatello et al., NeurIPS 2020](https://arxiv.org/abs/2006.15055)
- 从高斯分布初始化 K 个 Slot
- 迭代精炼（3 次迭代）
- 输出：Slots [B, K, D] + 软分割掩码 [B, K, H, W]

### 3. Motion Decoder
两种实现：
- **Affine**: 每个 Slot 预测 6 参数仿射变换（适合刚体）
- **Residual**: 仿射 + CNN 残差（更灵活，适合非刚体）

### 4. 自监督损失
**核心损失**：
```
L_recon = || Flow_reconstructed - Flow_FlowFormer ||
```

**辅助正则化**：
- 熵正则化：鼓励清晰分割（避免模糊）
- 面积正则化：防止 Slot 退化
- 平滑正则化：空间连续性
- 运动一致性：同 Slot 内运动应一致

---

## 📈 性能优化建议

### 显存不足
```python
# 减小 batch size
cfg.batch_size = 4  # 默认 6

# 减少 Slot 数量
cfg.motion_seg.num_slots = 3  # 默认 5

# 使用 affine decoder（更轻量）
cfg.motion_seg.motion_decoder_type = 'affine'
```

### 提升分割质量
```python
# 增加 Slot 数量
cfg.motion_seg.num_slots = 7

# 增加迭代次数
cfg.motion_seg.slot_iterations = 5

# 调整正则化权重
cfg.motion_seg.smooth_weight = 0.2  # 更强的空间平滑
```

### 改善运动建模
```python
# 使用残差解码器
cfg.motion_seg.motion_decoder_type = 'residual'

# 增加运动一致性权重
cfg.motion_seg.weight_consistency = 0.1
```

---

## 🐛 常见问题

### Q1: 训练时 `loss_recon` 很大？
**A**: 正常现象。Phase 1 初期，分割头随机初始化，需要时间学习。通常在 5k-10k steps 后开始收敛。

### Q2: 所有像素被分到一个 Slot？
**A**: Slot 退化问题。尝试：
- 增加 `area_weight` 正则化
- 减小学习率
- 增加 Slot 数量

### Q3: 前景检测不准确？
**A**: 调整 `motion_threshold`：
- 场景运动较大：提高阈值（3.0-5.0）
- 场景运动较小：降低阈值（1.0-2.0）

### Q4: Phase 2 训练后光流性能下降？
**A**: 学习率过大或权重不平衡。尝试：
- 降低 Phase 2 学习率到 `1e-5`
- 增加 `weight_flow`，减小 `weight_recon`

---

## 📚 参考文献

1. **FlowFormer**: Huang et al., "FlowFormer: A Transformer Architecture for Optical Flow", ECCV 2022
2. **Slot Attention**: Locatello et al., "Object-Centric Learning with Slot Attention", NeurIPS 2020
3. **Motion Segmentation**: Bideau & Learned-Miller, "It's Moving! A Probabilistic Model for Causal Motion Segmentation", ECCV 2016

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

与 FlowFormer 原项目保持一致。
