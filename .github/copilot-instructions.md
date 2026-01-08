# FlowFormer AI Coding Agent Instructions

























































































































































































































































    print("=" * 60)    print("Examples completed!")    print("\n" + "=" * 60)        example_5_intermediate_features()    example_4_custom_slot_attention()    example_3_change_detection()    # example_2_training_loop()    # example_1_basic_inference()        # 运行示例（根据需要取消注释）        print("=" * 60 + "\n")    print("FlowFormer Motion Segmentation Usage Examples")    print("\n" + "=" * 60)if __name__ == '__main__':    print(f"  Motion parameters: {results['motion_params'].shape}")    print(f"  Reconstructed flow: {results['flow_reconstructed'].shape}")    print(f"  Hard masks: {results['hard_masks'].shape}")    print(f"  Soft masks: {results['soft_masks'].shape}")    print(f"\n  Slots: {results['slots'].shape}")            print(f"    Scale {i}: {pred.shape}")    for i, pred in enumerate(results['flow_predictions']):    print(f"  Flow predictions (multi-scale): {len(results['flow_predictions'])} scales")    print("\nIntermediate outputs:")    # 访问各种中间结果            results = model(img1, img2)        # 完整前向传播    with torch.no_grad():        img2 = torch.randn(2, 3, 368, 496).cuda()    img1 = torch.randn(2, 3, 368, 496).cuda()    # 输入        model.eval()    model.cuda()    model = torch.nn.DataParallel(FlowFormerMotionSeg(cfg))        process_cfg(cfg)    cfg = get_cfg()        print("=" * 60)    print("Example 5: Accessing Intermediate Features")    print("=" * 60)    """示例5：访问中间特征"""def example_5_intermediate_features():    print(f"Trainable parameters: {trainable_params:,}")    print(f"Total parameters: {total_params:,}")    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)    total_params = sum(p.numel() for p in model.parameters())    # 查看参数量        print(f"Motion decoder type: {cfg.motion_seg.motion_decoder_type}")    print(f"Model configured with {cfg.motion_seg.num_slots} slots")    model = FlowFormerMotionSeg(cfg)    # 构建模型        process_cfg(cfg)        cfg.motion_seg.smooth_weight = 0.15    cfg.motion_seg.weight_mask_reg = 0.2    cfg.motion_seg.weight_recon = 1.0    # 修改损失权重        cfg.motion_seg.motion_decoder_type = 'residual'  # 使用残差解码器    cfg.motion_seg.slot_iterations = 5  # 更多迭代    cfg.motion_seg.num_slots = 7  # 增加 slot 数量    # 修改 Slot 参数        cfg = get_cfg()    # 自定义配置        print("=" * 60)    print("Example 4: Custom Slot Attention Configuration")    print("=" * 60)    """示例4：自定义 Slot Attention 参数"""def example_4_custom_slot_attention():            print(f"    -> Detected as FOREGROUND object")        if motion_score > 2.0:  # 阈值        # 判断是否为前景                print(f"  Slot {k}: Motion={motion_score:.2f} pixels, Area={area:.0f} pixels")                area = mask_k.sum()        motion_score = (flow_magnitude * mask_k).sum() / (mask_k.sum() + 1e-8)        # 加权平均运动                mask_k = soft_masks_full[k]    for k in range(num_slots):    print(f"\nSlot Analysis:")    num_slots = soft_masks_full.shape[0]        flow_magnitude = torch.sqrt(flow[0]**2 + flow[1]**2)    flow = results['flow'][0]  # [2, H, W]    # 分析每个 slot 的运动        )[0]        align_corners=False        mode='bilinear',        size=(H, W),        soft_masks.unsqueeze(0),    soft_masks_full = F.interpolate(    # 上采样到原始分辨率        H, W = img1.shape[-2:]    soft_masks = results['soft_masks']  # [B, K, H/4, W/4]    # 提取 soft masks            results = model.module.inference(img1, img2)    with torch.no_grad():        img2 = torch.randn(1, 3, 368, 496).cuda()    img1 = torch.randn(1, 3, 368, 496).cuda()  # 模拟图像    # 模拟输入        model.eval()    model.cuda()    model.load_state_dict(torch.load('checkpoints/motion_seg_final.pth'))    model = torch.nn.DataParallel(FlowFormerMotionSeg(cfg))        process_cfg(cfg)    cfg = get_cfg()    # 加载模型        import torch.nn.functional as F        print("=" * 60)    print("Example 3: Change Detection Application")    print("=" * 60)    """示例3：变化检测应用"""def example_3_change_detection():    print("Training loop completed!")                break        if i >= 100:  # 演示用，只训练100步                    print(f"Step {i}: Loss={loss.item():.4f}, Recon={metrics['loss_recon']:.4f}")        if i % 10 == 0:                optimizer.step()        loss.backward()        optimizer.zero_grad()        # 反向                loss, metrics = criterion(results, flow_gt, valid, training_phase='phase1')        # 损失（Phase 1）                results = model(img1, img2)        # 前向                img1, img2, flow_gt, valid = img1.cuda(), img2.cuda(), flow_gt.cuda(), valid.cuda()    for i, (img1, img2, flow_gt, valid) in enumerate(train_loader):    model.train()    # 训练一个 epoch        train_loader = datasets.fetch_dataloader(cfg)    # 数据加载器        )        lr=1e-4, weight_decay=1e-4        filter(lambda p: p.requires_grad, model.parameters()),    optimizer = torch.optim.AdamW(    # 优化器（仅分割头参数）        criterion = JointLoss(cfg)    # 损失        model.module.set_training_phase('phase1')    # Phase 1: 冻结 backbone        model.cuda()    model.load_flowformer_weights('checkpoints/things.pth')    model = torch.nn.DataParallel(FlowFormerMotionSeg(cfg))    # 模型        process_cfg(cfg)    cfg.batch_size = 4    cfg = get_cfg()    # 配置        from core.FlowFormer.MotionSegmentation.losses import JointLoss    import core.datasets as datasets    from torch.utils.data import DataLoader        print("=" * 60)    print("Example 2: Custom Training Loop")    print("=" * 60)    """示例2：自定义训练循环"""def example_2_training_loop():    print(f"Number of detected objects: {segmentation.unique().numel()}")    print(f"Segmentation shape: {segmentation.shape}")    print(f"Flow shape: {flow.shape}")        segmentation = results['segmentation']  # [B, H, W] 整数掩码    flow = results['flow']  # [B, 2, H, W]    # 5. 提取结果            results = model.module.inference(img1, img2)    with torch.no_grad():    # 4. 推理        img2 = torch.from_numpy(np.array(img2)).permute(2, 0, 1).float()[None].cuda()    img1 = torch.from_numpy(np.array(img1)).permute(2, 0, 1).float()[None].cuda()        img2 = Image.open('examples/frame2.png')    img1 = Image.open('examples/frame1.png')    # 3. 准备输入        model.eval()    model.cuda()    model.load_state_dict(torch.load('checkpoints/motion_seg_final.pth'))    model = torch.nn.DataParallel(FlowFormerMotionSeg(cfg))    # 2. 构建模型        process_cfg(cfg)    cfg = get_cfg()    # 1. 加载配置        print("=" * 60)    print("Example 1: Basic Inference")    print("=" * 60)    """示例1：基础推理"""def example_1_basic_inference():from core.utils.misc import process_cfgfrom core.FlowFormer.MotionSegmentation import FlowFormerMotionSegfrom configs.motion_segmentation import get_cfgimport matplotlib.pyplot as pltfrom PIL import Imageimport numpy as npimport torch"""演示如何在代码中使用联合模型## Project Overview
**FlowFormer** is a Transformer-based optical flow estimation network (ECCV 2022). It predicts dense pixel-wise motion between two consecutive image frames using a latent cost volume approach with transformer encoders/decoders instead of traditional CNN-based cost volumes.

## Architecture Components

### Core Pipeline Flow
1. **Image Normalization** (`transformer.py`): Input images normalized to [-1, 1] range
2. **Context Encoder** (`transformer.py`): Twins-SVT backbone extracts spatial context features
3. **Memory Encoder** (`encoder.py`): Builds latent cost volume from image pairs
   - PatchEmbed: Downsamples flow features with positional encoding
   - CrossAttentionLayer: Matches features between frame pairs
   - Transformer blocks: Refines cost representation
4. **Memory Decoder** (`decoder.py`): Iterative flow refinement
   - GRU-based update blocks progressively refine flow predictions
   - GMA (Global Motion Attention) provides global context
   - Multi-scale flow predictions with learned weights

### Key File Responsibilities
- **`core/FlowFormer/LatentCostFormer/transformer.py`**: Main module orchestrating encoder→decoder pipeline
- **`core/FlowFormer/LatentCostFormer/encoder.py`**: Cost volume construction (368 lines, complex attention logic)
- **`core/FlowFormer/LatentCostFormer/decoder.py`**: Iterative refinement with GRU updates (261 lines)
- **`core/loss.py`**: Multi-scale photometric loss with EPE metrics and flow magnitude thresholding
- **`core/datasets.py`**: Unified FlowDataset base supporting Chairs, Things, Sintel, KITTI
- **`configs/default.py`**: Configuration system using YACS (critical: `critical_params` list marks pruning-sensitive settings)

## Critical Architectural Decisions

### Cost Volume Design (LATENT approach)
- Instead of 4D dense cost volumes (memory-intensive), uses **compact latent tokens** (8 tokens, 128-dim)
- Query tokens (query_latent_dim=64) match against cost tokens via cross-attention
- Configuration keys: `cost_latent_token_num`, `cost_latent_dim`, `query_latent_dim`

### Position Encodings
- Two strategies: `LinearPositionEncoding` vs. `ExpPositionEmbeddingSine` (exponential relative position bias)
- Specified in config `pe='linear'` parameter
- Critical for translation invariance in feature matching

### Multi-Head Attention Variants
- **GroupAttnRPE** (local 2D grouped attention for context)
- **GlobalSubSampleAttnRPE** (global sub-sampled for efficiency)
- **BroadMultiHeadAttention** (cross-frame matching in encoder)
- Window size controlled by `ws` parameter; sub-sample ratio by `sr_ratio`

### Training Strategy
Multi-stage curriculum learning in `run_train.sh`:
```bash
# Stage 1: FlyingChairs (synthetic, simple)
# Stage 2: FlyingThings3D (dense synthetic, harder)
# Stage 3: Sintel (realistic rendered, fine-tuned)
# Stage 4: KITTI (real sparse flows, domain adaptation)
```
Each stage loads previous checkpoint and unfreezes more parameters. Config files in `configs/` specify dataset, augmentations, and LR schedules per stage.

## Critical Developer Workflows

### Training
```bash
# Full curriculum (takes ~5 days on single GPU):
./run_train.sh

# Single stage (e.g., things training):
python -u train_FlowFormer.py --name things --stage things --validation sintel
```
- Logs saved to `logs/[name]/` (TensorBoard events)
- Checkpoints saved to `checkpoints/[name].pth` every `val_freq=5000` iterations
- Mixed precision enabled by default (`cfg.mixed_precision=True`)
- GradScaler handles loss scaling; gradient clipping at 1.0

### Evaluation
```bash
# With tiling (handles large images, recommended):
python evaluate_FlowFormer_tile.py --eval sintel_validation

# Without tiling (requires image size ≤ 368×496):
python evaluate_FlowFormer.py --dataset sintel --model checkpoints/things.pth

# Small model variant:
python evaluate_FlowFormer.py --dataset sintel --small
```
- Metrics: EPE (end-point-error), 1px/3px/5px thresholds, error by flow magnitude bins
- Config: `configs/things_eval.py` specifies which model/dataset per benchmark

### Visualization
```bash
python visualize_flow.py --img1 frame1.png --img2 frame2.png --output flow.flo
```
- Outputs flow in `.flo` format (OpenFlow binary)
- Supports tiling for high-resolution images
- Gaussian blending weights reduce boundary artifacts

## Code Patterns & Conventions

### Configuration System (YACS)
- All hyperparameters in `configs/` as `CfgNode` objects, merged hierarchically
- Always call `process_cfg(cfg)` after loading to validate and set defaults
- Stage-specific configs override `default.py` settings
- New parameters: Add to config, use `cfg.param` everywhere (no hardcoding)

### Data Loading
- `FlowDataset.__getitem__()` returns `(img1, img2, flow_gt, valid_mask)` as torch tensors
- Augmentation pipeline in `utils/augmentor.py`: `FlowAugmentor` (dense) vs. `SparseFlowAugmentor` (KITTI)
- Flow masking: `valid[flow_magnitude < max_flow]` filters out large displacements (occlusions)
- Images must be uint8 [0-255]; converted to float [-1,1] in forward pass

### Loss Function Design
- `sequence_loss()` sums weighted predictions: `loss = Σ γ^(N-i-1) * loss_i` (exponential weighting)
- Valid pixel masking BEFORE computing loss (invalid/large-flow pixels ignored)
- EPE computation only on valid pixels for fair comparison
- Metrics dict includes thresholded errors (e.g., `'5px'`: fraction of EPE < 5 pixels)

### Model Building
- Use factory pattern: `build_flowformer(cfg)` → reads `cfg.transformer` name, instantiates correct class
- Default: `'latentcostformer'` → `LatentCostFormer.transformer.FlowFormer`
- Wrap with `nn.DataParallel()` for multi-GPU training
- Load checkpoints with strict=True (fail on shape mismatch)

### Tensor Dimensions & Naming
- Images: `(B, 3, H, W)` in RGB, uint8 [0-255]
- Flow: `(B, 2, H, W)` where [0] = horizontal, [1] = vertical displacements
- Valid masks: `(B, H, W)` binary (or float [0,1] for soft masking)
- Feature maps: `(B, C, H, W)` or flattened tokens `(B, N, D)` in attention layers
- Always use `einops.rearrange()` for reshaping (clearer than view/reshape)

### Debugging Tips
- Enable `torch.autograd.set_detect_anomaly(True)` to catch NaN propagation (commented in train script)
- Use `loguru` logger (configured in `core.utils.logger`) for structured logging
- Check `valid` mask statistics to diagnose data loading issues
- Print `count_parameters(model)` for sanity check (LatentCostFormer ~5.3M params)

## Dependencies & Environment
- PyTorch 1.6.0, CUDA 10.1 (or newer compatible versions)
- Key packages: `einops`, `timm==0.4.12`, `yacs`, `loguru`, `opencv`
- Optional: Custom CUDA correlation kernel in `alt_cuda_corr/` (not used in LatentCostFormer)
- Datasets: Symbolic links in `datasets/` folder (see README for structure)

## Common Pitfalls to Avoid
- **Image normalization mismatch**: Ensure images always [-1, 1] in forward pass (done in `transformer.py`)
- **Config inheritance**: Stage configs must extend default.py, not override everything
- **Flow magnitude filtering**: `valid` mask must exclude large flows (> `cfg.max_flow=400`)
- **Batch size sensitivity**: Different stages use different batch sizes (chairs=8, things=6); check config
- **Position encoding dimension mismatch**: Changes to latent dims require updating attention head calculations
- **Dataset path errors**: Use relative paths via `datasets/` symlinks, not absolute paths

## Motion Segmentation Extension (Multi-Task Learning)

### New Feature: Joint Flow Estimation + Motion Segmentation
FlowFormer has been extended with **Slot Attention** for unsupervised object-centric motion segmentation. This enables **change detection** at object-level without pixel-wise segmentation labels.

**Architecture**: `core/FlowFormer/MotionSegmentation/`
- **flowformer_wrapper.py**: Extracts 1/4-resolution features from FlowFormer encoder (reuses Twins-SVT backbone)
- **slot_attention.py**: Slot Attention module mapping features to K object slots (iterative refinement, 3 iterations default)
- **motion_decoder.py**: Decodes slots to motion parameters (affine or residual) and reconstructs flow field
- **joint_model.py**: `FlowFormerMotionSeg` - unified model combining FlowFormer + segmentation head
- **losses.py**: Self-supervised losses (flow reconstruction, mask regularization, motion consistency)

**Training Strategy** (2-phase):
1. **Phase 1** (50k steps): Freeze FlowFormer, train segmentation head only
   - Loss: Flow reconstruction from slots (teacher = frozen FlowFormer predictions)
   - Learning rate: 1e-4
2. **Phase 2** (100k steps): Joint fine-tuning with encoder unfrozen
   - Loss: Flow supervision + flow reconstruction + mask regularization
   - Learning rate: 5e-5 (smaller to preserve pre-trained weights)

**Key Insight**: Objects = regions with consistent motion patterns. If segmentation is correct, reconstructed flow from slots should match FlowFormer's prediction (self-supervised signal).

**Usage**:
```bash
# Training
bash run_train_motion_seg.sh
# Inference (outputs flow + object masks)
python infer_motion_segmentation.py --model checkpoints/motion_seg_final.pth --img1 a.png --img2 b.png
```

**Config**: `configs/motion_segmentation.py` - adjust `num_slots` (K=5 default), `motion_decoder_type` ('affine'|'residual'), loss weights

**Common Issues**:
- Slot collapse: Increase `area_weight` regularization
- Poor foreground detection: Adjust `motion_threshold` (2.0 pixels default)
- Flow degradation in Phase 2: Reduce learning rate or increase `weight_flow`

## Files to Review When Adding Features
- **New attention mechanism**: `core/FlowFormer/LatentCostFormer/twins.py` (GroupAttnRPE variants)
- **New loss function**: Add to `core/loss.py` and merge with `sequence_loss()` output metrics
- **New dataset**: Extend `FlowDataset` in `core/datasets.py`, implement `__getitem__()` and frame loading
- **New backbone encoder**: Add to `core/FlowFormer/LatentCostFormer/encoder.py` (twins_svt_large reference)
- **Config changes**: Update `configs/default.py` and propagate to stage-specific configs
- **Motion segmentation extensions**: Modify `core/FlowFormer/MotionSegmentation/` modules, update config in `configs/motion_segmentation.py`
