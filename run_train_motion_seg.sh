#!/bin/bash
# FlowFormer + Motion Segmentation 训练脚本
# 两阶段训练：Phase 1 (冻结backbone) -> Phase 2 (联合微调)

# 确保 checkpoints 目录存在
mkdir -p checkpoints

# ========== 阶段配置 ==========
STAGE="things"  # 使用 FlyingThings3D 数据集
FLOWFORMER_CKPT="checkpoints/things.pth"  # 预训练的 FlowFormer 权重

# 检查预训练权重是否存在
if [ ! -f "$FLOWFORMER_CKPT" ]; then
    echo "Error: FlowFormer checkpoint not found at $FLOWFORMER_CKPT"
    echo "Please download pretrained FlowFormer weights first."
    echo "Available at: https://drive.google.com/drive/folders/1K2dcWxaqOLiQ3PoqRdokrgWsGIf3yBA_"
    exit 1
fi

# ========== 开始训练 ==========
echo "========================================"
echo "FlowFormer + Motion Segmentation Training"
echo "Stage: $STAGE"
echo "FlowFormer checkpoint: $FLOWFORMER_CKPT"
echo "========================================"

python -u train_motion_segmentation.py \
    --name motion_seg_$STAGE \
    --stage $STAGE \
    --restore_ckpt $FLOWFORMER_CKPT \
    --validation sintel

echo "Training completed!"
echo "Models saved in: checkpoints/"
echo "  - motion_seg_phase1_final.pth  (Phase 1: Segmentation head only)"
echo "  - motion_seg_final.pth         (Phase 2: Joint fine-tuned)"
