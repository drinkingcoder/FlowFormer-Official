"""
FlowFormer + Motion Segmentation 推理脚本
用于变化检测：输出光流 + 物体级分割
"""
import sys
import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import cv2

from configs.submission import get_cfg
from core.utils.misc import process_cfg
from core.FlowFormer.MotionSegmentation import FlowFormerMotionSeg
from utils import flow_viz
from utils.utils import InputPadder


@torch.no_grad()
def inference_on_image_pair(model, img1_path, img2_path, output_dir, cfg):
    """
    对单对图像进行推理
    
    Args:
        model: FlowFormerMotionSeg 模型
        img1_path: 第一帧图像路径
        img2_path: 第二帧图像路径
        output_dir: 输出目录
        cfg: 配置
    """
    model.eval()
    
    # 读取图像
    img1 = np.array(Image.open(img1_path))
    img2 = np.array(Image.open(img2_path))
    
    # 转换为 torch tensor
    img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
    img2 = torch.from_numpy(img2).permute(2, 0, 1).float()
    img1 = img1[None].cuda()
    img2 = img2[None].cuda()
    
    # Padding to multiple of 8
    padder = InputPadder(img1.shape)
    img1, img2 = padder.pad(img1, img2)
    
    # 推理
    results = model.module.inference(img1, img2)
    
    flow = results['flow'][0].cpu().numpy().transpose(1, 2, 0)  # [H, W, 2]
    segmentation = results['segmentation'][0].cpu().numpy()  # [H, W]
    soft_masks = results['soft_masks'][0].cpu()  # [K, H/4, W/4]
    
    # Unpad
    flow = padder.unpad(torch.from_numpy(flow).permute(2, 0, 1)[None])[0]
    flow = flow.numpy().transpose(1, 2, 0)
    
    # ========== 变化检测：识别前景物体 ==========
    num_slots = soft_masks.shape[0]
    
    # 上采样 soft masks 到原始分辨率
    H, W = segmentation.shape
    soft_masks_full = F.interpolate(
        soft_masks.unsqueeze(0),
        size=(H, W),
        mode='bilinear',
        align_corners=False
    )[0]  # [K, H, W]
    
    # 计算每个 slot 的运动强度 (平均光流幅度)
    flow_magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
    
    slot_motion_scores = []
    slot_areas = []
    for k in range(num_slots):
        mask_k = soft_masks_full[k].numpy()
        motion_score = (flow_magnitude * mask_k).sum() / (mask_k.sum() + 1e-8)
        area = mask_k.sum()
        slot_motion_scores.append(motion_score)
        slot_areas.append(area)
    
    # 启发式：背景通常是面积最大且运动最小的 slot
    # 或者可以设置阈值：运动幅度 < threshold 视为背景
    slot_motion_scores = np.array(slot_motion_scores)
    slot_areas = np.array(slot_areas)
    
    # 方法1: 运动阈值
    motion_threshold = cfg.motion_seg.motion_threshold  # e.g., 2.0 pixels
    foreground_mask = slot_motion_scores > motion_threshold
    
    # 方法2: 排除最大面积的静态 slot
    if foreground_mask.sum() == 0:
        # 如果所有都是静态，选择运动最大的
        foreground_slots = [np.argmax(slot_motion_scores)]
    else:
        foreground_slots = np.where(foreground_mask)[0].tolist()
    
    # 生成前景掩码
    foreground_binary = np.zeros((H, W), dtype=np.uint8)
    for slot_id in foreground_slots:
        foreground_binary[segmentation == slot_id] = 255
    
    # ========== 可视化和保存 ==========
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 1. 保存光流可视化
    flow_color = flow_viz.flow_to_image(flow)
    cv2.imwrite(str(output_dir / 'flow.png'), flow_color[:, :, ::-1])
    
    # 2. 保存分割可视化 (彩色编码)
    seg_color = visualize_segmentation(segmentation, num_slots)
    cv2.imwrite(str(output_dir / 'segmentation.png'), seg_color)
    
    # 3. 保存前景掩码
    cv2.imwrite(str(output_dir / 'foreground_mask.png'), foreground_binary)
    
    # 4. 保存叠加图
    img1_np = img1[0].cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
    img1_np = padder.unpad(torch.from_numpy(img1_np).permute(2, 0, 1)[None])[0]
    img1_np = img1_np.numpy().transpose(1, 2, 0)
    
    overlay = img1_np.copy()
    overlay[foreground_binary > 0] = overlay[foreground_binary > 0] * 0.5 + np.array([255, 0, 0]) * 0.5
    cv2.imwrite(str(output_dir / 'overlay.png'), cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))
    
    # 5. 保存运动统计
    with open(output_dir / 'motion_stats.txt', 'w') as f:
        f.write(f"Number of slots: {num_slots}\n")
        f.write(f"Foreground slots: {foreground_slots}\n")
        for k in range(num_slots):
            f.write(f"Slot {k}: Motion={slot_motion_scores[k]:.2f}, Area={slot_areas[k]:.0f}\n")
    
    print(f"Results saved to {output_dir}")
    print(f"Foreground slots detected: {foreground_slots}")
    
    return {
        'flow': flow,
        'segmentation': segmentation,
        'foreground_mask': foreground_binary,
        'slot_stats': {
            'motion_scores': slot_motion_scores,
            'areas': slot_areas,
            'foreground_slots': foreground_slots
        }
    }


def visualize_segmentation(seg_map, num_slots):
    """
    将分割结果可视化为彩色图
    """
    # 生成颜色映射
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(num_slots, 3), dtype=np.uint8)
    colors[0] = [128, 128, 128]  # 第一个 slot 通常是背景，用灰色
    
    H, W = seg_map.shape
    seg_color = np.zeros((H, W, 3), dtype=np.uint8)
    for k in range(num_slots):
        seg_color[seg_map == k] = colors[k]
    
    return seg_color


@torch.no_grad()
def inference_on_directory(model, input_dir, output_dir, cfg):
    """
    对目录中的图像序列进行批量推理
    
    假设目录结构:
    input_dir/
        frame_0001.png
        frame_0002.png
        ...
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 获取所有图像文件
    image_files = sorted(list(input_dir.glob('*.png')) + list(input_dir.glob('*.jpg')))
    
    if len(image_files) < 2:
        print(f"Error: At least 2 images required in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # 对连续帧进行推理
    for i in range(len(image_files) - 1):
        img1_path = image_files[i]
        img2_path = image_files[i + 1]
        
        print(f"\nProcessing pair {i+1}/{len(image_files)-1}: {img1_path.name} -> {img2_path.name}")
        
        pair_output_dir = output_dir / f"pair_{i:04d}"
        inference_on_image_pair(model, img1_path, img2_path, pair_output_dir, cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FlowFormer Motion Segmentation Inference')
    parser.add_argument('--model', required=True, help='path to trained model checkpoint')
    parser.add_argument('--img1', help='path to first image')
    parser.add_argument('--img2', help='path to second image')
    parser.add_argument('--input_dir', help='path to input directory (for batch processing)')
    parser.add_argument('--output_dir', default='output', help='output directory')
    parser.add_argument('--motion_threshold', type=float, default=2.0, 
                       help='motion threshold for foreground detection (pixels)')
    
    args = parser.parse_args()
    
    # 加载配置
    cfg = get_cfg()
    cfg.motion_seg.motion_threshold = args.motion_threshold
    process_cfg(cfg)
    
    # 加载模型
    print(f"Loading model from {args.model}")
    model = torch.nn.DataParallel(FlowFormerMotionSeg(cfg))
    model.load_state_dict(torch.load(args.model))
    model.cuda()
    model.eval()
    
    # 推理
    if args.input_dir:
        # 批量处理
        inference_on_directory(model, args.input_dir, args.output_dir, cfg)
    elif args.img1 and args.img2:
        # 单对图像
        inference_on_image_pair(model, args.img1, args.img2, args.output_dir, cfg)
    else:
        print("Error: Please specify either --img1 and --img2, or --input_dir")
        parser.print_help()
