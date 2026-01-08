"""
FlowFormer + Motion Segmentation 训练脚本
支持两阶段训练：Phase 1 (冻结backbone) + Phase 2 (联合微调)
"""
from __future__ import print_function, division
import sys
import argparse
import os
import time
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import core.datasets as datasets
from core.FlowFormer.MotionSegmentation import FlowFormerMotionSeg
from core.FlowFormer.MotionSegmentation.losses import JointLoss
from core.optimizer import fetch_optimizer
from core.utils.misc import process_cfg
from loguru import logger as loguru_logger
from core.utils.logger import Logger

try:
    from torch.cuda.amp import GradScaler
except:
    class GradScaler:
        def __init__(self): pass
        def scale(self, loss): return loss
        def unscale_(self, optimizer): pass
        def step(self, optimizer): optimizer.step()
        def update(self): pass


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(cfg):
    """主训练函数"""
    
    # ========== 构建模型 ==========
    model = FlowFormerMotionSeg(cfg)
    loguru_logger.info(f"Total Parameters: {count_parameters(model):,}")
    
    # 加载预训练的 FlowFormer 权重
    if cfg.restore_ckpt is not None:
        loguru_logger.info(f"Loading FlowFormer checkpoint: {cfg.restore_ckpt}")
        model.load_flowformer_weights(cfg.restore_ckpt)
    
    model = nn.DataParallel(model)
    model.cuda()
    
    # ========== 准备数据 ==========
    train_loader = datasets.fetch_dataloader(cfg)
    
    # ========== 损失函数 ==========
    criterion = JointLoss(cfg)
    
    # ========== 训练循环 ==========
    total_steps = 0
    scaler = GradScaler(enabled=cfg.mixed_precision)
    
    # Phase 1: 冻结 backbone，训练分割头
    if cfg.motion_seg.enable_phase1:
        loguru_logger.info("=" * 80)
        loguru_logger.info("Starting Phase 1: Training Segmentation Head (Backbone Frozen)")
        loguru_logger.info("=" * 80)
        
        model.module.set_training_phase('phase1')
        loguru_logger.info(f"Trainable Parameters (Phase 1): {count_parameters(model):,}")
        
        # Phase 1 optimizer (只优化分割头)
        optimizer_p1, scheduler_p1 = fetch_optimizer(model, cfg.motion_seg.trainer_phase1)
        logger_p1 = Logger(model, scheduler_p1, cfg)
        
        for epoch in range(cfg.motion_seg.phase1_epochs):
            for i_batch, data_blob in enumerate(train_loader):
                optimizer_p1.zero_grad()
                image1, image2, flow, valid = [x.cuda() for x in data_blob]
                
                # 添加噪声增强
                if cfg.add_noise:
                    stdv = np.random.uniform(0.0, 5.0)
                    image1 = (image1 + stdv * torch.randn(*image1.shape).cuda()).clamp(0.0, 255.0)
                    image2 = (image2 + stdv * torch.randn(*image2.shape).cuda()).clamp(0.0, 255.0)
                
                # 前向传播
                results = model(image1, image2)
                
                # 计算损失 (Phase 1)
                loss, metrics = criterion(results, flow, valid, training_phase='phase1')
                
                # 反向传播
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer_p1)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.motion_seg.trainer_phase1.clip)
                
                scaler.step(optimizer_p1)
                scheduler_p1.step()
                scaler.update()
                
                # 记录日志
                logger_p1.push(metrics)
                total_steps += 1
                
                # 打印训练信息
                if total_steps % cfg.sum_freq == 0:
                    loguru_logger.info(
                        f"[Phase1] Step {total_steps:06d} | "
                        f"Loss: {metrics['total_loss']:.4f} | "
                        f"Recon: {metrics['loss_recon']:.4f} | "
                        f"MaskReg: {metrics['loss_mask_reg']:.4f}"
                    )
                
                # 验证
                if total_steps % cfg.val_freq == 0:
                    save_path = Path(f'checkpoints/motion_seg_phase1_{total_steps:06d}.pth')
                    save_path.parent.mkdir(exist_ok=True, parents=True)
                    torch.save(model.state_dict(), save_path)
                    loguru_logger.info(f"Checkpoint saved: {save_path}")
                
                if total_steps >= cfg.motion_seg.phase1_steps:
                    break
            
            if total_steps >= cfg.motion_seg.phase1_steps:
                break
        
        # 保存 Phase 1 模型
        save_path = Path('checkpoints/motion_seg_phase1_final.pth')
        torch.save(model.state_dict(), save_path)
        loguru_logger.info(f"Phase 1 training completed. Model saved: {save_path}")
    
    # Phase 2: 联合微调
    if cfg.motion_seg.enable_phase2:
        loguru_logger.info("=" * 80)
        loguru_logger.info("Starting Phase 2: Joint Fine-tuning")
        loguru_logger.info("=" * 80)
        
        model.module.set_training_phase('phase2')
        loguru_logger.info(f"Trainable Parameters (Phase 2): {count_parameters(model):,}")
        
        # Phase 2 optimizer
        optimizer_p2, scheduler_p2 = fetch_optimizer(model, cfg.motion_seg.trainer_phase2)
        logger_p2 = Logger(model, scheduler_p2, cfg)
        
        total_steps = 0  # 重置计数器
        
        for epoch in range(cfg.motion_seg.phase2_epochs):
            for i_batch, data_blob in enumerate(train_loader):
                optimizer_p2.zero_grad()
                image1, image2, flow, valid = [x.cuda() for x in data_blob]
                
                if cfg.add_noise:
                    stdv = np.random.uniform(0.0, 5.0)
                    image1 = (image1 + stdv * torch.randn(*image1.shape).cuda()).clamp(0.0, 255.0)
                    image2 = (image2 + stdv * torch.randn(*image2.shape).cuda()).clamp(0.0, 255.0)
                
                # 前向传播
                results = model(image1, image2)
                
                # 计算损失 (Phase 2)
                loss, metrics = criterion(results, flow, valid, training_phase='phase2')
                
                # 反向传播
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer_p2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.motion_seg.trainer_phase2.clip)
                
                scaler.step(optimizer_p2)
                scheduler_p2.step()
                scaler.update()
                
                # 记录日志
                logger_p2.push(metrics)
                total_steps += 1
                
                # 打印训练信息
                if total_steps % cfg.sum_freq == 0:
                    loguru_logger.info(
                        f"[Phase2] Step {total_steps:06d} | "
                        f"Loss: {metrics['total_loss']:.4f} | "
                        f"Flow: {metrics.get('loss_flow', 0):.4f} | "
                        f"Recon: {metrics['loss_recon']:.4f} | "
                        f"EPE: {metrics.get('epe', 0):.4f}"
                    )
                
                # 验证和保存
                if total_steps % cfg.val_freq == 0:
                    save_path = Path(f'checkpoints/motion_seg_phase2_{total_steps:06d}.pth')
                    save_path.parent.mkdir(exist_ok=True, parents=True)
                    torch.save(model.state_dict(), save_path)
                    loguru_logger.info(f"Checkpoint saved: {save_path}")
                
                if total_steps >= cfg.motion_seg.phase2_steps:
                    break
            
            if total_steps >= cfg.motion_seg.phase2_steps:
                break
        
        # 保存最终模型
        save_path = Path('checkpoints/motion_seg_final.pth')
        torch.save(model.state_dict(), save_path)
        loguru_logger.info(f"Phase 2 training completed. Final model saved: {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='motion_seg', help='name for this run')
    parser.add_argument('--stage', default='things', help='training stage (chairs/things/sintel/kitti)')
    parser.add_argument('--restore_ckpt', help='path to FlowFormer checkpoint')
    parser.add_argument('--validation', type=str, nargs='+')
    
    args = parser.parse_args()
    
    # 加载配置
    if args.stage == 'chairs':
        from configs.default import get_cfg
    elif args.stage == 'things':
        from configs.things import get_cfg
    elif args.stage == 'sintel':
        from configs.sintel import get_cfg
    elif args.stage == 'kitti':
        from configs.kitti import get_cfg
    else:
        raise ValueError(f"Unknown stage: {args.stage}")
    
    cfg = get_cfg()
    cfg.update(vars(args))
    process_cfg(cfg)
    
    loguru_logger.add(f'logs/{args.name}.log')
    loguru_logger.info(f"Training configuration: {cfg}")
    
    # 设置随机种子
    torch.manual_seed(1234)
    np.random.seed(1234)
    
    # 开始训练
    train(cfg)
