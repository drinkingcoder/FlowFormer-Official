"""
Loss Functions for Motion Segmentation
自监督运动分割的损失函数设计
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowReconstructionLoss(nn.Module):
    """
    光流重建损失：衡量重建光流与 FlowFormer 预测的差异
    核心思想：如果分割正确，从分割重建的光流应接近原始预测
    """
    def __init__(self, loss_type='l1', use_valid_mask=True):
        """
        Args:
            loss_type: 'l1', 'l2', or 'smooth_l1'
            use_valid_mask: 是否使用有效像素掩码
        """
        super(FlowReconstructionLoss, self).__init__()
        self.loss_type = loss_type
        self.use_valid_mask = use_valid_mask
        
    def forward(self, flow_recon, flow_target, valid_mask=None):
        """
        Args:
            flow_recon: [B, 2, H, W] 重建的光流
            flow_target: [B, 2, H, W] 目标光流 (FlowFormer预测)
            valid_mask: [B, H, W] or [B, 1, H, W] 有效像素掩码
        
        Returns:
            loss: scalar
        """
        # 确保尺寸匹配
        if flow_recon.shape != flow_target.shape:
            flow_recon = F.interpolate(flow_recon, size=flow_target.shape[-2:],
                                      mode='bilinear', align_corners=False)
        
        # 计算逐像素误差
        if self.loss_type == 'l1':
            error = (flow_recon - flow_target).abs()
        elif self.loss_type == 'l2':
            error = (flow_recon - flow_target) ** 2
        elif self.loss_type == 'smooth_l1':
            error = F.smooth_l1_loss(flow_recon, flow_target, reduction='none')
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        # 应用有效掩码
        if self.use_valid_mask and valid_mask is not None:
            if valid_mask.dim() == 3:
                valid_mask = valid_mask.unsqueeze(1)  # [B, 1, H, W]
            error = error * valid_mask
            loss = error.sum() / (valid_mask.sum() * 2 + 1e-8)  # 除以2因为有u,v两个通道
        else:
            loss = error.mean()
        
        return loss


class MaskRegularizationLoss(nn.Module):
    """
    掩码正则化损失：鼓励生成合理的分割
    包括：
    1. 熵正则化：避免 mask 过于模糊
    2. 面积正则化：防止某些 slot 过大或过小
    3. 平滑正则化：鼓励空间连续性
    """
    def __init__(self, entropy_weight=0.01, area_weight=0.01, smooth_weight=0.1):
        super(MaskRegularizationLoss, self).__init__()
        self.entropy_weight = entropy_weight
        self.area_weight = area_weight
        self.smooth_weight = smooth_weight
        
    def entropy_loss(self, masks):
        """
        熵损失：鼓励每个像素明确属于某个 slot
        Args:
            masks: [B, K, H, W] mask logits
        """
        probs = F.softmax(masks, dim=1)  # [B, K, H, W]
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=1)  # [B, H, W]
        return entropy.mean()
    
    def area_loss(self, masks):
        """
        面积损失：防止某些 slot 退化
        鼓励各个 slot 占据相似的面积
        Args:
            masks: [B, K, H, W]
        """
        probs = F.softmax(masks, dim=1)
        areas = probs.mean(dim=(2, 3))  # [B, K] 每个slot的平均占比
        
        # 计算面积方差
        area_variance = areas.var(dim=1).mean()
        return area_variance
    
    def smoothness_loss(self, masks):
        """
        平滑损失：鼓励空间连续性
        Args:
            masks: [B, K, H, W]
        """
        # TV (Total Variation) loss
        diff_h = (masks[:, :, 1:, :] - masks[:, :, :-1, :]).abs().mean()
        diff_w = (masks[:, :, :, 1:] - masks[:, :, :, :-1]).abs().mean()
        return diff_h + diff_w
    
    def forward(self, masks):
        """
        Args:
            masks: [B, K, H, W] mask logits
        
        Returns:
            loss: scalar
        """
        loss = 0.0
        
        if self.entropy_weight > 0:
            loss += self.entropy_weight * self.entropy_loss(masks)
        
        if self.area_weight > 0:
            loss += self.area_weight * self.area_loss(masks)
        
        if self.smooth_weight > 0:
            loss += self.smooth_weight * self.smoothness_loss(masks)
        
        return loss


class MotionConsistencyLoss(nn.Module):
    """
    运动一致性损失：同一个 slot 内的运动应该一致
    使用光流方差衡量
    """
    def __init__(self):
        super(MotionConsistencyLoss, self).__init__()
        
    def forward(self, flow, masks):
        """
        Args:
            flow: [B, 2, H, W] 光流场
            masks: [B, K, H, W] mask logits
        
        Returns:
            loss: scalar
        """
        probs = F.softmax(masks, dim=1)  # [B, K, H, W]
        
        # Resize flow to match mask resolution if needed
        if flow.shape[-2:] != masks.shape[-2:]:
            flow = F.interpolate(flow, size=masks.shape[-2:],
                               mode='bilinear', align_corners=False)
        
        B, K, H, W = probs.shape
        consistency_loss = 0.0
        
        for k in range(K):
            mask_k = probs[:, k:k+1, :, :]  # [B, 1, H, W]
            
            # 计算加权平均光流
            flow_weighted = flow * mask_k
            flow_mean = flow_weighted.sum(dim=(2, 3), keepdim=True) / (mask_k.sum(dim=(2, 3), keepdim=True) + 1e-8)
            
            # 计算方差
            flow_variance = ((flow - flow_mean) ** 2) * mask_k
            consistency_loss += flow_variance.sum() / (mask_k.sum() + 1e-8)
        
        return consistency_loss / K


class JointLoss(nn.Module):
    """
    联合训练的总损失函数
    """
    def __init__(self, cfg):
        super(JointLoss, self).__init__()
        self.cfg = cfg
        
        # 光流任务损失 (原始 FlowFormer)
        from core.loss import sequence_loss
        self.flow_loss_fn = lambda preds, gt, valid: sequence_loss(preds, gt, valid, cfg)
        
        # 分割任务损失
        self.recon_loss = FlowReconstructionLoss(
            loss_type=cfg.motion_seg.recon_loss_type,
            use_valid_mask=True
        )
        self.mask_reg_loss = MaskRegularizationLoss(
            entropy_weight=cfg.motion_seg.entropy_weight,
            area_weight=cfg.motion_seg.area_weight,
            smooth_weight=cfg.motion_seg.smooth_weight
        )
        self.motion_consistency_loss = MotionConsistencyLoss()
        
        # 损失权重
        self.weight_flow = cfg.motion_seg.weight_flow
        self.weight_recon = cfg.motion_seg.weight_recon
        self.weight_mask_reg = cfg.motion_seg.weight_mask_reg
        self.weight_consistency = cfg.motion_seg.weight_consistency
        
    def forward(self, results, flow_gt, valid, training_phase='phase1'):
        """
        Args:
            results: dict from FlowFormerMotionSeg forward()
            flow_gt: [B, 2, H, W] ground truth flow
            valid: [B, H, W] valid mask
            training_phase: 'phase1' or 'phase2'
        
        Returns:
            loss: scalar
            metrics: dict of loss components
        """
        metrics = {}
        total_loss = 0.0
        
        # ========== Phase 1: 只训练分割头 ==========
        if training_phase == 'phase1':
            # 使用 detach 的光流预测作为目标
            flow_pred = results['flow_predictions'][-1].detach()
            flow_recon = results['flow_reconstructed']
            
            # 光流重建损失 (自监督)
            loss_recon = self.recon_loss(flow_recon, flow_pred, valid)
            total_loss += self.weight_recon * loss_recon
            metrics['loss_recon'] = loss_recon.item()
            
            # 掩码正则化
            masks = results['hard_masks']
            loss_mask_reg = self.mask_reg_loss(masks)
            total_loss += self.weight_mask_reg * loss_mask_reg
            metrics['loss_mask_reg'] = loss_mask_reg.item()
            
            # 运动一致性
            if self.weight_consistency > 0:
                loss_consistency = self.motion_consistency_loss(flow_pred, masks)
                total_loss += self.weight_consistency * loss_consistency
                metrics['loss_consistency'] = loss_consistency.item()
        
        # ========== Phase 2: 联合优化 ==========
        elif training_phase == 'phase2':
            # 光流预测损失 (有 GT)
            flow_preds = results['flow_predictions']
            loss_flow, flow_metrics = self.flow_loss_fn(flow_preds, flow_gt, valid)
            total_loss += self.weight_flow * loss_flow
            metrics['loss_flow'] = loss_flow.item()
            metrics.update(flow_metrics)
            
            # 光流重建损失 (使用预测的光流，不 detach)
            flow_pred = flow_preds[-1]
            flow_recon = results['flow_reconstructed']
            loss_recon = self.recon_loss(flow_recon, flow_pred, valid)
            total_loss += self.weight_recon * loss_recon
            metrics['loss_recon'] = loss_recon.item()
            
            # 掩码正则化
            masks = results['hard_masks']
            loss_mask_reg = self.mask_reg_loss(masks)
            total_loss += self.weight_mask_reg * loss_mask_reg
            metrics['loss_mask_reg'] = loss_mask_reg.item()
            
            # 运动一致性
            if self.weight_consistency > 0:
                loss_consistency = self.motion_consistency_loss(flow_pred, masks)
                total_loss += self.weight_consistency * loss_consistency
                metrics['loss_consistency'] = loss_consistency.item()
        
        metrics['total_loss'] = total_loss.item()
        return total_loss, metrics
