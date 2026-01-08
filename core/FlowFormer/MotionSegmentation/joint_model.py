"""
FlowFormer + Motion Segmentation 联合模型
多任务学习：光流估计 + 运动分割
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..LatentCostFormer.transformer import FlowFormer
from .flowformer_wrapper import FlowFormerEncoderWrapper
from .slot_attention import SlotAttentionModule
from .motion_decoder import MotionDecoder


class FlowFormerMotionSeg(nn.Module):
    """
    联合光流估计和运动分割的端到端模型
    
    Pipeline:
    1. FlowFormer Encoder 提取特征
    2. FlowFormer 预测光流 (原任务)
    3. Slot Attention 生成物体分割
    4. Motion Decoder 从分割重建光流 (自监督)
    """
    def __init__(self, cfg):
        super(FlowFormerMotionSeg, self).__init__()
        self.cfg = cfg
        
        # ========== FlowFormer 原始模块 ==========
        self.flowformer = FlowFormer(cfg.latentcostformer)
        
        # ========== 新增分割模块 ==========
        # 特征提取器 (复用 FlowFormer encoder)
        self.feature_extractor = FlowFormerEncoderWrapper(
            cfg.latentcostformer,
            pretrained=cfg.latentcostformer.pretrain
        )
        
        # Slot Attention 分割头
        self.slot_attention = SlotAttentionModule(cfg.motion_seg)
        
        # Motion Decoder (光流重建)
        self.motion_decoder = MotionDecoder(cfg.motion_seg)
        
        # 训练阶段控制
        self.training_phase = 'phase1'  # 'phase1' or 'phase2'
        
    def set_training_phase(self, phase):
        """
        设置训练阶段
        phase1: 冻结 FlowFormer，只训练分割头
        phase2: 联合微调
        """
        assert phase in ['phase1', 'phase2'], f"Invalid phase: {phase}"
        self.training_phase = phase
        
        if phase == 'phase1':
            # 冻结 FlowFormer 所有参数
            for param in self.flowformer.parameters():
                param.requires_grad = False
            # 冻结特征提取器
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
            # 解冻分割头
            for param in self.slot_attention.parameters():
                param.requires_grad = True
            for param in self.motion_decoder.parameters():
                param.requires_grad = True
                
        elif phase == 'phase2':
            # 解冻 FlowFormer encoder 的后几层
            # 这里解冻 memory_encoder 的部分层
            for param in self.flowformer.memory_encoder.parameters():
                param.requires_grad = True
            # 解冻特征提取器的投影层
            for param in self.feature_extractor.feature_proj.parameters():
                param.requires_grad = True
            # 保持分割头可训练
            for param in self.slot_attention.parameters():
                param.requires_grad = True
            for param in self.motion_decoder.parameters():
                param.requires_grad = True
    
    def forward(self, image1, image2, output=None, flow_init=None):
        """
        前向传播
        
        Args:
            image1: [B, 3, H, W] uint8 [0, 255]
            image2: [B, 3, H, W] uint8 [0, 255]
            output: dict for storing intermediate results
            flow_init: optional initial flow
        
        Returns:
            results: dict containing:
                - 'flow_predictions': list of [B, 2, H, W] 多尺度光流预测
                - 'slots': [B, K, D] Slot 表示
                - 'masks': [B, K, H/4, W/4] 分割掩码
                - 'flow_reconstructed': [B, 2, H, W] 重建的光流
                - 'motion_params': [B, K, 6] 运动参数
        """
        if output is None:
            output = {}
        
        B, _, H, W = image1.shape
        
        # 归一化图像到 [-1, 1]
        img1_norm = 2 * (image1 / 255.0) - 1.0
        img2_norm = 2 * (image2 / 255.0) - 1.0
        
        # ========== FlowFormer 光流预测 (原任务) ==========
        flow_predictions = self.flowformer(img1_norm, img2_norm, output, flow_init)
        
        # ========== 运动分割分支 ==========
        # 1. 提取特征 (1/4 分辨率)
        features = self.feature_extractor(img1_norm, img2_norm)
        feat1 = features['img1_feat']  # [B, C, H/4, W/4]
        feat2 = features['img2_feat']
        
        # 2. 可以选择使用双帧特征的差异或拼接
        if self.cfg.motion_seg.use_frame_diff:
            feat_input = feat2 - feat1  # 运动特征
        else:
            feat_input = (feat1 + feat2) / 2  # 平均特征
        
        # 3. Slot Attention 生成分割
        slots, soft_masks, hard_masks = self.slot_attention(feat_input)
        
        # 4. Motion Decoder 重建光流
        flow_reconstructed, motion_params = self.motion_decoder(
            slots, hard_masks, target_size=(H, W)
        )
        
        # 存储结果
        results = {
            'flow_predictions': flow_predictions,
            'slots': slots,
            'soft_masks': soft_masks,
            'hard_masks': hard_masks,
            'flow_reconstructed': flow_reconstructed,
            'motion_params': motion_params
        }
        
        return results
    
    def inference(self, image1, image2):
        """
        推理模式：返回光流和分割
        """
        self.eval()
        with torch.no_grad():
            results = self.forward(image1, image2)
        
        # 取最终的光流预测
        flow_final = results['flow_predictions'][-1]
        
        # 掩码转换为硬分割 (argmax)
        masks_hard = results['hard_masks']
        masks_hard = F.interpolate(masks_hard, size=image1.shape[-2:],
                                  mode='bilinear', align_corners=False)
        masks_hard = masks_hard.argmax(dim=1)  # [B, H, W]
        
        return {
            'flow': flow_final,
            'segmentation': masks_hard,
            'slots': results['slots'],
            'soft_masks': results['soft_masks']
        }
    
    def load_flowformer_weights(self, checkpoint_path):
        """
        从预训练的 FlowFormer 加载权重
        """
        print(f"Loading FlowFormer weights from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        
        # 只加载 FlowFormer 部分的权重
        flowformer_dict = {}
        for k, v in state_dict.items():
            # 移除 'module.' 前缀 (如果有)
            if k.startswith('module.'):
                k = k[7:]
            flowformer_dict[k] = v
        
        # 加载到 FlowFormer 和 feature_extractor
        self.flowformer.load_state_dict(flowformer_dict, strict=False)
        
        # 复制 encoder 权重到 feature_extractor
        feat_encoder_dict = {}
        for k, v in flowformer_dict.items():
            if k.startswith('memory_encoder.feat_encoder.'):
                new_key = k.replace('memory_encoder.feat_encoder.', 'feat_encoder.')
                feat_encoder_dict[new_key] = v
            elif k.startswith('memory_encoder.channel_convertor.'):
                new_key = k.replace('memory_encoder.channel_convertor.', 'channel_convertor.')
                feat_encoder_dict[new_key] = v
        
        self.feature_extractor.load_state_dict(feat_encoder_dict, strict=False)
        print("FlowFormer weights loaded successfully!")


def build_flowformer_motion_seg(cfg):
    """
    构建联合模型的工厂函数
    """
    model = FlowFormerMotionSeg(cfg)
    return model
