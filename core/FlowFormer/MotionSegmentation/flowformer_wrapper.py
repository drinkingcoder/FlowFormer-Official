"""
FlowFormer Encoder Wrapper for Feature Extraction
提取 FlowFormer 的 1/4 分辨率特征图，用于 Slot Attention
"""
import torch
import torch.nn as nn
from ..encoders import twins_svt_large


class FlowFormerEncoderWrapper(nn.Module):
    """
    包装 FlowFormer 的特征编码器，提取多尺度特征
    主要提取 1/4 分辨率的特征图，语义信息强且显存可控
    """
    def __init__(self, cfg, pretrained=True):
        super(FlowFormerEncoderWrapper, self).__init__()
        self.cfg = cfg
        
        # 使用 FlowFormer 原生的 Twins-SVT-Large backbone
        if cfg.fnet == 'twins':
            self.feat_encoder = twins_svt_large(pretrained=pretrained)
        else:
            from .cnn import BasicEncoder
            self.feat_encoder = BasicEncoder(output_dim=256, norm_fn='instance')
        
        # Channel convertor (与原 FlowFormer 保持一致)
        self.channel_convertor = nn.Conv2d(
            cfg.encoder_latent_dim, 
            cfg.encoder_latent_dim, 
            1, padding=0, bias=False
        )
        
        # 用于适配 Slot Attention 的特征投影层
        self.feature_proj = nn.Sequential(
            nn.Conv2d(cfg.encoder_latent_dim, 512, 1),
            nn.GroupNorm(32, 512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, cfg.slot_feature_dim, 1)
        )
        
    def forward(self, img1, img2):
        """
        Args:
            img1: [B, 3, H, W] 归一化到 [-1, 1]
            img2: [B, 3, H, W] 归一化到 [-1, 1]
        
        Returns:
            features: dict with keys:
                - 'img1_feat': [B, D, H/4, W/4] 第一帧特征
                - 'img2_feat': [B, D, H/4, W/4] 第二帧特征
                - 'img1_raw': [B, C, H/4, W/4] 原始编码特征
                - 'img2_raw': [B, C, H/4, W/4] 原始编码特征
        """
        # 批量处理两帧图像
        imgs = torch.cat([img1, img2], dim=0)
        
        # 提取特征 (1/4 分辨率)
        feats_raw = self.feat_encoder(imgs)  # [2B, 256, H/4, W/4]
        feats_raw = self.channel_convertor(feats_raw)
        
        B = feats_raw.shape[0] // 2
        img1_raw = feats_raw[:B]
        img2_raw = feats_raw[B:]
        
        # 投影到适合 Slot Attention 的维度
        feats_proj = self.feature_proj(feats_raw)
        img1_feat = feats_proj[:B]
        img2_feat = feats_proj[B:]
        
        return {
            'img1_feat': img1_feat,
            'img2_feat': img2_feat,
            'img1_raw': img1_raw,
            'img2_raw': img2_raw
        }
    
    def extract_single_frame(self, img):
        """单帧特征提取（用于测试）"""
        feat_raw = self.feat_encoder(img)
        feat_raw = self.channel_convertor(feat_raw)
        feat_proj = self.feature_proj(feat_raw)
        return feat_proj, feat_raw
