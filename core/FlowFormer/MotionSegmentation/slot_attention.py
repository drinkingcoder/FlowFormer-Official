"""
Slot Attention for Unsupervised Object Discovery
基于 "Object-Centric Learning with Slot Attention" (NeurIPS 2020)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class SlotAttention(nn.Module):
    """
    Slot Attention 机制：将特征图映射到固定数量的 Slot 表示
    每个 Slot 代表一个潜在的物体或区域
    """
    def __init__(self, num_slots, slot_dim, feature_dim, num_iterations=3, eps=1e-8):
        """
        Args:
            num_slots: Slot 数量 (K)，建议 3-7 个
            slot_dim: 每个 Slot 的维度
            feature_dim: 输入特征的维度
            num_iterations: 迭代精炼次数
            eps: 数值稳定性参数
        """
        super(SlotAttention, self).__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.num_iterations = num_iterations
        self.eps = eps
        
        # Slot 初始化参数 (可学习)
        self.slots_mu = nn.Parameter(torch.randn(1, 1, slot_dim))
        self.slots_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
        nn.init.xavier_uniform_(self.slots_mu)
        
        # Layer Normalization
        self.norm_inputs = nn.LayerNorm(feature_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)
        
        # Linear projections for attention
        self.project_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.project_k = nn.Linear(feature_dim, slot_dim, bias=False)
        self.project_v = nn.Linear(feature_dim, slot_dim, bias=False)
        
        # Slot update MLP
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, slot_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(slot_dim * 2, slot_dim)
        )
        
        # Attention scale
        self.scale = slot_dim ** -0.5
        
    def forward(self, features):
        """
        Args:
            features: [B, C, H, W] 输入特征图
        
        Returns:
            slots: [B, K, D] K 个 Slot 表示
            attn_masks: [B, K, H, W] 软分割掩码 (注意力权重)
        """
        B, C, H, W = features.shape
        N = H * W
        
        # Flatten spatial dimensions: [B, N, C]
        features = rearrange(features, 'b c h w -> b (h w) c')
        features = self.norm_inputs(features)
        
        # 初始化 Slots (从高斯分布采样)
        mu = self.slots_mu.expand(B, self.num_slots, -1)
        sigma = self.slots_log_sigma.exp().expand(B, self.num_slots, -1)
        slots = mu + sigma * torch.randn_like(mu)
        
        # Iterative refinement
        for _ in range(self.num_iterations):
            slots_prev = slots
            slots = self.norm_slots(slots)
            
            # Attention mechanism
            q = self.project_q(slots)  # [B, K, D]
            k = self.project_k(features)  # [B, N, D]
            v = self.project_v(features)  # [B, N, D]
            
            # Compute attention weights
            attn_logits = torch.einsum('bkd,bnd->bkn', q, k) * self.scale  # [B, K, N]
            attn = F.softmax(attn_logits, dim=1)  # Softmax over slots
            
            # Normalize attention weights (prevent collapse)
            attn = attn / (attn.sum(dim=-1, keepdim=True) + self.eps)
            
            # Weighted mean
            updates = torch.einsum('bkn,bnd->bkd', attn, v)  # [B, K, D]
            
            # Update slots with residual MLP
            slots = slots_prev + self.mlp(self.norm_mlp(updates))
        
        # Reshape attention masks to spatial dimensions
        attn_masks = rearrange(attn, 'b k (h w) -> b k h w', h=H, w=W)
        
        return slots, attn_masks


class SpatialBroadcastDecoder(nn.Module):
    """
    将 Slot 表示解码为高分辨率掩码
    使用 Spatial Broadcast + CNN 的方式
    """
    def __init__(self, slot_dim, output_size, hidden_dim=128):
        """
        Args:
            slot_dim: Slot 维度
            output_size: (H, W) 输出分辨率
            hidden_dim: 隐藏层维度
        """
        super(SpatialBroadcastDecoder, self).__init__()
        self.output_size = output_size
        self.slot_dim = slot_dim
        
        # Position encoding grid
        self.register_buffer('pos_grid', self._build_position_grid(output_size))
        
        # Decoder network
        self.decoder = nn.Sequential(
            nn.Conv2d(slot_dim + 2, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, 1)  # Output single-channel mask logits
        )
        
    def _build_position_grid(self, output_size):
        """构建归一化的位置编码网格 [-1, 1]"""
        H, W = output_size
        y = torch.linspace(-1, 1, H)
        x = torch.linspace(-1, 1, W)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        pos_grid = torch.stack([grid_x, grid_y], dim=0)  # [2, H, W]
        return pos_grid
        
    def forward(self, slots):
        """
        Args:
            slots: [B, K, D] Slot 表示
        
        Returns:
            masks: [B, K, H, W] 解码后的掩码 logits
        """
        B, K, D = slots.shape
        H, W = self.output_size
        
        # Spatial broadcast: [B, K, D] -> [B*K, D, H, W]
        slots = slots.view(B * K, D, 1, 1).expand(-1, -1, H, W)
        
        # Concatenate position encoding
        pos_grid = self.pos_grid.unsqueeze(0).expand(B * K, -1, -1, -1)
        decoder_input = torch.cat([slots, pos_grid], dim=1)
        
        # Decode to masks
        mask_logits = self.decoder(decoder_input)  # [B*K, 1, H, W]
        mask_logits = mask_logits.view(B, K, H, W)
        
        return mask_logits
    
    
class SlotAttentionModule(nn.Module):
    """
    完整的 Slot Attention 模块，包括注意力和解码器
    """
    def __init__(self, cfg):
        super(SlotAttentionModule, self).__init__()
        self.cfg = cfg
        
        self.slot_attention = SlotAttention(
            num_slots=cfg.num_slots,
            slot_dim=cfg.slot_dim,
            feature_dim=cfg.slot_feature_dim,
            num_iterations=cfg.slot_iterations
        )
        
        self.decoder = SpatialBroadcastDecoder(
            slot_dim=cfg.slot_dim,
            output_size=cfg.slot_output_size,  # (H/4, W/4)
            hidden_dim=cfg.slot_decoder_hidden
        )
        
    def forward(self, features):
        """
        Args:
            features: [B, C, H, W] 来自 FlowFormer encoder 的特征
        
        Returns:
            slots: [B, K, D] Slot 表示
            soft_masks: [B, K, H, W] 软分割掩码 (注意力权重)
            hard_masks: [B, K, H, W] 解码后的硬掩码 logits
        """
        # Slot attention
        slots, soft_masks = self.slot_attention(features)
        
        # Decode to high-resolution masks
        hard_masks = self.decoder(slots)
        
        return slots, soft_masks, hard_masks
