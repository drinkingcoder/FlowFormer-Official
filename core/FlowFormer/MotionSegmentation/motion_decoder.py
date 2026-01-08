"""
Motion Decoder for Flow Field Reconstruction
从 Slot 表示中解码出每个物体的运动参数，并重建光流场
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class AffineMotionDecoder(nn.Module):
    """
    仿射运动解码器：每个 Slot 预测一个仿射变换矩阵
    用 6 参数仿射变换表示物体运动 (平移 + 旋转 + 缩放)
    """
    def __init__(self, slot_dim, hidden_dim=256):
        """
        Args:
            slot_dim: Slot 维度
            hidden_dim: MLP 隐藏层维度
        """
        super(AffineMotionDecoder, self).__init__()
        
        # MLP: Slot -> Affine parameters (6 params)
        self.motion_mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 6)  # [a, b, tx, c, d, ty]
        )
        
        # 初始化为恒等变换
        self.motion_mlp[-1].weight.data.zero_()
        self.motion_mlp[-1].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )
        
    def forward(self, slots, masks, height, width):
        """
        Args:
            slots: [B, K, D] Slot 表示
            masks: [B, K, H, W] 分割掩码
            height, width: 目标光流场分辨率
        
        Returns:
            flow: [B, 2, H, W] 重建的光流场
            motion_params: [B, K, 6] 每个 Slot 的仿射参数
        """
        B, K, D = slots.shape
        
        # 预测仿射参数
        motion_params = self.motion_mlp(slots)  # [B, K, 6]
        
        # 构建坐标网格 (归一化到 [-1, 1])
        device = slots.device
        y = torch.linspace(-1, 1, height, device=device)
        x = torch.linspace(-1, 1, width, device=device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([grid_x, grid_y], dim=0)  # [2, H, W]
        coords = coords.unsqueeze(0).expand(B, -1, -1, -1)  # [B, 2, H, W]
        
        # Upsample masks to target resolution if needed
        if masks.shape[-2:] != (height, width):
            masks = F.interpolate(masks, size=(height, width), 
                                mode='bilinear', align_corners=False)
        
        # Normalize masks (softmax over slots)
        masks = F.softmax(masks, dim=1)  # [B, K, H, W]
        
        # 为每个 Slot 计算光流场
        flow_per_slot = []
        for k in range(K):
            # 提取第 k 个 Slot 的仿射参数
            theta = motion_params[:, k, :].view(B, 2, 3)  # [B, 2, 3]
            
            # 应用仿射变换
            # 构建齐次坐标 [x, y, 1]
            ones = torch.ones(B, 1, height, width, device=device)
            coords_homo = torch.cat([coords, ones], dim=1)  # [B, 3, H, W]
            
            # 变换后的坐标
            coords_transformed = torch.einsum('boi,bihw->bohw', theta, coords_homo)
            
            # 光流 = 变换后坐标 - 原坐标
            flow_k = coords_transformed - coords[:, :2]  # [B, 2, H, W]
            
            # 反归一化到像素空间
            flow_k[:, 0] *= width / 2
            flow_k[:, 1] *= height / 2
            
            flow_per_slot.append(flow_k)
        
        # Stack all slot flows: [B, K, 2, H, W]
        flow_per_slot = torch.stack(flow_per_slot, dim=1)
        
        # 加权组合：使用 mask 作为权重
        masks_expanded = masks.unsqueeze(2)  # [B, K, 1, H, W]
        flow_reconstructed = (flow_per_slot * masks_expanded).sum(dim=1)  # [B, 2, H, W]
        
        return flow_reconstructed, motion_params


class ResidualMotionDecoder(nn.Module):
    """
    残差运动解码器：在仿射基础上添加像素级残差
    更灵活，能处理非刚体运动
    """
    def __init__(self, slot_dim, hidden_dim=128):
        super(ResidualMotionDecoder, self).__init__()
        
        # 仿射运动基础
        self.affine_decoder = AffineMotionDecoder(slot_dim, hidden_dim)
        
        # CNN-based residual flow predictor
        self.residual_net = nn.Sequential(
            nn.Conv2d(slot_dim + 2, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1)  # Output 2-channel residual flow
        )
        
        # 位置编码
        self.register_buffer('pos_grid', None)
        
    def _get_position_grid(self, height, width, device):
        """获取或创建位置网格"""
        if self.pos_grid is None or self.pos_grid.shape[-2:] != (height, width):
            y = torch.linspace(-1, 1, height, device=device)
            x = torch.linspace(-1, 1, width, device=device)
            grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
            pos_grid = torch.stack([grid_x, grid_y], dim=0)
            self.register_buffer('pos_grid', pos_grid)
        return self.pos_grid
        
    def forward(self, slots, masks, height, width):
        """
        Args:
            slots: [B, K, D] Slot 表示
            masks: [B, K, H, W] 分割掩码
            height, width: 目标分辨率
        
        Returns:
            flow: [B, 2, H, W] 重建的光流场 (仿射 + 残差)
            motion_params: [B, K, 6] 仿射参数
        """
        B, K, D = slots.shape
        device = slots.device
        
        # 1. 基础仿射运动
        flow_affine, motion_params = self.affine_decoder(slots, masks, height, width)
        
        # 2. 计算残差流
        # Upsample masks if needed
        if masks.shape[-2:] != (height, width):
            masks_resized = F.interpolate(masks, size=(height, width),
                                        mode='bilinear', align_corners=False)
        else:
            masks_resized = masks
        
        masks_norm = F.softmax(masks_resized, dim=1)
        
        # 每个 Slot 计算残差
        residual_flows = []
        pos_grid = self._get_position_grid(height, width, device)
        pos_grid = pos_grid.unsqueeze(0).expand(B, -1, -1, -1)
        
        for k in range(K):
            # Spatial broadcast slot
            slot_k = slots[:, k, :].view(B, D, 1, 1).expand(-1, -1, height, width)
            
            # Concatenate with position encoding
            decoder_input = torch.cat([slot_k, pos_grid], dim=1)
            
            # Predict residual
            residual_k = self.residual_net(decoder_input)  # [B, 2, H, W]
            residual_flows.append(residual_k)
        
        residual_flows = torch.stack(residual_flows, dim=1)  # [B, K, 2, H, W]
        
        # 加权组合残差
        masks_expanded = masks_norm.unsqueeze(2)  # [B, K, 1, H, W]
        residual_combined = (residual_flows * masks_expanded).sum(dim=1)  # [B, 2, H, W]
        
        # 最终光流 = 仿射 + 残差
        flow_final = flow_affine + residual_combined
        
        return flow_final, motion_params


class MotionDecoder(nn.Module):
    """
    运动解码器的统一接口
    """
    def __init__(self, cfg):
        super(MotionDecoder, self).__init__()
        self.cfg = cfg
        
        if cfg.motion_decoder_type == 'affine':
            self.decoder = AffineMotionDecoder(
                slot_dim=cfg.slot_dim,
                hidden_dim=cfg.motion_decoder_hidden
            )
        elif cfg.motion_decoder_type == 'residual':
            self.decoder = ResidualMotionDecoder(
                slot_dim=cfg.slot_dim,
                hidden_dim=cfg.motion_decoder_hidden
            )
        else:
            raise ValueError(f"Unknown motion decoder type: {cfg.motion_decoder_type}")
    
    def forward(self, slots, masks, target_size):
        """
        Args:
            slots: [B, K, D]
            masks: [B, K, H, W]
            target_size: (H, W) 目标分辨率
        
        Returns:
            flow: [B, 2, H, W]
            motion_params: [B, K, 6] or None
        """
        H, W = target_size
        return self.decoder(slots, masks, H, W)
