"""
Motion Segmentation 配置文件
基于 FlowFormer 的联合光流估计和运动分割
"""
from yacs.config import CfgNode as CN
from .default import get_cfg as get_default_cfg

def get_cfg():
    cfg = get_default_cfg()
    
    # 覆盖基础配置
    cfg.name = 'motion_segmentation'
    cfg.suffix = 'motion_seg'
    cfg.batch_size = 6  # 根据显存调整
    cfg.image_size = [368, 496]
    
    # ========== Motion Segmentation 配置 ==========
    cfg.motion_seg = CN()
    
    # --- Slot Attention 参数 ---
    cfg.motion_seg.num_slots = 5  # K=5 个物体/区域
    cfg.motion_seg.slot_dim = 128  # Slot 维度
    cfg.motion_seg.slot_feature_dim = 256  # 输入特征维度
    cfg.motion_seg.slot_iterations = 3  # 注意力迭代次数
    cfg.motion_seg.slot_output_size = [92, 124]  # H/4, W/4
    cfg.motion_seg.slot_decoder_hidden = 128
    
    # --- Motion Decoder 参数 ---
    cfg.motion_seg.motion_decoder_type = 'residual'  # 'affine' or 'residual'
    cfg.motion_seg.motion_decoder_hidden = 256
    
    # --- 特征提取策略 ---
    cfg.motion_seg.use_frame_diff = True  # True: 使用运动特征 (feat2-feat1), False: 平均特征
    
    # --- 损失函数权重 ---
    cfg.motion_seg.weight_flow = 1.0  # 光流监督损失权重
    cfg.motion_seg.weight_recon = 0.5  # 光流重建损失权重
    cfg.motion_seg.weight_mask_reg = 0.1  # 掩码正则化权重
    cfg.motion_seg.weight_consistency = 0.05  # 运动一致性权重
    
    # --- 正则化参数 ---
    cfg.motion_seg.recon_loss_type = 'smooth_l1'  # 'l1', 'l2', 'smooth_l1'
    cfg.motion_seg.entropy_weight = 0.01
    cfg.motion_seg.area_weight = 0.01
    cfg.motion_seg.smooth_weight = 0.1
    
    # --- 训练阶段控制 ---
    # Phase 1: 冻结 backbone，只训练分割头
    cfg.motion_seg.enable_phase1 = True
    cfg.motion_seg.phase1_epochs = 10
    cfg.motion_seg.phase1_steps = 50000
    
    cfg.motion_seg.trainer_phase1 = CN()
    cfg.motion_seg.trainer_phase1.scheduler = 'OneCycleLR'
    cfg.motion_seg.trainer_phase1.optimizer = 'adamw'
    cfg.motion_seg.trainer_phase1.canonical_lr = 1e-4
    cfg.motion_seg.trainer_phase1.adamw_decay = 1e-4
    cfg.motion_seg.trainer_phase1.clip = 1.0
    cfg.motion_seg.trainer_phase1.num_steps = 50000
    cfg.motion_seg.trainer_phase1.epsilon = 1e-8
    cfg.motion_seg.trainer_phase1.anneal_strategy = 'linear'
    
    # Phase 2: 联合微调
    cfg.motion_seg.enable_phase2 = True
    cfg.motion_seg.phase2_epochs = 20
    cfg.motion_seg.phase2_steps = 100000
    
    cfg.motion_seg.trainer_phase2 = CN()
    cfg.motion_seg.trainer_phase2.scheduler = 'OneCycleLR'
    cfg.motion_seg.trainer_phase2.optimizer = 'adamw'
    cfg.motion_seg.trainer_phase2.canonical_lr = 5e-5  # 更小的学习率
    cfg.motion_seg.trainer_phase2.adamw_decay = 1e-4
    cfg.motion_seg.trainer_phase2.clip = 1.0
    cfg.motion_seg.trainer_phase2.num_steps = 100000
    cfg.motion_seg.trainer_phase2.epsilon = 1e-8
    cfg.motion_seg.trainer_phase2.anneal_strategy = 'linear'
    
    # --- 推理参数 ---
    cfg.motion_seg.motion_threshold = 2.0  # 像素，用于区分前景/背景
    
    return cfg
