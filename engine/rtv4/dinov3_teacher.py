"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.

DINOv3 Teacher 模型，支持 LoRA 微调
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..core import register
import logging
from torchvision.transforms import v2 as transforms
from typing import Optional, Set

_logger = logging.getLogger(__name__)


@register()
class DINOv3TeacherModel(nn.Module):
    """DINOv3 教师模型
    
    支持两种模式：
    1. 冻结模式（默认）：所有参数冻结，仅提取特征
    2. LoRA 微调模式：使用 LoRA 对 Attention 层进行参数高效微调
    
    Args:
        dinov3_repo_path: DINOv3 本地仓库路径
        dinov3_weights_path: DINOv3 预训练权重路径
        dinov3_model_type: DINOv3 模型类型
        patch_size: patch 大小
        mean: 图像归一化均值
        std: 图像归一化标准差
        use_lora: 是否使用 LoRA 微调
        lora_rank: LoRA 秩
        lora_alpha: LoRA 缩放因子
        lora_dropout: LoRA dropout
        lora_target_modules: LoRA 目标模块名称
    """
    
    def __init__(self,
                 dinov3_repo_path: str,
                 dinov3_weights_path: str,
                 dinov3_model_type: str = "dinov3_vitb16",
                 patch_size: int = 16,
                 mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225),
                 use_lora: bool = False,
                 lora_rank: int = 8,
                 lora_alpha: float = 16.0,
                 lora_dropout: float = 0.0,
                 lora_target_modules: Optional[Set[str]] = None):
        super().__init__()
        self.dinov3_repo_path = dinov3_repo_path
        self.dinov3_weights_path = dinov3_weights_path
        self.patch_size = patch_size
        self.use_lora = use_lora

        _logger.info(f"[Teacher Model] Attempting to load DINOv3 teacher via torch.hub.load...")
        _logger.info(f"[Teacher Model] DINOv3 repo path: {dinov3_repo_path}")
        _logger.info(f"[Teacher Model] DINOv3 weights path: {dinov3_weights_path}")

        try:
            self.model = torch.hub.load(
                dinov3_repo_path,
                dinov3_model_type,
                source='local',
                weights=dinov3_weights_path
            )
            
            # 冻结所有原始参数
            for param in self.model.parameters():
                param.requires_grad = False

            _logger.info(f"[Teacher Model] Successfully loaded DINOv3 teacher from local repo and weights.")
            self.teacher_feature_dim = self.model.embed_dim

        except Exception as e:
            _logger.error(f"[Teacher Model] Failed to load DINOv3: {e}")
            raise

        # 如果启用 LoRA，应用 LoRA 到模型
        if use_lora:
            self._apply_lora(
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_modules=lora_target_modules or {'qkv', 'proj'}
            )
            # LoRA 模式下需要 eval 但保留梯度
            self.model.eval()
        else:
            # 纯冻结模式
            self.model.eval()

        self.normalize_transform = transforms.Normalize(mean=mean, std=std)
        self.avgpool_2x2 = nn.AvgPool2d(kernel_size=2, stride=2)

        _logger.info(f"[Teacher Model] DINOv3 initialized. Feature dimension: {self.teacher_feature_dim}.")
        _logger.info(f"[Teacher Model] LoRA enabled: {use_lora}")
        if use_lora:
            _logger.info(f"[Teacher Model] LoRA config: rank={lora_rank}, alpha={lora_alpha}, dropout={lora_dropout}")
        _logger.info(
            f"[Teacher Model] Teacher model is configured to output features at a resolution that is 2x2 of the student's highest-level features after 2x downsampling.")
    
    def _apply_lora(self, rank: int, alpha: float, dropout: float, target_modules: Set[str]):
        """将 LoRA 应用到 DINOv3 模型
        
        Args:
            rank: LoRA 秩
            alpha: LoRA 缩放因子
            dropout: LoRA dropout
            target_modules: 目标模块名称集合
        """
        from .lora import apply_lora_to_model, print_trainable_parameters, set_lora_trainable
        
        _logger.info(f"[Teacher Model] Applying LoRA to DINOv3...")
        _logger.info(f"[Teacher Model] Target modules: {target_modules}")
        
        # 应用 LoRA
        self.model = apply_lora_to_model(
            model=self.model,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            target_modules=target_modules,
        )
        
        # 确保只有 LoRA 参数可训练
        set_lora_trainable(self.model, trainable=True)
        
        # 打印可训练参数信息
        print_trainable_parameters(self.model)
    
    def get_lora_parameters(self):
        """获取 LoRA 参数，用于优化器
        
        Returns:
            LoRA 参数列表
        """
        if not self.use_lora:
            return []
        
        from .lora import get_lora_parameters
        return get_lora_parameters(self.model)

    def forward(self, images: torch.Tensor):
        """前向传播
        
        根据是否启用 LoRA 决定是否保留梯度：
        - LoRA 模式：保留梯度，用于微调
        - 冻结模式：不计算梯度
        
        Args:
            images: 输入图像 [B, C, H, W]
            
        Returns:
            特征图 [B, C_teacher, H_patches, W_patches]
        """
        processed_images = self.avgpool_2x2(self.normalize_transform(images))

        if self.use_lora:
            # LoRA 模式：保留梯度用于微调
            teacher_feature_map = self._forward_with_grad(processed_images)
        else:
            # 冻结模式：不计算梯度
            with torch.no_grad():
                teacher_feature_map = self._forward_with_grad(processed_images)
                teacher_feature_map = teacher_feature_map.detach()
        
        return teacher_feature_map
    
    def _forward_with_grad(self, processed_images: torch.Tensor) -> torch.Tensor:
        """带梯度的前向传播核心逻辑
        
        Args:
            processed_images: 预处理后的图像
            
        Returns:
            特征图
        """
        dinov3_output_dict = self.model(processed_images, is_training=True, masks=None)
        patch_tokens = dinov3_output_dict["x_norm_patchtokens"]

        if patch_tokens.dim() != 3:
            _logger.error(
                f"[Teacher Model] Expected 3D patch tokens, but got {patch_tokens.dim()}D tensor. Shape: {patch_tokens.shape}")
            raise ValueError("DINOv3 model's output 'x_norm_patchtokens' is not in expected 3D format.")

        B, N_patches, C_teacher = patch_tokens.shape

        H_patches_out = W_patches_out = int(N_patches ** 0.5)
        if H_patches_out * W_patches_out != N_patches:
            _logger.error(
            f"[Teacher Model] Number of patches {N_patches} is not a perfect square for spatial reshape. Input image size: {processed_images.shape[2:]}. Patch size: {self.patch_size}.")
            raise ValueError(
                f"Number of patches {N_patches} is not a perfect square, cannot reshape to HxW. Check DINOv3 model output or input image size vs patch_size.")

        teacher_feature_map = patch_tokens.permute(0, 2, 1).reshape(B, C_teacher, H_patches_out, W_patches_out)

        return teacher_feature_map
