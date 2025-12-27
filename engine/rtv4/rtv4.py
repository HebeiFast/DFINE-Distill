"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
"""

import torch.nn as nn
from ..core import register


__all__ = ['RTv4', ]


@register()
class RTv4(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, \
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder

    def forward(self, x, targets=None, teacher_encoder_output=None, eval_teacher=False):
        """
        RTv4 前向传播。
        
        设计:
            训练时或eval_teacher=True时，encoder 返回 3 个值:
              - x_fpn_features: 原始 FPN/PAN 特征
              - student_distill_output: 用于 Cosine Loss 蒸馏的 S32 特征
              - cross_modal_features: VFM 增强后经过 FPN/PAN 的特征
            
            cross_modal_features 传给 decoder，用于 Cross-Modal Teacher 分支
        
        Args:
            x: 输入图像
            targets: 训练目标
            teacher_encoder_output: VFM 特征 [B, C, H, W] 或 Dict[str, Tensor]
            eval_teacher: 评估时是否同时评估 Teacher 分支
        
        Returns:
            outputs dict，如果 eval_teacher=True，还包含 'teacher_pred_boxes' 和 'teacher_pred_logits'
        """
        x_backbone = self.backbone(x)  # [S3, S4, S5] features from backbone

        # 训练时或评估teacher时传入 teacher_encoder_output 以便 encoder 生成 cross_modal 特征
        need_cross_modal = (self.training or eval_teacher) and teacher_encoder_output is not None
        
        if need_cross_modal:
            # force_cross_modal=True 使 encoder 在 eval 模式下也生成 cross_modal 特征
            encoder_output = self.encoder(
                x_backbone, 
                teacher_features=teacher_encoder_output,
                force_cross_modal=not self.training  # eval模式下需要强制
            )
        else:
            encoder_output = self.encoder(x_backbone)

        # 解析 encoder 输出
        # 需要cross_modal时: (fpn_features, student_distill_output, cross_modal_features)
        # 推理时: fpn_features (list)
        student_distill_output = None
        cross_modal_features = None
        
        if isinstance(encoder_output, tuple):
            if len(encoder_output) == 3:
                x_fpn_features, student_distill_output, cross_modal_features = encoder_output
            elif len(encoder_output) == 2:
                x_fpn_features, student_distill_output = encoder_output
            else:
                x_fpn_features = encoder_output[0]
        else:
            x_fpn_features = encoder_output

        # Decoder 使用原始 FPN 特征，cross_modal_features 用于 Cross-Modal 分支
        x_decoder_out = self.decoder(
            x_fpn_features,
            targets,
            teacher_encoder_output=teacher_encoder_output,
            cross_modal_features=cross_modal_features,
            eval_teacher=eval_teacher,  # 新增：评估时也输出 Teacher 结果
        )

        # 添加用于 Cosine Loss 的特征
        if self.training and student_distill_output is not None and teacher_encoder_output is not None:
            x_decoder_out['student_distill_output'] = student_distill_output
            x_decoder_out['teacher_encoder_output'] = teacher_encoder_output

        return x_decoder_out

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
