"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import get_activation

from ..core import register

import logging
_logger = logging.getLogger(__name__)

__all__ = ['HybridEncoder']


class ConvNormLayer_fuse(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size-1)//2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            groups=g,
            padding=padding,
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)
        self.ch_in, self.ch_out, self.kernel_size, self.stride, self.g, self.padding, self.bias = \
            ch_in, ch_out, kernel_size, stride, g, padding, bias

    def forward(self, x):
        if hasattr(self, 'conv_bn_fused'):
            y = self.conv_bn_fused(x)
        else:
            y = self.norm(self.conv(x))
        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, 'conv_bn_fused'):
            self.conv_bn_fused = nn.Conv2d(
                self.ch_in,
                self.ch_out,
                self.kernel_size,
                self.stride,
                groups=self.g,
                padding=self.padding,
                bias=True)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv_bn_fused.weight.data = kernel
        self.conv_bn_fused.bias.data = bias
        self.__delattr__('conv')
        self.__delattr__('norm')

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor()

        return kernel3x3, bias3x3

    def _fuse_bn_tensor(self):
        kernel = self.conv.weight
        running_mean = self.norm.running_mean
        running_var = self.norm.running_var
        gamma = self.norm.weight
        beta = self.norm.bias
        eps = self.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size-1)//2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            groups=g,
            padding=padding,
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


# TODO, add activation for cv1 following YOLOv10
# self.cv1 = Conv(c1, c2, 1, 1)
# self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)
class SCDown(nn.Module):
    def __init__(self, c1, c2, k, s, act=None):
        super().__init__()
        self.cv1 = ConvNormLayer_fuse(c1, c2, 1, 1)
        self.cv2 = ConvNormLayer_fuse(c2, c2, k, s, c2)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class VGGBlock(nn.Module):
    def __init__(self, ch_in, ch_out, act='relu'):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)

        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        self.__delattr__('conv1')
        self.__delattr__('conv2')

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)

        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class CSPLayer(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_blocks=3,
                 expansion=1.0,
                 bias=False,
                 act="silu",
                 bottletype=VGGBlock):
        super(CSPLayer, self).__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvNormLayer_fuse(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.conv2 = ConvNormLayer_fuse(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(*[
            bottletype(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer_fuse(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        x_2 = self.conv2(x)
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        return self.conv3(x_1 + x_2)

class RepNCSPELAN4(nn.Module):
    # csp-elan
    def __init__(self, c1, c2, c3, c4, n=3,
                 bias=False,
                 act="silu"):
        super().__init__()
        self.c = c3//2
        self.cv1 = ConvNormLayer_fuse(c1, c3, 1, 1, bias=bias, act=act)
        self.cv2 = nn.Sequential(CSPLayer(c3//2, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock), ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act))
        self.cv3 = nn.Sequential(CSPLayer(c4, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock), ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act))
        self.cv4 = ConvNormLayer_fuse(c3+(2*c4), c2, 1, 1, bias=bias, act=act)

    def forward_chunk(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


# transformer
class TransformerEncoderLayer(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 normalize_before=False):
        super().__init__()
        self.normalize_before = normalize_before

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

        if self.norm is not None:
            output = self.norm(output)

        return output


@register()
class HybridEncoder(nn.Module):
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 distill_teacher_dim=0,
                 cross_modal_teacher_dim=768,
                 # ========== DINOv3 多尺度 Teacher 配置 ==========
                 # 从 DINOv3 的 S32 特征上采样生成 S8/S16，构建完全独立的 Teacher 分支
                 dinov3_multi_scale: bool = True,  # 启用 DINOv3 多尺度
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides
        self.distill_teacher_dim = distill_teacher_dim
        self.cross_modal_teacher_dim = cross_modal_teacher_dim
        
        # DINOv3 多尺度 Teacher 配置
        self.dinov3_multi_scale = dinov3_multi_scale

        assert len(use_encoder_idx) > 0, "use_encoder_idx must specify at least one encoder output"
        # target AIFI output F5 for distillation
        self.encoder_idx_for_distillation = use_encoder_idx[-1]

        # channel projection
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))

            self.input_proj.append(proj)

        # encoder transformer
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act
            )

        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])

        # feature_projector
        self.feature_projector = None
        if self.distill_teacher_dim > 0:
            self.feature_projector = nn.Sequential(
                    nn.Linear(hidden_dim, self.distill_teacher_dim),
                    # nn.GELU(),
                )
        
        # ========== DINOv3 多尺度 Cross-Modal Teacher 模块 ==========
        # 设计原则: 
        #   1. Teacher分支必须**完全独立于Student**，不与Student特征融合
        #   2. 从 DINOv3 的 S32 特征上采样生成 S8/S16，构建完全独立的 Teacher 分支
        #   3. 上采样后添加可学习卷积层细化特征
        if self.cross_modal_teacher_dim > 0:
            _logger.info(f"[HybridEncoder] DINOv3 Teacher enabled. Input dim: {cross_modal_teacher_dim}")
            _logger.info(f"[HybridEncoder] Multi-scale mode: {dinov3_multi_scale}")
            
            # DINOv3 特征投影: teacher_dim -> hidden_dim (用于 S32)
            self.teacher_feature_proj = nn.Sequential(OrderedDict([
                ('conv', nn.Conv2d(cross_modal_teacher_dim, hidden_dim, 1, bias=False)),
                ('norm', nn.BatchNorm2d(hidden_dim))
            ]))
            
            # DINOv3 S32 特征的 Transformer Encoder（与 AIFI 结构一致）
            teacher_encoder_layer = TransformerEncoderLayer(
                hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=enc_act
            )
            self.teacher_encoder = TransformerEncoder(teacher_encoder_layer, num_encoder_layers)
            
            # ========== 多尺度上采样模块 (S32 -> S16 -> S8) ==========
            # 注意：S8/S16 只使用卷积细化，不使用 Transformer Encoder
            # 原因：S8 分辨率太高 (如 80x80)，Transformer attention 显存消耗过大
            # DINOv3 的语义信息已经在 S32 通过 Transformer 提取，S8/S16 只需卷积恢复空间细节
            if self.dinov3_multi_scale:
                _logger.info("[HybridEncoder] Building DINOv3 multi-scale upsample modules (Conv only, no Transformer)")
                
                # S32 -> S16: 2x 上采样 + 卷积细化
                self.teacher_upsample_s16 = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.SiLU(inplace=True),
                )
                
                # S16 -> S8: 2x 上采样 + 卷积细化
                self.teacher_upsample_s8 = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.SiLU(inplace=True),
                )

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            # TODO, add activation for those lateral convs
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act)) \
                if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2, round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act) \
                if version == 'dfine' else CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def _fpn_pan_forward(self, proj_feats):
        """
        执行 FPN (Top-Down) 和 PAN (Bottom-Up) 特征融合。
        
        抽取为独立方法，以便原始特征和增强特征都能复用。
        
        Args:
            proj_feats: List[Tensor]，各尺度的投影特征 [S8, S16, S32]
        
        Returns:
            outs: List[Tensor]，FPN/PAN 融合后的多尺度特征
        """
        # FPN: Top-down fusion (S32 -> S16 -> S8)
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')
            inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.concat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)

        # PAN: Bottom-up fusion (S8 -> S16 -> S32)
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height], dim=1))
            outs.append(out)
        
        return outs

    def _process_dinov3_multi_scale(self, proj_feats, teacher_s32):
        """从 DINOv3 S32 特征生成多尺度 Teacher 特征
        
        **设计原则**:
            Teacher分支必须**完全独立于Student**！
            从 DINOv3 的 S32 特征逐级上采样生成 S16 和 S8，
            构建完全独立的 Teacher 分支。
        
        处理流程 (仅使用卷积，无 Transformer):
            S32 (DINOv3 Transformer 编码后)
             ↓ 2x上采样 + 卷积细化
            S16
             ↓ 2x上采样 + 卷积细化
            S8
        
        注意：S8/S16 不使用 Transformer Encoder，原因：
            1. S8 分辨率太高 (如 80x80=6400 tokens)，attention 显存消耗巨大
            2. DINOv3 的语义信息已经在 S32 通过 Transformer 充分提取
            3. S8/S16 主要负责恢复空间细节，卷积足够
        
        Args:
            proj_feats: List[Tensor]，学生特征 [S8, S16, S32]（仅用于获取目标空间尺寸）
            teacher_s32: Tensor，DINOv3 编码后的 S32 特征 [B, C, H32, W32]
        
        Returns:
            cross_modal_proj_feats: List[Tensor]，[teacher_s8, teacher_s16, teacher_s32]
        """
        # 获取各尺度的目标空间尺寸
        target_h_s8, target_w_s8 = proj_feats[0].shape[2:]
        target_h_s16, target_w_s16 = proj_feats[1].shape[2:]
        target_h_s32, target_w_s32 = proj_feats[2].shape[2:]
        
        # ========== S32: 已经处理好 ==========
        # Resize to exact target size if needed
        if teacher_s32.shape[2:] != (target_h_s32, target_w_s32):
            teacher_s32 = F.interpolate(
                teacher_s32, size=(target_h_s32, target_w_s32),
                mode='bilinear', align_corners=False
            )
        
        # ========== S16: S32 上采样 + 卷积细化 ==========
        teacher_s16 = self.teacher_upsample_s16(teacher_s32)
        # Resize to exact target size if needed
        if teacher_s16.shape[2:] != (target_h_s16, target_w_s16):
            teacher_s16 = F.interpolate(
                teacher_s16, size=(target_h_s16, target_w_s16),
                mode='bilinear', align_corners=False
            )
        
        # ========== S8: S16 上采样 + 卷积细化 ==========
        teacher_s8 = self.teacher_upsample_s8(teacher_s16)
        # Resize to exact target size if needed
        if teacher_s8.shape[2:] != (target_h_s8, target_w_s8):
            teacher_s8 = F.interpolate(
                teacher_s8, size=(target_h_s8, target_w_s8),
                mode='bilinear', align_corners=False
            )
        
        # 返回完全独立的 Teacher 多尺度特征
        return [teacher_s8, teacher_s16, teacher_s32]

    def forward(self, feats, teacher_features=None, force_cross_modal=False):
        """
        HybridEncoder 前向传播。
        
        **关键设计原则**:
            Teacher分支(cross_modal)必须**完全独立于Student**！
            VFM特征生成完全独立的多尺度特征，不与Student融合。
            这保证了蒸馏目标的纯净性。
        
        设计:
            1. Student流程: backbone -> input_proj -> AIFI -> FPN/PAN -> outs
            2. Teacher流程 (训练时或force_cross_modal=True):
               DINOv3 特征 -> 投影 -> S32 Encoder -> 上采样生成 S16/S8
               -> 完全独立的 [S8, S16, S32] -> FPN/PAN -> cross_modal_outs
        
        Args:
            feats: List[Tensor]，backbone 输出的多尺度特征
            teacher_features: DINOv3 特征 Tensor[B, C_t, H, W]
            force_cross_modal: 强制生成 cross_modal_outs（用于评估时）
        
        Returns:
            训练时或force_cross_modal: (outs, distill_student_output, cross_modal_outs)
                - outs: Student 分支的 FPN/PAN 输出
                - distill_student_output: 用于 Cosine Loss 蒸馏
                - cross_modal_outs: Teacher 分支的 FPN/PAN 输出（纯 VFM 特征）
            推理时: outs
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        distill_student_output = None

        # ========== AIFI Encoder ==========
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

                memory: torch.Tensor = self.encoder[i](src_flatten, src_mask=None, pos_embed=pos_embed)

                # Reshape back to [B, C, H, W] for subsequent FPN/PAN layers
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

                # Apply feature projector to F5 for Cosine Loss distillation
                if self.training and self.feature_projector is not None and enc_ind == self.encoder_idx_for_distillation:
                    distill_student_output = self.feature_projector(proj_feats[enc_ind].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        # ========== Cross-Modal 分支 (训练时或评估Teacher时) ==========
        cross_modal_outs = None
        need_cross_modal = (self.training or force_cross_modal) and teacher_features is not None
        if need_cross_modal and self.cross_modal_teacher_dim > 0:
            # ===== DINOv3 Teacher =====
            inject_idx = self.encoder_idx_for_distillation  # = 2, 对应 S32
            target_h, target_w = proj_feats[inject_idx].shape[2:]
            
            # Step 1: 投影 DINOv3 特征
            teacher_proj = self.teacher_feature_proj(teacher_features)
            
            # Step 2: Resize 到 S32 尺度
            teacher_resized = F.interpolate(
                teacher_proj,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
            
            # Step 3: Flatten + 位置编码 + Transformer Encoder
            teacher_flat = teacher_resized.flatten(2).permute(0, 2, 1)
            pos_embed = self.build_2d_sincos_position_embedding(
                target_w, target_h, self.hidden_dim, self.pe_temperature
            ).to(teacher_flat.device, dtype=teacher_flat.dtype)
            teacher_encoded = self.teacher_encoder(teacher_flat, src_mask=None, pos_embed=pos_embed)
            teacher_s32 = teacher_encoded.permute(0, 2, 1).reshape(
                -1, self.hidden_dim, target_h, target_w
            ).contiguous()
            
            # Step 4: 构建 Cross-Modal 多尺度特征
            if self.dinov3_multi_scale:
                # ===== 多尺度模式: 从 S32 上采样生成 S16/S8 =====
                # Teacher分支完全独立于Student
                cross_modal_proj_feats = self._process_dinov3_multi_scale(proj_feats, teacher_s32)
            else:
                # ===== 单尺度模式: 仅替换 S32，S8/S16 保留 Student 特征 =====
                cross_modal_proj_feats = list(proj_feats)
                cross_modal_proj_feats[inject_idx] = teacher_s32
            
            # Step 5: Cross-Modal 特征经过 FPN/PAN
            cross_modal_outs = self._fpn_pan_forward(cross_modal_proj_feats)

        # ========== 原始特征经过 FPN/PAN ==========
        outs = self._fpn_pan_forward(proj_feats)

        # ========== 返回结果 ==========
        if self.training or force_cross_modal:
            # 训练时或评估Teacher时返回: (原始outs, cosine_loss用特征, cross_modal增强outs)
            return outs, distill_student_output, cross_modal_outs
        return outs
