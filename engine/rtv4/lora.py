"""
LoRA (Low-Rank Adaptation) 模块 - 基于 Microsoft 官方实现
用于对 DINOv3 等大型预训练模型进行参数高效微调

参考: https://github.com/microsoft/LoRA

设计说明:
    LoRA 通过在原始权重旁边添加低秩分解矩阵来实现微调：
    output = W @ x + (B @ A) @ x * scaling
    
    其中 A: [r, in_features], B: [out_features, r]
    scaling = alpha / r
    r << min(in_features, out_features)
    
    这样只需训练 A 和 B，大大减少可训练参数量。
    
主要功能:
    1. 权重合并 (merge_weights): 推理时可将 LoRA 合并到原始权重，零开销推理
    2. train() 模式切换: 自动处理权重的合并与拆分
    3. 支持 Linear 和 Conv2d 层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List, Set, Dict, Any
import logging

_logger = logging.getLogger(__name__)


class LoRALayer:
    """LoRA 层基类 (Mixin)
    
    提供 LoRA 的核心属性和状态管理。
    """
    
    def __init__(
        self,
        r: int,  # LoRA rank
        lora_alpha: int,  # scaling factor
        lora_dropout: float,
        merge_weights: bool,  # 是否在 eval 时合并权重
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        
        # Dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        
        # 合并状态
        self.merged = False
        self.merge_weights = merge_weights


class Linear(nn.Linear, LoRALayer):
    """带 LoRA 的 Linear 层 - 继承自 nn.Linear
    
    直接继承 nn.Linear，完全兼容原始接口。
    
    Args:
        in_features: 输入特征维度
        out_features: 输出特征维度
        r: LoRA 秩 (r=0 表示不使用 LoRA)
        lora_alpha: LoRA 缩放因子
        lora_dropout: Dropout 概率
        fan_in_fan_out: 如果原始层权重是 (fan_in, fan_out) 格式则设为 True
        merge_weights: 是否在 eval 模式合并权重
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, 
                          lora_dropout=lora_dropout, merge_weights=merge_weights)
        
        self.fan_in_fan_out = fan_in_fan_out
        
        # LoRA 参数
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            # 冻结原始权重
            self.weight.requires_grad = False
        
        self.reset_parameters()
        
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)
    
    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # A 使用 Kaiming 初始化，B 使用零初始化
            # 这样初始时 LoRA 输出为零，不影响原始模型
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
    
    def train(self, mode: bool = True):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        
        nn.Linear.train(self, mode)
        
        if mode:
            # 进入训练模式：拆分权重
            if self.merge_weights and self.merged:
                if self.r > 0:
                    self.weight.data -= T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = False
        else:
            # 进入 eval 模式：合并权重
            if self.merge_weights and not self.merged:
                if self.r > 0:
                    self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        
        if self.r > 0 and not self.merged:
            # LoRA 未合并：分别计算原始输出和 LoRA 增量
            result = F.linear(x, T(self.weight), bias=self.bias)
            result += (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
            return result
        else:
            # LoRA 已合并或 r=0：直接使用合并后的权重
            return F.linear(x, T(self.weight), bias=self.bias)


class LoRALinear(nn.Module):
    """LoRA Linear 包装器 - 用于替换现有 Linear 层
    
    封装原始 nn.Linear 层，添加 LoRA 增量。
    原始权重保持冻结，只训练 LoRA 参数。
    
    与官方 Linear 类不同，这个类用于 **替换** 已有的 Linear 层。
    
    Args:
        original_linear: 原始的 nn.Linear 层
        r: LoRA 秩
        lora_alpha: LoRA 缩放因子
        lora_dropout: LoRA dropout
        merge_weights: 是否在 eval 时合并权重
    """
    
    def __init__(
        self,
        original_linear: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        merge_weights: bool = True,
    ):
        super().__init__()
        self.original_linear = original_linear
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.merge_weights = merge_weights
        self.merged = False
        
        in_features = original_linear.in_features
        out_features = original_linear.out_features
        
        # 冻结原始权重
        for param in self.original_linear.parameters():
            param.requires_grad = False
        
        # LoRA 参数
        if r > 0:
            self.lora_A = nn.Parameter(
                original_linear.weight.new_zeros((r, in_features))
            )
            self.lora_B = nn.Parameter(
                original_linear.weight.new_zeros((out_features, r))
            )
            # Dropout
            self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()
            
            # 初始化
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
    
    # ========== 属性代理：保持与 nn.Linear 的接口兼容 ==========
    
    @property
    def in_features(self) -> int:
        return self.original_linear.in_features
    
    @property
    def out_features(self) -> int:
        return self.original_linear.out_features
    
    @property
    def weight(self) -> torch.Tensor:
        return self.original_linear.weight
    
    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.original_linear.bias
    
    def train(self, mode: bool = True):
        super().train(mode)
        
        if mode:
            # 训练模式：拆分权重
            if self.merge_weights and self.merged:
                if self.r > 0:
                    self.original_linear.weight.data -= (self.lora_B @ self.lora_A) * self.scaling
                self.merged = False
        else:
            # Eval 模式：合并权重
            if self.merge_weights and not self.merged:
                if self.r > 0:
                    self.original_linear.weight.data += (self.lora_B @ self.lora_A) * self.scaling
                self.merged = True
        return self
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.r > 0 and not self.merged:
            # 分别计算原始输出和 LoRA 增量
            result = self.original_linear(x)
            result += (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
            return result
        else:
            return self.original_linear(x)
    
    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, r={self.r}, alpha={self.lora_alpha}'


class Conv2d(nn.Module, LoRALayer):
    """带 LoRA 的 Conv2d 层
    
    对卷积层应用 LoRA 低秩分解。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小 (必须是 int)
        r: LoRA 秩
        lora_alpha: LoRA 缩放因子
        lora_dropout: Dropout 概率
        merge_weights: 是否在 eval 时合并权重
        **kwargs: 其他 Conv2d 参数
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        merge_weights: bool = True,
        **kwargs
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, 
                          lora_dropout=lora_dropout, merge_weights=merge_weights)
        
        assert isinstance(kernel_size, int), "LoRA Conv2d only supports square kernels"
        
        if r > 0:
            self.lora_A = nn.Parameter(
                self.conv.weight.new_zeros((r * kernel_size, in_channels * kernel_size))
            )
            self.lora_B = nn.Parameter(
                self.conv.weight.new_zeros((out_channels // self.conv.groups * kernel_size, r * kernel_size))
            )
            # 冻结原始权重
            self.conv.weight.requires_grad = False
        
        self.reset_parameters()
        self.merged = False
    
    def reset_parameters(self):
        self.conv.reset_parameters()
        if hasattr(self, 'lora_A'):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
    
    def train(self, mode: bool = True):
        super().train(mode)
        
        if mode:
            if self.merge_weights and self.merged:
                if self.r > 0:
                    self.conv.weight.data -= (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                if self.r > 0:
                    self.conv.weight.data += (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
                self.merged = True
        return self
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.r > 0 and not self.merged:
            return self.conv._conv_forward(
                x,
                self.conv.weight + (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling,
                self.conv.bias
            )
        return self.conv(x)


class LoRAConv2d(nn.Module):
    """LoRA Conv2d 包装器 - 用于替换现有 Conv2d 层
    
    Args:
        original_conv: 原始的 nn.Conv2d 层
        r: LoRA 秩
        lora_alpha: LoRA 缩放因子
        lora_dropout: LoRA dropout
        merge_weights: 是否在 eval 时合并权重
    """
    
    def __init__(
        self,
        original_conv: nn.Conv2d,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        merge_weights: bool = True,
    ):
        super().__init__()
        self.original_conv = original_conv
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.merge_weights = merge_weights
        self.merged = False
        
        # 冻结原始权重
        for param in self.original_conv.parameters():
            param.requires_grad = False
        
        kernel_size = original_conv.kernel_size[0]
        in_channels = original_conv.in_channels
        out_channels = original_conv.out_channels
        
        if r > 0:
            self.lora_A = nn.Parameter(
                original_conv.weight.new_zeros((r * kernel_size, in_channels * kernel_size))
            )
            self.lora_B = nn.Parameter(
                original_conv.weight.new_zeros((out_channels // original_conv.groups * kernel_size, r * kernel_size))
            )
            self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()
            
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
    
    # 属性代理
    @property
    def in_channels(self) -> int:
        return self.original_conv.in_channels
    
    @property
    def out_channels(self) -> int:
        return self.original_conv.out_channels
    
    @property
    def weight(self) -> torch.Tensor:
        return self.original_conv.weight
    
    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.original_conv.bias
    
    def train(self, mode: bool = True):
        super().train(mode)
        
        if mode:
            if self.merge_weights and self.merged:
                if self.r > 0:
                    self.original_conv.weight.data -= (self.lora_B @ self.lora_A).view(
                        self.original_conv.weight.shape) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                if self.r > 0:
                    self.original_conv.weight.data += (self.lora_B @ self.lora_A).view(
                        self.original_conv.weight.shape) * self.scaling
                self.merged = True
        return self
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.r > 0 and not self.merged:
            return self.original_conv._conv_forward(
                x,
                self.original_conv.weight + (self.lora_B @ self.lora_A).view(
                    self.original_conv.weight.shape) * self.scaling,
                self.original_conv.bias
            )
        return self.original_conv(x)


def apply_lora_to_model(
    model: nn.Module,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_modules: Optional[Set[str]] = None,
    merge_weights: bool = True,
) -> nn.Module:
    """将 LoRA 应用到模型的指定模块
    
    遍历模型，将匹配的 Linear 层替换为 LoRALinear。
    
    Args:
        model: 要应用 LoRA 的模型
        rank: LoRA 秩
        alpha: LoRA 缩放因子
        dropout: LoRA dropout
        target_modules: 目标模块名称集合，如 {'qkv', 'proj'}
                       如果为 None，则应用到所有 Linear 层
        merge_weights: 是否在 eval 时合并权重
    
    Returns:
        应用 LoRA 后的模型
    """
    if target_modules is None:
        target_modules = {'qkv', 'proj', 'q_proj', 'k_proj', 'v_proj', 'out_proj'}
    
    lora_count = 0
    total_lora_params = 0
    
    def replace_with_lora(parent_module: nn.Module, name: str, module: nn.Module):
        """递归替换模块"""
        nonlocal lora_count, total_lora_params
        
        if isinstance(module, nn.Linear):
            # 检查是否是目标模块
            should_apply = any(target in name for target in target_modules)
            if should_apply:
                lora_linear = LoRALinear(
                    original_linear=module,
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                    merge_weights=merge_weights,
                )
                setattr(parent_module, name.split('.')[-1], lora_linear)
                lora_count += 1
                # 计算 LoRA 参数量
                total_lora_params += rank * module.in_features + module.out_features * rank
                return True
        return False
    
    # 遍历所有模块
    for name, module in list(model.named_modules()):
        if '.' in name:
            parent_name = '.'.join(name.split('.')[:-1])
            parent_module = model.get_submodule(parent_name)
        else:
            parent_module = model
            
        replace_with_lora(parent_module, name, module)
    
    _logger.info(f"[LoRA] Applied LoRA to {lora_count} layers")
    _logger.info(f"[LoRA] Total LoRA parameters: {total_lora_params:,} ({total_lora_params / 1e6:.2f}M)")
    _logger.info(f"[LoRA] Config: rank={rank}, alpha={alpha}, dropout={dropout}, merge_weights={merge_weights}")
    
    return model


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    """获取模型中所有 LoRA 参数
    
    Args:
        model: 包含 LoRA 的模型
        
    Returns:
        LoRA 参数列表
    """
    lora_params = []
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            lora_params.append(param)
    return lora_params


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """获取模型的 LoRA 权重
    
    Args:
        model: 包含 LoRA 的模型
        
    Returns:
        LoRA 权重字典
    """
    lora_state = {}
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            lora_state[name] = param.data.clone()
    return lora_state


def set_lora_trainable(model: nn.Module, trainable: bool = True):
    """设置 LoRA 参数是否可训练
    
    冻结所有非 LoRA 参数，只让 LoRA 参数可训练。
    
    Args:
        model: 包含 LoRA 的模型
        trainable: 是否可训练
    """
    lora_param_count = 0
    frozen_param_count = 0
    
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            param.requires_grad = trainable
            lora_param_count += 1
        else:
            param.requires_grad = False
            frozen_param_count += 1
    
    _logger.info(f"[LoRA] Set {lora_param_count} LoRA params trainable={trainable}, "
                f"froze {frozen_param_count} other params")


def mark_only_lora_as_trainable(model: nn.Module, bias: str = 'none'):
    """标记只有 LoRA 参数可训练
    
    Args:
        model: 模型
        bias: 偏置处理方式 ('none', 'all', 'lora_only')
    """
    for n, p in model.named_parameters():
        if 'lora_' not in n:
            p.requires_grad = False
    
    if bias == 'none':
        return
    elif bias == 'all':
        for n, p in model.named_parameters():
            if 'bias' in n:
                p.requires_grad = True
    elif bias == 'lora_only':
        for m in model.modules():
            if isinstance(m, (LoRALinear, LoRAConv2d)) and hasattr(m, 'bias') and m.bias is not None:
                m.bias.requires_grad = True


def merge_lora_weights(model: nn.Module):
    """合并所有 LoRA 权重到原始权重
    
    用于推理前将 LoRA 权重合并，实现零开销推理。
    """
    for module in model.modules():
        if isinstance(module, (LoRALinear, LoRAConv2d)):
            if not module.merged:
                module.eval()  # 触发权重合并


def unmerge_lora_weights(model: nn.Module):
    """拆分 LoRA 权重
    
    用于继续训练时恢复 LoRA 参数。
    """
    for module in model.modules():
        if isinstance(module, (LoRALinear, LoRAConv2d)):
            if module.merged:
                module.train()  # 触发权重拆分


def print_trainable_parameters(model: nn.Module):
    """打印模型的可训练参数信息"""
    trainable_params = 0
    all_params = 0
    lora_params = 0
    
    for name, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            if 'lora_' in name:
                lora_params += param.numel()
    
    _logger.info(
        f"[LoRA] Trainable params: {trainable_params:,} || "
        f"All params: {all_params:,} || "
        f"Trainable%: {100 * trainable_params / all_params:.4f}%"
    )
    _logger.info(f"[LoRA] Pure LoRA params: {lora_params:,} ({lora_params / 1e6:.2f}M)")


def save_lora_weights(model: nn.Module, save_path: str):
    """保存 LoRA 权重
    
    Args:
        model: 包含 LoRA 的模型
        save_path: 保存路径
    """
    lora_state = get_lora_state_dict(model)
    torch.save(lora_state, save_path)
    _logger.info(f"[LoRA] Saved {len(lora_state)} LoRA tensors to {save_path}")


def load_lora_weights(model: nn.Module, load_path: str, strict: bool = True):
    """加载 LoRA 权重
    
    Args:
        model: 包含 LoRA 的模型
        load_path: 权重路径
        strict: 是否严格匹配
    """
    lora_state = torch.load(load_path, map_location='cpu')
    
    model_state = model.state_dict()
    loaded_keys = []
    
    for key, value in lora_state.items():
        if key in model_state:
            model_state[key] = value
            loaded_keys.append(key)
        elif strict:
            raise KeyError(f"LoRA key {key} not found in model")
    
    model.load_state_dict(model_state, strict=False)
    _logger.info(f"[LoRA] Loaded {len(loaded_keys)} LoRA tensors from {load_path}")
