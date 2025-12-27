"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
SwanLab Writer: 一个兼容 TensorBoard SummaryWriter 接口的 SwanLab 包装类

该模块只在主进程（rank 0）上执行 SwanLab 初始化和日志记录，
避免分布式训练中多进程重复记录导致的冲突。
"""

import swanlab
from typing import Optional, Union
import torch

from .dist_utils import is_main_process


class SwanLabWriter:
    """
    SwanLab 日志记录器，兼容 TensorBoard SummaryWriter 接口
    
    该类提供了与 torch.utils.tensorboard.SummaryWriter 类似的接口，
    但实际使用 SwanLab 进行日志记录。
    
    注意：该类只在主进程（rank 0）上执行实际的日志记录操作，
    非主进程的调用会被静默跳过，确保分布式训练时不会产生冲突。
    
    属性:
        _initialized: bool - 是否已初始化
        _step: int - 当前步数
        _is_main_process: bool - 是否为主进程
    """
    
    def __init__(self, log_dir: Optional[str] = None, project: Optional[str] = None, 
                 experiment_name: Optional[str] = None, config = None):
        """
        初始化 SwanLab Writer
        
        只有在主进程（rank 0）上才会真正初始化 SwanLab，
        其他进程的初始化操作会被静默跳过。
        
        参数:
            log_dir: 日志目录（保留兼容性，实际不使用）
            project: SwanLab 项目名称
            experiment_name: SwanLab 实验名称
            config: 配置对象或字典，将自动提取可序列化的配置信息记录到 SwanLab
        """
        self._initialized = False
        self._step = 0
        self._is_main_process = is_main_process()
        
        # 只在主进程上初始化 SwanLab
        if not self._is_main_process:
            return
        
        try:
            init_kwargs = {}
            if project:
                init_kwargs['project'] = project
            if experiment_name:
                init_kwargs['experiment_name'] = experiment_name
            
            # 自动提取配置信息
            if config is not None:
                config_dict = self._extract_config(config)
                if config_dict:
                    init_kwargs['config'] = config_dict
            
            swanlab.init(**init_kwargs)
            self._initialized = True
            print("SwanLab 在主进程上初始化成功")
        except Exception as e:
            print(f"警告: SwanLab 初始化失败: {e}")
            self._initialized = False
    
    def _extract_config(self, config) -> dict:
        """
        从配置对象中提取可序列化的配置信息
        
        参数:
            config: 配置对象或字典
            
        返回:
            包含可序列化配置信息的字典
        """
        config_dict = {}
        
        # 如果已经是字典，直接返回
        if isinstance(config, dict):
            return config
        
        # 从对象中提取属性
        # 定义需要排除的属性（私有属性和复杂对象）
        exclude_prefixes = ('_', '__')
        
        # 使用 __dict__ 而不是 dir() 避免触发属性访问器导致的递归
        try:
            # 优先使用 __dict__ 获取实例属性
            if hasattr(config, '__dict__'):
                for attr_name, attr_value in config.__dict__.items():
                    # 跳过私有属性
                    if attr_name.startswith(exclude_prefixes):
                        continue
                    
                    try:
                        # 只保留基本类型：int, float, str, bool
                        if isinstance(attr_value, (int, float, str, bool)):
                            config_dict[attr_name] = attr_value
                        elif attr_value is None:
                            # None 值也可以记录
                            config_dict[attr_name] = None
                        elif isinstance(attr_value, (list, tuple)):
                            # 只保留小的列表/元组，且元素为基本类型
                            if len(attr_value) < 100 and all(isinstance(item, (int, float, str, bool, type(None))) for item in attr_value):
                                config_dict[attr_name] = list(attr_value)
                        elif isinstance(attr_value, dict):
                            # 只保留小的字典，且值为基本类型
                            if len(attr_value) < 100:
                                try:
                                    # 尝试序列化检查
                                    if all(isinstance(v, (int, float, str, bool, type(None))) for v in attr_value.values()):
                                        config_dict[attr_name] = attr_value
                                except:
                                    pass
                    except Exception:
                        # 跳过无法访问的属性
                        continue
        except Exception as e:
            print(f"警告: 提取配置信息时出错: {e}")
        
        return config_dict
    
    def add_scalar(self, tag: str, scalar_value: Union[float, torch.Tensor], 
                   global_step: Optional[int] = None):
        """
        记录标量值（仅在主进程上执行）
        
        参数:
            tag: 标签名称（指标名称）
            scalar_value: 标量值（可以是 float 或 torch.Tensor）
            global_step: 全局步数（如果为 None，使用内部步数）
        """
        # 非主进程或未初始化时直接返回
        if not self._is_main_process or not self._initialized:
            return
        
        try:
            # 转换标量值为 float
            if isinstance(scalar_value, torch.Tensor):
                scalar_value = scalar_value.item()
            
            # 确定步数
            step = global_step if global_step is not None else self._step
            
            # 记录到 SwanLab
            swanlab.log({tag: scalar_value}, step=step)
        except Exception as e:
            print(f"警告: 记录标量 {tag} 失败: {e}")
    
    def add_text(self, tag: str, text_string: str, global_step: Optional[int] = None):
        """
        记录文本（占位方法，SwanLab 不支持通过 log 记录文本）
        
        注意：SwanLab 的 log() 方法只接受数值类型的指标数据。
        如果需要记录文本信息，请使用 swanlab.init() 的 config 参数。
        
        参数:
            tag: 标签名称
            text_string: 文本内容
            global_step: 全局步数（如果为 None，使用内部步数）
        """
        if not self._initialized:
            return
        
        # SwanLab 不支持通过 log() 记录文本，静默跳过
        pass
    
    def add_image(self, tag: str, img_tensor: torch.Tensor, 
                  global_step: Optional[int] = None, **kwargs):
        """
        记录图像（占位方法，SwanLab 可能需要额外配置）
        
        参数:
            tag: 标签名称
            img_tensor: 图像张量
            global_step: 全局步数
            **kwargs: 其他参数
        """
        if not self._initialized:
            return
        
        try:
            step = global_step if global_step is not None else self._step
            # 注意: SwanLab 的图像记录可能需要特殊处理
            # 这里先记录为文本说明
            swanlab.log({f"{tag}_image": f"Image logged at step {step}"}, step=step)
        except Exception as e:
            print(f"警告: 记录图像 {tag} 失败: {e}")
    
    def add_histogram(self, tag: str, values: torch.Tensor, 
                      global_step: Optional[int] = None, **kwargs):
        """
        记录直方图（占位方法）
        
        参数:
            tag: 标签名称
            values: 值张量
            global_step: 全局步数
            **kwargs: 其他参数
        """
        if not self._initialized:
            return
        
        try:
            step = global_step if global_step is not None else self._step
            # 记录统计信息
            if isinstance(values, torch.Tensor):
                mean_val = values.mean().item()
                std_val = values.std().item()
                swanlab.log({
                    f"{tag}_mean": mean_val,
                    f"{tag}_std": std_val
                }, step=step)
        except Exception as e:
            print(f"警告: 记录直方图 {tag} 失败: {e}")
    
    def close(self):
        """
        关闭日志记录器
        """
        if self._initialized:
            try:
                swanlab.finish()
            except Exception as e:
                print(f"警告: 关闭 SwanLab 失败: {e}")
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()
