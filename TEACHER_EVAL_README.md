# 教师模型评估工具

## 概述

`eval_teacher.sh` 脚本专门用于评估教师模型（VFM）的性能，不评估学生模型。这有助于：

- 了解教师模型的检测能力上限
- 评估不同 VFM 模型（如 DINOv3、SAM2）的性能
- 分析蒸馏效果（学生模型 vs 教师模型）

## 使用方法

### 基本用法

```bash
# 使用默认配置和检查点
./eval_teacher.sh <实验名称>

# 指定配置文件和检查点
./eval_teacher.sh <实验名称> <配置文件> <检查点路径>
```

### 示例

```bash
# 评估 DINOv3 教师模型
./eval_teacher.sh rtdetrv4-l

# 评估 SAM2 教师模型
./eval_teacher.sh rtdetrv4-l-sam2

# 自定义配置和检查点
./eval_teacher.sh rtdetrv4-l-sam2 configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml outputs/rtdetrv4-l-sam2/checkpoint0003.pth
```

## 功能特性

### 🔍 智能配置检测

脚本会根据实验名称自动推断配置文件：
- 包含 `sam2` → 使用 SAM2 配置
- 包含 `large` → 使用 SAM2 Large 配置
- 其他 → 使用 DINOv3 配置

### 📋 完整性检查

运行前会检查：
- ✅ 实验名称是否提供
- ✅ 配置文件是否存在
- ✅ 检查点文件是否存在
- ✅ 配置文件中是否启用了教师模型

### 📊 结果分析

评估完成后自动分析关键指标：
- mAP@0.5:0.95
- mAP@0.5
- mAP@0.75

## 输出文件

```
outputs/<实验名称>_teacher_eval/     # 评估结果目录
logs/log_<实验名称>_teacher_eval.txt  # 详细日志
```

## 技术实现

### 评估模式

使用 `--eval-teacher-only` 参数，专门评估教师模型：

```python
# 只计算教师输出，不计算学生输出
outputs = model(samples, eval_teacher=True)
teacher_results = postprocessor({
    'pred_boxes': outputs['pred_boxes_teacher'],
    'pred_logits': outputs['pred_logits_teacher']
}, orig_target_sizes)
```

### 教师模型类型

支持的教师模型：

| 模型 | 配置 | 通道数 | 描述 |
|------|------|--------|------|
| DINOv3 | `rtv4_hgnetv2_l_coco.yml` | 768 | 单尺度 ViT 特征 |
| SAM2 Base+ | `rtv4_hgnetv2_l_coco_sam2.yml` | S8:224, S16:448, S32:896 | 多尺度 Hiera 特征 |
| SAM2 Large | `rtv4_hgnetv2_l_coco_sam2_large.yml` | S8:288, S16:576, S32:1152 | 大型多尺度 Hiera 特征 |

## 与训练时评估的区别

| 评估模式 | 学生模型 | 教师模型 | 用途 |
|----------|----------|----------|------|
| 训练时评估 | ✅ | ✅ | 监控训练进度 |
| `eval_teacher.sh` | ❌ | ✅ | 分析教师能力上限 |

## 注意事项

1. **依赖环境**：确保已安装所有必要的依赖（torch, torchvision, etc.）
2. **GPU 资源**：默认使用 4 块 GPU，可在脚本中修改
3. **检查点**：确保检查点文件与配置文件匹配
4. **输出目录**：评估结果会保存在独立目录中，不会覆盖训练结果

## 故障排除

### 常见错误

**错误：检查点文件不存在**
```
错误：检查点文件不存在: outputs/xxx/best_stg1.pth
请检查路径是否正确，或先训练模型
```
**解决**：确保模型已训练完成，或手动指定检查点路径

**错误：配置文件中未检测到教师模型配置**
```
警告：配置文件中未检测到教师模型配置
请确认配置了 teacher_model 部分
```
**解决**：检查配置文件中是否包含 `teacher_model:` 部分

### 调试模式

如果遇到问题，可以查看详细日志：
```bash
tail -f logs/log_<实验名称>_teacher_eval.txt
```
