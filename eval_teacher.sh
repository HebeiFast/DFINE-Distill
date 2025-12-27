#!/bin/bash

# =============================================================================
# 教师模型性能评估脚本
# 功能：专门评估教师模型（VFM）的性能，不评估学生模型
#
# 使用方法：
#   ./eval_teacher.sh <实验名称> [配置文件路径] [检查点路径]
#
# 参数说明：
#   $1 - 实验名称（必填）
#   $2 - 配置文件路径（可选，默认使用实验名称对应的配置）
#   $3 - 检查点路径（可选，默认使用 outputs/<实验名称>/best_stg1.pth）
#
# 示例：
#   ./eval_teacher.sh rtdetrv4-l-sam2
#   ./eval_teacher.sh rtdetrv4-l-sam2 configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml
#   ./eval_teacher.sh rtdetrv4-l-sam2 configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml outputs/rtdetrv4-l-sam2/checkpoint0003.pth
# =============================================================================

# ----------------------- 参数解析 -----------------------
EXPERIMENT_NAME=${1:-""}
CONFIG_FILE=${2:-""}
CHECKPOINT_PATH=${3:-""}

# 检查必填参数
if [ -z "$EXPERIMENT_NAME" ]; then
    echo "错误：必须指定实验名称"
    echo "使用方法: ./eval_teacher.sh <实验名称> [配置文件] [检查点]"
    exit 1
fi

# 默认配置文件路径
if [ -z "$CONFIG_FILE" ]; then
    # 根据实验名称推断配置文件
    if [[ "$EXPERIMENT_NAME" == *"sam2"* ]]; then
        if [[ "$EXPERIMENT_NAME" == *"large"* ]]; then
            CONFIG_FILE="configs/rtv4/rtv4_hgnetv2_l_coco_sam2_large.yml"
        else
            CONFIG_FILE="configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml"
        fi
    else
        CONFIG_FILE="configs/rtv4/rtv4_hgnetv2_l_coco.yml"
    fi
fi

# 默认检查点路径
if [ -z "$CHECKPOINT_PATH" ]; then
    CHECKPOINT_PATH="outputs/$EXPERIMENT_NAME/best_stg1.pth"
fi

# 输出目录
OUTPUT_DIR="outputs/${EXPERIMENT_NAME}_teacher_eval"

# ----------------------- GPU 配置 -----------------------
GPU_IDS="0,1,2,3"
NUM_GPUS=4
MASTER_PORT=7778  # 使用不同的端口避免冲突

# ----------------------- 检查文件是否存在 -----------------------
# 检查配置文件
if [ ! -f "$CONFIG_FILE" ]; then
    echo "错误：配置文件不存在: $CONFIG_FILE"
    exit 1
fi

# 检查检查点文件
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "错误：检查点文件不存在: $CHECKPOINT_PATH"
    echo "请检查路径是否正确，或先训练模型"
    exit 1
fi

# 检查是否启用了教师模型
if ! grep -q "teacher_model:" "$CONFIG_FILE"; then
    echo "警告：配置文件中未检测到教师模型配置"
    echo "配置文件: $CONFIG_FILE"
    echo "请确认配置了 teacher_model 部分"
    exit 1
fi

# ----------------------- 创建输出目录 -----------------------
mkdir -p "$OUTPUT_DIR"
mkdir -p ./logs

# ----------------------- 教师模型评估函数 -----------------------
run_teacher_evaluation() {
    echo "=============================================="
    echo "🎯 教师模型性能评估"
    echo "实验名称: $EXPERIMENT_NAME"
    echo "输出目录: $OUTPUT_DIR"
    echo "配置文件: $CONFIG_FILE"
    echo "检查点: $CHECKPOINT_PATH"
    echo "使用 GPU: $GPU_IDS (共 $NUM_GPUS 块)"
    echo "评估模式: 仅教师模型"
    echo "=============================================="

    # 构建评估命令
    local cmd="CUDA_VISIBLE_DEVICES=$GPU_IDS python -m torch.distributed.run \
        --master_port=$MASTER_PORT \
        --nproc_per_node=$NUM_GPUS \
        train.py \
        -c \"$CONFIG_FILE\" \
        -r \"$CHECKPOINT_PATH\" \
        --test-only \
        --eval-teacher-only \
        --use-amp \
        --seed=0 \
        --output-dir \"$OUTPUT_DIR\""

    echo "执行命令: $cmd"

    # 执行评估
    eval "$cmd | tee \"./logs/log_${EXPERIMENT_NAME}_teacher_eval.txt\""

    echo ""
    echo "=============================================="
    echo "📊 评估结果已保存到: $OUTPUT_DIR"
    echo "📝 评估日志: ./logs/log_${EXPERIMENT_NAME}_teacher_eval.txt"
    echo "=============================================="
}

# ----------------------- 结果分析函数 -----------------------
analyze_results() {
    local log_file="./logs/log_${EXPERIMENT_NAME}_teacher_eval.txt"

    if [ ! -f "$log_file" ]; then
        echo "警告：未找到评估日志文件: $log_file"
        return
    fi

    echo ""
    echo "🔍 教师模型评估结果分析:"
    echo "----------------------------------------"

    # 提取关键指标
    echo "📈 主要指标:"

    # mAP@0.5:0.95
    map_5095=$(grep -o "Average Precision.*(AP)" "$log_file" | head -1 | grep -o "[0-9]\+\.[0-9]\+")
    if [ -n "$map_5095" ]; then
        echo "  • mAP@0.5:0.95: $map_5095"
    fi

    # mAP@0.5
    map_50=$(grep -o "Average Precision.*(AP) @[0-9\.]*" "$log_file" | grep "0.5" | head -1 | grep -o "[0-9]\+\.[0-9]\+")
    if [ -n "$map_50" ]; then
        echo "  • mAP@0.5: $map_50"
    fi

    # mAP@0.75
    map_75=$(grep -o "Average Precision.*(AP) @[0-9\.]*" "$log_file" | grep "0.75" | head -1 | grep -o "[0-9]\+\.[0-9]\+")
    if [ -n "$map_75" ]; then
        echo "  • mAP@0.75: $map_75"
    fi

    echo ""
    echo "📋 完整评估报告请查看: $log_file"
    echo "📁 COCO 评估详情请查看: $OUTPUT_DIR/"
}

# ----------------------- 主逻辑 -----------------------
echo "🚀 开始教师模型性能评估..."
echo "实验: $EXPERIMENT_NAME"
echo "配置: $CONFIG_FILE"
echo "检查点: $CHECKPOINT_PATH"

# 运行评估
run_teacher_evaluation

# 分析结果
analyze_results

echo ""
echo "✅ 教师模型评估完成！"
echo "💡 提示: 教师模型的性能反映了 VFM (如 SAM2/DINOv3) 的检测能力上限"
echo "   学生模型通过蒸馏向这个上限学习"
