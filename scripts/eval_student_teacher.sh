#!/bin/bash
# 评估 Student 和 Teacher 模型脚本
#
# 使用方法:
#   单卡评估:
#     bash scripts/eval_student_teacher.sh configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml checkpoint.pth
#
#   多卡评估 (4 GPU):
#     CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_student_teacher.sh configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml checkpoint.pth 4
#
#   仅评估 Student:
#     bash scripts/eval_student_teacher.sh configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml checkpoint.pth 1 --no-teacher

CONFIG=$1
CHECKPOINT=$2
NUM_GPUS=${3:-1}
EXTRA_ARGS="${@:4}"

# 检查参数
if [ -z "$CONFIG" ] || [ -z "$CHECKPOINT" ]; then
    echo "Usage: bash scripts/eval_student_teacher.sh <config> <checkpoint> [num_gpus] [--no-teacher]"
    echo ""
    echo "Examples:"
    echo "  bash scripts/eval_student_teacher.sh configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml outputs/checkpoint.pth"
    echo "  bash scripts/eval_student_teacher.sh configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml outputs/checkpoint.pth 4"
    exit 1
fi

# 检查是否需要评估 Teacher
EVAL_TEACHER="--eval-teacher"
if [[ "$EXTRA_ARGS" == *"--no-teacher"* ]]; then
    EVAL_TEACHER=""
    EXTRA_ARGS="${EXTRA_ARGS//--no-teacher/}"
fi

# 获取脚本所在目录的父目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "============================================"
echo "RT-DETRv4 Evaluation"
echo "============================================"
echo "Config:     $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Num GPUs:   $NUM_GPUS"
if [ -n "$EVAL_TEACHER" ]; then
    echo "Mode:       Evaluate Student + Teacher"
else
    echo "Mode:       Evaluate Student Only"
fi
echo "============================================"

if [ "$NUM_GPUS" -gt 1 ]; then
    # 多卡评估
    torchrun --nproc_per_node=$NUM_GPUS --master_port 8888 eval.py \
        -c "$CONFIG" \
        -r "$CHECKPOINT" \
        $EVAL_TEACHER \
        $EXTRA_ARGS
else
    # 单卡评估
    python eval.py \
        -c "$CONFIG" \
        -r "$CHECKPOINT" \
        $EVAL_TEACHER \
        $EXTRA_ARGS
fi

echo ""
echo "Evaluation completed!"

