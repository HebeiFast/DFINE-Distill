#!/bin/bash

# =============================================================================
# 脚本说明：
#   用于训练或测试目标检测模型的统一脚本
#
# ✨ 新增功能：
#   - 自动检查 resume：训练时自动查找并使用最新的检查点继续训练
#   - 教师评估：如果配置文件中启用了教师模型，训练过程中会同时评估学生和教师的性能
#
# 使用方法：
#   训练模式: ./run.sh train <实验名称> [配置文件路径]
#   测试模式: ./run.sh test <实验名称> [配置文件路径] [检查点文件路径]
#
# 参数说明：
#   $1 - 运行模式：train（训练）或 test（测试）
#   $2 - 实验名称（用于创建输出目录和日志文件名）
#   $3 - 配置文件路径（可选，默认: configs/rtv4/rtv4_hgnetv2_l_coco.yml）
#   $4 - 检查点路径（仅测试模式，可选，默认: outputs/<实验名称>/best.pth）
#
# 检查点查找顺序（训练时的自动 resume）：
#   1. outputs/<实验名称>/last.pth
#   2. outputs/<实验名称>/checkpoint*.pth (最新的)
#   3. outputs/<实验名称>/best*.pth (最新的)
# =============================================================================

# ----------------------- 参数解析 -----------------------
MODE=${1:-"train"}
OUT_NAME=${2:-"default_run"}
CONFIG_FILE=${3:-"configs/rtv4/rtv4_hgnetv2_l_coco.yml"}

# 拼接完整的输出路径
OUT_DIR="outputs/$OUT_NAME"

# ----------------------- GPU 配置 -----------------------
# 可根据实际情况修改使用的 GPU 编号和数量
GPU_IDS="0,1,2,3"
NUM_GPUS=4
MASTER_PORT=7777

# ----------------------- 自动检查 Resume 功能 -----------------------
# 功能：检查输出目录中是否有可用的检查点文件
# 输入：输出目录路径
# 输出：如果找到检查点，返回检查点路径；否则返回空
check_resume_checkpoint() {
    local out_dir="$1"

    # 检查顺序：last.pth -> checkpoint_*.pth -> best_*.pth
    # 优先使用最新的检查点

    # 1. 检查 last.pth
    if [ -f "$out_dir/last.pth" ]; then
        echo "$out_dir/last.pth"
        return 0
    fi

    # 2. 查找最新的 checkpoint 文件
    local latest_checkpoint=$(find "$out_dir" -name "checkpoint*.pth" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
    if [ -n "$latest_checkpoint" ]; then
        echo "$latest_checkpoint"
        return 0
    fi

    # 3. 查找最新的 best 文件
    local latest_best=$(find "$out_dir" -name "best*.pth" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
    if [ -n "$latest_best" ]; then
        echo "$latest_best"
        return 0
    fi

    # 没有找到检查点
    echo ""
}

# ----------------------- 检查是否启用教师模型 -----------------------
# 功能：检查配置文件中是否配置了教师模型
# 输入：配置文件路径
# 输出：如果启用教师模型，返回 true；否则返回 false
check_teacher_enabled() {
    local config_file="$1"

    # 检查配置文件中是否包含 teacher_model 配置
    if grep -q "teacher_model:" "$config_file" 2>/dev/null; then
        echo "true"
    else
        echo "false"
    fi
}

# ----------------------- 训练函数 -----------------------
# 功能：启动分布式训练任务，支持自动 resume 和教师评估
# 输入：无（使用全局变量）
# 输出：训练日志和模型检查点
run_train() {
    echo "=============================================="
    echo "正在启动训练..."
    echo "输出目录: $OUT_DIR"
    echo "配置文件: $CONFIG_FILE"
    echo "使用 GPU: $GPU_IDS (共 $NUM_GPUS 块)"
    echo "=============================================="

    # 创建日志目录（如果不存在）
    mkdir -p ./logs

    # 检查是否启用教师模型
    local teacher_enabled=$(check_teacher_enabled "$CONFIG_FILE")
    if [ "$teacher_enabled" = "true" ]; then
        echo "✓ 教师模型已启用 - 将在评估时同时计算学生和教师性能"
    else
        echo "ℹ 未配置教师模型 - 仅训练学生模型"
    fi

    # 检查是否可以 resume
    local resume_checkpoint=$(check_resume_checkpoint "$OUT_DIR")
    local resume_cmd=""

    if [ -n "$resume_checkpoint" ]; then
        echo "✓ 发现检查点文件: $resume_checkpoint"
        echo "  将从该检查点继续训练"
        resume_cmd="-r \"$resume_checkpoint\""
    else
        echo "ℹ 未发现检查点文件，将从头开始训练"
    fi

    # 构建完整的训练命令
    local cmd="CUDA_VISIBLE_DEVICES=$GPU_IDS python -m torch.distributed.run \
        --master_port=$MASTER_PORT \
        --nproc_per_node=$NUM_GPUS \
        train.py \
        -c \"$CONFIG_FILE\" \
        --use-amp \
        --seed=0 \
        --output-dir \"$OUT_DIR\""

    # 添加 resume 参数（如果有）
    if [ -n "$resume_cmd" ]; then
        cmd="$cmd $resume_cmd"
    fi

    # 执行训练命令
    echo "执行命令: $cmd"
    eval "$cmd | tee \"./logs/log_${OUT_NAME}_train.txt\""
}

# ----------------------- 测试函数 -----------------------
# 功能：对已训练的模型进行评估测试
# 输入：检查点文件路径（通过 $CHECKPOINT 变量）
# 输出：测试结果日志
# 注意：测试模式下禁用 SwanLab 日志记录
run_test() {
    # 默认使用最佳检查点，也可通过第4个参数指定
    CHECKPOINT=${4:-"$OUT_DIR/best_stg1.pth"}
    
    # 检查检查点文件是否存在
    if [ ! -f "$CHECKPOINT" ]; then
        echo "错误：检查点文件不存在: $CHECKPOINT"
        echo "请确保模型已训练完成，或手动指定检查点路径"
        exit 1
    fi
    
    echo "=============================================="
    echo "正在启动测试..."
    echo "输出目录: $OUT_DIR"
    echo "配置文件: $CONFIG_FILE"
    echo "检查点: $CHECKPOINT"
    echo "使用 GPU: $GPU_IDS (共 $NUM_GPUS 块)"
    echo "SwanLab: 已禁用"
    echo "=============================================="
    
    # 创建日志目录（如果不存在）
    mkdir -p ./logs
    
    # 测试模式下禁用 SwanLab
    SWANLAB_DISABLED=1 CUDA_VISIBLE_DEVICES=$GPU_IDS python -m torch.distributed.run \
        --master_port=$MASTER_PORT \
        --nproc_per_node=$NUM_GPUS \
        train.py \
        -c "$CONFIG_FILE" \
        -r "$CHECKPOINT" \
        --test-only \
        --use-amp \
        --seed=0 \
        --output-dir "$OUT_DIR" \
        | tee "./logs/log_${OUT_NAME}_test.txt"
}

# ----------------------- 测试教师函数 -----------------------
# 功能：同时评估 Student 和 Teacher 分支
# 输入：检查点文件路径（通过 $CHECKPOINT 变量）
# 输出：Student 和 Teacher 的评估结果
run_test_teacher() {
    # 默认使用最佳检查点，也可通过第4个参数指定
    CHECKPOINT=${4:-"$OUT_DIR/best_stg1.pth"}
    
    # 检查检查点文件是否存在
    if [ ! -f "$CHECKPOINT" ]; then
        echo "错误：检查点文件不存在: $CHECKPOINT"
        echo "请确保模型已训练完成，或手动指定检查点路径"
        exit 1
    fi
    
    # 检查是否启用教师模型
    local teacher_enabled=$(check_teacher_enabled "$CONFIG_FILE")
    if [ "$teacher_enabled" != "true" ]; then
        echo "警告：配置文件中未启用教师模型，将使用标准测试模式"
        run_test "$@"
        return
    fi
    
    echo "=============================================="
    echo "正在启动 Student + Teacher 评估..."
    echo "输出目录: $OUT_DIR"
    echo "配置文件: $CONFIG_FILE"
    echo "检查点: $CHECKPOINT"
    echo "使用 GPU: $GPU_IDS (共 $NUM_GPUS 块)"
    echo "SwanLab: 已禁用"
    echo "=============================================="
    
    # 创建日志目录（如果不存在）
    mkdir -p ./logs
    
    # 测试模式下禁用 SwanLab，启用 --eval-teacher-only
    SWANLAB_DISABLED=1 CUDA_VISIBLE_DEVICES=$GPU_IDS python -m torch.distributed.run \
        --master_port=$MASTER_PORT \
        --nproc_per_node=$NUM_GPUS \
        train.py \
        -c "$CONFIG_FILE" \
        -r "$CHECKPOINT" \
        --test-only \
        --eval-teacher-only \
        --use-amp \
        --seed=0 \
        --output-dir "$OUT_DIR" \
        | tee "./logs/log_${OUT_NAME}_test_teacher.txt"
}

# ----------------------- 主逻辑 -----------------------
case "$MODE" in
    train)
        run_train
        ;;
    test)
        run_test "$@"
        ;;
    test_teacher)
        run_test_teacher "$@"
        ;;
    *)
        echo "=============================================="
        echo "使用方法:"
        echo "  训练: ./run.sh train <实验名称> [配置文件]"
        echo "  测试: ./run.sh test <实验名称> [配置文件] [检查点]"
        echo "  测试(含教师): ./run.sh test_teacher <实验名称> [配置文件] [检查点]"
        echo ""
        echo "示例:"
        echo "  # 基础训练（自动检查 resume，支持教师评估）"
        echo "  ./run.sh train rtdetrv4-l"
        echo ""
        echo "  # 使用 SAM2 教师模型训练"
        echo "  ./run.sh train rtdetrv4-l-sam2 configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml"
        echo ""
        echo "  # 测试训练好的模型（仅 Student）"
        echo "  ./run.sh test rtdetrv4-l"
        echo ""
        echo "  # 同时评估 Student 和 Teacher"
        echo "  ./run.sh test_teacher rtdetrv4-l-sam2 configs/rtv4/rtv4_hgnetv2_l_coco_sam2.yml"
        echo ""
        echo "✨ 新功能说明:"
        echo "  - 训练时会自动查找检查点进行 resume，无需手动指定"
        echo "  - test_teacher 模式会同时评估 Student 和 Teacher 分支"
        echo "  - 日志中会显示 '✓ 发现检查点文件' 或 '✓ 教师模型已启用' 等提示"
        echo "=============================================="
        exit 1
        ;;
esac
