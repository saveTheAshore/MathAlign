export CUDA_VISIBLE_DEVICES=0

MODEL_ID="${MODEL_ID:-models/Qwen2.5-Math-1.5B}"

TRAIN_DATA="${TRAIN_DATA:-data/gsm8k/train_sft_reason_gsm8k_raw.jsonl}"

VAL_DATA="${VAL_DATA:-data/gsm8k/test.jsonl}"
PROMPT_TEMPLATE="mathalign/prompts/r1_zero.prompt"

OUTPUT_BASE="${OUTPUT_BASE:-results/sft-gsm8k-raw-fixed}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-mathalign-sft-gsm8k-raw}"

DEVICE="cuda:0"
VLLM_DEVICE="cuda:0"

VLLM_GPU_UTIL=0.2

LR=2e-5
BATCH_SIZE=64
MICRO_BATCH_SIZE=2
MAX_TOKENS=1024
SEED=42
gradient_accumulation_steps=32

EVAL_FREQ=8
EVAL_SAMPLES="${EVAL_SAMPLES:-1319}"
SAVE_FREQ=${SAVE_FREQ:-100}
# 断点续训: 设置 RESUME_ARG="--resume auto" 即可自动加载最新 checkpoint 继续训练
RESUME_ARG=${RESUME_ARG:-}

DATASET_SIZES=(7473)

STEPS_LIST=(256)

for STEPS in "${STEPS_LIST[@]}"; do
    for SIZE in "${DATASET_SIZES[@]}"; do

        RUN_NAME="sft_size${SIZE}_steps${STEPS}_gsm8k_raw_fixed"
        CURRENT_OUTPUT_DIR="${OUTPUT_BASE}/${RUN_NAME}"

        echo "========================================================="
        echo "🚀 启动实验: $RUN_NAME"
        echo "📚 数据量: $SIZE | 👣 Max Steps: $STEPS"
        echo "🔧 Filter: ${FILTER_ARG:-'OFF'}"
        echo "========================================================="

        uv run --extra gpu python -u mathalign/train_sft_step.py \
            --model_id "$MODEL_ID" \
            --train_data_path "$TRAIN_DATA" \
            --val_data_path "$VAL_DATA" \
            --prompt_path "$PROMPT_TEMPLATE" \
            --output_dir "$CURRENT_OUTPUT_DIR" \
            --dataset_size "$SIZE" \
            --max_steps "$STEPS" \
            --lr "$LR" \
            --gradient_accumulation_steps "$gradient_accumulation_steps" \
            --batch_size "$BATCH_SIZE" \
            --micro_batch_size "$MICRO_BATCH_SIZE" \
            --seed "$SEED" \
            --max_tokens "$MAX_TOKENS" \
            --device "$DEVICE" \
            --vllm_device "$VLLM_DEVICE" \
            --vllm_gpu_util "$VLLM_GPU_UTIL" \
            --eval_every_steps "$EVAL_FREQ" \
            --save_every_steps "$SAVE_FREQ" \
            --max_eval_samples "$EVAL_SAMPLES" \
            --swanlab_project "$SWANLAB_PROJECT" \
            --swanlab_run_name "$RUN_NAME" \
            $RESUME_ARG \
            $FILTER_ARG

        if [ $? -ne 0 ]; then
            echo "❌ 实验 $RUN_NAME 失败！"
            exit 1
        fi

        echo "✅ 实验 $RUN_NAME 完成！"
        sleep 5
    done
done

echo "🎉 所有实验结束"

