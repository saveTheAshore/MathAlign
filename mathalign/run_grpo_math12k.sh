export CUDA_VISIBLE_DEVICES=0

MODEL_ID="${MODEL_ID:-results/sft-gsm8k-raw-fixed/sft_size7473_steps256_gsm8k_raw_fixed/sft_steps256_subset7473_filteredFalse}"

TRAIN_DATA="${TRAIN_DATA:-data/math12k/data/train-00000-of-00001.parquet}"
TEST_DATA="${TEST_DATA:-data/math12k/data/test-00000-of-00001.parquet}"
PROMPT_TEMPLATE="mathalign/prompts/r1_zero.prompt"

OUTPUT_BASE="${OUTPUT_BASE:-results/grpo-math12k-from-sft}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-mathalign-grpo-math12k}"

DEVICE="cuda:0"
VLLM_DEVICE="cuda:0"
VLLM_GPU_UTIL=0.2

LR=1e-5
N_GRPO_STEPS=100
ROLLOUT_BATCH_SIZE=256
GROUP_SIZE=8
TRAIN_BATCH_SIZE=256
GRADIENT_ACCUMULATION_STEPS=256
EPOCHS_PER_ROLLOUT_BATCH=1
SAMPLING_MAX_TOKENS=1024
MAX_LEN=2048
SEED=42

EVAL_FREQ=8
EVAL_SAMPLES="${EVAL_SAMPLES:-1319}"
SAVE_FREQ=100
KEEP_LAST_N=2

run_name="grpo_math12k_from_sft_steps256_g${N_GRPO_STEPS}_rb${ROLLOUT_BATCH_SIZE}_gs${GROUP_SIZE}"
current_output_dir="${OUTPUT_BASE}/${run_name}"

echo "========================================================="
echo "🚀 启动 Math12K GRPO 实验: $run_name"
echo "📚 起始模型: $MODEL_ID"
echo "📂 训练集: $TRAIN_DATA | 测试集: $TEST_DATA"
echo "🔁 GRPO Steps: $N_GRPO_STEPS | Rollout Batch: $ROLLOUT_BATCH_SIZE | Group: $GROUP_SIZE"
echo "========================================================="

uv run --extra gpu python -u mathalign/train_grpo.py \
    --model_id "$MODEL_ID" \
    --train_data_path "$TRAIN_DATA" \
    --test_data_path "$TEST_DATA" \
    --prompt_path "$PROMPT_TEMPLATE" \
    --output_dir "$current_output_dir" \
    --lr "$LR" \
    --n_grpo_steps "$N_GRPO_STEPS" \
    --rollout_batch_size "$ROLLOUT_BATCH_SIZE" \
    --group_size "$GROUP_SIZE" \
    --train_batch_size "$TRAIN_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --epochs_per_rollout_batch "$EPOCHS_PER_ROLLOUT_BATCH" \
    --sampling_max_tokens "$SAMPLING_MAX_TOKENS" \
    --max_len "$MAX_LEN" \
    --seed "$SEED" \
    --device "$DEVICE" \
    --vllm_device "$VLLM_DEVICE" \
    --vllm_gpu_util "$VLLM_GPU_UTIL" \
    --max_eval_samples "$EVAL_SAMPLES" \
    --eval_every_steps "$EVAL_FREQ" \
    --save_every_steps "$SAVE_FREQ" \
    --keep_last_n_checkpoints "$KEEP_LAST_N" \
    --swanlab_project "$SWANLAB_PROJECT" \
    --swanlab_run_name "$run_name" \
    $RESUME_ARG

if [ $? -ne 0 ]; then
    echo "❌ Math12K GRPO 实验 $run_name 失败！"
    exit 1
fi

echo "✅ Math12K GRPO 实验 $run_name 完成！"
