export CUDA_VISIBLE_DEVICES=0

MODEL_ID="${MODEL_ID:-results/sft-gsm8k-raw-fixed/sft_size7473_steps256_gsm8k_raw_fixed/sft_steps256_subset7473_filteredFalse}"

TRAIN_DATA="${TRAIN_DATA:-data/gsm8k/train.jsonl}"
VAL_DATA="${VAL_DATA:-data/gsm8k/test.jsonl}"
PROMPT_TEMPLATE="mathalign/prompts/r1_zero.prompt"

OUTPUT_BASE="${OUTPUT_BASE:-results/ei-gsm8k-from-sft}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-mathalign-ei-gsm8k}"

DEVICE="cuda:0"
VLLM_DEVICE="cuda:0"

VLLM_GPU_UTIL=0.2

LR=1e-5
BATCH_SIZE=16
MICRO_BATCH_SIZE=1
MAX_TOKENS=1024
SEED=42

N_EI_STEPS=5
EI_BATCH_SIZE=512
ROLLOUTS=8
EPOCHS_PER_EI=1

EVAL_FREQ=16
EVAL_SAMPLES="${EVAL_SAMPLES:-1319}"
SAVE_FREQ=100
KEEP_LAST_N=2

run_name="ei_from_sft_steps256_ei${N_EI_STEPS}_Db${EI_BATCH_SIZE}_G${ROLLOUTS}_ep${EPOCHS_PER_EI}"
current_output_dir="${OUTPUT_BASE}/${run_name}"

echo "========================================================="
echo "🚀 启动专家迭代实验: $run_name"
echo "📚 起始模型: $MODEL_ID"
echo "🔁 EI 轮数: $N_EI_STEPS | 采样题数: $EI_BATCH_SIZE | 每题采样: $ROLLOUTS"
echo "========================================================="

uv run --extra gpu python -u mathalign/train_ei_step.py \
    --model_id "$MODEL_ID" \
    --train_data_path "$TRAIN_DATA" \
    --val_data_path "$VAL_DATA" \
    --prompt_path "$PROMPT_TEMPLATE" \
    --output_dir "$current_output_dir" \
    --lr "$LR" \
    --batch_size "$BATCH_SIZE" \
    --micro_batch_size "$MICRO_BATCH_SIZE" \
    --seed "$SEED" \
    --max_tokens "$MAX_TOKENS" \
    --n_ei_steps "$N_EI_STEPS" \
    --ei_batch_size "$EI_BATCH_SIZE" \
    --rollouts "$ROLLOUTS" \
    --epochs_per_ei "$EPOCHS_PER_EI" \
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
    echo "❌ 专家迭代实验 $run_name 失败！"
    exit 1
fi

echo "✅ 专家迭代实验 $run_name 完成！"
